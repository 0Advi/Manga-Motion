"""Gate 1 glue for the CLI and the review app: from a run's outputs to the cast file and contact sheet."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mangamotion.cast.castfile import (
    VOICE_PALETTE,
    CastFile,
    CharacterSpec,
    ClusterSummary,
    draft_cast,
    parse_cast,
    render_cast,
    summarise_clusters,
)
from mangamotion.cast.sheet import render_sheet
from mangamotion.core.contracts import CharacterDetection, Page, SpeakerLink

GATE_STAGE = "speakers.link"  # everything Gate 1 needs exists once this stage has run


@dataclass
class GateInputs:
    pages: list[Page]
    detections: list[CharacterDetection]
    links: list[SpeakerLink]
    review: list[str]
    text: dict[str, str]
    clusters: list[ClusterSummary]


def gate_inputs(outputs: Mapping[str, Any]) -> GateInputs:
    pages = [Page.model_validate(p) for p in outputs["ingest.ocr"]["pages"]]
    dets = [CharacterDetection.model_validate(d) for d in outputs["cast.characters"]["detections"]]
    linked = outputs["speakers.link"]
    text = {b.id: b.ocr_text for page in pages for panel in page.panels for b in panel.text_blocks}
    return GateInputs(
        pages=pages,
        detections=dets,
        links=[SpeakerLink.model_validate(k) for k in linked["links"]],
        review=list(linked["review"]),
        text=text,
        clusters=summarise_clusters(dets, {p.id: p.index for p in pages}),
    )


def crops_by_cluster(detections: list[CharacterDetection], get_blob: Any, limit: int = 10) -> dict[str, list[bytes]]:
    out: dict[str, list[bytes]] = {}
    for det in sorted(detections, key=lambda d: (-d.score, d.id)):
        if det.cluster_id and det.crop_ref and len(out.setdefault(det.cluster_id, [])) < limit:
            out[det.cluster_id].append(get_blob(det.crop_ref))
    return out


def update_cast(existing: CastFile, inputs: GateInputs) -> CastFile:
    """Keep every decision already made; add clusters nobody has placed yet and unsure lines not yet listed."""
    placed = {cl for c in existing.characters for cl in c.clusters} | set(existing.ignore)
    ids = {c.id for c in existing.characters}
    n = len(existing.characters)
    for cl in inputs.clusters:
        if cl.cluster_id in placed:
            continue
        n += 1
        while f"char{n}" in ids:
            n += 1
        ids.add(f"char{n}")
        existing.characters.append(
            CharacterSpec(
                id=f"char{n}", name=f"Character {n}", clusters=[cl.cluster_id], voice=VOICE_PALETTE[(n - 1) % len(VOICE_PALETTE)]
            )
        )
    cluster_char = {cl: c.id for c in existing.characters for cl in c.clusters}
    for link in inputs.links:
        if link.block_id in inputs.review and link.block_id not in existing.lines:
            existing.lines[link.block_id] = cluster_char.get(link.speaker or "", "none")
    return existing


def write_gate_files(
    inputs: GateInputs,
    get_blob: Any,
    cast_path: Path,
    sheet_path: Path,
    *,
    title: str,
    update: bool = False,
) -> CastFile:
    """Write (or update) the cast file and the contact sheet. An existing cast file is only changed with ``update``."""
    if cast_path.is_file():
        if not update:
            raise FileExistsError(f"{cast_path} exists; pass --update to add new clusters and lines to it")
        cast = update_cast(parse_cast(cast_path.read_text(encoding="utf-8")), inputs)
    else:
        cast = draft_cast(inputs.clusters, inputs.links, inputs.review)
    cast_path.parent.mkdir(parents=True, exist_ok=True)
    cast_path.write_text(render_cast(cast, inputs.clusters, inputs.links, inputs.text, sheet_path.name), encoding="utf-8")
    sheet = render_sheet(title, inputs.clusters, crops_by_cluster(inputs.detections, get_blob), cast, inputs.links, inputs.text)
    sheet_path.write_text(sheet, encoding="utf-8")
    return cast


__all__ = ["GATE_STAGE", "GateInputs", "crops_by_cluster", "gate_inputs", "update_cast", "write_gate_files"]
