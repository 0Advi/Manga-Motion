"""The stage graph, with stub stages for Phase 0.

Each stage is a pure function from its declared inputs to one JSON artifact that
validates against a contract. Phase 0 stubs produce deterministic placeholder output
so the cache, the license gate and resumability can be tested end to end before any
model exists. Later phases replace a stub's ``run`` and bump its ``version``; the
cache then recomputes that stage and everything downstream of it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from mangamotion.core.cache import canonical_json
from mangamotion.core.config import Settings
from mangamotion.core.contracts import (
    BBox,
    Camera,
    DialogueLine,
    Episode,
    Page,
    Panel,
    Route,
    Shot,
    ShotPlan,
    ShotStatus,
    TextBlock,
    TextKind,
    Timeline,
    TimelineShot,
)
from mangamotion.core.licenses import LicenseTag, burn_in_text, check_artifacts
from mangamotion.ingest.importer import Chapter

STUB_MODEL = "stub"
STUB_REVISION = "0" * 40


@dataclass(frozen=True)
class StageContext:
    chapter: Chapter
    settings: Settings
    inputs: Mapping[str, Any]  # upstream stage name -> parsed JSON output
    upstream_tags: tuple[tuple[str, LicenseTag], ...] = ()  # (artifact sha256, license tag) for every finished stage
    blobs: Any = None  # core.blobs.BlobStore: images and audio, by sha256
    hub: Any = None  # pipeline.models.ModelHub: the engine for each role (model stages only)


@dataclass(frozen=True)
class Stage:
    name: str
    version: str
    needs: tuple[str, ...]
    run: Callable[[StageContext], Any]
    param_keys: tuple[str, ...] = ()
    model: str = STUB_MODEL
    revision: str = STUB_REVISION
    license_tag: LicenseTag = LicenseTag.PERMISSIVE
    uses_chapter: bool = False
    notes: str = field(default="", compare=False)

    @property
    def model_ref(self) -> str:
        return f"{self.model}@{self.revision}"

    def params(self, settings: Settings) -> dict[str, Any]:
        dumped = settings.model_dump(mode="json")
        return {key: dumped[key] for key in self.param_keys}


def encode(value: Any) -> bytes:
    return (canonical_json(value) + "\n").encode("utf-8")


def decode(data: bytes) -> Any:
    return json.loads(data)


def _pages(ctx: StageContext, stage: str) -> list[Page]:
    return [Page.model_validate(p) for p in ctx.inputs[stage]]


# ---- stubs ---------------------------------------------------------------------------------


def import_pages(ctx: StageContext) -> Any:
    pages = [
        Page(
            id=f"p{i:03d}",
            source_file=src.name,
            index=i,
            sha256=src.sha256,
            width=src.width,
            height=src.height,
        )
        for i, src in enumerate(ctx.chapter.pages)
    ]
    return [p.model_dump(mode="json") for p in pages]


def detect_layout(ctx: StageContext) -> Any:
    """Stub: one full-page panel per page, in page order."""
    pages = _pages(ctx, "ingest.import")
    for page in pages:
        w, h = float(page.width), float(page.height)
        page.panels = [
            Panel(
                id=f"{page.id}-k0",
                page_id=page.id,
                polygon=[(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)],
                bbox=BBox(x=0, y=0, w=w, h=h),
                reading_index=page.index,
            )
        ]
    return [p.model_dump(mode="json") for p in pages]


def read_text(ctx: StageContext) -> Any:
    """Stub: one empty dialogue block per panel, so later stages have something to route."""
    pages = _pages(ctx, "ingest.layout")
    for page in pages:
        for panel in page.panels:
            panel.text_blocks = [
                TextBlock(
                    id=f"{panel.id}-t0",
                    panel_id=panel.id,
                    kind=TextKind.DIALOGUE,
                    bbox=BBox(x=0, y=0, w=panel.bbox.w / 4, h=panel.bbox.h / 4),
                    lang=ctx.settings.source_language,
                    ocr_text="",
                    ocr_conf=0.0,
                )
            ]
    return [p.model_dump(mode="json") for p in pages]


def find_cast(ctx: StageContext) -> Any:
    """Stub: no characters yet. Phase 2 adds detection, CCIP clustering and Gate 1."""
    return []


def write_script(ctx: StageContext) -> Any:
    pages = _pages(ctx, "ingest.ocr")
    lines = []
    for page in pages:
        for panel in page.panels:
            for block in panel.text_blocks:
                lines.append({"block_id": block.id, "lang": ctx.settings.dub_language, "translation": ""})
    return lines


def clean_plates(ctx: StageContext) -> Any:
    """Stub: the clean plate is the source page itself."""
    return {panel["id"]: page["sha256"] for page in ctx.inputs["ingest.layout"] for panel in page["panels"]}


def plan_shots(ctx: StageContext) -> Any:
    plates: dict[str, str] = ctx.inputs["art.clean_plates"]
    shots = [
        Shot(
            id=f"s{i:03d}",
            panel_ids=[panel_id],
            route=Route.PARALLAX,
            camera=Camera.ZOOM if i % 2 else Camera.PAN,
            duration_s=3.0,
            start_frame_ref=plate,
            seed=ctx.settings.seed,
        )
        for i, (panel_id, plate) in enumerate(sorted(plates.items()))
    ]
    plan = ShotPlan(
        episode_id=ctx.chapter.name or "episode",
        shots=shots,
        gpu_budget_minutes=ctx.settings.gpu_budget_minutes,
        planner_model=f"{STUB_MODEL}@{STUB_REVISION}",
        template_version="stub-0",
    )
    return plan.model_dump(mode="json")


def render_shots(ctx: StageContext) -> Any:
    plan = ShotPlan.model_validate(ctx.inputs["direct.plan"])
    return [{"shot_id": s.id, "status": ShotStatus.RENDERED.value, "src": s.start_frame_ref} for s in plan.shots]


def synthesize_voices(ctx: StageContext) -> Any:
    """Stub: no audio yet. The voice registry and designed voices arrive in Phases 1 and 2."""
    return []


def mix_audio(ctx: StageContext) -> Any:
    return {"loudness_lufs": ctx.settings.loudness_lufs, "lines": len(ctx.inputs["voice.synthesize"])}


def render_episode(ctx: StageContext) -> Any:
    """Build the render manifest. The render-time license gate runs here."""
    profile = ctx.settings.profile
    check_artifacts(ctx.upstream_tags, profile)
    plan = ShotPlan.model_validate(ctx.inputs["direct.plan"])
    clips = {c["shot_id"]: c["src"] for c in ctx.inputs["motion.render_shots"]}
    start = 0.0
    shots = []
    for shot in plan.shots:
        shots.append(TimelineShot(shot_id=shot.id, src=clips.get(shot.id), start=start, dur=shot.duration_s))
        start += shot.duration_s
    timeline = Timeline(
        episode=Episode(
            fps=ctx.settings.fps,
            width=ctx.settings.width,
            height=ctx.settings.height,
            loudness_lufs=ctx.settings.loudness_lufs,
            license_profile=profile,
            burn_in=burn_in_text(profile),
        ),
        shots=shots,
        dialogue=[DialogueLine.model_validate(d) for d in ctx.inputs["voice.synthesize"]],
        provenance=sorted({sha for sha, _ in ctx.upstream_tags}),
    )
    return timeline.model_dump(mode="json")


STAGES: tuple[Stage, ...] = (
    Stage("ingest.import", "0", (), import_pages, uses_chapter=True),
    Stage("ingest.layout", "0", ("ingest.import",), detect_layout),
    Stage("ingest.ocr", "0", ("ingest.layout",), read_text, param_keys=("source_language",)),
    Stage("cast.characters", "0", ("ingest.layout",), find_cast),
    Stage("script.translate", "0", ("ingest.ocr", "cast.characters"), write_script, param_keys=("dub_language",)),
    Stage("art.clean_plates", "0", ("ingest.layout",), clean_plates),
    Stage(
        "direct.plan",
        "0",
        ("script.translate", "art.clean_plates"),
        plan_shots,
        param_keys=("gpu_budget_minutes", "seed"),
        uses_chapter=True,
    ),
    Stage("motion.render_shots", "0", ("direct.plan",), render_shots),
    Stage("voice.synthesize", "0", ("script.translate", "cast.characters"), synthesize_voices),
    Stage("audio.mix", "0", ("voice.synthesize",), mix_audio, param_keys=("loudness_lufs",)),
    Stage(
        "edit.render",
        "0",
        ("direct.plan", "motion.render_shots", "voice.synthesize", "audio.mix"),
        render_episode,
        param_keys=("profile", "fps", "width", "height", "loudness_lufs"),
    ),
)


def stage_order(stages: tuple[Stage, ...] = STAGES) -> tuple[Stage, ...]:
    """Check the graph: names unique, every dependency defined earlier."""
    seen: set[str] = set()
    for stage in stages:
        if stage.name in seen:
            raise ValueError(f"stage {stage.name} is defined twice")
        missing = [n for n in stage.needs if n not in seen]
        if missing:
            raise ValueError(f"stage {stage.name} needs {', '.join(missing)}, which must come first")
        seen.add(stage.name)
    return stages
