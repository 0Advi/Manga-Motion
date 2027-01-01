"""Gate 1 as a small Gradio app: look at each cluster, name the cast, fix unsure lines, save.

The app only edits ``cast.toml``; the file stays the source of truth, so the same review can
be done by hand in any editor with the contact sheet open. :class:`CastSession` holds the
logic and is tested without Gradio; :func:`build_app` is the thin Gradio layer (``pip install
-e ".[ui]"``). It launches on 127.0.0.1 with no public share link: in Colab, open it through
the notebook's own port forwarding (the notebook cell shows how).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mangamotion.cast.castfile import CastFile, CharacterSpec, check_cast, render_cast
from mangamotion.cast.gate import GateInputs

CHARACTER_HEADERS = ["id", "name", "clusters", "voice"]
LINE_HEADERS = ["block", "text", "guess", "confidence", "speaker"]


def _cell(value: Any) -> str:
    return "" if value is None else " ".join(str(value).split())


def _split(value: Any) -> list[str]:
    return [part for part in (p.strip() for p in _cell(value).replace(";", ",").split(",")) if part]


@dataclass
class CastSession:
    inputs: GateInputs
    cast: CastFile
    crops: dict[str, list[bytes]]
    path: Path
    registry_ids: list[str] = field(default_factory=list)

    def cluster_ids(self) -> list[str]:
        return [c.cluster_id for c in self.inputs.clusters]

    def character_rows(self) -> list[list[str]]:
        rows = []
        for c in self.cast.characters:
            voice = f"@{c.voice_id}" if c.voice_id else (c.voice or "")
            rows.append([c.id, c.name, ", ".join(c.clusters), voice])
        return rows

    def line_rows(self) -> list[list[str]]:
        by_block = {k.block_id: k for k in self.inputs.links}
        rows = []
        for block, speaker in self.cast.lines.items():
            link = by_block.get(block)
            rows.append(
                [
                    block,
                    _cell(self.inputs.text.get(block, "")),
                    (link.speaker or "") if link else "",
                    f"{link.confidence:.2f}" if link else "",
                    speaker,
                ]
            )
        return rows

    def apply(
        self, characters: Sequence[Sequence[Any]], ignore: str, lines: Sequence[Sequence[Any]], reviewed: bool
    ) -> list[str]:
        """Take the edited tables. Returns the problems; the session changes only if there are none."""
        specs: list[CharacterSpec] = []
        old = self.cast.by_id()
        for row in characters:
            cells = [_cell(v) for v in row] + [""] * 4
            cid, name, clusters, voice = cells[:4]
            if not cid and not name:
                continue
            previous = old.get(cid)
            spec = CharacterSpec(id=cid, name=name or cid, clusters=_split(clusters), note=previous.note if previous else None)
            if voice.startswith("@"):
                spec.voice_id = voice[1:].strip() or None
            else:
                spec.voice = voice or None
            specs.append(spec)
        fixes = {}
        for row in lines:
            cells = [_cell(v) for v in row] + [""] * 5
            if cells[0]:
                fixes[cells[0]] = cells[4] or "none"
        candidate = CastFile(reviewed=reviewed, characters=specs, ignore=_split(ignore), lines=fixes)
        problems, _ = check_cast(candidate, self.cluster_ids(), self.registry_ids)
        if not problems:
            self.cast = candidate
        return problems

    def save(self) -> Path:
        self.path.write_text(
            render_cast(self.cast, self.inputs.clusters, self.inputs.links, self.inputs.text, "cast_sheet.html"), encoding="utf-8"
        )
        return self.path


def build_app(session: CastSession, title: str = "MangaMotion cast") -> Any:
    """The Gradio Blocks app for ``session``. Needs the ``ui`` extra."""
    import io

    import gradio as gr
    from PIL import Image

    def pictures(cluster: str | None) -> list[Any]:
        return [Image.open(io.BytesIO(png)).convert("RGB") for png in session.crops.get(cluster or "", [])]

    def save(characters: Any, ignore: str, lines: Any, reviewed: bool) -> str:
        problems = session.apply(characters, ignore, lines, reviewed)
        if problems:
            return "Not saved:\n" + "\n".join(f"- {p}" for p in problems)
        path = session.save()
        done = "Reviewed: run the pipeline again to make the voices." if reviewed else "Saved as a draft (reviewed = false)."
        return f"Saved {path}. {done}"

    clusters = session.cluster_ids()
    with gr.Blocks(title=title, analytics_enabled=False) as app:
        gr.Markdown(
            f"# {title}\nName each character once. Put several clusters on one row to merge them, list clusters that are "
            "not characters under Ignored, describe each voice as a sound (or `@lead-a` for a registry voice), and fix "
            "the unsure lines (a character id, `narrator` or `none`)."
        )
        with gr.Row():
            pick = gr.Dropdown(choices=clusters, value=clusters[0] if clusters else None, label="Cluster")
            gallery = gr.Gallery(value=pictures(clusters[0] if clusters else None), label="Crops", columns=6, height=260)
        pick.change(pictures, inputs=pick, outputs=gallery)
        table = gr.Dataframe(
            headers=CHARACTER_HEADERS, value=session.character_rows(), interactive=True, type="array", label="Characters"
        )
        ignore = gr.Textbox(value=", ".join(session.cast.ignore), label="Ignored clusters (comma-separated)")
        lines = gr.Dataframe(
            headers=LINE_HEADERS, value=session.line_rows(), interactive=True, type="array", label="Unsure lines"
        )
        reviewed = gr.Checkbox(value=session.cast.reviewed, label="The cast is right (reviewed = true)")
        button = gr.Button("Save cast.toml", variant="primary")
        status = gr.Markdown()
        button.click(save, inputs=[table, ignore, lines, reviewed], outputs=status)
    return app


__all__ = ["CastSession", "build_app"]
