"""Turn detector boxes into panels with ordered text blocks.

The bubble/text detector returns three kinds of box: speech bubbles, text inside bubbles
and free text (narration boxes, sound effects). Each text box goes to the panel it
overlaps most, gets a kind (dialogue, narration or SFX) and a reading position. Free text
that is lettered large is treated as a sound effect, because the clean detector has no
SFX class. Sound effects are lettered much bigger than dialogue, so the test is the
lettering size: free text whose short side is well above the width of one column of the
page's dialogue lettering is an SFX. The ratio is a parameter, so the eval set can tune it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from mangamotion.backends.engines import Detection
from mangamotion.core.contracts import BBox, Layout, Page, Panel, TextBlock, TextKind
from mangamotion.ingest.reading_order import reading_order


@dataclass(frozen=True)
class TextParams:
    min_score: float = 0.35
    sfx_glyph_ratio: float = 1.6  # free text lettered this much bigger than dialogue reads as an SFX
    fallback_glyph_frac: float = 0.03  # typical dialogue lettering, as a share of page width, if no dialogue was found
    pad_px: float = 2.0


def normalise_label(label: str) -> str:
    """Map detector label names onto ours (the detector's config says e.g. 'text_bubble')."""
    lowered = label.lower().replace("-", "_").replace(" ", "_")
    if "free" in lowered:
        return "text_free"
    if "text" in lowered:
        return "text_bubble"
    if "bubble" in lowered or "balloon" in lowered:
        return "bubble"
    if "panel" in lowered or "frame" in lowered:
        return "panel"
    return lowered


def _overlap(a: BBox, b: BBox) -> float:
    w = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    h = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    return max(0.0, w) * max(0.0, h)


def _box(d: Detection, page_w: int, page_h: int, pad: float) -> BBox | None:
    x0, y0 = max(0.0, d.x - pad), max(0.0, d.y - pad)
    x1, y1 = min(float(page_w), d.x + d.w + pad), min(float(page_h), d.y + d.h + pad)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return BBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0)


def build_page(
    page: Page,
    panel_boxes: Sequence[Detection],
    text_boxes: Sequence[Detection],
    source_language: str,
    params: TextParams | None = None,
) -> Page:
    """Return ``page`` with ordered panels, each holding its ordered text blocks."""
    p = params or TextParams()
    page = page.model_copy(deep=True)
    pboxes = [b for d in panel_boxes if (b := _box(d, page.width, page.height, 0.0)) is not None]
    if not pboxes:
        pboxes = [BBox(x=0, y=0, w=float(page.width), h=float(page.height))]
    order = reading_order(pboxes, page.layout)
    panels: list[Panel] = []
    for rank, idx in enumerate(order):
        bb = pboxes[idx]
        panels.append(
            Panel(
                id=f"{page.id}-k{rank}",
                page_id=page.id,
                polygon=[(bb.x, bb.y), (bb.x + bb.w, bb.y), (bb.x + bb.w, bb.y + bb.h), (bb.x, bb.y + bb.h)],
                bbox=bb,
                reading_index=rank,
            )
        )

    bubbles = []
    for d in text_boxes:
        if normalise_label(d.label) == "bubble" and d.score >= p.min_score:
            b = _box(d, page.width, page.height, 0.0)
            if b is not None:
                bubbles.append(b)
    dialogue_sides = sorted(
        min(d.w, d.h) for d in text_boxes if normalise_label(d.label) == "text_bubble" and d.score >= p.min_score
    )
    # The lower quartile, not the median: a bubble of two or three columns has a short side two or three
    # glyphs wide, so the narrow boxes are the ones that measure a single column of lettering.
    glyph = dialogue_sides[len(dialogue_sides) // 4] if dialogue_sides else p.fallback_glyph_frac * page.width
    per_panel: dict[int, list[tuple[BBox, TextKind, float]]] = {i: [] for i in range(len(panels))}
    for d in text_boxes:
        label = normalise_label(d.label)
        if label not in {"text_bubble", "text_free"} or d.score < p.min_score:
            continue
        tb = _box(d, page.width, page.height, p.pad_px)
        if tb is None:
            continue
        bb = tb
        home = max(range(len(panels)), key=lambda i: _overlap(bb, panels[i].bbox))
        if _overlap(bb, panels[home].bbox) <= 0:
            continue
        inside_bubble = any(_overlap(bb, b) >= 0.6 * bb.w * bb.h for b in bubbles)
        if label == "text_bubble" or inside_bubble:
            kind = TextKind.DIALOGUE
        else:
            big = min(d.w, d.h) >= p.sfx_glyph_ratio * glyph
            kind = TextKind.SFX if big else TextKind.NARRATION
        per_panel[home].append((bb, kind, d.score))

    for i, panel in enumerate(panels):
        entries = per_panel[i]
        boxes = [e[0] for e in entries]
        # Within a panel, text reads in the page's direction too (vertical columns right to left in manga).
        within = reading_order(boxes, page.layout, tolerance=0.0) if boxes else []
        panel.text_blocks = [
            TextBlock(
                id=f"{panel.id}-t{j}",
                panel_id=panel.id,
                kind=entries[k][1],
                bbox=entries[k][0],
                lang=source_language,
                ocr_text="",
                ocr_conf=0.0,
            )
            for j, k in enumerate(within)
        ]
    page.panels = panels
    return page


def guess_layout(source_language: str) -> Layout:
    return Layout.MANGA_RTL if source_language in {"ja", "zh-tw"} else Layout.WESTERN_LTR
