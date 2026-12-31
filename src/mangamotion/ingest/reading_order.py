"""Deterministic reading order for panels.

Detectors return panels in no particular order. This module orders them with a recursive
XY-cut: split the page at the widest clear horizontal gutter (top block first), and when
no horizontal gutter exists, at a vertical gutter (right block first for manga, left for
western comics). Panels that overlap so no gutter separates them fall back to row bands.
Webtoons read top to bottom. Being plain code, it is fully testable, unlike a model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from mangamotion.core.contracts import BBox, Layout


@dataclass(frozen=True)
class _Box:
    index: int
    x0: float
    y0: float
    x1: float
    y1: float


def _boxes(bboxes: Sequence[BBox]) -> list[_Box]:
    return [_Box(i, b.x, b.y, b.x + b.w, b.y + b.h) for i, b in enumerate(bboxes)]


def _gaps(spans: list[tuple[float, float]], tolerance: float) -> list[float]:
    """Cut positions between merged spans, where the gap is at least ``-tolerance`` wide."""
    spans = sorted(spans)
    cuts = []
    end = spans[0][1]
    for start, stop in spans[1:]:
        if start >= end - tolerance:
            cuts.append((end + start) / 2)
        end = max(end, stop)
    return cuts


def _row_bands(boxes: list[_Box], rtl: bool) -> list[_Box]:
    rows: list[list[_Box]] = []
    for box in sorted(boxes, key=lambda b: (b.y0, b.y1)):
        for row in rows:
            top = min(r.y0 for r in row)
            bottom = max(r.y1 for r in row)
            overlap = min(bottom, box.y1) - max(top, box.y0)
            if overlap > 0.5 * min(box.y1 - box.y0, bottom - top):
                row.append(box)
                break
        else:
            rows.append([box])
    ordered = []
    for row in rows:
        ordered += sorted(row, key=lambda b: -b.x1 if rtl else b.x0)
    return ordered


def _xy_cut(boxes: list[_Box], rtl: bool, tolerance: float) -> list[_Box]:
    if len(boxes) <= 1:
        return boxes
    cuts = _gaps([(b.y0, b.y1) for b in boxes], tolerance)
    if cuts:
        groups: list[list[_Box]] = [[] for _ in range(len(cuts) + 1)]
        for b in boxes:
            centre = (b.y0 + b.y1) / 2
            groups[sum(centre > c for c in cuts)].append(b)
        return [x for g in groups for x in _xy_cut(g, rtl, tolerance)]
    cuts = _gaps([(b.x0, b.x1) for b in boxes], tolerance)
    if cuts:
        groups = [[] for _ in range(len(cuts) + 1)]
        for b in boxes:
            centre = (b.x0 + b.x1) / 2
            groups[sum(centre > c for c in cuts)].append(b)
        if rtl:
            groups.reverse()
        return [x for g in groups for x in _xy_cut(g, rtl, tolerance)]
    return _row_bands(boxes, rtl)


def reading_order(bboxes: Sequence[BBox], layout: Layout, tolerance: float = 4.0) -> list[int]:
    """Indices of ``bboxes`` in reading order. ``tolerance`` lets panels overlap a few pixels at a gutter."""
    boxes = _boxes(bboxes)
    if not boxes:
        return []
    if layout is Layout.WEBTOON_TTB:
        return [b.index for b in sorted(boxes, key=lambda b: (b.y0, b.x0))]
    return [b.index for b in _xy_cut(boxes, layout is Layout.MANGA_RTL, tolerance)]
