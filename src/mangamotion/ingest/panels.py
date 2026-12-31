"""Panel detection on CPU: split the page at its white gutters.

Manga panels are framed regions separated by blank gutters. The detector trims the page
to its ink, then cuts it recursively wherever a full-width (or full-height) band holds
almost no ink, like the XY-cut used for reading order but on pixels. Leaves are panels,
trimmed to their own ink. A page with no gutter is one splash panel. Speech bubbles that
cross a gutter merge the panels on either side, which is the main known miss; the layout
model in the research profile fixes that in a later phase.

Pure NumPy, deterministic and unit-tested, so it is also the panel source in the clean
profile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mangamotion.backends.engines import Detection

Array = Any


@dataclass(frozen=True)
class PanelParams:
    ink_threshold: int = 200  # a pixel darker than this is ink
    max_gutter_ink: float = 0.004  # a band with less ink than this fraction is blank
    min_gutter_px: int = 4
    min_panel_frac: float = 0.015  # drop specks smaller than this share of the page area
    max_depth: int = 8


def _bbox(mask: Array) -> tuple[int, int, int, int] | None:
    import numpy as np

    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def _runs(blank: Array, min_len: int) -> list[tuple[int, int]]:
    """Interior runs of True at least ``min_len`` long (runs touching either end are margins)."""
    runs = []
    start = None
    for i, value in enumerate(list(blank) + [False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if i - start >= min_len and start > 0 and i < len(blank):
                runs.append((start, i))
            start = None
    return runs


def _split(ink: Array, box: tuple[int, int, int, int], p: PanelParams, depth: int, out: list[tuple[int, int, int, int]]) -> None:
    x0, y0, x1, y1 = box
    sub = ink[y0:y1, x0:x1]
    trimmed = _bbox(sub)
    if trimmed is None:
        return
    x0, y0, x1, y1 = x0 + trimmed[0], y0 + trimmed[1], x0 + trimmed[2], y0 + trimmed[3]
    sub = ink[y0:y1, x0:x1]
    if depth < p.max_depth:
        for axis in (1, 0):  # horizontal gutters first (rows), then vertical (columns)
            profile = sub.mean(axis=axis)
            cuts = _runs(profile <= p.max_gutter_ink, p.min_gutter_px)
            if cuts:
                edges = [0] + [c for run in cuts for c in run] + [len(profile)]
                for a, b in zip(edges[0::2], edges[1::2], strict=True):
                    child = (x0, y0 + a, x1, y0 + b) if axis == 1 else (x0 + a, y0, x0 + b, y1)
                    _split(ink, child, p, depth + 1, out)
                return
    out.append((x0, y0, x1, y1))


def detect_panels(gray: Array, params: PanelParams | None = None) -> list[Detection]:
    """Panel boxes for a grayscale page (uint8 HxW), in no particular order."""
    import numpy as np

    p = params or PanelParams()
    g = np.asarray(gray)
    if g.ndim == 3:
        g = g.mean(axis=2)
    ink = g < p.ink_threshold
    h, w = ink.shape
    boxes: list[tuple[int, int, int, int]] = []
    _split(ink, (0, 0, w, h), p, 0, boxes)
    min_area = p.min_panel_frac * w * h
    kept = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) >= min_area]
    if not kept:
        kept = [(0, 0, w, h)]
    return [Detection("panel", float(x0), float(y0), float(x1 - x0), float(y1 - y0), 1.0) for x0, y0, x1, y1 in kept]
