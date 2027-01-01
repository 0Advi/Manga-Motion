"""Find a speech bubble's tail from the page pixels, on CPU.

A bubble is a white region closed by an ink outline; its tail is the white spike that
sticks out of the otherwise round or boxy shape towards the speaker. So the bubble's
interior is flood-filled from the text it holds (the glyphs are bridged first), the fill's
second moments describe the ellipse that best fits it, and the interior pixel that lies
furthest outside that ellipse, in Mahalanobis units, is the tail tip. A plain ellipse
never reaches far past distance 2. A rectangle's corners reach about 2.45, but they stick
out on every side at once, so the pixels outside the ellipse average back to the centre;
a tail's pixels all sit on one side. Both tests must pass. Fills that leak out of the search window (borderless
bubbles, text on open background) report no tail, and linking falls back to proximity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from mangamotion.core.contracts import BBox

Array = Any


@dataclass(frozen=True)
class TailParams:
    white: int = 200  # gray level above which a pixel counts as bubble interior
    window: float = 2.0  # search this many text-box lengths around the text box (long tails must fit)
    min_distance: float = 2.25  # Mahalanobis distance the tip must reach
    outside: float = 2.1  # pixels beyond this distance are "outside the fitted ellipse"
    min_offset: float = 1.6  # how far (Mahalanobis) the outside pixels' mean must sit from the centre: one-sided


@dataclass(frozen=True)
class Tail:
    centre: tuple[float, float]  # the fitted bubble centre, page pixels
    tip: tuple[float, float]  # the tail tip, page pixels
    distance: float  # how far outside the fitted ellipse the tip lies

    @property
    def vector(self) -> tuple[float, float]:
        return self.tip[0] - self.centre[0], self.tip[1] - self.centre[1]


def _fill(passable: Array, seed: Array) -> Array:
    """Scanline flood fill of ``passable`` (4-connected) from every pixel of ``seed``."""
    import numpy as np

    h, w = passable.shape
    open_ = bytearray(passable.astype(np.uint8).tobytes())
    done = bytearray(h * w)
    stack = [int(i) for i in np.flatnonzero(seed & passable)]
    while stack:
        i = stack.pop()
        if done[i] or not open_[i]:
            continue
        y, x = divmod(i, w)
        left = x
        while left > 0 and open_[y * w + left - 1] and not done[y * w + left - 1]:
            left -= 1
        right = x
        while right < w - 1 and open_[y * w + right + 1] and not done[y * w + right + 1]:
            right += 1
        row = y * w
        done[row + left : row + right + 1] = b"\x01" * (right - left + 1)
        for ny in (y - 1, y + 1):
            if 0 <= ny < h:
                base = ny * w
                above_open = False
                for nx in range(left, right + 1):
                    j = base + nx
                    if open_[j] and not done[j]:
                        if not above_open:
                            stack.append(j)
                            above_open = True
                    else:
                        above_open = False
    return np.frombuffer(bytes(done), dtype=np.uint8).reshape(h, w).astype(bool)


def find_tail(gray: Array, text: BBox, bubble: BBox | None = None, params: TailParams | None = None) -> Tail | None:
    """The tail of the bubble around ``text``, or None if there is no closed bubble or no spike."""
    import numpy as np

    p = params or TailParams()
    g = np.asarray(gray)
    h, w = g.shape[:2]
    ref = bubble or text
    pad_x = pad_y = max(ref.w, ref.h) * p.window  # a tall column of text still sits in a wide bubble
    x0, y0 = max(0, int(ref.x - pad_x)), max(0, int(ref.y - pad_y))
    x1, y1 = min(w, int(ref.x + ref.w + pad_x) + 1), min(h, int(ref.y + ref.h + pad_y) + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    roi = g[y0:y1, x0:x1]
    passable = roi > p.white
    tx0, ty0 = max(0, int(text.x) - x0), max(0, int(text.y) - y0)
    tx1, ty1 = min(x1 - x0, int(text.x + text.w) - x0 + 1), min(y1 - y0, int(text.y + text.h) - y0 + 1)
    if tx1 <= tx0 or ty1 <= ty0:
        return None
    passable[ty0:ty1, tx0:tx1] = True  # bridge the glyphs so the interior is one region
    seed = np.zeros_like(passable)
    seed[ty0:ty1, tx0:tx1] = True
    region = _fill(passable, seed)
    if region[0, :].any() or region[-1, :].any() or region[:, 0].any() or region[:, -1].any():
        return None  # leaked into open page: no closed bubble
    ys, xs = np.nonzero(region)
    if len(xs) < 50:
        return None
    cx, cy = float(xs.mean()), float(ys.mean())
    cov = np.cov(np.stack([xs - cx, ys - cy]).astype(np.float64))
    if not np.all(np.isfinite(cov)) or np.linalg.det(cov) <= 1e-9:
        return None
    inv = np.linalg.inv(cov)
    dx, dy = xs - cx, ys - cy
    dist = np.sqrt(inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy)
    i = int(np.argmax(dist))
    beyond = dist > p.outside
    if float(dist[i]) < p.min_distance or not beyond.any():
        return None
    mx, my = float(dx[beyond].mean()), float(dy[beyond].mean())
    if math.sqrt(max(0.0, inv[0, 0] * mx * mx + 2 * inv[0, 1] * mx * my + inv[1, 1] * my * my)) < p.min_offset:
        return None  # spread on all sides: corners, not a tail
    return Tail(centre=(cx + x0, cy + y0), tip=(float(xs[i] + x0), float(ys[i] + y0)), distance=float(dist[i]))


__all__ = ["Tail", "TailParams", "find_tail"]
