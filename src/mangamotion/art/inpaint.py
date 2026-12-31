"""Text removal: clean plates for every panel.

Most manga text sits in white speech bubbles, and erasing it there needs no model: the
text box is filled with the paper colour sampled from a ring around it, if that ring is
mostly paper (text often fills its bubble, so the ring may clip the bubble's outline).
Whatever is left (narration over art, sound effects drawn across a scene) goes to the
inpainting model, LaMa, one padded crop at a time so it sees enough context at its
native 512 px. The result is one cleaned page per source page; panel plates are crops of
it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from mangamotion.backends.engines import Inpainter
from mangamotion.core.contracts import BBox, TextBlock, TextKind

Array = Any


@dataclass(frozen=True)
class InpaintParams:
    dilate_px: int = 3
    ring_px: int = 6
    paper_min: float = 170.0  # paper is at least this bright
    paper_tolerance: float = 30.0  # a ring pixel this close to the paper colour counts as paper
    plain_share: float = 0.8  # a ring that is at least this much paper is plain (bubble outlines are thin)
    context: float = 2.5  # LaMa crop = text box scaled by this
    min_crop_px: int = 96
    model_px: int = 512


def _clip_box(b: BBox, pad: float, w: int, h: int) -> tuple[int, int, int, int]:
    x0 = max(0, int(b.x - pad))
    y0 = max(0, int(b.y - pad))
    x1 = min(w, int(b.x + b.w + pad + 0.999))
    y1 = min(h, int(b.y + b.h + pad + 0.999))
    return x0, y0, x1, y1


Box = tuple[int, int, int, int]


def bubble_fill(image: Array, blocks: Sequence[TextBlock], params: InpaintParams | None = None) -> tuple[Array, list[Box]]:
    """Fill text boxes that sit on plain paper. Returns the image and the boxes still to inpaint."""
    import numpy as np

    p = params or InpaintParams()
    out = np.array(image, copy=True)
    h, w = out.shape[:2]
    rest: list[Box] = []
    gray = out.mean(axis=2) if out.ndim == 3 else out.astype(np.float32)
    for block in blocks:
        inner = _clip_box(block.bbox, p.dilate_px, w, h)
        ix0, iy0, ix1, iy1 = inner
        ox0, oy0, ox1, oy1 = _clip_box(block.bbox, p.dilate_px + p.ring_px, w, h)
        ring = np.zeros((h, w), dtype=bool)
        ring[oy0:oy1, ox0:ox1] = True
        ring[iy0:iy1, ix0:ix1] = False
        values = gray[ring]
        paper = float(np.median(values)) if values.size else 0.0
        near = np.abs(values - paper) <= p.paper_tolerance
        plain = values.size > 0 and paper >= p.paper_min and float(near.mean()) >= p.plain_share
        if plain and block.kind is not TextKind.SFX:
            out[iy0:iy1, ix0:ix1] = np.median(out[ring][near], axis=0)
        else:
            rest.append(inner)
    return out, rest


def model_fill(image: Array, boxes: Sequence[Box], model: Inpainter, params: InpaintParams | None = None) -> Array:
    """Inpaint each box with the model on a padded square crop, pasting back only the box's pixels."""
    import numpy as np
    from PIL import Image

    p = params or InpaintParams()
    out = np.array(image, copy=True)
    h, w = out.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    for x0, y0, x1, y1 in boxes:
        side = max(p.min_crop_px, int(max(x1 - x0, y1 - y0) * p.context))
        sx0 = min(max(0, (x0 + x1) // 2 - side // 2), max(0, w - side))
        sy0 = min(max(0, (y0 + y1) // 2 - side // 2), max(0, h - side))
        sx1, sy1 = min(w, sx0 + side), min(h, sy0 + side)
        crop_img = out[sy0:sy1, sx0:sx1]
        crop_mask = mask[sy0:sy1, sx0:sx1]
        size = (p.model_px, p.model_px)
        small = np.asarray(Image.fromarray(crop_img).resize(size, Image.Resampling.BICUBIC))
        small_mask = np.asarray(Image.fromarray(crop_mask.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)) > 127
        filled: Array = np.asarray(model.inpaint(small, small_mask), dtype=np.uint8)
        back = np.asarray(Image.fromarray(filled).resize((sx1 - sx0, sy1 - sy0), Image.Resampling.BICUBIC))
        keep = np.zeros_like(crop_mask)
        keep[max(0, y0 - sy0) : y1 - sy0, max(0, x0 - sx0) : x1 - sx0] = True
        region = out[sy0:sy1, sx0:sx1]
        region[keep] = back[keep]
    return out


def clean_page(image: Array, blocks: Sequence[TextBlock], model: Inpainter | None, params: InpaintParams | None = None) -> Array:
    """Bubble fill first; the inpainting model only sees what is left. With no model, what is left stays."""
    filled, rest = bubble_fill(image, blocks, params)
    if rest and model is not None:
        filled = model_fill(filled, rest, model, params)
    return filled


def crop(image: Array, box: BBox) -> Array:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = _clip_box(box, 0, w, h)
    return image[y0:y1, x0:x1]
