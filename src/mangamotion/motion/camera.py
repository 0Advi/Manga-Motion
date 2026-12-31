"""Camera paths for parallax and Ken Burns shots.

A path is a crop rectangle per frame over the (outpainted) panel image. Moves ease in and
out, never leave the image and keep the output aspect ratio, so the renderer only has to
crop and scale. Pure math, so it runs on CPU and is unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass

from mangamotion.core.contracts import Camera


@dataclass(frozen=True)
class Crop:
    x: float
    y: float
    w: float
    h: float


def ease_in_out(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _fit(img_w: float, img_h: float, aspect: float, scale: float) -> tuple[float, float]:
    """Largest crop of the given aspect that fits the image, shrunk by ``scale`` (1 = full fit)."""
    w = min(img_w, img_h * aspect)
    h = w / aspect
    return w / scale, h / scale


def _place(cx: float, cy: float, w: float, h: float, img_w: float, img_h: float) -> Crop:
    x = min(max(cx - w / 2, 0.0), img_w - w)
    y = min(max(cy - h / 2, 0.0), img_h - h)
    return Crop(x, y, w, h)


def camera_path(
    camera: Camera,
    img_w: int,
    img_h: int,
    frames: int,
    *,
    aspect: float = 16 / 9,
    zoom: float = 1.15,
    shake_px: float = 6.0,
    seed: int = 0,
) -> list[Crop]:
    if frames <= 0:
        raise ValueError("a shot needs at least one frame")
    if zoom < 1:
        raise ValueError("zoom must be at least 1")
    out: list[Crop] = []
    full_w, full_h = _fit(img_w, img_h, aspect, 1.0)
    for i in range(frames):
        t = ease_in_out(i / (frames - 1)) if frames > 1 else 0.0
        if camera is Camera.ZOOM:
            w, h = _fit(img_w, img_h, aspect, 1.0 + (zoom - 1.0) * t)
            out.append(_place(img_w / 2, img_h / 2, w, h, img_w, img_h))
        elif camera is Camera.PAN:
            w, h = _fit(img_w, img_h, aspect, zoom)
            # Pan along the longer free axis, right to left as a manga reader's eye moves.
            if img_w - w >= img_h - h:
                cx = (img_w - w / 2) - t * (img_w - w)
                out.append(_place(cx, img_h / 2, w, h, img_w, img_h))
            else:
                cy = h / 2 + t * (img_h - h)
                out.append(_place(img_w / 2, cy, w, h, img_w, img_h))
        elif camera is Camera.SHAKE:
            w, h = _fit(img_w, img_h, aspect, zoom)
            # Deterministic pseudo-random offsets that decay over the shot.
            k = (i * 2654435761 + seed * 40503) & 0xFFFF
            dx = ((k & 0xFF) / 255 - 0.5) * 2 * shake_px * (1 - t)
            dy = ((k >> 8) / 255 - 0.5) * 2 * shake_px * (1 - t)
            out.append(_place(img_w / 2 + dx, img_h / 2 + dy, w, h, img_w, img_h))
        else:
            out.append(_place(img_w / 2, img_h / 2, full_w, full_h, img_w, img_h))
    return out
