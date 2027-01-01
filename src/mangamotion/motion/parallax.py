"""2.5D parallax from a depth map: the default motion for most shots.

The panel is split into depth layers (far to near). The far layer is the whole panel, so
nothing behind a moving layer is ever empty; nearer layers are cut out with feathered
alpha and slide further than the layers behind them as the shot plays. A segmentation
mask (SAM 2, box-prompted from the near depth region) sharpens the nearest layer's edge
when it is available. The camera move (pan, zoom, shake) is applied after, by the
renderer. CPU only (NumPy and Pillow).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL.Image import Image

Array = Any


@dataclass(frozen=True)
class ParallaxParams:
    layers: int = 3
    travel: float = 0.025  # nearest layer moves this share of the width over the shot
    feather_px: float = 2.0
    overscan: float = 1.04  # the far layer is scaled up a little so its own move never shows an edge


def layer_masks(depth: Array, n: int, fg_mask: Array | None = None) -> list[Array]:
    """Bool masks for layers 1..n-1 (layer 0, the far one, is the whole image). Nearer = larger depth."""
    import numpy as np

    d: Array = np.asarray(depth, dtype=np.float32)
    masks = []
    for k in range(1, n):
        q = float(np.quantile(d, 1.0 - (n - k) / (n + 1)))
        masks.append(d >= q)
    if fg_mask is not None and masks:
        fg: Array = np.asarray(fg_mask, dtype=bool)
        if fg.shape == d.shape and fg.any():
            masks[-1] = fg
    return masks


class ParallaxRig:
    """Precomputed layers for one panel; ``frame(t)`` gives the composited image at time t in [0, 1]."""

    def __init__(self, image: Image, depth: Array, fg_mask: Array | None = None, params: ParallaxParams | None = None) -> None:
        import numpy as np
        from PIL import Image as PILImage
        from PIL import ImageFilter

        self.p = params or ParallaxParams()
        self.base = image.convert("RGB")
        w, h = self.base.size
        d: Array = np.asarray(depth, dtype=np.float32)
        if d.shape != (h, w):
            d = np.asarray(PILImage.fromarray(d).resize((w, h), PILImage.Resampling.BILINEAR), dtype=np.float32)
        self.layers: list[Image] = []
        for mask in layer_masks(d, max(1, self.p.layers), fg_mask):
            alpha = PILImage.fromarray(mask.astype(np.uint8) * 255)
            if self.p.feather_px > 0:
                alpha = alpha.filter(ImageFilter.GaussianBlur(self.p.feather_px))
            layer = self.base.convert("RGBA")
            layer.putalpha(alpha)
            self.layers.append(layer)

    def frame(self, t: float, direction: float = 1.0) -> Image:
        from PIL import Image as PILImage

        w, h = self.base.size
        n = len(self.layers) + 1
        shift = (min(1.0, max(0.0, t)) - 0.5) * self.p.travel * w * direction
        # Far layer: a slight overscan and a small move, so it reads as distant.
        s = self.p.overscan
        far_dx = shift / max(1, n)
        far = self.base.transform(
            (w, h),
            PILImage.Transform.AFFINE,
            (1 / s, 0, (w - w / s) / 2 - far_dx / s, 0, 1 / s, (h - h / s) / 2),
            resample=PILImage.Resampling.BILINEAR,
        ).convert("RGBA")
        for k, layer in enumerate(self.layers, start=2):
            dx = shift * k / n
            moved = layer.transform(
                (w, h), PILImage.Transform.AFFINE, (1, 0, -dx, 0, 1, 0), resample=PILImage.Resampling.BILINEAR
            )
            far = PILImage.alpha_composite(far, moved)
        return far.convert("RGB")


def foreground_box(depth: Array, share: float = 0.2) -> tuple[float, float, float, float] | None:
    """Box around the nearest ``share`` of pixels: the SAM 2 prompt for the foreground layer."""
    import numpy as np

    d: Array = np.asarray(depth, dtype=np.float32)
    near = d >= float(np.quantile(d, 1.0 - share))
    ys, xs = np.nonzero(near)
    if ys.size == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
