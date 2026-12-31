"""LaMa inpainting through ONNX Runtime (no torch needed, runs on CPU too)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mangamotion.core.lock import LockedModel

Array = Any


class LamaOnnx:
    """A 512x512 LaMa export: inputs ``image`` (1x3xHxW, 0..1) and ``mask`` (1x1xHxW, 0 or 1)."""

    def __init__(self, model: LockedModel, directory: Path, device: str = "auto") -> None:
        import onnxruntime as ort

        weights = [f.path for f in model.files if f.path.endswith(".onnx")]
        if len(weights) != 1:
            raise ValueError(f"{model.id}: expected exactly one ONNX file in the lock, found {weights}")
        available = set(ort.get_available_providers())
        providers = ["CUDAExecutionProvider"] if device != "cpu" and "CUDAExecutionProvider" in available else []
        self.session = ort.InferenceSession(str(directory / weights[0]), providers=[*providers, "CPUExecutionProvider"])
        names = [i.name for i in self.session.get_inputs()]
        self.mask_name = next((n for n in names if "mask" in n.lower()), names[-1])
        self.image_name = next(n for n in names if n != self.mask_name)

    def inpaint(self, image: Array, mask: Array) -> Array:
        import numpy as np

        img = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        m: Array = np.asarray(mask, dtype=np.float32)[None, None]
        out = self.session.run(None, {self.image_name: img, self.mask_name: m})[0][0].transpose(1, 2, 0)
        if float(out.max()) <= 1.5:  # some exports return 0..1, others 0..255
            out = out * 255.0
        return np.clip(out, 0, 255).astype(np.uint8)

    def close(self) -> None:
        self.session = None
