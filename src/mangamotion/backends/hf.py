"""Transformers adapters: the text detector, Japanese OCR, depth and SAM 2.

Every loader reads from the verified model directory only (``local_files_only``), insists
on safetensors (``use_safetensors``) and never runs repository code
(``trust_remote_code=False``). The pickle refusal in ``models.lock`` is the first line;
these flags are the second. T4s have no bfloat16, so CUDA runs in float16.

Imported only on a GPU machine with the ``gpu`` extra installed; CI never imports it.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from mangamotion.backends.engines import Detection
from mangamotion.core.lock import LockedModel

Array = Any
SAFE = {"local_files_only": True, "use_safetensors": True, "trust_remote_code": False}


def _torch() -> Any:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the lock already fetched everything; never reach the Hub from here
    import torch

    return torch


def pick_device(device: str) -> str:
    torch = _torch()
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class _Base:
    def __init__(self, model: LockedModel, directory: Path, device: str = "auto") -> None:
        self.torch = _torch()
        self.model_info = model
        self.directory = directory
        self.device = pick_device(device)
        self.dtype = self.torch.float16 if self.device.startswith("cuda") else self.torch.float32

    def close(self) -> None:
        for name in ("model", "processor", "tokenizer"):
            if hasattr(self, name):
                setattr(self, name, None)


def _pil(image: Array, mode: str = "RGB") -> Any:
    import numpy as np
    from PIL import Image

    return Image.fromarray(np.asarray(image)).convert(mode)


class RtDetrTextDetector(_Base):
    """ogkalu/comic-text-and-bubble-detector (RT-DETR-v2): bubbles, text in bubbles, free text."""

    def __init__(self, model: LockedModel, directory: Path, device: str = "auto", threshold: float = 0.3) -> None:
        super().__init__(model, directory, device)
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForObjectDetection.from_pretrained(directory, **SAFE).to(self.device, self.dtype).eval()
        self.threshold = threshold

    def detect(self, image: Array) -> list[Detection]:
        img = _pil(image)
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_object_detection(
            outputs, target_sizes=[(img.height, img.width)], threshold=self.threshold
        )[0]
        labels = self.model.config.id2label
        out = []
        for score, label, box in zip(result["scores"].tolist(), result["labels"].tolist(), result["boxes"].tolist(), strict=True):
            x0, y0, x1, y1 = box
            out.append(Detection(str(labels[int(label)]), x0, y0, x1 - x0, y1 - y0, float(score)))
        return out


def _clean_ocr(text: str) -> str:
    """manga-ocr's post-processing: the tokenizer puts spaces between characters, and dot runs vary."""
    import re

    text = "".join(text.split())
    text = text.replace("…", "...")
    return re.sub(r"[・.]{2,}", lambda m: "." * len(m.group(0)), text)


class MangaOcr(_Base):
    """A manga-ocr style vision encoder-decoder (charspot v2, or manga-ocr-base), from safetensors or ONNX."""

    def __init__(self, model: LockedModel, directory: Path, device: str = "auto", max_length: int = 300) -> None:
        super().__init__(model, directory, device)
        from transformers import AutoTokenizer

        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        files = {f.path for f in model.files}
        self.onnx = any(p.endswith("encoder_model.onnx") for p in files)
        if self.onnx:
            import onnxruntime as ort

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"] if self.device.startswith("cuda") else ["CPUExecutionProvider"]
            )
            enc = next(p for p in files if p.endswith("encoder_model.onnx"))
            dec = next(p for p in files if p.endswith("decoder_model.onnx"))
            self.encoder = ort.InferenceSession(str(directory / enc), providers=providers)
            self.decoder = ort.InferenceSession(str(directory / dec), providers=providers)
            self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            self.pre = json.loads((directory / "preprocessor_config.json").read_text(encoding="utf-8"))
        else:
            from transformers import AutoImageProcessor, VisionEncoderDecoderModel

            self.processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
            self.model = VisionEncoderDecoderModel.from_pretrained(directory, **SAFE).to(self.device, self.dtype).eval()

    def read(self, crops: list[Array]) -> list[tuple[str, float]]:
        images = [_pil(c, "L").convert("RGB") for c in crops]
        if not images:
            return []
        return [self._read_onnx(img) for img in images] if self.onnx else self._read_hf(images)

    def _read_hf(self, images: list[Any]) -> list[tuple[str, float]]:
        torch = self.torch
        pixels = self.processor(images, return_tensors="pt").pixel_values.to(self.device, self.dtype)
        with torch.inference_mode():
            out = self.model.generate(pixels, max_length=self.max_length, output_scores=True, return_dict_in_generate=True)
        scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        results = []
        pad = self.model.config.pad_token_id
        for seq, logp in zip(out.sequences, scores, strict=True):
            tokens = seq[1:]
            keep = tokens != pad if pad is not None else torch.ones_like(tokens, dtype=torch.bool)
            mean = float(logp[keep[: logp.shape[0]]].float().mean()) if keep.any() else -math.inf
            text = _clean_ocr(self.tokenizer.decode(seq, skip_special_tokens=True))
            results.append((text, math.exp(mean) if math.isfinite(mean) else 0.0))
        return results

    def _read_onnx(self, image: Any) -> tuple[str, float]:
        import numpy as np

        size = self.pre.get("size", {"height": 224, "width": 224})
        h, w = (size["height"], size["width"]) if isinstance(size, dict) else (size, size)
        arr = np.asarray(image.resize((w, h)), dtype=np.float32) * float(self.pre.get("rescale_factor", 1 / 255))
        mean = np.asarray(self.pre.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
        std = np.asarray(self.pre.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32)
        pixels = ((arr - mean) / std).transpose(2, 0, 1)[None]
        enc_name = self.encoder.get_inputs()[0].name
        hidden = self.encoder.run(None, {enc_name: pixels})[0]
        start = self.config.get("decoder_start_token_id") or self.config.get("decoder", {}).get("bos_token_id", 2)
        eos = self.config.get("eos_token_id") or self.config.get("decoder", {}).get("eos_token_id", 3)
        ids = [int(start)]
        logps = []
        for _ in range(self.max_length):
            logits = self.decoder.run(None, {"input_ids": np.asarray([ids], dtype=np.int64), "encoder_hidden_states": hidden})[0][
                0, -1
            ]
            logits = logits - logits.max()
            probs = np.exp(logits) / np.exp(logits).sum()
            nxt = int(probs.argmax())
            if nxt == int(eos):
                break
            logps.append(math.log(max(1e-12, float(probs[nxt]))))
            ids.append(nxt)
        text = _clean_ocr(self.tokenizer.decode(ids, skip_special_tokens=True))
        return text, math.exp(sum(logps) / len(logps)) if logps else 0.0


class DepthAnything(_Base):
    """Depth-Anything-V2-Small (Apache-2.0; the larger sizes are non-commercial and not used)."""

    def __init__(self, model: LockedModel, directory: Path, device: str = "auto") -> None:
        super().__init__(model, directory, device)
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForDepthEstimation.from_pretrained(directory, **SAFE).to(self.device, self.dtype).eval()

    def depth(self, image: Array) -> Array:
        torch = self.torch
        img = _pil(image)
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            pred = self.model(**inputs).predicted_depth
        pred = torch.nn.functional.interpolate(
            pred[:, None].float(), size=(img.height, img.width), mode="bicubic", align_corners=False
        )
        return pred[0, 0].cpu().numpy().astype("float32")  # relative inverse depth: larger = nearer


class Sam2BoxSegmenter(_Base):
    """SAM 2.1 prompted with boxes, to give the nearest parallax layer a clean edge."""

    def __init__(self, model: LockedModel, directory: Path, device: str = "auto") -> None:
        super().__init__(model, directory, device)
        from transformers import Sam2Model, Sam2Processor

        self.processor = Sam2Processor.from_pretrained(directory, local_files_only=True)
        self.model = Sam2Model.from_pretrained(directory, **SAFE).to(self.device, self.dtype).eval()

    def segment(self, image: Array, boxes: list[tuple[float, float, float, float]]) -> list[Array]:
        torch = self.torch
        if not boxes:
            return []
        img = _pil(image)
        inputs = self.processor(images=img, input_boxes=[[list(b) for b in boxes]], return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            outputs = self.model(**inputs, multimask_output=False)
        masks = self.processor.post_process_masks(outputs.pred_masks.float().cpu(), inputs["original_sizes"].cpu())[0]
        return [m.reshape(m.shape[-2], m.shape[-1]).numpy().astype(bool) for m in masks]
