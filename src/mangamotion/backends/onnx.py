"""ONNX Runtime adapters: LaMa inpainting, anime person and head detection, CCIP (no torch needed, CPU works too)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mangamotion.backends.engines import Detection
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


def _session(model: LockedModel, directory: Path, device: str, suffix: str) -> Any:
    import onnxruntime as ort

    weights = [f.path for f in model.files if f.path.endswith(suffix)]
    if len(weights) != 1:
        raise ValueError(f"{model.id}: expected exactly one {suffix} file in the lock, found {weights}")
    available = set(ort.get_available_providers())
    providers = ["CUDAExecutionProvider"] if device != "cpu" and "CUDAExecutionProvider" in available else []
    return ort.InferenceSession(str(directory / weights[0]), providers=[*providers, "CPUExecutionProvider"]), weights[0]


def _nms(boxes: Array, scores: Array, iou: float) -> list[int]:
    import numpy as np

    order = scores.argsort()[::-1]
    keep: list[int] = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        ratio = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        order = order[1:][ratio <= iou]
    return keep


class YoloOnnxDetector:
    """A deepghs YOLO export (anime person or head detection): ``images`` in, ``output0`` out.

    The class names and input size live in the ONNX metadata (``names``, ``imgsz``), read with
    ``ast.literal_eval`` only. ``model_type.json`` says whether the head is YOLOv8 (NMS here),
    end-to-end (boxes already final) or RT-DETR (normalised boxes). Pre- and post-processing
    follow dghs-imgutils 0.19 (MIT).
    """

    def __init__(self, model: LockedModel, directory: Path, device: str = "auto", threshold: float | None = None) -> None:
        import ast
        import json

        self.session, weights = _session(model, directory, device, "model.onnx")
        meta = self.session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(meta.get("names", "{0: 'person'}"))
        self.labels = [str(names[i]) for i in range(len(names))]
        size = json.loads(meta["imgsz"]) if "imgsz" in meta else [640, 640]
        self.size = (int(size[0]), int(size[1])) if isinstance(size, list) else (int(size), int(size))
        folder = directory / Path(weights).parent
        kind = folder / "model_type.json"
        self.kind = json.loads(kind.read_text(encoding="utf-8")).get("model_type", "yolo") if kind.is_file() else "yolo"
        found = folder / "threshold.json"
        default = json.loads(found.read_text(encoding="utf-8")).get("threshold") if found.is_file() else None
        self.threshold = float(threshold if threshold is not None else default if default is not None else 0.3)
        self.iou = 0.7

    def detect(self, image: Array) -> list[Detection]:
        import numpy as np
        from PIL import Image

        img = Image.fromarray(np.asarray(image)).convert("RGB")
        old_w, old_h = img.size
        new_h, new_w = self.size
        data = np.asarray(img.resize((new_w, new_h)), dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.session.run(["output0"], {"images": data})[0][0]
        if self.kind == "rtdetr":
            out = out.transpose(1, 0)
            sx, sy = float(old_w), float(old_h)
            boxes, scores = out[:4].T, out[4:].T
            boxes = np.stack(
                [
                    boxes[:, 0] - boxes[:, 2] / 2,
                    boxes[:, 1] - boxes[:, 3] / 2,
                    boxes[:, 0] + boxes[:, 2] / 2,
                    boxes[:, 1] + boxes[:, 3] / 2,
                ],
                axis=1,
            )
        elif out.shape[-1] == 6:  # end-to-end: x0, y0, x1, y1, score, class
            sx, sy = old_w / new_w, old_h / new_h
            boxes, scores = out[:, :4], np.eye(len(self.labels), dtype=np.float32)[out[:, 5].astype(int)] * out[:, 4:5]
        else:  # YOLOv8: (4 + classes) x boxes, centre format
            sx, sy = old_w / new_w, old_h / new_h
            boxes, scores = out[:4].T, out[4:].T
            boxes = np.stack(
                [
                    boxes[:, 0] - boxes[:, 2] / 2,
                    boxes[:, 1] - boxes[:, 3] / 2,
                    boxes[:, 0] + boxes[:, 2] / 2,
                    boxes[:, 1] + boxes[:, 3] / 2,
                ],
                axis=1,
            )
        best = scores.max(axis=1)
        keep = best > self.threshold
        boxes, scores, best = boxes[keep], scores[keep], best[keep]
        if not len(boxes):
            return []
        found = []
        for i in _nms(boxes, best, self.iou):
            x0, y0, x1, y1 = (float(v) for v in boxes[i])
            x0, x1 = max(0.0, min(old_w, x0 * sx)), max(0.0, min(old_w, x1 * sx))
            y0, y1 = max(0.0, min(old_h, y0 * sy)), max(0.0, min(old_h, y1 * sy))
            if x1 - x0 >= 1 and y1 - y0 >= 1:
                found.append(Detection(self.labels[int(scores[i].argmax())], x0, y0, x1 - x0, y1 - y0, float(best[i])))
        return found

    def close(self) -> None:
        self.session = None


class CcipOnnx:
    """CCIP character features (deepghs/ccip_onnx): ``model_feat.onnx`` and ``model_metrics.onnx``.

    Features come from a 384x384 crop normalised with the CLIP mean and std; the metric model
    turns N features into an NxN difference matrix, and ``metrics.json`` holds the threshold at
    which two crops are the same character (about 0.18 for the default model).
    """

    MEAN = (0.48145466, 0.4578275, 0.40821073)
    STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, model: LockedModel, directory: Path, device: str = "auto", size: int = 384) -> None:
        import json

        self.feat, feat_path = _session(model, directory, device, "model_feat.onnx")
        self.metric, _ = _session(model, directory, device, "model_metrics.onnx")
        metrics = directory / Path(feat_path).parent / "metrics.json"
        self.threshold = float(json.loads(metrics.read_text(encoding="utf-8"))["threshold"]) if metrics.is_file() else 0.18
        self.size = size

    def embed(self, crops: list[Array]) -> list[Array]:
        import numpy as np
        from PIL import Image

        if not crops:
            return []
        mean = np.asarray(self.MEAN, dtype=np.float32)[:, None, None]
        std = np.asarray(self.STD, dtype=np.float32)[:, None, None]
        out: list[Array] = []
        for i in range(0, len(crops), 16):
            batch = []
            for c in crops[i : i + 16]:
                img = Image.fromarray(np.asarray(c)).convert("RGB").resize((self.size, self.size), Image.BILINEAR)
                batch.append((np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0 - mean) / std)
            feats = self.feat.run(["output"], {"input": np.stack(batch).astype(np.float32)})[0]
            out += [f.astype(np.float32) for f in feats]
        return out

    def differences(self, features: list[Array]) -> Array:
        import numpy as np

        if not features:
            return np.zeros((0, 0), dtype=np.float32)
        return self.metric.run(["output"], {"input": np.stack(features).astype(np.float32)})[0]

    def close(self) -> None:
        self.feat = None
        self.metric = None
