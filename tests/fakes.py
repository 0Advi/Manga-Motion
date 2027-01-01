"""Tiny deterministic stand-ins for every model role, so the model stages run in CI on CPU."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from mangamotion.backends.engines import Detection, VoiceReference
from mangamotion.demo import make_page

PAGE_W, PAGE_H = 600, 850


def demo_pages(n: int = 3) -> list[tuple[Any, list[Detection]]]:
    out = []
    for i in range(n):
        boxes: list[Detection] = []
        out.append((np.asarray(make_page(i, PAGE_W, PAGE_H, None, boxes)), boxes))
    return out


class FakeDetector:
    """Returns the demo generator's own ground truth for whichever demo page it is shown."""

    def __init__(self, pages: list[tuple[Any, list[Detection]]]) -> None:
        self.pages = pages
        self.calls = 0

    def detect(self, image: Any) -> list[Detection]:
        self.calls += 1
        for arr, boxes in self.pages:
            if arr.shape == image.shape and np.array_equal(arr, image):
                return list(boxes)
        return []


class FakeCharacterDetector:
    """The demo generator's own person and head boxes, for whichever demo page it is shown."""

    def __init__(self, pages: list[tuple[Any, list[Detection]]], label: str = "person") -> None:
        self.pages = pages
        self.label = label

    def detect(self, image: Any) -> list[Detection]:
        for arr, boxes in self.pages:
            if arr.shape == image.shape and np.array_equal(arr, image):
                return [b for b in boxes if b.label == self.label]
        return []


class FakeEmbedder:
    """A small grey thumbnail as the feature, cosine distance as the metric: enough to tell the demo cast apart."""

    threshold = 0.2

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, crops: list[Any]) -> list[Any]:
        from PIL import Image

        self.calls += 1
        out = []
        for c in crops:
            thumb = np.asarray(Image.fromarray(np.asarray(c)).convert("L").resize((12, 24)), dtype=np.float32)
            out.append((thumb - thumb.mean()).ravel())
        return out

    def differences(self, features: list[Any]) -> Any:
        from mangamotion.cast.detect import cosine_differences

        return cosine_differences(features)


class FakeOcr:
    def read(self, crops: list[Any]) -> list[tuple[str, float]]:
        out = []
        for c in crops:
            ink = int((np.asarray(c) < 128).sum())
            out.append((f"台詞{ink % 997}", 0.9))
        return out


class FakeLlm:
    """Answers translation and director schemas. ``drop`` ids are left out of the first translation reply."""

    def __init__(self, drop: int = 0, injection: str | None = None, speaker_pick: str = "unsure") -> None:
        self.drop = drop
        self.speaker_pick = speaker_pick
        self.calls: list[str] = []
        self.injection = injection

    def generate_json(self, system: str, prompt: str, schema: dict[str, Any], *, seed: int, max_tokens: int) -> Any:
        self.calls.append(prompt)
        props = schema["properties"]
        if "lines" in props and "speaker" in props["lines"]["items"]["properties"]:
            ids = props["lines"]["items"]["properties"]["id"]["enum"]
            return {"lines": [{"id": i, "speaker": self.speaker_pick} for i in ids]}
        if "lines" in props:
            ids = props["lines"]["items"]["properties"]["id"]["enum"]
            keep = ids[self.drop :] if len(self.calls) == 1 else ids
            return {"lines": [{"id": i, "translation": f"Line {i}.", "emotion": "neutral"} for i in keep]}
        if "shots" in props:
            ids = props["shots"]["items"]["properties"]["panel"]["enum"]
            shots = [{"panel": p, "camera": "zoom", "mood": "calm", "motion_score": 1} for p in ids[1:]]
            shots.append({"panel": ids[0], "camera": "spin", "mood": "calm", "motion_score": 9})  # invalid: falls back to rules
            return {"shots": shots}
        return {"en": "The cat lit the lamp."}


class FakeInpainter:
    def inpaint(self, image: Any, mask: Any) -> Any:
        out = np.array(image, copy=True)
        fill = out[~mask].mean(axis=0) if (~mask).any() else 255
        out[mask] = fill
        return out


class FakeDepth:
    def depth(self, image: Any) -> Any:
        h, w = image.shape[:2]
        return np.tile(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (1, w))  # bottom is nearer


class FakeSegmenter:
    def segment(self, image: Any, boxes: list[tuple[float, float, float, float]]) -> list[Any]:
        h, w = image.shape[:2]
        out = []
        for x0, y0, x1, y1 in boxes:
            m = np.zeros((h, w), dtype=bool)
            m[int(y0) : int(y1), int(x0) : int(x1)] = True
            out.append(m)
        return out


RATE = 24000


def _tone(freq: float, seconds: float, rate: int = RATE) -> Any:
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * math.pi * freq * t)).astype(np.float32)


class FakeDesigner:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def design(self, text: str, instruct: str, language: str) -> tuple[Any, int]:
        self.calls.append(instruct)
        freq = 150 + int(hashlib.sha256(instruct.encode()).hexdigest()[:4], 16) % 300
        return _tone(freq, 1.2), RATE


class FakeSpeaker:
    def speak(self, reference: VoiceReference, texts: list[str], language: str) -> tuple[list[Any], int]:
        return [_tone(220, 0.4 + 0.03 * len(t)) for t in texts], RATE


class FakeMarker:
    """Writes the payload into the sign of the first 16 samples; ``broken`` reads back a wrong payload."""

    sample_rate = 16000

    def __init__(self, broken: bool = False) -> None:
        self.broken = broken

    def embed(self, audio: Any, sample_rate: int, payload: int, bits: int) -> Any:
        out = np.array(audio, dtype=np.float32, copy=True)
        for i in range(bits):
            bit = (payload >> (bits - 1 - i)) & 1
            out[i] = 0.001 if bit else -0.001
        return out

    def detect(self, audio: Any, sample_rate: int, bits: int) -> tuple[float, int]:
        value = 0
        for i in range(bits):
            value = (value << 1) | (1 if audio[i] > 0 else 0)
        return 0.99, value ^ 1 if self.broken else value


def all_engines(pages: list[tuple[Any, list[Detection]]] | None = None) -> dict[str, Any]:
    pages = pages or demo_pages()
    return {
        "text_detector": FakeDetector(pages),
        "character_detector": FakeCharacterDetector(pages, "person"),
        "head_detector": FakeCharacterDetector(pages, "head"),
        "character_embedder": FakeEmbedder(),
        "ocr": FakeOcr(),
        "llm": FakeLlm(),
        "inpaint": FakeInpainter(),
        "depth": FakeDepth(),
        "segment": FakeSegmenter(),
        "voice_design": FakeDesigner(),
        "voice_clone": FakeSpeaker(),
        "watermark": FakeMarker(),
    }
