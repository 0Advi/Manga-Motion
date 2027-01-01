"""What each model stage asks of a model, as small typed protocols.

Stages depend on these, never on torch, transformers or llama.cpp directly. The real
adapters in this package implement them on a GPU; the tests implement them with tiny
deterministic fakes, so every stage runs in CI on CPU. Images are ``numpy`` arrays
(``uint8`` HxWx3 RGB unless stated), audio is ``float32`` mono in [-1, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

Array = Any  # numpy.ndarray; kept loose so the core does not import numpy at type-check time


@dataclass(frozen=True)
class Detection:
    label: str  # normalised: "bubble", "text_bubble", "text_free" or "panel"; character detectors: "person", "head"
    x: float
    y: float
    w: float
    h: float
    score: float


class Detector(Protocol):
    def detect(self, image: Array) -> list[Detection]: ...


class CharacterEmbedder(Protocol):
    """Appearance features for character crops (CCIP), and how different two characters look."""

    threshold: float  # differences at or below this mean "the same character"

    def embed(self, crops: list[Array]) -> list[Array]:
        """One float32 feature vector per RGB crop."""
        ...

    def differences(self, features: list[Array]) -> Array:
        """Symmetric NxN float matrix of pairwise differences (0 = identical)."""
        ...


class OcrEngine(Protocol):
    def read(self, crops: list[Array]) -> list[tuple[str, float]]:
        """Text and a confidence in [0, 1] for each crop (grayscale or RGB)."""
        ...


class JsonGenerator(Protocol):
    def generate_json(self, system: str, prompt: str, schema: dict[str, Any], *, seed: int, max_tokens: int) -> Any:
        """Return parsed JSON that the model was constrained to produce for ``schema`` (temperature 0)."""
        ...


class Inpainter(Protocol):
    def inpaint(self, image: Array, mask: Array) -> Array:
        """Fill ``mask`` (bool HxW, True = remove) in ``image``; same size out."""
        ...


class DepthEstimator(Protocol):
    def depth(self, image: Array) -> Array:
        """Relative depth, float32 HxW, larger = nearer to the camera."""
        ...


class Segmenter(Protocol):
    def segment(self, image: Array, boxes: list[tuple[float, float, float, float]]) -> list[Array]:
        """One bool HxW mask per box (x0, y0, x1, y1)."""
        ...


@dataclass(frozen=True)
class VoiceReference:
    """A frozen designed voice: a short clip and its transcript, the input of design-then-clone."""

    audio: Array
    sample_rate: int
    text: str


class VoiceDesigner(Protocol):
    def design(self, text: str, instruct: str, language: str) -> tuple[Array, int]: ...


class VoiceSpeaker(Protocol):
    def speak(self, reference: VoiceReference, texts: list[str], language: str) -> tuple[list[Array], int]: ...


class Watermarker(Protocol):
    sample_rate: int

    def embed(self, audio: Array, sample_rate: int, payload: int, bits: int) -> Array: ...

    def detect(self, audio: Array, sample_rate: int, bits: int) -> tuple[float, int]:
        """Detection probability and the decoded payload."""
        ...


LANGUAGE_NAMES = {"en": "English", "ja": "Japanese", "zh": "Chinese", "ko": "Korean", "de": "German", "fr": "French"}
