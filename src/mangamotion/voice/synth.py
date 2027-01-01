"""Designed voices, line synthesis and the watermark on every line.

Design then clone: each registered ``designed`` voice is invented once from its text
description by Qwen3-TTS VoiceDesign, speaking a fixed reference sentence. That clip is
frozen (it is cached by hash) and every later line is spoken by the Base model from it, so
the voice stays the same across the episode. Nothing here can take a real person's voice:
the reference always comes from the designer, unless the registry holds a ``consented``
voice with its recorded clip, which Phase 1 does not.

Every line then gets an AudioSeal watermark whose 16-bit payload is the voice's registry
payload, and the watermark is read back; a line that does not decode to its own payload
fails the stage instead of shipping unmarked.

Each line is spoken by its character's voice, as Gate 1 decided (the cast file gives every
character a designed voice, or a registry voice by id). Narration uses the narrator. A
line with no known speaker falls back to alternating between the registry's dialogue
voices within its panel, which suits the common two-person exchange.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mangamotion.backends.engines import LANGUAGE_NAMES, VoiceDesigner, VoiceReference, VoiceSpeaker, Watermarker
from mangamotion.core.contracts import TextKind, VoiceAsset, VoiceOrigin
from mangamotion.voice.registry import VoiceRegistry, VoiceRegistryError, lint_description

Array = Any
WATERMARK_BITS = 16
CAST_PREFIX = "cast-"  # voices made at Gate 1 for one character; never used as a fallback for other lines
REFERENCE_TEXT = {
    "en": "The rain stopped just before dawn, and for a moment the whole street was quiet enough to hear the river.",
    "ja": "夜明け前に雨がやんで、しばらくのあいだ、川の音が聞こえるほど街が静かになった。",
}


class WatermarkError(Exception):
    """A line's watermark did not read back as its voice's payload."""


@dataclass(frozen=True)
class Line:
    line_id: str
    panel_id: str
    kind: TextKind
    text: str
    emotion: str = "neutral"


def assign_voices(
    lines: Sequence[Line],
    registry: VoiceRegistry,
    narrator_id: str = "narrator",
    cast_voices: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """line_id -> voice id. SFX lines are not voiced; ``cast_voices`` (line_id -> voice id) wins over the fallback."""
    chosen = cast_voices or {}
    dialogue = sorted(v.id for v in registry.voices.values() if "dialogue" in v.allowed_uses and not v.id.startswith(CAST_PREFIX))
    if narrator_id not in registry.voices:
        raise VoiceRegistryError(f"the registry has no {narrator_id!r} voice")
    if not dialogue:
        dialogue = [narrator_id]
    out: dict[str, str] = {}
    turn: dict[str, int] = {}
    for line in lines:
        if line.kind is TextKind.SFX:
            continue
        if line.kind is TextKind.NARRATION:
            out[line.line_id] = narrator_id
            continue
        if line.line_id in chosen:
            out[line.line_id] = registry.get(chosen[line.line_id]).id
            continue
        n = turn.get(line.panel_id, 0)
        out[line.line_id] = dialogue[n % len(dialogue)]
        turn[line.panel_id] = n + 1
    return out


def check_voice(voice: VoiceAsset) -> None:
    if voice.origin is VoiceOrigin.CONSENTED:
        raise VoiceRegistryError(f"{voice.id}: consented voices need the consent slot, which is not built yet")
    if voice.origin is not VoiceOrigin.DESIGNED:
        raise VoiceRegistryError(f"{voice.id}: only designed voices are synthesised so far, not {voice.origin.value}")
    problems = lint_description(voice.description)
    if problems:
        raise VoiceRegistryError(f"{voice.id}: {problems[0]}")


def design_reference(designer: VoiceDesigner, voice: VoiceAsset, language: str) -> VoiceReference:
    check_voice(voice)
    text = REFERENCE_TEXT.get(language, REFERENCE_TEXT["en"])
    audio, rate = designer.design(text, voice.description, LANGUAGE_NAMES.get(language, language))
    return VoiceReference(audio=audio, sample_rate=rate, text=text)


def payload_bits(payload: int, bits: int = WATERMARK_BITS) -> list[int]:
    if not 0 <= payload < 2**bits:
        raise ValueError(f"payload {payload} does not fit in {bits} bits")
    return [(payload >> (bits - 1 - i)) & 1 for i in range(bits)]


def bits_payload(bits: Sequence[int]) -> int:
    value = 0
    for b in bits:
        value = (value << 1) | (1 if b else 0)
    return value


def watermark_line(marker: Watermarker, audio: Array, rate: int, payload: int, min_prob: float = 0.8) -> tuple[Array, float]:
    marked = marker.embed(audio, rate, payload, WATERMARK_BITS)
    prob, decoded = marker.detect(marked, rate, WATERMARK_BITS)
    if prob < min_prob or decoded != payload:
        raise WatermarkError(f"watermark read back as payload {decoded} with p={prob:.2f}, expected {payload}")
    return marked, prob


def speak_lines(
    speaker: VoiceSpeaker, reference: VoiceReference, texts: list[str], language: str, batch: int = 8
) -> tuple[list[Array], int]:
    out: list[Array] = []
    rate = 0
    for i in range(0, len(texts), batch):
        wavs, rate = speaker.speak(reference, texts[i : i + batch], LANGUAGE_NAMES.get(language, language))
        out += list(wavs)
    return out, rate
