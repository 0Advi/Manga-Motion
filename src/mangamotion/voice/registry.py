"""The voice registry: the only voices the TTS stage may use.

``voices/registry.toml`` lists every VoiceAsset. TTS asks the registry for a voice by id and
gets an error for anything unregistered. Before a voice is accepted its description is linted:
a voice is designed from words like "warm, low, tired", never from a real person, so phrases
that point at a person ("sounds like", "voice of", "impression of", a named actor) are refused.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from mangamotion.core.contracts import VoiceAsset, VoiceOrigin

_IMPERSONATION = [
    r"\bsounds?\s+(?:just\s+)?like\b",
    r"\bvoice\s+of\b",
    r"\bimpression\s+of\b",
    r"\bimpersonat",
    r"\bin\s+the\s+style\s+of\b",
    r"\bsame\s+(?:voice|voice\s+actor|va|seiyuu)\b",
    r"\bclone\b",
    r"\bmimic",
    r"\bseiyuu\b",
    r"\bvoice\s+actor\b",
    r"\bvoiced\s+by\b",
    r"\bcv\s*[:.]",  # credit notation used for Japanese voice actors
]
_IMPERSONATION_RE = re.compile("|".join(_IMPERSONATION), re.IGNORECASE)


def lint_description(description: str, denylist: frozenset[str] = frozenset()) -> list[str]:
    """Problems with a voice description: phrases that point at a real person, or a denylisted name."""
    problems = []
    match = _IMPERSONATION_RE.search(description)
    if match:
        problems.append(f"describes a real person's voice ({match.group(0)!r}); describe the sound instead")
    lowered = description.lower()
    for name in sorted(denylist):
        if name and name.lower() in lowered:
            problems.append(f"names {name!r}, who is on the denylist")
    return problems


class VoiceRegistryError(Exception):
    pass


@dataclass
class VoiceRegistry:
    voices: dict[str, VoiceAsset] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def get(self, voice_id: str) -> VoiceAsset:
        if voice_id not in self.voices:
            raise VoiceRegistryError(f"voice {voice_id!r} is not in the registry; TTS only uses registered voices")
        return self.voices[voice_id]

    def check_script(self, voice_id: str, text: str) -> list[str]:
        """Per-voice content rules (some presets ban certain content), checked before synthesis."""
        voice = self.get(voice_id)
        lowered = text.lower()
        return [f"{voice_id}: line breaks the rule {rule!r}" for rule in voice.content_rules if rule.lower() in lowered]


def with_voices(registry: VoiceRegistry, extra: list[VoiceAsset], denylist: frozenset[str] = frozenset()) -> VoiceRegistry:
    """The registry plus voices made at Gate 1, held to the same rules (lint, unique ids and payloads)."""
    merged = VoiceRegistry(voices=dict(registry.voices), problems=list(registry.problems))
    payloads = {v.watermark_payload: v.id for v in registry.voices.values()}
    for voice in extra:
        where = f"voice {voice.id!r}"
        if voice.id in merged.voices:
            merged.problems.append(f"{where}: id is already in the registry")
        if voice.watermark_payload in payloads:
            merged.problems.append(f"{where}: watermark payload {voice.watermark_payload} is already used")
        if voice.origin is not VoiceOrigin.DESIGNED:
            merged.problems.append(f"{where}: voices made at Gate 1 must be designed")
        merged.problems += [f"{where}: {p}" for p in lint_description(voice.description, denylist)]
        payloads[voice.watermark_payload] = voice.id
        merged.voices[voice.id] = voice
    return merged


def parse_registry(text: str, denylist: frozenset[str] = frozenset()) -> VoiceRegistry:
    registry = VoiceRegistry()
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        registry.problems.append(f"not valid TOML: {exc}")
        return registry
    payloads: dict[int, str] = {}
    for raw in data.get("voice", []):
        try:
            voice = VoiceAsset.model_validate(raw)
        except ValidationError as exc:
            registry.problems.append(f"voice {raw.get('id', '?')!r}: {exc.errors()[0]['msg']}")
            continue
        where = f"voice {voice.id!r}"
        if voice.id in registry.voices:
            registry.problems.append(f"{where}: id is used twice")
        if voice.watermark_payload in payloads:
            registry.problems.append(
                f"{where}: watermark payload {voice.watermark_payload} is already used by {payloads[voice.watermark_payload]!r}"
            )
        payloads[voice.watermark_payload] = voice.id
        if voice.origin is not VoiceOrigin.CONSENTED:
            registry.problems += [f"{where}: {p}" for p in lint_description(voice.description, denylist)]
        if voice.origin is VoiceOrigin.PRESET and not voice.credit_text:
            registry.problems.append(f"{where}: a preset voice needs its credit text")
        registry.voices[voice.id] = voice
    return registry


def load_registry(path: Path, denylist: frozenset[str] = frozenset()) -> VoiceRegistry:
    if not path.is_file():
        return VoiceRegistry(problems=[f"{path} not found"])
    return parse_registry(path.read_text(encoding="utf-8"), denylist)
