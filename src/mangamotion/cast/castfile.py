"""Gate 1: the cast file, where the user names the characters once.

``cast.toml`` sits next to the chapter. ``mangamotion cast init`` writes a draft from the
clusters the detector found and the speaker links it made: one ``[[character]]`` per
cluster with a placeholder name and a designed voice description, plus a ``[[line]]`` for
every bubble whose speaker the linker was unsure of. The user renames characters, merges
clusters that are the same person (list several under ``clusters``), drops clusters that
are not characters (``[[ignore]]``), fixes the unsure lines, writes each character's voice
as a description of a sound (never of a real person), and sets ``reviewed = true``.

The file's hash is part of the cache key of every stage after Gate 1, so editing one name
recomputes the script and the voices but never the detection or the layout.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mangamotion.cast.speakers import NARRATOR
from mangamotion.core.contracts import CastEntry, CharacterDetection, LinkMethod, SpeakerLink, VoiceAsset, VoiceOrigin
from mangamotion.core.licenses import LicenseTag
from mangamotion.voice.registry import lint_description

NONE = "none"
RESERVED = frozenset({NARRATOR, NONE, "unknown"})
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
DESIGN_ENGINE = "qwen3-tts-voicedesign@lock"
CAST_PAYLOAD_BASE = 0x100  # cast voices get watermark payloads from here up; the repo registry keeps the low ones

# Placeholder voices for a draft: descriptions of a sound, for the user to rewrite per character.
VOICE_PALETTE = (
    "Young woman, bright and quick, light mid-high pitch, curious, a little fast when excited.",
    "Young man, steady and soft-spoken, low-mid pitch, calm, slightly hesitant before questions.",
    "Girl of about ten, high and lively, quick breaths, cheerful and earnest.",
    "Older man, deep and gravelly, slow and deliberate, dry humour.",
    "Older woman, warm and husky, measured pace, kind but firm.",
    "Teenage boy, energetic, mid pitch, slightly hoarse, talks fast and loud.",
    "Young woman, cool and low, precise diction, reserved and quiet.",
    "Middle-aged man, bright tenor, cheerful, speaks in short bursts.",
)


class CastFileError(Exception):
    """The cast file cannot be read."""


class GateError(Exception):
    """Gate 1 has not been passed: the cast needs a human review before the voices are made."""


@dataclass
class CharacterSpec:
    id: str
    name: str
    clusters: list[str] = field(default_factory=list)
    voice: str | None = None  # a description: a designed voice is made from it
    voice_id: str | None = None  # or an id from voices/registry.toml
    note: str | None = None


@dataclass
class CastFile:
    reviewed: bool = False
    characters: list[CharacterSpec] = field(default_factory=list)
    ignore: list[str] = field(default_factory=list)
    lines: dict[str, str] = field(default_factory=dict)  # block id -> character id, "narrator" or "none"

    def by_id(self) -> dict[str, CharacterSpec]:
        return {c.id: c for c in self.characters}


def _strs(value: object, where: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise CastFileError(f"{where} must be a list of strings")
    return list(value)


def _opt_str(value: object, where: str) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise CastFileError(f"{where} must be a string")
    return value


def parse_cast(text: str) -> CastFile:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise CastFileError(f"not valid TOML: {exc}") from exc
    cast = CastFile(reviewed=bool(data.get("reviewed", False)))
    for i, raw in enumerate(data.get("character", [])):
        if not isinstance(raw, dict):
            raise CastFileError(f"character #{i + 1} is not a table")
        cid, name = raw.get("id"), raw.get("name")
        if not isinstance(cid, str) or not isinstance(name, str) or not name.strip():
            raise CastFileError(f"character #{i + 1} needs an id and a name")
        cast.characters.append(
            CharacterSpec(
                id=cid,
                name=name.strip(),
                clusters=_strs(raw.get("clusters"), f"character {cid!r} clusters"),
                voice=_opt_str(raw.get("voice"), f"character {cid!r} voice"),
                voice_id=_opt_str(raw.get("voice_id"), f"character {cid!r} voice_id"),
                note=_opt_str(raw.get("note"), f"character {cid!r} note"),
            )
        )
    for raw in data.get("ignore", []):
        if not isinstance(raw, dict):
            raise CastFileError("[[ignore]] entries must be tables")
        cast.ignore += _strs(raw.get("clusters"), "ignore clusters")
    for raw in data.get("line", []):
        block, speaker = (raw.get("block"), raw.get("speaker")) if isinstance(raw, dict) else (None, None)
        if not isinstance(block, str) or not isinstance(speaker, str):
            raise CastFileError("every [[line]] needs a block and a speaker")
        cast.lines[block] = speaker
    return cast


def check_cast(
    cast: CastFile, known_clusters: Sequence[str] = (), registry_ids: Sequence[str] = ()
) -> tuple[list[str], list[str]]:
    """(problems, warnings). Problems stop the run; warnings are shown and the run goes on."""
    problems: list[str] = []
    warnings: list[str] = []
    seen: dict[str, str] = {}
    owner: dict[str, str] = {}
    for c in cast.characters:
        where = f"character {c.id!r}"
        if not _ID.match(c.id) or c.id in RESERVED:
            problems.append(f"{where}: ids are lower-case letters, digits, '-' or '_', and not {sorted(RESERVED)}")
        if c.id in seen:
            problems.append(f"{where}: id is used twice")
        seen[c.id] = c.name
        if c.voice and c.voice_id:
            problems.append(f"{where}: give either voice (a description) or voice_id (a registry voice), not both")
        if c.voice:
            problems += [f"{where}: {p}" for p in lint_description(c.voice)]
        if c.voice_id and registry_ids and c.voice_id not in registry_ids:
            problems.append(f"{where}: voice_id {c.voice_id!r} is not in the voice registry")
        for cl in c.clusters:
            if cl in owner:
                problems.append(f"{where}: cluster {cl} is already given to {owner[cl]!r}")
            owner[cl] = c.id
    for cl in cast.ignore:
        if cl in owner:
            problems.append(f"cluster {cl} is both ignored and given to {owner[cl]!r}")
    if known_clusters:
        known = set(known_clusters)
        stale = sorted({cl for cl in [*owner, *cast.ignore] if cl not in known})
        if stale:
            warnings.append(
                f"clusters {', '.join(stale)} are not in this run (re-detected?); run `mangamotion cast init --update`"
            )
        loose = sorted(known - set(owner) - set(cast.ignore))
        if loose and cast.reviewed:
            warnings.append(f"clusters {', '.join(loose)} belong to no character; their lines use the fallback voices")
    valid = set(seen) | {NARRATOR, NONE}
    for block, speaker in sorted(cast.lines.items()):
        if speaker not in valid:
            problems.append(f"line {block}: speaker {speaker!r} is not a character id, 'narrator' or 'none'")
    return problems, warnings


@dataclass
class Resolution:
    """What Gate 1 decided, in the pipeline's terms."""

    reviewed: bool
    cast: list[CastEntry]
    cluster_cast: dict[str, str]  # cluster id -> cast id
    links: list[SpeakerLink]  # speakers are cast ids, "narrator" or None
    voices: list[VoiceAsset]  # designed voices made for the cast
    line_voices: dict[str, str]  # block id -> voice id, for every block with a cast speaker
    panel_characters: dict[str, list[str]]
    warnings: list[str]


def cast_voice_id(character_id: str) -> str:
    return f"cast-{character_id}"


def resolve(
    cast: CastFile,
    detections: Sequence[CharacterDetection],
    links: Sequence[SpeakerLink],
    registry_payloads: Mapping[str, int],
) -> Resolution:
    """Apply the cast file to the detector's clusters and the linker's speakers."""
    known = sorted({d.cluster_id for d in detections if d.cluster_id})
    problems, warnings = check_cast(cast, known, list(registry_payloads))
    if problems:
        raise CastFileError("; ".join(problems))
    cluster_cast = {cl: c.id for c in cast.characters for cl in c.clusters}
    used = set(registry_payloads.values())
    voices: list[VoiceAsset] = []
    voice_of: dict[str, str] = {}
    payload = CAST_PAYLOAD_BASE
    for c in sorted(cast.characters, key=lambda ch: ch.id):
        if c.voice_id:
            voice_of[c.id] = c.voice_id
            continue
        while payload in used:
            payload += 1
        description = c.voice or VOICE_PALETTE[len(voices) % len(VOICE_PALETTE)]
        vid = cast_voice_id(c.id)
        voices.append(
            VoiceAsset(
                id=vid,
                origin=VoiceOrigin.DESIGNED,
                description=description,
                engine=DESIGN_ENGINE,
                license="Apache-2.0",
                license_tag=LicenseTag.PERMISSIVE,
                watermark_payload=payload,
                allowed_uses=["dialogue"],
            )
        )
        used.add(payload)
        voice_of[c.id] = vid
    entries = [
        CastEntry(
            id=c.id, display_name=c.name, cluster_ids=sorted(c.clusters), voice_asset_id=voice_of.get(c.id), lore_note=c.note
        )
        for c in cast.characters
    ]
    ignored = set(cast.ignore)
    final: list[SpeakerLink] = []
    for link in links:
        fix = cast.lines.get(link.block_id)
        if fix is not None:
            speaker = None if fix == NONE else fix
            final.append(link.model_copy(update={"speaker": speaker, "confidence": 1.0, "method": LinkMethod.HUMAN}))
            continue
        if link.speaker is None or link.speaker == NARRATOR:
            final.append(link)
            continue
        mapped = None if link.speaker in ignored else cluster_cast.get(link.speaker)
        final.append(link.model_copy(update={"speaker": mapped, "confidence": link.confidence if mapped else 0.0}))
    line_voices = {
        link.block_id: (voice_of[link.speaker])
        for link in final
        if link.speaker and link.speaker != NARRATOR and link.speaker in voice_of
    }
    panels: dict[str, set[str]] = {}
    for det in detections:
        cid = cluster_cast.get(det.cluster_id or "")
        if cid:
            panels.setdefault(det.panel_id, set()).add(cid)
    return Resolution(
        reviewed=cast.reviewed,
        cast=entries,
        cluster_cast=cluster_cast,
        links=final,
        voices=voices,
        line_voices=line_voices,
        panel_characters={k: sorted(v) for k, v in sorted(panels.items())},
        warnings=warnings,
    )


@dataclass(frozen=True)
class ClusterSummary:
    cluster_id: str
    count: int
    pages: list[int]  # 1-based page numbers it appears on


def summarise_clusters(detections: Sequence[CharacterDetection], page_index: Mapping[str, int]) -> list[ClusterSummary]:
    counts: dict[str, list[int]] = {}
    for det in detections:
        if det.cluster_id:
            counts.setdefault(det.cluster_id, []).append(page_index.get(det.page_id, 0) + 1)
    return [
        ClusterSummary(cl, len(pages), sorted(set(pages)))
        for cl, pages in sorted(counts.items(), key=lambda kv: (-len(kv[1]), int(kv[0][1:]) if kv[0][1:].isdigit() else 0))
    ]


def draft_cast(clusters: Sequence[ClusterSummary], links: Sequence[SpeakerLink], review: Sequence[str]) -> CastFile:
    """A first cast file: one placeholder character per cluster, and the unsure lines to check."""
    cast = CastFile(reviewed=False)
    cluster_char: dict[str, str] = {}
    for i, cl in enumerate(clusters):
        cid = f"char{i + 1}"
        cluster_char[cl.cluster_id] = cid
        cast.characters.append(
            CharacterSpec(
                id=cid, name=f"Character {i + 1}", clusters=[cl.cluster_id], voice=VOICE_PALETTE[i % len(VOICE_PALETTE)]
            )
        )
    wanted = set(review)
    for link in links:
        if link.block_id in wanted:
            guess = cluster_char.get(link.speaker or "", NONE)
            cast.lines[link.block_id] = guess
    return cast


def _q(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def render_cast(
    cast: CastFile,
    clusters: Sequence[ClusterSummary] = (),
    links: Sequence[SpeakerLink] = (),
    text: Mapping[str, str] | None = None,
    sheet: str = "cast_sheet.html",
) -> str:
    """The cast file as TOML, with comments that tell the reviewer what each entry is."""
    info = {c.cluster_id: c for c in clusters}
    by_block = {link.block_id: link for link in links}
    lines = [
        "# Gate 1: name the cast once. See " + sheet + " for every cluster's pictures and the unsure lines.",
        "# - rename each character (id is used in file names: lower-case, digits, - or _)",
        '# - merge clusters that are the same character: clusters = ["c1", "c4"]',
        "# - move clusters that are not characters into [[ignore]]",
        '# - describe each voice as a sound ("warm, low, tired"), never as a real person or actor;',
        '#   or use voice_id = "lead-a" for a voice from voices/registry.toml',
        '# - fix each [[line]] speaker: a character id, "narrator" or "none"',
        "# - then set reviewed = true and run again",
        f"reviewed = {'true' if cast.reviewed else 'false'}",
    ]
    for c in cast.characters:
        lines += ["", "[[character]]", f"id = {_q(c.id)}", f"name = {_q(c.name)}"]
        seen = [info[cl] for cl in c.clusters if cl in info]
        note = ""
        if seen:
            count = sum(s.count for s in seen)
            pages = sorted({p for s in seen for p in s.pages})
            note = f"  # {count} appearance{'s' if count != 1 else ''}, page{'s' if len(pages) != 1 else ''} " + ", ".join(
                map(str, pages)
            )
        lines.append(f"clusters = [{', '.join(_q(cl) for cl in c.clusters)}]{note}")
        if c.voice_id:
            lines.append(f"voice_id = {_q(c.voice_id)}")
        elif c.voice:
            lines.append(f"voice = {_q(c.voice)}")
        if c.note:
            lines.append(f"note = {_q(c.note)}")
    if cast.ignore:
        lines += ["", "[[ignore]]", f"clusters = [{', '.join(_q(cl) for cl in cast.ignore)}]"]
    for block, speaker in cast.lines.items():
        link = by_block.get(block)
        said = " ".join((text or {}).get(block, "").split())
        lines += ["", "[[line]]", f"block = {_q(block)}"]
        comment = ""
        if link is not None:
            comment = f"  # linked {link.speaker or 'nobody'} at {link.confidence:.2f} ({link.method.value})"
        lines.append(f"speaker = {_q(speaker)}{comment}")
        if said:
            lines.append(f"# {said[:80]}")
    return "\n".join(lines) + "\n"


__all__ = [
    "CastFile",
    "CastFileError",
    "CharacterSpec",
    "ClusterSummary",
    "GateError",
    "Resolution",
    "cast_voice_id",
    "check_cast",
    "draft_cast",
    "parse_cast",
    "render_cast",
    "resolve",
    "summarise_clusters",
]
