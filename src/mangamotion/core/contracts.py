"""Typed data contracts shared by every stage.

Stages read and write only these models. That is what makes a stage swappable,
testable with fixtures and cacheable. Each model exports a JSON Schema into
``schemas/`` and CI checks that the committed schemas match the code.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from mangamotion.core.licenses import LicenseTag, Profile

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Id = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")]
Point = tuple[float, float]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class BBox(Contract):
    """Axis-aligned box in source-page pixels."""

    x: float = Field(ge=0)
    y: float = Field(ge=0)
    w: float = Field(gt=0)
    h: float = Field(gt=0)


class Layout(StrEnum):
    MANGA_RTL = "manga_rtl"
    WESTERN_LTR = "western_ltr"
    WEBTOON_TTB = "webtoon_ttb"


class TextKind(StrEnum):
    DIALOGUE = "dialogue"
    THOUGHT = "thought"
    NARRATION = "narration"
    SFX = "sfx"


class TextBlock(Contract):
    id: Id
    panel_id: Id
    kind: TextKind
    bbox: BBox
    tail_vector: Point | None = None
    lang: str = Field(min_length=2, max_length=8)
    ocr_text: str
    ocr_conf: float = Field(ge=0, le=1)
    translation: str | None = None
    speaker_id: Id | None = None
    speaker_conf: float = Field(default=0.0, ge=0, le=1)
    emotion: str | None = None


class Panel(Contract):
    id: Id
    page_id: Id
    polygon: list[Point] = Field(min_length=3)
    bbox: BBox
    reading_index: int = Field(ge=0)
    text_blocks: list[TextBlock] = []
    characters: list[Id] = []
    clean_plate_ref: Sha256 | None = None
    color_ref: Sha256 | None = None
    wide_ref: Sha256 | None = None
    depth_ref: Sha256 | None = None
    masks: dict[str, Sha256] = {}


class Page(Contract):
    id: Id
    source_file: str
    index: int = Field(ge=0)
    sha256: Sha256
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    layout: Layout = Layout.MANGA_RTL
    panels: list[Panel] = []


class CastEntry(Contract):
    id: Id
    display_name: str = Field(min_length=1)
    cluster_ids: list[Id] = []
    ccip_centroid: list[float] | None = None
    sheet_ref: Sha256 | None = None
    sheet_approved: bool = False
    palette_lab: list[tuple[float, float, float]] = []
    voice_asset_id: Id | None = None
    lore_note: str | None = None


class CharacterDetection(Contract):
    """One character found in one panel, and the appearance cluster it was grouped into."""

    id: Id
    page_id: Id
    panel_id: Id
    bbox: BBox
    head: BBox | None = None
    score: float = Field(ge=0, le=1)
    cluster_id: Id | None = None
    crop_ref: Sha256 | None = None


class LinkMethod(StrEnum):
    TAIL = "tail"  # the bubble's tail points at the character
    NEAREST = "nearest"  # no tail found: the nearest head in the panel
    ONLY = "only"  # the only character in the panel
    LLM = "llm"  # geometry was unsure; the language model chose from the dialogue
    NARRATION = "narration"  # narration boxes go to the narrator
    NONE = "none"  # no character to link (sound effects, empty panels)
    HUMAN = "human"  # set by hand at Gate 1


class SpeakerLink(Contract):
    """Who says one text block, how sure the linker is and why."""

    block_id: Id
    speaker: Id | None = None
    confidence: float = Field(default=0.0, ge=0, le=1)
    method: LinkMethod = LinkMethod.NONE
    candidates: dict[str, float] = {}
    tail_tip: Point | None = None


class VoiceOrigin(StrEnum):
    DESIGNED = "designed"  # invented from a text description, then frozen
    PRESET = "preset"  # a licensed engine preset (credit terms stored with it)
    CONSENTED = "consented"  # a real person's voice, only with a signed consent record


class VoiceAsset(Contract):
    """A voice the TTS stage may use. Anything not registered as one of these is refused."""

    id: Id
    origin: VoiceOrigin
    description: str = Field(min_length=1)
    engine: str = Field(min_length=1, description="engine@revision")
    reference_wav_sha256: Sha256 | None = None
    license: str
    license_tag: LicenseTag
    credit_text: str = ""
    consent_record_id: Id | None = None
    allowed_uses: list[str] = []
    content_rules: list[str] = []
    watermark_payload: int = Field(ge=0, lt=2**16, description="16-bit AudioSeal payload")

    @model_validator(mode="after")
    def _consent_rules(self) -> VoiceAsset:
        if self.origin is VoiceOrigin.CONSENTED and self.consent_record_id is None:
            raise ValueError("a consented voice needs a consent_record_id")
        if self.origin is not VoiceOrigin.CONSENTED and self.consent_record_id is not None:
            raise ValueError("only a consented voice carries a consent_record_id")
        if self.origin is VoiceOrigin.CONSENTED and self.reference_wav_sha256 is None:
            raise ValueError("a consented voice needs the hash of its recorded reference")
        return self


class Route(StrEnum):
    PARALLAX = "parallax"
    I2V = "i2v"
    INBETWEEN = "inbetween"


class Camera(StrEnum):
    STATIC = "static"
    PAN = "pan"
    ZOOM = "zoom"
    SHAKE = "shake"


class ShotStatus(StrEnum):
    PLANNED = "planned"
    APPROVED = "approved"
    RENDERED = "rendered"
    FALLBACK = "fallback"


class Shot(Contract):
    id: Id
    panel_ids: list[Id] = Field(min_length=1)
    route: Route = Route.PARALLAX
    camera: Camera = Camera.STATIC
    motion_prompt: str = ""
    motion_score: int = Field(default=0, ge=0, le=3)
    duration_s: float = Field(gt=0, le=30)
    start_frame_ref: Sha256 | None = None
    end_frame_ref: Sha256 | None = None
    seed: int = Field(default=0, ge=0)
    budget_cost: float = Field(default=0.0, ge=0)
    status: ShotStatus = ShotStatus.PLANNED
    takes: list[Sha256] = []


class MusicCue(Contract):
    at_shot: Id
    mood: str


class ShotPlan(Contract):
    episode_id: Id
    shots: list[Shot]
    scene_breaks: list[Id] = []
    music_cues: list[MusicCue] = []
    gpu_budget_minutes: float = Field(ge=0)
    planner_model: str
    template_version: str


class Episode(Contract):
    fps: int = 24
    width: int = 1920
    height: int = 1080
    loudness_lufs: float = -14.0
    license_profile: Profile
    burn_in: str | None = None


class TimelineShot(Contract):
    shot_id: Id
    src: Sha256 | None
    start: float = Field(ge=0)
    dur: float = Field(gt=0)
    transition: str = "cut"
    fx: list[str] = []


class Word(Contract):
    text: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)


class DialogueLine(Contract):
    line_id: Id
    speaker: Id
    voice: Id | None = None  # the registered voice that spoke it (the speaker is the character)
    text: str
    audio: Sha256 | None
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    words: list[Word] = []


class MusicEntry(Contract):
    cue: str
    mood: str
    duck: bool = True


class SfxEntry(Contract):
    from_manga_text: str
    prompt: str
    at: float = Field(ge=0)


class Timeline(Contract):
    """The render manifest: everything FFmpeg needs, plus the provenance of every input."""

    episode: Episode
    shots: list[TimelineShot]
    dialogue: list[DialogueLine] = []
    music: list[MusicEntry] = []
    sfx: list[SfxEntry] = []
    ambience: list[str] = []
    subtitles_ref: Sha256 | None = None
    mix_ref: Sha256 | None = None  # the mixed and loudness-normalised audio track
    credits_ref: Sha256 | None = None  # CREDITS.txt, generated from what went into the episode
    provenance: list[Sha256] = []


class ProvenanceRecord(Contract):
    """One per artifact: what made it, from what, under which license."""

    artifact_sha256: Sha256
    stage: str
    stage_version: str
    inputs: list[Sha256] = []
    model: str
    revision: str
    weights_sha256: Sha256 | None = None
    license_tag: LicenseTag
    params: dict[str, object] = {}
    seed: int = 0
    prompt: str | None = None
    created_at: datetime
    human_approved_by: str | None = None


ALL_CONTRACTS: tuple[type[Contract], ...] = (
    Page,
    Panel,
    TextBlock,
    CastEntry,
    CharacterDetection,
    SpeakerLink,
    VoiceAsset,
    Shot,
    ShotPlan,
    Timeline,
    ProvenanceRecord,
)
