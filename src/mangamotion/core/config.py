"""Run configuration. Defaults live in ``config/default.toml``; a user file overrides them."""

from __future__ import annotations

import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mangamotion.core.licenses import Profile


class Hardware(StrEnum):
    CPU = "cpu"
    COLAB_T4 = "colab-t4"
    KAGGLE_2XT4 = "kaggle-2xt4"


class CastReview(StrEnum):
    REQUIRED = "required"  # stop before the voices until cast.toml is reviewed (Gate 1)
    AUTO = "auto"  # go on with a draft cast (placeholder names and voices), for demos and tests


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: Profile = Profile.RESEARCH
    dub_language: str = "en"
    subtitle_language: str = "en"
    source_language: str = "ja"
    hardware: list[Hardware] = [Hardware.COLAB_T4, Hardware.KAGGLE_2XT4]
    gpu_budget_minutes: float = Field(default=90.0, ge=0)
    fps: int = Field(default=24, gt=0)
    width: int = Field(default=1920, gt=0)
    height: int = Field(default=1080, gt=0)
    loudness_lufs: float = -14.0
    cache_dir: Path = Path(".mmcache")
    seed: int = Field(default=0, ge=0)
    # Phase 1 model runs
    models_dir: Path = Path("models")
    voice_registry: Path = Path("voices/registry.toml")
    voice_registry_sha: str = ""  # filled in from the registry file, so editing a voice recomputes the voice stages
    source_credit: str = "an original or free-to-reuse manga chapter"
    models: dict[str, str] = {}  # role -> models.lock id, overriding pipeline.models.DEFAULT_MODELS
    # Phase 2: characters, speakers and Gate 1
    cast_file: Path | None = None  # the chapter's cast.toml (the CLI defaults it to next to the chapter)
    cast_file_sha: str = ""  # filled in from the cast file, so editing the cast recomputes what comes after Gate 1
    cast_review: CastReview = CastReview.REQUIRED
    cast_cluster_factor: float = Field(default=1.0, gt=0, le=3)
    speaker_review_below: float = Field(default=0.6, ge=0, le=1)
    speaker_llm_check: bool = True


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    merged.update(override)
    return merged


def load_settings(*paths: Path, **overrides: Any) -> Settings:
    """Read TOML files in order (later wins), then apply keyword overrides that are not None."""
    data: dict[str, Any] = {}
    for path in paths:
        if path.is_file():
            with path.open("rb") as handle:
                raw = tomllib.load(handle)
            data = _merge(data, raw.get("mangamotion", raw))
    data = _merge(data, {k: v for k, v in overrides.items() if v is not None})
    return Settings.model_validate(data)
