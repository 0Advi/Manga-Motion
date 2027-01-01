"""Which model serves each role, and loading them one at a time.

A *role* is what a stage needs ("ocr", "llm", "depth" and so on). ``DEFAULT_MODELS`` maps
roles to ids in ``models.lock``; ``[mangamotion.models]`` in a config file overrides them.
:class:`ModelHub` gives a stage the engine for a role. Before it builds one, the hub
checks the license gate for the active profile, makes sure the files are on disk and
match their pinned hashes (downloading them by exact commit if asked to), and unloads the
engine it held before, so only one model is on the GPU at a time. Two stages in a row that
use the same model (translation, then the director) keep it loaded.

Tests hand the hub ready-made fake engines; everything else about the hub stays the same,
including the license gate.
"""

from __future__ import annotations

import gc
import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mangamotion.backends.base import IntegrityError, verify_files
from mangamotion.core.licenses import LicenseError, LicenseTag, Profile, check_model
from mangamotion.core.lock import LockedModel, LockReport

DEFAULT_MODELS: dict[str, str] = {
    "text_detector": "comic-text-detector",
    "ocr": "manga-ocr",
    "character_detector": "anime-person-detection",
    "head_detector": "anime-head-detection",
    "character_embedder": "ccip",
    "llm": "qwen3.5-9b",
    "inpaint": "lama",
    "depth": "depth-anything-v2-small",
    "segment": "sam2.1-hiera-small",
    "voice_design": "qwen3-tts-voicedesign",
    "voice_clone": "qwen3-tts-base",
    "watermark": "audioseal",
}
# Roles a run can do without: no LaMa means text outside bubbles stays, no SAM 2 means depth-only layers.
# With no character detector Gate 1 starts from an empty cast (characters and speakers set by hand); with no
# head detector the head is guessed from the body box; with no CCIP every box is its own cluster to merge.
OPTIONAL_ROLES = frozenset({"inpaint", "segment", "character_detector", "head_detector", "character_embedder"})

# role -> "module:Class" of the real adapter; imported only when the role is used.
ADAPTERS: dict[str, str] = {
    "text_detector": "mangamotion.backends.hf:RtDetrTextDetector",
    "ocr": "mangamotion.backends.hf:MangaOcr",
    "character_detector": "mangamotion.backends.onnx:YoloOnnxDetector",
    "head_detector": "mangamotion.backends.onnx:YoloOnnxDetector",
    "character_embedder": "mangamotion.backends.onnx:CcipOnnx",
    "llm": "mangamotion.backends.llm:LlamaCppJson",
    "inpaint": "mangamotion.backends.onnx:LamaOnnx",
    "depth": "mangamotion.backends.hf:DepthAnything",
    "segment": "mangamotion.backends.hf:Sam2BoxSegmenter",
    "voice_design": "mangamotion.backends.tts:QwenVoiceDesigner",
    "voice_clone": "mangamotion.backends.tts:QwenVoiceSpeaker",
    "watermark": "mangamotion.backends.tts:AudioSealMarker",
}

# Most restrictive first, so a stage that uses several models carries the strictest tag.
_STRICTNESS = [
    LicenseTag.NON_COMMERCIAL,
    LicenseTag.COMMUNITY,
    LicenseTag.AGPL_PROCESS,
    LicenseTag.GPL_PROCESS,
    LicenseTag.OPENRAIL,
    LicenseTag.PERMISSIVE,
]


def strictest(tags: list[LicenseTag]) -> LicenseTag:
    return min(tags, key=_STRICTNESS.index) if tags else LicenseTag.PERMISSIVE


class ModelMissingError(Exception):
    """A role's model is not in models.lock (run `mangamotion lock resolve`)."""


EngineFactory = Callable[[LockedModel, Path, str], Any]  # (model, directory, device) -> engine


@dataclass
class Loaded:
    role: str
    model: LockedModel
    engine: Any


class ModelHub:
    def __init__(
        self,
        lock: LockReport,
        profile: Profile,
        models_root: Path,
        *,
        roles: Mapping[str, str] | None = None,
        engines: Mapping[str, Any] | None = None,
        factories: Mapping[str, EngineFactory] | None = None,
        fetcher: Callable[[LockedModel], Path] | None = None,
        device: str = "auto",
    ) -> None:
        self.lock = lock
        self.profile = profile
        self.models_root = models_root
        self.roles = {**DEFAULT_MODELS, **(roles or {})}
        self.fakes = dict(engines or {})
        self.factories = dict(factories or {})
        self.fetcher = fetcher
        self.device = device
        self.current: Loaded | None = None
        self.loads: list[str] = []

    def model(self, role: str) -> LockedModel | None:
        model_id = self.roles.get(role)
        for m in self.lock.models:
            if m.id == model_id:
                return m
        return None

    def require(self, role: str) -> LockedModel:
        model = self.model(role)
        if model is None:
            raise ModelMissingError(
                f"no model for {role!r}: {self.roles.get(role)!r} is not in models.lock; run `mangamotion lock resolve` on a "
                "machine that can reach Hugging Face, review the diff and commit it"
            )
        return model

    def has(self, role: str) -> bool:
        model = self.model(role)
        return model is not None and self.profile in model.profiles

    def engine(self, role: str) -> Any:
        model = self.require(role)
        if self.current and self.current.model.id == model.id and self.current.role == role:
            return self.current.engine
        # Load-time license gate, before any file is touched.
        check_model(model.id, model.license_tag, self.profile)
        if self.profile not in model.profiles:
            raise LicenseError(f"model {model.id!r} is not listed for the {self.profile.value} profile in models.lock")
        self.release()
        if role in self.fakes:
            engine = self.fakes[role]
        else:
            directory = self.fetcher(model) if self.fetcher else self.models_root / model.id / model.revision
            verify_files(model, directory)
            engine = self._factory(role)(model, directory, self.device)
        self.current = Loaded(role, model, engine)
        self.loads.append(model.id)
        return engine

    def _factory(self, role: str) -> EngineFactory:
        if role in self.factories:
            return self.factories[role]
        target = ADAPTERS[role]
        module_name, _, attr = target.partition(":")
        cls: EngineFactory = getattr(importlib.import_module(module_name), attr)
        return cls

    def release(self) -> None:
        if self.current is None:
            return
        close = getattr(self.current.engine, "close", None)
        if callable(close):
            close()
        self.current = None
        gc.collect()
        try:  # free GPU memory between models; torch is only present on GPU machines
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ModuleNotFoundError:
            pass

    def active_models(self) -> list[LockedModel]:
        """Every model this hub would use under its profile, for the credits (the same on a cached run)."""
        found = {m.id: m for r in self.roles if (m := self.model(r)) is not None and self.profile in m.profiles}
        return sorted(found.values(), key=lambda m: m.id)

    def refs(self, roles: list[str]) -> tuple[str, str, LicenseTag]:
        """(model, revision, strictest license tag) over the roles a stage uses, for its cache key and provenance."""
        models = [
            m for r in roles if (m := self.model(r)) is not None and (r not in OPTIONAL_ROLES or self.profile in m.profiles)
        ]
        for r in roles:
            if r not in OPTIONAL_ROLES and self.model(r) is None:
                self.require(r)
        if not models:
            return "builtin", "0" * 40, LicenseTag.PERMISSIVE
        return "+".join(m.id for m in models), "+".join(m.revision for m in models), strictest([m.license_tag for m in models])


__all__ = ["DEFAULT_MODELS", "OPTIONAL_ROLES", "IntegrityError", "ModelHub", "ModelMissingError", "strictest"]
