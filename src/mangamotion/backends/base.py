"""The backend interface, and the checks every backend runs before loading weights.

A backend never downloads or opens a weight file by itself. It asks the lock for the
pinned entry, the license gate approves the entry for the active profile, and only
files whose sha256 matches the lock are opened. Pickle formats never reach this point,
because the lock refuses them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from mangamotion.core.cache import sha256_file
from mangamotion.core.licenses import LicenseError, Profile, check_model
from mangamotion.core.lock import LockedModel


class IntegrityError(Exception):
    """A weight file on disk does not match its pinned sha256."""


def verify_files(model: LockedModel, directory: Path) -> None:
    for locked in model.files:
        path = directory / locked.path
        if not path.is_file():
            raise IntegrityError(f"{model.id}: {locked.path} is missing from {directory}")
        actual = sha256_file(path)
        if actual != locked.sha256:
            raise IntegrityError(f"{model.id}: {locked.path} has sha256 {actual[:12]}, the lock pins {locked.sha256[:12]}")


class Backend(ABC):
    """Load one model, run tasks on it, unload it. Stages hold at most one loaded model at a time."""

    def __init__(self, profile: Profile) -> None:
        self.profile = profile
        self.loaded: LockedModel | None = None

    def load(self, model: LockedModel, directory: Path) -> None:
        check_model(model.id, model.license_tag, self.profile)
        if self.profile not in model.profiles:
            raise LicenseError(f"model {model.id!r} is not listed for the {self.profile.value} profile in models.lock")
        verify_files(model, directory)
        self._load(model, directory)
        self.loaded = model

    def unload(self) -> None:
        if self.loaded is not None:
            self._unload()
            self.loaded = None

    @abstractmethod
    def _load(self, model: LockedModel, directory: Path) -> None: ...

    @abstractmethod
    def _unload(self) -> None: ...

    @abstractmethod
    def run(self, task: str, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]: ...
