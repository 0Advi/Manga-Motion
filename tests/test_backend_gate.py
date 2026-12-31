from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mangamotion.backends.base import Backend, IntegrityError
from mangamotion.core.cache import sha256_bytes
from mangamotion.core.licenses import LicenseError, LicenseTag, Profile
from mangamotion.core.lock import LockedFile, LockedModel


class Recorder(Backend):
    def _load(self, model: LockedModel, directory: Path) -> None:
        self.opened = model.id

    def _unload(self) -> None:
        self.opened = ""

    def run(self, task: str, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return {"task": task}


def model(tag: LicenseTag, profiles: tuple[Profile, ...], sha: str) -> LockedModel:
    return LockedModel(
        id="m",
        repo="o/n",
        revision="a" * 40,
        license="x",
        license_tag=tag,
        profiles=profiles,
        stages=(),
        files=(LockedFile("w.safetensors", sha),),
    )


def test_loads_when_hash_and_profile_match(tmp_path: Path) -> None:
    (tmp_path / "w.safetensors").write_bytes(b"weights")
    backend = Recorder(Profile.RESEARCH)
    backend.load(model(LicenseTag.NON_COMMERCIAL, (Profile.RESEARCH,), sha256_bytes(b"weights")), tmp_path)
    assert backend.loaded is not None
    backend.unload()
    assert backend.loaded is None


def test_hash_mismatch_refused(tmp_path: Path) -> None:
    (tmp_path / "w.safetensors").write_bytes(b"tampered")
    with pytest.raises(IntegrityError, match="lock pins"):
        Recorder(Profile.CLEAN).load(model(LicenseTag.PERMISSIVE, (Profile.CLEAN,), sha256_bytes(b"weights")), tmp_path)


def test_missing_file_refused(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError, match="missing"):
        Recorder(Profile.CLEAN).load(model(LicenseTag.PERMISSIVE, (Profile.CLEAN,), "0" * 64), tmp_path)


def test_license_gate_runs_before_any_file_is_read(tmp_path: Path) -> None:
    with pytest.raises(LicenseError):
        Recorder(Profile.CLEAN).load(model(LicenseTag.NON_COMMERCIAL, (Profile.RESEARCH,), "0" * 64), tmp_path)


def test_model_must_be_listed_for_the_profile(tmp_path: Path) -> None:
    with pytest.raises(LicenseError, match="not listed"):
        Recorder(Profile.RESEARCH).load(model(LicenseTag.PERMISSIVE, (Profile.CLEAN,), "0" * 64), tmp_path)
