"""Pinning (`lock resolve`) and fetching against a fake Hub."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from mangamotion.core.hub import (
    Candidate,
    ConvertSpec,
    HubError,
    UrllibHubClient,
    fetch_model,
    load_candidates,
    render_lock,
    resolve_all,
    resolve_candidate,
)
from mangamotion.core.licenses import LicenseTag, Profile, allows
from mangamotion.core.lock import PICKLE_SUFFIXES, parse_lock_text
from mangamotion.pipeline.models import DEFAULT_MODELS

ROOT = Path(__file__).resolve().parent.parent
REV = "c" * 40


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeHub:
    """Serves one repo: an LFS weight, a small config (git, not LFS), a pickle and a .py file."""

    def __init__(self, license_id: str = "apache-2.0", files: dict[str, bytes] | None = None) -> None:
        self.license_id = license_id
        self.files = files or {
            "model.safetensors": b"weights" * 100,
            "config.json": b'{"a": 1}',
            "pytorch_model.bin": b"pickle!",
            "modeling.py": b"import os",
            "ckpt.pth": b"upstream checkpoint",
        }
        self.downloads: list[str] = []

    def get_json(self, url: str) -> Any:
        if "/revision/" in url:
            return {"sha": REV, "cardData": {"license": self.license_id}, "tags": []}
        if "/tree/" in url:
            out = []
            for path, data in self.files.items():
                entry: dict[str, Any] = {"type": "file", "path": path, "oid": "git-sha1", "size": len(data)}
                if not path.endswith(".json"):
                    entry["lfs"] = {"oid": sha(data), "size": len(data)}
                out.append(entry)
            return out
        raise AssertionError(url)

    def download(self, url: str, dest: Path) -> str:
        path = url.split(f"/resolve/{REV}/", 1)[1]
        self.downloads.append(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.files[path])
        return sha(self.files[path])


def fake_convert(kind: str, src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(b"converted:" + src.read_bytes())


def cand(**kw: Any) -> Candidate:
    base: dict[str, Any] = {
        "id": "demo",
        "repo": "owner/demo",
        "license": "Apache-2.0",
        "hub_license": "apache-2.0",
        "license_tag": LicenseTag.PERMISSIVE,
        "profiles": (Profile.CLEAN, Profile.RESEARCH),
        "stages": ("ingest.ocr",),
        "include": ("*.safetensors", "*.json"),
    }
    base.update(kw)
    return Candidate(**base)


def test_resolve_pins_commit_hashes_and_writes_a_valid_lock(tmp_path: Path) -> None:
    hub = FakeHub()
    model = resolve_candidate(hub, cand(), tmp_path)
    assert model.revision == REV
    files = {f.path: f.sha256 for f in model.files}
    assert files == {"config.json": sha(b'{"a": 1}'), "model.safetensors": sha(b"weights" * 100)}
    assert hub.downloads == ["config.json"]  # the LFS hash came from the Hub; only the small file was downloaded
    report = parse_lock_text(render_lock([model]))
    assert report.ok, report.problems
    assert report.models[0] == model


def test_resolve_refuses_a_license_that_changed(tmp_path: Path) -> None:
    with pytest.raises(HubError, match="license"):
        resolve_candidate(FakeHub(license_id="cc-by-nc-4.0"), cand(), tmp_path)


@pytest.mark.parametrize(("pattern", "problem"), [("*.bin", "pickle"), ("*.py", "file type")])
def test_resolve_refuses_pickle_and_code(tmp_path: Path, pattern: str, problem: str) -> None:
    with pytest.raises(HubError, match=problem):
        resolve_candidate(FakeHub(), cand(include=("*.safetensors", pattern)), tmp_path)


def test_resolve_converts_a_pickle_checkpoint_and_pins_both_hashes(tmp_path: Path) -> None:
    c = cand(include=(), convert=(ConvertSpec("ckpt.pth", "ckpt.safetensors", "torch-state-dict"),))
    model = resolve_candidate(FakeHub(), c, tmp_path, converter=fake_convert)
    (f,) = model.files
    assert f.path == "ckpt.safetensors" and f.from_path == "ckpt.pth"
    assert f.from_sha256 == sha(b"upstream checkpoint")
    assert f.sha256 == sha(b"converted:upstream checkpoint")
    assert parse_lock_text(render_lock([model])).ok


def test_optional_candidates_are_skipped_not_fatal(tmp_path: Path) -> None:
    report = resolve_all(FakeHub(), [cand(), cand(id="extra", include=("*.gguf",), optional=True)], scratch=tmp_path)
    assert [m.id for m in report.models] == ["demo"] and not report.problems
    assert report.skipped and "extra" in report.skipped[0]


def test_fetch_verifies_every_file_and_converts(tmp_path: Path) -> None:
    hub = FakeHub()
    c = cand(convert=(ConvertSpec("ckpt.pth", "ckpt.safetensors", "torch-state-dict"),))
    model = resolve_candidate(hub, c, tmp_path / "scratch", converter=fake_convert)
    root = fetch_model(hub, model, tmp_path / "models", converter=fake_convert)
    assert (root / "model.safetensors").read_bytes() == b"weights" * 100
    assert (root / "ckpt.safetensors").read_bytes() == b"converted:upstream checkpoint"
    assert not (root / "ckpt.pth").exists()  # the pickle never lands next to the weights
    hub.downloads.clear()
    fetch_model(hub, model, tmp_path / "models", converter=fake_convert)
    assert hub.downloads == []  # already there and matching


def test_fetch_refuses_a_file_that_does_not_match_its_pin(tmp_path: Path) -> None:
    hub = FakeHub()
    model = resolve_candidate(hub, cand(), tmp_path / "scratch")
    hub.files["model.safetensors"] = b"swapped weights"
    with pytest.raises(HubError, match="lock pins"):
        fetch_model(hub, model, tmp_path / "models")
    assert not any(p.name == "model.safetensors" for p in (tmp_path / "models").rglob("*"))


def test_real_client_only_talks_to_the_hub() -> None:
    with pytest.raises(HubError, match="only https://huggingface.co"):
        UrllibHubClient(token="").get_json("https://example.com/api")


def test_candidates_cover_every_role_and_respect_the_profiles() -> None:
    cands = {c.id: c for c in load_candidates(ROOT / "models.candidates.toml")}
    assert set(DEFAULT_MODELS.values()) <= set(cands)
    for c in cands.values():
        assert all(allows(p, c.license_tag) for p in c.profiles), c.id
        assert not any(pattern.endswith(tuple(PICKLE_SUFFIXES)) for pattern in c.include), c.id
        assert c.hub_license, c.id
