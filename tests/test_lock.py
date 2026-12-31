from __future__ import annotations

from pathlib import Path

from mangamotion.core.licenses import LicenseTag, Profile
from mangamotion.core.lock import load_lock, parse_lock_text

REV = "a" * 40
SHA = "b" * 64


def entry(**over: object) -> str:
    fields = {
        "id": '"m"',
        "repo": '"o/n"',
        "revision": f'"{REV}"',
        "license": '"MIT"',
        "license_tag": '"P"',
        "profiles": '["clean"]',
    }
    fields.update({k: str(v) for k, v in over.items()})
    body = "\n".join(f"{k} = {v}" for k, v in fields.items())
    return f'version = 1\n[[model]]\n{body}\n[[model.files]]\npath = "w.safetensors"\nsha256 = "{SHA}"\n'


def test_good_lock_passes(locks: Path) -> None:
    report = load_lock(locks / "good.lock")
    assert report.ok, report.problems
    assert [m.id for m in report.models] == ["ocr-ja", "speaker-linker"]
    assert report.models[1].license_tag is LicenseTag.NON_COMMERCIAL
    assert report.models[1].profiles == (Profile.RESEARCH,)


def test_pickle_weight_fails(locks: Path) -> None:
    report = load_lock(locks / "pickle.lock")
    assert not report.ok
    assert any("pickle-format weight" in p for p in report.problems)


def test_nc_model_under_clean_fails(locks: Path) -> None:
    report = load_lock(locks / "nc_in_clean.lock")
    assert any("NC is not allowed under the clean profile" in p for p in report.problems)
    assert len(report.problems) == 1  # research is fine; only the clean listing is wrong


def test_unpinned_revision_and_bad_hash_fail(locks: Path) -> None:
    problems = load_lock(locks / "unpinned.lock").problems
    assert any("40-character commit" in p for p in problems)
    assert any("sha256" in p for p in problems)


def test_repo_lock_is_valid() -> None:
    root = Path(__file__).resolve().parent.parent
    assert load_lock(root / "models.lock").ok


def test_every_pickle_suffix_is_refused() -> None:
    for suffix in [".bin", ".pt", ".pth", ".ckpt", ".pkl", ".PT"]:
        text = entry().replace("w.safetensors", f"w{suffix}")
        assert not parse_lock_text(text).ok, suffix


def test_path_traversal_and_unknown_types_refused() -> None:
    assert not parse_lock_text(entry().replace("w.safetensors", "../w.safetensors")).ok
    assert not parse_lock_text(entry().replace("w.safetensors", "/abs/w.safetensors")).ok
    problems = parse_lock_text(entry().replace("w.safetensors", "w.py")).problems
    assert any("file type" in p for p in problems)


def test_aux_files_need_a_weight() -> None:
    problems = parse_lock_text(entry().replace("w.safetensors", "config.json")).problems
    assert any("no safetensors" in p for p in problems)


def test_gguf_and_onnx_allowed() -> None:
    assert parse_lock_text(entry().replace("w.safetensors", "w-q4.gguf")).ok
    assert parse_lock_text(entry().replace("w.safetensors", "w.onnx")).ok


def test_community_needs_community_profile() -> None:
    assert not parse_lock_text(entry(license_tag='"C"')).ok
    assert parse_lock_text(entry(license_tag='"C"', profiles='["clean+community"]')).ok


def test_unknown_fields_tags_profiles_and_duplicates() -> None:
    assert not parse_lock_text(entry(trust_remote_code="true")).ok
    assert not parse_lock_text(entry(license_tag='"WTFPL"')).ok
    assert not parse_lock_text(entry(profiles='["prod"]')).ok
    assert not parse_lock_text(entry(profiles="[]")).ok
    doubled = entry() + entry().split("\n", 1)[1]
    assert any("used twice" in p for p in parse_lock_text(doubled).problems)


def test_bad_toml_and_version() -> None:
    assert not parse_lock_text("version = ").ok
    assert not parse_lock_text("version = 2\n").ok
    assert parse_lock_text("version = 1\n").ok
