from __future__ import annotations

from pathlib import Path

import pytest

from mangamotion.core.cache import Cache, cache_key, canonical_json


def key(**over: object) -> str:
    args: dict[str, object] = {
        "stage": "ingest.ocr",
        "stage_version": "1",
        "input_hashes": ["b" * 64, "a" * 64],
        "params": {"lang": "ja", "beam": 4},
        "model_ref": "x@" + "0" * 40,
        "seed": 0,
    }
    args.update(over)
    return cache_key(**args)  # type: ignore[arg-type]


def test_key_is_stable_and_order_insensitive() -> None:
    assert key() == key(input_hashes=["a" * 64, "b" * 64])
    assert key() == key(params={"beam": 4, "lang": "ja"})


@pytest.mark.parametrize(
    "change",
    [
        {"stage_version": "2"},
        {"params": {"lang": "en", "beam": 4}},
        {"model_ref": "x@" + "1" * 40},
        {"seed": 1},
        {"input_hashes": ["c" * 64]},
        {"stage": "ingest.layout"},
    ],
)
def test_any_input_change_changes_key(change: dict[str, object]) -> None:
    assert key(**change) != key()


def test_nan_refused() -> None:
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


def test_put_get_round_trip(tmp_path: Path) -> None:
    cache = Cache(tmp_path)
    k = key()
    assert cache.get("ingest.ocr", k) is None
    entry = cache.put("ingest.ocr", k, {"out.json": b"{}"}, {"note": "x"})
    assert entry.file("out.json").read_bytes() == b"{}"
    again = cache.get("ingest.ocr", k)
    assert again is not None and again.meta["note"] == "x"
    assert again.meta["files"]["out.json"] == entry.meta["files"]["out.json"]
    assert not any((tmp_path / ".tmp").iterdir())


def test_second_writer_keeps_first(tmp_path: Path) -> None:
    cache = Cache(tmp_path)
    k = key()
    cache.put("ingest.ocr", k, {"out.json": b"1"}, {})
    cache.put("ingest.ocr", k, {"out.json": b"2"}, {})
    entry = cache.get("ingest.ocr", k)
    assert entry is not None and entry.file("out.json").read_bytes() == b"1"


def test_half_written_entry_is_invisible(tmp_path: Path) -> None:
    cache = Cache(tmp_path)
    k = key()
    leftover = tmp_path / ".tmp" / "ingest.ocr-dead"
    leftover.mkdir(parents=True)
    (leftover / "out.json").write_bytes(b"partial")
    assert cache.get("ingest.ocr", k) is None
    assert cache.sweep_tmp() == 1


@pytest.mark.parametrize("name", ["../x", "a/b", "meta.json", ""])
def test_bad_file_names_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        Cache(tmp_path).put("ingest.ocr", key(), {name: b""}, {})


@pytest.mark.parametrize("stage", ["../etc", "A B", "", ".tmp"])
def test_bad_stage_names_refused(tmp_path: Path, stage: str) -> None:
    with pytest.raises(ValueError):
        Cache(tmp_path).entry_dir(stage, key())
