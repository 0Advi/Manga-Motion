"""Content-addressed, resumable cache.

``key = sha256(stage, stage_version, sorted input hashes, canonical params, model@revision, seed)``.
An entry lives at ``<root>/<stage>/<key[:2]>/<key>/`` and holds its output files plus
``meta.json``. Entries are written to a temporary directory and renamed into place in
one step, so a run killed mid-write never leaves a half-written entry behind: the next
run simply recomputes that stage.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

META = "meta.json"
_STAGE_OK = frozenset("abcdefghijklmnopqrstuvwxyz0123456789._-")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_non_finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("cache params must not contain NaN or infinity")
    if isinstance(value, Mapping):
        return {str(k): _reject_non_finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_reject_non_finite(v) for v in value]
    return value


def canonical_json(value: Any) -> str:
    """Stable JSON: sorted keys, no whitespace, NaN refused, so equal params hash equally."""
    return json.dumps(_reject_non_finite(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def cache_key(
    stage: str,
    stage_version: str,
    input_hashes: list[str],
    params: Mapping[str, Any],
    model_ref: str,
    seed: int,
) -> str:
    payload = {
        "stage": stage,
        "stage_version": stage_version,
        "inputs": sorted(input_hashes),
        "params": params,
        "model": model_ref,
        "seed": seed,
    }
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


@dataclass(frozen=True)
class CacheEntry:
    stage: str
    key: str
    path: Path
    meta: dict[str, Any]

    def file(self, name: str) -> Path:
        return self.path / name


class Cache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _check_stage(self, stage: str) -> None:
        if not stage or not set(stage) <= _STAGE_OK or stage.startswith("."):
            raise ValueError(f"invalid stage name {stage!r}")

    def entry_dir(self, stage: str, key: str) -> Path:
        self._check_stage(stage)
        if len(key) != 64 or not set(key) <= set("0123456789abcdef"):
            raise ValueError("cache key must be a sha256 hex digest")
        return self.root / stage / key[:2] / key

    def get(self, stage: str, key: str) -> CacheEntry | None:
        path = self.entry_dir(stage, key)
        meta_path = path / META
        if not meta_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return CacheEntry(stage, key, path, meta)

    def put(self, stage: str, key: str, files: Mapping[str, bytes], meta: Mapping[str, Any]) -> CacheEntry:
        """Store an entry atomically. If another writer got there first, keep theirs."""
        final = self.entry_dir(stage, key)
        for name in files:
            if name == META or "/" in name or "\\" in name or name in {"", ".", ".."}:
                raise ValueError(f"invalid cache file name {name!r}")
        tmp_root = self.root / ".tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f"{stage}-", dir=tmp_root))
        try:
            for name, data in files.items():
                (tmp / name).write_bytes(data)
            record = dict(meta)
            record["files"] = {name: sha256_bytes(data) for name, data in files.items()}
            (tmp / META).write_text(canonical_json(record) + "\n", encoding="utf-8")
            final.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(tmp, final)
            except OSError:
                if not (final / META).is_file():
                    raise
                shutil.rmtree(tmp, ignore_errors=True)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        entry = self.get(stage, key)
        assert entry is not None
        return entry

    def sweep_tmp(self) -> int:
        """Remove temporary directories left by killed runs. Returns how many were removed."""
        tmp_root = self.root / ".tmp"
        if not tmp_root.is_dir():
            return 0
        removed = 0
        for child in tmp_root.iterdir():
            shutil.rmtree(child, ignore_errors=True)
            removed += 1
        return removed
