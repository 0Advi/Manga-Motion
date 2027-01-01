"""Content-addressed blob store for the images, masks and audio that stages make.

Stage outputs stay small JSON documents that validate against the contracts. Anything
binary (a clean plate, a depth map, a voice line) goes here and is referenced by its
sha256, so a downstream cache key changes exactly when the bytes change. Blobs live at
``<cache>/blobs/<sha[:2]>/<sha>`` and are written atomically.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from mangamotion.core.cache import sha256_bytes

_HEX = frozenset("0123456789abcdef")


class BlobMissingError(KeyError):
    """A stage output names a blob that is not in the store (for example a half-synced cache)."""


class BlobStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root) / "blobs"

    def path(self, sha: str) -> Path:
        if len(sha) != 64 or not set(sha) <= _HEX:
            raise ValueError(f"not a sha256: {sha!r}")
        return self.root / sha[:2] / sha

    def has(self, sha: str) -> bool:
        return self.path(sha).is_file()

    def put(self, data: bytes) -> str:
        sha = sha256_bytes(data)
        final = self.path(sha)
        if final.is_file():
            return sha
        final.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=final.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp, final)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return sha

    def get(self, sha: str) -> bytes:
        path = self.path(sha)
        if not path.is_file():
            raise BlobMissingError(f"blob {sha[:12]} is not in {self.root}")
        data = path.read_bytes()
        if sha256_bytes(data) != sha:
            raise BlobMissingError(f"blob {sha[:12]} is corrupt; delete {path} and run again")
        return data

    def missing(self, shas: list[str]) -> list[str]:
        return [s for s in shas if not self.has(s)]
