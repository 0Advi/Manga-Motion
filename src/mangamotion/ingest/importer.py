"""Read a chapter from a folder of images or a CBZ archive, without decoding any pixels.

The importer only needs page order, bytes, hashes and sizes. Sizes come from the PNG or
JPEG header, so this stays standard-library only. PDF import arrives in Phase 1.
"""

from __future__ import annotations

import re
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from mangamotion.core.cache import sha256_bytes

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
MAX_PAGES = 2000
MAX_PAGE_BYTES = 64 * 1024 * 1024


class ChapterImportError(Exception):
    """The chapter could not be read."""


@dataclass(frozen=True)
class SourcePage:
    name: str
    data: bytes
    sha256: str
    width: int
    height: int


@dataclass(frozen=True)
class Chapter:
    name: str
    pages: tuple[SourcePage, ...]

    @property
    def hashes(self) -> list[str]:
        return [p.sha256 for p in self.pages]


def _natural_key(name: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def image_size(data: bytes) -> tuple[int, int]:
    """Width and height from a PNG or baseline/progressive JPEG header."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24 and data[12:16] == b"IHDR":
        width, height = struct.unpack(">II", data[16:24])
        if width and height:
            return int(width), int(height)
        raise ChapterImportError("PNG header has a zero size")
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 4 <= len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            (length,) = struct.unpack(">H", data[i + 2 : i + 4])
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                if i + 9 > len(data):
                    break
                height, width = struct.unpack(">HH", data[i + 5 : i + 9])
                if width and height:
                    return int(width), int(height)
                break
            i += 2 + length
        raise ChapterImportError("JPEG has no readable frame header")
    raise ChapterImportError("not a PNG or JPEG image")


def _page(name: str, data: bytes) -> SourcePage:
    try:
        width, height = image_size(data)
    except ChapterImportError as exc:
        raise ChapterImportError(f"{name}: {exc}") from exc
    return SourcePage(name=name, data=data, sha256=sha256_bytes(data), width=width, height=height)


def _from_dir(path: Path) -> list[SourcePage]:
    files = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith(".")]
    if len(files) > MAX_PAGES:
        raise ChapterImportError(f"more than {MAX_PAGES} pages")
    pages = []
    for file in sorted(files, key=lambda p: _natural_key(p.name)):
        if file.stat().st_size > MAX_PAGE_BYTES:
            raise ChapterImportError(f"{file.name} is larger than {MAX_PAGE_BYTES} bytes")
        pages.append(_page(file.name, file.read_bytes()))
    return pages


def _from_cbz(path: Path) -> list[SourcePage]:
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ChapterImportError(f"{path.name} is not a valid CBZ archive") from exc
    with archive:
        members = []
        for info in archive.infolist():
            pure = PurePosixPath(info.filename)
            if info.is_dir() or pure.parts[:1] == ("__MACOSX",) or pure.name.startswith("."):
                continue
            if pure.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if info.file_size > MAX_PAGE_BYTES:
                raise ChapterImportError(f"{info.filename} is larger than {MAX_PAGE_BYTES} bytes")
            members.append(info)
        if len(members) > MAX_PAGES:
            raise ChapterImportError(f"more than {MAX_PAGES} pages")
        members.sort(key=lambda i: _natural_key(i.filename))
        pages = []
        for info in members:
            with archive.open(info) as handle:
                data = handle.read(MAX_PAGE_BYTES + 1)
            if len(data) > MAX_PAGE_BYTES:
                raise ChapterImportError(f"{info.filename} is larger than {MAX_PAGE_BYTES} bytes")
            pages.append(_page(PurePosixPath(info.filename).name, data))
        return pages


def load_chapter(path: Path) -> Chapter:
    if path.is_dir():
        pages = _from_dir(path)
    elif path.suffix.lower() in {".cbz", ".zip"}:
        pages = _from_cbz(path)
    elif path.suffix.lower() == ".pdf":
        raise ChapterImportError("PDF import arrives in Phase 1; use a folder of images or a CBZ for now")
    elif not path.exists():
        raise ChapterImportError(f"{path} does not exist")
    else:
        raise ChapterImportError(f"{path.name}: expected a folder of PNG/JPEG pages or a .cbz file")
    if not pages:
        raise ChapterImportError(f"no PNG or JPEG pages found in {path}")
    return Chapter(name=path.stem, pages=tuple(pages))
