from __future__ import annotations

import struct
import zipfile
from pathlib import Path

import pytest

from mangamotion.ingest.importer import ChapterImportError, image_size, load_chapter


def test_folder(chapter_dir: Path) -> None:
    chapter = load_chapter(chapter_dir)
    assert [p.name for p in chapter.pages] == ["page_001.png", "page_002.png", "page_003.png"]
    assert (chapter.pages[0].width, chapter.pages[0].height) == (64, 90)
    assert len(set(chapter.hashes)) == 3


def test_cbz_matches_folder_and_sorts_naturally(chapter_dir: Path, tmp_path: Path) -> None:
    cbz = tmp_path / "ch.cbz"
    with zipfile.ZipFile(cbz, "w") as archive:
        for i, page in enumerate(sorted(chapter_dir.glob("*.png"))):
            archive.writestr(f"ch/{[10, 2, 1][i]}.png", page.read_bytes())
        archive.writestr("__MACOSX/._1.png", b"junk")
        archive.writestr("ch/notes.txt", b"ignored")
    chapter = load_chapter(cbz)
    assert [p.name for p in chapter.pages] == ["1.png", "2.png", "10.png"]


def test_jpeg_size() -> None:
    sof = b"\xff\xc0" + struct.pack(">HBHH", 17, 8, 720, 1280) + b"\x00" * 10
    data = b"\xff\xd8" + b"\xff\xe0" + struct.pack(">H", 4) + b"\x00\x00" + sof
    assert image_size(data) == (1280, 720)


def test_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(ChapterImportError):
        image_size(b"GIF89a")
    with pytest.raises(ChapterImportError, match="no PNG"):
        load_chapter(tmp_path)
    (tmp_path / "x.pdf").write_bytes(b"%PDF")
    with pytest.raises(ChapterImportError, match="Phase 1"):
        load_chapter(tmp_path / "x.pdf")
    (tmp_path / "bad.cbz").write_bytes(b"nope")
    with pytest.raises(ChapterImportError, match="valid CBZ"):
        load_chapter(tmp_path / "bad.cbz")
