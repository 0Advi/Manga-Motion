from __future__ import annotations

from pathlib import Path

import pytest

from mangamotion.core.contracts import BBox, Camera, DialogueLine, Layout, VoiceAsset
from mangamotion.core.licenses import LicenseTag, Profile
from mangamotion.core.lock import LockedFile, LockedModel
from mangamotion.edit.credits import render_credits
from mangamotion.edit.subtitles import ass_escape, ass_time, render_ass
from mangamotion.ingest.reading_order import reading_order
from mangamotion.motion.camera import camera_path
from mangamotion.voice.registry import VoiceRegistryError, lint_description, load_registry, parse_registry

ROOT = Path(__file__).resolve().parent.parent


def b(x: float, y: float, w: float, h: float) -> BBox:
    return BBox(x=x, y=y, w=w, h=h)


# ---- reading order -------------------------------------------------------------------------

# A classic 2x2 manga grid:  [B][A]
#                            [D][C]
GRID = [b(0, 0, 90, 90), b(100, 0, 90, 90), b(0, 100, 90, 90), b(100, 100, 90, 90)]


def test_manga_reads_right_to_left_top_to_bottom() -> None:
    assert reading_order(GRID, Layout.MANGA_RTL) == [1, 0, 3, 2]


def test_western_reads_left_to_right() -> None:
    assert reading_order(GRID, Layout.WESTERN_LTR) == [0, 1, 2, 3]


def test_tall_panel_on_the_right_is_read_first_then_its_stack() -> None:
    # [B][  ]
    # [C][A ]   A is a tall panel spanning both rows on the right.
    panels = [b(100, 0, 90, 190), b(0, 0, 90, 90), b(0, 100, 90, 90)]
    assert reading_order(panels, Layout.MANGA_RTL) == [0, 1, 2]


def test_wide_top_panel_then_row() -> None:
    panels = [b(0, 100, 90, 90), b(0, 0, 190, 90), b(100, 100, 90, 90)]
    assert reading_order(panels, Layout.MANGA_RTL) == [1, 2, 0]


def test_small_overlap_at_gutter_still_cuts() -> None:
    panels = [b(0, 0, 92, 90), b(90, 0, 100, 90)]
    assert reading_order(panels, Layout.MANGA_RTL) == [1, 0]


def test_overlapping_panels_fall_back_to_rows() -> None:
    # Two panels overlap heavily (an inset); neither gutter exists.
    panels = [b(0, 0, 190, 190), b(120, 20, 60, 60)]
    assert sorted(reading_order(panels, Layout.MANGA_RTL)) == [0, 1]


def test_webtoon_top_to_bottom_and_empty() -> None:
    panels = [b(0, 500, 100, 100), b(0, 0, 100, 100)]
    assert reading_order(panels, Layout.WEBTOON_TTB) == [1, 0]
    assert reading_order([], Layout.MANGA_RTL) == []


# ---- voice registry ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Sounds like a famous anime hero",
        "the voice of Goku",
        "an impression of a news anchor",
        "clone this speaker",
        "deep voice, CV: someone",
        "same seiyuu as the anime",
        "voiced by a well-known actor",
    ],
)
def test_impersonation_descriptions_fail(text: str) -> None:
    assert lint_description(text)


def test_plain_descriptions_pass_and_denylist_applies() -> None:
    assert lint_description("bright teenage voice, fast, a little breathless") == []
    assert lint_description("gravelly old sailor", frozenset({"Sailor Steve"})) == []
    assert lint_description("like Sailor Steve", frozenset({"Sailor Steve"}))


def test_repo_registry_is_valid() -> None:
    reg = load_registry(ROOT / "voices" / "registry.toml")
    assert reg.ok, reg.problems
    assert reg.get("narrator").license_tag is LicenseTag.PERMISSIVE


def voice_toml(id_: str, payload: int, **extra: str) -> str:
    fields = {
        "id": f'"{id_}"',
        "origin": '"designed"',
        "description": '"low and warm"',
        "engine": '"e@1"',
        "license": '"MIT"',
        "license_tag": '"P"',
        "watermark_payload": str(payload),
    }
    fields.update(extra)
    return "[[voice]]\n" + "\n".join(f"{k} = {v}" for k, v in fields.items()) + "\n"


def test_registry_rules() -> None:
    reg = parse_registry(voice_toml("a", 1) + voice_toml("b", 1))
    assert any("watermark payload" in p for p in reg.problems)
    reg = parse_registry(voice_toml("a", 1, description='"sounds like my favourite actor"'))
    assert any("real person" in p for p in reg.problems)
    reg = parse_registry(voice_toml("a", 1, origin='"preset"'))
    assert any("credit" in p for p in reg.problems)
    reg = parse_registry(voice_toml("a", 1, origin='"consented"'))
    assert any("consent_record_id" in p for p in reg.problems)
    with pytest.raises(VoiceRegistryError):
        parse_registry(voice_toml("a", 1)).get("someone-else")


def test_content_rules() -> None:
    reg = parse_registry(voice_toml("a", 1, content_rules='["swearword"]'))
    assert reg.check_script("a", "What a SWEARWORD day")
    assert reg.check_script("a", "Nice day") == []


# ---- subtitles -----------------------------------------------------------------------------


def test_ass_time() -> None:
    assert ass_time(0) == "0:00:00.00"
    assert ass_time(61.257) == "0:01:01.26"
    assert ass_time(3725.5) == "1:02:05.50"
    with pytest.raises(ValueError):
        ass_time(-1)


def test_ass_escape_blocks_override_tags() -> None:
    assert "{" not in ass_escape(r"{\pos(0,0)}hi") and "\\" not in ass_escape(r"a\Nb")
    assert ass_escape("two\nlines") == "two lines"


def test_render_ass() -> None:
    lines = [
        DialogueLine(line_id="l2", speaker="hero", text="Run!", audio=None, start=2.0, end=2.8),
        DialogueLine(line_id="l1", speaker="narrator", text="Night fell.", audio=None, start=0.0, end=1.5),
        DialogueLine(line_id="l3", speaker="hero", text="", audio=None, start=3.0, end=3.5),
    ]
    text = render_ass(lines, {"hero": "Aki, the hero"})
    events = [ln for ln in text.splitlines() if ln.startswith("Dialogue:")]
    assert len(events) == 2
    assert events[0].endswith("Night fell.") and ",Narration," in events[0]
    assert ",Aki  the hero," in events[1]


# ---- credits -------------------------------------------------------------------------------


def test_credits_disclose_ai_voices_and_research_use() -> None:
    model = LockedModel(
        "magi",
        "o/magi",
        "a" * 40,
        "research only",
        LicenseTag.NON_COMMERCIAL,
        (Profile.RESEARCH,),
        (),
        (LockedFile("m.safetensors", "b" * 64),),
    )
    voice = VoiceAsset.model_validate(
        {
            "id": "narrator",
            "origin": "designed",
            "description": "calm",
            "engine": "qwen3-tts@x",
            "license": "Apache-2.0",
            "license_tag": "P",
            "watermark_payload": 1,
        }
    )
    text = render_credits(
        title="Ep 1", source_credit="Original manga by the author", profile=Profile.RESEARCH, models=[model], voices=[voice]
    )
    assert "AI-generated voices" in text
    assert "designed from a text description" in text
    assert "[non-commercial]" in text
    assert "Research use only" in text
    clean = render_credits(title="Ep 1", source_credit="x", profile=Profile.CLEAN, models=[], voices=[])
    assert "Research" not in clean


# ---- camera --------------------------------------------------------------------------------


@pytest.mark.parametrize("camera", list(Camera))
def test_camera_stays_inside_and_keeps_aspect(camera: Camera) -> None:
    for w, h in [(1920, 1080), (800, 1200), (3000, 900)]:
        path = camera_path(camera, w, h, 48)
        assert len(path) == 48
        for c in path:
            assert c.x >= -1e-6 and c.y >= -1e-6
            assert c.x + c.w <= w + 1e-6 and c.y + c.h <= h + 1e-6
            assert abs(c.w / c.h - 16 / 9) < 1e-6


def test_zoom_moves_in_and_pan_moves() -> None:
    zoom = camera_path(Camera.ZOOM, 1920, 1080, 24)
    assert zoom[-1].w < zoom[0].w
    pan = camera_path(Camera.PAN, 3000, 900, 24)
    assert pan[-1].x < pan[0].x  # right to left
    assert camera_path(Camera.SHAKE, 1920, 1080, 10, seed=1) == camera_path(Camera.SHAKE, 1920, 1080, 10, seed=1)
    with pytest.raises(ValueError):
        camera_path(Camera.STATIC, 10, 10, 0)


# ---- CPU render ----------------------------------------------------------------------------


def test_animatic_renders_an_mp4(tmp_path: Path) -> None:
    import json
    import os
    import shutil
    import subprocess
    import sys

    pytest.importorskip("PIL")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("needs ffmpeg")
    video = tmp_path / "ep.mp4"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    args = [
        "run",
        "tests/fixtures/chapter",
        "--dry",
        "--preview",
        "--cache-dir",
        str(tmp_path / "c"),
        "--out",
        str(tmp_path / "t.json"),
    ]
    done = subprocess.run(
        [sys.executable, "-m", "mangamotion", *args, "--video", str(video)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=width,height,nb_frames,codec_name", "-of", "json", str(video)],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert (stream["width"], stream["height"], stream["codec_name"]) == (640, 360, "h264")
    assert int(stream["nb_frames"]) == 3 * 3 * 24


def test_widen_puts_a_tall_page_on_a_wide_canvas() -> None:
    image = pytest.importorskip("PIL.Image")
    from mangamotion.edit.render import widen

    tall = image.new("RGB", (90, 160), (255, 255, 255))
    wide = widen(tall, 16 / 9)
    assert wide.size == (284, 160)
    assert widen(image.new("RGB", (320, 180)), 16 / 9).size == (320, 180)
