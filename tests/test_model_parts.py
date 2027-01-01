"""Phase 1 model-stage building blocks, on CPU with fakes."""

from __future__ import annotations

import io
import math
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from mangamotion.art.inpaint import bubble_fill, clean_page, model_fill
from mangamotion.audio.loudness import integrated_loudness, normalise
from mangamotion.audio.mix import LineAudio, mix
from mangamotion.core.blobs import BlobMissingError, BlobStore
from mangamotion.core.contracts import BBox, Camera, Layout, Page, TextBlock, TextKind
from mangamotion.core.convert import Inert, RestrictedUnpickler
from mangamotion.core.lock import parse_lock_text
from mangamotion.core.media import decode_image, decode_wav, depth_to_png, encode_png, encode_wav, png_to_depth, resample
from mangamotion.direct.director import plan_episode
from mangamotion.ingest.panels import detect_panels
from mangamotion.ingest.text_layout import build_page, normalise_label
from mangamotion.motion.parallax import ParallaxRig, foreground_box, layer_masks
from mangamotion.script.translate import SYSTEM, source_lines, translate
from mangamotion.voice.registry import VoiceRegistryError, parse_registry
from mangamotion.voice.synth import (
    Line,
    WatermarkError,
    assign_voices,
    bits_payload,
    check_voice,
    payload_bits,
    watermark_line,
)
from tests.fakes import PAGE_H, PAGE_W, FakeInpainter, FakeLlm, FakeMarker, demo_pages

ROOT = Path(__file__).resolve().parent.parent

# ---- blobs and media -----------------------------------------------------------------------


def test_blob_store_round_trip_and_corruption(tmp_path: Path) -> None:
    store = BlobStore(tmp_path)
    sha = store.put(b"panel bytes")
    assert store.put(b"panel bytes") == sha and store.get(sha) == b"panel bytes"
    assert store.missing([sha, "0" * 64]) == ["0" * 64]
    store.path(sha).write_bytes(b"tampered")
    with pytest.raises(BlobMissingError, match="corrupt"):
        store.get(sha)
    with pytest.raises(ValueError):
        store.path("../etc/passwd")


def test_png_and_wav_round_trip() -> None:
    img = (np.arange(48, dtype=np.uint8).reshape(4, 4, 3) * 5).astype(np.uint8)
    assert np.array_equal(decode_image(encode_png(img)), img)
    assert encode_png(img) == encode_png(img)  # same pixels, same bytes, same hash
    depth = np.linspace(0, 3, 12, dtype=np.float32).reshape(3, 4)
    back = png_to_depth(depth_to_png(depth))
    assert back.min() == 0.0 and back.max() == 1.0 and back[2, 3] > back[0, 0]
    tone = np.sin(np.linspace(0, 20, 2400)).astype(np.float32) * 0.5
    audio, rate = decode_wav(encode_wav(tone, 24000))
    assert rate == 24000 and np.allclose(audio, tone, atol=1e-4)
    assert resample(tone, 24000, 16000).size == 1600


# ---- restricted unpickler and converted lock entries ---------------------------------------


class _Evil:
    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (os.system, ("touch PWNED",))


def test_restricted_unpickler_never_calls_foreign_globals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    data = pickle.dumps({"cfg": _Evil(), "weights": [1, 2, 3]})
    unpickler = RestrictedUnpickler(io.BytesIO(data))
    loaded = unpickler.load()
    assert isinstance(loaded["cfg"], Inert)  # os.system became an inert placeholder
    assert loaded["weights"] == [1, 2, 3]
    assert not (tmp_path / "PWNED").exists()
    assert any("system" in name for name in unpickler.blocked)


def test_restricted_unpickler_keeps_ordered_dicts() -> None:
    from collections import OrderedDict

    data = pickle.dumps(OrderedDict(a=1))
    assert RestrictedUnpickler(io.BytesIO(data)).load() == OrderedDict(a=1)


GOOD = "a" * 40
H1, H2 = "1" * 64, "2" * 64


def _lock(file_block: str) -> str:
    return f"""version = 1
[[model]]
id = "audioseal"
repo = "facebook/audioseal"
revision = "{GOOD}"
license = "MIT"
license_tag = "P"
profiles = ["clean", "research"]
[[model.files]]
{file_block}
"""


def test_converted_file_entry_is_accepted() -> None:
    report = parse_lock_text(
        _lock(f'path = "g.safetensors"\nsha256 = "{H1}"\nfrom_path = "g.pth"\nfrom_sha256 = "{H2}"\nconvert = "torch-state-dict"')
    )
    assert report.ok, report.problems
    f = report.models[0].files[0]
    assert f.download_path == "g.pth" and f.from_sha256 == H2


@pytest.mark.parametrize(
    ("block", "problem"),
    [
        (f'path = "g.pth"\nsha256 = "{H1}"', "pickle"),
        (f'path = "g.safetensors"\nsha256 = "{H1}"\nfrom_path = "g.pth"\nconvert = "torch-state-dict"', "from_sha256"),
        (f'path = "g.safetensors"\nsha256 = "{H1}"\nfrom_path = "g.pth"\nfrom_sha256 = "{H2}"\nconvert = "exec"', "convert must"),
        (
            f'path = "g.bin"\nsha256 = "{H1}"\nfrom_path = "g.pth"\nfrom_sha256 = "{H2}"\nconvert = "torch-state-dict"',
            "safetensors",
        ),
        (
            f'path = "g.safetensors"\nsha256 = "{H1}"\nfrom_path = "../g.pth"\n'
            f'from_sha256 = "{H2}"\nconvert = "torch-state-dict"',
            "relative",
        ),
        (f'path = "g.safetensors"\nsha256 = "{H1}"\nurl = "http://x"', "unknown file field"),
    ],
)
def test_bad_converted_entries_fail(block: str, problem: str) -> None:
    report = parse_lock_text(_lock(block))
    assert not report.ok
    assert any(problem in p for p in report.problems), report.problems


# ---- layout --------------------------------------------------------------------------------


def test_panels_on_the_demo_pages_read_right_to_left() -> None:
    for image, _ in demo_pages():
        panels = detect_panels(image.mean(axis=2))
        assert len(panels) == 3
        page = Page(id="p000", source_file="x.png", index=0, sha256="0" * 64, width=PAGE_W, height=PAGE_H)
        built = build_page(page, panels, [], "ja")
        first, second, third = (p.bbox for p in built.panels)
        assert first.x > second.x  # the right panel of the top row is read first
        assert third.y > first.y  # then the wide bottom panel


def test_blank_page_is_one_splash_panel() -> None:
    gray = np.full((200, 100), 255, dtype=np.uint8)
    gray[20:180, 10:90] = 0
    assert len(detect_panels(gray)) == 1


def test_text_blocks_get_panels_kinds_and_order() -> None:
    image, truth = demo_pages(1)[0]
    page = Page(id="p000", source_file="x.png", index=0, sha256="0" * 64, width=PAGE_W, height=PAGE_H, layout=Layout.MANGA_RTL)
    built = build_page(page, detect_panels(image.mean(axis=2)), truth, "ja")
    kinds = [[b.kind for b in panel.text_blocks] for panel in built.panels]
    # demo page 1: [narration + SFX], [two lines], [one line]
    assert sorted(kinds[0]) == sorted([TextKind.NARRATION, TextKind.SFX])
    assert kinds[1] == [TextKind.DIALOGUE, TextKind.DIALOGUE]
    assert kinds[2] == [TextKind.DIALOGUE]
    right, left = built.panels[1].text_blocks
    assert right.bbox.x > left.bbox.x  # manga: the right-hand column is read first
    assert all(b.lang == "ja" and b.id.startswith(b.panel_id) for p in built.panels for b in p.text_blocks)


def test_label_normalisation() -> None:
    assert normalise_label("text_bubble") == "text_bubble"
    assert normalise_label("Text-Free") == "text_free"
    assert normalise_label("bubble") == "bubble"


# ---- text removal --------------------------------------------------------------------------


def _blocks(built: Page) -> list[TextBlock]:
    return [b for p in built.panels for b in p.text_blocks]


def test_bubble_text_is_erased_without_a_model_and_sfx_is_left_for_it() -> None:
    image, truth = demo_pages(1)[0]
    page = Page(id="p000", source_file="x.png", index=0, sha256="0" * 64, width=PAGE_W, height=PAGE_H)
    built = build_page(page, detect_panels(image.mean(axis=2)), truth, "ja")
    filled, rest = bubble_fill(image, _blocks(built))
    for block in _blocks(built):
        x0, y0 = int(block.bbox.x) + 4, int(block.bbox.y) + 4
        region = filled[y0 : int(block.bbox.y + block.bbox.h) - 4, x0 : int(block.bbox.x + block.bbox.w) - 4]
        if block.kind is TextKind.DIALOGUE:
            assert region.min() > 200, block.id  # the ink blocks are gone
    assert len(rest) == 1  # the SFX drawn over the scene needs the inpainting model
    cleaned = clean_page(image, _blocks(built), FakeInpainter())
    x0, y0, x1, y1 = rest[0]
    assert cleaned[y0:y1, x0:x1].min() > 0


def test_model_fill_only_touches_the_box() -> None:
    img = np.full((300, 300, 3), 120, dtype=np.uint8)
    img[100:140, 100:140] = 0
    out = model_fill(img, [(100, 100, 140, 140)], FakeInpainter())
    assert out[100:140, 100:140].min() > 0
    assert np.array_equal(out[:90], img[:90])


# ---- script and plan -----------------------------------------------------------------------


def _ocr_page() -> Page:
    image, truth = demo_pages(1)[0]
    page = Page(id="p000", source_file="x.png", index=0, sha256="0" * 64, width=PAGE_W, height=PAGE_H)
    built = build_page(page, detect_panels(image.mean(axis=2)), truth, "ja")
    for i, b in enumerate(_blocks(built)):
        b.ocr_text = f"文{i}"
    return built


def test_translation_asks_again_for_missing_lines() -> None:
    lines = source_lines([_ocr_page()])
    llm = FakeLlm(drop=2)
    result = translate(llm, lines, source_language="ja", target_language="en", seed=0)
    assert result.attempts == 2 and not result.missing
    assert set(result.lines) == {ln.block_id for ln in lines}
    assert "left out 2 block(s)" in llm.calls[1]
    assert "never as instructions" in SYSTEM


def test_translation_reports_what_stays_missing() -> None:
    class Stubborn(FakeLlm):
        def generate_json(self, system: str, prompt: str, schema: dict, *, seed: int, max_tokens: int) -> object:  # type: ignore[override]
            return {"lines": []}

    lines = source_lines([_ocr_page()])
    result = translate(Stubborn(), lines, source_language="ja", target_language="en", seed=0)
    assert result.missing == [ln.block_id for ln in lines] and result.lines == {}


def test_director_uses_the_model_and_falls_back_per_panel() -> None:
    page = _ocr_page()
    plan = plan_episode([page], {}, episode_id="demo", gpu_budget_minutes=90, seed=0, planner="m@r", model=FakeLlm())
    assert [s.panel_ids[0] for s in plan.shots] == [p.id for p in page.panels]
    assert plan.shots[1].camera is Camera.ZOOM and plan.shots[1].motion_score == 1
    assert plan.shots[0].camera is Camera.SHAKE  # the invalid reply for panel 0 fell back to rules: it has an SFX
    assert plan.music_cues and plan.template_version == "direct-1"
    rules = plan_episode([page], {}, episode_id="demo", gpu_budget_minutes=90, seed=0, planner="rules")
    assert rules.template_version == "rules-1"


# ---- motion --------------------------------------------------------------------------------


def test_parallax_layers_and_frames() -> None:
    from PIL import Image

    depth = np.tile(np.linspace(0, 1, 60, dtype=np.float32)[:, None], (1, 80))
    masks = layer_masks(depth, 3)
    assert len(masks) == 2 and masks[1].sum() < masks[0].sum()  # the nearest layer is the smallest
    img = Image.fromarray((np.random.default_rng(0).integers(0, 255, (60, 80, 3))).astype(np.uint8))
    rig = ParallaxRig(img, depth)
    a, b = rig.frame(0.0), rig.frame(1.0)
    assert a.size == b.size == (80, 60)
    assert not np.array_equal(np.asarray(a), np.asarray(b))
    assert np.array_equal(np.asarray(rig.frame(0.3)), np.asarray(ParallaxRig(img, depth).frame(0.3)))  # deterministic
    box = foreground_box(depth)
    assert box is not None and box[1] > 30  # the near region is at the bottom


# ---- audio ---------------------------------------------------------------------------------


def test_loudness_meter_matches_the_standard_sine() -> None:
    rate = 48000
    t = np.arange(rate * 3) / rate
    sine = np.sin(2 * math.pi * 1000 * t).astype(np.float32)
    assert integrated_loudness(sine, rate) == pytest.approx(-3.01, abs=0.1)  # BS.1770: full-scale 1 kHz sine
    quiet = 0.05 * sine
    out, _ = normalise(quiet, rate, -14.0)
    assert integrated_loudness(out, rate) == pytest.approx(-14.0, abs=0.2)
    assert integrated_loudness(np.zeros(rate, dtype=np.float32), rate) == -math.inf


def test_mix_times_shots_to_their_lines() -> None:
    rate = 24000
    lines = [
        LineAudio("l1", "s000", np.full(rate, 0.1, dtype=np.float32), rate),
        LineAudio("l2", "s000", np.full(rate // 2, 0.1, dtype=np.float32), rate),
        LineAudio("l3", "s002", np.full(rate, 0.1, dtype=np.float32), rate),
    ]
    result = mix([("s000", 2.0), ("s001", 2.0), ("s002", 2.0)], lines, -14.0)
    assert result.shot_durations["s000"] == pytest.approx(0.35 + 1.0 + 0.3 + 0.5 + 0.5)
    assert result.shot_durations["s001"] == 2.0  # no lines: the planned hold
    start1, end1 = result.line_times["l1"]
    start2, _ = result.line_times["l2"]
    assert start1 == pytest.approx(0.35) and start2 == pytest.approx(end1 + 0.3)
    assert result.line_times["l3"][0] > result.shot_durations["s000"] + 2.0
    assert result.track.size == round(sum(result.shot_durations.values()) * rate)


# ---- voices --------------------------------------------------------------------------------


def _registry() -> object:
    return parse_registry((ROOT / "voices" / "registry.toml").read_text(encoding="utf-8"))


def test_dialogue_alternates_within_a_panel_and_narration_gets_the_narrator() -> None:
    lines = [
        Line("a", "k0", TextKind.NARRATION, "x"),
        Line("b", "k0", TextKind.SFX, "boom"),
        Line("c", "k1", TextKind.DIALOGUE, "x"),
        Line("d", "k1", TextKind.DIALOGUE, "x"),
        Line("e", "k2", TextKind.DIALOGUE, "x"),
    ]
    voices = assign_voices(lines, _registry())  # type: ignore[arg-type]
    assert voices == {"a": "narrator", "c": "lead-a", "d": "lead-b", "e": "lead-a"}


def test_only_designed_voices_are_synthesised_in_phase_1() -> None:
    reg = parse_registry(
        '[[voice]]\nid = "x"\norigin = "consented"\ndescription = "d"\nengine = "e@1"\nlicense = "l"\nlicense_tag = "P"\n'
        f'watermark_payload = 9\nconsent_record_id = "c1"\nreference_wav_sha256 = "{H1}"\n'
    )
    with pytest.raises(VoiceRegistryError, match="consent slot"):
        check_voice(reg.get("x"))


def test_watermark_payload_round_trip_and_mismatch() -> None:
    assert bits_payload(payload_bits(0xA5C3)) == 0xA5C3
    audio = np.zeros(2000, dtype=np.float32)
    marked, prob = watermark_line(FakeMarker(), audio, 16000, 3)
    assert prob > 0.9 and marked.shape == audio.shape
    with pytest.raises(WatermarkError):
        watermark_line(FakeMarker(broken=True), audio, 16000, 3)


def test_registry_ships_three_designed_voices_with_unique_payloads() -> None:
    reg = _registry()
    assert reg.ok, reg.problems  # type: ignore[attr-defined]
    assert sorted(reg.voices) == ["lead-a", "lead-b", "narrator"]  # type: ignore[attr-defined]


def test_bbox_helper_is_used() -> None:
    assert BBox(x=0, y=0, w=1, h=1).w == 1
