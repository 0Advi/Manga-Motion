"""The whole Phase 1 model graph on the demo chapter, with fake engines standing in for the GPU models."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from mangamotion.core.blobs import BlobStore
from mangamotion.core.config import CastReview, Settings
from mangamotion.core.contracts import Timeline
from mangamotion.core.licenses import LicenseError, Profile
from mangamotion.core.lock import load_lock, parse_lock_text
from mangamotion.demo import write_demo_chapter
from mangamotion.ingest.importer import load_chapter
from mangamotion.pipeline.episode import render_video, with_registry_hash
from mangamotion.pipeline.model_stages import episode_id, model_stages
from mangamotion.pipeline.models import ModelHub, ModelMissingError
from mangamotion.pipeline.runner import run_pipeline
from tests.fakes import PAGE_H, PAGE_W, all_engines, demo_pages

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "tests" / "fixtures" / "locks" / "phase1.lock"


@pytest.fixture
def chapter(tmp_path: Path) -> Path:
    out = tmp_path / "demo"
    write_demo_chapter(out, width=PAGE_W, height=PAGE_H, font_path="")  # "" = draw blocks, never a system font
    return out


def settings(tmp_path: Path, **kw: object) -> Settings:
    base = Settings(
        cache_dir=tmp_path / "cache",
        models_dir=tmp_path / "models",
        voice_registry=ROOT / "voices" / "registry.toml",
        width=320,
        height=180,
        cast_review=CastReview.AUTO,
    )
    return with_registry_hash(base.model_copy(update=kw))


def hub(s: Settings, lock_text: str | None = None, engines: dict | None = None) -> ModelHub:
    report = parse_lock_text(lock_text) if lock_text else load_lock(LOCK)
    assert report.ok, report.problems
    return ModelHub(report, s.profile, s.models_dir, engines=engines or all_engines(demo_pages()))


def run(chapter: Path, s: Settings, h: ModelHub) -> tuple[list[str], dict]:
    report, outputs = run_pipeline(load_chapter(chapter), s, stages=model_stages(h), hub=h)
    return [r.status for r in report.results], outputs


def test_demo_chapter_to_a_voiced_timeline_then_from_cache(chapter: Path, tmp_path: Path) -> None:
    s = settings(tmp_path)
    h = hub(s)
    statuses, out = run(chapter, s, h)
    assert set(statuses) == {"ran"}
    timeline = Timeline.model_validate(out["edit.render"]["timeline"])
    assert len(timeline.shots) == 9  # three panels on each of three pages
    assert timeline.episode.burn_in  # research profile
    voiced = out["voice.synthesize"]["lines"]
    # 13 text blocks minus 2 sound effects, which are not voiced
    assert len(voiced) == 11
    # three characters found and drafted (Gate 1 on auto), each with its own designed voice
    assert {x["speaker"] for x in voiced} == {"narrator", "char1", "char2", "char3"}
    assert {x["voice"] for x in voiced} == {"narrator", "cast-char1", "cast-char2", "cast-char3"}
    assert len({x["watermark"]["payload"] for x in voiced}) == 4
    starts = [d.start for d in timeline.dialogue]
    assert starts == sorted(starts) and all(d.end > d.start for d in timeline.dialogue)
    assert timeline.mix_ref and timeline.subtitles_ref and timeline.credits_ref
    blobs = BlobStore(s.cache_dir)
    ass = blobs.get(timeline.subtitles_ref).decode()
    assert ass.count("Dialogue: 0,") == 11
    credits = blobs.get(timeline.credits_ref).decode()
    assert "AI-generated voices" in credits and "Research use only" in credits
    # the VLM loaded once for translation and the director, which run back to back
    assert h.loads.count("qwen3.5-9b") == 1

    statuses, again = run(chapter, s, hub(s))
    assert set(statuses) == {"cached"}
    assert again["edit.render"] == out["edit.render"]


def test_a_lost_blob_makes_its_stage_run_again(chapter: Path, tmp_path: Path) -> None:
    s = settings(tmp_path)
    _, out = run(chapter, s, hub(s))
    blobs = BlobStore(s.cache_dir)
    blobs.path(out["audio.mix"]["track"]).unlink()
    statuses, _ = run(chapter, s, hub(s))
    names = [st.name for st in model_stages(hub(s))]
    assert dict(zip(names, statuses, strict=True))["audio.mix"] == "ran"
    assert blobs.has(out["audio.mix"]["track"])


def test_editing_a_voice_reruns_only_the_voice_stages(chapter: Path, tmp_path: Path) -> None:
    s = settings(tmp_path)
    run(chapter, s, hub(s))
    registry = tmp_path / "registry.toml"
    text = (ROOT / "voices" / "registry.toml").read_text(encoding="utf-8")
    registry.write_text(text.replace("slight smile in the voice", "a hint of gravel"), encoding="utf-8")
    s2 = settings(tmp_path, voice_registry=registry)
    statuses, _ = run(chapter, s2, hub(s2))
    names = [st.name for st in model_stages(hub(s2))]
    ran = {n for n, st in zip(names, statuses, strict=True) if st == "ran"}
    assert {"voice.design", "voice.synthesize", "edit.render"} <= ran
    # Nothing upstream of the voices runs again (audio.mix too stays cached here, because the fake
    # speaker's lines do not depend on the reference clip). Gate 1 re-checks the cast's watermark
    # payloads against the registry, but its output is unchanged, so the script stays cached.
    assert ran <= {"cast.review", "voice.design", "voice.synthesize", "audio.mix", "edit.render"}
    assert "script.translate" not in ran


def test_missing_required_model_is_a_clear_error(tmp_path: Path) -> None:
    s = settings(tmp_path)
    text = LOCK.read_text(encoding="utf-8")
    without_llm = text.replace('id = "qwen3.5-9b"', 'id = "something-else"')
    with pytest.raises(ModelMissingError, match="lock resolve"):
        model_stages(hub(s, without_llm))


def test_optional_models_can_be_absent(chapter: Path, tmp_path: Path) -> None:
    s = settings(tmp_path)
    text = (
        LOCK.read_text(encoding="utf-8")
        .replace('id = "lama"', 'id = "no-lama"')
        .replace('id = "sam2.1-hiera-small"', 'id = "no-sam"')
    )
    statuses, out = run(chapter, s, hub(s, text))
    assert set(statuses) == {"ran"}
    assert out["art.clean_plates"]["inpainted_outside_bubbles"] is False
    assert out["motion.depth"]["masks"] == {}


def test_clean_profile_refuses_a_non_commercial_model(tmp_path: Path) -> None:
    s = settings(tmp_path, profile=Profile.CLEAN)
    text = LOCK.read_text(encoding="utf-8")
    nc = text.replace(
        'id = "depth-anything-v2-small"\nrepo = "example/depth-anything-v2-small"',
        'id = "depth-anything-v2-small"\nrepo = "example/depth-anything-v2-large"',
    )
    nc = nc.replace(
        'repo = "example/depth-anything-v2-large"\nrevision',
        'repo = "example/depth-anything-v2-large"\nrevision',
    )
    # Tag the depth model NC and list it only for research, as the lock check requires.
    blocks = nc.split("[[model]]")
    blocks = [
        b.replace('license_tag = "P"\nprofiles = ["clean", "research"]', 'license_tag = "NC"\nprofiles = ["research"]')
        if "depth-anything" in b
        else b
        for b in blocks
    ]
    h = hub(s, "[[model]]".join(blocks))
    with pytest.raises(LicenseError):
        run_pipeline(load_chapter(ROOT / "tests" / "fixtures" / "chapter"), s, stages=model_stages(h), hub=h)


def test_episode_id_is_always_a_valid_id() -> None:
    assert episode_id("My Chapter (1)") == "My-Chapter-1"
    assert episode_id("...") == "episode"


def test_render_the_episode_with_voices_and_subtitles(chapter: Path, tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("needs ffmpeg")
    s = settings(tmp_path)
    _, out = run(chapter, s, hub(s))
    video = tmp_path / "episode.mp4"
    render_video(out, load_chapter(chapter), s, video, dry=False)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height", "-of", "json", str(video)],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    assert {st["codec_type"] for st in streams} == {"video", "audio"}
    assert (tmp_path / "CREDITS.txt").read_text(encoding="utf-8").startswith("demo")
