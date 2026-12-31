"""Phase 0 'done when': a dry run walks a fixture chapter through stub stages and resumes after a kill."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from mangamotion.core.config import Settings
from mangamotion.core.contracts import Timeline
from mangamotion.core.licenses import LicenseError, LicenseTag, Profile
from mangamotion.ingest.importer import load_chapter
from mangamotion.pipeline.runner import KILL_AFTER_ENV, run_pipeline
from mangamotion.pipeline.stages import STAGES, Stage, stage_order

ROOT = Path(__file__).resolve().parent.parent


def cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    full_env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), **(env or {})}
    return subprocess.run(
        [sys.executable, "-m", "mangamotion", *args],
        cwd=ROOT,
        env=full_env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def statuses(stdout: str) -> dict[str, str]:
    return {s["stage"]: s["status"] for s in json.loads(stdout)["stages"]}


def test_dry_run_and_cache(chapter_dir: Path, tmp_path: Path) -> None:
    settings = Settings(cache_dir=tmp_path / "cache")
    chapter = load_chapter(chapter_dir)
    first, outs = run_pipeline(chapter, settings)
    timeline = outs["edit.render"]
    assert {r.status for r in first.results} == {"ran"}
    manifest = Timeline.model_validate(timeline)
    assert len(manifest.shots) == 3
    assert manifest.episode.license_profile is Profile.RESEARCH
    assert manifest.episode.burn_in
    assert set(manifest.provenance) == {r.output_sha256 for r in first.results[:-1]}

    second, outs2 = run_pipeline(chapter, settings)
    again = outs2["edit.render"]
    assert {r.status for r in second.results} == {"cached"}
    assert again == timeline


def test_param_change_only_reruns_downstream(chapter_dir: Path, tmp_path: Path) -> None:
    chapter = load_chapter(chapter_dir)
    run_pipeline(chapter, Settings(cache_dir=tmp_path))
    report, _ = run_pipeline(chapter, Settings(cache_dir=tmp_path, loudness_lufs=-16.0))
    ran = {r.stage for r in report.results if r.status == "ran"}
    assert ran == {"audio.mix", "edit.render"}


def test_clean_profile_renders_without_burn_in(chapter_dir: Path, tmp_path: Path) -> None:
    _, outs = run_pipeline(load_chapter(chapter_dir), Settings(cache_dir=tmp_path, profile=Profile.CLEAN))
    assert Timeline.model_validate(outs["edit.render"]).episode.burn_in is None


def test_nc_stage_blocked_under_clean(chapter_dir: Path, tmp_path: Path) -> None:
    stages = tuple(
        Stage(
            s.name,
            s.version,
            s.needs,
            s.run,
            s.param_keys,
            license_tag=LicenseTag.NON_COMMERCIAL,
            uses_chapter=s.uses_chapter,
        )
        if s.name == "cast.characters"
        else s
        for s in STAGES
    )
    chapter = load_chapter(chapter_dir)
    with pytest.raises(LicenseError):
        run_pipeline(chapter, Settings(cache_dir=tmp_path, profile=Profile.CLEAN), stages=stages)
    run_pipeline(chapter, Settings(cache_dir=tmp_path, profile=Profile.RESEARCH), stages=stages)


def test_render_gate_catches_nc_artifact_already_in_cache(chapter_dir: Path, tmp_path: Path) -> None:
    """An NC artifact made under research must not slip into a clean render through the cache."""
    stages = tuple(
        Stage(
            s.name,
            s.version,
            s.needs,
            s.run,
            s.param_keys,
            license_tag=LicenseTag.NON_COMMERCIAL,
            uses_chapter=s.uses_chapter,
        )
        if s.name == "art.clean_plates"
        else s
        for s in STAGES
    )
    chapter = load_chapter(chapter_dir)
    run_pipeline(chapter, Settings(cache_dir=tmp_path, profile=Profile.RESEARCH), stages=stages)
    with pytest.raises(LicenseError):
        run_pipeline(chapter, Settings(cache_dir=tmp_path, profile=Profile.CLEAN), stages=stages)


def test_stage_graph_is_checked() -> None:
    stage_order()
    bad = (Stage("b", "0", ("a",), lambda ctx: None),)
    with pytest.raises(ValueError, match="must come first"):
        stage_order(bad)


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL")
def test_resumes_after_kill(tmp_path: Path) -> None:
    cache = str(tmp_path / "cache")
    out = str(tmp_path / "timeline.json")
    common = ["run", "tests/fixtures/chapter", "--dry", "--cache-dir", cache, "--out", out, "--json"]

    killed = cli(*common, env={KILL_AFTER_ENV: "direct.plan"})
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    assert not Path(out).exists()

    resumed = cli(*common)
    assert resumed.returncode == 0, resumed.stderr
    status = statuses(resumed.stdout)
    names = [s.name for s in STAGES]
    done = names[: names.index("direct.plan") + 1]
    assert all(status[n] == "cached" for n in done)
    assert all(status[n] == "ran" for n in names[len(done) :])
    assert Path(out).is_file()

    third = cli(*common)
    assert set(statuses(third.stdout).values()) == {"cached"}


def test_cli_checks() -> None:
    assert cli("lock", "check").returncode == 0
    assert cli("lock", "check", "tests/fixtures/locks/pickle.lock").returncode == 1
    assert cli("lock", "check", "tests/fixtures/locks/nc_in_clean.lock").returncode == 1
    assert cli("licenses", "--check").returncode == 0, cli("licenses", "--check").stderr
    assert cli("schema", "--check").returncode == 0
    assert cli("voices", "check").returncode == 0
    assert cli("run", "tests/fixtures/chapter").returncode == 2  # model run, but models.lock is not pinned yet


def test_cli_demo_draws_the_original_chapter(tmp_path: Path) -> None:
    result = cli("demo", str(tmp_path / "chapter"), "--pages", "2")
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in (tmp_path / "chapter").glob("*.png")) == ["page_001.png", "page_002.png"]
    assert "free to reuse" in (tmp_path / "chapter" / "SOURCE.txt").read_text(encoding="utf-8")
