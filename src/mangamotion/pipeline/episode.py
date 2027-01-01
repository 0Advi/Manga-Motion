"""Glue between the CLI and the pipeline for model runs: the hub, the registry hash and the video.

Kept apart from the CLI so the tests can drive a whole model run, render included,
without Typer.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from mangamotion.core.cache import sha256_bytes
from mangamotion.core.config import Settings
from mangamotion.core.lock import LockedModel, LockReport
from mangamotion.ingest.importer import Chapter
from mangamotion.pipeline.models import ModelHub


def with_registry_hash(settings: Settings) -> Settings:
    """Put the voice registry's hash into the settings, so editing a voice recomputes the voice stages."""
    path = settings.voice_registry
    digest = sha256_bytes(path.read_bytes()) if path.is_file() else ""
    return settings.model_copy(update={"voice_registry_sha": digest})


def default_cast_file(chapter: Path) -> Path:
    """Where a chapter's cast file lives: inside a page folder, or next to a .cbz."""
    return chapter / "cast.toml" if chapter.is_dir() else chapter.with_name(f"{chapter.stem}.cast.toml")


def with_cast_file(settings: Settings, path: Path) -> Settings:
    """Point the settings at a cast file and put its hash in, so editing the cast recomputes what follows Gate 1."""
    digest = sha256_bytes(path.read_bytes()) if path.is_file() else ""
    return settings.model_copy(update={"cast_file": path, "cast_file_sha": digest})


def build_hub(
    settings: Settings,
    report: LockReport,
    *,
    fetch: bool,
    device: str,
    log: Callable[[str], None] = lambda _m: None,
    engines: dict[str, Any] | None = None,
) -> ModelHub:
    from mangamotion.core.hub import UrllibHubClient, fetch_model

    client = UrllibHubClient()

    def fetcher(model: LockedModel) -> Path:
        if fetch:
            return fetch_model(client, model, settings.models_dir, log=log)
        return settings.models_dir / model.id / model.revision

    return ModelHub(
        report, settings.profile, settings.models_dir, roles=settings.models, fetcher=fetcher, device=device, engines=engines
    )


def render_video(outputs: dict[str, Any], chapter: Chapter, settings: Settings, video: Path, *, dry: bool) -> None:
    from mangamotion.core.contracts import ShotPlan, Timeline
    from mangamotion.edit.render import render_timeline

    if dry:
        stills = {page.sha256: page.data for page in chapter.pages}
        render_timeline(
            Timeline.model_validate(outputs["edit.render"]), ShotPlan.model_validate(outputs["direct.plan"]), stills, video
        )
        return
    from mangamotion.core.blobs import BlobStore

    blobs = BlobStore(settings.cache_dir)
    timeline = Timeline.model_validate(outputs["edit.render"]["timeline"])
    plan = ShotPlan.model_validate(outputs["direct.plan"]["plan"])
    clips = outputs["motion.render_shots"]["clips"]
    stills = {c["src"]: blobs.get(c["src"]) for c in clips}
    depth = {
        c["shot_id"]: (blobs.get(c["depth"]), blobs.get(c["mask"]) if c.get("mask") else None) for c in clips if c.get("depth")
    }
    render_timeline(
        timeline,
        plan,
        stills,
        video,
        subtitles_ass=blobs.get(timeline.subtitles_ref).decode("utf-8") if timeline.subtitles_ref else None,
        depth=depth,
        audio_wav=blobs.get(timeline.mix_ref) if timeline.mix_ref else None,
        credits=blobs.get(timeline.credits_ref).decode("utf-8") if timeline.credits_ref else None,
    )
    if timeline.credits_ref:
        video.with_name("CREDITS.txt").write_bytes(blobs.get(timeline.credits_ref))
