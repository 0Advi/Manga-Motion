"""Command line: ``mangamotion run``, ``lock check``, ``licenses`` and ``schema``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from mangamotion import __version__
from mangamotion.core.config import Settings, load_settings
from mangamotion.core.licenses import LicenseError, Profile
from mangamotion.core.lock import load_lock
from mangamotion.core.lock import parse_lock_text as load_lock_text
from mangamotion.core.matrix import render_matrix
from mangamotion.core.schema import stale_schemas, write_schemas
from mangamotion.ingest.importer import ChapterImportError, load_chapter
from mangamotion.pipeline.episode import build_hub, render_video, with_registry_hash
from mangamotion.pipeline.runner import StageResult, run_pipeline

if TYPE_CHECKING:
    from mangamotion.pipeline.models import ModelHub

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Manga chapter in, anime-style episode out.")
lock_app = typer.Typer(no_args_is_help=True, help="Check models.lock.")
app.add_typer(lock_app, name="lock")

DEFAULT_CONFIG = Path("config/default.toml")


def _fail(message: str, code: int = 1) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code)


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


@app.command()
def run(
    chapter: Path = typer.Argument(..., help="A folder of PNG/JPEG pages or a .cbz file"),
    dry: bool = typer.Option(False, "--dry", help="Walk the chapter through stub stages, with no models"),
    profile: Profile | None = typer.Option(None, "--profile", help="License profile; the config default is research"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", help="Settings file"),
    cache_dir: Path | None = typer.Option(None, "--cache-dir", help="Where the cache lives"),
    out: Path | None = typer.Option(None, "--out", help="Write the render manifest here"),
    as_json: bool = typer.Option(False, "--json", help="Print the run report as JSON"),
    video: Path | None = typer.Option(None, "--video", help="Also render the episode to this MP4 (needs Pillow and ffmpeg)"),
    preview: bool = typer.Option(False, "--preview", help="Render at 640x360 for a quick look"),
    lock: Path = typer.Option(Path("models.lock"), "--lock", help="Pinned models (model runs only)"),
    models_dir: Path | None = typer.Option(None, "--models-dir", help="Where pinned weights are kept"),
    fetch: bool = typer.Option(True, "--fetch/--no-fetch", help="Download missing pinned weights by exact commit"),
    device: str = typer.Option("auto", "--device", help="auto, cuda or cpu"),
) -> None:
    """Run the pipeline on a chapter, resuming from the cache."""
    size = {"width": 640, "height": 360} if preview else {}
    settings = load_settings(config, profile=profile, cache_dir=cache_dir, models_dir=models_dir, **size)
    try:
        loaded = load_chapter(chapter)
    except ChapterImportError as exc:
        raise _fail(str(exc), 2) from exc

    def show(result: StageResult) -> None:
        if not as_json:
            typer.echo(f"{result.status:>6}  {result.stage:<20} {result.output_sha256[:12]}")

    hub = None
    stages = None
    if not dry:
        from mangamotion.pipeline.model_stages import model_stages
        from mangamotion.pipeline.models import ModelMissingError

        settings = with_registry_hash(settings)
        hub = make_hub(settings, lock, fetch=fetch, device=device)
        try:
            stages = model_stages(hub)
        except ModelMissingError as exc:
            raise _fail(str(exc), 2) from exc

    try:
        report, outputs = run_pipeline(loaded, settings, on_stage=show, hub=hub, **({"stages": stages} if stages else {}))
    except LicenseError as exc:
        raise _fail(f"license gate: {exc}") from exc
    rendered = outputs["edit.render"]
    timeline = rendered.get("timeline", rendered)

    target = out or Path("out") / loaded.name / "timeline.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(timeline, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report.output = target
    if video is not None:
        from mangamotion.edit.render import RenderError

        try:
            render_video(outputs, loaded, settings, video, dry=dry)
        except RenderError as exc:
            raise _fail(f"render: {exc}") from exc
    if as_json:
        typer.echo(json.dumps(report.as_dict(), indent=2))
    else:
        ran = sum(r.status == "ran" for r in report.results)
        typer.echo(f"{len(report.results)} stages ({ran} ran, {len(report.results) - ran} from cache); manifest: {target}")
        if video is not None:
            typer.echo(f"{'animatic' if dry else 'episode'}: {video}")


def make_hub(settings: Settings, lock: Path, *, fetch: bool, device: str) -> ModelHub:
    report = load_lock(lock)
    if not report.ok:
        raise _fail(f"{lock}: " + "; ".join(report.problems), 2)
    return build_hub(settings, report, fetch=fetch, device=device, log=lambda m: typer.echo(m, err=True))


@lock_app.command("check")
def lock_check(path: Path = typer.Argument(Path("models.lock"), help="Lock file to check")) -> None:
    """Fail on pickle weights, unpinned revisions, missing hashes or a license tag a profile does not allow."""
    report = load_lock(path)
    if not report.ok:
        for problem in report.problems:
            typer.echo(f"  {problem}", err=True)
        raise _fail(f"{path}: {len(report.problems)} problem(s)")
    typer.echo(f"{path}: ok ({len(report.models)} model(s))")


@lock_app.command("resolve")
def lock_resolve(
    candidates: Path = typer.Argument(Path("models.candidates.toml"), help="Which repos and files to pin"),
    out: Path = typer.Option(Path("models.lock"), "--out", help="Lock file to write"),
    only: list[str] = typer.Option([], "--only", help="Pin only these candidate ids (keeps the rest of the lock)"),
) -> None:
    """Pin every candidate at the commit its repo is at now: revision, file hashes and a license check.

    Needs to reach huggingface.co. Review the diff of models.lock and commit it: that is the pin.
    """
    from mangamotion.core.hub import UrllibHubClient, load_candidates, merge_lock, render_lock, resolve_all

    cands = load_candidates(candidates)
    report = resolve_all(UrllibHubClient(), cands, only=set(only) or None)
    for skipped in report.skipped:
        typer.echo(f"  skipped optional model {skipped}", err=True)
    if report.problems:
        for problem in report.problems:
            typer.echo(f"  {problem}", err=True)
        raise _fail(f"{len(report.problems)} candidate(s) could not be pinned; {out} was not changed")
    existing = load_lock(out).models if out.is_file() and only else []
    text = render_lock(merge_lock(existing, report.models))
    check = load_lock_text(text)
    if not check.ok:
        raise _fail("the new lock does not pass `lock check`: " + "; ".join(check.problems))
    out.write_text(text, encoding="utf-8")
    typer.echo(f"wrote {out} ({len(check.models)} model(s)); review the diff, then commit it and regenerate LICENSES.md")


models_app = typer.Typer(no_args_is_help=True, help="Download and check pinned models.")
app.add_typer(models_app, name="models")


@models_app.command("fetch")
def models_fetch(
    lock: Path = typer.Option(Path("models.lock"), "--lock"),
    models_dir: Path = typer.Option(Path("models"), "--models-dir"),
    profile: Profile = typer.Option(Profile.RESEARCH, "--profile"),
    only: list[str] = typer.Option([], "--only", help="Model ids to fetch (default: every model the profile allows)"),
) -> None:
    """Download each pinned file by exact commit and verify its sha256 (converting pickle-only checkpoints safely)."""
    from mangamotion.core.hub import HubError, UrllibHubClient, fetch_model

    report = load_lock(lock)
    if not report.ok:
        raise _fail(f"{lock} has problems; run `mangamotion lock check`")
    client = UrllibHubClient()
    for model in report.models:
        if (only and model.id not in only) or profile not in model.profiles:
            continue
        try:
            path = fetch_model(client, model, models_dir, log=lambda m: typer.echo(m, err=True))
        except HubError as exc:
            raise _fail(str(exc)) from exc
        typer.echo(f"ok  {model.id:<26} {model.revision[:12]}  {path}")


@app.command()
def demo(
    out: Path = typer.Argument(Path("demo/chapter"), help="Folder to write the demo pages to"),
    pages: int = typer.Option(3, "--pages", min=1, max=30),
    font: Path | None = typer.Option(None, "--font", help="A Japanese font (default: Noto CJK if installed)"),
) -> None:
    """Draw the original demo chapter (free to reuse), so the pipeline can run without anyone's manga."""
    from mangamotion.demo import find_font, write_demo_chapter

    chosen = str(font) if font else find_font()
    if chosen is None:
        typer.echo(
            "no Japanese font found: characters are drawn as blocks, so OCR will read nothing. "
            "Install fonts-noto-cjk for real text.",
            err=True,
        )
    for path in write_demo_chapter(out, pages=pages, font_path=chosen):
        typer.echo(f"wrote {path}")


@app.command()
def doctor(
    lock: Path = typer.Option(Path("models.lock"), "--lock"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config"),
    models_dir: Path | None = typer.Option(None, "--models-dir"),
    fetch: bool = typer.Option(True, "--fetch/--no-fetch"),
    device: str = typer.Option("auto", "--device"),
) -> None:
    """Load every model once and run it on a tiny input, so a broken pin fails in seconds, not mid-episode."""
    from mangamotion.pipeline.doctor import run_checks

    settings = load_settings(config, models_dir=models_dir)
    hub = make_hub(settings, lock, fetch=fetch, device=device)
    failed = 0
    for role, ok, detail in run_checks(hub):
        typer.echo(f"{'ok  ' if ok else 'FAIL'}  {role:<14} {detail}")
        failed += 0 if ok else 1
    hub.release()
    if failed:
        raise _fail(f"{failed} model check(s) failed")


voices_app = typer.Typer(no_args_is_help=True, help="Check the voice registry.")
app.add_typer(voices_app, name="voices")


@voices_app.command("check")
def voices_check(path: Path = typer.Argument(Path("voices/registry.toml"), help="Registry file")) -> None:
    """Fail on unregistered origins, impersonating descriptions, missing consent or credits, reused watermarks."""
    from mangamotion.voice.registry import load_registry

    registry = load_registry(path)
    if not registry.ok:
        for problem in registry.problems:
            typer.echo(f"  {problem}", err=True)
        raise _fail(f"{path}: {len(registry.problems)} problem(s)")
    typer.echo(f"{path}: ok ({len(registry.voices)} voice(s))")


@app.command()
def licenses(
    lock: Path = typer.Option(Path("models.lock"), "--lock"),
    output: Path = typer.Option(Path("LICENSES.md"), "--output"),
    check: bool = typer.Option(False, "--check", help="Fail if the committed file is out of date"),
) -> None:
    """Generate the license matrix from models.lock."""
    report = load_lock(lock)
    if not report.ok:
        raise _fail(f"{lock} has problems; run `mangamotion lock check` first")
    text = render_matrix(report)
    if check:
        current = output.read_text(encoding="utf-8") if output.is_file() else ""
        if current != text:
            raise _fail(f"{output} is out of date; run `mangamotion licenses`")
        typer.echo(f"{output}: up to date")
        return
    output.write_text(text, encoding="utf-8")
    typer.echo(f"wrote {output}")


@app.command()
def schema(
    directory: Path = typer.Option(Path("schemas"), "--dir"),
    check: bool = typer.Option(False, "--check", help="Fail if the committed schemas are out of date"),
) -> None:
    """Export the data contracts as JSON Schema."""
    if check:
        stale = stale_schemas(directory)
        if stale:
            raise _fail(f"out of date in {directory}: {', '.join(stale)}; run `mangamotion schema`")
        typer.echo(f"{directory}: up to date")
        return
    for path in write_schemas(directory):
        typer.echo(f"wrote {path}")


def main() -> None:
    app()
