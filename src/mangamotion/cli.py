"""Command line: ``mangamotion run``, ``lock check``, ``licenses`` and ``schema``."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from mangamotion import __version__
from mangamotion.core.config import load_settings
from mangamotion.core.licenses import LicenseError, Profile
from mangamotion.core.lock import load_lock
from mangamotion.core.matrix import render_matrix
from mangamotion.core.schema import stale_schemas, write_schemas
from mangamotion.ingest.importer import ChapterImportError, load_chapter
from mangamotion.pipeline.runner import StageResult, run_pipeline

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
    dry: bool = typer.Option(False, "--dry", help="Walk the chapter through stub stages (the only mode in Phase 0)"),
    profile: Profile | None = typer.Option(None, "--profile", help="License profile; the config default is research"),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", help="Settings file"),
    cache_dir: Path | None = typer.Option(None, "--cache-dir", help="Where the cache lives"),
    out: Path | None = typer.Option(None, "--out", help="Write the render manifest here"),
    as_json: bool = typer.Option(False, "--json", help="Print the run report as JSON"),
    video: Path | None = typer.Option(None, "--video", help="Also render the animatic to this MP4 (needs Pillow and ffmpeg)"),
    preview: bool = typer.Option(False, "--preview", help="Render at 640x360 for a quick look"),
) -> None:
    """Run the pipeline on a chapter, resuming from the cache."""
    if not dry:
        raise _fail("only --dry runs exist in Phase 0; real stages arrive in Phase 1", 2)
    size = {"width": 640, "height": 360} if preview else {}
    settings = load_settings(config, profile=profile, cache_dir=cache_dir, **size)
    try:
        loaded = load_chapter(chapter)
    except ChapterImportError as exc:
        raise _fail(str(exc), 2) from exc

    def show(result: StageResult) -> None:
        if not as_json:
            typer.echo(f"{result.status:>6}  {result.stage:<20} {result.output_sha256[:12]}")

    try:
        report, outputs = run_pipeline(loaded, settings, on_stage=show)
        timeline = outputs["edit.render"]
    except LicenseError as exc:
        raise _fail(f"license gate: {exc}") from exc

    target = out or Path("out") / loaded.name / "timeline.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(timeline, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report.output = target
    if video is not None:
        from mangamotion.core.contracts import ShotPlan, Timeline
        from mangamotion.edit.render import RenderError, render_timeline

        stills = {page.sha256: page.data for page in loaded.pages}
        try:
            render_timeline(Timeline.model_validate(timeline), ShotPlan.model_validate(outputs["direct.plan"]), stills, video)
        except RenderError as exc:
            raise _fail(f"render: {exc}") from exc
    if as_json:
        typer.echo(json.dumps(report.as_dict(), indent=2))
    else:
        ran = sum(r.status == "ran" for r in report.results)
        typer.echo(f"{len(report.results)} stages ({ran} ran, {len(report.results) - ran} from cache); manifest: {target}")
        if video is not None:
            typer.echo(f"animatic: {video}")


@lock_app.command("check")
def lock_check(path: Path = typer.Argument(Path("models.lock"), help="Lock file to check")) -> None:
    """Fail on pickle weights, unpinned revisions, missing hashes or a license tag a profile does not allow."""
    report = load_lock(path)
    if not report.ok:
        for problem in report.problems:
            typer.echo(f"  {problem}", err=True)
        raise _fail(f"{path}: {len(report.problems)} problem(s)")
    typer.echo(f"{path}: ok ({len(report.models)} model(s))")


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
