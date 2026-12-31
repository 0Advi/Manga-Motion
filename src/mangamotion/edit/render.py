"""Render a timeline to MP4 on CPU: an animatic with Ken Burns camera moves.

This is the always-available render path. Every shot is drawn from its still (the source
page until colorization and outpainting land), moved with its camera path, given the
research burn-in when the profile asks for one, and piped as raw frames into FFmpeg.
Subtitles are burned with libass. Nothing here needs a GPU, so it also renders the
Gate 3 animatic preview before any expensive generation.

Needs the ``render`` extra (Pillow and NumPy) and an ``ffmpeg`` binary on PATH.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mangamotion.core.contracts import Camera, ShotPlan, Timeline
from mangamotion.motion.camera import camera_path

if TYPE_CHECKING:
    from PIL.Image import Image


class RenderError(Exception):
    pass


@dataclass(frozen=True)
class RenderOptions:
    crf: int = 20
    preset: str = "veryfast"
    ffmpeg: str = "ffmpeg"


def _require_pillow() -> None:
    try:
        import PIL  # noqa: F401
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on the environment
        raise RenderError("rendering needs Pillow: pip install 'mangamotion[render]'") from exc


def widen(img: Image, aspect: float) -> Image:
    """Put a page that is taller than the frame on a 16:9 canvas over a blurred copy of itself."""
    from PIL import Image as PILImage
    from PIL import ImageFilter

    w, h = img.size
    if w / h >= aspect * 0.98:
        return img
    canvas_w = round(h * aspect)
    scale = canvas_w / w
    back = img.resize((canvas_w, round(h * scale)), PILImage.Resampling.BILINEAR)
    top = (back.height - h) // 2
    back = back.crop((0, top, canvas_w, top + h)).filter(ImageFilter.GaussianBlur(radius=max(4, h // 40)))
    back = PILImage.blend(back, PILImage.new("RGB", back.size, (0, 0, 0)), 0.45)
    back.paste(img, ((canvas_w - w) // 2, 0))
    return back


def _burn_in(frame: Image, text: str) -> Image:
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(frame)
    size = max(10, frame.height // 36)
    font = ImageFont.load_default(size=size)
    box = draw.textbbox((0, 0), text, font=font)
    pad = size // 2
    x = frame.width - (box[2] - box[0]) - pad * 2
    y = frame.height - (box[3] - box[1]) - pad * 2
    draw.rectangle((x - pad, y - pad, frame.width - pad, frame.height - pad), fill=(0, 0, 0))
    draw.text((x, y - box[1]), text, font=font, fill=(255, 255, 255))
    return frame


def render_timeline(
    timeline: Timeline,
    plan: ShotPlan,
    stills: Mapping[str, bytes],
    out: Path,
    *,
    subtitles_ass: str | None = None,
    options: RenderOptions | None = None,
) -> Path:
    """Render ``timeline`` to ``out``. ``stills`` maps a shot's ``src`` sha256 to image bytes."""
    _require_pillow()
    from PIL import Image as PILImage

    opts = options or RenderOptions()
    if shutil.which(opts.ffmpeg) is None:
        raise RenderError(f"{opts.ffmpeg} was not found on PATH")
    ep = timeline.episode
    if ep.width % 2 or ep.height % 2:
        raise RenderError("width and height must be even for H.264")
    cameras = {s.id: s.camera for s in plan.shots}
    aspect = ep.width / ep.height
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="mm-render-") as tmp:
        vf = []
        if subtitles_ass:
            (Path(tmp) / "subs.ass").write_text(subtitles_ass, encoding="utf-8")
            vf = ["-vf", "subtitles=filename=subs.ass"]
        cmd = [
            opts.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{ep.width}x{ep.height}",
            "-r",
            str(ep.fps),
            "-i",
            "-",
            *vf,
            "-c:v",
            "libx264",
            "-preset",
            opts.preset,
            "-crf",
            str(opts.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out.resolve()),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, cwd=tmp)
        assert proc.stdin is not None
        try:
            for shot in timeline.shots:
                if shot.src is None or shot.src not in stills:
                    raise RenderError(f"shot {shot.shot_id} has no still to render")
                img = widen(PILImage.open(io.BytesIO(stills[shot.src])).convert("RGB"), aspect)
                frames = max(1, round(shot.dur * ep.fps))
                for crop in camera_path(cameras.get(shot.shot_id, Camera.STATIC), img.width, img.height, frames, aspect=aspect):
                    frame = img.resize(
                        (ep.width, ep.height),
                        PILImage.Resampling.LANCZOS,
                        box=(crop.x, crop.y, crop.x + crop.w, crop.y + crop.h),
                    )
                    if ep.burn_in:
                        frame = _burn_in(frame, ep.burn_in)
                    proc.stdin.write(frame.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RenderError(f"ffmpeg failed: {stderr.strip()[-500:]}")
    return out
