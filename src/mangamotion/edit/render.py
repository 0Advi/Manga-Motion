"""Render a timeline to MP4 on CPU: an animatic with Ken Burns camera moves.

This is the always-available render path. Every shot is drawn from its still (the clean
plate in a model run, the source page in a dry run), animated with depth parallax when
the shot has a depth map, moved with its camera path, given the research burn-in when the
profile asks for one, and piped as raw frames into FFmpeg. Subtitles are burned with
libass, the mixed voice track is muxed in, and an end card shows the credits. Nothing
here needs a GPU, so it also renders the Gate 3 animatic preview before any expensive
generation.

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
from mangamotion.motion.parallax import ParallaxRig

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


def widen_canvas(img: Image, aspect: float) -> tuple[Image, tuple[int, int]]:
    """A static 16:9 background (blurred copy) and where the sharp panel goes on it."""
    w, h = img.size
    if w / h >= aspect * 0.98:
        return img.copy(), (0, 0)
    canvas = widen(img, aspect)
    return canvas, ((canvas.width - w) // 2, 0)


def _end_card(text: str, width: int, height: int) -> Image:
    from PIL import Image as PILImage
    from PIL import ImageDraw, ImageFont

    card = PILImage.new("RGB", (width, height), (8, 8, 12))
    draw = ImageDraw.Draw(card)
    lines = text.strip().splitlines()[:28]
    size = max(10, min(height // 30, int(height * 0.8 / max(1, len(lines)))))
    font = ImageFont.load_default(size=size)
    y = (height - len(lines) * int(size * 1.3)) // 2
    for line in lines:
        box = draw.textbbox((0, 0), line, font=font)
        draw.text(((width - (box[2] - box[0])) // 2, y), line, font=font, fill=(235, 235, 235))
        y += int(size * 1.3)
    return card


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
    depth: Mapping[str, tuple[bytes, bytes | None]] | None = None,
    audio_wav: bytes | None = None,
    credits: str | None = None,
    credits_s: float = 4.0,
) -> Path:
    """Render ``timeline`` to ``out``.

    ``stills`` maps a shot's ``src`` sha256 to image bytes. ``depth`` maps a shot id to its depth
    PNG and optional foreground mask PNG, which turns the shot into a parallax shot.
    """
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
        audio_in: list[str] = []
        audio_out: list[str] = []
        if audio_wav:
            (Path(tmp) / "mix.wav").write_bytes(audio_wav)
            audio_in = ["-i", "mix.wav"]
            audio_out = ["-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-af", "apad", "-shortest"]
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
            *audio_in,
            *vf,
            *audio_out,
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
                plate = PILImage.open(io.BytesIO(stills[shot.src])).convert("RGB")
                rig = None
                if depth and shot.shot_id in depth:
                    from mangamotion.core.media import decode_image, png_to_depth

                    depth_png, mask_png = depth[shot.shot_id]
                    mask = decode_image(mask_png, "L") > 127 if mask_png else None
                    rig = ParallaxRig(plate, png_to_depth(depth_png), mask)
                canvas, offset = widen_canvas(plate, aspect)
                frames = max(1, round(shot.dur * ep.fps))
                path = camera_path(cameras.get(shot.shot_id, Camera.STATIC), canvas.width, canvas.height, frames, aspect=aspect)
                for i, crop in enumerate(path):
                    if rig is not None:
                        base = canvas.copy()
                        base.paste(rig.frame(i / max(1, frames - 1)), offset)
                    else:
                        base = canvas
                    frame = base.resize(
                        (ep.width, ep.height),
                        PILImage.Resampling.LANCZOS,
                        box=(crop.x, crop.y, crop.x + crop.w, crop.y + crop.h),
                    )
                    if ep.burn_in:
                        frame = _burn_in(frame, ep.burn_in)
                    proc.stdin.write(frame.tobytes())
            if credits:
                card = _end_card(credits, ep.width, ep.height)
                if ep.burn_in:
                    card = _burn_in(card, ep.burn_in)
                data = card.tobytes()
                for _ in range(max(1, round(credits_s * ep.fps))):
                    proc.stdin.write(data)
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
