"""ASS subtitles straight from the TTS timings, so every line is timed exactly."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from mangamotion.core.contracts import DialogueLine

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, \
Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Dialogue,Noto Sans,{size},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,3,1,2,60,60,50,1
Style: Narration,Noto Sans,{size},&H00E0F0FF,&H000000FF,&H00000000,&H64000000,0,1,0,0,100,100,0,0,1,3,1,8,60,60,50,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ass_time(seconds: float) -> str:
    """ASS timestamps are h:mm:ss.cc (centiseconds)."""
    if seconds < 0:
        raise ValueError("negative timestamp")
    cs = round(seconds * 100)
    h, rest = divmod(cs, 360000)
    m, rest = divmod(rest, 6000)
    s, cs = divmod(rest, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def ass_escape(text: str) -> str:
    """Neutralise override blocks and escape codes, and keep each event on one line."""
    text = " ".join(text.replace("\r", "").split("\n"))
    return text.replace("\\", "\u2216").replace("{", "(").replace("}", ")")


def render_ass(
    lines: Sequence[DialogueLine],
    speaker_names: Mapping[str, str] | None = None,
    *,
    width: int = 1920,
    height: int = 1080,
    narrator_id: str = "narrator",
) -> str:
    names = speaker_names or {}
    size = max(24, height // 18)
    out = [HEADER.format(width=width, height=height, size=size)]
    for line in sorted(lines, key=lambda d: (d.start, d.line_id)):
        if not line.text.strip() or line.end <= line.start:
            continue
        style = "Narration" if line.speaker == narrator_id else "Dialogue"
        name = ass_escape(names.get(line.speaker, line.speaker)).replace(",", " ")
        out.append(f"Dialogue: 0,{ass_time(line.start)},{ass_time(line.end)},{style},{name},0,0,0,,{ass_escape(line.text)}\n")
    return "".join(out)
