"""An original demo chapter, drawn in code, so the pipeline can be shown without anyone's manga.

Three pages, read right to left, with framed panels, simple drawn scenery, three recurring
characters drawn as simple shapes (Aoi, Ren and Mio), white speech bubbles whose tails
point at the speaker, vertical Japanese lines, a narration box and sound effects. The story and
every line are written for this repo, so the chapter is free to reuse under the repo's
license. With a Japanese font installed (Colab and Kaggle: ``fonts-noto-cjk``) the text is
real and the OCR can read it; without one, each character is drawn as a small ink block,
which is enough for the CPU tests (layout, bubble fill, parallax).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
)


@dataclass(frozen=True)
class Bubble:
    text: str
    kind: str = "dialogue"  # dialogue, narration or sfx
    speaker: str | None = None  # who says it (dialogue only): a key of CHARACTERS


# The demo cast: drawn as simple shapes, each with its own silhouette and fill.
CHARACTERS = ("aoi", "ren", "mio")

# page -> panels (right to left, top to bottom) -> what is said in each
STORY: list[list[list[Bubble]]] = [
    [
        [Bubble("海辺の町、冬。", "narration"), Bubble("ザザーン", "sfx")],
        [Bubble("ここが、あの灯台？", speaker="aoi"), Bubble("うん。毎晩、誰かが灯をともしている。", speaker="ren")],
        [Bubble("でも、灯台守はもういないはず…", speaker="aoi")],
    ],
    [
        [Bubble("じゃあ、誰が？", speaker="ren")],
        [Bubble("ギィ…", "sfx")],
        [Bubble("扉が、開いてる。", speaker="aoi"), Bubble("行ってみよう。", speaker="ren")],
    ],
    [
        [Bubble("二人は階段をのぼった。", "narration")],
        [Bubble("待って、私も行く！", speaker="mio")],
        [Bubble("…あれは、猫？", speaker="aoi"), Bubble("灯をともしていたのは、君だったの？", speaker="ren")],
    ],
]

# page -> panels -> who is in the panel, from right to left
CAST_IN_PANEL: list[list[tuple[str, ...]]] = [
    [(), ("ren", "aoi"), ("aoi", "ren")],
    [("ren",), ("aoi", "ren"), ("ren", "aoi")],
    [(), ("mio",), ("ren", "mio", "aoi")],
]


def find_font() -> str | None:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def _panel_boxes(width: int, height: int, margin: int, gutter: int, page: int) -> list[tuple[int, int, int, int]]:
    """Three panels: a wide top row split in two (right first), then a wide bottom panel; varies by page."""
    inner_w, inner_h = width - 2 * margin, height - 2 * margin
    top_h = int(inner_h * (0.45 if page % 2 == 0 else 0.55))
    split = int(inner_w * (0.55 if page != 1 else 0.4))
    y_mid = margin + top_h
    right = (margin + split + gutter // 2, margin, width - margin, y_mid - gutter // 2)
    left = (margin, margin, margin + split - gutter // 2, y_mid - gutter // 2)
    bottom = (margin, y_mid + gutter // 2, width - margin, height - margin)
    return [right, left, bottom]


def _scenery(draw: Any, box: tuple[int, int, int, int], rng: random.Random, figure: bool = True) -> None:
    x0, y0, x1, y1 = box
    horizon = y0 + int((y1 - y0) * rng.uniform(0.45, 0.7))
    for i in range(0, y1 - horizon, 6):  # sea hatching
        shade = 150 + (i * 3) % 80
        draw.line((x0 + 2, horizon + i, x1 - 2, horizon + i), fill=(shade, shade, shade), width=2)
    # a lighthouse or a figure, drawn as simple shapes
    cx = x0 + int((x1 - x0) * rng.uniform(0.25, 0.75))
    tower_w = max(12, (x1 - x0) // 10)
    draw.rectangle((cx - tower_w // 2, y0 + (horizon - y0) // 3, cx + tower_w // 2, horizon), fill=(70, 70, 70))
    draw.ellipse(
        (cx - tower_w, y0 + (horizon - y0) // 3 - tower_w, cx + tower_w, y0 + (horizon - y0) // 3 + tower_w // 2),
        fill=(40, 40, 40),
    )
    fx = x0 + int((x1 - x0) * rng.uniform(0.1, 0.35))
    fh = (y1 - y0) // 3
    if figure:  # a distant passer-by, only in panels without the cast
        draw.ellipse((fx - fh // 8, y1 - fh - fh // 4, fx + fh // 8, y1 - fh), fill=(30, 30, 30))
        draw.rectangle((fx - fh // 6, y1 - fh, fx + fh // 6, y1 - 4), fill=(55, 55, 55))


def _character(
    draw: Any, name: str, cx: int, floor: int, height: int
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Draw one cast member standing on ``floor``. Returns (body box, head box)."""
    if name == "mio":
        height = int(height * 0.72)
    head_r = max(6, height // 7)
    top = floor - height
    hx, hy = cx, top + head_r
    w = max(10, height // 3)
    ink, skin = (20, 20, 20), (235, 235, 235)
    if name == "aoi":  # long dark hair, a grey dress
        draw.rectangle((hx - head_r - 3, hy, hx + head_r + 3, hy + head_r * 3), fill=ink)
        draw.polygon(
            [(cx - w // 2, hy + head_r), (cx + w // 2, hy + head_r), (cx + w, floor), (cx - w, floor)], fill=(110, 110, 110)
        )
    elif name == "ren":  # short hair, a striped shirt
        draw.rectangle((cx - w // 2, hy + head_r, cx + w // 2, floor), fill=(245, 245, 245), outline=ink, width=2)
        for y in range(hy + head_r + 4, floor, 8):
            draw.line((cx - w // 2, y, cx + w // 2, y), fill=ink, width=3)
    else:  # mio: pigtails, a dark dotted smock
        draw.ellipse((hx - head_r * 2, hy - head_r // 2, hx - head_r, hy + head_r // 2), fill=ink)
        draw.ellipse((hx + head_r, hy - head_r // 2, hx + head_r * 2, hy + head_r // 2), fill=ink)
        draw.rectangle((cx - w // 2, hy + head_r, cx + w // 2, floor), fill=(60, 60, 60))
        for y in range(hy + head_r + 6, floor - 2, 10):
            for x in range(cx - w // 2 + 4, cx + w // 2 - 2, 10):
                draw.ellipse((x, y, x + 4, y + 4), fill=(230, 230, 230))
    draw.ellipse((hx - head_r, hy - head_r, hx + head_r, hy + head_r), fill=skin, outline=ink, width=3)
    if name == "ren":
        draw.chord((hx - head_r, hy - head_r, hx + head_r, hy + head_r), 180, 360, fill=ink)
    elif name == "aoi":
        draw.chord((hx - head_r, hy - head_r, hx + head_r, hy + head_r), 190, 350, fill=ink)
    body = (cx - max(w, head_r * 2) - 4, top - 2, cx + max(w, head_r * 2) + 4, floor)
    if name == "mio":
        body = (hx - head_r * 2 - 2, top - 2, hx + head_r * 2 + 2, floor)
    head = (hx - head_r, hy - head_r, hx + head_r, hy + head_r)
    return body, head


def _tail(draw: Any, shape: tuple[int, int, int, int], target: tuple[int, int], outline: int = 3) -> None:
    """A speech-bubble tail from the ellipse ``shape`` towards ``target``; call before the inset fill."""
    import math

    x0, y0, x1, y1 = shape
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    angle = math.atan2((target[1] - cy) / ry, (target[0] - cx) / rx)
    spread = 0.22
    base = [(cx + 0.8 * rx * math.cos(angle + d), cy + 0.8 * ry * math.sin(angle + d)) for d in (-spread, spread)]
    edge = (cx + rx * math.cos(angle), cy + ry * math.sin(angle))
    dx, dy = target[0] - edge[0], target[1] - edge[1]
    dist = math.hypot(dx, dy) or 1.0
    reach = min(max(0.6 * dist, 0.45 * min(rx, ry)), 1.1 * min(rx, ry))
    tip = (edge[0] + dx / dist * reach, edge[1] + dy / dist * reach)
    draw.polygon([base[0], tip, base[1]], fill=(255, 255, 255), outline=(0, 0, 0), width=outline)


def _vertical_text(
    draw: Any, text: str, x_right: int, y_top: int, size: int, font: Any, max_chars: int
) -> tuple[int, int, int, int]:
    """Columns right to left, characters top to bottom. Returns the text box."""
    columns = [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
    for c, column in enumerate(columns):
        x = x_right - (c + 1) * int(size * 1.2)
        for r, ch in enumerate(column):
            y = y_top + r * int(size * 1.1)
            if font is not None:
                draw.text((x, y), ch, font=font, fill=(0, 0, 0))
            else:  # no Japanese font: a small ink block per character keeps the layout right
                pad = size // 5
                draw.rectangle((x + pad, y + pad, x + size - pad, y + size - pad), fill=(0, 0, 0))
    width = len(columns) * int(size * 1.2)
    height = min(len(text), max_chars) * int(size * 1.1)
    return x_right - width, y_top, x_right, y_top + height


def make_page(
    index: int, width: int = 1200, height: int = 1700, font_path: str | None = None, boxes: list[Any] | None = None
) -> Any:
    """Draw page ``index``. If ``boxes`` is given, the ground-truth detections are appended to it."""
    from PIL import Image, ImageDraw, ImageFont

    from mangamotion.backends.engines import Detection

    truth: list[Any] = boxes if boxes is not None else []

    def note(label: str, box: tuple[int, int, int, int]) -> None:
        truth.append(Detection(label, float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1]), 0.99))

    rng = random.Random(1000 + index)  # noqa: S311 - drawing, not security
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    margin, gutter = width // 20, width // 30
    size = width // 32
    font = ImageFont.truetype(font_path, size) if font_path else None
    for p, box in enumerate(_panel_boxes(width, height, margin, gutter, index)):
        x0, y0, x1, y1 = box
        present = CAST_IN_PANEL[index % len(CAST_IN_PANEL)][p]
        _scenery(draw, box, rng, figure=not present)
        heads: dict[str, tuple[int, int]] = {}
        for k, name in enumerate(present):  # right to left, standing on the panel floor
            cx = x1 - int((x1 - x0) * (k + 0.7) / (len(present) + 0.4))
            body, head = _character(draw, name, cx, y1 - max(4, height // 200), int((y1 - y0) * 0.32))
            note("person", body)
            note("head", head)
            heads[name] = ((head[0] + head[2]) // 2, (head[1] + head[3]) // 2)
        draw.rectangle(box, outline=(0, 0, 0), width=max(3, width // 300))
        bubbles = STORY[index % len(STORY)][p]
        slot_right = x1 - size
        for bubble in bubbles:
            if bubble.kind == "dialogue":  # speech bubbles stay above the cast's heads
                max_chars = max(3, int(0.6 * (y1 - y0)) // int(size * 1.1) - 1)
            else:
                max_chars = max(3, (y1 - y0) // int(size * 1.1) - 4)
            n_cols = -(-len(bubble.text) // max_chars)
            bw = n_cols * int(size * 1.2)
            bh = min(len(bubble.text), max_chars) * int(size * 1.1)
            top = y0 + size + (rng.randrange(0, size) if bubble.kind == "dialogue" else 0)
            if bubble.kind == "sfx":
                big = ImageFont.truetype(font_path, size * 2) if font_path else None
                note(
                    "text_free",
                    _vertical_text(
                        draw, bubble.text, x0 + (x1 - x0) // 3 + size * 2, y0 + (y1 - y0) // 3, size * 2, big, max_chars
                    ),
                )
                continue
            pad = size // 2 + size // 4
            left = slot_right - bw
            if bubble.kind == "narration":
                draw.rectangle(
                    (left - pad, top - pad, slot_right + pad, top + bh + pad), fill=(255, 255, 255), outline=(0, 0, 0), width=3
                )
            else:
                shape = (left - pad * 2, top - pad * 2, slot_right + pad * 2, top + bh + pad * 2)
                draw.ellipse(shape, fill=(255, 255, 255), outline=(0, 0, 0), width=3)
                if bubble.speaker in heads:
                    _tail(draw, shape, heads[bubble.speaker])
                    draw.ellipse((shape[0] + 4, shape[1] + 4, shape[2] - 4, shape[3] - 4), fill=(255, 255, 255))
                note("bubble", shape)
            text_box = _vertical_text(draw, bubble.text, slot_right, top, size, font, max_chars)
            note("text_free" if bubble.kind == "narration" else "text_bubble", text_box)
            slot_right = left - pad * 5
    return img


def write_demo_chapter(
    out: Path, pages: int = 3, width: int = 1200, height: int = 1700, font_path: str | None = None
) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    font = find_font() if font_path is None else (font_path or None)  # "" = no font, draw ink blocks
    paths = []
    for i in range(pages):
        path = out / f"page_{i + 1:03d}.png"
        make_page(i, width, height, font).save(path, format="PNG", optimize=False)
        paths.append(path)
    (out / "SOURCE.txt").write_text(
        "Original demo chapter drawn by mangamotion.demo. Story and lines written for the MangaMotion repo; "
        "free to reuse under the repo's MIT license.\n",
        encoding="utf-8",
    )
    return paths
