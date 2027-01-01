"""``mangamotion doctor``: load each pinned model once and run it on a tiny input.

A wrong pin, a missing file or an API change then shows up in a minute at the top of the
notebook instead of an hour into an episode. Each check loads one model, runs it and lets
the hub unload it before the next.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Any

from mangamotion.backends.engines import VoiceReference
from mangamotion.pipeline.models import DEFAULT_MODELS, OPTIONAL_ROLES, ModelHub

Check = Callable[[Any, dict[str, Any]], str]


def _page() -> Any:
    import numpy as np

    from mangamotion.demo import find_font, make_page

    return np.asarray(make_page(0, 600, 850, find_font()))


def _detector(engine: Any, state: dict[str, Any]) -> str:
    found = engine.detect(_page())
    kinds = sorted({d.label for d in found})
    if not found:
        raise RuntimeError("no boxes on the demo page")
    return f"{len(found)} boxes on the demo page ({', '.join(kinds)})"


def _ocr(engine: Any, state: dict[str, Any]) -> str:
    page = _page()
    text, conf = engine.read([page[40:330, 450:560]])[0]
    return f"read {text[:20]!r} (confidence {conf:.2f}) from a demo bubble"


def _people(engine: Any, state: dict[str, Any]) -> str:
    import numpy as np

    from mangamotion.demo import make_page

    found = engine.detect(np.asarray(make_page(0, 600, 850, None)))
    state["people"] = found
    # The demo page's figures are simple shapes, so zero boxes is not a failure; a crash or a bad label is.
    labels = sorted({d.label for d in found}) or ["none"]
    return f"{len(found)} box(es) on the demo page (labels: {', '.join(labels)}); check on a real manga page too"


def _embed(engine: Any, state: dict[str, Any]) -> str:
    import numpy as np

    a: Any = np.full((160, 96, 3), 230, dtype=np.uint8)
    a[20:60, 30:66] = 40
    b = a.copy()
    b[70:150, 20:76] = 90
    feats = engine.embed([a, a.copy(), b])
    d = np.asarray(engine.differences(feats))
    if d.shape != (3, 3):
        raise RuntimeError(f"differences came back as shape {d.shape}")
    return f"{len(feats[0])}-d features; same crop differs by {float(d[0, 1]):.3f}, threshold {engine.threshold:.3f}"


def _llm(engine: Any, state: dict[str, Any]) -> str:
    schema = {"type": "object", "properties": {"en": {"type": "string"}}, "required": ["en"], "additionalProperties": False}
    reply = engine.generate_json("Translate Japanese to English.", "猫が灯をともした。", schema, seed=0, max_tokens=64)
    if not isinstance(reply, dict) or not reply.get("en"):
        raise RuntimeError(f"no schema-shaped reply: {reply!r}")
    return f"translated a test line: {reply['en'][:40]!r}"


def _inpaint(engine: Any, state: dict[str, Any]) -> str:
    import numpy as np

    img: Any = np.full((512, 512, 3), 200, dtype=np.uint8)
    img[200:300, 200:300] = 0
    mask: Any = np.zeros((512, 512), dtype=bool)
    mask[200:300, 200:300] = True
    out = engine.inpaint(img, mask)
    return f"filled a 100x100 hole (mean inside now {float(out[200:300, 200:300].mean()):.0f}, was 0)"


def _depth(engine: Any, state: dict[str, Any]) -> str:
    d = engine.depth(_page())
    state["depth"] = d
    return f"depth map {d.shape[1]}x{d.shape[0]}, range {float(d.min()):.2f} to {float(d.max()):.2f}"


def _segment(engine: Any, state: dict[str, Any]) -> str:
    masks = engine.segment(_page(), [(30.0, 393.0, 579.0, 821.0)])
    return f"mask covering {100 * float(masks[0].mean()):.0f}% of the page"


def _design(engine: Any, state: dict[str, Any]) -> str:
    text = "The lighthouse was lit again tonight."
    audio, rate = engine.design(text, "Calm adult narrator, warm mid-low register, unhurried.", "English")
    state["reference"] = VoiceReference(audio=audio, sample_rate=rate, text=text)
    return f"designed a voice: {len(audio) / rate:.1f} s at {rate} Hz"


def _clone(engine: Any, state: dict[str, Any]) -> str:
    ref = state.get("reference")
    if ref is None:
        raise RuntimeError("needs the voice designer check to pass first")
    wavs, rate = engine.speak(ref, ["Who lit it, then?"], "English")
    return f"spoke a line in the designed voice: {len(wavs[0]) / rate:.1f} s"


def _watermark(engine: Any, state: dict[str, Any]) -> str:
    import numpy as np

    from mangamotion.voice.synth import watermark_line

    ref = state.get("reference")
    if ref is not None:
        audio, rate = ref.audio, ref.sample_rate
    else:
        rate = 16000
        t = np.arange(rate * 2) / rate
        audio = (0.3 * np.sin(2 * math.pi * 220 * t)).astype(np.float32)
    _, prob = watermark_line(engine, audio, rate, 0xA5C3)
    return f"embedded payload 0xA5C3 and read it back (p={prob:.2f})"


CHECKS: dict[str, Check] = {
    "text_detector": _detector,
    "ocr": _ocr,
    "character_detector": _people,
    "head_detector": _people,
    "character_embedder": _embed,
    "llm": _llm,
    "inpaint": _inpaint,
    "depth": _depth,
    "segment": _segment,
    "voice_design": _design,
    "voice_clone": _clone,
    "watermark": _watermark,
}


def run_checks(hub: ModelHub) -> Iterator[tuple[str, bool, str]]:
    state: dict[str, Any] = {}
    for role in DEFAULT_MODELS:
        if not hub.has(role):
            if role in OPTIONAL_ROLES:
                yield role, True, "not pinned (optional)"
            else:
                yield role, False, f"{hub.roles[role]!r} is not in models.lock for the {hub.profile.value} profile"
            continue
        try:
            yield role, True, CHECKS[role](hub.engine(role), state)
        except Exception as exc:  # noqa: BLE001 - report every failure, keep checking the rest
            yield role, False, f"{type(exc).__name__}: {exc}"[:300]
