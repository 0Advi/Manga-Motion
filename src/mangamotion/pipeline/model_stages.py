"""The Phase 1 stage graph with real models: a chapter in, a voiced and subtitled motion comic out.

Same runner, same cache and same contracts as the dry run; only the stage bodies differ.
Each stage asks the :class:`~mangamotion.pipeline.models.ModelHub` for the engine of a
role, and its cache key carries the exact model revisions it used (from ``models.lock``),
so re-pinning one model recomputes exactly the stages downstream of it. Images and audio
go to the blob store and are referenced by sha256.

Order matters for the GPU: translation and the director share the VLM, so they run back
to back and it loads once; TTS and the watermark model are loaded one after the other
inside the voice stage.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mangamotion.core.blobs import BlobStore
from mangamotion.core.contracts import (
    DialogueLine,
    Episode,
    Page,
    ShotPlan,
    Timeline,
    TimelineShot,
)
from mangamotion.core.licenses import burn_in_text, check_artifacts
from mangamotion.core.media import decode_image, decode_wav, depth_to_png, encode_png, encode_wav
from mangamotion.pipeline.models import ModelHub
from mangamotion.pipeline.stages import Stage, StageContext

Array = Any
VOICE_REGISTRY = Path("voices/registry.toml")


def _hub(ctx: StageContext) -> ModelHub:
    if ctx.hub is None:
        raise RuntimeError("model stages need a ModelHub")
    hub: ModelHub = ctx.hub
    return hub


def _blobs(ctx: StageContext) -> BlobStore:
    if ctx.blobs is None:
        raise RuntimeError("model stages need a BlobStore")
    store: BlobStore = ctx.blobs
    return store


def _pages(data: Any) -> list[Page]:
    return [Page.model_validate(p) for p in data["pages"]]


def _dump(pages: list[Page]) -> list[Any]:
    return [p.model_dump(mode="json") for p in pages]


def episode_id(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._:-]+", "-", name).strip("-.") or "episode"
    return cleaned[:120] if cleaned[0].isalnum() else f"e{cleaned}"[:120]


# ---- ingest ------------------------------------------------------------------------------


def import_pages(ctx: StageContext) -> Any:
    from mangamotion.ingest.text_layout import guess_layout

    blobs = _blobs(ctx)
    layout = guess_layout(ctx.settings.source_language)
    pages = []
    for i, src in enumerate(ctx.chapter.pages):
        sha = blobs.put(src.data)
        pages.append(
            Page(id=f"p{i:03d}", source_file=src.name, index=i, sha256=sha, width=src.width, height=src.height, layout=layout)
        )
    return {"pages": _dump(pages), "blobs": [p.sha256 for p in pages]}


def detect_layout(ctx: StageContext) -> Any:
    from mangamotion.ingest.panels import detect_panels
    from mangamotion.ingest.text_layout import build_page

    blobs, hub = _blobs(ctx), _hub(ctx)
    detector = hub.engine("text_detector")
    out = []
    for page in _pages(ctx.inputs["ingest.import"]):
        rgb = decode_image(blobs.get(page.sha256))
        panels = detect_panels(rgb.mean(axis=2))
        out.append(build_page(page, panels, detector.detect(rgb), ctx.settings.source_language))
    return {"pages": _dump(out)}


def read_text(ctx: StageContext) -> Any:
    blobs, hub = _blobs(ctx), _hub(ctx)
    pages = _pages(ctx.inputs["ingest.layout"])
    ocr = hub.engine("ocr")
    for page in pages:
        gray = decode_image(blobs.get(page.sha256), "L")
        blocks = [b for panel in page.panels for b in panel.text_blocks]
        crops = []
        for b in blocks:
            x0, y0 = int(b.bbox.x), int(b.bbox.y)
            crops.append(gray[y0 : int(b.bbox.y + b.bbox.h), x0 : int(b.bbox.x + b.bbox.w)])
        for block, (text, conf) in zip(blocks, ocr.read(crops) if crops else [], strict=True):
            block.ocr_text = text.strip()
            block.ocr_conf = max(0.0, min(1.0, float(conf)))
    return {"pages": _dump(pages)}


def find_cast(ctx: StageContext) -> Any:
    """Phase 2 adds character detection, CCIP clustering and Gate 1. Phase 1 has no cast."""
    return {"cast": []}


# ---- script and plan ---------------------------------------------------------------------


def write_script(ctx: StageContext) -> Any:
    from mangamotion.script.translate import TEMPLATE_VERSION, source_lines, translate

    pages = _pages(ctx.inputs["ingest.ocr"])
    lines = source_lines(pages)
    if ctx.settings.source_language == ctx.settings.dub_language:
        result = {ln.block_id: {"translation": ln.text, "emotion": "neutral"} for ln in lines}
        return {"lang": ctx.settings.dub_language, "lines": result, "missing": [], "template": "copy"}
    llm = _hub(ctx).engine("llm")
    tr = translate(
        llm,
        lines,
        source_language=ctx.settings.source_language,
        target_language=ctx.settings.dub_language,
        seed=ctx.settings.seed,
    )
    return {"lang": ctx.settings.dub_language, "lines": tr.lines, "missing": tr.missing, "template": TEMPLATE_VERSION}


def plan_shots(ctx: StageContext) -> Any:
    from mangamotion.direct.director import plan_episode

    hub = _hub(ctx)
    pages = _pages(ctx.inputs["ingest.ocr"])
    script = ctx.inputs["script.translate"]["lines"]
    model = hub.model("llm")
    planner = f"{model.id}@{model.revision}" if model else "rules"
    plan = plan_episode(
        pages,
        script,
        episode_id=episode_id(ctx.chapter.name),
        gpu_budget_minutes=ctx.settings.gpu_budget_minutes,
        seed=ctx.settings.seed,
        planner=planner,
        model=hub.engine("llm") if model else None,
    )
    return {"plan": plan.model_dump(mode="json")}


# ---- art and motion ----------------------------------------------------------------------


def clean_plates(ctx: StageContext) -> Any:
    from mangamotion.art.inpaint import clean_page, crop

    blobs, hub = _blobs(ctx), _hub(ctx)
    pages = _pages(ctx.inputs["ingest.ocr"])
    model = hub.engine("inpaint") if hub.has("inpaint") else None
    plates: dict[str, str] = {}
    cleaned: dict[str, str] = {}
    for page in pages:
        rgb = decode_image(blobs.get(page.sha256))
        blocks = [b for panel in page.panels for b in panel.text_blocks]
        clean = clean_page(rgb, blocks, model)
        cleaned[page.id] = blobs.put(encode_png(clean))
        for panel in page.panels:
            plates[panel.id] = blobs.put(encode_png(crop(clean, panel.bbox)))
    return {
        "plates": plates,
        "pages": cleaned,
        "inpainted_outside_bubbles": model is not None,
        "blobs": sorted(set(plates.values()) | set(cleaned.values())),
    }


def estimate_depth(ctx: StageContext) -> Any:
    from mangamotion.motion.parallax import foreground_box

    blobs, hub = _blobs(ctx), _hub(ctx)
    plates: dict[str, str] = ctx.inputs["art.clean_plates"]["plates"]
    depth_engine = hub.engine("depth")
    depths: dict[str, Array] = {}
    out_depth: dict[str, str] = {}
    for panel_id in sorted(plates):
        d = depth_engine.depth(decode_image(blobs.get(plates[panel_id])))
        depths[panel_id] = d
        out_depth[panel_id] = blobs.put(depth_to_png(d))
    masks: dict[str, str] = {}
    if hub.has("segment"):
        seg = hub.engine("segment")
        for panel_id in sorted(plates):
            box = foreground_box(depths[panel_id])
            if box is None:
                continue
            found = seg.segment(decode_image(blobs.get(plates[panel_id])), [box])
            if found and found[0].any():
                masks[panel_id] = blobs.put(encode_png(found[0]))
    return {"depth": out_depth, "masks": masks, "blobs": sorted(set(out_depth.values()) | set(masks.values()))}


def render_shots(ctx: StageContext) -> Any:
    """Phase 1 has only the parallax route: each shot is its plate, depth map and foreground mask."""
    plan = ShotPlan.model_validate(ctx.inputs["direct.plan"]["plan"])
    plates = ctx.inputs["art.clean_plates"]["plates"]
    depth = ctx.inputs["motion.depth"]
    clips = []
    for shot in plan.shots:
        panel = shot.panel_ids[0]
        clips.append(
            {
                "shot_id": shot.id,
                "route": shot.route.value,
                "status": "rendered",
                "src": plates[panel],
                "depth": depth["depth"].get(panel),
                "mask": depth["masks"].get(panel),
            }
        )
    return {"clips": clips}


# ---- voices and audio --------------------------------------------------------------------


def _registry(ctx: StageContext) -> Any:
    from mangamotion.voice.registry import VoiceRegistryError, load_registry

    path = Path(str(ctx.settings.voice_registry))
    registry = load_registry(path)
    if not registry.ok:
        raise VoiceRegistryError(f"{path}: " + "; ".join(registry.problems))
    return registry


def _script_lines(ctx: StageContext) -> list[Any]:
    from mangamotion.voice.synth import Line

    pages = _pages(ctx.inputs["ingest.ocr"])
    script = ctx.inputs["script.translate"]["lines"]
    lines = []
    for page in pages:
        for panel in sorted(page.panels, key=lambda p: p.reading_index):
            for block in panel.text_blocks:
                entry = script.get(block.id)
                if entry and entry.get("translation"):
                    lines.append(Line(block.id, panel.id, block.kind, entry["translation"], entry.get("emotion", "neutral")))
    return lines


def design_voices(ctx: StageContext) -> Any:
    from mangamotion.voice.synth import assign_voices, design_reference

    blobs, hub = _blobs(ctx), _hub(ctx)
    registry = _registry(ctx)
    used = sorted(set(assign_voices(_script_lines(ctx), registry).values()))
    refs: dict[str, dict[str, Any]] = {}
    if used:
        designer = hub.engine("voice_design")
        for voice_id in used:
            ref = design_reference(designer, registry.get(voice_id), ctx.settings.dub_language)
            sha = blobs.put(encode_wav(ref.audio, ref.sample_rate))
            refs[voice_id] = {"audio": sha, "rate": ref.sample_rate, "text": ref.text}
    return {"references": refs, "blobs": sorted(r["audio"] for r in refs.values())}


def synthesize_voices(ctx: StageContext) -> Any:
    from mangamotion.backends.engines import VoiceReference
    from mangamotion.voice.synth import assign_voices, speak_lines, watermark_line

    blobs, hub = _blobs(ctx), _hub(ctx)
    registry = _registry(ctx)
    lines = _script_lines(ctx)
    voices = assign_voices(lines, registry)
    refs = ctx.inputs["voice.design"]["references"]
    spoken: dict[str, tuple[Array, int]] = {}
    by_voice: dict[str, list[Any]] = {}
    for line in lines:
        if line.line_id in voices:
            by_voice.setdefault(voices[line.line_id], []).append(line)
    if by_voice:
        speaker = hub.engine("voice_clone")
        for voice_id, group in sorted(by_voice.items()):
            audio, rate = decode_wav(blobs.get(refs[voice_id]["audio"]))
            ref = VoiceReference(audio=audio, sample_rate=rate, text=refs[voice_id]["text"])
            wavs, sr = speak_lines(speaker, ref, [ln.text for ln in group], ctx.settings.dub_language)
            for ln, wav in zip(group, wavs, strict=True):
                spoken[ln.line_id] = (wav, sr)
    marker = hub.engine("watermark") if spoken else None
    out = []
    for line in lines:
        if line.line_id not in spoken or marker is None:
            continue
        voice = registry.get(voices[line.line_id])
        wav, sr = spoken[line.line_id]
        marked, prob = watermark_line(marker, wav, sr, voice.watermark_payload)
        sha = blobs.put(encode_wav(marked, sr))
        out.append(
            {
                "line_id": line.line_id,
                "panel_id": line.panel_id,
                "speaker": voice.id,
                "kind": line.kind.value,
                "text": line.text,
                "emotion": line.emotion,
                "audio": sha,
                "rate": sr,
                "duration": round(len(marked) / sr, 3),
                "watermark": {"payload": voice.watermark_payload, "detected": round(prob, 3)},
            }
        )
    return {"lines": out, "blobs": [x["audio"] for x in out]}


def mix_audio(ctx: StageContext) -> Any:
    from mangamotion.audio.mix import LineAudio, MixParams, mix

    blobs = _blobs(ctx)
    plan = ShotPlan.model_validate(ctx.inputs["direct.plan"]["plan"])
    panel_shot = {pid: s.id for s in plan.shots for pid in s.panel_ids}
    lines = []
    for x in ctx.inputs["voice.synthesize"]["lines"]:
        audio, rate = decode_wav(blobs.get(x["audio"]))
        lines.append(LineAudio(x["line_id"], panel_shot[x["panel_id"]], audio, rate))
    result = mix([(s.id, s.duration_s) for s in plan.shots], lines, ctx.settings.loudness_lufs, MixParams())
    track = blobs.put(encode_wav(result.track, result.rate))
    finite = [v for v in (result.loudness_before, result.loudness_after) if v != float("-inf")]
    return {
        "track": track,
        "rate": result.rate,
        "shot_durations": result.shot_durations,
        "line_times": {k: list(v) for k, v in result.line_times.items()},
        "loudness_lufs": round(result.loudness_after, 2) if len(finite) == 2 else None,
        "gain_db": round(result.gain_db, 2),
        "blobs": [track],
    }


# ---- edit --------------------------------------------------------------------------------


def render_episode(ctx: StageContext) -> Any:
    """The render manifest, the subtitles and the credits. The render-time license gate runs here."""
    from mangamotion.edit.credits import render_credits
    from mangamotion.edit.subtitles import render_ass

    blobs, hub = _blobs(ctx), _hub(ctx)
    profile = ctx.settings.profile
    check_artifacts(ctx.upstream_tags, profile)
    plan = ShotPlan.model_validate(ctx.inputs["direct.plan"]["plan"])
    clips = {c["shot_id"]: c["src"] for c in ctx.inputs["motion.render_shots"]["clips"]}
    mixed = ctx.inputs["audio.mix"]
    start = 0.0
    shots = []
    for shot in plan.shots:
        dur = float(mixed["shot_durations"].get(shot.id, shot.duration_s))
        shots.append(TimelineShot(shot_id=shot.id, src=clips.get(shot.id), start=round(start, 3), dur=dur))
        start += dur
    dialogue = []
    for x in ctx.inputs["voice.synthesize"]["lines"]:
        t0, t1 = mixed["line_times"][x["line_id"]]
        dialogue.append(
            DialogueLine(line_id=x["line_id"], speaker=x["speaker"], text=x["text"], audio=x["audio"], start=t0, end=t1)
        )
    ass = render_ass(dialogue, width=ctx.settings.width, height=ctx.settings.height)
    subs = blobs.put(ass.encode("utf-8"))
    registry = _registry(ctx)
    used_voices = [registry.get(v) for v in sorted({d.speaker for d in dialogue})]
    used_models = hub.active_models()
    credits = render_credits(
        title=ctx.chapter.name,
        source_credit=ctx.settings.source_credit,
        profile=profile,
        models=used_models,
        voices=used_voices,
    )
    credits_sha = blobs.put(credits.encode("utf-8"))
    timeline = Timeline(
        episode=Episode(
            fps=ctx.settings.fps,
            width=ctx.settings.width,
            height=ctx.settings.height,
            loudness_lufs=ctx.settings.loudness_lufs,
            license_profile=profile,
            burn_in=burn_in_text(profile),
        ),
        shots=shots,
        dialogue=dialogue,
        subtitles_ref=subs,
        mix_ref=mixed["track"],
        credits_ref=credits_sha,
        provenance=sorted({sha for sha, _ in ctx.upstream_tags}),
    )
    return {"timeline": timeline.model_dump(mode="json"), "blobs": [subs, mixed["track"], credits_sha]}


# ---- the graph ---------------------------------------------------------------------------

Roles = list[str]
_SPEC: list[tuple[str, str, tuple[str, ...], Callable[[StageContext], Any], Roles, tuple[str, ...], bool]] = [
    # name, version, needs, run, roles, params, uses_chapter
    ("ingest.import", "1", (), import_pages, [], ("source_language",), True),
    ("ingest.layout", "1", ("ingest.import",), detect_layout, ["text_detector"], ("source_language",), False),
    ("ingest.ocr", "1", ("ingest.layout",), read_text, ["ocr"], (), False),
    ("cast.characters", "1", ("ingest.layout",), find_cast, [], (), False),
    (
        "script.translate",
        "1",
        ("ingest.ocr", "cast.characters"),
        write_script,
        ["llm"],
        ("source_language", "dub_language"),
        False,
    ),
    ("direct.plan", "1", ("ingest.ocr", "script.translate"), plan_shots, ["llm"], ("gpu_budget_minutes",), True),
    ("art.clean_plates", "1", ("ingest.ocr",), clean_plates, ["inpaint"], (), False),
    ("motion.depth", "1", ("art.clean_plates",), estimate_depth, ["depth", "segment"], (), False),
    ("motion.render_shots", "1", ("direct.plan", "art.clean_plates", "motion.depth"), render_shots, [], (), False),
    (
        "voice.design",
        "1",
        ("ingest.ocr", "script.translate"),
        design_voices,
        ["voice_design"],
        ("dub_language", "voice_registry_sha"),
        False,
    ),
    (
        "voice.synthesize",
        "1",
        ("ingest.ocr", "script.translate", "voice.design"),
        synthesize_voices,
        ["voice_clone", "watermark"],
        ("dub_language", "voice_registry_sha"),
        False,
    ),
    ("audio.mix", "1", ("direct.plan", "voice.synthesize"), mix_audio, [], ("loudness_lufs",), False),
    (
        "edit.render",
        "1",
        ("direct.plan", "motion.render_shots", "voice.synthesize", "audio.mix"),
        render_episode,
        [],
        ("profile", "fps", "width", "height", "loudness_lufs", "source_credit", "voice_registry_sha"),
        True,
    ),
]


def model_stages(hub: ModelHub) -> tuple[Stage, ...]:
    """The Phase 1 graph, with each stage's model refs taken from the lock (missing required models fail here)."""
    stages = []
    for name, version, needs, run, roles, params, uses_chapter in _SPEC:
        model, revision, tag = hub.refs(roles)
        stages.append(
            Stage(
                name,
                version,
                needs,
                run,
                param_keys=params,
                model=model,
                revision=revision,
                license_tag=tag,
                uses_chapter=uses_chapter,
            )
        )
    return tuple(stages)


__all__ = ["episode_id", "model_stages"]
