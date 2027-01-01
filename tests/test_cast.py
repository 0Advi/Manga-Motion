"""Phase 2: character grouping, bubble tails, speaker linking, Gate 1 and per-character voices."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mangamotion.backends.engines import Detection
from mangamotion.backends.onnx import _nms
from mangamotion.cast.castfile import (
    CAST_PAYLOAD_BASE,
    CastFile,
    CastFileError,
    CharacterSpec,
    GateError,
    check_cast,
    parse_cast,
    render_cast,
    resolve,
)
from mangamotion.cast.detect import assign_clusters, cluster, find_characters, match_head
from mangamotion.cast.gate import GATE_STAGE, gate_inputs, write_gate_files
from mangamotion.cast.speakers import LinkParams, link_block, llm_check, needs_review
from mangamotion.cast.tails import Tail, find_tail
from mangamotion.core.blobs import BlobStore
from mangamotion.core.config import CastReview
from mangamotion.core.contracts import (
    BBox,
    CharacterDetection,
    LinkMethod,
    Page,
    Panel,
    SpeakerLink,
    TextBlock,
    TextKind,
    Timeline,
)
from mangamotion.demo import STORY, write_demo_chapter
from mangamotion.eval.speakers import load_labels, render_template, score
from mangamotion.ingest.importer import load_chapter
from mangamotion.pipeline.episode import with_cast_file
from mangamotion.pipeline.model_stages import model_stages
from mangamotion.pipeline.runner import run_pipeline
from mangamotion.script.translate import build_prompt, source_lines
from mangamotion.ui.cast_app import CastSession
from mangamotion.voice.registry import load_registry, with_voices
from mangamotion.voice.synth import Line, assign_voices
from tests.fakes import PAGE_H, PAGE_W, FakeLlm, all_engines, demo_pages
from tests.test_model_pipeline import LOCK, ROOT, hub, settings

# ---- clustering and detection --------------------------------------------------------------


def test_clusters_by_threshold_and_never_within_a_panel() -> None:
    d = np.array(
        [
            [0.0, 0.05, 0.9, 0.06],
            [0.05, 0.0, 0.9, 0.9],
            [0.9, 0.9, 0.0, 0.9],
            [0.06, 0.9, 0.9, 0.0],
        ]
    )
    # 0 and 1 look alike but share a panel, so they stay apart; 3 joins 0.
    assert cluster(d, 0.2, ["a", "a", "b", "c"]) == [0, 1, 2, 0]
    assert cluster(d, 0.2, ["a", "b", "c", "d"]) == [0, 0, 1, 2]  # average linkage: 3 is too far from 1
    assert cluster(np.zeros((0, 0)), 0.2, []) == []


def test_without_an_embedder_every_box_is_its_own_cluster() -> None:
    dets = [
        CharacterDetection(id=f"d{i}", page_id="p0", panel_id=f"k{i}", bbox=BBox(x=0, y=0, w=10, h=10), score=0.9)
        for i in range(3)
    ]
    assert [d.cluster_id for d in assign_clusters(dets, None, 0.2)] == ["c1", "c2", "c3"]


def _page(panels: list[tuple[float, float, float, float]], w: int = 600, h: int = 400) -> Page:
    return Page(
        id="p000",
        source_file="x.png",
        index=0,
        sha256="0" * 64,
        width=w,
        height=h,
        panels=[
            Panel(
                id=f"p000-k{i}",
                page_id="p000",
                polygon=[(x, y), (x + bw, y), (x + bw, y + bh)],
                bbox=BBox(x=x, y=y, w=bw, h=bh),
                reading_index=i,
            )
            for i, (x, y, bw, bh) in enumerate(panels)
        ],
    )


def test_characters_go_to_their_panel_with_their_head() -> None:
    page = _page([(300, 0, 300, 400), (0, 0, 300, 400)])
    people = [
        Detection("person", 350, 100, 80, 280, 0.9),
        Detection("person", 50, 120, 90, 260, 0.8),
        Detection("person", 10, 10, 5, 5, 0.9),  # a speck: background, dropped
        Detection("person", 100, 100, 60, 60, 0.1),  # low score, dropped
    ]
    heads = [Detection("head", 365, 105, 50, 50, 0.9)]
    found = find_characters(page, people, heads)
    assert [(d.panel_id, d.head is not None) for d in found] == [("p000-k0", True), ("p000-k1", False)]
    assert found[0].id == "p000-k0-c0"
    assert match_head(BBox(x=0, y=0, w=100, h=300), [BBox(x=10, y=250, w=40, h=40)]) is None  # a hand, not a head


def test_nms_keeps_the_best_of_overlapping_boxes() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], dtype=np.float32)
    assert _nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5) == [0, 2]


# ---- tails ---------------------------------------------------------------------------------


def _bubble(tail_to: tuple[int, int] | None = None, rect: bool = False) -> tuple[Any, BBox]:
    img = Image.new("L", (400, 400), 255)
    draw = ImageDraw.Draw(img)
    shape = (140, 60, 260, 220)
    if rect:
        draw.rectangle(shape, fill=255, outline=0, width=3)
    else:
        draw.ellipse(shape, fill=255, outline=0, width=3)
    if tail_to:
        draw.polygon([(180, 190), tail_to, (215, 195)], fill=255, outline=0, width=3)
        draw.ellipse((144, 64, 256, 216), fill=255)
    for y in range(100, 180, 12):  # ink "glyphs"
        draw.rectangle((195, y, 205, y + 8), fill=0)
    return np.asarray(img), BBox(x=192, y=98, w=16, h=84)


def test_a_tail_is_found_and_points_at_the_speaker() -> None:
    gray, text = _bubble(tail_to=(120, 320))
    tail = find_tail(gray, text)
    assert tail is not None
    dx, dy = tail.vector
    assert dx < 0 and dy > 0  # down and to the left, where it was drawn
    assert tail.tip[1] > 260


def test_no_tail_on_a_plain_ellipse_a_box_or_open_text() -> None:
    gray, text = _bubble()
    assert find_tail(gray, text) is None
    gray, text = _bubble(rect=True)
    assert find_tail(gray, text) is None
    open_text = np.full((300, 300), 255, dtype=np.uint8)
    open_text[100:200, 140:160] = 0
    assert find_tail(open_text, BBox(x=140, y=100, w=20, h=100)) is None


# ---- linking -------------------------------------------------------------------------------


def _panel() -> Panel:
    return Panel(
        id="p000-k0", page_id="p000", polygon=[(0, 0), (600, 0), (600, 400)], bbox=BBox(x=0, y=0, w=600, h=400), reading_index=0
    )


def _char(cluster_id: str, x: float) -> CharacterDetection:
    return CharacterDetection(
        id=f"p000-k0-{cluster_id}",
        page_id="p000",
        panel_id="p000-k0",
        bbox=BBox(x=x, y=200, w=80, h=200),
        head=BBox(x=x + 20, y=200, w=40, h=40),
        score=0.9,
        cluster_id=cluster_id,
    )


def _block(kind: TextKind = TextKind.DIALOGUE, x: float = 280, block_id: str = "p000-k0-t0") -> TextBlock:
    return TextBlock(
        id=block_id, panel_id="p000-k0", kind=kind, bbox=BBox(x=x, y=20, w=40, h=120), lang="ja", ocr_text="あ", ocr_conf=1
    )


def test_the_tail_decides_between_two_characters() -> None:
    chars = [_char("c1", 60), _char("c2", 460)]
    tail = Tail(centre=(300, 80), tip=(350, 170), distance=3.0)  # points down and right
    link = link_block(_block(), tail, chars, _panel(), LinkParams())
    assert link.speaker == "c2" and link.method is LinkMethod.TAIL and link.confidence > 0.6


def test_without_a_tail_the_nearest_head_wins_but_goes_to_review() -> None:
    chars = [_char("c1", 60), _char("c2", 460)]
    link = link_block(_block(x=420), None, chars, _panel(), LinkParams())
    assert link.speaker == "c2" and link.method is LinkMethod.NEAREST
    assert needs_review([link]) == (["p000-k0-t0"] if link.confidence < 0.6 else [])


def test_narration_sfx_and_lonely_lines() -> None:
    chars = [_char("c1", 60)]
    assert link_block(_block(TextKind.NARRATION), None, chars, _panel(), LinkParams()).speaker == "narrator"
    sfx = link_block(_block(TextKind.SFX), None, chars, _panel(), LinkParams())
    assert sfx.speaker is None and needs_review([sfx]) == []
    only = link_block(_block(), None, chars, _panel(), LinkParams())
    assert only.speaker == "c1" and only.method is LinkMethod.ONLY and only.confidence == 0.75
    nobody = link_block(_block(), None, [], _panel(), LinkParams())
    assert nobody.speaker is None and needs_review([nobody]) == ["p000-k0-t0"]


def test_the_language_model_only_breaks_ties() -> None:
    page = _page([(0, 0, 600, 400)])
    page.panels[0].text_blocks = [_block(block_id="p000-k0-t0"), _block(block_id="p000-k0-t1")]
    unsure = [
        SpeakerLink(
            block_id="p000-k0-t0", speaker="c1", confidence=0.5, method=LinkMethod.NEAREST, candidates={"c1": 0.55, "c2": 0.45}
        ),
        SpeakerLink(
            block_id="p000-k0-t1", speaker="c1", confidence=0.5, method=LinkMethod.NEAREST, candidates={"c1": 0.8, "c2": 0.2}
        ),
    ]
    links, touched = llm_check(FakeLlm(speaker_pick="c2"), [page], unsure)
    assert touched == 1
    assert links[0].speaker == "c2" and links[0].method is LinkMethod.LLM and links[0].confidence < 0.6  # still reviewed
    assert links[1].speaker == "c1"  # geometry found c2 implausible there
    links, touched = llm_check(FakeLlm(speaker_pick="c1"), [page], unsure)
    assert touched == 2 and links[0].confidence == pytest.approx(0.65)
    links, touched = llm_check(FakeLlm(), [page], unsure)  # "unsure" changes nothing
    assert touched == 0 and links == unsure


# ---- the cast file -------------------------------------------------------------------------

CAST = """
reviewed = true

[[character]]
id = "aoi"
name = "Aoi"
clusters = ["c2", "c4"]
voice = "Young woman, bright and quick, light mid-high pitch."

[[character]]
id = "ren"
name = "Ren"
clusters = ["c1"]
voice_id = "lead-b"

[[ignore]]
clusters = ["c3"]

[[line]]
block = "b2"
speaker = "aoi"
"""


def _dets(*clusters: str) -> list[CharacterDetection]:
    return [
        CharacterDetection(id=f"d{i}", page_id="p0", panel_id=f"k{i}", bbox=BBox(x=0, y=0, w=10, h=10), score=0.9, cluster_id=c)
        for i, c in enumerate(clusters)
    ]


def test_gate_1_names_merges_ignores_and_fixes() -> None:
    cast = parse_cast(CAST)
    links = [
        SpeakerLink(block_id="b0", speaker="c4", confidence=0.9, method=LinkMethod.TAIL),
        SpeakerLink(block_id="b1", speaker="c3", confidence=0.9, method=LinkMethod.TAIL),
        SpeakerLink(block_id="b2", speaker="c1", confidence=0.4, method=LinkMethod.NEAREST),
        SpeakerLink(block_id="b3", speaker="narrator", confidence=1.0, method=LinkMethod.NARRATION),
    ]
    res = resolve(cast, _dets("c1", "c2", "c3", "c4"), links, {"narrator": 1, "lead-a": 2, "lead-b": 3, "x": CAST_PAYLOAD_BASE})
    speakers = {k.block_id: k.speaker for k in res.links}
    assert speakers == {"b0": "aoi", "b1": None, "b2": "aoi", "b3": "narrator"}
    assert res.links[2].method is LinkMethod.HUMAN and res.links[2].confidence == 1.0
    assert [v.id for v in res.voices] == ["cast-aoi"]  # Ren reuses a registry voice
    assert res.voices[0].watermark_payload == CAST_PAYLOAD_BASE + 1  # skips a payload the registry uses
    assert res.line_voices == {"b0": "cast-aoi", "b2": "cast-aoi"}
    assert {c.id: c.cluster_ids for c in res.cast} == {"aoi": ["c2", "c4"], "ren": ["c1"]}


def test_cast_file_problems_are_caught() -> None:
    bad = CastFile(
        reviewed=True,
        characters=[
            CharacterSpec(id="Aoi!", name="Aoi", clusters=["c1"]),
            CharacterSpec(id="ren", name="Ren", clusters=["c1"], voice="Sounds like a famous voice actor"),
            CharacterSpec(id="ren", name="Ren 2", voice="calm", voice_id="lead-a"),
            CharacterSpec(id="narrator", name="N"),
        ],
        ignore=["c1"],
        lines={"b0": "mio"},
    )
    problems, _ = check_cast(bad, ["c1"], ["lead-a"])
    text = "\n".join(problems)
    for expected in ("lower-case", "already given", "real person", "used twice", "not both", "ignored and given", "'mio'"):
        assert expected in text, expected
    with pytest.raises(CastFileError, match="id and a name"):
        parse_cast('[[character]]\nid = "x"\n')
    with pytest.raises(CastFileError):
        resolve(bad, _dets("c1"), [], {})


def test_stale_clusters_are_a_warning_not_an_error() -> None:
    cast = parse_cast(CAST)
    _, warnings = check_cast(cast, ["c1", "c2", "c5"])
    assert any("c3, c4" in w for w in warnings) and any("c5" in w for w in warnings)


def test_rendered_cast_file_reads_back_the_same() -> None:
    cast = parse_cast(CAST)
    again = parse_cast(render_cast(cast, text={"b2": "こんにちは\n次の行"}))
    assert again == cast


def test_voices_from_the_cast_follow_the_registry_rules() -> None:
    registry = load_registry(ROOT / "voices" / "registry.toml")
    res = resolve(parse_cast(CAST), _dets("c1", "c2"), [], {v.id: v.watermark_payload for v in registry.voices.values()})
    merged = with_voices(registry, res.voices)
    assert merged.ok and "cast-aoi" in merged.voices
    clash = with_voices(registry, [res.voices[0].model_copy(update={"id": "narrator"})])
    assert not clash.ok
    lines = [Line("b0", "k0", TextKind.DIALOGUE, "hi"), Line("b1", "k0", TextKind.DIALOGUE, "yo")]
    voices = assign_voices(lines, merged, cast_voices={"b0": "cast-aoi"})
    assert voices == {"b0": "cast-aoi", "b1": "lead-a"}  # the fallback never borrows a character's voice


def test_translation_sees_the_speaker_names() -> None:
    page = _page([(0, 0, 600, 400)])
    page.panels[0].text_blocks = [_block()]
    prompt = build_prompt(source_lines([page], {"p000-k0-t0": "Aoi"}), "ja", "en")
    assert "dialogue (Aoi): あ" in prompt


# ---- the whole Gate 1 loop on the demo chapter --------------------------------------------


@pytest.fixture
def chapter(tmp_path: Path) -> Path:
    out = tmp_path / "demo"
    write_demo_chapter(out, width=PAGE_W, height=PAGE_H, font_path="")
    return out


def demo_truth(outputs: dict[str, Any]) -> dict[str, str]:
    """Block id -> who really speaks it, from the story the demo was drawn from."""
    truth: dict[str, str] = {}
    pages = [Page.model_validate(p) for p in outputs["ingest.ocr"]["pages"]]
    for page, (_, boxes) in zip(pages, demo_pages(), strict=True):
        spoken = [b for panel in STORY[page.index] for b in panel if b.kind == "dialogue"]
        texts = [d for d in boxes if d.label == "text_bubble"]
        for block in (b for panel in page.panels for b in panel.text_blocks if b.kind is TextKind.DIALOGUE):
            cx, cy = block.bbox.x + block.bbox.w / 2, block.bbox.y + block.bbox.h / 2
            i = min(
                range(len(texts)), key=lambda j: abs(texts[j].x + texts[j].w / 2 - cx) + abs(texts[j].y + texts[j].h / 2 - cy)
            )
            truth[block.id] = str(spoken[i].speaker)
    return truth


def test_gate_1_required_stops_the_run(chapter: Path, tmp_path: Path) -> None:
    s = with_cast_file(settings(tmp_path, cast_review=CastReview.REQUIRED), chapter / "cast.toml")
    h = hub(s)
    with pytest.raises(GateError, match="cast init"):
        run_pipeline(load_chapter(chapter), s, stages=model_stages(h), hub=h)


def test_cast_init_review_and_run(chapter: Path, tmp_path: Path) -> None:
    cast_path = chapter / "cast.toml"
    s = with_cast_file(settings(tmp_path, cast_review=CastReview.REQUIRED), cast_path)
    h = hub(s)
    report, out = run_pipeline(load_chapter(chapter), s, stages=model_stages(h), hub=h, stop_after=GATE_STAGE)
    assert report.results[-1].stage == GATE_STAGE
    blobs = BlobStore(s.cache_dir)
    inputs = gate_inputs(out)
    assert [c.count for c in inputs.clusters] == [6, 5, 2]  # Ren, Aoi and Mio
    truth = demo_truth(out)
    before = {k.block_id: k.speaker for k in inputs.links}

    write_gate_files(inputs, blobs.get, cast_path, chapter / "cast_sheet.html", title="demo")
    sheet = (chapter / "cast_sheet.html").read_text(encoding="utf-8")
    assert sheet.count("data:image/png;base64,") == 13 and "Lines to check" in sheet
    with pytest.raises(FileExistsError):
        write_gate_files(inputs, blobs.get, cast_path, chapter / "cast_sheet.html", title="demo")

    # The reviewer: name each cluster after the character most of its crops show, fix the unsure lines.
    draft = parse_cast(cast_path.read_text(encoding="utf-8"))
    assert not draft.reviewed and set(draft.lines) == set(inputs.review)
    votes: dict[str, dict[str, int]] = {}
    for block, speaker in truth.items():
        if before.get(block):
            votes.setdefault(str(before[block]), {}).setdefault(speaker, 0)
            votes[str(before[block])][speaker] += 1
    names = {cl: max(v, key=lambda k: v[k]) for cl, v in votes.items()}
    assert names == {"c1": "ren", "c2": "aoi", "c3": "mio"}
    accuracy_before = score({b: names.get(str(sp)) for b, sp in before.items()}, truth)
    assert accuracy_before.accuracy >= 0.7  # the Phase 2 bar before Gate 1
    assert {b for b, _, _ in accuracy_before.wrong} <= set(inputs.review)  # every miss was flagged for review

    reviewed = CastFile(
        reviewed=True,
        characters=[
            CharacterSpec(id=names[c.clusters[0]], name=names[c.clusters[0]].title(), clusters=c.clusters, voice=c.voice)
            for c in draft.characters
        ],
        lines={b: truth[b] for b in draft.lines},
    )
    cast_path.write_text(render_cast(reviewed), encoding="utf-8")
    s2 = with_cast_file(s, cast_path)
    h2 = hub(s2)
    report, out = run_pipeline(load_chapter(chapter), s2, stages=model_stages(h2), hub=h2)
    status = {r.stage: r.status for r in report.results}
    assert status["cast.characters"] == status["speakers.link"] == status["ingest.ocr"] == "cached"
    assert status["cast.review"] == status["voice.synthesize"] == "ran"
    final = {k["block_id"]: k["speaker"] for k in out["cast.review"]["links"]}
    assert score(final, truth).accuracy == 1.0  # the Phase 2 bar after Gate 1
    timeline = Timeline.model_validate(out["edit.render"]["timeline"])
    assert {d.speaker for d in timeline.dialogue} == {"narrator", "aoi", "ren", "mio"}
    assert {d.voice for d in timeline.dialogue} == {"narrator", "cast-aoi", "cast-ren", "cast-mio"}
    ass = blobs.get(timeline.subtitles_ref or "").decode()
    assert "Aoi" in ass and "Mio" in ass
    credits = blobs.get(timeline.credits_ref or "").decode()
    assert "cast-mio: designed from a text description" in credits

    # Renaming one character recomputes only what follows Gate 1.
    cast_path.write_text(cast_path.read_text(encoding="utf-8").replace('name = "Mio"', 'name = "Little Mio"'), encoding="utf-8")
    s3 = with_cast_file(s, cast_path)
    report, _ = run_pipeline(load_chapter(chapter), s3, stages=model_stages(hub(s3)), hub=hub(s3))
    ran = {r.stage for r in report.results if r.status == "ran"}
    assert "cast.review" in ran and not ran & {
        "ingest.layout",
        "ingest.ocr",
        "cast.characters",
        "speakers.link",
        "art.clean_plates",
    }


def test_without_character_models_gate_1_starts_empty(chapter: Path, tmp_path: Path) -> None:
    s = settings(tmp_path)
    text = LOCK.read_text(encoding="utf-8")
    for model in ("anime-person-detection", "anime-head-detection", "ccip"):
        text = text.replace(f'id = "{model}"', f'id = "no-{model}"')
    h = hub(s, text)
    _, out = run_pipeline(load_chapter(chapter), s, stages=model_stages(h), hub=h)
    assert out["cast.characters"]["detections"] == []
    linked = out["speakers.link"]
    dialogue = [k for k in linked["links"] if k["method"] == "none" and k["confidence"] == 0.0]
    assert dialogue and set(linked["review"]) == {k["block_id"] for k in dialogue}
    voices = {x["voice"] for x in out["voice.synthesize"]["lines"]}
    assert voices == {"narrator", "lead-a", "lead-b"}  # the Phase 1 fallback


def test_the_review_app_session_edits_and_saves(chapter: Path, tmp_path: Path) -> None:
    s = settings(tmp_path)
    h = hub(s, engines=all_engines(demo_pages()))
    _, out = run_pipeline(load_chapter(chapter), s, stages=model_stages(h), hub=h, stop_after=GATE_STAGE)
    inputs = gate_inputs(out)
    path = tmp_path / "cast.toml"
    write_gate_files(inputs, BlobStore(s.cache_dir).get, path, tmp_path / "cast_sheet.html", title="demo")
    session = CastSession(inputs, parse_cast(path.read_text(encoding="utf-8")), {}, path, ["lead-a", "lead-b", "narrator"])
    rows = session.character_rows()
    assert [r[2] for r in rows] == ["c1", "c2", "c3"]
    rows = [["ren", "Ren", "c1", "@lead-b"], ["aoi", "Aoi", "c2; c3", "Calm, low, warm."]]
    lines = [[r[0], r[1], r[2], r[3], "ren"] for r in session.line_rows()]
    assert session.apply(rows, "", lines, reviewed=True) == []
    saved = parse_cast(session.save().read_text(encoding="utf-8"))
    assert saved.reviewed and saved.by_id()["ren"].voice_id == "lead-b" and saved.by_id()["aoi"].clusters == ["c2", "c3"]
    assert set(saved.lines.values()) == {"ren"}
    problems = session.apply([["Bad Id", "X", "c1", "sounds like a famous actor"]], "", [], reviewed=True)
    assert problems and session.cast == saved  # nothing changed


def test_speaker_eval_labels_round_trip() -> None:
    text = render_template({"b0": "aoi", "b1": None}, {"b0": "ここが"})
    labels = load_labels(text)
    assert labels == {"b0": "aoi", "b1": "none"}
    result = score({"b0": "aoi", "b1": "ren"}, labels)
    assert result.accuracy == 0.5 and result.wrong == [("b1", "ren", "none")]


def test_cli_cast_check(tmp_path: Path) -> None:
    from tests.test_pipeline import cli

    good = tmp_path / "cast.toml"
    good.write_text(CAST, encoding="utf-8")
    result = cli("cast", "check", str(good))
    assert result.returncode == 0 and "2 character(s)" in result.stdout, result.stderr
    bad = tmp_path / "bad.toml"
    bad.write_text(CAST.replace('voice_id = "lead-b"', 'voice_id = "nobody"'), encoding="utf-8")
    result = cli("cast", "check", str(bad))
    assert result.returncode == 1 and "not in the voice registry" in result.stderr
