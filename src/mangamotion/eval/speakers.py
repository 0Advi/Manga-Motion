"""Speaker accuracy against hand labels: the Phase 2 "done when" number.

A labels file lists, for the dialogue blocks of a chapter, who really says each one::

    [speakers]
    "p000-k1-t0" = "aoi"
    "p000-k1-t1" = "ren"

Block ids come from the run (``mangamotion eval speakers --template`` writes them all with
the pipeline's guesses, to correct by hand); they stay the same as long as the detector and
OCR pins do. Two numbers come out: before Gate 1 (the linker's clusters, named through the
cast file's cluster mapping) and after it (the final speakers, with the human fixes).
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass
class SpeakerScore:
    total: int
    correct: int
    wrong: list[tuple[str, str, str]] = field(default_factory=list)  # (block, predicted, true)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0


def load_labels(text: str) -> dict[str, str]:
    data = tomllib.loads(text)
    speakers = data.get("speakers", {})
    if not isinstance(speakers, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in speakers.items()):
        raise ValueError("[speakers] must map block ids to speaker ids")
    return dict(speakers)


def score(predicted: Mapping[str, str | None], truth: Mapping[str, str]) -> SpeakerScore:
    """Accuracy over the labelled blocks; a block with no prediction counts as wrong."""
    result = SpeakerScore(total=len(truth), correct=0)
    for block, expected in sorted(truth.items()):
        got = predicted.get(block) or "none"
        if got == expected:
            result.correct += 1
        else:
            result.wrong.append((block, got, expected))
    return result


def render_template(predicted: Mapping[str, str | None], text: Mapping[str, str]) -> str:
    lines = [
        "# Speaker labels: correct every guess, delete blocks you do not want scored.",
        '# Speakers are cast ids from cast.toml, "narrator" or "none".',
        "[speakers]",
    ]
    for block in sorted(predicted):
        said = " ".join(text.get(block, "").split())[:60]
        lines.append(f"{json.dumps(block)} = {json.dumps(predicted[block] or 'none')}" + (f"  # {said}" if said else ""))
    return "\n".join(lines) + "\n"


__all__ = ["SpeakerScore", "load_labels", "render_template", "score"]
