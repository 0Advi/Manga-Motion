"""Lay the voice lines on one track and time every shot to its dialogue.

In a motion comic the picture waits for the voice, so shot lengths come from the audio:
each shot holds for its lines in reading order, with a short lead-in, a gap between lines
and a tail, and never less than the planned minimum. The track is then normalised to the
episode loudness.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from mangamotion.audio.loudness import integrated_loudness, normalise
from mangamotion.core.media import resample

Array = Any


@dataclass(frozen=True)
class MixParams:
    rate: int = 24000
    lead_s: float = 0.35
    gap_s: float = 0.3
    tail_s: float = 0.5
    min_shot_s: float = 1.5
    max_shot_s: float = 30.0


@dataclass(frozen=True)
class LineAudio:
    line_id: str
    shot_id: str
    audio: Array
    sample_rate: int


@dataclass
class MixResult:
    track: Array
    rate: int
    shot_durations: dict[str, float]
    line_times: dict[str, tuple[float, float]]
    loudness_before: float
    loudness_after: float
    gain_db: float
    shots_order: list[str] = field(default_factory=list)


def mix(
    shots: Sequence[tuple[str, float]],
    lines: Sequence[LineAudio],
    target_lufs: float,
    params: MixParams | None = None,
) -> MixResult:
    """``shots`` is (shot_id, planned duration) in episode order; ``lines`` in reading order."""
    import numpy as np

    p = params or MixParams()
    by_shot: dict[str, list[LineAudio]] = {}
    for line in lines:
        by_shot.setdefault(line.shot_id, []).append(line)
    durations: dict[str, float] = {}
    times: dict[str, tuple[float, float]] = {}
    placed: list[tuple[int, Array]] = []
    clock = 0.0
    for shot_id, planned in shots:
        t = clock + p.lead_s
        for line in by_shot.get(shot_id, []):
            a = resample(line.audio, line.sample_rate, p.rate)
            start = t
            end = start + a.size / p.rate
            times[line.line_id] = (round(start, 3), round(end, 3))
            placed.append((round(start * p.rate), a))
            t = end + p.gap_s
        spoken = (t - p.gap_s + p.tail_s - clock) if by_shot.get(shot_id) else 0.0
        dur = min(p.max_shot_s, max(p.min_shot_s, spoken or planned))
        durations[shot_id] = round(dur, 3)
        clock += durations[shot_id]
    total = max(1, round(clock * p.rate))
    track: Array = np.zeros(total, dtype=np.float32)
    for offset, a in placed:
        end = min(total, offset + a.size)
        track[offset:end] += a[: end - offset]
    before = integrated_loudness(track, p.rate)
    out, gain = normalise(track, p.rate, target_lufs)
    after = integrated_loudness(out, p.rate)
    return MixResult(out, p.rate, durations, times, before, after, gain, [s for s, _ in shots])


def lines_for_shots(shot_panels: Mapping[str, Sequence[str]], line_panels: Mapping[str, str]) -> dict[str, str]:
    """Map each line to the shot that shows its panel."""
    panel_to_shot = {pid: sid for sid, pids in shot_panels.items() for pid in pids}
    return {line: panel_to_shot[panel] for line, panel in line_panels.items() if panel in panel_to_shot}
