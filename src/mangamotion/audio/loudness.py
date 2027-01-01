"""Integrated loudness (ITU-R BS.1770-4) and normalisation, in NumPy.

The episode targets -14 LUFS. This is the standard meter: K-weighting (a high shelf and a
high pass), mean square in 400 ms blocks with 75% overlap, an absolute gate at -70 LUFS
and a relative gate 10 LU under the gated mean. Mono input, which is what the dialogue
track is in Phase 1.
"""

from __future__ import annotations

import math
from typing import Any

Array = Any


def _biquad(x: Array, b: tuple[float, float, float], a: tuple[float, float, float]) -> Array:
    import numpy as np

    y = np.zeros_like(x)
    x1 = x2 = y1 = y2 = 0.0
    b0, b1, b2 = b
    _, a1, a2 = a
    for i, xi in enumerate(x.tolist()):
        yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, xi
        y2, y1 = y1, yi
        y[i] = yi
    return y


def _k_filters(rate: int) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """K-weighting coefficients for any sample rate (the BS.1770 analogue prototypes, bilinear transformed)."""
    # Stage 1: high shelf, +4 dB above ~1.5 kHz.
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / rate)
    vh = 10 ** (gain_db / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = (
        ((vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0),
        (1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0),
    )
    # Stage 2: high pass at ~38 Hz.
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / rate)
    a0 = 1 + k / q + k * k
    highpass = ((1.0, -2.0, 1.0), (1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0))
    return [shelf, highpass]


def k_weight(audio: Array, rate: int) -> Array:
    import numpy as np

    y: Array = np.asarray(audio, dtype=np.float64)
    try:
        from scipy.signal import lfilter  # optional: much faster on long tracks

        for b, a in _k_filters(rate):
            y = lfilter(b, a, y)
        return y
    except ModuleNotFoundError:
        for b, a in _k_filters(rate):
            y = _biquad(y, b, a)
        return y


def integrated_loudness(audio: Array, rate: int) -> float:
    """LUFS of a mono signal; -inf for silence or anything shorter than one 400 ms block."""
    import numpy as np

    y = k_weight(audio, rate)
    block, hop = int(0.4 * rate), int(0.1 * rate)
    if y.size < block:
        return -math.inf
    starts = range(0, y.size - block + 1, hop)
    z = np.array([np.mean(y[s : s + block] ** 2) for s in starts])
    with np.errstate(divide="ignore"):
        lk = -0.691 + 10 * np.log10(z)
    gated = z[lk > -70.0]
    if gated.size == 0:
        return -math.inf
    rel = -0.691 + 10 * math.log10(float(gated.mean())) - 10.0
    final = z[(lk > -70.0) & (lk > rel)]
    if final.size == 0:
        return -math.inf
    return -0.691 + 10 * math.log10(float(final.mean()))


def normalise(audio: Array, rate: int, target_lufs: float, peak_ceiling: float = 0.98) -> tuple[Array, float]:
    """Gain ``audio`` to ``target_lufs`` without the sample peak passing ``peak_ceiling``. Returns audio and gain in dB."""
    import numpy as np

    a: Array = np.asarray(audio, dtype=np.float32)
    current = integrated_loudness(a, rate)
    if not math.isfinite(current):
        return a, 0.0
    gain_db = target_lufs - current
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    if peak > 0:
        gain_db = min(gain_db, 20 * math.log10(peak_ceiling / peak))
    return (a * (10 ** (gain_db / 20))).astype(np.float32), gain_db
