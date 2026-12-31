"""Encode and decode the images and audio that live in the blob store.

Images are PNG (lossless, so a hash means the same pixels everywhere). Audio is 16-bit
PCM WAV, mono, which the standard library reads and writes. Needs NumPy and Pillow (the
``render`` extra).
"""

from __future__ import annotations

import io
import wave
from typing import Any

Array = Any


def _np() -> Any:
    import numpy as np

    return np


def decode_image(data: bytes, mode: str = "RGB") -> Array:
    from PIL import Image

    np = _np()
    with Image.open(io.BytesIO(data)) as img:
        return np.asarray(img.convert(mode)).copy()


def encode_png(array: Array) -> bytes:
    from PIL import Image

    np = _np()
    arr = np.asarray(array)
    if arr.dtype == bool:
        arr = arr.astype(np.uint8) * 255
    img = Image.fromarray(arr) if arr.dtype == np.uint16 else Image.fromarray(arr.astype(np.uint8))  # uint16 -> "I;16"
    buf = io.BytesIO()
    # Fixed settings and no metadata, so equal pixels give equal bytes and equal hashes.
    img.save(buf, format="PNG", optimize=False, compress_level=6)
    return buf.getvalue()


def depth_to_png(depth: Array) -> bytes:
    """Normalise a relative depth map to 16 bits (larger = nearer) and encode it."""
    np = _np()
    d = np.asarray(depth, dtype=np.float32)
    lo, hi = float(np.nanmin(d)), float(np.nanmax(d))
    scaled = np.zeros_like(d) if hi - lo < 1e-9 else (d - lo) / (hi - lo)
    return encode_png((np.nan_to_num(scaled) * 65535).round().astype(np.uint16))


def png_to_depth(data: bytes) -> Array:
    from PIL import Image

    np = _np()
    with Image.open(io.BytesIO(data)) as img:
        return np.asarray(img, dtype=np.float32) / 65535.0


def encode_wav(audio: Array, sample_rate: int) -> bytes:
    np = _np()
    a = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = (a * 32767.0).round().astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def decode_wav(data: bytes) -> tuple[Array, int]:
    np = _np()
    with wave.open(io.BytesIO(data), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV is supported")
        channels, rate, frames = w.getnchannels(), w.getframerate(), w.readframes(w.getnframes())
    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32767.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, rate


def resample(audio: Array, src_rate: int, dst_rate: int) -> Array:
    """Linear resampling; enough for mixing designed voice lines onto one track."""
    np = _np()
    a = np.asarray(audio, dtype=np.float32)
    if src_rate == dst_rate or a.size == 0:
        return a
    n = max(1, round(a.size * dst_rate / src_rate))
    x_old = np.arange(a.size, dtype=np.float64) / src_rate
    x_new = np.arange(n, dtype=np.float64) / dst_rate
    return np.interp(x_new, x_old, a).astype(np.float32)
