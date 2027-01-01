"""Qwen3-TTS (voice design, then cloning the designed voice) and the AudioSeal watermark.

The designer invents a voice from a text description. The speaker is the Base model, given
that designed clip as its reference, so every later line keeps the same voice. Neither
ever receives a real person's recording in Phase 1: references come from the designer.
T4s have no bfloat16 or FlashAttention 2, so both load in float16 with SDPA attention.

AudioSeal is built from the model cards that ship with the ``audioseal`` package and the
safetensors weights the lock converted from the upstream checkpoint, so its pickle loader
never runs.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from mangamotion.backends.engines import VoiceReference
from mangamotion.core.lock import LockedModel

Array = Any


def _torch_device(device: str) -> tuple[Any, str]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch

    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif device == "cuda":
        device = "cuda:0"
    return torch, device


def _load_qwen(directory: Path, device: str) -> Any:
    torch, dev = _torch_device(device)
    from qwen_tts import Qwen3TTSModel

    dtype = torch.float16 if dev.startswith("cuda") else torch.float32
    return Qwen3TTSModel.from_pretrained(str(directory), device_map=dev, dtype=dtype, attn_implementation="sdpa")


class QwenVoiceDesigner:
    def __init__(self, model: LockedModel, directory: Path, device: str = "auto") -> None:
        self.model = _load_qwen(directory, device)

    def design(self, text: str, instruct: str, language: str) -> tuple[Array, int]:
        wavs, rate = self.model.generate_voice_design(text=text, instruct=instruct, language=language)
        return wavs[0], int(rate)

    def close(self) -> None:
        self.model = None


class QwenVoiceSpeaker:
    def __init__(self, model: LockedModel, directory: Path, device: str = "auto") -> None:
        self.model = _load_qwen(directory, device)
        self.prompts: dict[str, Any] = {}

    def speak(self, reference: VoiceReference, texts: list[str], language: str) -> tuple[list[Array], int]:
        import numpy as np

        key = hashlib.sha256(np.asarray(reference.audio, dtype=np.float32).tobytes() + reference.text.encode()).hexdigest()
        if key not in self.prompts:
            self.prompts[key] = self.model.create_voice_clone_prompt(
                ref_audio=(np.asarray(reference.audio, dtype=np.float32), reference.sample_rate), ref_text=reference.text
            )
        wavs, rate = self.model.generate_voice_clone(
            text=texts, language=[language] * len(texts), voice_clone_prompt=self.prompts[key]
        )
        return list(wavs), int(rate)

    def close(self) -> None:
        self.model = None
        self.prompts = {}


class AudioSealMarker:
    """16-bit AudioSeal: the payload is the voice's registry payload, so a line traces back to its voice."""

    sample_rate = 16000

    def __init__(self, model: LockedModel, directory: Path, device: str = "auto") -> None:
        torch, dev = _torch_device(device)
        from audioseal.builder import AudioSealDetectorConfig, AudioSealWMConfig, create_detector, create_generator
        from audioseal.loader import AudioSeal, convert_state_dict_for_scriptable_model, load_local_model_config, load_state_dict
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        def config(card: str, kind: Any) -> Any:
            raw = OmegaConf.to_container(load_local_model_config(card))
            raw.pop("checkpoint", None)
            return AudioSeal.parse_config(raw, config_type=kind, nbits=16)

        gen_file = next(f.path for f in model.files if "generator" in f.path)
        det_file = next(f.path for f in model.files if "detector" in f.path)
        self.torch = torch
        self.device = dev
        self.generator = create_generator(config("audioseal_wm_16bits", AudioSealWMConfig))
        load_state_dict(self.generator, convert_state_dict_for_scriptable_model(load_file(str(directory / gen_file))))
        self.detector = create_detector(config("audioseal_detector_16bits", AudioSealDetectorConfig))
        load_state_dict(self.detector, convert_state_dict_for_scriptable_model(load_file(str(directory / det_file))))
        self.generator = self.generator.to(dev).eval()
        self.detector = self.detector.to(dev).eval()

    def embed(self, audio: Array, sample_rate: int, payload: int, bits: int) -> Array:
        import numpy as np

        from mangamotion.voice.synth import payload_bits

        torch = self.torch
        x = torch.tensor(np.asarray(audio, dtype=np.float32), device=self.device)[None, None]
        msg = torch.tensor([payload_bits(payload, bits)], device=self.device)
        with torch.inference_mode():
            wm = self.generator.get_watermark(x, sample_rate=sample_rate, message=msg)
        return (x + wm)[0, 0].clamp(-1, 1).cpu().numpy()

    def detect(self, audio: Array, sample_rate: int, bits: int) -> tuple[float, int]:
        import numpy as np

        from mangamotion.voice.synth import bits_payload

        torch = self.torch
        x = torch.tensor(np.asarray(audio, dtype=np.float32), device=self.device)[None, None]
        with torch.inference_mode():
            prob, message = self.detector.detect_watermark(x, sample_rate=sample_rate)
        return float(prob if isinstance(prob, float) else prob[0]), bits_payload(message[0].tolist()[:bits])

    def close(self) -> None:
        self.generator = None
        self.detector = None
