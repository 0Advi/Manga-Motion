"""Qwen3.5-9B through llama.cpp, with every reply constrained to a JSON Schema.

``llama-cpp-python`` turns the schema into a grammar, so the model can only emit JSON of
the right shape; the stages still validate the content. Temperature 0 and a fixed seed
make each call a pure function, which is what lets the cache store it. Phase 1 sends text
only; panel images (the model's vision side, via its mmproj file) come with the Phase 2
speaker check.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mangamotion.core.lock import LockedModel


class LlamaCppJson:
    def __init__(self, model: LockedModel, directory: Path, device: str = "auto", n_ctx: int = 32768) -> None:
        from llama_cpp import Llama

        weights = [f.path for f in model.files if f.path.endswith(".gguf") and "mmproj" not in f.path.lower()]
        if len(weights) != 1:
            raise ValueError(f"{model.id}: expected exactly one GGUF weight file in the lock, found {weights}")
        self.llm = Llama(
            model_path=str(directory / weights[0]),
            n_gpu_layers=0 if device == "cpu" else -1,
            n_ctx=n_ctx,
            seed=0,
            verbose=False,
        )

    def generate_json(self, system: str, prompt: str, schema: dict[str, Any], *, seed: int, max_tokens: int) -> Any:
        reply = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            response_format={"type": "json_object", "schema": schema},
            temperature=0.0,
            seed=seed,
            max_tokens=max_tokens,
        )
        text = reply["choices"][0]["message"]["content"] or ""
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}  # the stage reports what is missing and asks again

    def close(self) -> None:
        close = getattr(self.llm, "close", None)
        if callable(close):
            close()
        self.llm = None
