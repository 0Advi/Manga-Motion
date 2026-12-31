"""Turn a pickle-only torch checkpoint into a safetensors file without running its code.

Some publishers (AudioSeal is the one Phase 1 needs) ship only ``.pth`` checkpoints, and
their own loaders open them with ``torch.load(weights_only=False)``, which runs whatever
the pickle says. Here the checkpoint goes through :class:`RestrictedUnpickler` instead:
it resolves only the handful of torch functions that rebuild tensors, plus plain
containers. Every other global the pickle names becomes an inert placeholder that stores
its arguments and does nothing, so configs and custom objects in the checkpoint are
dropped and no foreign code is imported or called. What survives is a flat dict of
tensors, written with ``safetensors``.

The lock pins both hashes: the upstream file is verified before conversion and the
converted file is verified after it, so the result is the same on every machine.
Run as ``python -I -m mangamotion.core.convert SRC DST`` (the fetcher does this in a
child process).
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

# Globals a torch checkpoint needs to rebuild plain tensors. Nothing here runs user code.
ALLOWED_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("collections", "OrderedDict"),
        ("builtins", "set"),
        ("builtins", "frozenset"),
        ("torch._utils", "_rebuild_tensor"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_tensor_v3"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch._utils", "_rebuild_parameter_with_state"),
        ("torch._tensor", "_rebuild_from_type_v2"),
        ("torch", "Size"),
        ("torch", "Tensor"),
        ("torch.nn.parameter", "Parameter"),
        ("torch.storage", "UntypedStorage"),
        ("torch.storage", "TypedStorage"),
    }
)
_STORAGE_SUFFIX = "Storage"
_DTYPES = frozenset(
    {"float16", "float32", "float64", "bfloat16", "int8", "int16", "int32", "int64", "uint8", "bool", "complex64"}
)


class Inert:
    """Stands in for any global the checkpoint names that is not on the allowlist."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs

    def __setstate__(self, state: Any) -> None:
        self.state = state

    def __call__(self, *args: Any, **kwargs: Any) -> Inert:
        return Inert(*args, **kwargs)


def _inert_type(module: str, name: str) -> type[Inert]:
    return type(f"Inert[{module}.{name}]", (Inert,), {"__module__": __name__})


class RestrictedUnpickler(pickle.Unpickler):
    """An unpickler that resolves only tensor-rebuilding globals. Everything else is inert."""

    blocked: list[str]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.blocked = []

    def find_class(self, module: str, name: str) -> Any:
        allowed = (module, name) in ALLOWED_GLOBALS
        allowed = allowed or (module == "torch" and (name.endswith(_STORAGE_SUFFIX) or name in _DTYPES))
        if allowed:
            return super().find_class(module, name)
        self.blocked.append(f"{module}.{name}")
        return _inert_type(module, name)


class _RestrictedPickleModule:
    """What ``torch.load(pickle_module=...)`` expects: ``Unpickler``, ``load`` and the error types."""

    Unpickler = RestrictedUnpickler
    UnpicklingError = pickle.UnpicklingError
    __name__ = "mangamotion_restricted_pickle"

    @staticmethod
    def load(file: Any, **kwargs: Any) -> Any:
        return RestrictedUnpickler(file, **kwargs).load()


def _tensors(obj: Any) -> dict[str, Any]:
    """Find the state dict: ``best_state.model``, ``model``, ``state_dict`` or the object itself."""
    import torch

    for path in (("best_state", "model"), ("model",), ("state_dict",), ()):
        node = obj
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict):
            tensors = {str(k): v for k, v in node.items() if isinstance(v, torch.Tensor)}
            if tensors:
                return tensors
    raise ValueError("no tensors found in the checkpoint (looked under best_state.model, model, state_dict and the top level)")


def convert_torch_state_dict(src: Path, dst: Path) -> int:
    """Convert ``src`` to ``dst`` (safetensors). Returns the number of tensors written."""
    import torch
    from safetensors.torch import save_file

    obj = torch.load(src, map_location="cpu", pickle_module=_RestrictedPickleModule, weights_only=False)
    tensors = _tensors(obj)
    # Clone so no two entries share storage (safetensors refuses shared tensors) and sort for a stable file.
    flat = {k: tensors[k].detach().clone().contiguous() for k in sorted(tensors)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(flat, str(dst))
    return len(flat)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: python -I -m mangamotion.core.convert SRC.pth DST.safetensors", file=sys.stderr)
        return 2
    count = convert_torch_state_dict(Path(args[0]), Path(args[1]))
    print(f"wrote {count} tensors to {args[1]}")
    return 0


if __name__ == "__main__":  # pragma: no cover - run by the fetcher in a child process
    raise SystemExit(main())
