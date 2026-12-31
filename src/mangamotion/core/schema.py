"""Export the contracts as JSON Schema, and check committed schemas against the code."""

from __future__ import annotations

import json
from pathlib import Path

from mangamotion.core.contracts import ALL_CONTRACTS


def render_schemas() -> dict[str, str]:
    """File name -> schema text, one per contract."""
    out: dict[str, str] = {}
    for model in ALL_CONTRACTS:
        schema = model.model_json_schema()
        out[f"{model.__name__}.schema.json"] = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    return out


def write_schemas(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in render_schemas().items():
        path = directory / name
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def stale_schemas(directory: Path) -> list[str]:
    """Names of schema files that are missing, out of date or no longer produced."""
    expected = render_schemas()
    problems = []
    for name, text in expected.items():
        path = directory / name
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            problems.append(name)
    if directory.is_dir():
        problems += sorted(p.name for p in directory.glob("*.schema.json") if p.name not in expected)
    return problems
