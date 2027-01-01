"""The Colab and Kaggle notebooks: valid, clean (no outputs, no secrets) and pointing at this repo."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
SECRET = re.compile(r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}")


def test_both_notebooks_exist() -> None:
    assert {p.name for p in NOTEBOOKS} == {"mangamotion_colab.ipynb", "mangamotion_kaggle.ipynb"}


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_is_valid_and_clean(path: Path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    text = path.read_text(encoding="utf-8")
    assert not SECRET.search(text)
    assert "https://github.com/0Advi/Manga-Motion.git" in text
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None
        source = "".join(cell["source"])
        # Shell (!) and magic (%) lines are IPython; everything else must be valid Python.
        python = "\n".join("" if ln.lstrip().startswith(("!", "%")) else ln for ln in source.splitlines())
        ast.parse(python)
    commands = text.replace("\\n", "\n")
    for step in ("lock resolve", "models fetch", "doctor", "mangamotion demo", "cast init", "cast check", "mangamotion run"):
        assert step in commands, step
