from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture
def chapter_dir() -> Path:
    return FIXTURES / "chapter"


@pytest.fixture
def locks() -> Path:
    return FIXTURES / "locks"
