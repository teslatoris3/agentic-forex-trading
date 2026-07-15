import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from agentic_forex.data import generate_sample_ohlcv


@pytest.fixture(scope="session", autouse=True)
def _ensure_sample_data():
    generate_sample_ohlcv()
