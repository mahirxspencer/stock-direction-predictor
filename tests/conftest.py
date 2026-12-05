import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src import config  # noqa: E402


def make_ohlcv(
    rows: int = 320,
    seed: int = 7,
    drift: float = 0.0004,
    volatility: float = 0.012,
    start: str = "2022-01-03",
    flat: bool = False,
) -> pd.DataFrame:
    """Deterministic synthetic OHLCV frame; no network, no randomness across runs."""
    rng = np.random.default_rng(seed)
    if flat:
        close = np.full(rows, 100.0)
    else:
        close = 100 * np.exp(np.cumsum(rng.normal(drift, volatility, rows)))
    return pd.DataFrame(
        {
            "date": pd.bdate_range(start, periods=rows),
            "open": close * (1 + rng.normal(0, 0.002, rows)),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, rows).astype(float),
        }
    )


@pytest.fixture
def ohlcv():
    """Factory for synthetic price data."""
    return make_ohlcv


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    """Redirect every artifact directory into a throwaway tree."""
    for name in ("RAW_DATA_DIR", "PROCESSED_DATA_DIR", "MODEL_DIR", "REPORT_DIR"):
        directory = tmp_path / name.lower()
        directory.mkdir()
        monkeypatch.setattr(config, name, directory)
    return tmp_path
