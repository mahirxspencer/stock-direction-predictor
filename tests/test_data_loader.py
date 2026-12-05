import numpy as np
import pandas as pd
import pytest

import src.data_loader as data_loader
from src import config


def _multiindex_frame(rows: int = 60) -> pd.DataFrame:
    columns = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Adj Close", "Volume"], ["AAPL"]]
    )
    data = np.random.default_rng(0).uniform(10, 20, size=(rows, 6))
    index = pd.bdate_range("2024-01-02", periods=rows, name="Date")
    return pd.DataFrame(data, columns=columns, index=index)


def test_download_flattens_columns_and_caches_csv(artifacts, monkeypatch):
    monkeypatch.setattr(data_loader.yf, "download", lambda *a, **k: _multiindex_frame())

    df = data_loader.download_stock_data("aapl", "2024-01-01", "2024-04-01")

    assert list(df.columns) == ["date", "open", "high", "low", "close", "adj_close", "volume"]
    assert config.raw_path("AAPL", "2024-01-01", "2024-04-01").exists()


def test_empty_response_raises_value_error(artifacts, monkeypatch):
    monkeypatch.setattr(data_loader.yf, "download", lambda *a, **k: pd.DataFrame())

    with pytest.raises(ValueError, match="No price data returned"):
        data_loader.download_stock_data("AAPL", "2024-01-01", "2024-04-01")


def test_path_traversal_ticker_is_rejected(artifacts, tmp_path):
    with pytest.raises(ValueError, match="Invalid ticker"):
        data_loader.download_stock_data("../../PWNED", "2024-01-01", "2024-04-01")

    assert not list(tmp_path.rglob("*PWNED*"))


@pytest.mark.parametrize(
    ("start", "end", "match"),
    [
        ("2025-01-01", "2024-01-01", "must be before"),
        ("01/02/2024", "2024-06-01", "YYYY-MM-DD"),
        ("2024-01-01", "not-a-date", "YYYY-MM-DD"),
    ],
)
def test_invalid_dates_are_rejected(start, end, match):
    with pytest.raises(ValueError, match=match):
        data_loader.download_stock_data("AAPL", start, end)
