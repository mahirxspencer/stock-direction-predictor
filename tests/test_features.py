import pandas as pd

from src.features import add_features, get_feature_columns


def test_add_features_creates_target_and_feature_columns():
    rows = 90
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=rows, freq="D"),
        "open": [100 + i * 0.1 for i in range(rows)],
        "high": [101 + i * 0.1 for i in range(rows)],
        "low": [99 + i * 0.1 for i in range(rows)],
        "close": [100 + i * 0.1 for i in range(rows)],
        "volume": [1_000_000 + i * 1000 for i in range(rows)],
    })

    featured = add_features(df)

    assert "target" in featured.columns
    for col in get_feature_columns():
        assert col in featured.columns

    assert featured[get_feature_columns()].isna().sum().sum() == 0
