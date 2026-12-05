import numpy as np
import pandas as pd
import pytest

from src.features import add_features, compute_rsi, get_feature_columns


def test_add_features_creates_target_and_feature_columns(ohlcv):
    featured = add_features(ohlcv(120))

    assert "target" in featured.columns
    assert set(featured["target"].dropna().unique()) <= {0.0, 1.0}
    for column in get_feature_columns():
        assert column in featured.columns

    assert featured[get_feature_columns()].isna().sum().sum() == 0


def test_target_is_next_day_direction(ohlcv):
    raw = ohlcv(120).sort_values("date").reset_index(drop=True)
    featured = add_features(raw).set_index("date")

    expected = (raw["close"].shift(-1) > raw["close"]).astype(float)
    expected.index = raw["date"]

    labelled = featured["target"].notna()
    assert labelled.any()
    assert (featured.loc[labelled, "target"] == expected.loc[featured.index[labelled]]).all()


def test_final_row_keeps_latest_date_without_a_target(ohlcv):
    raw = ohlcv(120).sort_values("date").reset_index(drop=True)
    featured = add_features(raw)

    assert featured["date"].max() == raw["date"].max()
    assert pd.isna(featured["target"].iloc[-1])
    assert featured["target"].iloc[:-1].notna().all()


def test_features_do_not_look_ahead(ohlcv):
    raw = ohlcv(200)
    baseline = add_features(raw)

    mutated = raw.copy()
    cut = len(mutated) - 20
    mutated.loc[cut:, ["close", "open", "high", "low"]] *= 1.5
    changed = add_features(mutated)

    cutoff_date = raw["date"].iloc[cut]
    before = baseline[baseline["date"] < cutoff_date].reset_index(drop=True)
    after = changed[changed["date"] < cutoff_date].reset_index(drop=True)

    pd.testing.assert_frame_equal(before[get_feature_columns()], after[get_feature_columns()])


def test_rsi_is_100_when_every_day_rises():
    rsi = compute_rsi(pd.Series(np.linspace(100, 150, 40)))
    assert rsi.iloc[-1] == pytest.approx(100.0)


def test_rsi_is_zero_when_every_day_falls():
    rsi = compute_rsi(pd.Series(np.linspace(150, 100, 40)))
    assert rsi.iloc[-1] == pytest.approx(0.0)


def test_rsi_is_neutral_for_flat_prices():
    rsi = compute_rsi(pd.Series(np.full(40, 100.0)))
    assert rsi.iloc[-1] == pytest.approx(50.0)


def test_flat_price_history_still_produces_rows(ohlcv):
    featured = add_features(ohlcv(120, flat=True))
    assert len(featured) > 0
    assert featured["rsi_14"].abs().max() <= 100


def test_short_history_returns_empty_frame_instead_of_raising(ohlcv):
    featured = add_features(ohlcv(10))
    assert featured.empty
    assert "target" in featured.columns


def test_missing_required_column_raises(ohlcv):
    with pytest.raises(ValueError, match="volume"):
        add_features(ohlcv(60).drop(columns=["volume"]))


def test_unsorted_dates_are_sorted(ohlcv):
    featured = add_features(ohlcv(120).sample(frac=1, random_state=0))
    assert featured["date"].is_monotonic_increasing


def test_zero_volume_days_do_not_leave_infinities(ohlcv):
    raw = ohlcv(120)
    raw.loc[60:65, "volume"] = 0

    featured = add_features(raw)
    assert np.isfinite(featured[get_feature_columns()].to_numpy()).all()
