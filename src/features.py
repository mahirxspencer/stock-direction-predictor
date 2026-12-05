import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-style RSI.

    A window with losses but no gains reads 0, a window with gains but no
    losses reads 100, and a perfectly flat window (no movement at all) reads
    the neutral 50.  Returning ``NaN`` for the no-loss case used to delete
    every row of a trending series further down the pipeline.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    return rsi


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create technical indicators and next-day direction target.

    Target:
        1 if next day's close is higher than today's close, else 0.
    """
    df = df.copy()

    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Returns and lags
    df["daily_return"] = df["close"].pct_change()
    df["return_lag_1"] = df["daily_return"].shift(1)
    df["return_lag_2"] = df["daily_return"].shift(2)
    df["return_lag_3"] = df["daily_return"].shift(3)
    df["return_lag_5"] = df["daily_return"].shift(5)

    # Moving averages
    df["ma_5"] = df["close"].rolling(5).mean()
    df["ma_10"] = df["close"].rolling(10).mean()
    df["ma_20"] = df["close"].rolling(20).mean()
    df["ma_50"] = df["close"].rolling(50).mean()

    # Price relative to moving averages
    df["close_to_ma_5"] = df["close"] / df["ma_5"] - 1
    df["close_to_ma_20"] = df["close"] / df["ma_20"] - 1
    df["ma_5_to_ma_20"] = df["ma_5"] / df["ma_20"] - 1

    # Volatility and momentum
    df["volatility_5"] = df["daily_return"].rolling(5).std()
    df["volatility_20"] = df["daily_return"].rolling(20).std()
    df["momentum_5"] = df["close"] / df["close"].shift(5) - 1
    df["momentum_10"] = df["close"] / df["close"].shift(10) - 1
    df["momentum_20"] = df["close"] / df["close"].shift(20) - 1

    # RSI
    df["rsi_14"] = compute_rsi(df["close"], 14)

    # MACD
    ema_12 = df["close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Volume features
    df["volume_change"] = df["volume"].pct_change()
    df["volume_ma_20"] = df["volume"].rolling(20).mean()
    df["volume_to_ma_20"] = df["volume"] / df["volume_ma_20"] - 1

    # Intraday range
    df["high_low_range"] = df["high"] / df["low"] - 1
    df["open_close_range"] = df["close"] / df["open"] - 1

    # Next-day target. The final row has no next close, so its target stays
    # missing: training drops that row, prediction scores it.
    next_close = df["close"].shift(-1)
    df["target"] = (next_close > df["close"]).astype(float)
    df.loc[next_close.isna(), "target"] = np.nan

    # A zero-volume day makes pct_change infinite; drop those rows with the
    # warm-up rows instead of handing infinity to scikit-learn. Only feature
    # columns are required, so the latest (unlabelled) row survives.
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=get_feature_columns()).reset_index(drop=True)

    return df


def get_feature_columns() -> list[str]:
    return [
        "daily_return",
        "return_lag_1",
        "return_lag_2",
        "return_lag_3",
        "return_lag_5",
        "close_to_ma_5",
        "close_to_ma_20",
        "ma_5_to_ma_20",
        "volatility_5",
        "volatility_20",
        "momentum_5",
        "momentum_10",
        "momentum_20",
        "rsi_14",
        "macd",
        "macd_signal",
        "macd_hist",
        "volume_change",
        "volume_to_ma_20",
        "high_low_range",
        "open_close_range",
    ]
