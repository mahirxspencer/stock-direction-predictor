import argparse
import sys
from collections.abc import Mapping
from datetime import date, timedelta
from typing import Any, TypedDict

import pandas as pd

from . import config, storage
from .data_loader import download_stock_data
from .features import add_features

STALE_AFTER_DAYS = 7


class PredictionResult(TypedDict):
    """One next-day prediction, shared by the CLI and the dashboard."""

    ticker: str
    model: str
    date: str
    prediction: int
    label: str
    probability_up: float | None


class ModelFreshness(TypedDict):
    """How far the data being scored runs past the model's training cutoff."""

    known: bool
    trained_through: str | None
    latest_date: str | None
    lag_days: int | None
    stale: bool


def _as_timestamp(value: object) -> pd.Timestamp | None:
    """Parse a date-like value to a naive timestamp, or ``None`` if unusable."""
    if value is None:
        return None
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(stamp):
        return None
    return stamp.tz_localize(None) if stamp.tzinfo is not None else stamp


def model_freshness(
    saved: Mapping[str, Any],
    latest_date: object,
    max_lag_days: int = STALE_AFTER_DAYS,
) -> ModelFreshness:
    """Compare the model's training cutoff with the last row being scored.

    A model fitted through 2024 still produces a number for 2026 data, but that
    number says nothing about 2026. Callers use this to warn instead of
    presenting a stale prediction as a current one.
    """
    latest = _as_timestamp(latest_date)
    cutoff = _as_timestamp(saved.get("data_through"))

    # Unreadable or absent metadata means "unknown", never "refuse to predict":
    # a bundle written before provenance existed still has to score.
    if latest is None or cutoff is None:
        return {
            "known": False,
            "trained_through": None if cutoff is None else cutoff.date().isoformat(),
            "latest_date": None if latest is None else latest.date().isoformat(),
            "lag_days": None,
            "stale": False,
        }

    lag_days = int((latest.normalize() - cutoff.normalize()).days)
    return {
        "known": True,
        "trained_through": cutoff.date().isoformat(),
        "latest_date": latest.date().isoformat(),
        "lag_days": lag_days,
        "stale": lag_days > max_lag_days,
    }


def predict_from_features(
    model,
    feature_columns: list[str],
    feature_df: pd.DataFrame,
    ticker: str,
    model_name: str = config.DEFAULT_MODEL,
) -> PredictionResult:
    """Score the most recent row of an already-built feature frame.

    Raises:
        ValueError: if the history is too short or the model expects other features.
    """
    if feature_df.empty:
        raise ValueError(
            f"Not enough recent price history for {ticker} to compute indicators. "
            "Train with a longer date range or use a ticker with more history."
        )

    missing = [column for column in feature_columns if column not in feature_df.columns]
    if missing:
        raise ValueError(
            f"The saved model expects features missing from this data: {sorted(missing)}. "
            f"Retrain it with: python -m src.train --ticker {ticker}"
        )

    latest = feature_df.iloc[-1]
    X_latest = latest[feature_columns].to_frame().T

    prediction = int(model.predict(X_latest)[0])
    probability_up = None
    if hasattr(model, "predict_proba"):
        probability_up = float(model.predict_proba(X_latest)[0, 1])

    return {
        "ticker": ticker,
        "model": model_name,
        "date": latest["date"].date().isoformat(),
        "prediction": prediction,
        "label": "UP" if prediction == 1 else "DOWN",
        "probability_up": probability_up,
    }


def predict_latest(
    ticker: str, model_name: str = config.DEFAULT_MODEL
) -> PredictionResult:
    """Predict the next trading day's direction for ``ticker``.

    Raises:
        FileNotFoundError: if the model has not been trained yet.
        ValueError: if the recent history is too short or does not match the model.
    """
    ticker = storage.normalize_ticker(ticker)
    model_path = config.model_path(ticker, model_name)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train it first with: "
            f"python -m src.train --ticker {ticker}"
        )

    saved = storage.load_joblib(model_path)

    end = date.today()
    start = end - timedelta(days=365 * 3)
    raw_df = download_stock_data(ticker, str(start), str(end))
    feature_df = add_features(raw_df)

    freshness = model_freshness(
        saved, None if feature_df.empty else feature_df["date"].iloc[-1]
    )
    result = predict_from_features(
        saved["model"], saved["feature_columns"], feature_df, ticker, model_name
    )

    print(f"{ticker} latest date: {result['date']}")
    if result["probability_up"] is None:
        print(f"Predicted next-day direction: {result['label']}")
    else:
        print(
            f"Predicted next-day direction: {result['label']} | "
            f"Probability up: {result['probability_up']:.2%}"
        )
    if freshness["known"] and freshness["stale"]:
        print(
            f"warning: this model was trained on data through {freshness['trained_through']}, "
            f"and the data being scored runs {freshness['lag_days']:,} days past that. "
            f"Retrain for a current prediction.",
            file=sys.stderr,
        )
    print("Educational use only. Not financial advice.")

    return result


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Predict latest stock direction.")
    parser.add_argument("--ticker", required=True, help="Stock ticker, e.g. AAPL")
    parser.add_argument(
        "--model",
        default=config.DEFAULT_MODEL,
        choices=list(config.MODEL_NAMES),
        help="Trained model to use.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        predict_latest(args.ticker, args.model)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
