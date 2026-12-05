import argparse
import sys
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config, storage
from .data_loader import download_stock_data
from .evaluate import (
    compute_metrics,
    save_evaluation,
    save_feature_importance,
    save_strategy_chart,
)
from .features import add_features, get_feature_columns


def chronological_split(df: pd.DataFrame, train_size: float = config.TRAIN_SIZE):
    """Split time-ordered data, oldest rows first, without shuffling."""
    if not 0 < train_size < 1:
        raise ValueError(f"train_size must be between 0 and 1, got {train_size}.")

    split_index = int(len(df) * train_size)
    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()
    return train_df, test_df


def _require_usable_rows(ticker: str, feature_df: pd.DataFrame) -> None:
    if len(feature_df) < config.MIN_FEATURE_ROWS:
        raise ValueError(
            f"Only {len(feature_df):,} usable rows for {ticker} after feature engineering; "
            f"at least {config.MIN_FEATURE_ROWS:,} are needed to train and evaluate a model. "
            "Widen the date range."
        )


def train_models(ticker: str, start: str, end: str) -> dict:
    """Train every configured model and write its artifacts under ``reports/<TICKER>/``."""
    ticker = storage.normalize_ticker(ticker)
    start_date, end_date = storage.validate_date_range(start, end)
    start_text, end_text = str(start_date), str(end_date)

    raw_df = download_stock_data(ticker, start_text, end_text)
    # The latest row has no next-day close yet, so it carries no training label.
    feature_df = add_features(raw_df).dropna(subset=["target"]).reset_index(drop=True)
    _require_usable_rows(ticker, feature_df)

    feature_columns = get_feature_columns()
    train_df, test_df = chronological_split(feature_df, config.TRAIN_SIZE)
    if len(test_df) < config.MIN_TEST_ROWS:
        raise ValueError(
            f"Only {len(test_df):,} test rows for {ticker}; "
            f"at least {config.MIN_TEST_ROWS:,} are needed for meaningful metrics."
        )

    X_train = train_df[feature_columns]
    y_train = train_df["target"].astype(int)
    X_test = test_df[feature_columns]
    y_test = test_df["target"].astype(int)

    # A flat or monotonically trending window leaves one class in the train
    # split, which no classifier can fit; say so instead of surfacing sklearn's
    # solver error.
    if y_train.nunique() < 2:
        raise ValueError(
            f"The training window for {ticker} contains only one price direction "
            f"({len(y_train):,} rows, all target={int(y_train.iloc[0])}). "
            "A classifier needs both up and down days; widen the date range."
        )

    # Only cache features once every guard has passed, so a rejected run leaves
    # the previous feature CSV alone.
    processed_path = config.processed_path(ticker)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(processed_path, index=False)

    majority_class = y_train.mode()[0]
    baseline_predictions = [majority_class] * len(y_test)
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)

    # Record what the model saw, so a caller can tell whether a prediction is
    # about the present or about the year the model was fitted.
    provenance: dict[str, Any] = {
        "ticker": ticker,
        "trained_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "data_through": pd.Timestamp(feature_df["date"].max()).date().isoformat(),
    }

    models = {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=10,
            random_state=42,
            class_weight="balanced",
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=3,
            random_state=42,
        ),
    }

    summary: dict[str, Any] = {
        "ticker": ticker,
        "start": start_text,
        "end": end_text,
        "trained_at": provenance["trained_at"],
        "data_through": provenance["data_through"],
        "rows_after_feature_engineering": int(len(feature_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "baseline_majority_class_accuracy": float(baseline_accuracy),
        "models": {},
    }

    best_model_name: str | None = None
    best_f1: float = -1.0

    # Fit and score every model before writing anything, so a failure in fitting
    # or scoring leaves the previous run's report set untouched. A failure during
    # the write phase itself can still leave a partial set.
    fitted_models = {name: model.fit(X_train, y_train) for name, model in models.items()}

    scored: list[tuple[str, Any, Any, Any]] = []
    for model_name, model in fitted_models.items():
        metrics, predictions = compute_metrics(model, X_test, y_test)
        scored.append((model_name, model, metrics, predictions))

    for model_name, model, metrics, predictions in scored:
        save_evaluation(metrics, predictions, y_test, model_name, ticker)
        save_strategy_chart(test_df, predictions, model_name, ticker)

        # Feature importance for tree models
        if model_name in {"random_forest", "gradient_boosting"}:
            save_feature_importance(model, feature_columns, model_name, ticker)

        storage.atomic_joblib_dump(
            {**provenance, "model": model, "feature_columns": feature_columns},
            config.model_path(ticker, model_name),
        )
        summary["models"][model_name] = metrics

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model_name = model_name

    summary["best_model_by_f1"] = best_model_name

    summary_path = config.summary_path(ticker)
    storage.atomic_write_json(summary_path, summary)

    print(f"Training complete for {ticker}")
    print(f"Processed features: {processed_path}")
    print(f"Best model by F1: {best_model_name}")
    print(f"Summary: {summary_path}")

    return summary


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Train stock direction prediction models.")
    parser.add_argument("--ticker", required=True, help="Stock ticker, e.g. AAPL")
    parser.add_argument("--start", default="2018-01-01", help="Start date, YYYY-MM-DD")
    parser.add_argument("--end", default="2025-01-01", help="End date, YYYY-MM-DD")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        train_models(args.ticker, args.start, args.end)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
