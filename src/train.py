import argparse
import json

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import MODEL_DIR, PROCESSED_DATA_DIR, REPORT_DIR
from .data_loader import download_stock_data
from .evaluate import evaluate_model, save_feature_importance, save_strategy_chart
from .features import add_features, get_feature_columns


def chronological_split(df: pd.DataFrame, train_size: float = 0.8):
    split_index = int(len(df) * train_size)
    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()
    return train_df, test_df


def train_models(ticker: str, start: str, end: str) -> None:
    ticker = ticker.upper()

    raw_df = download_stock_data(ticker, start, end)
    feature_df = add_features(raw_df)

    processed_path = PROCESSED_DATA_DIR / f"{ticker}_features.csv"
    feature_df.to_csv(processed_path, index=False)

    feature_columns = get_feature_columns()
    train_df, test_df = chronological_split(feature_df)

    X_train = train_df[feature_columns]
    y_train = train_df["target"]
    X_test = test_df[feature_columns]
    y_test = test_df["target"]

    majority_class = y_train.mode()[0]
    baseline_predictions = [majority_class] * len(y_test)
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)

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

    summary = {
        "ticker": ticker,
        "start": start,
        "end": end,
        "rows_after_feature_engineering": int(len(feature_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "baseline_majority_class_accuracy": float(baseline_accuracy),
        "models": {},
    }

    best_model_name = None
    best_f1 = -1

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, model_name)
        summary["models"][model_name] = metrics

        predictions = model.predict(X_test)
        save_strategy_chart(test_df, predictions, model_name)

        # Feature importance for tree models
        if model_name in {"random_forest", "gradient_boosting"}:
            save_feature_importance(model, feature_columns, model_name)

        model_path = MODEL_DIR / f"{ticker}_{model_name}.joblib"
        joblib.dump(
            {
                "model": model,
                "feature_columns": feature_columns,
                "ticker": ticker,
            },
            model_path,
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model_name = model_name

    summary["best_model_by_f1"] = best_model_name

    summary_path = REPORT_DIR / f"{ticker}_training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Training complete for {ticker}")
    print(f"Processed features: {processed_path}")
    print(f"Best model by F1: {best_model_name}")
    print(f"Summary: {summary_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train stock direction prediction models.")
    parser.add_argument("--ticker", required=True, help="Stock ticker, e.g. AAPL")
    parser.add_argument("--start", default="2018-01-01", help="Start date, YYYY-MM-DD")
    parser.add_argument("--end", default="2025-01-01", help="End date, YYYY-MM-DD")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_models(args.ticker, args.start, args.end)
