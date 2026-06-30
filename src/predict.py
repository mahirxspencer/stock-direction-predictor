import argparse
from datetime import date, timedelta

import joblib

from .config import MODEL_DIR
from .data_loader import download_stock_data
from .features import add_features


def predict_latest(ticker: str, model_name: str = "random_forest") -> None:
    ticker = ticker.upper()
    model_path = MODEL_DIR / f"{ticker}_{model_name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train it first with: "
            f"python -m src.train --ticker {ticker}"
        )

    saved = joblib.load(model_path)
    model = saved["model"]
    feature_columns = saved["feature_columns"]

    end = date.today()
    start = end - timedelta(days=365 * 3)

    raw_df = download_stock_data(ticker, str(start), str(end))
    feature_df = add_features(raw_df)

    latest = feature_df.iloc[-1]
    X_latest = latest[feature_columns].to_frame().T

    prediction = int(model.predict(X_latest)[0])
    label = "UP" if prediction == 1 else "DOWN"

    confidence_text = ""
    if hasattr(model, "predict_proba"):
        probability_up = float(model.predict_proba(X_latest)[0, 1])
        confidence_text = f" | Probability up: {probability_up:.2%}"

    print(f"{ticker} latest date: {latest['date'].date()}")
    print(f"Predicted next-day direction: {label}{confidence_text}")
    print("Educational use only. Not financial advice.")


def parse_args():
    parser = argparse.ArgumentParser(description="Predict latest stock direction.")
    parser.add_argument("--ticker", required=True, help="Stock ticker, e.g. AAPL")
    parser.add_argument(
        "--model",
        default="random_forest",
        choices=["logistic_regression", "random_forest", "gradient_boosting"],
        help="Trained model to use.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_latest(args.ticker, args.model)
