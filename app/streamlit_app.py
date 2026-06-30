import json
from datetime import date, timedelta
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Allow imports from project root when running: streamlit run app/streamlit_app.py
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import MODEL_DIR, REPORT_DIR, FIGURE_DIR
from src.data_loader import download_stock_data
from src.features import add_features, get_feature_columns
from src.train import train_models


st.set_page_config(
    page_title="Stock Direction Predictor",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Stock Price Direction Prediction")
st.caption("Educational machine learning project. Not financial advice.")

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Ticker", value="AAPL").upper().strip()
    start = st.date_input("Start date", value=date.today() - timedelta(days=365 * 5))
    end = st.date_input("End date", value=date.today())
    model_name = st.selectbox(
        "Model",
        ["random_forest", "gradient_boosting", "logistic_regression"],
        index=0,
    )
    train_clicked = st.button("Train / Refresh Model", type="primary")


if not ticker:
    st.warning("Enter a ticker symbol.")
    st.stop()

if start >= end:
    st.error("Start date must be before end date.")
    st.stop()


def model_file(ticker_value: str, model_value: str) -> Path:
    return MODEL_DIR / f"{ticker_value}_{model_value}.joblib"


def summary_file(ticker_value: str) -> Path:
    return REPORT_DIR / f"{ticker_value}_training_summary.json"


@st.cache_data(show_spinner=False)
def load_preview_data(ticker_value: str, start_value: str, end_value: str) -> pd.DataFrame:
    raw = download_stock_data(ticker_value, start_value, end_value)
    return add_features(raw)


if train_clicked:
    with st.spinner(f"Training models for {ticker}..."):
        train_models(ticker, str(start), str(end))
    st.success("Training complete. Metrics, charts, and models were saved.")


try:
    df = load_preview_data(ticker, str(start), str(end))
except Exception as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()


latest = df.iloc[-1]
model_path = model_file(ticker, model_name)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Ticker", ticker)
col2.metric("Latest close", f"${latest['close']:.2f}")
col3.metric("Rows after features", f"{len(df):,}")
col4.metric("Latest date", str(pd.to_datetime(latest["date"]).date()))

st.subheader("Price History")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df["date"], df["close"], label="Close")
ax.plot(df["date"], df["ma_20"], label="20-day MA")
ax.plot(df["date"], df["ma_50"], label="50-day MA")
ax.set_xlabel("Date")
ax.set_ylabel("Price")
ax.legend()
st.pyplot(fig)

st.subheader("Latest Prediction")

if not model_path.exists():
    st.info("Train the model first using the sidebar button.")
else:
    saved = joblib.load(model_path)
    model = saved["model"]
    feature_columns = saved["feature_columns"]

    X_latest = latest[feature_columns].to_frame().T
    prediction = int(model.predict(X_latest)[0])
    label = "UP" if prediction == 1 else "DOWN"

    if hasattr(model, "predict_proba"):
        probability_up = float(model.predict_proba(X_latest)[0, 1])
        st.metric("Predicted next trading-day direction", label, f"Probability up: {probability_up:.2%}")
    else:
        st.metric("Predicted next trading-day direction", label)

    st.caption("This prediction is based only on historical price/volume indicators.")

st.subheader("Training Summary")

summary_path = summary_file(ticker)
if summary_path.exists():
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    st.write(f"**Best model by F1:** {summary.get('best_model_by_f1', 'N/A')}")
    st.write(f"**Baseline majority-class accuracy:** {summary.get('baseline_majority_class_accuracy', 0):.3f}")

    rows = []
    for name, metrics in summary.get("models", {}).items():
        rows.append({
            "model": name,
            "accuracy": metrics.get("accuracy"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1": metrics.get("f1"),
            "roc_auc": metrics.get("roc_auc"),
        })

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
else:
    st.info("No training summary yet. Train a model to create metrics.")

st.subheader("Saved Charts")

chart_candidates = [
    FIGURE_DIR / f"{model_name}_confusion_matrix.png",
    FIGURE_DIR / f"{model_name}_feature_importance.png",
    FIGURE_DIR / f"{model_name}_strategy_comparison.png",
]

existing_charts = [path for path in chart_candidates if path.exists()]

if existing_charts:
    for chart in existing_charts:
        st.image(str(chart), caption=chart.name)
else:
    st.info("No saved charts yet. Train a model to generate charts.")

with st.expander("Feature Preview"):
    display_cols = ["date", "close", "daily_return", "momentum_5", "volatility_20", "rsi_14", "macd", "target"]
    st.dataframe(df[display_cols].tail(20), use_container_width=True)
