import json
import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Allow imports from project root when running: streamlit run app/streamlit_app.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src import config, storage  # noqa: E402
from src.data_loader import download_stock_data  # noqa: E402
from src.features import add_features  # noqa: E402
from src.predict import model_freshness, predict_from_features  # noqa: E402
from src.train import train_models  # noqa: E402

MEASURED_RESULT_NOTE = (
    "**Measured result:** walk-forward validation across 8 tickers and 18 folds "
    "found no next-day directional signal in these features — ROC AUC ≈ 0.50 "
    "and every 95% interval spans chance. This dashboard demonstrates the "
    "pipeline; it is not a trading signal."
)

st.set_page_config(
    page_title="Stock Direction Predictor",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Stock Price Direction Prediction")
st.caption("Educational machine learning project. Not financial advice.")
st.info(MEASURED_RESULT_NOTE)

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Ticker", value="AAPL").upper().strip()
    start = st.date_input("Start date", value=date.today() - timedelta(days=365 * 5))
    end = st.date_input("End date", value=date.today())
    model_options = list(config.MODEL_NAMES)
    model_name = st.selectbox(
        "Model", model_options, index=model_options.index(config.DEFAULT_MODEL)
    )
    train_clicked = st.button("Train / Refresh Model", type="primary")


if not ticker:
    st.warning("Enter a ticker symbol.")
    st.stop()

if start >= end:
    st.error("Start date must be before end date.")
    st.stop()


@st.cache_data(show_spinner=False)
def load_preview_data(ticker_value: str, start_value: str, end_value: str) -> pd.DataFrame:
    raw = download_stock_data(ticker_value, start_value, end_value)
    return add_features(raw)


if train_clicked:
    try:
        with st.spinner(f"Training models for {ticker}..."):
            train_models(ticker, str(start), str(end))
    except (ValueError, FileNotFoundError, OSError) as exc:
        st.error(f"Training failed: {exc}")
    else:
        st.success("Training complete. Metrics, charts, and models were saved.")


try:
    df = load_preview_data(ticker, str(start), str(end))
except Exception as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()

if df.empty:
    st.error(
        "Not enough price history in that range to build features. "
        "Widen the date range or try a ticker with more data."
    )
    st.stop()


latest = df.iloc[-1]
model_path = config.model_path(ticker, model_name)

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
plt.close(fig)

st.subheader("Latest Prediction")

if not model_path.exists():
    st.info("Train the model first using the sidebar button.")
else:
    try:
        saved = storage.load_joblib(model_path)
        result = predict_from_features(
            saved["model"], saved["feature_columns"], df, ticker, model_name
        )

        freshness = model_freshness(saved, df["date"].iloc[-1])
        stale = freshness["known"] and freshness["stale"]
        if stale:
            st.warning(
                f"This model was trained on data through {freshness['trained_through']}, "
                f"but the latest data runs {freshness['lag_days']:,} days past that "
                f"({freshness['latest_date']}). Retrain for a prediction about today."
            )

        if result["probability_up"] is None:
            st.metric("Predicted next trading-day direction", result["label"])
        else:
            st.metric(
                "Predicted next trading-day direction",
                result["label"],
                f"Probability up: {result['probability_up']:.2%}",
            )

        if freshness["known"] and not stale:
            fitted = f" (fitted {saved['trained_at']})" if saved.get("trained_at") else ""
            st.caption(f"Model trained on data through {freshness['trained_through']}{fitted}.")
        elif not freshness["known"]:
            st.caption(
                "This saved model does not record its training window. "
                "Retrain it to store one."
            )

        st.caption("This prediction is based only on historical price/volume indicators.")
    except Exception as exc:
        st.error(f"Could not use the saved model: {exc}")

st.subheader("Training Summary")

summary_path = config.summary_path(ticker)
if summary_path.exists():
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)

    st.caption(
        "Single chronological split on one ticker: these metrics come from a "
        "short test window and are not evidence of predictive skill. The "
        "walk-forward result at the top of this page is the number to trust."
    )
    st.write(f"**Best model by F1:** {summary.get('best_model_by_f1', 'N/A')}")
    st.write(
        "**Baseline majority-class accuracy:** "
        f"{summary.get('baseline_majority_class_accuracy', 0):.3f}"
    )
    if summary.get("data_through"):
        fitted = f" (fitted {summary['trained_at']})" if summary.get("trained_at") else ""
        st.caption(
            f"These metrics come from a model trained on data through "
            f"{summary['data_through']}{fitted}."
        )

    rows = []
    for name, metrics in summary.get("models", {}).items():
        rows.append(
            {
                "model": name,
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "roc_auc": metrics.get("roc_auc"),
            }
        )

    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch")
else:
    st.info("No training summary yet. Train a model to create metrics.")

st.subheader("Saved Charts")

chart_candidates = [
    config.figure_dir(ticker) / f"{model_name}_confusion_matrix.png",
    config.figure_dir(ticker) / f"{model_name}_feature_importance.png",
    config.figure_dir(ticker) / f"{model_name}_strategy_comparison.png",
]

existing_charts = [path for path in chart_candidates if path.exists()]

if existing_charts:
    for chart in existing_charts:
        st.image(str(chart), caption=chart.name)
else:
    st.info("No saved charts yet. Train a model to generate charts.")

with st.expander("Feature Preview"):
    display_cols = [
        "date",
        "close",
        "daily_return",
        "momentum_5",
        "volatility_20",
        "rsi_14",
        "macd",
        "target",
    ]
    st.dataframe(df[display_cols].tail(20), width="stretch")
