# Stock Price Direction Prediction Using Machine Learning

A clean, portfolio-ready machine learning project that predicts whether a stock's next trading day closes up or down using historical OHLCV data and technical indicators.

> This project is for education and portfolio use only. It is not financial advice.

## Features

The pipeline creates indicators such as:

- daily returns
- lagged returns
- moving averages
- rolling volatility
- momentum
- RSI
- MACD
- volume change
- target: next-day direction

## Tech Stack

Python, pandas, NumPy, scikit-learn, yfinance, matplotlib, joblib, Streamlit

Requires Python 3.12+ (NumPy 2.5's own floor). Verified locally on Python 3.14
with pandas 3.0.3, NumPy 2.5.0, scikit-learn 1.9.0, matplotlib 3.11.0,
yfinance 1.5.1, joblib 1.5.3 and Streamlit 1.58.0; CI runs the suite on Python
3.12 and 3.13.

## Project Structure

```text
stock-direction-predictor/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/                      # <TICKER>_<model>.joblib
├── reports/
│   └── <TICKER>/                # one folder per ticker
│       ├── training_summary.json
│       ├── <model>_metrics.json
│       └── figures/
├── src/
│   ├── config.py                # paths + modeling constants
│   ├── storage.py               # input validation + atomic writes
│   ├── data_loader.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml               # ruff / mypy / pytest config
└── README.md
```

## Setup

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Mac/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the full pipeline

Example with Apple:

```bash
python -m src.train --ticker AAPL --start 2018-01-01 --end 2025-01-01
```

This will:
1. download historical stock data
2. create features
3. train baseline and machine learning models
4. save model files into `models/`
5. save figures and metrics into `reports/AAPL/`

Reports and figures are namespaced per ticker, so training one ticker never
overwrites another ticker's results.

Tickers and dates are validated before anything is downloaded, and at least
200 usable rows (plus 30 test rows) are required, so a short or flat price
series fails with a clear message instead of producing meaningless metrics.

## Predict latest direction

```bash
python -m src.predict --ticker AAPL
```

Add `--model logistic_regression` or `--model gradient_boosting` to use a
different saved model. Errors (unknown ticker, missing model, too little
history) print a one-line `error:` message and exit with status 2.

Every model bundle records when it was fitted (`trained_at`) and how far its
training data runs (`data_through`). If the data being scored runs more than 7
days past `data_through`, the CLI prints a `warning:` line on stderr and the
dashboard shows a banner above the prediction, because a prediction from a
two-year-old model is not a statement about today. Bundles written before this
existed simply report that their training window is unknown.

## Evaluation

The training script reports:

- accuracy
- precision
- recall
- F1 score
- ROC AUC
- confusion matrix
- classification report

It also saves:
- feature importance chart
- confusion matrix chart
- equity-style cumulative strategy comparison chart

## Important Modeling Notes

This project uses chronological train/test splitting instead of random splitting because stock data is time ordered.

Random splitting can leak future information into the training set and make the model look better than it really is.

The models are intentionally simple benchmarks. On the sample AAPL run they do
not beat the majority-class baseline, and ROC AUC is below 0.5, so treat the
prediction as a demo of the pipeline rather than a trading signal.

## Run the Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard lets you:

- choose a ticker
- choose a date range
- train or refresh models
- view latest prediction, with the model's training cutoff and a warning when it is stale
- compare model metrics
- inspect price charts, feature tables, confusion matrix, feature importance, and strategy comparison charts

## Run Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite is offline and deterministic: Yahoo Finance is monkeypatched, so no
network access is needed.

## Code Quality

```bash
ruff check .
mypy src app
```

Both run in CI (`.github/workflows/ci.yml`) on Python 3.12 and 3.13, together
with the test suite.

## Docker

Build:

```bash
docker build -t stock-direction-predictor .
```

Run:

```bash
docker run -p 8501:8501 stock-direction-predictor
```

Then open the local Streamlit URL shown in your terminal.

`.dockerignore` keeps the local virtualenv and generated artifacts out of the
build context.
