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

Python, pandas, NumPy, scikit-learn, yfinance, matplotlib, joblib

## Project Structure

```text
stock-direction-predictor/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   └── figures/
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── requirements.txt
├── .gitignore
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
5. save figures and metrics into `reports/`

## Predict latest direction

```bash
python -m src.predict --ticker AAPL
```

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

## Run the Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard lets you:

- choose a ticker
- choose a date range
- train or refresh models
- view latest prediction
- compare model metrics
- inspect price charts, feature tables, confusion matrix, feature importance, and strategy comparison charts

## Run Tests

```bash
pytest
```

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
