# Build Plan

## MVP

Build a command-line stock direction predictor that:

1. downloads stock data
2. engineers technical indicators
3. trains multiple models
4. evaluates with time-based train/test split
5. saves charts and metrics
6. generates one next-day up/down prediction

## Suggested Order

### Step 1: Get pipeline running

```bash
python -m src.train --ticker AAPL --start 2018-01-01 --end 2025-01-01
```

### Step 2: Inspect output

Check:

```text
reports/AAPL_training_summary.json
reports/figures/
models/
```

### Step 3: Try multiple tickers

```bash
python -m src.train --ticker MSFT --start 2018-01-01 --end 2025-01-01
python -m src.train --ticker NVDA --start 2018-01-01 --end 2025-01-01
python -m src.train --ticker SPY --start 2018-01-01 --end 2025-01-01
```

### Step 4: Improve the project

Add:

- Streamlit dashboard
- backtesting
- hyperparameter tuning
- walk-forward validation
- news sentiment
- portfolio comparison
- Dockerfile
- GitHub Actions tests

## Best next upgrade

Add a Streamlit app with:
- ticker input
- date range input
- latest prediction
- model metrics
- price chart
- feature importance chart


# Recommended Next Steps

## 1. Add walk-forward validation

Instead of one train/test split, train on an expanding window and test on the next time period. This is more realistic for time-series prediction.

## 2. Add backtesting metrics

Add:
- cumulative return
- Sharpe ratio
- max drawdown
- win rate
- number of trades

## 3. Add model comparison page

In Streamlit, add a page that compares logistic regression, random forest, and gradient boosting side by side.

## 4. Add market index features

Add SPY or QQQ features so the model knows the broader market trend.

Examples:
- SPY daily return
- SPY 20-day moving average
- stock return minus SPY return

## 5. Add sentiment later, not now

News sentiment can make the project cooler, but only add it after the price-data version is clean. Otherwise the project gets messy fast.

## 6. Add GitHub Actions

Run `pytest` automatically when code is pushed.

## 7. Improve README screenshots

After running the dashboard, screenshot:
- main dashboard
- metrics table
- feature importance chart

Put them in the README.

## 8. Best resume upgrade

Current version:

- Created 10+ derived metrics and technical indicators, including moving averages, daily returns, rolling volatility, and momentum features.

Stronger version:

- Engineered 20+ technical indicators and trained leakage-aware classification models to predict next-day stock direction, comparing logistic regression, random forest, and gradient boosting with F1, ROC AUC, and confusion matrix analysis.
