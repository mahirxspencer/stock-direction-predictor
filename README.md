# Stock Price Direction Prediction Using Machine Learning

A portfolio machine learning project that tries to predict whether a stock's next trading day closes up or down from historical OHLCV data and technical indicators - and then checks that claim out of sample. The walk-forward study finds no next-day directional signal in these features (AUC at chance across 17,760 predictions). A companion study finds the *size* of the next move is genuinely predictable: a five-day average of volatility is a strong baseline, and a ridge model on the same information edges it out on error. The pipeline and those two measured results are the deliverable.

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
- target: next-day direction, plus next-day volatility for the magnitude study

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
│   ├── models.py                 # classifier + regressor registries, shared by the two studies
│   ├── train.py
│   ├── evaluate.py
│   ├── validation.py             # folds and bootstrap shared by both studies
│   ├── walkforward.py            # rolling out-of-sample direction study
│   ├── magnitude.py              # the same design, predicting the size of the move
│   ├── study.py                  # ticker loop, CLI and report writing shared by both
│   └── predict.py
├── tests/
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml               # ruff / mypy / pytest config
└── README.md
```

`reports/walkforward.json` and `reports/magnitude.json` hold the latest study
runs (gitignored, like the rest of `reports/`).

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

## Walk-Forward Validation

One chronological split cannot tell skill from a quiet six months. This rolls
the split forward instead:

```bash
python -m src.walkforward --tickers AAPL MSFT GOOGL AMZN NVDA JPM XOM JNJ \
    --start 2015-01-01 --end 2026-12-04 \
    --train-months 36 --test-months 6 --step-months 6
```

Each fold trains on three years and tests on the next six months, never the
reverse. The last training row is dropped, because its label is the first test
day's close and would leak the answer. Predictions from every fold and ticker
are pooled before scoring, so the result is one out-of-sample number per model
instead of an average of small, noisy test sets.

Result: 18 folds per ticker over 2015-2026, **17,760 pooled out-of-sample
predictions per model**.

| model | accuracy | baseline | Δ accuracy | ROC AUC | 95% CI |
|---|---|---|---|---|---|
| logistic regression | 0.502 | 0.521 | −0.020 | 0.499 | 0.490 – 0.508 |
| random forest | 0.508 | 0.521 | −0.014 | 0.506 | 0.498 – 0.515 |
| gradient boosting | 0.508 | 0.521 | −0.014 | 0.502 | 0.491 – 0.514 |

Intervals resample whole calendar test windows (1,000 rounds) rather than
individual days. Days inside a fold are serially dependent, and on a given day
every ticker moves with the same market, so an i.i.d. bootstrap would pretend
there is more independent evidence than there is and report a narrow interval.
With 18 calendar blocks the percentile interval is approximate, and is used to
judge the point estimate rather than to pin a precise bound.

Every AUC interval contains 0.5, and per-ticker AUCs range from 0.486 to 0.523 —
noise. The models rank next-day direction no better than chance.

The accuracy column is 1.4–2.0 points *below* the majority-class baseline
(calendar-window intervals on that gap: −0.027…−0.011, −0.023…−0.004, −0.024…−0.003).
That is a threshold effect, not anti-skill: the mean predicted probability of
an up day is 50.5–52.6% while the observed up-rate is 52.6%, so at a fixed 0.5
threshold they lean toward the majority direction less often than the base rate
does. The threshold-free AUC is the number that speaks to skill, and it is at
chance.

The command above is the one that produced this table; it rewrites
`reports/walkforward.json`, which is gitignored like the rest of `reports/`.

**Conclusion: with these features and this design, no next-day directional
signal is detectable** — across 17,760 out-of-sample predictions every interval
contains 0.5 and the point estimates sit within 0.006 of it. Adding estimators
will not change that;
further work should start by finding information the current features do not
contain, and should be measured with this harness before it is trusted.

## What About the Size of the Move?

Direction is close to a coin flip; the size of the next move is not. This
companion study changes only the target: next-day Parkinson volatility,
`sqrt(ln(high/low)^2 / (4 ln 2))`, built from tomorrow's high and low and
modelled in logs. Folds, embargo, pooling and calendar-block intervals are
identical to the direction study.

Three choices keep the comparison honest. Rank skill is measured inside each
ticker's six-month test window and then averaged over the 144 windows, because
pooling days across tickers would reward knowing JNJ is quieter than NVDA and
pooling across windows would reward knowing 2020 was volatile; neither is
day-level timing. The models are given the rolling-range columns the baselines
use, so beating a five-day average is a real test rather than a missing
feature. And only the error difference gets an interval; the rank counts are
descriptive.

```bash
python -m src.magnitude --start 2015-01-01 --end 2026-12-04
```

| predictor | MAE (log vol) | 95% CI | rank corr (mean of 144 windows) | range |
|---|---|---|---|---|
| ridge | **0.307** | 0.301 – 0.313 | **0.341** | −0.049 – 0.760 |
| random forest | 0.313 | 0.303 – 0.328 | 0.335 | −0.023 – 0.719 |
| gradient boosting | 0.321 | 0.312 – 0.334 | 0.308 | −0.094 – 0.709 |
| persistence (today's vol) | 0.376 | 0.367 – 0.384 | 0.291 | −0.038 – 0.731 |
| 5-day average | 0.318 | 0.311 – 0.326 | 0.305 | −0.039 – 0.713 |
| 20-day average | 0.327 | 0.313 – 0.343 | 0.183 | −0.207 – 0.617 |

17,760 pooled out-of-sample rows per predictor: 8 tickers, 18 six-month
windows each.

A rank correlation of about 0.31–0.34 averaged over the 144 windows is real: inside a
single six-month window, the ordering of quiet and busy days is predictable out
of sample. It is nothing like the chance-level AUC of 0.50 in the direction study, and it is well
below the 0.49–0.54 that the same rows give when pooled across windows, a
figure that would mostly measure skill at spotting 2020. Every model also ranks better than the 20-day average
in at least 127 of 144 windows.

Most of the skill is simple persistence. Today's range alone reaches rank 0.29
and MAE 0.376; a five-day average reaches 0.305 and 0.318. Against those
baselines the models add a little:

- Ridge has the lowest error (0.307). It beats persistence on error in 137 of
  144 windows, the five-day average in 113 (MAE improvement +0.012, interval
  0.008–0.015), and ranks above the five-day average in 106 (+0.036).
- The random forest matches the five-day average on error (interval −0.005 to
  0.011) and ranks slightly better in 97 of 144.
- Gradient boosting is no better than the five-day average on either measure.

These are nine model-baseline comparisons judged on two metrics, and the
intervals resample 18 calendar blocks rather than independent days. A single
interval that just clears zero is weak evidence; the ridge result is reported
because it holds in 113 of 144 windows, and the rank counts are descriptive
rather than a significance test.

**Conclusion: next-day magnitude is predictable, and most of that
predictability is simple volatility persistence.** A regularised linear model
adds a small, consistent error improvement on top; the tree ensembles add
nothing. The contrast with direction is the point: the same folds and the same
three model families go from useless to useful when the target stops asking
which way the price went.

## Important Modeling Notes

This project uses chronological train/test splitting instead of random splitting because stock data is time ordered.

Random splitting can leak future information into the training set and make the model look better than it really is.

The models are intentionally simple benchmarks. On the sample AAPL run they do
not beat the majority-class baseline, and ROC AUC is below 0.5. The walk-forward
study above finds the same absence of skill across eight tickers and eighteen
folds — AUC within 0.006 of 0.5, every interval spanning it — so treat the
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
