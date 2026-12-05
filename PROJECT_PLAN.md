# Build Plan

## Status

Both questions this project can answer with daily OHLCV are answered. With
these features and this design, next-day *direction* is not detectable, and
next-day *magnitude* is clearly predictable — though most of that
predictability is simple volatility persistence, which a ridge model only edges
out. [README.md](README.md) has both tables, and `origin/main` carries the
whole published history.

## Built

The pipeline end to end: download, 21 engineered features, three classifiers
(logistic regression, random forest, gradient boosting), a chronological split
whose final training row is dropped so the test period cannot leak, a
strategy-versus-buy-and-hold chart, and a saved bundle per ticker and model.

Then the parts that make a result worth reading: walk-forward validation
(36-month train / 6-month test, one-row embargo, predictions pooled across
folds and tickers, calendar-window bootstrap intervals), the same harness
applied to next-day Parkinson volatility (`src/magnitude.py`, ranked inside
each six-month window and given the rolling-range columns the baselines use),
model provenance with a staleness warning, a Streamlit dashboard, an offline
test suite with ruff and mypy in CI on Python 3.12 and 3.13, and a Dockerfile.

## Result

Direction: 17,760 pooled out-of-sample predictions per model, ROC AUC 0.499,
0.506 and 0.502, every 95% interval spanning 0.5.

Magnitude, in logs: rank correlation averaged over 144 six-month windows is
0.341/0.335/0.308 for ridge/forest/boosting, 0.305 for a five-day average,
0.291 for persistence and 0.183 for a 20-day average. Ridge has the lowest
error (MAE 0.307 against 0.318 for the five-day average, interval above zero
and better in 113 of 144 windows); the random forest and gradient boosting show
no error difference from that average. All three rank better than the 20-day
average in at least 127 windows. For the models, the window-level numbers are
roughly 0.18–0.20 below the pooled figures, which is exactly the level confound
the design avoids.

## What is actually left

Nothing is required. Published, measured and reproducible, so these are the
only directions that would add information rather than polish.

1. **Add market context, only if direction is still the question.** SPY or QQQ
   return and volatility regime merge in as extra columns; sector breadth and
   cross-sectional ranks need a wider universe and a different design. The
   prior is low: the magnitude study suggests the useful variation is already
   in the price history.
2. **Stop.** Two measured results, a working pipeline and a reproducible
   harness is a complete portfolio project. More estimators will not change
   either conclusion.

## What not to do

- Tune hyperparameters or add estimators and report the best number from the
  same folds. With 18 calendar blocks, that manufactures a positive rather
  than finding one.
- Add news sentiment before something in the price-only pipeline has shown
  skill at the question being asked. It multiplies the data engineering and
  the leakage surface.
- Present the magnitude result as a trading signal. It ranks busy days against
  quiet ones; it says nothing about which way the price goes.
- Quote in-sample or single-split accuracy. The chronological split is the
  floor of what counts, not the ceiling.

## Portfolio framing

The original plan framed this as "engineered 20+ indicators and trained
leakage-aware models". True, and unremarkable on its own. The stronger claim is
the one the repo can now support: built a walk-forward harness, used it to
measure that technical indicators carry no next-day directional signal (AUC
0.499–0.506, every 95% interval spanning chance), then reused it to show that
next-day magnitude *is* predictable, that most of it is simple volatility
persistence, and that a linear model adds only a small, consistent error
improvement on top. Reporting both a null and a positive result is harder to
argue with than either alone.
