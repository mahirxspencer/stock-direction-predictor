# Build Plan

## Status

The MVP is built, and the question it was built to answer has been measured:
with these features and this design, no next-day directional signal is
detectable. The study and its numbers are in
[README.md](README.md#walk-forward-validation).

## Built

The pipeline end to end: download, 21 engineered features, three estimators
(logistic regression, random forest, gradient boosting), a chronological split
whose final training row is dropped so the test period cannot leak, a
strategy-versus-buy-and-hold chart, and a saved bundle per ticker and model.

Then the parts that make a result worth reading: walk-forward validation
(36-month train / 6-month test, one-row embargo, predictions pooled across
folds and tickers, calendar-window bootstrap intervals), model provenance with
a staleness warning, a Streamlit dashboard, an offline test suite with ruff and
mypy in CI on Python 3.12 and 3.13, and a Dockerfile.

## Result

Eight tickers, 18 folds each, 17,760 pooled out-of-sample predictions per
model. Every AUC interval spans 0.5, and accuracy lands below the
majority-class baseline because of the fixed threshold rather than real
anti-skill. The README has the table and the explanation.

## What is actually left

Ordered by expected value.

1. **Publish the negative result.** Only the first commit is on `origin`;
   everything since is local. Nothing else on this list makes the project more
   credible than shipping work that is already done.
2. **Change the target instead of the features.** Next-day magnitude (`|return|`
   or realised volatility) is autocorrelated, so a persistence baseline has
   real skill and the question is whether these features add to it. That is the
   highest-expected-value experiment here, because it asks about something the
   data demonstrably contains. It needs a regression path through the same
   folds and intervals.
3. **Add market context.** SPY or QQQ return and volatility regime can be
   merged in as extra columns; sector breadth and a cross-sectional rank
   against peers cannot, because they need a wider universe and a
   cross-sectional design. Cheap for the first part, and a low prior for daily
   direction either way.

## What not to do

- Tune hyperparameters or add estimators and report the best number from the
  same folds. With 18 calendar blocks and no effect, that manufactures a
  positive rather than finding one.
- Add news sentiment before something in the price-only pipeline has shown
  skill. It multiplies the data engineering and the leakage surface.
- Quote in-sample or single-split accuracy. The chronological split is the
  floor of what counts, not the ceiling.

## Portfolio framing

The original plan framed this as "engineered 20+ indicators and trained
leakage-aware models". True, and unremarkable on its own. The stronger claim is
the one the repo can now support: built a walk-forward validation harness
across eight tickers and eighteen folds, measured that technical indicators
carry no next-day directional signal (AUC ≈ 0.50, every 95% interval spanning
chance), and reported that instead of tuning until something looked good.
Accuracy is easy to inflate; a measured null is harder to produce and more
credible.
