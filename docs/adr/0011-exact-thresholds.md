# ADR 0011: Exact threshold search

- Status: accepted
- Date: 2026-12-04
- Amends: [ADR 0003](0003-metrics-and-thresholds.md)

## Context

The review and block thresholds were chosen from 1,000 quantiles of the validation scores.
With 56,962 validation transactions, one quantile step is about 57 transactions, so near
the top of the ranking the only options flagged about 1, 58, 115, 172, ... transactions.
Fraud sits in the top few dozen scores, so the true cost optimum was usually not a
candidate.

Rerunning the pipeline on the Kaggle data on a different machine showed the effect: tiny
score differences flipped XGBoost between two candidates of almost equal validation cost,
and its test alerts between 73 and 323 with no change to the model or config. The
published v0.1.0 to v0.2.0 costs depended on where the grid happened to land.

## Decision

- Try every distinct validation score as a threshold, plus "flag nothing". One sort and
  cumulative sums make this exact and O(n log n).
- Cost ties go to the higher threshold (fewer alerts).
- The block threshold uses the same exact search.

## What we learned

With exact thresholds, XGBoost and the SVM choose low review thresholds (260 and 173
validation alerts). Two validation frauds of 723 and 481 score at ranks 222 and 260 for
XGBoost; catching them is worth more than the extra reviews, so the cost optimum moves
down. On the test period this does not pay off, and test cost rises. With 57 validation
frauds, the cost-optimal threshold can be set by one or two transactions.

## Alternatives considered

- **Keep the quantile grid.** Rejected: results depend on grid placement and on the
  machine, not on the data.
- **Bootstrap-average the cost curve.** No effect: cost is a sum over transactions, so its
  bootstrap average equals the original curve.
- **Bag the threshold** (median of the cost-optimal threshold over 200 validation
  resamples). Tried; it chose the same thresholds for XGBoost and the SVM, because the
  large frauds appear in most resamples.
- **Alert budget** (cap review alerts at analyst capacity). A sound business constraint,
  but the cap must come from real capacity, not from these test results.

## Consequences

- Thresholds are reproducible across machines for the same scores.
- Reported costs are honest but higher for XGBoost and the SVM than in v0.2.0.
- A larger or longer validation period, or an alert budget set with the business, is the
  way to make thresholds less sensitive to a few frauds.
