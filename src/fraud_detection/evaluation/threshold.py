"""Cost-based decision thresholds (see docs/adr/0003-metrics-and-thresholds.md).

A model outputs a fraud probability. Turning it into an action needs thresholds, and the
right ones depend on what mistakes cost the bank, not on a default of 0.5:

- a missed fraud costs the transaction amount (at least ``min_fraud_cost``);
- every alert costs one analyst review (``review_cost``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

APPROVE, REVIEW, BLOCK = "approve", "review", "block"


def fraud_costs(amounts: np.ndarray, min_fraud_cost: float) -> np.ndarray:
    """Cost of missing each transaction if it is fraud."""
    return np.maximum(np.asarray(amounts, dtype=float), min_fraud_cost)


def expected_cost(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    review_cost: float,
    min_fraud_cost: float,
) -> float:
    """Total cost of flagging every transaction with a score at or above the threshold."""
    y_true = np.asarray(y_true)
    flagged = np.asarray(scores) >= threshold
    missed = (y_true == 1) & ~flagged
    return float(fraud_costs(amounts, min_fraud_cost)[missed].sum() + flagged.sum() * review_cost)


def _flag_counts(
    y_true: np.ndarray, scores: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate every distinct score as a threshold in one pass.

    Returns the distinct scores in descending order and, for a threshold at each of them,
    the number of flagged transactions, flagged frauds and sum of ``weights`` over flagged
    frauds. Checking every distinct score (rather than a grid of quantiles) matters because
    fraud sits in the top few dozen scores, where a coarse grid has only one or two options.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    is_fraud = (y_true[order] == 1).astype(float)
    # Last index of each run of equal scores: a threshold at that score flags the whole run.
    run_ends = np.flatnonzero(np.append(np.diff(sorted_scores) != 0, True))
    flagged = run_ends + 1
    frauds = np.cumsum(is_fraud)[run_ends]
    weighted = np.cumsum(is_fraud * np.asarray(weights, dtype=float)[order])[run_ends]
    return sorted_scores[run_ends], flagged, frauds, weighted


def choose_cost_optimal_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    review_cost: float,
    min_fraud_cost: float,
) -> tuple[float, float]:
    """Return the threshold with the lowest expected cost, and that cost.

    Every distinct score is tried, plus a threshold above all scores ("flag nothing").
    Ties go to the higher threshold, which raises fewer alerts.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    fraud_cost = fraud_costs(amounts, min_fraud_cost)
    total_fraud_cost = float(fraud_cost[y_true == 1].sum())

    thresholds, flagged, _, caught = _flag_counts(y_true, scores, fraud_cost)
    costs = total_fraud_cost - caught + flagged * review_cost

    best = int(np.argmin(costs))  # first minimum = highest threshold among ties
    if total_fraud_cost <= costs[best]:
        return float(np.nextafter(scores.max(), np.inf)), total_fraud_cost
    return float(thresholds[best]), float(costs[best])


def choose_block_threshold(
    y_true: np.ndarray, scores: np.ndarray, review_threshold: float, precision_target: float
) -> float:
    """Lowest threshold at or above the review threshold whose alerts reach the precision target.

    Returns infinity when no threshold reaches the target, meaning nothing is blocked
    automatically and every alert goes to an analyst.
    """
    thresholds, flagged, frauds, _ = _flag_counts(y_true, scores, np.zeros(len(scores)))
    meets = (thresholds >= review_threshold) & (frauds / flagged >= precision_target)
    if not meets.any():
        return float("inf")
    # Thresholds are descending, so the last one that qualifies is the lowest.
    return float(thresholds[np.flatnonzero(meets)[-1]])


@dataclass(frozen=True)
class DecisionPolicy:
    """Map fraud scores to approve, review or block."""

    review_threshold: float
    block_threshold: float

    def __post_init__(self) -> None:
        """Ensure the block threshold never sits below the review threshold."""
        if self.block_threshold < self.review_threshold:
            raise ValueError("block_threshold must be greater than or equal to review_threshold")

    def decide(self, scores: np.ndarray) -> np.ndarray:
        """Return the action for each score."""
        scores = np.asarray(scores)
        return np.where(
            scores >= self.block_threshold,
            BLOCK,
            np.where(scores >= self.review_threshold, REVIEW, APPROVE),
        )

    def to_dict(self) -> dict[str, float | None]:
        """JSON-friendly representation (infinity becomes None)."""
        return {k: (None if np.isinf(v) else v) for k, v in asdict(self).items()}
