import numpy as np
import pytest

from fraud_detection.evaluation.threshold import (
    APPROVE,
    BLOCK,
    REVIEW,
    DecisionPolicy,
    choose_block_threshold,
    choose_cost_optimal_threshold,
    expected_cost,
)

Y = np.array([0, 0, 0, 1, 1])
SCORES = np.array([0.1, 0.2, 0.6, 0.7, 0.9])
AMOUNTS = np.array([10.0, 20.0, 30.0, 100.0, 5.0])


def test_expected_cost_by_hand():
    # Threshold 0.65 flags the two frauds: 2 reviews x 5 = 10, nothing missed.
    assert expected_cost(Y, SCORES, AMOUNTS, 0.65, review_cost=5, min_fraud_cost=10) == 10
    # Threshold 0.8 misses the 100 fraud and flags one: 100 + 5 = 105.
    assert expected_cost(Y, SCORES, AMOUNTS, 0.8, review_cost=5, min_fraud_cost=10) == 105
    # Flag nothing: 100 + max(5, 10) = 110.
    assert expected_cost(Y, SCORES, AMOUNTS, 1.1, review_cost=5, min_fraud_cost=10) == 110


def test_cost_optimal_threshold_flags_exactly_the_frauds():
    threshold, cost = choose_cost_optimal_threshold(Y, SCORES, AMOUNTS, 5, 10)
    assert 0.6 < threshold <= 0.7
    assert cost == 10


def test_expensive_reviews_mean_flagging_nothing():
    threshold, cost = choose_cost_optimal_threshold(Y, SCORES, AMOUNTS, 1_000, 10)
    assert threshold > SCORES.max()
    assert cost == 110


def test_block_threshold_meets_precision_target():
    threshold = choose_block_threshold(Y, SCORES, review_threshold=0.5, precision_target=1.0)
    assert (Y[SCORES >= threshold] == 1).all()


def test_block_threshold_infinite_when_target_unreachable():
    y = np.array([1, 0, 0, 0])
    scores = np.array([0.1, 0.5, 0.6, 0.9])
    assert np.isinf(choose_block_threshold(y, scores, 0.0, precision_target=0.9))


def test_policy_decisions():
    policy = DecisionPolicy(review_threshold=0.5, block_threshold=0.8)
    decisions = policy.decide(np.array([0.1, 0.5, 0.79, 0.8, 0.99]))
    assert decisions.tolist() == [APPROVE, REVIEW, REVIEW, BLOCK, BLOCK]


def test_policy_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        DecisionPolicy(review_threshold=0.8, block_threshold=0.5)


def test_policy_serialises_infinity_as_none():
    assert DecisionPolicy(0.5, float("inf")).to_dict() == {
        "review_threshold": 0.5,
        "block_threshold": None,
    }


def _brute_force(y, scores, amounts, review_cost, min_fraud_cost):
    candidates = np.append(np.unique(scores), np.nextafter(scores.max(), np.inf))
    costs = [expected_cost(y, scores, amounts, t, review_cost, min_fraud_cost) for t in candidates]
    return min(costs)


@pytest.mark.parametrize("seed", range(5))
def test_cost_optimal_threshold_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 3_000
    y = (rng.random(n) < 0.02).astype(int)
    # Rounded scores create ties, which a threshold must flag or skip as a group.
    scores = np.round(np.clip(rng.normal(0.2 + 0.5 * y, 0.2), 0, 1), 3)
    amounts = rng.exponential(80, n)
    threshold, cost = choose_cost_optimal_threshold(y, scores, amounts, 5, 10)
    assert cost == pytest.approx(_brute_force(y, scores, amounts, 5, 10))
    assert cost == pytest.approx(expected_cost(y, scores, amounts, threshold, 5, 10))


def test_cost_optimal_threshold_is_not_limited_to_quantiles():
    # 20,000 legitimate transactions and 10 frauds at the top: the best threshold flags
    # exactly 10 transactions, which a 1,000-point quantile grid (one step = 20 rows)
    # cannot express.
    n_legit = 20_000
    y = np.r_[np.zeros(n_legit, dtype=int), np.ones(10, dtype=int)]
    scores = np.r_[np.linspace(0, 0.5, n_legit), np.linspace(0.9, 0.99, 10)]
    amounts = np.full(len(y), 100.0)
    threshold, cost = choose_cost_optimal_threshold(y, scores, amounts, 5, 10)
    assert (scores >= threshold).sum() == 10
    assert cost == 50


def test_cost_ties_prefer_fewer_alerts():
    # Flagging the fraud (one review, cost 10) or flagging it plus nothing extra at the
    # same cost: with reviews free, every threshold below the fraud costs 0.
    y = np.array([0, 0, 1])
    scores = np.array([0.1, 0.2, 0.9])
    threshold, cost = choose_cost_optimal_threshold(y, scores, np.full(3, 50.0), 0, 10)
    assert cost == 0
    assert threshold == 0.9


@pytest.mark.parametrize("seed", range(5))
def test_block_threshold_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(2_000) < 0.05).astype(int)
    scores = np.round(np.clip(rng.normal(0.2 + 0.6 * y, 0.15), 0, 1), 2)
    review = 0.3
    expected = float("inf")
    for t in np.unique(scores):
        if t >= review and y[scores >= t].mean() >= 0.8:
            expected = float(t)
            break
    assert choose_block_threshold(y, scores, review, 0.8) == expected
