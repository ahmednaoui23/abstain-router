import numpy as np
import pytest

from abstain_router.metrics import auroc, decide, ece, risk_coverage, summary, tune_threshold

NONE = -1


def test_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = 40
        choice, gold = rng.integers(0, 3, n), rng.integers(-1, 3, n)
        conf = rng.integers(0, 10, n) / 10  # many ties
        tuned = (decide(choice, conf, tune_threshold(choice, conf, gold)) == gold).mean()
        best = max((decide(choice, conf, t) == gold).mean() for t in np.arange(-0.15, 1.2, 0.05))
        assert tuned == pytest.approx(best)


def test_auroc():
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert auroc(np.array([1.0]), np.array([1.0])) == 0.5
    assert auroc(np.array([0.0]), np.array([1.0])) == 0.0


def test_risk_coverage_starts_with_most_confident():
    coverage, risk = risk_coverage(np.array([0, 1]), np.array([0.1, 0.9]), np.array([1, 1]))
    assert coverage.tolist() == [0.5, 1.0]
    assert risk.tolist() == [0.0, 0.5]


def test_ece_is_zero_when_confidence_equals_accuracy():
    assert ece(np.full(4, 0.75), np.array([1, 1, 1, 0])) == pytest.approx(0.0)
    assert ece(np.full(4, 0.95), np.zeros(4)) == pytest.approx(0.95)


def test_summary_counts_none():
    choice, conf = np.array([0, 1, 2, 0]), np.array([0.9, 0.8, 0.1, 0.7])
    result = summary(choice, conf, np.array([0, 2, NONE, NONE]), 0.5)
    assert result["accuracy"] == 0.5
    assert result["none_precision"] == 1.0
    assert result["none_recall"] == 0.5
    assert result["tool_accuracy"] == 0.5
