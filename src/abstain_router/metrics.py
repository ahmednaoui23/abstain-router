"""Metrics. Every method gives a chosen tool and a confidence that some tool fits."""

from __future__ import annotations

import numpy as np

NONE = -1


def decide(choice: np.ndarray, confidence: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(confidence > threshold, choice, NONE)


def tune_threshold(choice: np.ndarray, confidence: np.ndarray, gold: np.ndarray) -> float:
    """Return the threshold with the best accuracy. Use on validation data only."""
    order = np.argsort(-confidence, kind="stable")
    conf = confidence[order]
    gain = (choice[order] == gold[order]).astype(int) - (gold[order] == NONE).astype(int)
    total = np.concatenate([[0], np.cumsum(gain)])
    # A cut is only possible between two different confidence values.
    valid = np.concatenate([[True], conf[1:] != conf[:-1], [True]])
    best = int(np.argmax(np.where(valid, total, -(10**9))))
    if best == 0:
        return float(conf[0])
    if best == len(conf):
        return float(conf[-1] - 1.0)
    return float((conf[best - 1] + conf[best]) / 2)


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that a positive scores above a negative, ties counted as one half."""
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    values = np.concatenate([positive, negative])
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    n = len(positive)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(negative)))


def risk_coverage(choice: np.ndarray, confidence: np.ndarray, gold: np.ndarray):
    """Error rate among accepted episodes when only the most confident ones are accepted."""
    order = np.argsort(-confidence, kind="stable")
    wrong = (choice[order] != gold[order]).astype(float)
    n = np.arange(1, len(wrong) + 1)
    return n / len(wrong), np.cumsum(wrong) / n


def ece(top_prob: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error with equal-width bins."""
    index = np.minimum((top_prob * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        inside = index == b
        if inside.any():
            total += inside.mean() * abs(top_prob[inside].mean() - correct[inside].mean())
    return float(total)


def summary(choice, confidence, gold, threshold) -> dict[str, float]:
    pred = decide(choice, confidence, threshold)
    is_none, said_none = gold == NONE, pred == NONE
    hit = int((is_none & said_none).sum())
    precision = hit / said_none.sum() if said_none.any() else 0.0
    recall = hit / is_none.sum() if is_none.any() else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if hit else 0.0
    present = ~is_none
    return {
        "accuracy": float((pred == gold).mean()),
        "tool_accuracy": float((pred[present] == gold[present]).mean()),
        "ranking_accuracy": float((choice[present] == gold[present]).mean()),
        "none_precision": float(precision),
        "none_recall": float(recall),
        "none_f1": float(f1),
        "auroc": auroc(confidence[present], confidence[is_none]),
        "aurc": float(risk_coverage(choice, confidence, gold)[1].mean()),
        "n": int(len(gold)),
    }
