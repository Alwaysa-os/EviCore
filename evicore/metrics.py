from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

EPS = 1e-6


def clip_probability(probability: np.ndarray | float) -> np.ndarray:
    return np.clip(np.asarray(probability, dtype=np.float64), EPS, 1.0 - EPS)


def logit(probability: np.ndarray | float) -> np.ndarray:
    p = clip_probability(probability)
    return np.log(p) - np.log1p(-p)


def sigmoid(value: np.ndarray | float) -> np.ndarray:
    z = np.clip(np.asarray(value, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def binary_entropy_from_logit(value: float) -> float:
    p = float(sigmoid(value))
    return float(-(p * np.log(p + EPS) + (1.0 - p) * np.log(1.0 - p + EPS)))


def point_log_loss(label: int, posterior_logit: float) -> float:
    p = float(sigmoid(posterior_logit))
    return float(-(label * np.log(p + EPS) + (1 - label) * np.log(1.0 - p + EPS)))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = max(len(y), 1)
    value = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        take = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if take.any():
            value += take.sum() / total * abs(float(y[take].mean()) - float(p[take].mean()))
    return float(value)


def evaluate_binary(
    y: np.ndarray, scores: np.ndarray, recall_k_rate: float = 0.01
) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    p = clip_probability(scores)
    result: Dict[str, float] = {
        "n": int(len(y)),
        "positives": int((y == 1).sum()),
        "ap": float(average_precision_score(y, p)) if np.unique(y).size > 1 else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if np.unique(y).size > 1 else float("nan"),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }
    predicted = p >= 0.5
    true_positive = int(np.sum((y == 1) & predicted))
    predicted_positive = int(predicted.sum())
    positives = max(1, int((y == 1).sum()))
    precision = true_positive / max(predicted_positive, 1)
    recall = true_positive / positives
    result["precision_at_0.5"] = float(precision)
    result["recall_at_0.5"] = float(recall)
    result["f1_at_0.5"] = float(2.0 * precision * recall / max(precision + recall, EPS))
    k = max(1, int(np.ceil(len(y) * recall_k_rate)))
    top = np.argsort(-p)[:k]
    top_true_positive = int((y[top] == 1).sum())
    top_precision = top_true_positive / k
    top_recall = top_true_positive / positives
    result[f"precision_at_{k}"] = float(top_precision)
    result[f"recall_at_{k}"] = float(top_recall)
    result[f"f1_at_{k}"] = float(
        2.0 * top_precision * top_recall / max(top_precision + top_recall, EPS)
    )
    result["k"] = int(k)
    return result
