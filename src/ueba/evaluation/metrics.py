"""Event-level metrics: quality at one threshold and ranking quality across all of them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def share(part: float, whole: float) -> float:
    """A ratio that is 0 when there is nothing to take a share of."""
    return part / whole if whole else 0.0


@dataclass(frozen=True, slots=True)
class EventMetrics:
    """Quality at one threshold. An alert is an event at or above it."""

    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    false_negative_rate: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def metrics_at(scores: np.ndarray, positive: np.ndarray, threshold: float) -> EventMetrics:
    flagged = scores >= threshold
    hit = flagged & positive
    missed = ~flagged & positive
    false = flagged & ~positive
    tp, fn, fp = int(hit.sum()), int(missed.sum()), int(false.sum())
    tn = int(len(scores) - tp - fn - fp)
    precision = share(tp, tp + fp)
    recall = share(tp, tp + fn)
    return EventMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=share(2 * precision * recall, precision + recall),
        false_positive_rate=share(fp, fp + tn),
        false_negative_rate=share(fn, tp + fn),
    )


@dataclass(frozen=True, slots=True)
class Ranking:
    """Quality across all thresholds."""

    roc_auc: float
    pr_auc: float  # average precision
    prevalence: float  # share of positive events


def ranking(scores: np.ndarray, positive: np.ndarray) -> Ranking:
    """Area under the ROC curve and average precision, as sklearn computes them."""
    if positive.all() or not positive.any():
        raise ValueError("ranking needs both positive and negative events")
    return Ranking(
        roc_auc=float(roc_auc_score(positive, scores)),
        pr_auc=float(average_precision_score(positive, scores)),
        prevalence=float(positive.mean()),
    )


@dataclass(frozen=True, slots=True)
class Spread:
    """One value over several seeds."""

    mean: float
    std: float
    minimum: float
    maximum: float

    def __str__(self) -> str:
        return f"{self.mean:.3f} ± {self.std:.3f}"


def spread(values: Sequence[float]) -> Spread:
    """Mean, sample standard deviation, minimum and maximum."""
    values = list(values)
    if not values:
        raise ValueError("a spread needs at least one value")
    mean = sum(values) / len(values)
    if len(values) < 2:
        return Spread(mean, 0.0, mean, mean)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return Spread(mean, variance**0.5, min(values), max(values))
