"""Search over the weights of the components: every combination of a grid."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ueba.pipeline.risk.model import RiskWeights

from .scored import Scored
from .sweep import ThresholdSummary, recommend, summarise_samples

#: Per-seed samples of one threshold, in the order ``summarise_samples`` takes them.
SAMPLES = (
    "detection",
    "precision",
    "recall",
    "f1",
    "false_alarm_rate",
    "normal_alarms",
    "anomaly_alarms",
)
CHUNK = 64  # combinations scored at once: the whole grid would take too much memory


def weight_grid(step: float) -> list[RiskWeights]:
    """Every combination of weights that are multiples of ``step`` and sum to 1."""
    count = round(1 / step)
    grid = []
    for context in range(count + 1):
        for behavioural in range(count + 1 - context):
            ml = count - context - behavioural
            weights = [round(index * step, 6) for index in (context, behavioural, ml)]
            grid.append(RiskWeights(*weights))
    return grid


@dataclass(frozen=True, slots=True)
class WeightRow:
    weights: RiskWeights
    recommended: ThresholdSummary | None  # by the usual rule
    best_f1: ThresholdSummary


def _flag_counts(block: np.ndarray, matrix: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Per threshold and combination: how many of the block's events would be flagged."""
    counts = []
    for start in range(0, len(matrix), CHUNK):
        projected = block @ matrix[start : start + CHUNK].T  # events × combinations
        counts.append(np.array([(projected >= threshold).sum(axis=0) for threshold in thresholds]))
    return np.concatenate(counts, axis=1)


def _ratio(part: np.ndarray, whole: np.ndarray) -> np.ndarray:
    return np.divide(part, whole, out=np.zeros_like(part, dtype=float), where=whole != 0)


def _seed_samples(
    scored: Scored, matrix: np.ndarray, thresholds: np.ndarray
) -> dict[str, np.ndarray]:
    """Per threshold and combination: the event counts and the scenarios found."""
    components = scored.components
    flagged = {
        "positive": _flag_counts(components[scored.positive], matrix, thresholds).astype(float),
        "negative": _flag_counts(components[~scored.positive], matrix, thresholds).astype(float),
        "normal": _flag_counts(components[scored.labels == "normal"], matrix, thresholds),
        "anomaly": _flag_counts(
            components[(scored.labels == "anomaly") & ~scored.positive], matrix, thresholds
        ),
    }
    tp, fp = flagged["positive"], flagged["negative"]
    fn, tn = float(scored.positive.sum()) - tp, float((~scored.positive).sum()) - fp
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    # The highest score of every scenario under every combination: 32 × combinations.
    peaks = np.array(
        [(components[group.indices] @ matrix.T).max(axis=0) for group in scored.groups]
    )
    return {
        "detection": np.array(
            [(peaks >= threshold).sum(axis=0) for threshold in thresholds]
        ).astype(float)
        / max(len(scored.groups), 1),
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
        "false_alarm_rate": _ratio(fp, fp + tn),
        "normal_alarms": flagged["normal"].astype(float),
        "anomaly_alarms": flagged["anomaly"].astype(float),
    }


def search_weights(
    scoreds: Sequence[Scored],
    grid: Sequence[RiskWeights],
    thresholds: Sequence[float],
    max_false_alarm_rate: float,
) -> list[WeightRow]:
    """Judge every combination of weights on every seed, the best first.

    No event is scored again: the score is a linear combination of the stored
    components, so the search is a sweep over their weights.
    """
    if not scoreds:
        raise ValueError("the weights search needs at least one scored dataset")
    matrix = np.array([[weights.context, weights.behavioural, weights.ml] for weights in grid])
    grid_thresholds = np.asarray(thresholds, dtype=float)
    per_seed = [_seed_samples(scored, matrix, grid_thresholds) for scored in scoreds]
    table = {name: np.stack([seed[name] for seed in per_seed]) for name in SAMPLES}

    rows = []
    for index, weights in enumerate(grid):
        summaries = [
            summarise_samples(threshold, *(table[name][:, position, index] for name in SAMPLES))
            for position, threshold in enumerate(thresholds)
        ]
        rows.append(
            WeightRow(
                weights=weights,
                recommended=recommend(summaries, max_false_alarm_rate),
                best_f1=max(summaries, key=lambda summary: summary.f1.mean),
            )
        )
    rows.sort(key=_rank, reverse=True)
    return rows


def _rank(row: WeightRow) -> tuple[float, float, float]:
    """More scenarios found first; of equals, fewer false alarms, then a higher
    threshold, which leaves more margin between the usual and the suspicious."""
    if row.recommended is None:
        return (-1.0, 0.0, 0.0)
    return (
        row.recommended.detection.mean,
        -row.recommended.false_alarm_rate.mean,
        row.recommended.threshold,
    )
