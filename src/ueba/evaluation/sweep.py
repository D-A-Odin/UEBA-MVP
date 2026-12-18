"""Quality at every threshold of a grid, and the choice of one of them."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .metrics import EventMetrics, Spread, metrics_at, share, spread
from .scored import Scored


@dataclass(frozen=True, slots=True)
class SweepRow:
    """One seed at one threshold."""

    seed: int
    threshold: float
    metrics: EventMetrics
    alarms: Mapping[str, int]  # false alarms by the label of the flagged event
    scenarios_found: int
    scenarios_total: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "seed": self.seed,
            "threshold": self.threshold,
            **self.metrics.to_dict(),
            "normal_alarms": self.alarms.get("normal", 0),
            "anomaly_alarms": self.alarms.get("anomaly", 0),
            "scenarios_found": self.scenarios_found,
            "scenarios_total": self.scenarios_total,
        }


def sweep_row(
    scored: Scored,
    threshold: float,
    scores: np.ndarray | None = None,
    peaks: np.ndarray | None = None,
) -> SweepRow:
    scores = scored.scores if scores is None else scores
    peaks = scored.peaks(scores) if peaks is None else peaks
    false = (scores >= threshold) & ~scored.positive
    alarms = Counter(scored.labels[false].tolist())
    return SweepRow(
        seed=scored.seed,
        threshold=threshold,
        metrics=metrics_at(scores, scored.positive, threshold),
        alarms=dict(sorted(alarms.items())),
        scenarios_found=int((peaks >= threshold).sum()),
        scenarios_total=len(peaks),
    )


def sweep(
    scored: Scored, thresholds: Sequence[float], scores: np.ndarray | None = None
) -> list[SweepRow]:
    """One row per threshold; the scenario peaks are taken once."""
    scores = scored.scores if scores is None else scores
    peaks = scored.peaks(scores)
    return [sweep_row(scored, threshold, scores, peaks) for threshold in thresholds]


def masked_row(scored: Scored, threshold: float, mask: np.ndarray) -> SweepRow:
    """One seed at one threshold, over the events that ``mask`` picks.

    A scenario counts as found when one of its events inside the mask alerts.
    """
    scores, positive, labels = scored.scores[mask], scored.positive[mask], scored.labels[mask]
    false = (scores >= threshold) & ~positive
    # where a picked event of the dataset lies among the picked ones; -1 when not picked
    place = np.full(scored.events, -1)
    place[np.flatnonzero(mask)] = np.arange(len(scores))
    peaks = []
    for group in scored.groups:
        rows = place[group.indices]
        if len(rows := rows[rows >= 0]):
            peaks.append(scores[rows].max())
    return SweepRow(
        seed=scored.seed,
        threshold=threshold,
        metrics=metrics_at(scores, positive, threshold),
        alarms=dict(sorted(Counter(labels[false].tolist()).items())),
        scenarios_found=int((np.array(peaks) >= threshold).sum()),
        scenarios_total=len(peaks),
    )


@dataclass(frozen=True, slots=True)
class ThresholdSummary:
    """Across the seeds, at one threshold."""

    threshold: float
    seeds: int
    detection: Spread  # share of attack scenarios found
    precision: Spread
    recall: Spread
    f1: Spread
    false_alarm_rate: Spread  # false alarms over all negative events
    normal_alarms: Spread  # false alarms on ordinary events, count per seed
    anomaly_alarms: Spread  # alerts on anomalies, count per seed


def summarise_samples(
    threshold: float,
    detection: Sequence[float],
    precision: Sequence[float],
    recall: Sequence[float],
    f1: Sequence[float],
    false_alarm_rate: Sequence[float],
    normal_alarms: Sequence[float],
    anomaly_alarms: Sequence[float],
) -> ThresholdSummary:
    """Summarise per-seed samples of one threshold."""
    return ThresholdSummary(
        threshold=threshold,
        seeds=len(detection),
        detection=spread(detection),
        precision=spread(precision),
        recall=spread(recall),
        f1=spread(f1),
        false_alarm_rate=spread(false_alarm_rate),
        normal_alarms=spread(normal_alarms),
        anomaly_alarms=spread(anomaly_alarms),
    )


def summarise(rows: Sequence[SweepRow]) -> ThresholdSummary:
    """Across the seeds, at one threshold."""
    thresholds = {row.threshold for row in rows}
    if len(thresholds) != 1:
        raise ValueError(f"rows of one threshold expected, got {sorted(thresholds)}")
    return summarise_samples(
        rows[0].threshold,
        [share(row.scenarios_found, row.scenarios_total) for row in rows],
        [row.metrics.precision for row in rows],
        [row.metrics.recall for row in rows],
        [row.metrics.f1 for row in rows],
        [row.metrics.false_positive_rate for row in rows],
        [row.alarms.get("normal", 0) for row in rows],
        [row.alarms.get("anomaly", 0) for row in rows],
    )


def summarise_sweep(
    rows: Sequence[SweepRow], thresholds: Sequence[float]
) -> list[ThresholdSummary]:
    """Across the seeds, at every threshold, in the grid's order."""
    by_threshold: dict[float, list[SweepRow]] = {threshold: [] for threshold in thresholds}
    for row in rows:
        by_threshold[row.threshold].append(row)
    return [summarise(by_threshold[threshold]) for threshold in thresholds]


def recommend(
    summaries: Sequence[ThresholdSummary], max_false_alarm_rate: float
) -> ThresholdSummary | None:
    """The threshold to ship: the most scenarios found within the false-alarm budget.

    Among the thresholds whose mean false-alarm rate fits the budget, the one
    where the mean share of scenarios found is highest; of equals, the highest
    threshold, since it raises the fewest alarms. None when no threshold fits.
    """
    affordable = [
        summary for summary in summaries if summary.false_alarm_rate.mean <= max_false_alarm_rate
    ]
    if not affordable:
        return None
    best = max(summary.detection.mean for summary in affordable)
    return max(
        (summary for summary in affordable if abs(summary.detection.mean - best) <= 1e-9),
        key=lambda summary: summary.threshold,
    )
