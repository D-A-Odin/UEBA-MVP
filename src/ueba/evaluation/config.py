"""Evaluation configuration: a typed and strict view of ``configs/evaluation.yaml``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ueba.config import build_section

#: What counts as a detection. With ``attack`` the anomalies stay on the negative
#: side: unusual, but not an attack. With ``attack_or_anomaly`` they are positives.
POSITIVE_CLASSES = ("attack", "attack_or_anomaly")
#: Which numeric view of an event the forest is compared on.
FEATURE_SETS = ("default", "all")
DEFAULT_FEATURE_SETS = (("compact", "default"), ("full", "all"))
#: How the study of the adaptive models brings the service to the change: the
#: same stream services either way. ``warm``: the service has run since the
#: first event and meets the change with a week of adaptation behind it.
#: ``cold``: the service starts the day after the training window with the
#: trained model and meets the change two days later, as a fresh deployment does.
PROTOCOLS = ("warm", "cold")


@dataclass(frozen=True, slots=True)
class ThresholdGrid:
    low: float
    high: float
    step: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.low < self.high <= 1.0:
            raise ValueError(
                f"thresholds: expected 0 <= low < high <= 1, got {self.low} and {self.high}"
            )
        if not 0.0 < self.step <= self.high - self.low:
            raise ValueError(
                f"thresholds.step must be positive and not wider than the range, got {self.step}"
            )

    @property
    def values(self) -> tuple[float, ...]:
        """The grid, the upper bound included."""
        count = math.floor((self.high - self.low) / self.step + 1e-9)
        return tuple(round(self.low + index * self.step, 6) for index in range(count + 1))


@dataclass(frozen=True, slots=True)
class PerformanceConfig:
    batch_sizes: tuple[int, ...] = (1, 16, 64, 256, 1024)
    events_per_batch_size: int = 2000
    events_one_by_one: int = 200  # one event at a time costs milliseconds each
    repeats: int = 2

    def __post_init__(self) -> None:
        if not self.batch_sizes or any(size < 1 for size in self.batch_sizes):
            raise ValueError("performance.batch_sizes must name positive sizes")
        if len(set(self.batch_sizes)) != len(self.batch_sizes):
            raise ValueError("performance.batch_sizes must not repeat")
        smallest = min(
            self.events_per_batch_size, self.events_one_by_one, self.repeats, *self.batch_sizes
        )
        if smallest < 1:
            raise ValueError("performance: sizes, events and repeats must be at least 1")


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """How the model is judged.

    seeds: datasets the threshold and the settings are chosen on.
    holdout_seeds: datasets that take no part in the choice and only check it.
    max_false_alarm_rate: the share of negative events that may be flagged at the
        recommended threshold.
    """

    seeds: tuple[int, ...]
    holdout_seeds: tuple[int, ...] = ()
    positive_class: str = "attack"
    thresholds: ThresholdGrid = ThresholdGrid(0.40, 0.90, 0.05)
    thesis_range: tuple[float, float] = (0.6, 0.8)
    max_false_alarm_rate: float = 0.001
    ml_feature_sets: tuple[tuple[str, str], ...] = DEFAULT_FEATURE_SETS
    weights_step: float = 0.05
    performance: PerformanceConfig = PerformanceConfig()

    def __post_init__(self) -> None:
        if not self.seeds:
            raise ValueError("seeds must name at least one dataset")
        if len(set(self.seeds)) != len(self.seeds) or len(set(self.holdout_seeds)) != len(
            self.holdout_seeds
        ):
            raise ValueError("seeds and holdout_seeds must not repeat")
        overlap = sorted(set(self.seeds) & set(self.holdout_seeds))
        if overlap:
            raise ValueError(f"holdout seeds must not take part in the choice: {overlap}")
        if self.positive_class not in POSITIVE_CLASSES:
            raise ValueError(
                f"positive_class must be one of {POSITIVE_CLASSES}, got {self.positive_class!r}"
            )
        if not 0.0 <= self.thesis_range[0] < self.thesis_range[1] <= 1.0:
            raise ValueError(f"thesis_range must be a range inside [0, 1], got {self.thesis_range}")
        if not 0.0 <= self.max_false_alarm_rate <= 1.0:
            raise ValueError(
                f"max_false_alarm_rate must be in [0, 1], got {self.max_false_alarm_rate}"
            )
        if not 0.0 < self.weights_step <= 1.0:
            raise ValueError(f"weights_step must be in (0, 1], got {self.weights_step}")
        steps = 1 / self.weights_step
        if abs(steps - round(steps)) > 1e-9:
            raise ValueError(
                f"weights_step must divide 1, like 0.05 or 0.1; got {self.weights_step}"
            )
        names = [name for name, _ in self.ml_feature_sets]
        if not names or len(set(names)) != len(names):
            raise ValueError("ml_feature_sets must name at least one set, each once")
        unknown = sorted({choice for _, choice in self.ml_feature_sets} - set(FEATURE_SETS))
        if unknown:
            raise ValueError(f"ml_feature_sets: unknown choices {unknown}, expected {FEATURE_SETS}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationConfig:
        if not isinstance(data, dict):
            raise ValueError("evaluation config: expected a mapping at the top level")
        sections = {
            **data,
            "ml_feature_sets": tuple(
                data.get("ml_feature_sets", dict(DEFAULT_FEATURE_SETS)).items()
            ),
            "thresholds": build_section(
                ThresholdGrid, data.get("thresholds", {"low": 0.4, "high": 0.9, "step": 0.05})
            ),
            "performance": build_section(PerformanceConfig, data.get("performance", {})),
        }
        return build_section(cls, sections)

    @classmethod
    def load(cls, path: str | Path) -> EvaluationConfig:
        with open(path, encoding="utf-8") as stream:
            return cls.from_dict(yaml.safe_load(stream))
