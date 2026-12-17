"""ML component: Isolation Forest over a compact numeric view of the features.

Isolation Forest is known to lose its edge as the number of features grows: a point
that stands out in a few coordinates takes longer to isolate when the trees can split
on many others. The default view therefore keeps eight features, and the list is
configurable so that a wider view can be compared against it in evaluation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from ueba.domain.events import EventType

from ..features import Features

if TYPE_CHECKING:
    from .config import MLConfig

UNFAMILIAR_TAU_MINUTES = 60.0

ENCODERS: Mapping[str, Callable[[Features], float]] = {
    # The hour of the day is cyclic: 23 and 0 are neighbours.
    "login_hour_sin": lambda f: math.sin(2 * math.pi * f.login_hour / 24),
    "login_hour_cos": lambda f: math.cos(2 * math.pi * f.login_hour / 24),
    "is_work_time": lambda f: f.is_work_time,
    "failed_login_count_10m": lambda f: f.failed_login_count_10m,
    "is_new_ip": lambda f: f.is_new_ip,
    "is_new_device": lambda f: f.is_new_device,
    "event_frequency_1h": lambda f: f.event_frequency_1h,
    "frequency_ratio": lambda f: f.frequency_ratio,
    "privileged_user": lambda f: f.privileged_user,
    "is_unusual_login_hour": lambda f: f.is_unusual_login_hour,
    "is_rare_action": lambda f: f.is_rare_action,
    "is_sensitive_resource": lambda f: f.is_sensitive_resource,
    "is_external_ip": lambda f: f.is_external_ip,
    "log_size_bytes": lambda f: math.log1p(f.size_bytes),
    "unfamiliar_login_closeness": lambda f: (
        0.0
        if f.minutes_since_unfamiliar_login < 0
        else math.exp(-f.minutes_since_unfamiliar_login / UNFAMILIAR_TAU_MINUTES)
    ),
    "event_type_login_success": lambda f: float(f.event_type == EventType.LOGIN_SUCCESS.value),
    "event_type_login_failed": lambda f: float(f.event_type == EventType.LOGIN_FAILED.value),
    "event_type_file_access": lambda f: float(f.event_type == EventType.FILE_ACCESS.value),
    "event_type_data_export": lambda f: float(f.event_type == EventType.DATA_EXPORT.value),
    "event_type_privilege_change": lambda f: float(
        f.event_type == EventType.PRIVILEGE_CHANGE.value
    ),
}

ML_FEATURES: tuple[str, ...] = tuple(ENCODERS)

DEFAULT_ML_FEATURES: tuple[str, ...] = (
    "login_hour_sin",
    "login_hour_cos",
    "is_work_time",
    "failed_login_count_10m",
    "event_frequency_1h",
    "is_new_ip",
    "is_sensitive_resource",
    "log_size_bytes",
)


@runtime_checkable
class Scorer(Protocol):
    def score(self, features: Features) -> float: ...

    def score_many(self, features: Sequence[Features]) -> Sequence[float]: ...


@runtime_checkable
class TrainableScorer(Protocol):
    def fit(self, features: Sequence[Features]) -> None: ...


class SilentScorer:
    """Stands in for the ML component when it is switched off."""

    def score(self, features: Features) -> float:
        return 0.0

    def score_many(self, features: Sequence[Features]) -> Sequence[float]:
        return [0.0] * len(features)


class IsolationForestScorer:
    """Anomaly score of one event in [0, 1], trained on events known to be normal.

    The forest's own scale is narrow: normal events occupy a small band of
    scores. The band is stretched so that the bulk of the training events maps
    to 0 and the most unusual of them to 1; anything more unusual is clipped.
    """

    def __init__(self, config: MLConfig) -> None:
        self._config = config
        self._forest: IsolationForest | None = None
        self._low = 0.0
        self._high = 1.0

    @property
    def trained(self) -> bool:
        return self._forest is not None

    def fit(self, features: Sequence[Features]) -> None:
        if len(features) < 2:
            raise ValueError("the ML scorer needs at least two events to train on")
        matrix = self._matrix(features)
        self._forest = IsolationForest(
            n_estimators=self._config.n_estimators,
            # A small stream is sampled whole; asking for more would only raise a warning.
            max_samples=min(self._config.max_samples, len(features)),
            random_state=self._config.seed,
        ).fit(matrix)
        raw = -self._forest.score_samples(matrix)
        self._low = float(np.quantile(raw, self._config.low_quantile))
        self._high = float(np.quantile(raw, self._config.high_quantile))
        if self._high <= self._low:  # every training event scored alike
            self._high = self._low + 1e-9

    def score(self, features: Features) -> float:
        return self.score_many([features])[0]

    def score_many(self, features: Sequence[Features]) -> Sequence[float]:
        """Score many events in one call.

        One event at a time costs milliseconds each because of the per-call
        overhead of the forest; a whole batch costs microseconds per event.
        """
        if not features:
            return []
        if self._forest is None:
            raise RuntimeError("the ML scorer is not trained: call fit() or load()")
        raw = -self._forest.score_samples(self._matrix(features))
        scaled = (raw - self._low) / (self._high - self._low)
        return np.clip(scaled, 0.0, 1.0).tolist()

    def save(self, path: str | Path) -> None:
        if self._forest is None:
            raise RuntimeError("nothing to save: the ML scorer is not trained")
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> IsolationForestScorer:
        scorer = joblib.load(path)
        if not isinstance(scorer, cls):
            raise ValueError(f"{path} does not contain an IsolationForestScorer")
        return scorer

    def _matrix(self, features: Sequence[Features]) -> np.ndarray:
        return np.array(
            [[ENCODERS[name](item) for name in self._config.features] for item in features],
            dtype=float,
        )
