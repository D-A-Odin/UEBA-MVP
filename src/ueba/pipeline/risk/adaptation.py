"""Adaptive weights: feedback on past events corrects the weights of the components.

Every so many events the feedback that has arrived by then is looked at, and
the weights take a step: ``w <- alpha * w + (1 - alpha) * D``, where ``D`` is
where the feedback points them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from ueba.config import build_section
from ueba.domain.events import Label, SecurityEvent
from ueba.pipeline.risk.model import GRID_STEP, RiskWeights, weight_grid

QUALITIES = ("accuracy", "precision")
STEPS = ("share", "relative", "errors")


@dataclass(frozen=True, slots=True)
class AdaptationConfig:
    """How the weights adapt.

    alpha: how much of the old weights is kept; 1 never changes them.
    window_events: how much feedback one update looks at.
    feedback_delay: how late the labels arrive. They stand in for the
        confirmations an analyst gives in a real system.
    quality: how a component's quality is measured, see ``component_quality``.
    step: where the feedback points the weights. ``share`` is the formula of the
        thesis: towards the shares of the quality, whatever the weights are now.
        ``relative`` keeps the weights where the components perform alike and
        only shifts them towards the one that performs better. ``errors`` ignores
        the quality: the target is the combination of the grid that leaves the
        fewest errors on the feedback, see ``error_target``.
    grid_step: the step of the grid of weights ``errors`` searches.
    """

    alpha: float = 0.8
    window_events: int = 2000
    feedback_delay: timedelta = timedelta(hours=24)
    quality: str = "accuracy"
    step: str = "share"
    grid_step: float = GRID_STEP

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"adaptation.alpha must be in (0, 1], got {self.alpha}")
        if self.window_events < 1:
            raise ValueError("adaptation.window_events must be at least 1")
        if self.feedback_delay < timedelta(0):
            raise ValueError("adaptation.feedback_delay must not be negative")
        if self.quality not in QUALITIES:
            raise ValueError(f"adaptation.quality must be one of {QUALITIES}, got {self.quality!r}")
        if self.step not in STEPS:
            raise ValueError(f"adaptation.step must be one of {STEPS}, got {self.step!r}")
        steps = round(1 / self.grid_step)
        if not 0.0 < self.grid_step <= 1.0 or abs(1 / self.grid_step - steps) > 1e-9:
            raise ValueError(f"adaptation.grid_step must divide 1, got {self.grid_step}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AdaptationConfig:
        hours = data.get("feedback_delay_hours", 24)
        return build_section(
            cls,
            {
                **{key: value for key, value in data.items() if key != "feedback_delay_hours"},
                "feedback_delay": timedelta(hours=float(hours)),
            },
        )


def component_quality(scores: np.ndarray, attacks: np.ndarray, quality: str) -> np.ndarray:
    """How good every component is on a batch of feedback.

    scores: C, B and M of every feedback event. ``attacks`` marks the positive ones.

    precision: the share of a component's score mass that falls on attacks. A
        component that fires on ordinary events loses quality, whatever else it does.
    accuracy: one minus the error rate of the component on its own, attacks and
        ordinary events weighted equally: an attack is missed with ``1 - x``, an
        ordinary event is flagged with probability ``x``.
    """
    if quality == "precision":
        mass = scores.sum(axis=0)
        return np.divide(
            scores[attacks].sum(axis=0), mass, out=np.zeros(scores.shape[1]), where=mass > 0
        )
    on_attacks = scores[attacks].mean(axis=0)
    on_ordinary = scores[~attacks].mean(axis=0)
    return 1.0 - 0.5 * ((1.0 - on_attacks) + on_ordinary)


def weight_target(quality: np.ndarray, weights: np.ndarray, step: str) -> np.ndarray:
    """Where the quality points the weights; they sum to 1 either way."""
    if step == "relative":
        weighted = quality * weights
        return weighted / weighted.sum()
    return quality / quality.sum()


def error_target(
    scores: np.ndarray,
    attacks: np.ndarray,
    weights: np.ndarray,
    threshold: float,
    grid: np.ndarray,
) -> np.ndarray:
    """The combination of the grid that fixes most of the errors on a batch of feedback.

    An error is a missed attack or a false alarm at ``threshold``; the missed
    attacks count first. Of the combinations that tie, the one nearest to the
    weights in force wins, so that a window without errors leaves them alone.
    """
    risks = scores @ grid.T  # events by combinations
    missed = ((risks < threshold) & attacks[:, None]).sum(axis=0)
    false = ((risks >= threshold) & ~attacks[:, None]).sum(axis=0)
    errors = list(zip(missed.tolist(), false.tolist(), strict=True))
    best = min(errors)
    distance = np.abs(grid - weights).sum(axis=1)
    return grid[
        min((index for index, own in enumerate(errors) if own == best), key=distance.__getitem__)
    ]


@dataclass(frozen=True, slots=True)
class _Feedback:
    at: datetime
    attack: bool
    scores: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class WeightUpdate:
    """One correction of the weights."""

    at: datetime  # the moment of the update
    weights: RiskWeights  # after the correction
    quality: tuple[float, float, float]  # of the feedback window
    events: int  # in the feedback window


class WeightAdaptor:
    """Collects feedback and corrects the weights now and then.

    An update looks at the last ``window_events`` events whose feedback has
    arrived by then. The labels never reach the scoring itself.
    """

    def __init__(self, config: AdaptationConfig, weights: RiskWeights, threshold: float) -> None:
        self._config = config
        self.weights = weights
        self._threshold = threshold
        # for the ``errors`` step: a row per combination of the grid
        self._grid = np.array(
            [(item.context, item.behavioural, item.ml) for item in weight_grid(config.grid_step)]
        )
        self._feedback: list[_Feedback] = []  # in stream order, until too old to be of use
        self.history: list[WeightUpdate] = []

    def observe(self, event: SecurityEvent, context: float, behavioural: float, ml: float) -> None:
        """Remember a scored event until its feedback is due."""
        self._feedback.append(
            _Feedback(event.timestamp, event.label is Label.ATTACK, (context, behavioural, ml))
        )

    def update(self, now: datetime) -> RiskWeights | None:
        """Correct the weights with the feedback that has arrived by ``now``.

        Nothing happens when no feedback has arrived yet, when the window holds
        attacks only or ordinary events only, or when every component scored zero.
        """
        window = self._arrived(now)
        attacks = np.array([item.attack for item in window])
        if len(window) < 2 or attacks.all() or not attacks.any():
            return None
        scores = np.array([item.scores for item in window])
        if not scores.any():
            return None
        quality = component_quality(scores, attacks, self._config.quality)
        current = np.array([self.weights.context, self.weights.behavioural, self.weights.ml])
        if self._config.step == "errors":
            target = error_target(scores, attacks, current, self._threshold, self._grid)
        elif quality.sum() > 0:
            target = weight_target(quality, current, self._config.step)
        else:
            return None
        alpha = self._config.alpha
        moved = alpha * current + (1 - alpha) * target
        self.weights = RiskWeights(*[float(value) for value in moved])
        self.history.append(
            WeightUpdate(now, self.weights, tuple(float(value) for value in quality), len(window))
        )
        return self.weights

    def _arrived(self, now: datetime) -> list[_Feedback]:
        """The last ``window_events`` events whose feedback is due by ``now``.

        What lies before that window is dropped: no later update will look at it.
        """
        due = now - self._config.feedback_delay
        arrived = [item for item in self._feedback if item.at <= due]
        window = arrived[-self._config.window_events :]
        if window:
            first = next(index for index, item in enumerate(self._feedback) if item is window[0])
            self._feedback = self._feedback[first:]
        return window
