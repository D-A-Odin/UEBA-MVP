"""Value types of the risk model: weights, factors and the assessment of one event."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ueba.domain.events import SecurityEvent

from ..features import Features

COMPONENTS = ("context", "behavioural", "ml")
GRID_STEP = 0.05  # of the grid of weights the adaptive model searches

#: A factor weaker than this is treated as absent, so that explanations list only
#: what really fired.
MIN_STRENGTH = 0.05


def noisy_or(strengths: Iterable[float]) -> float:
    """Combine factor strengths as the chance that at least one of them is real.

    The result stays in [0, 1] however many factors fire, and a second factor adds
    less than it would on its own: the evidence overlaps.
    """
    remaining = 1.0
    for strength in strengths:
        remaining *= 1.0 - min(max(strength, 0.0), 1.0)
    return 1.0 - remaining


@dataclass(frozen=True, slots=True)
class RiskWeights:
    """Weights of the three components; they sum to 1, so the score stays in [0, 1]."""

    context: float
    behavioural: float
    ml: float

    def __post_init__(self) -> None:
        for name in COMPONENTS:
            if getattr(self, name) < 0:
                raise ValueError(f"weights.{name} must be non-negative")
        total = self.context + self.behavioural + self.ml
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"weights must sum to 1, got {total:.6f}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RiskWeights:
        missing = [name for name in COMPONENTS if name not in data]
        if missing:
            raise ValueError(f"weights: missing {missing}")
        unknown = sorted(set(data) - set(COMPONENTS))
        if unknown:
            raise ValueError(f"weights: unknown keys {unknown}")
        return cls(
            context=float(data["context"]),
            behavioural=float(data["behavioural"]),
            ml=float(data["ml"]),
        )


def weight_grid(step: float = GRID_STEP) -> list[RiskWeights]:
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
class Factor:
    """A factor that fired.

    strength: how fully the factor is present, 0 to 1.
    standalone: the risk the factor would carry on its own, its weight times its
    strength. Factors of one component overlap, so their standalone risks add up
    to more than the component score.
    """

    name: str
    component: str
    strength: float
    standalone: float


class FactorBag:
    """Collects the factors of one component and scores them together."""

    def __init__(self, component: str) -> None:
        self.component = component
        self.factors: list[Factor] = []

    def add(self, name: str, weight: float, strength: float = 1.0) -> None:
        if weight > 0 and strength >= MIN_STRENGTH:
            self.factors.append(Factor(name, self.component, strength, weight * strength))

    def score(self) -> float:
        return noisy_or(factor.standalone for factor in self.factors)


@dataclass(frozen=True, slots=True)
class RiskAssessment:
    """The verdict on one event: the score, what went into it and why."""

    score: float
    threshold: float
    context: float
    behavioural: float
    ml: float
    contributions: Mapping[str, float]
    factors: tuple[Factor, ...]

    @property
    def is_alert(self) -> bool:
        return self.score >= self.threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 6),
            "threshold": self.threshold,
            "is_alert": self.is_alert,
            "components": {
                "context": round(self.context, 6),
                "behavioural": round(self.behavioural, 6),
                "ml": round(self.ml, 6),
            },
            "contributions": {name: round(value, 6) for name, value in self.contributions.items()},
            "factors": [
                {
                    "name": factor.name,
                    "component": factor.component,
                    "strength": round(factor.strength, 6),
                    "standalone": round(factor.standalone, 6),
                }
                for factor in self.factors
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RiskAssessment:
        """Back from the wire, where every number is rounded to six decimals."""
        return cls(
            score=data["score"],
            threshold=data["threshold"],
            **data["components"],
            contributions=data["contributions"],
            factors=tuple(
                Factor(item["name"], item["component"], item["strength"], item["standalone"])
                for item in data["factors"]
            ),
        )


@dataclass(frozen=True, slots=True)
class ScoredEvent:
    """An enriched event with its assessment: the payload of ``security_events_scored``."""

    event: SecurityEvent
    features: Features
    risk: RiskAssessment

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event.to_dict(),
            "features": self.features.to_dict(),
            "risk": self.risk.to_dict(),
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any], event: SecurityEvent) -> ScoredEvent:
        """A stored record back together with the event of the dataset it came from.

        The wire carries the observable fields only: the ground truth — the label,
        the scenario — never leaves the dataset, so it is joined by ``event_id``.
        """
        if record["event"]["event_id"] != event.event_id:
            raise ValueError(
                f"record {record['event']['event_id']} does not belong to {event.event_id}"
            )
        return cls(
            event, Features.from_dict(record["features"]), RiskAssessment.from_dict(record["risk"])
        )
