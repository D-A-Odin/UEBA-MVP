"""Scenario-level detection: is an attack found, and how late."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .metrics import Spread, spread
from .scored import Scored


@dataclass(frozen=True, slots=True)
class ScenarioVerdict:
    """One attack scenario judged at one threshold.

    first_alert: position of the first alerted event in the scenario, None when
        the scenario is missed.
    """

    scenario_id: str
    attack_type: str
    events: int
    peak: float
    first_alert: int | None
    delay: float  # seconds from the scenario's first event to its first alert

    @property
    def detected(self) -> bool:
        return self.first_alert is not None

    @property
    def missed_events(self) -> int:
        """How many of the scenario's events went by before the first alert."""
        return self.events if self.first_alert is None else self.first_alert


def judge(
    scored: Scored, threshold: float, scores: np.ndarray | None = None
) -> list[ScenarioVerdict]:
    """Judge every attack scenario of one dataset: found when any of its events alerts."""
    scores = scored.scores if scores is None else scores
    verdicts = []
    for group in scored.groups:
        positions = np.flatnonzero(scores[group.indices] >= threshold)
        first = int(positions[0]) if len(positions) else None
        moments = scored.seconds[group.indices]
        verdicts.append(
            ScenarioVerdict(
                scenario_id=group.scenario_id,
                attack_type=group.attack_type,
                events=len(group.indices),
                peak=float(scores[group.indices].max()),
                first_alert=first,
                delay=0.0 if first is None else float(moments[first] - moments[0]),
            )
        )
    return verdicts


@dataclass(frozen=True, slots=True)
class TypeSummary:
    """One attack type over several seeds."""

    attack_type: str
    scenarios_per_seed: Spread
    detection: Spread  # share of scenarios found, over the seeds where the type occurs
    missed_events: Spread  # events before the first alert, over the scenarios found
    delay: Spread  # seconds to the first alert, over the scenarios found


def summarise_types(
    verdicts_by_seed: Sequence[Sequence[ScenarioVerdict]],
) -> list[TypeSummary]:
    """Group the verdicts by attack type, in order of first appearance.

    Detection is first taken per seed, over the scenarios of the type in that
    seed; the other two, over every scenario that was found.
    """
    grouped: dict[str, list[list[ScenarioVerdict]]] = {}
    for verdicts in verdicts_by_seed:
        by_type: dict[str, list[ScenarioVerdict]] = {}
        for verdict in verdicts:
            by_type.setdefault(verdict.attack_type, []).append(verdict)
        for name, found in by_type.items():
            grouped.setdefault(name, []).append(found)

    summaries = []
    for name, seeds in grouped.items():
        found = [verdict for seed in seeds for verdict in seed if verdict.detected]
        summaries.append(
            TypeSummary(
                attack_type=name,
                scenarios_per_seed=spread([len(seed) for seed in seeds]),
                detection=spread(
                    [sum(verdict.detected for verdict in seed) / len(seed) for seed in seeds]
                ),
                missed_events=spread([verdict.missed_events for verdict in found] or [0.0]),
                delay=spread([verdict.delay for verdict in found] or [0.0]),
            )
        )
    return summaries
