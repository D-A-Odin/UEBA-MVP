"""A scored dataset reduced to arrays: all the evaluation works with these."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ueba.domain.events import Label
from ueba.pipeline.runner import ScoredRun, StreamRun


@dataclass(frozen=True, slots=True)
class ScenarioGroup:
    """The events of one attack scenario, in the order they happened."""

    scenario_id: str
    attack_type: str
    indices: np.ndarray


@dataclass(frozen=True, slots=True)
class Scored:
    """One scored dataset.

    scores: the risk score of every event, in stream order.
    labels: the label of every event.
    positive: the events that count as a detection.
    seconds: seconds between the first event of the dataset and this one.
    components: the C, B and M of every event.
    groups: the attack scenarios.
    """

    seed: int
    scores: np.ndarray
    labels: np.ndarray
    positive: np.ndarray
    seconds: np.ndarray
    components: np.ndarray
    groups: list[ScenarioGroup]

    @property
    def events(self) -> int:
        return len(self.scores)

    def rescoring(self, scores: np.ndarray) -> Scored:
        """The same events under other scores: an ablation or another set of weights."""
        return replace(self, scores=np.asarray(scores, dtype=float))

    def peaks(self, scores: np.ndarray | None = None) -> np.ndarray:
        """The highest score of every attack scenario."""
        scores = self.scores if scores is None else scores
        if not self.groups:
            return np.empty(0)
        return np.array([scores[group.indices].max() for group in self.groups])


def is_positive(label: Label, positive_class: str) -> bool:
    """``attack`` leaves the anomalies on the negative side; ``attack_or_anomaly`` does not."""
    if positive_class == "attack_or_anomaly":
        return label in (Label.ATTACK, Label.ANOMALY)
    return label is Label.ATTACK


def collect(run: ScoredRun | StreamRun, seed: int, positive_class: str) -> Scored:
    """Reduce a scoring run to arrays."""
    if not run.scored:
        raise ValueError("nothing to evaluate: the run scored no events")
    events = [item.event for item in run.scored]
    start = events[0].timestamp
    indices: dict[str, list[int]] = {}
    for index, event in enumerate(events):
        if event.label is Label.ATTACK:
            indices.setdefault(event.scenario_id, []).append(index)
    return Scored(
        seed=seed,
        scores=np.array([item.risk.score for item in run.scored]),
        labels=np.array([item.event.label.value for item in run.scored]),
        positive=np.array([is_positive(item.event.label, positive_class) for item in run.scored]),
        seconds=np.array([(event.timestamp - start).total_seconds() for event in events]),
        components=np.array(
            [[item.risk.context, item.risk.behavioural, item.risk.ml] for item in run.scored]
        ),
        groups=[
            ScenarioGroup(scenario_id, events[position[0]].attack_type or "", np.array(position))
            for scenario_id, position in indices.items()
        ],
    )
