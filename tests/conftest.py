"""Helpers shared by the evaluation tests."""

from collections.abc import Sequence

import numpy as np
import pytest

from ueba.evaluation.scored import ScenarioGroup, Scored


def build_scored(
    seed: int,
    rows: Sequence[tuple[float, str, str | None]],
    components: Sequence[tuple[float, float, float]] | None = None,
) -> Scored:
    """A scored dataset from ``(score, label, scenario_id)`` rows.

    The events are a minute apart; the scenarios are grouped by their id in
    order of first appearance, and their type is the id up to the underscore.
    ``components`` are the C, B and M of every event, zeros when left out.
    """
    scores = np.array([row[0] for row in rows], dtype=float)
    labels = np.array([row[1] for row in rows])
    positions: dict[str, list[int]] = {}
    for position, (_, label, scenario_id) in enumerate(rows):
        if label == "attack":
            positions.setdefault(scenario_id, []).append(position)
    return Scored(
        seed=seed,
        scores=scores,
        labels=labels,
        positive=labels == "attack",
        seconds=np.arange(len(rows)) * 60.0,
        components=np.zeros((len(rows), 3)) if components is None else np.array(components),
        groups=[
            ScenarioGroup(scenario_id, scenario_id.split("_")[0], np.array(indexes))
            for scenario_id, indexes in positions.items()
        ],
    )


@pytest.fixture
def make_scored():
    return build_scored
