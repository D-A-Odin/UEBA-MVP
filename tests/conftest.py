"""Helpers shared by the evaluation tests."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from ueba.evaluation.scored import ScenarioGroup, Scored
from ueba.generator.config import DriftConfig, GeneratorConfig
from ueba.pipeline.risk.config import RiskConfig

ROOT = Path(__file__).resolve().parents[1]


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


def small_generator_data() -> dict:
    """The shipped generator config as a small organisation over a week.

    A week instead of a fortnight, 20 people instead of 30 and a third of the events.
    """
    data = yaml.safe_load((ROOT / "configs" / "generator.yaml").read_text(encoding="utf-8"))
    data["period"]["days"] = 7
    data["organisation"]["users"] = 20
    data["behaviour"]["events_per_hour"] = [2, 5]
    return data


@pytest.fixture(scope="session")
def small_configs(tmp_path_factory) -> dict[str, Path]:
    """A small generator config and the model trained on two days, as files for the commands."""
    directory = tmp_path_factory.mktemp("small")
    generator = directory / "generator.yaml"
    generator.write_text(yaml.safe_dump(small_generator_data(), sort_keys=False), encoding="utf-8")
    risk = directory / "risk.yaml"
    risk.write_text(
        (ROOT / "configs" / "risk_model.yaml")
        .read_text(encoding="utf-8")
        .replace("training_window_days: 5", "training_window_days: 2"),
        encoding="utf-8",
    )
    return {"generator": generator, "risk": risk}


@pytest.fixture(scope="session")
def small_org() -> Callable[..., GeneratorConfig]:
    """A factory of small organisations with a drift: a run of the pipeline takes seconds.

    The drift starts on the fourth day. Keyword arguments override its settings.
    """

    def build(**drift: object) -> GeneratorConfig:
        settings: dict = {
            "day": 4,
            "moved_share": 0.3,
            "new_office": ["10.99.0.0/24"],
            "shifted_share": 0.2,
            "shift_hours": 4,
            **drift,
        }
        config = GeneratorConfig.from_dict(small_generator_data())
        return replace(config, drift=DriftConfig(**settings))

    return build


@pytest.fixture(scope="session")
def small_risk() -> RiskConfig:
    """The shipped model, trained on two days instead of five: a week leaves less time."""
    risk = RiskConfig.load(ROOT / "configs" / "risk_model.yaml")
    return replace(risk, ml=replace(risk.ml, training_window_days=2))
