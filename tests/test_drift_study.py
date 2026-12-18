"""The comparison of the static and the adaptive models under drift: study, report, command."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from ueba.cli import main
from ueba.evaluation.drift import (
    ModelSpec,
    Setting,
    Study,
    StudyConfig,
    _run,
    models,
    settings,
    study,
)
from ueba.evaluation.drift_report import write_study
from ueba.evaluation.scored import collect
from ueba.generator.config import DriftConfig
from ueba.generator.timeline import build_dataset
from ueba.pipeline.baseline import Baseline
from ueba.pipeline.risk.adaptation import QUALITIES, STEPS, AdaptationConfig
from ueba.pipeline.runner import RiskPipeline

ROOT = Path(__file__).resolve().parents[1]
RISK_CONFIG_PATH = ROOT / "configs" / "risk_model.yaml"
GENERATOR_CONFIG_PATH = ROOT / "configs" / "generator.yaml"
STUDY_CONFIG_PATH = ROOT / "configs" / "adaptation.yaml"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DRIFT = DriftConfig(
    day=4, moved_share=0.3, new_office=("10.99.0.0/24",), shifted_share=0.2, shift_hours=4
)
FIXED = ("static", "profiles")  # the models that never touch the weights
TABLES = (
    "adaptation_models.csv",
    "adaptation_daily.csv",
    "adaptation_weights.csv",
    "adaptation_sensitivity.csv",
    "adaptation_ceiling.csv",
)
FIGURES = (
    "drift_alarms_registered.png",
    "adaptive_weights_registered.png",
    "drift_alarms_unregistered.png",
    "adaptive_weights_unregistered.png",
)


def quick(**overrides) -> StudyConfig:
    """A run of seconds: one seed of each group, a drift a week into a short period."""
    defaults: dict = {
        "seeds": (42,),
        "holdout_seeds": (7,),
        "drifts": (("registered", DRIFT), ("unregistered", replace(DRIFT, external=True))),
        "alphas": (0.8,),
        "intervals": (500,),
    }
    return StudyConfig(**{**defaults, **overrides})


@pytest.fixture(scope="module")
def small(small_org, small_risk) -> Study:
    return study(quick(), small_risk, small_org())


# --- what the study measures -----------------------------------------------------


def test_every_model_is_judged_on_every_scenario_before_and_after(small):
    names = [spec.name for spec in small.models]
    assert names[0] == "static"
    assert {"weights", "weights-precision", "weights-errors"} <= set(names)
    assert {"profiles", "profiles-weights", "profiles-errors"} <= set(names)
    for scenario in small.scenarios:
        assert set(scenario.before) == set(scenario.after) == set(names)
        assert (
            set(scenario.holdout_after)
            == set(scenario.explained)
            == set(scenario.history)
            == set(names)
        )
        assert [point.day for point in scenario.daily] == list(range(1, scenario.days + 1))
        for name in names:
            assert scenario.before[name].seeds == scenario.after[name].seeds == 1
            assert scenario.holdout_after[name].seeds == 1


def test_the_two_halves_of_the_static_model_add_up_to_its_batch_run(small, small_org, small_risk):
    scenario = small.scenarios[0]
    dataset = build_dataset(small_org(), seed=42)
    lines = [json.dumps(event.to_dict(), ensure_ascii=False) for event in dataset.events]
    run = RiskPipeline(Baseline.from_dict(dataset.baseline), small_risk).process_batch(lines)
    scored = collect(run, 42, "attack")
    false = ((scored.scores >= small_risk.threshold) & (scored.labels == "normal")).sum()

    before, after = scenario.before["static"], scenario.after["static"]
    # a seed holds one dataset: the mean over one seed is the count
    assert round(before.normal_alarms.mean + after.normal_alarms.mean) == false
    assert before.seeds == after.seeds == 1


def test_the_history_holds_every_correction_of_the_weights(small):
    for scenario in small.scenarios:
        for name, history in scenario.history.items():
            if name in FIXED:
                assert history == [[]]  # one seed, no corrections
                continue
            records = history[0]
            assert records  # the feedback did arrive in time to correct the weights
            for record in records:
                assert 1 <= record.day <= scenario.days
                assert (
                    record.weights.context + record.weights.behavioural + record.weights.ml
                    == pytest.approx(1.0)
                )
                assert len(record.quality) == 3 and record.events >= 2


def test_the_ceiling_is_no_worse_than_the_configured_weights(small):
    for scenario in small.scenarios:
        ceiling = scenario.ceiling
        static = scenario.after["static"]
        own = round(static.normal_alarms.mean * static.seeds)
        assert ceiling.tried == 231
        assert ceiling.alarms <= own  # the configured weights are one of the combinations
        assert ceiling.better < ceiling.tried
        assert 0.0 <= ceiling.detection <= 1.0


def test_the_explanation_accounts_for_every_false_alarm(small):
    for scenario in small.scenarios:
        for name, explained in scenario.explained.items():
            alarms = round(scenario.after[name].normal_alarms.mean * len(small.config.seeds))
            assert explained.alarms == alarms
            assert explained.stale <= explained.alarms
            assert explained.hopeless <= explained.alarms
            assert len(explained.components) == 3
            assert (explained.quality is None) is (name in FIXED)
            assert (
                sum(explained.factors.values()) <= explained.alarms * 10
            )  # a few factors per alarm


def test_the_profiles_learn_the_new_addresses_of_the_drift(small):
    """The false alarms on the people the drift touched are what the profiles take down."""
    scenario = small.scenarios[0]
    static, learned = scenario.explained["static"], scenario.explained["profiles"]
    assert learned.alarms <= static.alarms
    assert learned.stale <= static.stale


# --- the two protocols ------------------------------------------------------------


def one_dataset(small_org):
    """The small dataset of the study, with its lines and the first day."""
    dataset = build_dataset(small_org(), seed=42)
    lines = [json.dumps(event.to_dict(), ensure_ascii=False) for event in dataset.events]
    return dataset, lines, dataset.events[0].timestamp.date()


def test_warm_has_adapted_for_days_and_cold_has_just_started(small_org, small_risk):
    """``cold``: the first correction falls on the day of the change. ``warm``: before."""
    dataset, lines, start = one_dataset(small_org)
    spec = ModelSpec("weights", "weights", AdaptationConfig(step="errors"), None)

    cold = _run(lines, dataset.baseline, small_risk, 42, spec, start, protocol="cold")
    warm = _run(lines, dataset.baseline, small_risk, 42, spec, start)  # the default

    assert cold.updates[0].day == DRIFT.day
    assert warm.updates[0].day < DRIFT.day
    assert len(warm.updates) > len(cold.updates)
    for record in cold.updates + warm.updates:
        total = record.weights.context + record.weights.behavioural + record.weights.ml
        assert total == pytest.approx(1.0)


def test_the_cold_service_starts_the_day_after_the_training_window(small_org, small_risk):
    """It scores only what comes after the window; the model and the profiles are the warm ones.

    What a fresh service learns from nothing is the typical hourly load of every
    user: its behavioural component differs from the warm service's on the first
    day and converges. The context and the ML components do not differ.
    """
    dataset, lines, start = one_dataset(small_org)
    spec = models(quick())[0]  # the static model
    window = small_risk.ml.training_window_days

    warm = _run(lines, dataset.baseline, small_risk, 42, spec, start)
    cold = _run(lines, dataset.baseline, small_risk, 42, spec, start, protocol="cold")

    assert warm.scored.events == len(dataset.events)
    assert cold.scored.events < warm.scored.events
    assert cold.days[0] == window + 1 and (cold.days >= window + 1).all()
    common = slice(len(warm.scored.scores) - cold.scored.events, None)
    assert (cold.scored.labels == warm.scored.labels[common]).all()
    gap = np.abs(cold.scored.components - warm.scored.components[common])
    assert not gap[:, [0, 2]].any()  # the same ML model, the same profiles
    first, later = cold.days == window + 1, cold.days > window + 1
    assert gap[first, 1].max() > 0.1  # the typical load is still to be learnt
    assert gap[first, 1].max() > gap[later, 1].max()


def test_the_cold_protocol_needs_days_after_the_training_window(small_org, small_risk):
    dataset, lines, start = one_dataset(small_org)
    first_day = [line for line in lines if json.loads(line)["timestamp"][:10] == start.isoformat()]

    with pytest.raises(ValueError, match="after the training window"):
        _run(
            first_day, dataset.baseline, small_risk, 42, models(quick())[0], start, protocol="cold"
        )


# --- the settings of the sensitivity ---------------------------------------------


def test_each_setting_runs_once():
    config = quick(alphas=(0.7, 0.8), intervals=(250, 500, 1000))
    assert config.steps == STEPS and config.qualities == QUALITIES

    grid = settings(config)

    keys = [(setting.step, setting.quality, setting.alpha, setting.interval) for setting in grid]
    assert len(keys) == len(set(keys))
    ways = len(config.qualities) * len(STEPS[:-1]) + 1  # ``errors`` measures no quality
    assert len(grid) == ways * (len(config.alphas) + len(config.intervals) - 1)
    assert Setting("share", "accuracy", 0.8, 500) in grid  # the formula of the plan itself
    assert not any(setting.step == "errors" and setting.quality != "accuracy" for setting in grid)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"seeds": ()}, "seeds"),
        ({"drifts": ()}, "drift"),
        ({"seeds": (1, 1)}, "must not repeat"),
        ({"holdout_seeds": (42,)}, "must not take part"),
        ({"drifts": (("d", DRIFT), ("d", DRIFT))}, "each used once"),
        ({"drifts": (("", DRIFT),)}, "names"),
        ({"drifts": (("late", replace(DRIFT, day=0)),)}, "day 1 or later"),
        ({"feedback_delay_hours": -1.0}, "feedback_delay_hours"),
        ({"window_events": 0}, "window_events"),
        ({"alphas": ()}, "alphas"),
        ({"alphas": (0.0,)}, "alphas"),
        ({"alphas": (1.5,)}, "alphas"),
        ({"intervals": (0,)}, "intervals"),
        ({"steps": ("guess",)}, "steps"),
        ({"qualities": ()}, "qualities"),
        ({"qualities": ("recall",)}, "qualities"),
        ({"protocol": "live"}, "protocol"),
    ],
)
def test_the_config_rejects_what_it_cannot_work_with(overrides, message):
    with pytest.raises(ValueError, match=message):
        quick(**overrides)


def test_a_drift_that_leaves_no_time_to_see_it_is_rejected(small_org, small_risk):
    config = quick(drifts=(("late", replace(DRIFT, day=7)),))
    with pytest.raises(ValueError, match="the period is too short"):
        study(config, small_risk, small_org())


def test_the_shipped_config_loads():
    config = StudyConfig.load(STUDY_CONFIG_PATH)

    assert config.seeds == (42, 1, 2, 3, 5)
    assert config.holdout_seeds == (23, 29, 31)
    assert [name for name, _ in config.drifts] == ["registered", "unregistered"]
    assert [drift.external for _, drift in config.drifts] == [False, True]
    assert all(drift.day == 8 and drift.moved_share == 0.3 for _, drift in config.drifts)
    assert config.alphas == (0.7, 0.8, 0.9)  # the range the thesis names
    assert config.steps == STEPS and config.qualities == QUALITIES
    assert config.feedback_delay_hours == 24 and config.window_events == 2000
    assert config.protocol == "warm"


def test_a_config_with_a_typo_is_rejected(tmp_path):
    path = tmp_path / "study.yaml"
    path.write_text("seeds: [1]\ndrifts: {}\nalpha: [0.8]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        StudyConfig.load(path)

    with pytest.raises(ValueError, match="expected a mapping"):
        StudyConfig.from_dict({"seeds": [1], "drifts": [1, 2]})


# --- the report ------------------------------------------------------------------


def test_the_report_writes_the_markdown_the_tables_and_the_figures(small, tmp_path):
    written = write_study(small, tmp_path)

    assert [path.name for path in written] == [
        "adaptation.md",
        *TABLES,
        *FIGURES,
    ]
    text = (tmp_path / "adaptation.md").read_text(encoding="utf-8")
    for heading in (
        "# Адаптивная модель при изменении поведения",
        "## 1. Итог",
        "## 2. Сценарий «registered»",
        "## 3. Сценарий «unregistered»",
        "## 4. Чувствительность весов к настройкам (E5)",
        "## Файлы",
    ):
        assert heading in text
    assert text.count("С 4-го дня 30 % сотрудников") == 4  # the setup row and both scenarios
    assert ("**не подтверждается**" in text) != ("она подтверждается" in text)  # one verdict
    assert "**Лучшие веса задним числом**" in text
    assert "None" not in text and "nan" not in text
    for figure in FIGURES:
        assert f"]({figure})" in text
    for path in written[1 : 1 + len(TABLES)]:
        assert path.read_text(encoding="utf-8").splitlines()[0].startswith(("scenario", "step"))
    for path in written[-len(FIGURES) :]:
        assert path.read_bytes()[:8] == PNG_SIGNATURE


# --- the command -----------------------------------------------------------------


STUDY_CONFIG = """
seeds: [42, 7]
holdout_seeds: [9]
drifts:
  registered:
    day: 4
    moved_share: 0.30
    new_office: ["10.99.0.0/24"]
    shifted_share: 0.20
    shift_hours: 4
alphas: [0.8]
intervals: [500]
steps: [share]
qualities: [accuracy]
"""


@pytest.fixture
def configs(tmp_path_factory) -> dict[str, Path]:
    """A small study config, a small generator and a model that trains on two days."""
    directory = tmp_path_factory.mktemp("configs")
    study_config = directory / "adaptation.yaml"
    study_config.write_text(STUDY_CONFIG, encoding="utf-8")
    data = yaml.safe_load(GENERATOR_CONFIG_PATH.read_text(encoding="utf-8"))
    data["period"]["days"] = 7
    data["organisation"]["users"] = 20
    data["behaviour"]["events_per_hour"] = [2, 5]
    generator = directory / "generator.yaml"
    generator.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    risk = directory / "risk.yaml"
    risk.write_text(
        RISK_CONFIG_PATH.read_text(encoding="utf-8").replace(
            "training_window_days: 5", "training_window_days: 2"
        ),
        encoding="utf-8",
    )
    return {"study": study_config, "generator": generator, "risk": risk}


def test_adapt_command_compares_the_models_and_writes_a_report(configs, tmp_path, capsys):
    exit_code = main(
        [
            "adapt",
            "--config",
            str(configs["study"]),
            "--generator",
            str(configs["generator"]),
            "--risk-config",
            str(configs["risk"]),
            "--out",
            str(tmp_path / "reports"),
        ]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Report written to" in out and "adaptation.md" in out
    assert "Drift 'registered'" in out
    assert "best fixed weights with hindsight" in out
    assert (tmp_path / "reports" / "adaptation.md").exists()


def test_adapt_command_can_run_one_seed_and_one_drift(configs, tmp_path):
    exit_code = main(
        [
            "adapt",
            "--config",
            str(configs["study"]),
            "--generator",
            str(configs["generator"]),
            "--risk-config",
            str(configs["risk"]),
            "--seeds",
            "42",
            "--drifts",
            "registered",
            "--out",
            str(tmp_path),
        ]
    )

    assert exit_code == 0
    text = (tmp_path / "adaptation.md").read_text(encoding="utf-8")
    assert "| Seed выбора | 42 |" in text
    assert "| Контрольные seed | нет |" in text
    assert "Сценарий «unregistered»" not in text


def test_adapt_command_keeps_the_cold_protocol_apart(configs, tmp_path, monkeypatch):
    """Without ``--out`` the warm tables go to reports/, the cold ones to reports/cold/."""
    monkeypatch.chdir(tmp_path)
    common = [
        "adapt",
        "--config",
        str(configs["study"]),
        "--generator",
        str(configs["generator"]),
        "--risk-config",
        str(configs["risk"]),
        "--seeds",
        "42",
        "--drifts",
        "registered",
    ]

    assert main([*common, "--protocol", "cold"]) == 0
    assert main(common) == 0

    reports = tmp_path / "reports"
    cold = (reports / "cold" / "adaptation.md").read_text(encoding="utf-8")
    warm = (reports / "adaptation.md").read_text(encoding="utf-8")
    assert "| Протокол | сервис запускается" in cold
    assert "| Протокол | сервис работает с первого события" in warm
    assert (reports / "cold" / "adaptation_models.csv").exists()


def test_adapt_command_explains_an_unknown_drift(configs, tmp_path, capsys):
    exit_code = main(
        [
            "adapt",
            "--config",
            str(configs["study"]),
            "--generator",
            str(configs["generator"]),
            "--risk-config",
            str(configs["risk"]),
            "--drifts",
            "nowhere",
            "--out",
            str(tmp_path),
        ]
    )

    assert exit_code == 2
    assert "No such drift" in capsys.readouterr().err


def test_adapt_command_explains_a_missing_config(tmp_path, capsys):
    exit_code = main(["adapt", "--config", str(tmp_path / "missing.yaml"), "--out", str(tmp_path)])

    assert exit_code == 2
    assert "File not found" in capsys.readouterr().err
