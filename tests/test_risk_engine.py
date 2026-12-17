"""The components together: the engine's verdict and the scoring pipeline."""

import json
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from math import exp
from pathlib import Path

import pytest

from ueba.cli import main
from ueba.domain.events import EventStatus, EventType, Label, SecurityEvent
from ueba.generator.config import GeneratorConfig
from ueba.generator.timeline import build_dataset, write_dataset
from ueba.pipeline.baseline import Baseline
from ueba.pipeline.enrich import raw_lines
from ueba.pipeline.normalize import NOT_AN_OBJECT, NOT_JSON
from ueba.pipeline.risk.config import RiskConfig
from ueba.pipeline.risk.ml import SilentScorer
from ueba.pipeline.risk.model import RiskAssessment, ScoredEvent
from ueba.pipeline.runner import RiskPipeline, alert_counts, format_alert_counts, score_file

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "risk_model.yaml"
GENERATOR_CONFIG_PATH = ROOT / "configs" / "generator.yaml"

OFFICE = "192.168.1.10"
FRESH_VPN = "10.20.0.99"  # a VPN address the user never had, still corporate
EXTERNAL = "185.44.11.9"
SENSITIVE = "finance/payroll"
SHARED = "shared/templates"
OUTSIDE = {"ip_address": EXTERNAL, "device_id": "unknown_device"}

#: How many scenarios of every attack type the shipped dataset holds. At the
#: shipped threshold of 0.6 every one of them is found on this seed; the sweep
#: over the seeds and the choice of the threshold are the evaluation's job.
SCENARIOS_OF_EACH_TYPE = {
    "brute_force": 6,
    "anomalous_login": 8,
    "data_exfiltration": 5,
    "compromised_account": 5,
    "insider_exfiltration": 4,
    "privilege_escalation": 4,
}

ACTIONS = {
    EventType.LOGIN_SUCCESS: "authentication",
    EventType.LOGIN_FAILED: "authentication",
    EventType.FILE_ACCESS: "read_file",
    EventType.DATA_EXPORT: "export",
    EventType.PRIVILEGE_CHANGE: "grant_role",
}


def at(hour: int, minute: int = 0, second: int = 0) -> datetime:
    """Monday 2026-03-02 at the given time."""
    return datetime(2026, 3, 2, hour, minute, second, tzinfo=UTC)


def event(
    moment: datetime, event_type: EventType = EventType.LOGIN_SUCCESS, **fields
) -> SecurityEvent:
    """An event of the employee at the office desk, unless overridden."""
    return SecurityEvent(
        event_id="evt_1",
        user_id=fields.get("user_id", "user_001"),
        event_type=event_type,
        timestamp=moment,
        ip_address=fields.get("ip_address", OFFICE),
        device_id=fields.get("device_id", "dev_001"),
        action=fields.get("action", ACTIONS[event_type]),
        status=EventStatus.FAILED if event_type is EventType.LOGIN_FAILED else EventStatus.SUCCESS,
        resource=fields.get("resource", SHARED),
        size_bytes=fields.get("size_bytes"),
        label=fields.get("label", Label.NORMAL),
        scenario_id=fields.get("scenario_id"),
        attack_type=fields.get("attack_type"),
    )


def lines(*events: SecurityEvent) -> list[str]:
    return [json.dumps(item.to_dict()) for item in events]


def failed_logins(start: datetime, attempts: int, gap: int = 10) -> list[SecurityEvent]:
    """A run of failed attempts from one outside source, ``gap`` seconds apart."""
    return [
        event(start + timedelta(seconds=gap * index), EventType.LOGIN_FAILED, **OUTSIDE)
        for index in range(attempts)
    ]


def opening_stream() -> list[SecurityEvent]:
    """Ten ordinary reads on each of the first three days."""
    return [
        event(at(9) + timedelta(days=day, minutes=30 * index), EventType.FILE_ACCESS)
        for day in range(3)
        for index in range(10)
    ]


class FixedScore:
    """A stand-in for the ML component that gives every event the same score."""

    def __init__(self, value: float) -> None:
        self._value = value

    def score(self, features) -> float:
        return self._value

    def score_many(self, features) -> list[float]:
        return [self._value] * len(features)


def score_events(
    baseline: Baseline, *events: SecurityEvent, ml: float = 0.0
) -> list[RiskAssessment]:
    """Score events with the shipped model, the ML component fixed to one value."""
    pipeline = RiskPipeline(baseline, RiskConfig.load(CONFIG_PATH), ml=FixedScore(ml))
    scored = pipeline.process_batch(lines(*events)).scored
    assert len(scored) == len(events)
    return [item.risk for item in scored]


def shipped_without_ml() -> RiskConfig:
    config = RiskConfig.load(CONFIG_PATH)
    return replace(config, ml=replace(config.ml, enabled=False))


@pytest.fixture
def baseline() -> Baseline:
    employee = {
        "user_id": "user_001",
        "role": "employee",
        "typical_login_hours": [9, 10, 13],
        "known_ips": [OFFICE, "10.20.0.5"],
        "known_devices": ["dev_001"],
        "typical_actions": ["authentication", "read_file", "export"],
        "work_hours": [9, 18],
        "work_days": [0, 1, 2, 3, 4],
    }
    admin = {
        **employee,
        "user_id": "admin_001",
        "role": "admin",
        "known_devices": ["dev_admin"],
        "typical_actions": [*employee["typical_actions"], "grant_role"],
    }
    return Baseline.from_dict(
        {
            "networks": {"office": ["192.168.1.0/24"], "vpn": ["10.20.0.0/24"]},
            "sensitive_resources": [SENSITIVE],
            "users": {profile["user_id"]: profile for profile in (employee, admin)},
        }
    )


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    dataset = build_dataset(GeneratorConfig.load(GENERATOR_CONFIG_PATH))
    return dataset, write_dataset(dataset, out)


@pytest.fixture(scope="module")
def run(generated):
    _, paths = generated
    out = paths["dataset"].parent / "scored.jsonl"
    return score_file(paths["dataset"], paths["baseline"], CONFIG_PATH, out)


# --- the engine ----------------------------------------------------------------


def test_an_ordinary_event_costs_only_its_ml_score(baseline):
    (risk,) = score_events(baseline, event(at(10, 5)), ml=0.2)

    assert (risk.context, risk.behavioural, risk.ml) == (0.0, 0.0, 0.2)
    assert risk.score == pytest.approx(0.05)
    assert risk.factors == ()
    assert not risk.is_alert


def test_the_score_is_the_weighted_sum_of_the_components(baseline):
    """A login from a fresh VPN address: one contextual factor and nothing else."""
    (risk,) = score_events(baseline, event(at(10, 5), ip_address=FRESH_VPN), ml=0.5)

    assert risk.context == pytest.approx(0.30)
    assert risk.behavioural == 0.0
    assert risk.score == pytest.approx(0.4 * 0.30 + 0.35 * 0.0 + 0.25 * 0.5)


def test_no_component_alone_reaches_the_threshold(baseline):
    """0.6 is more than any component contributes: an alert needs agreement."""
    (context_only,) = score_events(baseline, event(at(3), EventType.PRIVILEGE_CHANGE, **OUTSIDE))
    # Eight failed logins at the office desk at an hour the user never logs in at.
    typos = [
        event(at(15) + timedelta(seconds=10 * index), EventType.LOGIN_FAILED) for index in range(8)
    ]
    (behaviour_only,) = score_events(baseline, *typos)[-1:]
    (ml_only,) = score_events(baseline, event(at(10, 5)), ml=1.0)

    assert context_only.context > 0.9 and context_only.behavioural == 0.0
    assert context_only.score == pytest.approx(0.379, abs=1e-3)
    assert behaviour_only.behavioural > 0.9 and behaviour_only.context == 0.0
    assert behaviour_only.score == pytest.approx(0.333, abs=1e-3)
    assert ml_only.ml == 1.0 and ml_only.score == pytest.approx(0.25)
    assert not (context_only.is_alert or behaviour_only.is_alert or ml_only.is_alert)


def night_brute_force() -> list[SecurityEvent]:
    events = failed_logins(at(3), attempts=8)
    events.append(event(at(3, 1, 25), **OUTSIDE))  # the intruder gets in
    return events


def test_the_ml_component_widens_the_margin_of_a_night_brute_force(baseline):
    without_ml = score_events(baseline, *night_brute_force())
    with_ml = score_events(baseline, *night_brute_force(), ml=0.8)

    assert [risk.score for risk in without_ml] == sorted(risk.score for risk in without_ml)
    assert without_ml[-1].score == pytest.approx(0.637, abs=1e-3)  # the rules alone: just over 0.6
    assert with_ml[-1].score > 0.8
    assert with_ml[-1].is_alert


def test_the_explanation_names_every_factor_that_fired(baseline):
    (risk,) = score_events(baseline, *night_brute_force(), ml=0.8)[-1:]

    assert [(factor.name, factor.component) for factor in risk.factors] == [
        ("outside_work_time", "context"),
        ("new_ip", "context"),
        ("new_device", "context"),
        ("external_ip", "context"),
        ("failed_logins", "behavioural"),
        ("unusual_login_hour", "behavioural"),
    ]
    assert sum(risk.contributions.values()) == pytest.approx(risk.score)
    assert risk.to_dict()["is_alert"] is True


def test_an_insider_stockpiling_sensitive_files_then_exporting_is_caught(baseline):
    reads = [
        event(at(12, 5 * index), EventType.FILE_ACCESS, resource=SENSITIVE) for index in range(4)
    ]
    theft = event(at(12, 20), EventType.DATA_EXPORT, resource=SENSITIVE, size_bytes=5 * 10**9)

    scores = score_events(baseline, *reads, theft, ml=1.0)
    (without_a_streak,) = score_events(baseline, theft, ml=1.0)

    assert [risk.score for risk in scores] == pytest.approx(
        [0.37, 0.452, 0.533, 0.615, 0.769], abs=1e-3
    )
    assert scores[-1].is_alert
    assert not without_a_streak.is_alert  # the same export out of nowhere: no pattern yet


def test_a_role_change_right_after_an_unfamiliar_login_is_linked_to_it(baseline):
    change = event(at(10, 20), EventType.PRIVILEGE_CHANGE)

    (after_stranger,) = score_events(baseline, event(at(10), ip_address=FRESH_VPN), change, ml=1.0)[
        -1:
    ]
    (on_an_ordinary_day,) = score_events(baseline, event(at(10)), change, ml=1.0)[-1:]

    linked = [f.name for f in after_stranger.factors if f.component == "behavioural"]
    assert linked == ["after_unfamiliar_login"]
    assert on_an_ordinary_day.factors and all(
        factor.component == "context" for factor in on_an_ordinary_day.factors
    )
    assert after_stranger.score == pytest.approx(0.31 + 0.35 * 0.7 * exp(-20 / 60) + 0.25, abs=1e-3)
    assert after_stranger.is_alert
    assert after_stranger.score > on_an_ordinary_day.score


def test_an_administrators_routine_stays_quiet(baseline):
    admin = {"user_id": "admin_001", "device_id": "dev_admin"}
    routine = [
        event(at(10, 5 * index), EventType.FILE_ACCESS, resource=SENSITIVE, **admin)
        for index in range(3)
    ]
    routine.append(event(at(10, 15), EventType.PRIVILEGE_CHANGE, **admin))

    scores = score_events(baseline, *routine, ml=0.5)

    assert max(risk.score for risk in scores) < 0.2
    assert all(risk.behavioural == 0.0 for risk in scores)  # no streak for a privileged account
    assert not any(risk.is_alert for risk in scores)


# --- the pipeline --------------------------------------------------------------


def test_broken_records_are_counted_and_skipped(baseline):
    stream = [
        "{not json",
        lines(event(at(10, 5)))[0],
        "[1, 2, 3]",
        lines(event(at(10, 6)))[0],
    ]

    run = RiskPipeline(baseline, RiskConfig.load(CONFIG_PATH), ml=SilentScorer()).process_batch(
        stream
    )

    assert len(run.scored) == 2
    assert run.report.rejected == {NOT_JSON: 1, NOT_AN_OBJECT: 1}


def test_the_model_is_trained_on_the_opening_days_of_normal_traffic(baseline):
    attack = event(
        at(3) + timedelta(days=1),
        EventType.LOGIN_FAILED,
        label=Label.ATTACK,
        scenario_id="brute_force_1",
        attack_type="brute_force",
        **OUTSIDE,
    )
    late = event(at(10) + timedelta(days=6), EventType.FILE_ACCESS)  # past the training window
    stream = sorted([*opening_stream(), attack, late], key=lambda item: item.timestamp)

    run = RiskPipeline(baseline, RiskConfig.load(CONFIG_PATH)).process_batch(lines(*stream))

    assert run.training == {
        "events": 30,
        "days": 5,
        "from": at(9).isoformat(),
        "to": (at(9) + timedelta(days=5)).isoformat(),
    }


def test_single_lines_after_the_opening_batch_score_like_one_big_batch(baseline):
    """Once the opening batch has trained the model, the stream goes on one line at a time."""
    config = RiskConfig.load(CONFIG_PATH)
    later = [
        event(at(11) + timedelta(days=5, minutes=index), EventType.DATA_EXPORT, size_bytes=10**9)
        for index in range(3)
    ]

    pipeline = RiskPipeline(baseline, config)
    pipeline.process_batch(lines(*opening_stream()))
    one_by_one = [
        item.risk.score for line in lines(*later) if (item := pipeline.process(line)) is not None
    ]
    in_one_go = (
        RiskPipeline(baseline, config)
        .process_batch(lines(*opening_stream(), *later))
        .scored[-len(later) :]
    )

    assert one_by_one == pytest.approx([item.risk.score for item in in_one_go])


def flagged(run) -> int:
    return sum(item.risk.is_alert for item in run.scored)


def test_the_ml_component_can_be_switched_off(baseline):
    stream = lines(*opening_stream(), *night_brute_force())
    quiet = RiskPipeline(baseline, shipped_without_ml()).process_batch(stream)
    loud = RiskPipeline(baseline, RiskConfig.load(CONFIG_PATH)).process_batch(stream)

    assert quiet.training == {"events": 0}
    assert all(item.risk.ml == 0.0 for item in quiet.scored)
    assert any(item.risk.ml > 0.0 for item in loud.scored)
    assert flagged(quiet) <= flagged(loud)


def test_an_enabled_ml_component_needs_something_to_train_on(baseline):
    config = RiskConfig.load(CONFIG_PATH)
    no_window = replace(config, ml=replace(config.ml, training_window_days=0))

    with pytest.raises(ValueError, match="training_window_days"):
        RiskPipeline(baseline, no_window)


def test_alert_counts_split_the_verdicts_by_label(run):
    template = next(
        item
        for item in run.scored
        if item.event.label is Label.NORMAL and not item.event.scenario_id
    )

    def verdict(label: Label, score: float) -> ScoredEvent:
        scenario = {"scenario_id": "test_case"} if label is Label.ATTACK else {}
        return replace(
            template,
            event=replace(template.event, label=label, **scenario),
            risk=replace(template.risk, score=score, threshold=0.7),
        )

    scored = [
        verdict(Label.NORMAL, 0.1),
        verdict(Label.NORMAL, 0.9),
        verdict(Label.ANOMALY, 0.5),
        verdict(Label.ATTACK, 1.0),
    ]

    counts = alert_counts(scored)

    assert counts == {
        "anomaly": {"alerts": 0, "events": 1},
        "attack": {"alerts": 1, "events": 1},
        "normal": {"alerts": 1, "events": 2},
    }
    assert format_alert_counts(counts) == "anomaly 0 of 1, attack 1 of 1, normal 1 of 2"


# --- the shipped dataset -------------------------------------------------------


def test_every_event_is_scored_within_the_unit_interval(generated, run):
    dataset, _ = generated

    assert len(run.scored) == len(dataset.events)
    assert run.report.accepted == run.report.total and not run.report.rejected
    assert all(0.0 <= item.risk.score <= 1.0 for item in run.scored)
    assert all(item.risk.threshold == 0.6 for item in run.scored)
    assert run.training["events"] > 0


def test_no_ordinary_event_is_flagged(run):
    normal = [item for item in run.scored if item.event.label is Label.NORMAL]

    assert normal
    assert all(item.risk.score < item.risk.threshold for item in normal)


@pytest.mark.parametrize(("attack_type", "count"), sorted(SCENARIOS_OF_EACH_TYPE.items()))
def test_every_scenario_of_every_attack_type_is_found(run, attack_type, count):
    scenarios: dict[str, list[float]] = defaultdict(list)
    for item in run.scored:
        if item.event.attack_type == attack_type:
            scenarios[item.event.scenario_id].append(item.risk.score)

    assert len(scenarios) == count
    assert all(max(scores) >= run.scored[0].risk.threshold for scores in scenarios.values())


def test_every_alert_names_what_fired(run):
    alerts = [item for item in run.scored if item.risk.is_alert]

    assert alerts
    for item in alerts:
        assert item.risk.factors  # the ML score alone never explains an alert
        assert sum(item.risk.contributions.values()) == pytest.approx(item.risk.score)


def test_the_command_line_scores_the_dataset_like_the_pipeline(generated, run, tmp_path, capsys):
    _, paths = generated
    out = tmp_path / "scored.jsonl"

    exit_code = main(
        [
            "run",
            "--data",
            str(paths["dataset"]),
            "--baseline",
            str(paths["baseline"]),
            "--config",
            str(CONFIG_PATH),
            "--out",
            str(out),
        ]
    )

    assert exit_code == 0
    written = [json.loads(line) for line in raw_lines(out)]
    assert written == [item.to_dict() for item in run.scored]  # same data, same verdicts
    assert all(set(record) == {"event", "features", "risk"} for record in written)
    output = capsys.readouterr().out
    assert "ML model trained on" in output
    assert "Alerts (R >= 0.6)" in output


def test_run_command_explains_a_missing_dataset(tmp_path, capsys):
    exit_code = main(
        [
            "run",
            "--data",
            str(tmp_path / "missing.jsonl"),
            "--config",
            str(CONFIG_PATH),
            "--out",
            str(tmp_path / "out.jsonl"),
        ]
    )

    assert exit_code == 2
    assert "generate" in capsys.readouterr().err
