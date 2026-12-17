from pathlib import Path

import pytest
import yaml

from ueba.generator.config import ANOMALY_KINDS, ATTACK_TYPES, GeneratorConfig

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "generator.yaml"


def load(**overrides) -> GeneratorConfig:
    """Load the shipped config with the given dotted-key overrides applied."""
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    for key, value in overrides.items():
        section = data
        *parents, leaf = key.split(".")
        for parent in parents:
            section = section[parent]
        if value is ...:
            del section[leaf]
        else:
            section[leaf] = value
    return GeneratorConfig.from_dict(data)


def test_shipped_config_loads():
    config = load()

    assert config.seed == 42
    assert config.period.days == 14
    assert config.organisation.users == 30
    assert config.behaviour.events_per_hour == (4, 12)
    assert set(config.attacks.counts) == set(ATTACK_TYPES)
    assert all(count > 0 for count in config.attacks.counts.values())


def test_ranges_become_tuples_and_unknown_keys_are_rejected():
    config = load()

    assert config.behaviour.work_start == (8, 10)
    assert config.organisation.networks.office == ("192.168.1.0/24", "192.168.2.0/24")
    assert config.organisation.resources.by_department["finance"] == (
        "finance/reports",
        "finance/budget",
        "finance/invoices",
    )

    with pytest.raises(ValueError, match="unknown keys"):
        load(**{"behaviour.unknown_knob": 1})


@pytest.mark.parametrize("key", ["period", "seed", "organisation"])
def test_missing_required_keys_are_rejected(key):
    with pytest.raises(ValueError, match="missing key"):
        load(**{key: ...})


def test_sections_with_defaults_may_be_omitted():
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    for key in ("behaviour", "anomalies", "attacks"):
        del data[key]

    config = GeneratorConfig.from_dict(data)

    assert config.behaviour.work_start == (8, 10)
    assert config.anomalies.per_day == 1.0
    assert config.attacks.counts == dict.fromkeys(ATTACK_TYPES, 0)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("organisation.role_shares", {"employee": 0.5, "admin": 0.15}, "sum to 1"),
        ("organisation.users", 0, "positive"),
        ("behaviour.typo_failure_rate", 1.5, "must be in"),
        ("behaviour.night_owls_share", -0.1, "must be in"),
        ("behaviour.work_start", [20, 10], "lower bound"),
        ("attacks.brute_force.attempts", [20, 8], "lower bound"),
        ("attacks.brute_force.success_rate", 2, "must be in"),
        ("attacks.counts", {"brute_force": 3, "phishing": 1}, "unknown attack types"),
        ("attacks.counts", {"brute_force": -1}, "non-negative"),
        ("anomalies.kinds", ["night_login", "teleport"], "unknown kinds"),
        ("period.days", 0, "positive"),
        ("seed", "not-a-number", "invalid literal"),
    ],
)
def test_invalid_values_are_rejected(key, value, message):
    with pytest.raises(ValueError, match=message):
        load(**{key: value})


def test_workday_must_start_before_it_ends():
    with pytest.raises(ValueError, match="work_start"):
        load(**{"behaviour.work_end": [8, 9]})


def test_every_department_needs_resources():
    departments = load().organisation.departments + ("logistics",)
    with pytest.raises(ValueError, match="every department"):
        load(**{"organisation.departments": list(departments)})


def test_omitted_attack_sections_fall_back_to_defaults():
    for attack_type in ATTACK_TYPES:
        config = load(**{f"attacks.{attack_type}": ...})
        assert getattr(config.attacks, attack_type) == getattr(load().attacks, attack_type)


def test_anomaly_kinds_default_to_everything():
    assert load().anomalies.kinds == ANOMALY_KINDS
