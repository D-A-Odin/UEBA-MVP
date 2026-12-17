import ipaddress
import json
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

import pytest

from ueba.cli import main
from ueba.domain.events import EventStatus, EventType, Label, SecurityEvent
from ueba.domain.profile import Role, UserProfile
from ueba.generator.attacks import SCENARIO_MARGIN
from ueba.generator.config import GeneratorConfig
from ueba.generator.timeline import build_dataset, summarize

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "generator.yaml"


@pytest.fixture(scope="module")
def config() -> GeneratorConfig:
    return GeneratorConfig.load(CONFIG_PATH)


@pytest.fixture(scope="module")
def dataset(config):
    return build_dataset(config)


@pytest.fixture(scope="module")
def profiles(dataset) -> dict[str, UserProfile]:
    return {user_id: UserProfile.from_dict(p) for user_id, p in dataset.baseline["users"].items()}


def scenarios(dataset, attack_type) -> list[list[SecurityEvent]]:
    """Events of every scenario of one attack type, each scenario in time order."""
    grouped = defaultdict(list)
    for event in dataset.events:
        if event.attack_type == attack_type:
            grouped[event.scenario_id].append(event)
    return list(grouped.values())


def test_same_seed_gives_the_same_dataset(config):
    assert build_dataset(config, seed=11).events == build_dataset(config, seed=11).events


def test_another_seed_gives_another_dataset(config):
    assert build_dataset(config, seed=11).events != build_dataset(config, seed=12).events


def test_seed_argument_overrides_the_config(config):
    assert build_dataset(config, seed=11).baseline["seed"] == 11


def test_events_are_in_time_order_with_sequential_ids(dataset):
    timestamps = [event.timestamp for event in dataset.events]
    ids = [event.event_id for event in dataset.events]

    assert timestamps == sorted(timestamps)
    assert ids == [f"evt_{number:06d}" for number in range(1, len(ids) + 1)]


def test_every_event_survives_a_json_round_trip(dataset):
    for event in dataset.events:
        assert SecurityEvent.from_dict(event.to_dict()) == event


def test_labels_and_scenarios_follow_the_config(dataset, config):
    summary = summarize(dataset)

    assert summary["by_label"]["normal"] / summary["events"] > 0.9
    assert summary["attacks"]["scenarios"] == config.attacks.counts
    for event in dataset.events:
        if event.label is Label.ATTACK:
            assert event.scenario_id and event.attack_type
            assert 0.0 <= event.expected_risk <= 1.0
        elif event.label is Label.ANOMALY:
            assert event.scenario_id.startswith("anomaly_")
            assert event.attack_type is None
        else:
            assert event.scenario_id is None
            assert event.attack_type is None and event.expected_risk is None


def test_normal_events_stay_within_the_profile(dataset, profiles):
    """Normal traffic never leaves the corporate networks, but VPN addresses do change."""
    networks = dataset.baseline["networks"]
    corporate = [
        ipaddress.ip_network(cidr)
        for name, cidrs in networks.items()
        if name != "external"
        for cidr in cidrs
    ]

    def is_corporate(address: str) -> bool:
        parsed = ipaddress.ip_address(address)
        return any(parsed in network for network in corporate)

    outside = fresh_address = normal = 0
    for event in dataset.events:
        if event.label is not Label.NORMAL:
            continue
        profile = profiles[event.user_id]
        assert profile.is_known_ip(event.ip_address) or is_corporate(event.ip_address)
        assert profile.is_known_device(event.device_id)
        assert profile.is_typical_action(event.action)
        assert event.status in (EventStatus.SUCCESS, EventStatus.FAILED)
        outside += not profile.is_work_time(event.timestamp)
        fresh_address += not profile.is_known_ip(event.ip_address)
        normal += 1

    # Weekend work and overtime exist, but they are the exception.
    assert outside / normal < 0.10
    # The VPN gateway hands out new addresses now and then: "new IP" alone is no alarm.
    assert 0 < fresh_address / normal < 0.10


def test_human_logins_happen_in_working_hours(dataset, profiles):
    logins = [
        event
        for event in dataset.events
        if event.event_type is EventType.LOGIN_SUCCESS
        and event.label is Label.NORMAL
        and profiles[event.user_id].role is not Role.SERVICE_ACCOUNT
    ]

    at_work = sum(profiles[event.user_id].is_work_time(event.timestamp) for event in logins)
    assert at_work / len(logins) > 0.95


def test_failed_logins_of_normal_users_come_in_ones_and_twos(dataset):
    """A typo is one or two failures; a longer run only happens in an attack."""
    runs = defaultdict(list)
    for event in dataset.events:
        if event.label is Label.NORMAL and event.event_type is EventType.LOGIN_FAILED:
            runs[(event.user_id, event.timestamp.date())].append(event)

    assert runs  # typos do happen
    for failures in runs.values():
        assert len(failures) <= 2
        assert all(
            later.timestamp - earlier.timestamp <= timedelta(minutes=1)
            for earlier, later in zip(failures, failures[1:], strict=False)
        )


def test_brute_force_is_a_run_of_failures_from_one_source(dataset, config):
    low, high = config.attacks.brute_force.attempts
    gap_low, gap_high = config.attacks.brute_force.gap_seconds

    for events in scenarios(dataset, "brute_force"):
        failures = [event for event in events if event.event_type is EventType.LOGIN_FAILED]
        assert low <= len(failures) <= high
        assert all(event.event_type is EventType.LOGIN_FAILED for event in events[:-1])
        assert events[-1].event_type in (EventType.LOGIN_FAILED, EventType.LOGIN_SUCCESS)
        assert len({(event.user_id, event.ip_address, event.device_id) for event in events}) == 1
        risks = [event.expected_risk for event in failures]
        assert risks == sorted(risks) and risks[-1] > risks[0]
        for earlier, later in zip(failures, failures[1:], strict=False):
            assert (
                timedelta(seconds=gap_low)
                <= later.timestamp - earlier.timestamp
                <= timedelta(seconds=gap_high)
            )


def test_data_exfiltration_reads_and_exports_sensitive_data(dataset, config):
    sensitive = set(dataset.baseline["sensitive_resources"])
    min_bytes = config.attacks.data_exfiltration.export_bytes[0]

    for events in scenarios(dataset, "data_exfiltration"):
        types = [event.event_type for event in events]
        assert types[0] is EventType.LOGIN_SUCCESS
        assert types[-1] is EventType.DATA_EXPORT
        assert set(types) == {EventType.LOGIN_SUCCESS, EventType.FILE_ACCESS, EventType.DATA_EXPORT}
        assert all(event.resource in sensitive for event in events[1:])
        exports = [event for event in events if event.event_type is EventType.DATA_EXPORT]
        reads = [event for event in events if event.event_type is EventType.FILE_ACCESS]
        assert all(event.size_bytes >= min_bytes for event in exports)
        assert all(event.expected_risk == 0.9 for event in exports)
        assert exports[0].expected_risk > max(event.expected_risk for event in reads)


def test_privilege_escalation_grants_admin_rights_after_login(dataset):
    for events in scenarios(dataset, "privilege_escalation"):
        types = [event.event_type for event in events]
        change = [event for event in events if event.event_type is EventType.PRIVILEGE_CHANGE]

        assert len(change) == 1
        assert change[0].action == "grant_role"
        assert change[0].resource == f"role:admin -> {change[0].user_id}"
        assert types.index(EventType.PRIVILEGE_CHANGE) == 1  # right after the login
        assert types[-1] is EventType.FILE_ACCESS
        assert change[0].expected_risk == max(event.expected_risk for event in events)


def test_compromised_account_fails_its_way_in_then_exports(dataset, config):
    low, high = config.attacks.compromised_account.attempts

    for events in scenarios(dataset, "compromised_account"):
        types = [event.event_type for event in events]
        first_success = types.index(EventType.LOGIN_SUCCESS)

        assert low <= first_success <= high
        assert all(event_type is EventType.LOGIN_FAILED for event_type in types[:first_success])
        assert types[-1] is EventType.DATA_EXPORT
        assert EventType.FILE_ACCESS in types[first_success:]
        assert events[-1].expected_risk == 0.95


def test_compromised_account_pivots_inside_after_the_login(dataset, profiles):
    for events in scenarios(dataset, "compromised_account"):
        types = [event.event_type for event in events]
        entry = types.index(EventType.LOGIN_SUCCESS)

        # The way in: every failed attempt and the successful login from one outside address.
        assert all(event.ip_address == events[0].ip_address for event in events[: entry + 1])
        # Then everything comes from a single host inside, unknown to the victim.
        pivot_ip = events[-1].ip_address
        assert pivot_ip != events[0].ip_address
        assert all(event.ip_address == pivot_ip for event in events[entry + 1 :])
        assert not profiles[events[0].user_id].is_known_ip(pivot_ip)


def test_insider_exfiltration_is_invisible_in_the_context(dataset, profiles, config):
    sensitive = set(dataset.baseline["sensitive_resources"])
    min_bytes = config.attacks.insider_exfiltration.export_bytes[0]

    for events in scenarios(dataset, "insider_exfiltration"):
        profile = profiles[events[0].user_id]
        assert profile.role is Role.EMPLOYEE
        assert all(profile.is_known_ip(event.ip_address) for event in events)
        assert all(profile.is_known_device(event.device_id) for event in events)
        assert all(profile.is_work_time(event.timestamp) for event in events)
        assert all(event.resource in sensitive for event in events)
        assert all(event.expected_risk <= 0.85 for event in events)
        exports = [event for event in events if event.event_type is EventType.DATA_EXPORT]
        assert exports and all(event.size_bytes >= min_bytes for event in exports)


def test_anomalous_login_is_at_night_from_an_unseen_place(dataset, profiles):
    for events in scenarios(dataset, "anomalous_login"):
        login = events[0]
        profile = profiles[login.user_id]

        assert login.event_type is EventType.LOGIN_SUCCESS
        assert len(events) <= 2
        assert 0 <= login.timestamp.hour < 5
        assert not profile.is_known_ip(login.ip_address)
        assert not profile.is_known_device(login.device_id)


def test_anomalies_are_benign_deviations_from_the_profile(dataset, profiles):
    anomalies = [event for event in dataset.events if event.label is Label.ANOMALY]

    assert anomalies
    for event in anomalies:
        profile = profiles[event.user_id]
        kind = event.scenario_id.removeprefix("anomaly_")
        if kind == "night_login":
            assert 0 <= event.timestamp.hour < 5
            assert profile.is_known_ip(event.ip_address)
        elif kind == "new_ip":
            assert not profile.is_known_ip(event.ip_address)
            assert profile.is_known_device(event.device_id)
        elif kind == "new_device":
            assert not profile.is_known_device(event.device_id)
            assert profile.is_known_ip(event.ip_address)
        elif kind == "unusual_action":
            assert event.event_type is EventType.DATA_EXPORT
            assert not profile.is_typical_action("export")


def test_attack_scenarios_on_one_user_are_spaced_apart(dataset):
    windows = defaultdict(list)
    for event in dataset.events:
        if event.label is Label.ATTACK:
            windows[(event.scenario_id, event.user_id, event.attack_type)].append(event.timestamp)

    per_user = defaultdict(list)
    for (scenario_id, user_id, _), stamps in windows.items():
        per_user[user_id].append((min(stamps), max(stamps), scenario_id))

    for intervals in per_user.values():
        intervals.sort()
        for earlier, later in zip(intervals, intervals[1:], strict=False):
            assert later[0] - earlier[1] >= SCENARIO_MARGIN, (earlier, later)


def test_baseline_covers_every_user_with_the_configured_roles(dataset, profiles, config):
    assert {event.user_id for event in dataset.events} <= set(profiles)

    roles = Counter(profile.role for profile in profiles.values())
    assert sum(roles.values()) == config.organisation.users
    assert roles[Role.ADMIN] == round(
        config.organisation.users * config.organisation.role_shares[Role.ADMIN]
    )
    assert roles[Role.SERVICE_ACCOUNT] == round(
        config.organisation.users * config.organisation.role_shares[Role.SERVICE_ACCOUNT]
    )


def test_generate_command_writes_dataset_baseline_and_summary(tmp_path, capsys):
    out = tmp_path / "run"

    exit_code = main(["generate", "--config", str(CONFIG_PATH), "--out", str(out), "--seed", "7"])

    assert exit_code == 0
    lines = (out / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["events"] == len(lines) > 0
    assert summary["seed"] == 7
    baseline = json.loads((out / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["seed"] == 7
    assert set(baseline["users"]) >= {json.loads(line)["user_id"] for line in lines}
    assert "Events:" in capsys.readouterr().out
