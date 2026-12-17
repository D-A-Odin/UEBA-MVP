import json
from collections import defaultdict
from pathlib import Path

import pytest

from ueba.cli import main
from ueba.domain.events import EventType, Label, SecurityEvent
from ueba.domain.profile import Role
from ueba.generator.config import GeneratorConfig
from ueba.generator.timeline import build_dataset, write_dataset
from ueba.pipeline.baseline import Baseline
from ueba.pipeline.enrich import Enricher, enrich_file, enrich_lines, raw_lines
from ueba.pipeline.normalize import NOT_AN_OBJECT, NOT_JSON, InvalidEvent, Normalizer

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "generator.yaml"

VALID = json.dumps(
    {
        "event_id": "evt_1",
        "user_id": "user_001",
        "event_type": "login_success",
        "timestamp": "2026-03-02T09:17:00",
        "ip_address": "192.168.1.24",
        "device_id": "dev_014",
        "action": "authentication",
        "status": "success",
    }
)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """The shipped dataset, written to disk the way the CLI does it."""
    out = tmp_path_factory.mktemp("data")
    dataset = build_dataset(GeneratorConfig.load(CONFIG_PATH))
    return dataset, write_dataset(dataset, out)


@pytest.fixture(scope="module")
def enriched(generated):
    dataset, paths = generated
    events, report = enrich_lines(raw_lines(paths["dataset"]), Baseline.load(paths["baseline"]))
    return dataset, events, report


def by_scenario(enriched_events, attack_type: str):
    grouped = defaultdict(list)
    for item in enriched_events:
        if item.event.attack_type == attack_type:
            grouped[item.event.scenario_id].append(item)
    return list(grouped.values())


# --- normaliser ---------------------------------------------------------------


def test_normaliser_accepts_a_well_formed_record():
    normalizer = Normalizer()

    event = normalizer.parse_line(VALID)

    assert event.event_id == "evt_1"
    assert (normalizer.report.accepted, dict(normalizer.report.rejected)) == (1, {})


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("{not json", NOT_JSON),
        ("", NOT_JSON),
        ("[1, 2, 3]", NOT_AN_OBJECT),
        (VALID.replace("login_success", "bomb"), "event_type"),
        (VALID.replace("evt_1", ""), "event_id"),
        (VALID.replace("user_001", ""), "user_id"),
        (VALID.replace("192.168.1.24", "192.168.311.24"), "ip_address"),
        (VALID.replace("2026-03-02T09:17:00", "yesterday"), "timestamp"),
    ],
)
def test_malformed_records_are_rejected_with_the_offending_field(line, reason):
    normalizer = Normalizer()

    with pytest.raises(InvalidEvent) as caught:
        normalizer.parse_line(line)

    assert caught.value.reason == reason
    assert normalizer.report.rejected == {reason: 1}
    assert normalizer.report.samples == [caught.value]
    assert normalizer.report.total == 1


def test_parse_report_keeps_a_few_samples_but_counts_everything():
    report = Normalizer().report
    for number in range(10):
        report.note(InvalidEvent(NOT_JSON, number))

    assert report.rejected == {NOT_JSON: 10}
    assert len(report.samples) == report.sample_limit


# --- enricher -----------------------------------------------------------------


def test_enricher_skips_broken_records_and_keeps_the_stream_going(generated):
    _, paths = generated
    baseline = Baseline.load(paths["baseline"])
    lines = [
        "{not json",
        VALID,
        "[1, 2, 3]",
        VALID.replace("192.168.1.24", "999.0.0.1"),
        VALID.replace("evt_1", "evt_2"),
    ]

    enricher = Enricher(baseline)
    kept = [item for line in lines if (item := enricher.process_line(line)) is not None]

    assert [item.event.event_id for item in kept] == ["evt_1", "evt_2"]
    assert enricher.report.accepted == 2
    assert enricher.report.rejected == {NOT_JSON: 1, NOT_AN_OBJECT: 1, "ip_address": 1}
    assert enricher.report.total == 5


def test_enriching_the_same_dataset_twice_gives_the_same_features(generated):
    _, paths = generated
    baseline = Baseline.load(paths["baseline"])

    first, _ = enrich_lines(raw_lines(paths["dataset"]), baseline)
    second, _ = enrich_lines(raw_lines(paths["dataset"]), baseline)

    assert [item.to_dict() for item in first] == [item.to_dict() for item in second]


def test_every_event_of_the_dataset_is_enriched(enriched):
    dataset, events, report = enriched

    assert len(events) == len(dataset.events)
    assert report.accepted == report.total and not report.rejected
    assert [item.event.event_id for item in events] == [event.event_id for event in dataset.events]


# --- what the generator guarantees shows up in the features -------------------


def test_normal_traffic_is_familiar_except_for_fresh_vpn_addresses(enriched):
    _, events, _ = enriched
    normal = [item for item in events if item.event.label is Label.NORMAL]

    assert all(item.features.is_new_device == 0 for item in normal)
    assert all(item.features.is_rare_action == 0 for item in normal)
    assert all(item.features.is_external_ip == 0 for item in normal)
    # Sensitive resources belong to admins in normal operation.
    assert all(
        item.features.is_sensitive_resource == 0
        for item in normal
        if not item.features.privileged_user
    )

    fresh = [item for item in normal if item.features.is_new_ip]
    assert fresh  # the VPN gateway does hand out new addresses...
    assert all(item.features.is_new_device == 0 for item in fresh)  # ...to the usual devices


def test_brute_force_builds_up_to_a_peak(enriched):
    _, events, _ = enriched

    scenarios = by_scenario(events, "brute_force")
    assert scenarios
    for scenario in scenarios:
        counts = [item.features.failed_login_count_10m for item in scenario]
        assert counts == sorted(counts)  # evidence accumulates attempt by attempt
        assert counts[-1] >= 7


def test_insider_exfiltration_leaves_no_trace_in_the_context(enriched):
    _, events, _ = enriched

    scenarios = by_scenario(events, "insider_exfiltration")
    assert scenarios
    for scenario in scenarios:
        assert all(item.features.is_new_ip == 0 for item in scenario)
        assert all(item.features.is_new_device == 0 for item in scenario)
        assert all(item.features.is_work_time == 1 for item in scenario)
        assert all(item.features.is_unusual_login_hour == 0 for item in scenario)
        assert all(item.features.is_external_ip == 0 for item in scenario)
        assert all(
            item.features.is_sensitive_resource == 1 for item in scenario
        )  # the one giveaway


def test_compromised_account_moves_inside_after_the_login(enriched):
    _, events, _ = enriched

    for scenario in by_scenario(events, "compromised_account"):
        types = [item.event.event_type for item in scenario]
        entry = types.index(EventType.LOGIN_SUCCESS)

        assert all(item.features.is_external_ip == 1 for item in scenario[: entry + 1])
        inside = scenario[entry + 1 :]
        assert all(item.features.is_external_ip == 0 for item in inside)
        assert all(item.features.is_new_ip == 1 for item in inside)
        # The follow-up actions are tied to the login from the unseen place.
        assert all(1 <= item.features.minutes_since_unfamiliar_login <= 60 for item in inside)


def test_loud_scenarios_show_their_context(enriched):
    _, events, _ = enriched

    for attack_type in ("anomalous_login", "data_exfiltration", "privilege_escalation"):
        scenarios = by_scenario(events, attack_type)
        assert scenarios
        for scenario in scenarios:
            assert all(item.features.is_external_ip == 1 for item in scenario)
            assert all(item.features.is_new_device == 1 for item in scenario)


def test_the_night_login_anomaly_has_only_the_time_against_it(enriched):
    _, events, _ = enriched
    anomalies = [item for item in events if item.event.scenario_id == "anomaly_night_login"]

    assert anomalies
    for item in anomalies:
        assert item.event.label is Label.ANOMALY
        assert item.features.is_work_time == 0
        assert (item.features.is_new_ip, item.features.is_new_device) == (0, 0)


def test_export_sizes_tell_legitimate_exports_from_theft(enriched):
    dataset, events, _ = enriched
    largest_normal = max(
        item.features.size_bytes for item in events if item.event.label is Label.NORMAL
    )
    attack_exports = [
        item.features.size_bytes
        for item in events
        if item.event.label is Label.ATTACK and item.event.event_type is EventType.DATA_EXPORT
    ]

    assert attack_exports and min(attack_exports) > largest_normal


# --- files and the command line -----------------------------------------------


def test_enrich_file_writes_one_line_per_event(generated, tmp_path):
    dataset, paths = generated
    out = tmp_path / "enriched.jsonl"

    written, report = enrich_file(paths["dataset"], paths["baseline"], out)

    assert written == len(dataset.events) == len(list(raw_lines(out)))
    assert not report.rejected
    lines = [json.loads(line) for line in raw_lines(out)]
    assert set(lines[0]) == {"event", "features"}


def test_enrich_command_reports_what_it_did(generated, tmp_path, capsys):
    _, paths = generated
    out = tmp_path / "enriched.jsonl"

    exit_code = main(
        [
            "enrich",
            "--data",
            str(paths["dataset"]),
            "--baseline",
            str(paths["baseline"]),
            "--out",
            str(out),
        ]
    )

    assert exit_code == 0
    assert out.exists()
    assert "Enriched" in capsys.readouterr().out


def test_enrich_command_explains_a_missing_dataset(tmp_path, capsys):
    exit_code = main(
        ["enrich", "--data", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "out.jsonl")]
    )

    assert exit_code == 2
    assert "generate" in capsys.readouterr().err


def test_profiles_of_every_role_load_from_the_baseline_file(generated):
    _, paths = generated

    baseline = Baseline.load(paths["baseline"])

    roles = {profile.role for profile in baseline.profiles.values()}
    assert roles == {Role.EMPLOYEE, Role.ADMIN, Role.SERVICE_ACCOUNT}
    assert all(profile.known_ips for profile in baseline.profiles.values())
    assert baseline.sensitive_resources
    assert baseline.corporate_networks


def test_round_trip_through_the_domain_model_keeps_generated_events(generated):
    dataset, _ = generated

    assert all(SecurityEvent.from_dict(event.to_dict()) == event for event in dataset.events)
