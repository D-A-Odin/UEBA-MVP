from datetime import UTC, datetime

import pytest

from ueba.domain.events import (
    OBSERVABLE_FIELDS,
    SERVICE_FIELDS,
    EventStatus,
    EventType,
    Label,
    SecurityEvent,
)

# Event from section 4 of the thesis article on synthetic event generation.
THESIS_EXAMPLE = {
    "event_id": "evt_000412",
    "user_id": "user_014",
    "event_type": "data_export",
    "timestamp": "2026-02-08T03:50:00",
    "ip_address": "185.44.11.9",
    "device_id": "unknown_device",
    "action": "export",
    "status": "success",
    "label": "attack",
    "scenario_id": "compromised_account_01",
    "attack_type": "credential_compromise",
    "expected_risk": 0.85,
}

NORMAL_LOGIN = {
    "event_id": "evt_000001",
    "user_id": "user_014",
    "event_type": "login_success",
    "timestamp": "2026-02-08T09:17:00",
    "ip_address": "192.168.1.24",
    "device_id": "dev_014",
    "action": "authentication",
    "status": "success",
}


def test_parses_thesis_example():
    event = SecurityEvent.from_dict(THESIS_EXAMPLE)

    assert event.event_type is EventType.DATA_EXPORT
    assert event.label is Label.ATTACK
    assert event.status is EventStatus.SUCCESS
    assert event.scenario_id == "compromised_account_01"
    assert event.attack_type == "credential_compromise"
    assert event.expected_risk == 0.85


def test_defaults_for_normal_event():
    event = SecurityEvent.from_dict(NORMAL_LOGIN)

    assert event.label is Label.NORMAL
    assert event.scenario_id is None
    assert event.attack_type is None
    assert event.expected_risk is None
    assert event.generated_by == "ueba-generator"
    assert event.resource is None and event.size_bytes is None


def test_round_trip_preserves_wire_format():
    event = SecurityEvent.from_dict(THESIS_EXAMPLE)

    restored = SecurityEvent.from_dict(event.to_dict())

    assert restored == event


def test_timestamp_without_zone_is_read_as_utc():
    event = SecurityEvent.from_dict(NORMAL_LOGIN)

    assert event.timestamp == datetime(2026, 2, 8, 9, 17, tzinfo=UTC)


def test_timestamp_is_converted_to_utc():
    data = {**NORMAL_LOGIN, "timestamp": "2026-02-08T12:17:00+03:00"}

    event = SecurityEvent.from_dict(data)

    assert event.timestamp == datetime(2026, 2, 8, 9, 17, tzinfo=UTC)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("event_type", "bomb_planting"),
        ("status", "ok"),
        ("label", "suspicious"),
        ("ip_address", "192.168.311.24"),
        ("timestamp", "yesterday morning"),
        ("user_id", ""),
        ("device_id", None),
        ("expected_risk", 1.5),
        ("size_bytes", -1),
    ],
)
def test_invalid_field_is_rejected(field, value):
    with pytest.raises(ValueError):
        SecurityEvent.from_dict({**NORMAL_LOGIN, field: value})


def test_attack_event_requires_scenario():
    with pytest.raises(ValueError, match="scenario_id"):
        SecurityEvent.from_dict({**NORMAL_LOGIN, "label": "attack"})


def test_unknown_keys_are_ignored():
    event = SecurityEvent.from_dict({**NORMAL_LOGIN, "source_system": "windows"})

    assert event.event_id == "evt_000001"


def test_observable_projection_excludes_ground_truth():
    event = SecurityEvent.from_dict(THESIS_EXAMPLE)

    observable = event.observable

    assert set(observable) == set(OBSERVABLE_FIELDS)
    assert not set(observable) & set(SERVICE_FIELDS)
    assert set(SERVICE_FIELDS) == {
        "label",
        "scenario_id",
        "attack_type",
        "expected_risk",
        "generated_by",
    }
