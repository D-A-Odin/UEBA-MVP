from datetime import UTC, datetime

import pytest

from ueba.domain.profile import RiskSensitivity, Role, UserProfile

# Profile from section 5 of the thesis article on synthetic event generation.
THESIS_EXAMPLE = {
    "user_id": "user_014",
    "role": "employee",
    "typical_login_hours": [8, 9, 10, 17],
    "known_ips": ["192.168.1.24", "192.168.1.25"],
    "known_devices": ["dev_014"],
    "typical_actions": ["login", "read_file", "send_email"],
    "risk_sensitivity": "medium",
}


def at(hour: int, weekday: int = 0) -> datetime:
    """Monday 2026-02-02 plus `weekday` days, at the given hour."""
    return datetime(2026, 2, 2 + weekday, hour, 0, tzinfo=UTC)


def test_parses_thesis_example():
    profile = UserProfile.from_dict(THESIS_EXAMPLE)

    assert profile.role is Role.EMPLOYEE
    assert profile.risk_sensitivity is RiskSensitivity.MEDIUM
    assert profile.known_ips == ("192.168.1.24", "192.168.1.25")
    assert profile.work_hours == (9, 18)  # default schedule
    assert profile.is_privileged is False


def test_round_trip():
    profile = UserProfile.from_dict(THESIS_EXAMPLE)

    assert UserProfile.from_dict(profile.to_dict()) == profile


def test_round_trip_keeps_json_types():
    data = UserProfile.from_dict(THESIS_EXAMPLE).to_dict()

    assert data["typical_login_hours"] == [8, 9, 10, 17]
    assert data["role"] == "employee"


@pytest.mark.parametrize(
    ("ts", "expected"),
    [
        (at(9), True),
        (at(13), True),
        (at(17, weekday=4), True),  # Friday
        (at(8), False),  # before start
        (at(18), False),  # end is exclusive
        (at(12, weekday=5), False),  # Saturday
        (at(3), False),
    ],
)
def test_is_work_time(ts, expected):
    profile = UserProfile.from_dict(THESIS_EXAMPLE)

    assert profile.is_work_time(ts) is expected


def test_service_account_can_work_round_the_clock():
    profile = UserProfile.from_dict(
        {
            **THESIS_EXAMPLE,
            "role": "service_account",
            "work_hours": [0, 24],
            "work_days": [0, 1, 2, 3, 4, 5, 6],
        }
    )

    assert profile.is_work_time(at(3, weekday=6)) is True


def test_baseline_lookups():
    profile = UserProfile.from_dict(THESIS_EXAMPLE)

    assert profile.is_known_ip("192.168.1.24") is True
    assert profile.is_known_ip("185.44.11.9") is False
    assert profile.is_known_device("dev_014") is True
    assert profile.is_known_device("unknown_device") is False
    assert profile.is_typical_action("read_file") is True
    assert profile.is_typical_action("export") is False


def test_admin_is_privileged():
    profile = UserProfile.from_dict({**THESIS_EXAMPLE, "role": "admin"})

    assert profile.is_privileged is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("role", "intern"),
        ("risk_sensitivity", "extreme"),
        ("typical_login_hours", [8, 24]),
        ("work_hours", [18, 9]),
        ("work_hours", [9, 25]),
        ("work_days", [7]),
        ("known_ips", ["not-an-ip"]),
    ],
)
def test_invalid_profile_is_rejected(field, value):
    with pytest.raises(ValueError):
        UserProfile.from_dict({**THESIS_EXAMPLE, field: value})
