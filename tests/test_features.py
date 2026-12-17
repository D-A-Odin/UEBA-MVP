from datetime import UTC, datetime, timedelta

import pytest

from ueba.domain.events import SERVICE_FIELDS, EventStatus, EventType, SecurityEvent
from ueba.pipeline.baseline import Baseline
from ueba.pipeline.features import FEATURE_NAMES, EnrichedEvent, FeatureConfig, FeatureExtractor
from ueba.pipeline.state import UserState

OFFICE = "192.168.1.10"
FRESH_VPN = "10.20.0.99"  # a VPN address the user never had, still corporate
PIVOT = "10.30.0.7"  # a service-network host, corporate but not the user's
EXTERNAL = "185.44.11.9"
SENSITIVE = "finance/payroll"
SHARED = "shared/templates"
KEEP = timedelta(hours=1)  # the longest window the state keeps

EMPLOYEE = {
    "user_id": "user_001",
    "role": "employee",
    "typical_login_hours": [9, 10, 13],
    "known_ips": [OFFICE, "10.20.0.5"],
    "known_devices": ["dev_001"],
    "typical_actions": ["authentication", "read_file"],
    "work_hours": [9, 18],
    "work_days": [0, 1, 2, 3, 4],
}
ADMIN = {
    **EMPLOYEE,
    "user_id": "admin_001",
    "role": "admin",
    "typical_actions": ["authentication", "read_file", "grant_role"],
}
SERVICE = {
    **EMPLOYEE,
    "user_id": "svc_001",
    "role": "service_account",
    "typical_login_hours": [2],
    "known_ips": ["10.30.0.5"],
    "known_devices": ["srv_001"],
    "work_hours": [0, 24],
    "work_days": [0, 1, 2, 3, 4, 5, 6],
}

DEFAULT_ACTIONS = {
    EventType.LOGIN_SUCCESS: "authentication",
    EventType.LOGIN_FAILED: "authentication",
    EventType.FILE_ACCESS: "read_file",
    EventType.DATA_EXPORT: "export",
}


def at(hour: int, minute: int = 0, second: int = 0) -> datetime:
    """Monday 2026-03-02 at the given time."""
    return datetime(2026, 3, 2, hour, minute, second, tzinfo=UTC)


def make_baseline(*users: dict, sensitive: tuple[str, ...] = (SENSITIVE,)) -> Baseline:
    return Baseline.from_dict(
        {
            "networks": {
                "office": ["192.168.1.0/24"],
                "vpn": ["10.20.0.0/24"],
                "services": ["10.30.0.0/24"],
                "external": ["185.44.0.0/16"],
            },
            "sensitive_resources": list(sensitive),
            "users": {user["user_id"]: user for user in users},
        }
    )


def make_event(
    timestamp: datetime,
    event_type: EventType = EventType.LOGIN_SUCCESS,
    **fields,
) -> SecurityEvent:
    """A normal event of the employee from the office desk, unless overridden."""
    return SecurityEvent(
        event_id="evt_1",
        user_id=fields.get("user_id", "user_001"),
        event_type=event_type,
        timestamp=timestamp,
        ip_address=fields.get("ip_address", OFFICE),
        device_id=fields.get("device_id", "dev_001"),
        action=fields.get("action", DEFAULT_ACTIONS.get(event_type, "read_file")),
        status=EventStatus.FAILED if event_type is EventType.LOGIN_FAILED else EventStatus.SUCCESS,
        resource=fields.get("resource", SHARED),
        size_bytes=fields.get("size_bytes"),
    )


def run(baseline: Baseline, *events: SecurityEvent, config: FeatureConfig | None = None):
    """Feed events to a fresh extractor and return the features of each."""
    extractor = FeatureExtractor(baseline, config)
    return [item.features for item in map(extractor.process, events)]


def features_of(baseline: Baseline, event: SecurityEvent):
    """Features of one event seen by a fresh extractor."""
    return FeatureExtractor(baseline).process(event).features


def brute_force(start: datetime, attempts: int, gap: int = 10) -> list[SecurityEvent]:
    outside = dict(ip_address=EXTERNAL, device_id="unknown_device")
    return [
        make_event(start + timedelta(seconds=gap * index), EventType.LOGIN_FAILED, **outside)
        for index in range(attempts)
    ]


def observe(
    state: UserState, moment: datetime, *, failed: bool = False, unfamiliar: bool = False
) -> None:
    state.observe(moment, failed_login=failed, unfamiliar_login=unfamiliar, keep=KEEP)


@pytest.fixture
def baseline() -> Baseline:
    return make_baseline(EMPLOYEE, ADMIN, SERVICE)


# --- baseline -----------------------------------------------------------------


def test_baseline_tells_corporate_addresses_from_outside_ones(baseline):
    assert baseline.is_corporate(OFFICE)
    assert baseline.is_corporate(FRESH_VPN)
    assert baseline.is_corporate(PIVOT)
    assert not baseline.is_corporate(EXTERNAL)


def test_unknown_user_gets_a_placeholder_profile(baseline):
    profile = baseline.profile_for("user_999")

    assert profile.user_id == "user_999"
    assert not profile.known_ips and not profile.known_devices
    assert not profile.typical_actions and not profile.typical_login_hours
    assert baseline.profile_for("user_999") is profile
    assert baseline.unknown_users == ("user_999",)


# --- per-user state -----------------------------------------------------------


def test_counts_cover_the_window_and_exclude_the_current_event():
    state = UserState()
    for minute in (0, 5, 20):
        observe(state, at(10, minute))

    now = at(10, 30)
    assert state.count_before(now, timedelta(minutes=10)) == 0
    assert state.count_before(now, timedelta(minutes=15)) == 1  # 10:20 only
    assert state.count_before(now, timedelta(hours=1)) == 3


def test_window_boundary_is_exclusive():
    state = UserState()
    observe(state, at(10, 0))

    # The window is (at - window, at]: an event exactly a window old is already out.
    assert state.count_before(at(11, 0), timedelta(hours=1)) == 0
    assert state.count_before(at(10, 59, 59), timedelta(hours=1)) == 1


def test_failed_logins_are_counted_separately():
    state = UserState()
    observe(state, at(10, 0), failed=True)
    observe(state, at(10, 1))

    assert state.count_before(at(10, 2), timedelta(minutes=10), kind="failed") == 1
    assert state.count_before(at(10, 2), timedelta(minutes=10)) == 2


def test_sensitive_accesses_are_counted_in_their_own_window():
    state = UserState()
    keep = timedelta(hours=1)
    state.observe(at(10, 0), failed_login=False, unfamiliar_login=False, keep=keep, sensitive=True)
    state.observe(at(10, 1), failed_login=False, unfamiliar_login=False, keep=keep)
    state.observe(at(10, 40), failed_login=False, unfamiliar_login=False, keep=keep)

    window = timedelta(minutes=30)
    assert state.count_before(at(10, 45), window, kind="sensitive") == 0  # 10:00 is 45 minutes back
    assert state.count_before(at(10, 25), window, kind="sensitive") == 1
    assert state.count_before(at(10, 25), window) == 2  # every event, the sensitive one included


def test_old_events_leave_every_window():
    state = UserState()
    for minute in (0, 10, 20):
        observe(state, at(10, minute), failed=True)

    state.observe(at(10, 30), failed_login=False, unfamiliar_login=False, keep=KEEP, sensitive=True)
    observe(state, at(13, 0))

    assert list(state.recent) == [at(13, 0)]
    assert not state.failed_logins
    assert not state.sensitive_access


def test_a_late_event_does_not_distort_the_counts():
    state = UserState()
    observe(state, at(10, 30))
    observe(state, at(10, 10))  # arrived out of order

    assert list(state.recent) == [at(10, 10), at(10, 30)]  # still sorted
    assert state.count_before(at(10, 20), timedelta(hours=1)) == 1  # only 10:10 is before 10:20


def test_hourly_rate_smooths_over_active_hours():
    state = UserState(rate_alpha=0.3)
    for minute in range(10):
        observe(state, at(9, minute))
    for minute in range(6):
        observe(state, at(10, minute))
    observe(state, at(12, 0))  # closes hour 10; hour 11 had no events and is skipped

    assert state.hourly_rate == pytest.approx(0.7 * 10 + 0.3 * 6)
    assert state.closed_hours == 2


def test_minutes_since_an_unfamiliar_login():
    state = UserState()
    lookback = timedelta(hours=24)

    assert state.minutes_since_unfamiliar_login(at(10, 0), lookback) == -1
    observe(state, at(10, 0), unfamiliar=True)
    assert state.minutes_since_unfamiliar_login(at(10, 5), lookback) == 5
    observe(state, at(10, 3))  # an ordinary login does not erase the suspicious one
    assert state.minutes_since_unfamiliar_login(at(10, 20), lookback) == 20
    assert state.minutes_since_unfamiliar_login(at(10, 0) + timedelta(days=2), lookback) == -1


# --- contextual features ------------------------------------------------------


def test_an_ordinary_morning_login_is_quiet(baseline):
    features = features_of(baseline, make_event(at(9, 5)))

    assert (features.login_hour, features.is_work_time) == (9, 1)
    assert (features.is_new_ip, features.is_new_device) == (0, 0)
    assert (features.is_external_ip, features.is_unusual_login_hour) == (0, 0)
    assert (features.is_rare_action, features.is_sensitive_resource) == (0, 0)
    assert (features.failed_login_count_10m, features.event_frequency_1h) == (0, 0)
    assert features.frequency_ratio == 1.0  # nothing is known about the user's pace yet
    assert (features.privileged_user, features.event_type) == (0, "login_success")
    assert (features.size_bytes, features.minutes_since_unfamiliar_login) == (0, -1)
    assert features.sensitive_access_count_30m == 0


def test_brute_force_builds_up_failed_attempts(baseline):
    events = brute_force(at(3, 0), attempts=4)
    events.append(make_event(at(3, 0, 45), ip_address=EXTERNAL, device_id="unknown_device"))

    features = run(baseline, *events)

    assert [item.failed_login_count_10m for item in features] == [0, 1, 2, 3, 4]
    assert [item.event_frequency_1h for item in features] == [0, 1, 2, 3, 4]
    assert {item.is_work_time for item in features} == {0}  # three o'clock at night
    assert {item.is_external_ip for item in features} == {1}
    assert {item.is_new_device for item in features} == {1}


def test_failed_attempts_expire_with_the_window(baseline):
    events = brute_force(at(10, 0), attempts=3)
    events.append(make_event(at(10, 11)))

    features = run(baseline, *events)

    assert features[-1].failed_login_count_10m == 0
    assert features[-1].event_frequency_1h == 3  # still inside the hour


def test_night_login_from_an_unseen_place_raises_every_context_flag(baseline):
    outside = dict(ip_address=EXTERNAL, device_id="unknown_device")
    features = features_of(baseline, make_event(at(2, 30), **outside))

    assert features.login_hour == 2
    assert (features.is_work_time, features.is_unusual_login_hour) == (0, 1)
    assert (features.is_new_ip, features.is_new_device, features.is_external_ip) == (1, 1, 1)


@pytest.mark.parametrize(("hour", "expected"), [(9, 0), (10, 0), (13, 0), (15, 1), (17, 1)])
def test_login_hour_is_judged_against_the_typical_hours(baseline, hour, expected):
    features = features_of(baseline, make_event(at(hour, 15)))

    assert features.is_work_time == 1  # it is working time...
    assert features.is_unusual_login_hour == expected  # ...but not an hour this user logs in at


def test_the_unusual_hour_flag_applies_to_logins_only(baseline):
    features = features_of(baseline, make_event(at(15), EventType.FILE_ACCESS))

    assert features.is_work_time == 1 and features.is_unusual_login_hour == 0


def test_a_fresh_vpn_address_is_new_but_not_external(baseline):
    features = features_of(baseline, make_event(at(9, 5), ip_address=FRESH_VPN))

    assert (features.is_new_ip, features.is_external_ip) == (1, 0)


def test_a_pivot_host_is_new_to_the_user_but_corporate(baseline):
    features = features_of(baseline, make_event(at(12), EventType.FILE_ACCESS, ip_address=PIVOT))

    assert (features.is_new_ip, features.is_external_ip) == (1, 0)


def test_rare_action_and_privilege_depend_on_the_role(baseline):
    change = dict(action="grant_role", resource="role:admin -> user_001")
    employee = features_of(baseline, make_event(at(12), EventType.PRIVILEGE_CHANGE, **change))
    admin = features_of(
        baseline, make_event(at(12), EventType.PRIVILEGE_CHANGE, user_id="admin_001", **change)
    )

    assert (employee.is_rare_action, employee.privileged_user) == (1, 0)
    assert (admin.is_rare_action, admin.privileged_user) == (0, 1)


def test_sensitive_resources_are_flagged_for_every_event_type(baseline):
    read, export = run(
        baseline,
        make_event(at(12), EventType.FILE_ACCESS, resource=SENSITIVE),
        make_event(at(12, 5), EventType.DATA_EXPORT, resource=SENSITIVE, size_bytes=250_000_000),
    )

    assert (read.is_sensitive_resource, export.is_sensitive_resource) == (1, 1)
    assert (read.size_bytes, export.size_bytes) == (0, 250_000_000)


def test_sensitive_accesses_pile_up_within_half_an_hour(baseline):
    reads = [
        make_event(at(12, minute), EventType.FILE_ACCESS, resource=SENSITIVE)
        for minute in (0, 2, 5)
    ]
    reads.append(make_event(at(12, 28), EventType.FILE_ACCESS, resource=SENSITIVE))
    reads.append(
        make_event(at(12, 34), EventType.FILE_ACCESS, resource=SENSITIVE)
    )  # 12:00 and 12:02 are out

    features = run(baseline, *reads)

    assert [item.sensitive_access_count_30m for item in features] == [0, 1, 2, 3, 2]


def test_service_account_is_at_work_at_night(baseline):
    own = dict(user_id="svc_001", ip_address="10.30.0.5", device_id="srv_001")
    features = features_of(baseline, make_event(at(2, 10), **own))

    assert (features.is_work_time, features.is_unusual_login_hour) == (1, 0)


def test_an_unknown_user_looks_unfamiliar_all_round(baseline):
    features = features_of(baseline, make_event(at(9, 5), user_id="user_999"))

    assert (features.is_new_ip, features.is_new_device) == (1, 1)
    assert (features.is_rare_action, features.is_unusual_login_hour) == (1, 1)
    assert features.is_work_time == 1  # the default office hours apply


# --- behavioural features -----------------------------------------------------


def test_an_export_right_after_an_unfamiliar_login_is_linked_to_it(baseline):
    outside = dict(ip_address=EXTERNAL, device_id="unknown_device")
    login = make_event(at(10, 0), **outside)
    export = make_event(at(10, 5), EventType.DATA_EXPORT, size_bytes=1_000)
    later = make_event(at(10, 20), EventType.DATA_EXPORT, size_bytes=1_000)

    features = run(baseline, login, export, later)

    assert [item.minutes_since_unfamiliar_login for item in features] == [-1, 5, 20]


def test_an_ordinary_login_starts_no_suspicious_sequence(baseline):
    login = make_event(at(10, 0))
    export = make_event(at(10, 5), EventType.DATA_EXPORT, size_bytes=1_000)

    assert run(baseline, login, export)[-1].minutes_since_unfamiliar_login == -1


def test_a_failed_login_from_a_new_place_starts_no_sequence(baseline):
    """Only a successful login from an unseen place opens a suspicious session."""
    events = brute_force(at(10), attempts=3)
    events.append(make_event(at(10, 1), EventType.FILE_ACCESS))

    assert run(baseline, *events)[-1].minutes_since_unfamiliar_login == -1


def test_frequency_ratio_turns_on_after_the_warm_up_hours(baseline):
    extractor = FeatureExtractor(baseline)
    ratios = [
        extractor.process(
            make_event(at(hour, minute), EventType.FILE_ACCESS)
        ).features.frequency_ratio
        for hour in (9, 10, 11, 12)  # eight events in every hour
        for minute in range(8)
    ]
    # An hour closes only when an event of the next hour arrives, so three closed
    # hours are there from the second event of the fourth hour on.
    assert set(ratios[:25]) == {1.0}
    # In the fourth hour seven of the previous hour's events are still in the window.
    assert all(ratio == pytest.approx(8 / 9) for ratio in ratios[25:])

    calm = extractor.process(make_event(at(13, 30), EventType.FILE_ACCESS)).features
    burst = [
        extractor.process(make_event(at(13, 59, second), EventType.FILE_ACCESS)).features
        for second in range(24)
    ]
    assert calm.event_frequency_1h == 0 and calm.frequency_ratio == pytest.approx(1 / 9)
    assert burst[-1].event_frequency_1h == 24  # the calm event and 23 before it
    assert burst[-1].frequency_ratio == pytest.approx(25 / 9)


def test_windows_are_configurable(baseline):
    config = FeatureConfig(failed_login_window=timedelta(minutes=1))
    events = brute_force(at(10, 0), attempts=3, gap=30)  # at 0 s, 30 s and 60 s

    features = run(baseline, *events, config=config)

    assert [item.failed_login_count_10m for item in features] == [0, 1, 1]


# --- ground truth cannot leak into features -----------------------------------


def test_ground_truth_fields_never_reach_the_features(baseline):
    observable = {
        "event_id": "evt_1",
        "user_id": "user_001",
        "event_type": "login_success",
        "timestamp": "2026-03-02T09:05:00",
        "ip_address": EXTERNAL,
        "device_id": "unknown_device",
        "action": "authentication",
        "status": "success",
    }
    quiet = SecurityEvent.from_dict(observable)
    loud = SecurityEvent.from_dict(
        {
            **observable,
            "label": "attack",
            "scenario_id": "brute_force_001",
            "attack_type": "brute_force",
            "expected_risk": 0.9,
        }
    )

    assert features_of(baseline, quiet) == features_of(baseline, loud)


def test_unknown_input_keys_change_nothing(baseline):
    plain = make_event(at(9, 5))
    extra = SecurityEvent.from_dict({**plain.to_dict(), "source_system": "windows"})

    assert features_of(baseline, plain) == features_of(baseline, extra)


def test_an_event_of_the_wrong_shape_is_refused_at_construction():
    with pytest.raises(ValueError, match="'event_type' must be an instance of EventType"):
        make_event(at(9, 5), event_type="login_success")  # type: ignore[arg-type]


def test_feature_names_stay_clear_of_the_service_fields():
    assert not set(FEATURE_NAMES) & set(SERVICE_FIELDS)


def test_feature_set_covers_the_thesis():
    thesis = {
        "login_hour",
        "is_work_time",
        "failed_login_count_10m",
        "is_new_ip",
        "is_new_device",
        "event_frequency_1h",
        "privileged_user",
        "event_type",
    }

    assert thesis <= set(FEATURE_NAMES)
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_enriched_event_serialises_event_and_features(baseline):
    event = make_event(at(9, 5))
    features = features_of(baseline, event)

    payload = EnrichedEvent(event, features).to_dict()

    assert set(payload) == {"event", "features"}
    assert payload["event"] == event.to_dict()
    assert tuple(payload["features"]) == FEATURE_NAMES
