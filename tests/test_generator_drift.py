"""Concept drift in the generator: the organisation changes under a stale baseline."""

import ipaddress
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
import yaml

from ueba.domain.events import EventType, Label
from ueba.domain.profile import UserProfile
from ueba.generator.config import DriftConfig, GeneratorConfig
from ueba.generator.timeline import Dataset, build_dataset, format_summary, summarize

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "generator.yaml"
NEW_OFFICE = "10.99.0.0/24"
DRIFT = DriftConfig(
    day=8, moved_share=0.3, new_office=(NEW_OFFICE,), shifted_share=0.2, shift_hours=4
)
LATEST_START = 21  # the shifted working day still ends before midnight


def generator(drift: DriftConfig = DRIFT) -> GeneratorConfig:
    return replace(GeneratorConfig.load(CONFIG_PATH), drift=drift)


def day_of(event, start) -> int:
    """The day of the period the event falls on, counted from 1."""
    return (event.timestamp.date() - start).days + 1


def in_new_office(event) -> bool:
    return ipaddress.ip_address(event.ip_address) in ipaddress.ip_network(NEW_OFFICE)


def profile(dataset: Dataset, user_id: str) -> UserProfile:
    return UserProfile.from_dict(dataset.baseline["users"][user_id])


@pytest.fixture(scope="module")
def drifted() -> tuple[GeneratorConfig, Dataset]:
    config = generator()
    return config, build_dataset(config, seed=42)


# --- the drift as generated ------------------------------------------------------


def test_without_a_drift_nothing_is_drawn():
    plain = GeneratorConfig.load(CONFIG_PATH)
    assert plain.drift == DriftConfig()

    dataset = build_dataset(plain, seed=42)

    assert dataset.drift is None
    assert summarize(dataset)["drift"] is None


def test_nobody_works_from_the_new_office_before_the_drift_day(drifted):
    config, dataset = drifted
    start = config.period.start
    before = [
        event
        for event in dataset.events
        if day_of(event, start) < DRIFT.day and in_new_office(event)
    ]
    after = [
        event
        for event in dataset.events
        if day_of(event, start) >= DRIFT.day and in_new_office(event)
    ]

    assert before == []
    assert after  # and only the people who moved
    assert {event.user_id for event in after} == set(dataset.drift["moved_users"])


def test_a_moved_user_works_from_one_new_address_the_profile_never_heard_of(drifted):
    _, dataset = drifted
    moved = dataset.drift["moved_users"]
    assert moved
    for user_id in moved:
        own = [
            event
            for event in dataset.events
            if event.user_id == user_id and event.label is Label.NORMAL
        ]
        new = [event for event in own if in_new_office(event)]
        old = [event for event in own if not in_new_office(event)]

        assert new  # the new address is used, and it is one address
        assert {event.ip_address for event in new} == {new[0].ip_address}
        assert new[0].ip_address not in profile(dataset, user_id).known_ips  # the profile is stale
        # VPN sessions and the days before still come from where the person always
        # came from: the addresses the profile knows, or a VPN address of the day
        # (a share of VPN sessions gets an address the person never had before)
        vpn = GeneratorConfig.load(CONFIG_PATH).organisation.networks.vpn
        assert old
        for event in old:
            address = ipaddress.ip_address(event.ip_address)
            known = event.ip_address in profile(dataset, user_id).known_ips
            assert known or any(address in ipaddress.ip_network(cidr) for cidr in vpn)


def test_a_shifted_user_starts_later_on_workdays_from_the_drift_day(drifted):
    config, dataset = drifted
    start = config.period.start
    shifted = dataset.drift["shifted_users"]
    assert shifted
    for user_id in shifted:
        start_hour, _ = profile(dataset, user_id).work_hours
        first_login: dict[int, int] = {}
        for event in dataset.events:
            ordinary_login = (
                event.event_type is EventType.LOGIN_SUCCESS and event.label is Label.NORMAL
            )
            if event.user_id == user_id and ordinary_login and event.timestamp.weekday() < 5:
                day = day_of(event, start)
                first_login[day] = min(first_login.get(day, 24), event.timestamp.hour)

        assert first_login  # the person works
        for day, hour in first_login.items():
            expected = (
                start_hour if day < DRIFT.day else min(start_hour + DRIFT.shift_hours, LATEST_START)
            )
            assert hour == expected


@pytest.mark.parametrize(("external", "in_inventory"), [(False, True), (True, False)])
def test_the_inventory_knows_the_new_range_unless_nobody_told_it(external, in_inventory):
    config = generator(replace(DRIFT, external=external))

    dataset = build_dataset(config, seed=42)

    assert (NEW_OFFICE in dataset.baseline["networks"]["office"]) is in_inventory
    assert set(config.organisation.networks.office) <= set(dataset.baseline["networks"]["office"])


def test_a_pure_change_of_hours_leaves_the_networks_alone():
    config = generator(DriftConfig(day=8, shifted_share=0.3, shift_hours=3))

    dataset = build_dataset(config, seed=42)

    assert dataset.baseline["networks"]["office"] == list(config.organisation.networks.office)
    assert dataset.drift["moved_users"] == []
    assert dataset.drift["shifted_users"]


def test_the_summary_names_the_day_and_who_changed(drifted):
    config, dataset = drifted
    drift = dataset.drift

    assert drift["day"] == (config.period.start + timedelta(days=DRIFT.day - 1)).isoformat()
    for name in ("moved_users", "shifted_users"):
        assert drift[name] == sorted(set(drift[name]))
        assert len(drift[name]) >= 2  # a third or a fifth of some twenty-five people
    line = format_summary(summarize(dataset)).splitlines()[-1]
    moved, shifted = len(drift["moved_users"]), len(drift["shifted_users"])
    assert line == f"Drift from {drift['day']}: {moved} users move, {shifted} change hours"


def test_the_same_seed_gives_the_same_drift():
    first, second = build_dataset(generator(), seed=7), build_dataset(generator(), seed=7)
    assert first.events == second.events
    assert first.drift == second.drift

    assert build_dataset(generator(), seed=8).drift != first.drift


# --- what cannot be a drift -------------------------------------------------------


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"day": 8}, "drift needs moved_share or shifted_share"),
        ({"day": 8, "moved_share": 0.3}, "drift.new_office must name the range"),
        (
            {"day": 8, "moved_share": 1.5, "new_office": (NEW_OFFICE,)},
            "drift.moved_share must be in",
        ),
        ({"day": 8, "moved_share": 0.3, "new_office": ("10.99.0.0/33",)}, "does not appear to be"),
        ({"day": 8, "shifted_share": 0.2, "shift_hours": 13}, "drift.shift_hours must be in"),
        ({"day": -1, "shifted_share": 0.2, "shift_hours": 2}, "drift.day must be non-negative"),
    ],
)
def test_a_drift_that_makes_no_sense_is_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        generator(DriftConfig(**settings))


def test_a_drift_on_the_last_day_leaves_no_time_to_see_it():
    with pytest.raises(ValueError, match="must leave time after it"):
        build_dataset(generator(replace(DRIFT, day=14)), seed=42)


def test_an_unknown_key_in_the_drift_section_is_rejected():
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    data["drift"] = {"day": 8, "moved_share": 0.3, "new_office": [NEW_OFFICE], "typo": 1}

    with pytest.raises(ValueError, match="unknown keys"):
        GeneratorConfig.from_dict(data)
