"""Normal behaviour: what users do when nobody is attacking them."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from random import Random

from .config import BehaviourConfig, NetworksConfig, PeriodConfig
from .drift import UserDrift
from .events import EventDraft, UserEvents
from .org import User, random_host

SATURDAY = 5
WEEKEND_START = (10, 15)  # hour of a short weekend session
GRANTABLE_ROLES = ("operator", "auditor", "backup_operator")


def normal_events(
    user: User,
    config: BehaviourConfig,
    period: PeriodConfig,
    networks: NetworksConfig,
    rng: Random,
    drift: UserDrift | None = None,
) -> list[EventDraft]:
    """Everything one user does over the whole period."""
    if user.is_service_account:
        return _service_batches(user, config, period, rng)
    return _human_sessions(user, config, period, networks, rng, drift)


def _at(day: date, hour: int, minutes: int = 0) -> datetime:
    return datetime.combine(day, dtime(), tzinfo=UTC) + timedelta(hours=hour, minutes=minutes)


def _gap(rng: Random, events_per_hour: float) -> int:
    """Seconds until the next action: exponential, so the count per hour is Poisson."""
    return max(1, round(rng.expovariate(events_per_hour / 3600)))


def _shifted(user: User, hours: int) -> tuple[int, int, int]:
    """Working hours and the re-login hour moved ``hours`` later.

    The day still ends before midnight.
    """
    start, end = user.profile.work_hours
    start, end = min(start + hours, 21), min(end + hours, 23)
    return start, end, min(user.relogin_hour + hours, end - 1)


def _human_sessions(
    user: User,
    config: BehaviourConfig,
    period: PeriodConfig,
    networks: NetworksConfig,
    rng: Random,
    drift: UserDrift | None = None,
) -> list[EventDraft]:
    events = UserEvents(user.user_id)
    drafts: list[EventDraft] = []
    for day in period.dates:
        changed = drift is not None and day >= drift.day
        if changed and drift.shift_hours:
            start_hour, end_hour, relogin_hour = _shifted(user, drift.shift_hours)
        else:
            start_hour, end_hour = user.profile.work_hours
            relogin_hour = user.relogin_hour
        # From the day of the move, office sessions come from the new address only;
        # VPN sessions are what they were. The profile never hears of either change.
        office = (drift.new_office_ip,) if changed and drift.new_office_ip else user.office_ips
        weekday = day.weekday()
        if weekday >= SATURDAY and rng.random() >= config.weekend_work_rate:
            continue
        if weekday < SATURDAY:
            opens = _at(day, start_hour, rng.randint(0, 59))
            closes = _at(day, end_hour, rng.randint(-15, 30))
            if rng.random() < config.overtime_rate:
                closes += timedelta(hours=rng.randint(1, 3))
        else:  # a short weekend session in the middle of the day
            opens = _at(day, rng.randint(*WEEKEND_START), rng.randint(0, 59))
            closes = opens + timedelta(hours=rng.randint(1, 3))
        ip_address, device_id = _session_source(user, config, networks, rng, office)
        drafts += _login(events, ip_address, device_id, opens, config, rng)
        if weekday < SATURDAY and rng.random() < config.relogin_rate:
            lunch = _at(day, relogin_hour, rng.randint(0, 59))
            drafts += _login(events, ip_address, device_id, lunch, config, rng)
        clock = opens + timedelta(seconds=rng.randint(60, 900))
        while True:
            clock += timedelta(seconds=_gap(rng, user.events_per_hour))
            if clock >= closes:
                break
            drafts.append(_action(events, user, ip_address, device_id, clock, config, rng))
    return drafts


def _session_source(
    user: User,
    config: BehaviourConfig,
    networks: NetworksConfig,
    rng: Random,
    office: tuple[str, ...] | None = None,
) -> tuple[str, str]:
    """Where the user connects from for the whole session: office or VPN, one of their devices.

    The VPN gateway sometimes hands out an address the user never had before. It
    is still a corporate address, but the user's profile does not list it: a
    realistic source of "new address" events in perfectly normal traffic.
    """
    if rng.random() < config.office_login_share:
        ip_address = rng.choice(user.office_ips if office is None else office)
    elif user.vpn_ip is None or rng.random() < config.vpn_churn_share:
        ip_address = random_host(rng.choice(networks.vpn), rng)
    else:
        ip_address = user.vpn_ip
    return ip_address, rng.choice(user.profile.known_devices)


def _login(
    events: UserEvents,
    ip_address: str,
    device_id: str,
    at: datetime,
    config: BehaviourConfig,
    rng: Random,
) -> list[EventDraft]:
    """A login, occasionally preceded by a typo or two."""
    drafts: list[EventDraft] = []
    if rng.random() < config.typo_failure_rate:
        for _ in range(rng.randint(1, 2)):
            drafts.append(events.login_failed(at, ip_address, device_id))
            at += timedelta(seconds=rng.randint(5, 20))
    drafts.append(events.login_success(at, ip_address, device_id))
    return drafts


def _action(
    events: UserEvents,
    user: User,
    ip_address: str,
    device_id: str,
    at: datetime,
    config: BehaviourConfig,
    rng: Random,
) -> EventDraft:
    if user.profile.is_privileged and rng.random() < config.admin_duty_rate:
        action = rng.choice(("grant_role", "revoke_role"))
        role = rng.choice(GRANTABLE_ROLES)
        return events.privilege_change(at, ip_address, device_id, action, f"role:{role}")
    if user.can_export and rng.random() < config.export_share:
        return events.data_export(
            at, ip_address, device_id, rng.choice(user.resources), rng.randint(*config.export_bytes)
        )
    if user.can_write and rng.random() < config.write_share:
        return events.file_access(
            at, ip_address, device_id, "write_file", rng.choice(user.resources)
        )
    return events.file_access(at, ip_address, device_id, "read_file", rng.choice(user.resources))


def _service_batches(
    user: User, config: BehaviourConfig, period: PeriodConfig, rng: Random
) -> list[EventDraft]:
    """A service account wakes up once a night, well outside human working hours."""
    events = UserEvents(user.user_id)
    ip_address, device_id = user.profile.known_ips[0], user.profile.known_devices[0]
    batch_hour = user.profile.typical_login_hours[0]
    drafts: list[EventDraft] = []
    for day in period.dates:
        clock = _at(day, batch_hour, rng.randint(0, 30))
        drafts.append(events.login_success(clock, ip_address, device_id))
        for _ in range(rng.randint(*config.service_events_per_batch)):
            clock += timedelta(seconds=rng.randint(30, 600))
            action = rng.choice(("read_file", "write_file"))
            drafts.append(
                events.file_access(clock, ip_address, device_id, action, rng.choice(user.resources))
            )
    return drafts
