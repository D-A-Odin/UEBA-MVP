"""Anomalies and attack scenarios injected into normal traffic.

An anomaly (``label = anomaly``) is a single unusual but benign event. An attack
(``label = attack``) is a short sequence of events sharing a ``scenario_id``.
Every such event carries ``expected_risk``: the risk level the detector is
expected to assign, growing along a scenario as evidence accumulates.

Scenarios differ in how much the context gives away. Some are loud: an outside
address, an unseen device, the middle of the night. The insider and the pivot
after a compromised account are quiet: a known address, a known device, working
hours. A detector that only reads the context cannot catch those.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from datetime import time as dtime
from math import exp, sqrt
from random import Random
from typing import NamedTuple

from ueba.domain.events import Label
from ueba.domain.profile import Role

from .config import AnomaliesConfig, AttacksConfig, PeriodConfig
from .events import EventDraft, UserEvents, marked
from .org import Organisation, User

# Hours of the day; the upper bound is exclusive and may run past midnight.
NIGHT = (22, 30)
DAY = (9, 18)
LATE_NIGHT = (0, 5)

SCENARIO_MARGIN = timedelta(hours=1)  # kept free around every placed scenario
READ_GAP = (10, 120)  # seconds between two reads
EXPORT_GAP = (30, 300)  # seconds between two exports

FIRST_ATTEMPT_RISK = 0.2
LAST_ATTEMPT_RISK = 0.8

ANOMALY_RISK = {"night_login": 0.5, "new_ip": 0.5, "new_device": 0.45, "unusual_action": 0.4}
SMALL_EXPORT_BYTES = 5_000_000

Schedule = dict[str, list[tuple[datetime, datetime]]]


class Scenario(NamedTuple):
    id: str
    attack_type: str


@dataclass(frozen=True, slots=True)
class Source:
    """Where a sequence of actions comes from: an address and a device."""

    ip_address: str
    device_id: str


def _is_free(schedule: Schedule, user_id: str, start: datetime, end: datetime) -> bool:
    return all(
        end + SCENARIO_MARGIN <= placed or start - SCENARIO_MARGIN >= placed_end
        for placed, placed_end in schedule.get(user_id, ())
    )


def _random_time(
    period: PeriodConfig, rng: Random, hours: tuple[int, int], *, workdays_only: bool = False
) -> datetime:
    days = [day for day in period.dates if day.weekday() < 5] if workdays_only else period.dates
    day = days[rng.randint(0, len(days) - 1)]
    start = datetime.combine(day, dtime(), tzinfo=UTC) + timedelta(
        hours=rng.randint(hours[0], hours[1] - 1),
        minutes=rng.randint(0, 59),
        seconds=rng.randint(0, 59),
    )
    if start >= period.end:  # a late start would run past the period
        start -= timedelta(days=1)
    return start


def _place(
    schedule: Schedule,
    candidates: list[User],
    period: PeriodConfig,
    rng: Random,
    hours_for: Callable[[User], tuple[int, int]],
    *,
    workdays_only: bool = False,
) -> tuple[User, datetime]:
    """Pick a victim and a start moment so that scenarios on one user stay apart."""
    for _ in range(500):
        user = rng.choice(candidates)
        start = _random_time(period, rng, hours_for(user), workdays_only=workdays_only)
        if _is_free(schedule, user.user_id, start, start + SCENARIO_MARGIN):
            return user, start
    raise RuntimeError(
        "cannot place a scenario without touching another one: "
        "make the period longer or reduce the counts"
    )


def _intruder(org: Organisation, rng: Random) -> Source:
    """Outside the corporate networks, on a device nobody has seen."""
    device = rng.choice(("unknown_device", f"dev_unregistered_{rng.randint(100, 999)}"))
    return Source(org.random_external_ip(rng), device)


def _pivot(org: Organisation, rng: Random) -> Source:
    """Inside the corporate networks, but a host the victim never used."""
    return Source(org.random_internal_ip(rng), "unknown_device")


def _attack(draft: EventDraft, scenario: Scenario, risk: float) -> EventDraft:
    return marked(
        draft,
        label=Label.ATTACK,
        scenario_id=scenario.id,
        attack_type=scenario.attack_type,
        expected_risk=round(risk, 4),
    )


def _ramp(risk_from: float, risk_to: float, index: int, count: int) -> float:
    """Risk of item `index` of `count`: linear from `risk_from` to `risk_to`."""
    return risk_from + (risk_to - risk_from) * index / max(count - 1, 1)


def generate_anomalies(
    config: AnomaliesConfig,
    org: Organisation,
    humans: list[User],
    period: PeriodConfig,
    rng: Random,
    schedule: Schedule,
) -> list[EventDraft]:
    """A Poisson number of single unusual events, each of a random kind."""
    if not config.kinds or config.per_day <= 0:
        return []
    drafts: list[EventDraft] = []
    for _ in range(_poisson(rng, config.per_day * period.days)):
        drafts += _anomaly(rng.choice(config.kinds), org, humans, period, rng, schedule)
    return drafts


def _poisson(rng: Random, mean: float) -> int:
    """A Poisson draw: Knuth's method for small means, a Gaussian approximation above 30."""
    if mean <= 30:
        limit, product, count = exp(-mean), 1.0, 0
        while product > limit:
            product *= rng.random()
            count += 1
        return count - 1
    return max(0, round(rng.gauss(mean, sqrt(mean))))


def _anomaly(
    kind: str,
    org: Organisation,
    humans: list[User],
    period: PeriodConfig,
    rng: Random,
    schedule: Schedule,
) -> list[EventDraft]:
    for _ in range(100):
        user = rng.choice(humans)
        if kind == "unusual_action" and user.can_export:
            continue
        start = _random_time(period, rng, LATE_NIGHT if kind == "night_login" else DAY)
        if _is_free(schedule, user.user_id, start, start + SCENARIO_MARGIN):
            break
    else:
        return []
    schedule.setdefault(user.user_id, []).append((start, start + SCENARIO_MARGIN))

    events = UserEvents(user.user_id)
    office_ip, device_id = user.office_ips[0], user.profile.known_devices[0]
    risk = ANOMALY_RISK[kind]
    drafts: list[tuple[EventDraft, float]] = []
    if kind == "night_login":
        drafts = [(events.login_success(start, user.vpn_ip or office_ip, device_id), risk)]
    elif kind == "new_ip":  # a login from somewhere unknown, like a business trip
        ip_address = org.random_external_ip(rng)
        drafts = [(events.login_success(start, ip_address, device_id), risk)]
        if rng.random() < 0.5:
            later = start + timedelta(seconds=rng.randint(30, 600))
            resource = rng.choice(user.resources)
            drafts.append(
                (
                    events.file_access(later, ip_address, device_id, "read_file", resource),
                    risk - 0.1,
                )
            )
    elif kind == "new_device":
        drafts = [(events.login_success(start, office_ip, "unknown_device"), risk)]
    else:  # unusual_action: an export by someone who never exports
        drafts = [
            (
                events.data_export(
                    start, office_ip, device_id, rng.choice(user.resources), SMALL_EXPORT_BYTES
                ),
                risk,
            )
        ]
    return [
        marked(draft, label=Label.ANOMALY, scenario_id=f"anomaly_{kind}", expected_risk=item_risk)
        for draft, item_risk in drafts
    ]


def generate_attacks(
    config: AttacksConfig,
    org: Organisation,
    humans: list[User],
    period: PeriodConfig,
    rng: Random,
    schedule: Schedule,
) -> list[EventDraft]:
    """Place the configured number of scenarios of every attack type."""
    drafts: list[EventDraft] = []
    for attack_type, count in config.counts.items():
        victims = _victims(attack_type, humans)
        for instance in range(1, count + 1):
            user, start = _place(
                schedule,
                victims,
                period,
                rng,
                _hours_for(attack_type, config, rng),
                workdays_only=attack_type == "insider_exfiltration",
            )
            schedule.setdefault(user.user_id, []).append((start, start + SCENARIO_MARGIN))
            scenario = Scenario(f"{attack_type}_{instance:03d}", attack_type)
            drafts += _SCENARIOS[attack_type](scenario, org, user, start, config, rng)
    return drafts


def _victims(attack_type: str, humans: list[User]) -> list[User]:
    """Who an attack of this type makes sense for.

    An insider reads data that admins touch legitimately every day, so only
    ordinary employees can play an insider.
    """
    if attack_type == "insider_exfiltration":
        employees = [user for user in humans if user.profile.role is not Role.ADMIN]
        return employees or humans
    return humans


def _hours_for(
    attack_type: str, config: AttacksConfig, rng: Random
) -> Callable[[User], tuple[int, int]]:
    """The hours of the day in which an attack of this type may start, for a given victim."""
    if attack_type == "anomalous_login":
        return lambda victim: LATE_NIGHT
    if attack_type == "insider_exfiltration":
        # Under cover of the victim's own working day, with room for the whole scenario.
        return lambda victim: (
            victim.profile.work_hours[0] + 1,
            victim.profile.work_hours[1] - 1,
        )
    hours = NIGHT if rng.random() < getattr(config, attack_type).night_share else DAY
    return lambda victim: hours


def _guess_password(
    events: UserEvents,
    source: Source,
    clock: datetime,
    attempts: int,
    gap: tuple[int, int],
    scenario: Scenario,
    rng: Random,
) -> tuple[list[EventDraft], datetime]:
    """Failed logins from one source; the risk grows with every attempt."""
    drafts: list[EventDraft] = []
    for attempt in range(attempts):
        failed = events.login_failed(clock, source.ip_address, source.device_id)
        risk = _ramp(FIRST_ATTEMPT_RISK, LAST_ATTEMPT_RISK, attempt, attempts)
        drafts.append(_attack(failed, scenario, risk))
        clock += timedelta(seconds=rng.randint(*gap))
    return drafts, clock


def _sensitive_reads(
    events: UserEvents,
    source: Source,
    clock: datetime,
    scenario: Scenario,
    sensitive: tuple[str, ...],
    count: int,
    risk_from: float,
    risk_to: float,
    rng: Random,
) -> tuple[list[EventDraft], datetime]:
    """A run of reads of resources that only admins touch in normal operation."""
    drafts: list[EventDraft] = []
    for index in range(count):
        clock += timedelta(seconds=rng.randint(*READ_GAP))
        read = events.file_access(
            clock, source.ip_address, source.device_id, "read_file", rng.choice(sensitive)
        )
        drafts.append(_attack(read, scenario, _ramp(risk_from, risk_to, index, count)))
    return drafts, clock


def _exports(
    events: UserEvents,
    source: Source,
    clock: datetime,
    scenario: Scenario,
    sensitive: tuple[str, ...],
    count: int,
    size_range: tuple[int, int],
    risk: float,
    rng: Random,
) -> list[EventDraft]:
    """A run of large exports of sensitive data."""
    drafts: list[EventDraft] = []
    for _ in range(count):
        clock += timedelta(seconds=rng.randint(*EXPORT_GAP))
        size = rng.randint(*size_range)
        export = events.data_export(
            clock, source.ip_address, source.device_id, rng.choice(sensitive), size
        )
        drafts.append(_attack(export, scenario, risk))
    return drafts


def _brute_force(
    scenario: Scenario,
    org: Organisation,
    user: User,
    start: datetime,
    config: AttacksConfig,
    rng: Random,
) -> list[EventDraft]:
    section = config.brute_force
    events, intruder = UserEvents(user.user_id), _intruder(org, rng)
    drafts, clock = _guess_password(
        events, intruder, start, rng.randint(*section.attempts), section.gap_seconds, scenario, rng
    )
    if rng.random() < section.success_rate:
        success = events.login_success(clock, intruder.ip_address, intruder.device_id)
        drafts.append(_attack(success, scenario, 0.85))
    return drafts


def _anomalous_login(
    scenario: Scenario,
    org: Organisation,
    user: User,
    start: datetime,
    config: AttacksConfig,
    rng: Random,
) -> list[EventDraft]:
    """A stolen password used at night from an unfamiliar place: a login, maybe one file."""
    events, intruder = UserEvents(user.user_id), _intruder(org, rng)
    login = events.login_success(start, intruder.ip_address, intruder.device_id)
    drafts = [_attack(login, scenario, 0.8)]
    if rng.random() < config.anomalous_login.read_rate:
        clock = start + timedelta(seconds=rng.randint(30, 600))
        read = events.file_access(
            clock, intruder.ip_address, intruder.device_id, "read_file", rng.choice(user.resources)
        )
        drafts.append(_attack(read, scenario, 0.75))
    return drafts


def _data_exfiltration(
    scenario: Scenario,
    org: Organisation,
    user: User,
    start: datetime,
    config: AttacksConfig,
    rng: Random,
) -> list[EventDraft]:
    """Loud from the first event: an outside address, an unseen device, files going out."""
    section = config.data_exfiltration
    events, intruder = UserEvents(user.user_id), _intruder(org, rng)
    login = events.login_success(start, intruder.ip_address, intruder.device_id)
    drafts = [_attack(login, scenario, 0.7)]
    reads, clock = _sensitive_reads(
        events,
        intruder,
        start,
        scenario,
        org.sensitive_resources,
        rng.randint(*section.reads),
        0.6,
        0.75,
        rng,
    )
    drafts += reads
    drafts += _exports(
        events,
        intruder,
        clock,
        scenario,
        org.sensitive_resources,
        rng.randint(*section.exports),
        section.export_bytes,
        0.9,
        rng,
    )
    return drafts


def _privilege_escalation(
    scenario: Scenario,
    org: Organisation,
    user: User,
    start: datetime,
    config: AttacksConfig,
    rng: Random,
) -> list[EventDraft]:
    """The account grants itself admin rights and reads what only admins may read."""
    section = config.privilege_escalation
    events, intruder = UserEvents(user.user_id), _intruder(org, rng)
    login = events.login_success(start, intruder.ip_address, intruder.device_id)
    drafts = [_attack(login, scenario, 0.6)]
    clock = start + timedelta(seconds=rng.randint(60, 600))
    change = events.privilege_change(
        clock,
        intruder.ip_address,
        intruder.device_id,
        "grant_role",
        f"role:admin -> {user.user_id}",
    )
    drafts.append(_attack(change, scenario, 0.9))
    reads, _ = _sensitive_reads(
        events,
        intruder,
        clock,
        scenario,
        org.sensitive_resources,
        rng.randint(*section.admin_reads),
        0.8,
        0.8,
        rng,
    )
    return drafts + reads


def _compromised_account(
    scenario: Scenario,
    org: Organisation,
    user: User,
    start: datetime,
    config: AttacksConfig,
    rng: Random,
) -> list[EventDraft]:
    """Brute force that succeeds; the intruder then moves inside and keeps acting under the name."""
    section = config.compromised_account
    events = UserEvents(user.user_id)
    intruder = _intruder(org, rng)
    drafts, clock = _guess_password(
        events, intruder, start, rng.randint(*section.attempts), (5, 30), scenario, rng
    )
    success = events.login_success(clock, intruder.ip_address, intruder.device_id)
    drafts.append(_attack(success, scenario, 0.9))

    pivot = _pivot(org, rng)
    clock += timedelta(seconds=rng.randint(60, 600))
    reads, clock = _sensitive_reads(
        events,
        pivot,
        clock,
        scenario,
        org.sensitive_resources,
        rng.randint(*section.reads),
        0.85,
        0.85,
        rng,
    )
    drafts += reads
    drafts += _exports(
        events,
        pivot,
        clock,
        scenario,
        org.sensitive_resources,
        rng.randint(*section.exports),
        section.export_bytes,
        0.95,
        rng,
    )
    return drafts


def _insider_exfiltration(
    scenario: Scenario,
    org: Organisation,
    user: User,
    start: datetime,
    config: AttacksConfig,
    rng: Random,
) -> list[EventDraft]:
    """An employee with a grudge: their own desk, their own device, working hours.

    Nothing in the context gives them away; only what they read and how much
    they take out does.
    """
    section = config.insider_exfiltration
    events = UserEvents(user.user_id)
    own = Source(user.office_ips[0], user.profile.known_devices[0])
    reads, clock = _sensitive_reads(
        events,
        own,
        start,
        scenario,
        org.sensitive_resources,
        rng.randint(*section.reads),
        0.5,
        0.65,
        rng,
    )
    exports = _exports(
        events,
        own,
        clock,
        scenario,
        org.sensitive_resources,
        rng.randint(*section.exports),
        section.export_bytes,
        0.85,
        rng,
    )
    return reads + exports


ScenarioBuilder = Callable[
    [Scenario, Organisation, User, datetime, AttacksConfig, Random], list[EventDraft]
]

_SCENARIOS: Mapping[str, ScenarioBuilder] = {
    "brute_force": _brute_force,
    "anomalous_login": _anomalous_login,
    "data_exfiltration": _data_exfiltration,
    "privilege_escalation": _privilege_escalation,
    "compromised_account": _compromised_account,
    "insider_exfiltration": _insider_exfiltration,
}
