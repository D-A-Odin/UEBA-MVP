"""Anomalies and attack scenarios injected into normal traffic.

An anomaly (``label = anomaly``) is a single unusual but benign event. An attack
(``label = attack``) is a short sequence of events sharing a ``scenario_id``.
Every such event carries ``expected_risk``: the risk level the detector is
expected to assign, growing along a scenario as evidence accumulates.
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
class Attacker:
    """Where an intruder acts from: an outside address and a device nobody has seen."""

    ip_address: str
    device_id: str


def _is_free(schedule: Schedule, user_id: str, start: datetime, end: datetime) -> bool:
    return all(
        end + SCENARIO_MARGIN <= placed or start - SCENARIO_MARGIN >= placed_end
        for placed, placed_end in schedule.get(user_id, ())
    )


def _random_time(period: PeriodConfig, rng: Random, hours: tuple[int, int]) -> datetime:
    day = period.start + timedelta(days=rng.randint(0, period.days - 1))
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
    humans: list[User],
    period: PeriodConfig,
    rng: Random,
    hours: tuple[int, int],
) -> tuple[User, datetime]:
    """Pick a victim and a start moment so that scenarios on one user stay apart."""
    for _ in range(500):
        user = rng.choice(humans)
        start = _random_time(period, rng, hours)
        if _is_free(schedule, user.user_id, start, start + SCENARIO_MARGIN):
            return user, start
    raise RuntimeError(
        "cannot place a scenario without touching another one: "
        "make the period longer or reduce the counts"
    )


def _attacker(org: Organisation, rng: Random) -> Attacker:
    device = rng.choice(("unknown_device", f"dev_unregistered_{rng.randint(100, 999)}"))
    return Attacker(org.random_external_ip(rng), device)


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
        for instance in range(1, count + 1):
            user, start = _place(
                schedule, humans, period, rng, _start_hours(attack_type, config, rng)
            )
            schedule.setdefault(user.user_id, []).append((start, start + SCENARIO_MARGIN))
            scenario = Scenario(f"{attack_type}_{instance:03d}", attack_type)
            drafts += _SCENARIOS[attack_type](scenario, org, user, start, config, rng)
    return drafts


def _start_hours(attack_type: str, config: AttacksConfig, rng: Random) -> tuple[int, int]:
    if attack_type == "anomalous_login":
        return LATE_NIGHT
    return NIGHT if rng.random() < getattr(config, attack_type).night_share else DAY


def _guess_password(
    events: UserEvents,
    attacker: Attacker,
    clock: datetime,
    attempts: int,
    gap: tuple[int, int],
    scenario: Scenario,
    rng: Random,
) -> tuple[list[EventDraft], datetime]:
    """Failed logins from one source; the risk grows with every attempt."""
    drafts: list[EventDraft] = []
    for attempt in range(attempts):
        failed = events.login_failed(clock, attacker.ip_address, attacker.device_id)
        risk = _ramp(FIRST_ATTEMPT_RISK, LAST_ATTEMPT_RISK, attempt, attempts)
        drafts.append(_attack(failed, scenario, risk))
        clock += timedelta(seconds=rng.randint(*gap))
    return drafts, clock


def _sensitive_reads(
    events: UserEvents,
    source: Attacker,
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


def _brute_force(
    scenario: Scenario,
    org: Organisation,
    user: User,
    start: datetime,
    config: AttacksConfig,
    rng: Random,
) -> list[EventDraft]:
    section = config.brute_force
    events, attacker = UserEvents(user.user_id), _attacker(org, rng)
    drafts, clock = _guess_password(
        events, attacker, start, rng.randint(*section.attempts), section.gap_seconds, scenario, rng
    )
    if rng.random() < section.success_rate:
        success = events.login_success(clock, attacker.ip_address, attacker.device_id)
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
    events, attacker = UserEvents(user.user_id), _attacker(org, rng)
    login = events.login_success(start, attacker.ip_address, attacker.device_id)
    drafts = [_attack(login, scenario, 0.8)]
    if rng.random() < config.anomalous_login.read_rate:
        clock = start + timedelta(seconds=rng.randint(30, 600))
        read = events.file_access(
            clock, attacker.ip_address, attacker.device_id, "read_file", rng.choice(user.resources)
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
    section = config.data_exfiltration
    events, attacker = UserEvents(user.user_id), _attacker(org, rng)
    login = events.login_success(start, attacker.ip_address, attacker.device_id)
    drafts = [_attack(login, scenario, 0.7)]
    reads, clock = _sensitive_reads(
        events,
        attacker,
        start,
        scenario,
        org.sensitive_resources,
        rng.randint(*section.reads),
        0.6,
        0.75,
        rng,
    )
    drafts += reads
    for _ in range(rng.randint(*section.exports)):
        clock += timedelta(seconds=rng.randint(*EXPORT_GAP))
        size = rng.randint(*section.export_bytes)
        export = events.data_export(
            clock,
            attacker.ip_address,
            attacker.device_id,
            rng.choice(org.sensitive_resources),
            size,
        )
        drafts.append(_attack(export, scenario, 0.9))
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
    events, attacker = UserEvents(user.user_id), _attacker(org, rng)
    login = events.login_success(start, attacker.ip_address, attacker.device_id)
    drafts = [_attack(login, scenario, 0.6)]
    clock = start + timedelta(seconds=rng.randint(60, 600))
    change = events.privilege_change(
        clock,
        attacker.ip_address,
        attacker.device_id,
        "grant_role",
        f"role:admin -> {user.user_id}",
    )
    drafts.append(_attack(change, scenario, 0.9))
    reads, _ = _sensitive_reads(
        events,
        attacker,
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
    """Brute force that succeeds, followed by reading out and exporting sensitive data."""
    section = config.compromised_account
    events, attacker = UserEvents(user.user_id), _attacker(org, rng)
    drafts, clock = _guess_password(
        events, attacker, start, rng.randint(*section.attempts), (5, 30), scenario, rng
    )
    success = events.login_success(clock, attacker.ip_address, attacker.device_id)
    drafts.append(_attack(success, scenario, 0.9))
    clock += timedelta(seconds=rng.randint(60, 600))
    reads, clock = _sensitive_reads(
        events,
        attacker,
        clock,
        scenario,
        org.sensitive_resources,
        rng.randint(*section.reads),
        0.85,
        0.85,
        rng,
    )
    drafts += reads
    for _ in range(rng.randint(*section.exports)):
        clock += timedelta(seconds=rng.randint(*EXPORT_GAP))
        size = rng.randint(*section.export_bytes)
        export = events.data_export(
            clock,
            attacker.ip_address,
            attacker.device_id,
            rng.choice(org.sensitive_resources),
            size,
        )
        drafts.append(_attack(export, scenario, 0.95))
    return drafts


ScenarioBuilder = Callable[
    [Scenario, Organisation, User, datetime, AttacksConfig, Random], list[EventDraft]
]

_SCENARIOS: Mapping[str, ScenarioBuilder] = {
    "brute_force": _brute_force,
    "anomalous_login": _anomalous_login,
    "data_exfiltration": _data_exfiltration,
    "privilege_escalation": _privilege_escalation,
    "compromised_account": _compromised_account,
}
