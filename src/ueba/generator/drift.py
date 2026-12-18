"""Concept drift: the organisation changes under a baseline that stays as it was."""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from random import Random

from .config import DriftConfig, PeriodConfig
from .org import User


@dataclass(frozen=True, slots=True)
class UserDrift:
    """What changes for one user from ``day`` on."""

    day: date
    new_office_ip: str | None = None  # office sessions now come from this address
    shift_hours: int = 0  # the working day starts this many hours later


def assign_drift(
    users: Iterable[User], drift: DriftConfig, period: PeriodConfig, rng: Random
) -> dict[str, UserDrift]:
    """Who moves and who changes hours: drawn once, fixed for the whole period.

    Service accounts are left alone: nobody re-plugs a server to see how the
    detector copes. Without a drift day nothing is drawn at all, so the random
    stream stays exactly what it was.
    """
    if not drift.day:
        return {}
    if drift.day >= period.days:
        raise ValueError(
            f"drift.day must leave time after it: got {drift.day}, period is {period.days} days"
        )
    day = period.start + timedelta(days=drift.day - 1)
    pool: list[str] = []
    for cidr in drift.new_office:
        pool += [str(host) for host in ipaddress.ip_network(cidr).hosts()]
    rng.shuffle(pool)

    changes: dict[str, UserDrift] = {}
    for user in users:
        if user.is_service_account:
            continue
        moved = drift.moved_share and rng.random() < drift.moved_share
        shifted = drift.shifted_share and rng.random() < drift.shifted_share
        if not moved and not shifted:
            continue
        if moved and not pool:
            raise ValueError("drift.new_office is too small for drift.moved_share")
        changes[user.user_id] = UserDrift(
            day=day,
            new_office_ip=pool.pop() if moved else None,
            shift_hours=drift.shift_hours if shifted else 0,
        )
    return changes
