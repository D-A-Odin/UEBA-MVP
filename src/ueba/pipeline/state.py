"""Per-user state the feature extractor keeps between events, measured in event time."""

from __future__ import annotations

from bisect import insort
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta


@dataclass(slots=True)
class UserState:
    """What one user did recently: the memory behind the behavioural features."""

    # every event, kept for the longest window
    recent: deque[datetime] = field(default_factory=deque)
    # failed logins, kept the same way
    failed_logins: deque[datetime] = field(default_factory=deque)
    # accesses to sensitive resources, kept the same way
    sensitive_access: deque[datetime] = field(default_factory=deque)
    # last successful login from an unseen address or device
    unfamiliar_login_at: datetime | None = None
    # start of the hour being counted
    hour_started: datetime | None = None
    hour_count: int = 0
    # smoothed number of events in an hour the user is active
    hourly_rate: float | None = None
    # hours folded into hourly_rate so far
    closed_hours: int = 0
    # weight of the newest hour in the smoothed rate
    rate_alpha: float = 0.3

    def count_before(self, at: datetime, window: timedelta, *, kind: str = "all") -> int:
        """Events of this user inside ``(at - window, at]``, the current event excluded.

        kind selects which events count: every event, failed logins only or
        accesses to sensitive resources only.
        """
        stamps = {
            "all": self.recent,
            "failed": self.failed_logins,
            "sensitive": self.sensitive_access,
        }[kind]
        since = at - window
        return sum(since < stamp <= at for stamp in stamps)

    def minutes_since_unfamiliar_login(self, at: datetime, lookback: timedelta) -> int:
        """Minutes since the last login from an unseen address or device.

        Returns -1 when there was no such login within ``lookback``.
        """
        if self.unfamiliar_login_at is None:
            return -1
        minutes = (at - self.unfamiliar_login_at).total_seconds() / 60
        return int(minutes) if 0 <= minutes <= lookback.total_seconds() / 60 else -1

    def observe(
        self,
        at: datetime,
        *,
        failed_login: bool,
        unfamiliar_login: bool,
        keep: timedelta,
        sensitive: bool = False,
    ) -> None:
        """Record an event; entries older than ``keep`` leave the sliding windows."""
        self._add(self.recent, at)
        if failed_login:
            self._add(self.failed_logins, at)
        if sensitive:
            self._add(self.sensitive_access, at)
        self._prune(self.recent, at - keep)
        self._prune(self.failed_logins, at - keep)
        self._prune(self.sensitive_access, at - keep)
        self._count_hour(at)
        if unfamiliar_login:
            self.unfamiliar_login_at = at

    @staticmethod
    def _add(window: deque[datetime], at: datetime) -> None:
        insort(window, at)  # keeps the window sorted even when a late event arrives

    @staticmethod
    def _prune(window: deque[datetime], cutoff: datetime) -> None:
        while window and window[0] <= cutoff:
            window.popleft()

    def _count_hour(self, at: datetime) -> None:
        hour = at.replace(minute=0, second=0, microsecond=0)
        if self.hour_started is None:
            self.hour_started = hour
        elif hour > self.hour_started:
            self._close_hour()
            self.hour_started, self.hour_count = hour, 0
        # Hours without events are skipped on purpose: the rate describes an hour
        # in which the user is active, not the average over the whole day.
        self.hour_count += 1

    def _close_hour(self) -> None:
        rate = float(self.hour_count)
        if self.hourly_rate is not None:
            rate = (1 - self.rate_alpha) * self.hourly_rate + self.rate_alpha * rate
        self.hourly_rate = rate
        self.closed_hours += 1
