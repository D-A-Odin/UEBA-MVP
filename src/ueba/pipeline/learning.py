"""Profile learning: confirmed ordinary events refresh what the baseline knows about a user.

Adapting the weights can only shift trust between the components. When every
component leans on the same stale profile — an address the profile does not
list, an hour it calls odd — only the profile can help. So the detector learns
from the feedback too: an address or a working hour becomes the user's after it
is seen in confirmed ordinary events.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any

from ueba.config import build_section
from ueba.domain.events import EventType, Label, SecurityEvent
from ueba.domain.profile import UserProfile
from ueba.pipeline.baseline import Baseline


@dataclass(frozen=True, slots=True)
class ProfileLearningConfig:
    """How the profiles learn.

    window_events: how much feedback one update looks at.
    feedback_delay: how late the labels arrive, as for the weights.
    confirmations: an address or a working hour is learned after so many
        confirmed ordinary events; one confirmed login is enough for its hour.
    """

    window_events: int = 2000
    feedback_delay: timedelta = timedelta(hours=24)
    confirmations: int = 3

    def __post_init__(self) -> None:
        if self.window_events < 1 or self.confirmations < 1:
            raise ValueError("learning.window_events and learning.confirmations must be at least 1")
        if self.feedback_delay < timedelta(0):
            raise ValueError("learning.feedback_delay must not be negative")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProfileLearningConfig:
        hours = data.get("feedback_delay_hours", 24)
        return build_section(
            cls,
            {
                **{key: value for key, value in data.items() if key != "feedback_delay_hours"},
                "feedback_delay": timedelta(hours=float(hours)),
            },
        )


@dataclass(frozen=True, slots=True)
class ProfileChange:
    """One update of one user's profile."""

    at: datetime
    user_id: str
    addresses: tuple[str, ...]  # learned
    work_hours: tuple[int, int]  # after the change
    login_hours: tuple[int, ...]  # learned


@dataclass(frozen=True, slots=True)
class _Seen:
    at: datetime
    attack: bool
    user_id: str
    ip_address: str
    hour: int
    login: bool


class ProfileLearner:
    """Learns addresses and hours from the confirmed ordinary events of every user.

    Attacks and anomalies teach nothing. The baseline changes in place; the
    profiles it started with are put back by ``restore``.
    """

    def __init__(self, baseline: Baseline, config: ProfileLearningConfig) -> None:
        self.baseline = baseline  # it changes in place; ``restore`` undoes it
        self._config = config
        self._seen: list[_Seen] = []
        self._originals: dict[str, UserProfile] = {}
        self.history: list[ProfileChange] = []

    def observe(self, event: SecurityEvent) -> None:
        """Remember a scored event until its feedback is due."""
        self._seen.append(
            _Seen(
                event.timestamp,
                event.label is not Label.NORMAL,
                event.user_id,
                event.ip_address,
                event.timestamp.hour,
                event.event_type is EventType.LOGIN_SUCCESS,
            )
        )

    def update(self, now: datetime) -> list[ProfileChange]:
        """Teach every user from the ordinary events whose feedback has arrived by ``now``."""
        due = now - self._config.feedback_delay
        confirmed = [item for item in self._seen if item.at <= due and not item.attack]
        window = confirmed[-self._config.window_events :]
        if window:
            first = next(index for index, item in enumerate(self._seen) if item is window[0])
            self._seen = self._seen[first:]

        by_user: dict[str, list[_Seen]] = {}
        for item in window:
            by_user.setdefault(item.user_id, []).append(item)
        changes = []
        for user_id, items in by_user.items():
            change = self._learn(user_id, items)
            if change is not None:
                changes.append(change)
        self.history.extend(changes)
        return changes

    def restore(self) -> None:
        """Put back the profiles the baseline started with."""
        self.baseline.profiles.update(self._originals)

    def _learn(self, user_id: str, items: list[_Seen]) -> ProfileChange | None:
        profile = self.baseline.profile_for(user_id)
        needed = self._config.confirmations

        addresses = Counter(item.ip_address for item in items)
        learned = tuple(
            sorted(
                address
                for address, count in addresses.items()
                if count >= needed and not profile.is_known_ip(address)
            )
        )
        start, end = profile.work_hours
        outside = [item.hour for item in items if not start <= item.hour < end]
        if len(outside) >= needed:
            start, end = min(start, min(outside)), max(end, max(outside) + 1)
        known_logins = set(profile.typical_login_hours)
        login_hours = tuple(sorted({item.hour for item in items if item.login} - known_logins))
        if not learned and not login_hours and (start, end) == profile.work_hours:
            return None

        self._originals.setdefault(user_id, profile)
        self.baseline.profiles[user_id] = replace(
            profile,
            known_ips=(*profile.known_ips, *learned),
            work_hours=(start, end),
            typical_login_hours=tuple(sorted(known_logins | set(login_hours))),
        )
        at = max(item.at for item in items)
        return ProfileChange(at, user_id, learned, (start, end), login_hours)
