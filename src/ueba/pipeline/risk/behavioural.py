"""Behavioural component B(e): what the user did in the last minutes and hours."""

from __future__ import annotations

from math import exp

from ..features import Features
from .config import BehaviouralConfig
from .model import Factor, FactorBag


class BehaviouralScorer:
    """Scores the event against the user's recent activity.

    Every factor has a strength between 0 and 1 that grows with the evidence:
    a failed login or two is a typo, ten is a break-in.
    """

    def __init__(self, config: BehaviouralConfig) -> None:
        self._config = config

    def score(self, features: Features) -> tuple[float, list[Factor]]:
        config = self._config
        weights = config.factors
        bag = FactorBag("behavioural")

        attempts = min(features.failed_login_count_10m / config.failed_logins_full, 1.0)
        bag.add("failed_logins", weights["failed_logins"], attempts)

        # The hourly count against the user's usual load; anything up to the
        # usual load is not a burst at all.
        excess = max(features.frequency_ratio - 1.0, 0.0)
        bag.add(
            "frequency_burst", weights["frequency_burst"], 1.0 - exp(-excess / config.frequency_tau)
        )

        bag.add(
            "unusual_login_hour",
            weights["unusual_login_hour"],
            float(features.is_unusual_login_hour),
        )

        # An export or a role change right after a login from an unseen place
        # is not the same as the same action on an ordinary day: the closer to
        # that login, the stronger the link.
        if features.minutes_since_unfamiliar_login >= 0:
            link = exp(-features.minutes_since_unfamiliar_login / config.sequence_tau_minutes)
            bag.add("after_unfamiliar_login", weights["after_unfamiliar_login"], link)

        # Several accesses to sensitive resources in a row: routine for an
        # administrator, a pattern for anyone else.
        if not features.privileged_user:
            streak = min(features.sensitive_access_count_30m / config.sensitive_streak_full, 1.0)
            bag.add("sensitive_streak", weights["sensitive_streak"], streak)

        return bag.score(), bag.factors
