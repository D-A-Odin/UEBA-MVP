"""Contextual component C(e): expert rules comparing the event with the user's profile."""

from __future__ import annotations

from ueba.domain.events import EventType
from ueba.domain.profile import RiskSensitivity

from ..features import Features
from .config import ContextConfig
from .model import Factor, FactorBag


class ContextualScorer:
    """Scores what the event itself gives away: time, source, action, resource.

    Administrators are judged by softer standards where the behaviour is part of
    their job: they read sensitive resources and change roles every day.
    """

    def __init__(self, config: ContextConfig) -> None:
        self._config = config

    def score(self, features: Features, sensitivity: RiskSensitivity) -> tuple[float, list[Factor]]:
        weights = self._config.factors
        privileged = features.privileged_user == 1
        bag = FactorBag("context")

        if not features.is_work_time:
            bag.add("outside_work_time", weights["outside_work_time"])
        if features.is_new_ip:
            bag.add("new_ip", weights["new_ip"])
        if features.is_new_device:
            bag.add("new_device", weights["new_device"])
        if features.is_external_ip:
            bag.add("external_ip", weights["external_ip"])
        if features.is_sensitive_resource:
            key = "sensitive_resource_privileged" if privileged else "sensitive_resource"
            bag.add("sensitive_resource", weights[key])
        if features.is_rare_action:
            bag.add("rare_action", weights["rare_action"])
        if features.event_type == EventType.DATA_EXPORT.value:
            bag.add("export", weights["export"])
        if features.event_type == EventType.PRIVILEGE_CHANGE.value:
            key = "privilege_change_privileged" if privileged else "privilege_change"
            bag.add("privilege_change", weights[key])
        if features.size_bytes > self._config.large_export_bytes:
            bag.add("large_export", weights["large_export"])

        # The profile's sensitivity, and the higher stakes of a privileged
        # account, scale the whole contextual score.
        multiplier = self._config.sensitivity_multipliers[sensitivity.value]
        if privileged:
            multiplier *= self._config.privileged_boost
        return min(1.0, bag.score() * multiplier), bag.factors
