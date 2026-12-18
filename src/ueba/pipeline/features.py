"""Feature extraction: the event, the user's baseline and recent history become a feature vector."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from datetime import timedelta
from typing import Any

from ueba.domain.events import OBSERVABLE_FIELDS, EventType, SecurityEvent
from ueba.domain.profile import UserProfile

from .baseline import Baseline
from .state import UserState

LOGIN_TYPES = (EventType.LOGIN_SUCCESS, EventType.LOGIN_FAILED)
NO_UNFAMILIAR_LOGIN = -1


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    failed_login_window: timedelta = timedelta(minutes=10)
    frequency_window: timedelta = timedelta(hours=1)
    unfamiliar_login_lookback: timedelta = timedelta(hours=24)
    sensitive_window: timedelta = timedelta(minutes=30)
    rate_alpha: float = 0.3
    rate_warmup_hours: int = 3


@dataclass(frozen=True, slots=True)
class Features:
    """Behavioural and contextual features of one event.

    The first nine are the feature set of the thesis; the rest extend it.

    login_hour: hour of the event, 0-23.
    is_work_time: 1 when the event falls into the user's working hours.
    failed_login_count_10m: the user's failed logins in the 10 minutes before the event.
    is_new_ip: 1 when the address is not among the user's known addresses.
    is_new_device: 1 when the device is not among the user's known devices.
    event_frequency_1h: the user's events in the hour before the event.
    frequency_ratio: event_frequency_1h against the user's typical hourly load; 1 is typical.
    privileged_user: 1 when the user is an administrator.
    event_type: one of the five event types.
    is_unusual_login_hour: 1 for a login at an hour the user never logs in at.
    is_rare_action: 1 when the user's profile has never seen this action.
    is_sensitive_resource: 1 when the resource is on the organisation's sensitive list.
    is_external_ip: 1 when the address is outside every corporate network.
    size_bytes: size of an export, 0 for other events.
    minutes_since_unfamiliar_login: minutes since the last login from an unseen
        address or device; -1 when there was none within a day.
    sensitive_access_count_30m: the user's accesses to sensitive resources in
        the 30 minutes before the event.
    """

    login_hour: int
    is_work_time: int
    failed_login_count_10m: int
    is_new_ip: int
    is_new_device: int
    event_frequency_1h: int
    frequency_ratio: float
    privileged_user: int
    event_type: str
    is_unusual_login_hour: int
    is_rare_action: int
    is_sensitive_resource: int
    is_external_ip: int
    size_bytes: int
    minutes_since_unfamiliar_login: int
    sensitive_access_count_30m: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Features:
        """Read a feature vector; a missing or an unknown feature is an error."""
        missing = [name for name in FEATURE_NAMES if name not in data]
        unknown = sorted(set(data) - set(FEATURE_NAMES))
        if missing or unknown:
            raise ValueError(f"features: missing {missing}, unknown {unknown}")
        return cls(**{name: data[name] for name in FEATURE_NAMES})


FEATURE_NAMES: tuple[str, ...] = tuple(field.name for field in fields(Features))


@dataclass(frozen=True, slots=True)
class EnrichedEvent:
    """An event with its features: the payload of the ``security_events_enriched`` topic."""

    event: SecurityEvent
    features: Features

    def to_dict(self) -> dict[str, Any]:
        return {"event": self.event.to_dict(), "features": self.features.to_dict()}

    def wire(self) -> dict[str, Any]:
        """The record for the topic: no ground-truth fields, the scorer must not see them.

        The evaluation gets them back by ``event_id`` from the dataset.
        """
        return {
            "event": {
                name: value
                for name, value in self.event.to_dict().items()
                if name in OBSERVABLE_FIELDS
            },
            "features": self.features.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EnrichedEvent:
        """Read a record of the topic."""
        return cls(SecurityEvent.from_dict(data["event"]), Features.from_dict(data["features"]))


class FeatureExtractor:
    """Stateful feature extraction, one user at a time.

    Features are computed from the observable fields only: ``process`` hands the
    extractor ``event.observable``, so ground-truth fields cannot leak into them.
    Windows are measured in event time, which makes the result independent of the
    replay speed and tolerates events arriving out of order.
    """

    def __init__(self, baseline: Baseline, config: FeatureConfig | None = None) -> None:
        self._baseline = baseline
        self._config = config or FeatureConfig()
        self._states: dict[str, UserState] = {}

    def process(self, event: SecurityEvent) -> EnrichedEvent:
        profile = self._baseline.profile_for(event.user_id)
        state = self._states.setdefault(
            event.user_id, UserState(rate_alpha=self._config.rate_alpha)
        )
        observable = event.observable
        features = self._features(observable, profile, state)
        self._observe(state, observable, features)
        return EnrichedEvent(event, features)

    def _features(
        self, event: Mapping[str, Any], profile: UserProfile, state: UserState
    ) -> Features:
        config = self._config
        at: Any = event["timestamp"]
        event_type: EventType = event["event_type"]
        new_ip = not profile.is_known_ip(event["ip_address"])
        new_device = not profile.is_known_device(event["device_id"])
        frequency = state.count_before(at, config.frequency_window)
        resource = event["resource"]

        return Features(
            login_hour=at.hour,
            is_work_time=int(profile.is_work_time(at)),
            failed_login_count_10m=state.count_before(
                at, config.failed_login_window, kind="failed"
            ),
            is_new_ip=int(new_ip),
            is_new_device=int(new_device),
            event_frequency_1h=frequency,
            frequency_ratio=self._frequency_ratio(state, frequency),
            privileged_user=int(profile.is_privileged),
            event_type=event_type.value,
            is_unusual_login_hour=int(
                event_type in LOGIN_TYPES and at.hour not in profile.typical_login_hours
            ),
            is_rare_action=int(not profile.is_typical_action(event["action"])),
            is_sensitive_resource=int(
                resource is not None and resource in self._baseline.sensitive_resources
            ),
            is_external_ip=int(not self._baseline.is_corporate(event["ip_address"])),
            size_bytes=event["size_bytes"] or 0,
            minutes_since_unfamiliar_login=state.minutes_since_unfamiliar_login(
                at, config.unfamiliar_login_lookback
            ),
            sensitive_access_count_30m=state.count_before(
                at, config.sensitive_window, kind="sensitive"
            ),
        )

    def _frequency_ratio(self, state: UserState, frequency: int) -> float:
        """The hour's count against the user's usual hourly load; neutral until enough hours."""
        if state.hourly_rate is None or state.closed_hours < self._config.rate_warmup_hours:
            return 1.0
        return (frequency + 1) / (state.hourly_rate + 1)

    def _observe(self, state: UserState, event: Mapping[str, Any], features: Features) -> None:
        event_type: EventType = event["event_type"]
        state.observe(
            event["timestamp"],
            failed_login=event_type is EventType.LOGIN_FAILED,
            unfamiliar_login=event_type is EventType.LOGIN_SUCCESS
            and (features.is_new_ip or features.is_new_device),
            sensitive=features.is_sensitive_resource == 1,
            keep=self._config.frequency_window,
        )
