"""Security event: the canonical record every pipeline stage works with.

The model follows the conceptual event model of the thesis. Observable fields
describe what a real log source would emit. Service fields carry the ground truth
needed to evaluate the risk model and must never be used for scoring, see
:meth:`SecurityEvent.observable`.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class EventType(StrEnum):
    """Minimal event type set of the MVP."""

    LOGIN_SUCCESS = "login_success"
    LOGIN_FAILED = "login_failed"
    FILE_ACCESS = "file_access"
    DATA_EXPORT = "data_export"
    PRIVILEGE_CHANGE = "privilege_change"


class EventStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"


class Label(StrEnum):
    """Ground-truth label of a synthetic event.

    ``normal`` is baseline behaviour, ``anomaly`` is a single unusual but benign
    event, ``attack`` is an event that belongs to an attack scenario.
    """

    NORMAL = "normal"
    ANOMALY = "anomaly"
    ATTACK = "attack"


#: Fields a real log source would expose. Only these may be used for scoring.
OBSERVABLE_FIELDS: tuple[str, ...] = (
    "event_id",
    "user_id",
    "event_type",
    "timestamp",
    "ip_address",
    "device_id",
    "action",
    "status",
    "resource",
    "size_bytes",
)
#: Ground-truth fields: for evaluation only, never for scoring.
SERVICE_FIELDS: tuple[str, ...] = (
    "label",
    "scenario_id",
    "attack_type",
    "expected_risk",
    "generated_by",
)


def _invalid(key: str, requirement: str, value: Any) -> ValueError:
    # Every validation error names its field first, so that a caller can group
    # rejected events by field.
    return ValueError(f"{key!r} must be {requirement}, got {value!r}")


def _required_str(data: dict[str, Any], key: str, default: Any = None) -> str:
    value = data.get(key, default)
    if not isinstance(value, str) or not value:
        raise _invalid(key, "a non-empty string", value)
    return value


def _optional_str(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise _invalid(key, "a non-empty string or null", value)
    return value


def _optional_number(data: dict[str, Any], key: str, cast: type) -> Any:
    value = data.get(key)
    if value is None:
        return None
    try:
        return cast(value)
    except (TypeError, ValueError):
        raise _invalid(key, "a number or null", value) from None


def _enum(data: dict[str, Any], key: str, enum_cls: type, default: Any = None) -> Any:
    value = data.get(key, default)
    try:
        return enum_cls(value)
    except ValueError:
        options = [member.value for member in enum_cls]
        raise _invalid(key, f"one of {options}", value) from None


def _parse_timestamp(data: dict[str, Any]) -> datetime:
    value = data.get("timestamp")
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise _invalid("timestamp", "an ISO 8601 string", value) from None
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise _invalid("timestamp", "an ISO 8601 string", value)
    if parsed.tzinfo is None:  # a timestamp without a zone is read as UTC
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _parse_ip(data: dict[str, Any]) -> str:
    value = data.get("ip_address")
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        raise _invalid("ip_address", "a valid IP address", value) from None


@dataclass(slots=True)
class SecurityEvent:
    """One security event.

    Simulation time is UTC and doubles as the organisation's local clock.
    """

    event_id: str
    user_id: str
    event_type: EventType
    timestamp: datetime
    ip_address: str
    device_id: str
    action: str
    status: EventStatus
    resource: str | None = None
    size_bytes: int | None = None
    label: Label = Label.NORMAL
    scenario_id: str | None = None
    attack_type: str | None = None
    expected_risk: float | None = None
    generated_by: str = "ueba-generator"

    def __post_init__(self) -> None:
        # Typed fields are checked here as well as in from_dict, so that an event
        # built directly can never carry a value of the wrong kind.
        for name, kind in (
            ("event_type", EventType),
            ("timestamp", datetime),
            ("status", EventStatus),
            ("label", Label),
        ):
            value = getattr(self, name)
            if not isinstance(value, kind):
                raise _invalid(name, f"an instance of {kind.__name__}", value)
        if self.label is Label.ATTACK and not self.scenario_id:
            raise _invalid("scenario_id", "set for every attack event", self.scenario_id)
        if self.expected_risk is not None and not 0.0 <= self.expected_risk <= 1.0:
            raise _invalid("expected_risk", "a number in [0, 1] or null", self.expected_risk)
        if self.size_bytes is not None and self.size_bytes < 0:
            raise _invalid("size_bytes", "non-negative or null", self.size_bytes)

    @property
    def observable(self) -> dict[str, Any]:
        """The projection that scoring stages are allowed to see."""
        return {name: getattr(self, name) for name in OBSERVABLE_FIELDS}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SecurityEvent:
        """Build an event from a raw JSON object, validating every field.

        Unknown keys are ignored so that richer log sources do not break parsing.
        Raises ValueError naming the offending field.
        """
        return cls(
            event_id=_required_str(data, "event_id"),
            user_id=_required_str(data, "user_id"),
            event_type=_enum(data, "event_type", EventType),
            timestamp=_parse_timestamp(data),
            ip_address=_parse_ip(data),
            device_id=_required_str(data, "device_id"),
            action=_required_str(data, "action"),
            status=_enum(data, "status", EventStatus),
            resource=_optional_str(data, "resource"),
            size_bytes=_optional_number(data, "size_bytes", int),
            label=_enum(data, "label", Label, Label.NORMAL),
            scenario_id=_optional_str(data, "scenario_id"),
            attack_type=_optional_str(data, "attack_type"),
            expected_risk=_optional_number(data, "expected_risk", float),
            generated_by=_required_str(data, "generated_by", "ueba-generator"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Flat JSON object in the wire format of the ``security_events_raw`` topic."""
        return {
            "event_id": self.event_id,
            "user_id": self.user_id,
            "event_type": self.event_type.value,
            "timestamp": self.timestamp.isoformat(),
            "ip_address": self.ip_address,
            "device_id": self.device_id,
            "action": self.action,
            "status": self.status.value,
            "resource": self.resource,
            "size_bytes": self.size_bytes,
            "label": self.label.value,
            "scenario_id": self.scenario_id,
            "attack_type": self.attack_type,
            "expected_risk": self.expected_risk,
            "generated_by": self.generated_by,
        }
