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


def _required_str(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key!r} must be a non-empty string, got {value!r}")
    return value


def _optional_str(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key!r} must be a non-empty string or null, got {value!r}")
    return value


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"timestamp must be ISO 8601, got {value!r}") from exc
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise ValueError(f"timestamp must be an ISO 8601 string, got {value!r}")
    if parsed.tzinfo is None:  # a timestamp without a zone is read as UTC
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _parse_ip(value: Any) -> str:
    try:
        return str(ipaddress.ip_address(value))
    except ValueError as exc:
        raise ValueError(f"ip_address must be a valid IP address, got {value!r}") from exc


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
        if self.label is Label.ATTACK and not self.scenario_id:
            raise ValueError("an attack event must reference a scenario via scenario_id")
        if self.expected_risk is not None and not 0.0 <= self.expected_risk <= 1.0:
            raise ValueError(f"expected_risk must be in [0, 1], got {self.expected_risk!r}")
        if self.size_bytes is not None and self.size_bytes < 0:
            raise ValueError(f"size_bytes must be non-negative, got {self.size_bytes!r}")

    @property
    def observable(self) -> dict[str, Any]:
        """The projection that scoring stages are allowed to see."""
        return {name: getattr(self, name) for name in OBSERVABLE_FIELDS}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SecurityEvent:
        """Build an event from a raw JSON object, validating every field.

        Unknown keys are ignored so that richer log sources do not break parsing.
        """
        raw_risk = data.get("expected_risk")
        raw_size = data.get("size_bytes")
        return cls(
            event_id=_required_str(data, "event_id"),
            user_id=_required_str(data, "user_id"),
            event_type=EventType(_required_str(data, "event_type")),
            timestamp=_parse_timestamp(data.get("timestamp")),
            ip_address=_parse_ip(data.get("ip_address")),
            device_id=_required_str(data, "device_id"),
            action=_required_str(data, "action"),
            status=EventStatus(_required_str(data, "status")),
            resource=_optional_str(data, "resource"),
            size_bytes=None if raw_size is None else int(raw_size),
            label=Label(data.get("label", Label.NORMAL)),
            scenario_id=_optional_str(data, "scenario_id"),
            attack_type=_optional_str(data, "attack_type"),
            expected_risk=None if raw_risk is None else float(raw_risk),
            generated_by=data.get("generated_by") or "ueba-generator",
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
