"""Event drafts: what the behaviour and attack models emit before ids are assigned."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime

from ueba.domain.events import EventStatus, EventType, Label, SecurityEvent

AUTHENTICATION = "authentication"


@dataclass(frozen=True, slots=True)
class EventDraft:
    """A synthetic event without an id: ids are assigned in time order at assembly."""

    user_id: str
    event_type: EventType
    timestamp: datetime
    ip_address: str
    device_id: str
    action: str
    status: EventStatus = EventStatus.SUCCESS
    resource: str | None = None
    size_bytes: int | None = None
    label: Label = Label.NORMAL
    scenario_id: str | None = None
    attack_type: str | None = None
    expected_risk: float | None = None


def marked(
    draft: EventDraft,
    *,
    label: Label,
    scenario_id: str | None = None,
    attack_type: str | None = None,
    expected_risk: float | None = None,
) -> EventDraft:
    """Turn a normal draft into an anomaly or an attack event."""
    return replace(
        draft,
        label=label,
        scenario_id=scenario_id,
        attack_type=attack_type,
        expected_risk=expected_risk,
    )


class UserEvents:
    """Builds the event types on behalf of one user.

    The source address and device are passed on every call, so the same builder
    serves a user at their desk and an intruder acting under their name.
    """

    def __init__(self, user_id: str) -> None:
        self._user_id = user_id

    def login_success(self, at: datetime, ip_address: str, device_id: str) -> EventDraft:
        return EventDraft(
            self._user_id, EventType.LOGIN_SUCCESS, at, ip_address, device_id, AUTHENTICATION
        )

    def login_failed(self, at: datetime, ip_address: str, device_id: str) -> EventDraft:
        return EventDraft(
            self._user_id,
            EventType.LOGIN_FAILED,
            at,
            ip_address,
            device_id,
            AUTHENTICATION,
            status=EventStatus.FAILED,
        )

    def file_access(
        self, at: datetime, ip_address: str, device_id: str, action: str, resource: str
    ) -> EventDraft:
        return EventDraft(
            self._user_id,
            EventType.FILE_ACCESS,
            at,
            ip_address,
            device_id,
            action,
            resource=resource,
        )

    def data_export(
        self,
        at: datetime,
        ip_address: str,
        device_id: str,
        resource: str,
        size_bytes: int,
    ) -> EventDraft:
        return EventDraft(
            self._user_id,
            EventType.DATA_EXPORT,
            at,
            ip_address,
            device_id,
            "export",
            resource=resource,
            size_bytes=size_bytes,
        )

    def privilege_change(
        self, at: datetime, ip_address: str, device_id: str, action: str, resource: str
    ) -> EventDraft:
        return EventDraft(
            self._user_id,
            EventType.PRIVILEGE_CHANGE,
            at,
            ip_address,
            device_id,
            action,
            resource=resource,
        )


def materialize(drafts: Sequence[EventDraft]) -> list[SecurityEvent]:
    """Sort drafts in time order and give them sequential ids."""
    ordered = sorted(drafts, key=lambda draft: (draft.timestamp, draft.user_id))
    return [
        SecurityEvent(event_id=f"evt_{number:06d}", **asdict(draft))
        for number, draft in enumerate(ordered, start=1)
    ]
