"""User behaviour profile: the baseline that deviations are measured against."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class Role(StrEnum):
    EMPLOYEE = "employee"
    ADMIN = "admin"
    SERVICE_ACCOUNT = "service_account"


class RiskSensitivity(StrEnum):
    """How strongly a profile reacts to deviations from its baseline."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


def _check_hours(value: tuple[int, ...]) -> None:
    if any(not 0 <= hour <= 23 for hour in value):
        raise ValueError(f"hours must be in [0, 23], got {value!r}")


@dataclass(frozen=True, slots=True)
class UserProfile:
    """Baseline of normal behaviour for one user.

    Simulation time is UTC and doubles as the organisation's local clock, so
    ``work_hours`` and ``typical_login_hours`` are expressed in UTC.
    """

    user_id: str
    role: Role
    typical_login_hours: tuple[int, ...]
    known_ips: tuple[str, ...]
    known_devices: tuple[str, ...]
    typical_actions: tuple[str, ...]
    risk_sensitivity: RiskSensitivity = RiskSensitivity.MEDIUM
    work_hours: tuple[int, int] = (9, 18)  # [start, end)
    work_days: tuple[int, ...] = (0, 1, 2, 3, 4)  # Monday..Friday, as in datetime.weekday()
    department: str = "general"

    def __post_init__(self) -> None:
        if not self.user_id:
            raise ValueError("user_id must be a non-empty string")
        if not 0 <= self.work_hours[0] < self.work_hours[1] <= 24:
            raise ValueError(
                f"work_hours must satisfy 0 <= start < end <= 24, got {self.work_hours!r}"
            )
        if any(not 0 <= day <= 6 for day in self.work_days):
            raise ValueError(f"work_days must be in [0, 6], got {self.work_days!r}")
        _check_hours(self.typical_login_hours)
        for ip in self.known_ips:
            ipaddress.ip_address(ip)  # raises ValueError for a malformed address

    @property
    def is_privileged(self) -> bool:
        return self.role is Role.ADMIN

    def is_work_time(self, ts: datetime) -> bool:
        return ts.weekday() in self.work_days and self.work_hours[0] <= ts.hour < self.work_hours[1]

    def is_known_ip(self, ip_address: str) -> bool:
        return ip_address in self.known_ips

    def is_known_device(self, device_id: str) -> bool:
        return device_id in self.known_devices

    def is_typical_action(self, action: str) -> bool:
        return action in self.typical_actions

    @classmethod
    def unknown(cls, user_id: str) -> UserProfile:
        """A placeholder for a user the baseline says nothing about.

        Every address, device and action of such a user counts as unseen, and
        only the default office hours count as working time.
        """
        return cls(
            user_id=user_id,
            role=Role.EMPLOYEE,
            typical_login_hours=(),
            known_ips=(),
            known_devices=(),
            typical_actions=(),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserProfile:
        """Build a profile from a JSON or YAML mapping."""
        return cls(
            user_id=data["user_id"],
            role=Role(data["role"]),
            typical_login_hours=tuple(data["typical_login_hours"]),
            known_ips=tuple(data["known_ips"]),
            known_devices=tuple(data["known_devices"]),
            typical_actions=tuple(data["typical_actions"]),
            risk_sensitivity=RiskSensitivity(data.get("risk_sensitivity", RiskSensitivity.MEDIUM)),
            work_hours=tuple(data.get("work_hours", (9, 18))),
            work_days=tuple(data.get("work_days", (0, 1, 2, 3, 4))),
            department=data.get("department", "general"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "role": self.role.value,
            "typical_login_hours": list(self.typical_login_hours),
            "known_ips": list(self.known_ips),
            "known_devices": list(self.known_devices),
            "typical_actions": list(self.typical_actions),
            "risk_sensitivity": self.risk_sensitivity.value,
            "work_hours": list(self.work_hours),
            "work_days": list(self.work_days),
            "department": self.department,
        }
