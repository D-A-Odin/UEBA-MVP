"""Generator configuration: a typed and strict view of ``configs/generator.yaml``."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from typing import Any

import yaml

from ueba.config import build_section, validate_section
from ueba.domain.profile import Role

ATTACK_TYPES = (
    "brute_force",
    "anomalous_login",
    "data_exfiltration",
    "privilege_escalation",
    "compromised_account",
    "insider_exfiltration",
)
ANOMALY_KINDS = ("night_login", "new_ip", "new_device", "unusual_action")


@dataclass(frozen=True, slots=True)
class PeriodConfig:
    start: date
    days: int

    def __post_init__(self) -> None:
        if self.days < 1:
            raise ValueError(f"period.days must be positive, got {self.days}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PeriodConfig:
        return build_section(
            cls,
            {**data, "start": date.fromisoformat(str(data["start"])), "days": int(data["days"])},
        )

    @property
    def dates(self) -> list[date]:
        """Calendar days of the simulated period."""
        return [self.start + timedelta(days=offset) for offset in range(self.days)]

    @property
    def end(self) -> datetime:
        """Exclusive end of the period."""
        return datetime.combine(self.start + timedelta(days=self.days), dtime(), tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class NetworksConfig:
    office: tuple[str, ...]
    vpn: tuple[str, ...]
    services: tuple[str, ...]
    external: tuple[str, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NetworksConfig:
        return build_section(cls, data)


@dataclass(frozen=True, slots=True)
class ResourcesConfig:
    shared: tuple[str, ...]
    by_department: dict[str, tuple[str, ...]]
    sensitive: tuple[str, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResourcesConfig:
        departments = {dept: tuple(paths) for dept, paths in data["by_department"].items()}
        return build_section(cls, {**data, "by_department": departments})


@dataclass(frozen=True, slots=True)
class OrganisationConfig:
    users: int
    role_shares: dict[Role, float]
    departments: tuple[str, ...]
    networks: NetworksConfig
    resources: ResourcesConfig

    def __post_init__(self) -> None:
        if self.users < 1:
            raise ValueError(f"organisation.users must be positive, got {self.users}")
        if abs(sum(self.role_shares.values()) - 1.0) > 1e-6:
            raise ValueError("organisation.role_shares must sum to 1")
        if set(self.departments) != set(self.resources.by_department):
            raise ValueError(
                "organisation.resources.by_department must list resources for every department"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrganisationConfig:
        rest = {key: value for key, value in data.items() if key not in ("networks", "resources")}
        rest["role_shares"] = {
            Role(role): float(share) for role, share in rest["role_shares"].items()
        }
        rest["networks"] = NetworksConfig.from_dict(data["networks"])
        rest["resources"] = ResourcesConfig.from_dict(data["resources"])
        return build_section(cls, rest)


@dataclass(frozen=True, slots=True)
class BehaviourConfig:
    work_start: tuple[int, int] = (8, 10)
    work_end: tuple[int, int] = (17, 19)
    night_owls_share: float = 0.10
    events_per_hour: tuple[int, int] = (4, 12)
    office_login_share: float = 0.85
    vpn_churn_share: float = 0.30  # VPN sessions that get an address the user never had before
    second_device_share: float = 0.30
    writers_share: float = 0.80
    exporters_share: float = 0.50
    typo_failure_rate: float = 0.02
    relogin_rate: float = 0.30
    weekend_work_rate: float = 0.02
    overtime_rate: float = 0.05
    write_share: float = 0.25
    export_share: float = 0.05
    admin_duty_rate: float = 0.01
    export_bytes: tuple[int, int] = (10_000, 5_000_000)
    service_batch_hour: tuple[int, int] = (1, 4)
    service_events_per_batch: tuple[int, int] = (3, 8)

    def __post_init__(self) -> None:
        validate_section("behaviour", self)
        if self.work_start[1] >= self.work_end[0]:
            raise ValueError("behaviour: work_start must end before work_end begins")


@dataclass(frozen=True, slots=True)
class AnomaliesConfig:
    per_day: float = 1.0
    kinds: tuple[str, ...] = ANOMALY_KINDS

    def __post_init__(self) -> None:
        unknown = sorted(set(self.kinds) - set(ANOMALY_KINDS))
        if unknown:
            raise ValueError(f"anomalies.kinds: unknown kinds {unknown}, expected {ANOMALY_KINDS}")
        if self.per_day < 0:
            raise ValueError(f"anomalies.per_day must be non-negative, got {self.per_day}")


@dataclass(frozen=True, slots=True)
class BruteForceConfig:
    attempts: tuple[int, int] = (8, 20)
    gap_seconds: tuple[int, int] = (5, 30)
    success_rate: float = 0.5
    night_share: float = 0.5

    def __post_init__(self) -> None:
        validate_section("attacks.brute_force", self)


@dataclass(frozen=True, slots=True)
class AnomalousLoginConfig:
    read_rate: float = 0.5

    def __post_init__(self) -> None:
        validate_section("attacks.anomalous_login", self)


@dataclass(frozen=True, slots=True)
class DataExfiltrationConfig:
    reads: tuple[int, int] = (3, 8)
    exports: tuple[int, int] = (1, 3)
    export_bytes: tuple[int, int] = (100_000_000, 5_000_000_000)
    night_share: float = 0.5

    def __post_init__(self) -> None:
        validate_section("attacks.data_exfiltration", self)


@dataclass(frozen=True, slots=True)
class PrivilegeEscalationConfig:
    admin_reads: tuple[int, int] = (2, 4)
    night_share: float = 0.3

    def __post_init__(self) -> None:
        validate_section("attacks.privilege_escalation", self)


@dataclass(frozen=True, slots=True)
class CompromisedAccountConfig:
    attempts: tuple[int, int] = (8, 15)
    reads: tuple[int, int] = (2, 5)
    exports: tuple[int, int] = (1, 2)
    export_bytes: tuple[int, int] = (100_000_000, 2_000_000_000)
    night_share: float = 0.5

    def __post_init__(self) -> None:
        validate_section("attacks.compromised_account", self)


@dataclass(frozen=True, slots=True)
class InsiderExfiltrationConfig:
    reads: tuple[int, int] = (3, 8)
    exports: tuple[int, int] = (1, 2)
    export_bytes: tuple[int, int] = (100_000_000, 2_000_000_000)
    night_share: float = 0.0  # an insider works under cover of the working day

    def __post_init__(self) -> None:
        validate_section("attacks.insider_exfiltration", self)


@dataclass(frozen=True, slots=True)
class AttacksConfig:
    counts: dict[str, int]
    brute_force: BruteForceConfig
    anomalous_login: AnomalousLoginConfig
    data_exfiltration: DataExfiltrationConfig
    privilege_escalation: PrivilegeEscalationConfig
    compromised_account: CompromisedAccountConfig
    insider_exfiltration: InsiderExfiltrationConfig

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AttacksConfig:
        unknown = sorted(set(data.get("counts", {})) - set(ATTACK_TYPES))
        if unknown:
            raise ValueError(
                f"attacks.counts: unknown attack types {unknown}, expected {ATTACK_TYPES}"
            )
        sections = {
            name: build_section(section, data.get(name, {}))
            for name, section in (
                ("brute_force", BruteForceConfig),
                ("anomalous_login", AnomalousLoginConfig),
                ("data_exfiltration", DataExfiltrationConfig),
                ("privilege_escalation", PrivilegeEscalationConfig),
                ("compromised_account", CompromisedAccountConfig),
                ("insider_exfiltration", InsiderExfiltrationConfig),
            )
        }
        counts = {name: int(data.get("counts", {}).get(name, 0)) for name in ATTACK_TYPES}
        if any(count < 0 for count in counts.values()):
            raise ValueError("attacks.counts must be non-negative")
        return build_section(cls, {"counts": counts, **sections})


@dataclass(frozen=True, slots=True)
class DriftConfig:
    """A change in the organisation that the baseline never learns of.

    day: the first day of the change, counted from 1; 0 switches the drift off.
    moved_share: the share of people who work from a new address range from that day on.
    new_office: the range they move to. Their profiles keep the old addresses.
    external: the range is missing from the network inventory as well, so the
        detector takes it for an outside address.
    shifted_share: the share of people whose working day starts ``shift_hours`` later.
    """

    day: int = 0
    moved_share: float = 0.0
    new_office: tuple[str, ...] = ()
    external: bool = False
    shifted_share: float = 0.0
    shift_hours: int = 0

    def __post_init__(self) -> None:
        for name in ("moved_share", "shifted_share"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"drift.{name} must be in [0, 1], got {getattr(self, name)}")
        if self.day < 0:
            raise ValueError(f"drift.day must be non-negative, got {self.day}")
        for cidr in self.new_office:
            ipaddress.ip_network(cidr)  # raises ValueError for a malformed range
        if not 0 <= self.shift_hours <= 12:
            raise ValueError(f"drift.shift_hours must be in [0, 12], got {self.shift_hours}")
        if self.day:
            if self.moved_share and not self.new_office:
                raise ValueError("drift.new_office must name the range people move to")
            if not self.moved_share and not self.shifted_share:
                raise ValueError("drift needs moved_share or shifted_share")


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    seed: int
    period: PeriodConfig
    organisation: OrganisationConfig
    behaviour: BehaviourConfig
    anomalies: AnomaliesConfig
    attacks: AttacksConfig
    drift: DriftConfig = DriftConfig()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeneratorConfig:
        if not isinstance(data, dict):
            raise ValueError("generator config: expected a mapping at the top level")
        missing = [key for key in ("seed", "period", "organisation") if key not in data]
        if missing:
            raise ValueError(f"GeneratorConfig: missing keys {missing}")
        # Sections with defaults are read with .get(), so that _build reports a
        # missing section instead of a bare KeyError.
        return build_section(
            cls,
            {
                "seed": int(data["seed"]),
                "period": PeriodConfig.from_dict(data["period"]),
                "organisation": OrganisationConfig.from_dict(data["organisation"]),
                "behaviour": build_section(BehaviourConfig, data.get("behaviour", {})),
                "anomalies": build_section(AnomaliesConfig, data.get("anomalies", {})),
                "attacks": AttacksConfig.from_dict(data.get("attacks", {})),
                "drift": build_section(DriftConfig, data.get("drift", {})),
            },
        )

    @classmethod
    def load(cls, path: str | Path) -> GeneratorConfig:
        with open(path, encoding="utf-8") as stream:
            return cls.from_dict(yaml.safe_load(stream))
