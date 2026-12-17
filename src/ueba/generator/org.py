"""Organisation model: users, their behaviour baselines and the assets they normally use."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from random import Random

from ueba.domain.profile import RiskSensitivity, Role, UserProfile

from .config import BehaviourConfig, NetworksConfig, OrganisationConfig

WORK_DAYS = (0, 1, 2, 3, 4)
EVERY_DAY = (0, 1, 2, 3, 4, 5, 6)
SENSITIVITIES = (RiskSensitivity.LOW, RiskSensitivity.MEDIUM, RiskSensitivity.HIGH)
SENSITIVITY_WEIGHTS = (0.2, 0.6, 0.2)
NIGHT_OWL_START = (12, 14)
NIGHT_OWL_END = (21, 23)


@dataclass(frozen=True, slots=True)
class User:
    """A user plus everything the generator needs to imitate normal behaviour.

    ``profile`` is what the detector sees as the baseline; the rest describes
    how events are drawn around that baseline.
    """

    profile: UserProfile
    office_ips: tuple[str, ...]
    vpn_ip: str | None
    relogin_hour: int
    events_per_hour: float
    can_write: bool
    can_export: bool
    resources: tuple[str, ...]

    @property
    def user_id(self) -> str:
        return self.profile.user_id

    @property
    def is_service_account(self) -> bool:
        return self.profile.role is Role.SERVICE_ACCOUNT


@dataclass(frozen=True, slots=True)
class Organisation:
    users: dict[str, User]
    networks: NetworksConfig
    sensitive_resources: tuple[str, ...]

    def random_external_ip(self, rng: Random) -> str:
        """An address outside every corporate network: where intruders and travellers connect."""
        return random_host(rng.choice(self.networks.external), rng)

    def random_internal_ip(self, rng: Random) -> str:
        """An address inside the office or service networks: a host an intruder pivots through."""
        return random_host(rng.choice(self.networks.office + self.networks.services), rng)


def random_host(cidr: str, rng: Random) -> str:
    """A random host address of a network."""
    network = ipaddress.ip_network(cidr)
    offset = rng.randint(1, max(1, network.num_addresses - 2))
    return str(network.network_address + offset)


def _role_list(config: OrganisationConfig) -> list[Role]:
    admins = round(config.users * config.role_shares.get(Role.ADMIN, 0.0))
    services = round(config.users * config.role_shares.get(Role.SERVICE_ACCOUNT, 0.0))
    employees = config.users - admins - services
    if employees < 0:
        raise ValueError("organisation.users is too small for the given role_shares")
    return [Role.EMPLOYEE] * employees + [Role.ADMIN] * admins + [Role.SERVICE_ACCOUNT] * services


def _host_pool(cidrs: tuple[str, ...], rng: Random) -> list[str]:
    hosts: list[str] = []
    for cidr in cidrs:
        hosts.extend(str(host) for host in ipaddress.ip_network(cidr).hosts())
    rng.shuffle(hosts)
    return hosts


def _take(pool: list[str], network: str) -> str:
    if not pool:
        raise ValueError(f"networks.{network} is too small for organisation.users")
    return pool.pop()


def _human(
    number: int,
    role: Role,
    department: str,
    config: OrganisationConfig,
    behaviour: BehaviourConfig,
    pools: dict[str, list[str]],
    rng: Random,
) -> User:
    if rng.random() < behaviour.night_owls_share:
        start, end = rng.randint(*NIGHT_OWL_START), rng.randint(*NIGHT_OWL_END)
        relogin_hour = min(start + 3, 22)
    else:
        start, end = rng.randint(*behaviour.work_start), rng.randint(*behaviour.work_end)
        relogin_hour = rng.randint(13, 14)

    office_ips = (_take(pools["office"], "office"), _take(pools["office"], "office"))
    vpn_ip = _take(pools["vpn"], "vpn")
    devices = [f"dev_{number:03d}"]
    if rng.random() < behaviour.second_device_share:
        devices.append(f"dev_{number:03d}_m")
    can_write = role is Role.ADMIN or rng.random() < behaviour.writers_share
    can_export = role is Role.ADMIN or rng.random() < behaviour.exporters_share

    actions = ["authentication", "read_file"]
    if can_write:
        actions.append("write_file")
    if can_export:
        actions.append("export")
    if role is Role.ADMIN:
        actions += ["grant_role", "revoke_role"]

    resources = list(config.resources.by_department[department]) + list(config.resources.shared)
    if role is Role.ADMIN:
        resources += list(config.resources.sensitive)

    profile = UserProfile(
        user_id=f"user_{number:03d}",
        role=role,
        typical_login_hours=tuple(sorted({start, start + 1, relogin_hour})),
        known_ips=office_ips + (vpn_ip,),
        known_devices=tuple(devices),
        typical_actions=tuple(actions),
        risk_sensitivity=rng.choices(SENSITIVITIES, weights=SENSITIVITY_WEIGHTS, k=1)[0],
        work_hours=(start, end),
        work_days=WORK_DAYS,
        department=department,
    )
    return User(
        profile=profile,
        office_ips=office_ips,
        vpn_ip=vpn_ip,
        relogin_hour=relogin_hour,
        events_per_hour=rng.uniform(*behaviour.events_per_hour),
        can_write=can_write,
        can_export=can_export,
        resources=tuple(resources),
    )


def _service_account(
    number: int,
    department: str,
    config: OrganisationConfig,
    behaviour: BehaviourConfig,
    pool: list[str],
    rng: Random,
) -> User:
    batch_hour = rng.randint(*behaviour.service_batch_hour)
    ip_address = _take(pool, "services")
    profile = UserProfile(
        user_id=f"svc_{number:03d}",
        role=Role.SERVICE_ACCOUNT,
        typical_login_hours=(batch_hour,),
        known_ips=(ip_address,),
        known_devices=(f"srv_{number:03d}",),
        typical_actions=("authentication", "read_file", "write_file"),
        work_hours=(0, 24),
        work_days=EVERY_DAY,
        department=department,
    )
    resources = list(config.resources.by_department[department]) + list(config.resources.shared)
    return User(
        profile=profile,
        office_ips=(ip_address,),
        vpn_ip=None,
        relogin_hour=batch_hour,
        events_per_hour=0.0,
        can_write=True,
        can_export=False,
        resources=tuple(resources),
    )


def build_organisation(
    config: OrganisationConfig, behaviour: BehaviourConfig, rng: Random
) -> Organisation:
    users: dict[str, User] = {}
    roles = _role_list(config)
    rng.shuffle(roles)
    pools = {
        name: _host_pool(getattr(config.networks, name), rng)
        for name in ("office", "vpn", "services")
    }
    humans = services = 0
    for role in roles:
        department = rng.choice(config.departments)
        if role is Role.SERVICE_ACCOUNT:
            services += 1
            user = _service_account(services, department, config, behaviour, pools["services"], rng)
        else:
            humans += 1
            user = _human(humans, role, department, config, behaviour, pools, rng)
        users[user.user_id] = user
    return Organisation(users, config.networks, config.resources.sensitive)
