"""Baseline: what the detector knows before the stream starts."""

from __future__ import annotations

import ipaddress
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ueba.domain.profile import UserProfile

#: Network classes in the baseline file that belong to the organisation.
CORPORATE_NETWORKS = ("office", "vpn", "services")


@dataclass(slots=True)
class Baseline:
    """Profiles of all known users plus the environment they work in."""

    profiles: dict[str, UserProfile]
    corporate_networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]
    sensitive_resources: frozenset[str]
    _placeholders: dict[str, UserProfile] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Baseline:
        networks = tuple(
            ipaddress.ip_network(cidr)
            for name in CORPORATE_NETWORKS
            for cidr in data.get("networks", {}).get(name, ())
        )
        profiles = {user_id: UserProfile.from_dict(p) for user_id, p in data["users"].items()}
        return cls(profiles, networks, frozenset(data.get("sensitive_resources", ())))

    @classmethod
    def load(cls, path: str | Path) -> Baseline:
        with open(path, encoding="utf-8") as stream:
            return cls.from_dict(json.load(stream))

    def profile_for(self, user_id: str) -> UserProfile:
        """The user's profile, or a placeholder when the baseline does not know the user."""
        if user_id in self.profiles:
            return self.profiles[user_id]
        return self._placeholders.setdefault(user_id, UserProfile.unknown(user_id))

    @property
    def unknown_users(self) -> tuple[str, ...]:
        """Users seen in the stream that the baseline does not know, in order of appearance."""
        return tuple(self._placeholders)

    def is_corporate(self, ip_address: str) -> bool:
        """Whether an address belongs to one of the organisation's networks."""
        address = ipaddress.ip_address(ip_address)
        return any(address in network for network in self.corporate_networks)
