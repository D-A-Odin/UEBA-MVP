"""Helpers for typed, strict configuration sections."""

from __future__ import annotations

from dataclasses import MISSING, fields
from typing import Any, TypeVar

T = TypeVar("T")


def build_section(cls: type[T], data: Any) -> T:
    """Build a config section from a mapping.

    Unknown keys are rejected, so a typo in the YAML does not silently fall back
    to a default. Top-level lists become tuples.
    """
    if not isinstance(data, dict):
        raise ValueError(f"{cls.__name__}: expected a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - {field.name for field in fields(cls)})
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {unknown}")
    kwargs: dict[str, Any] = {}
    for field in fields(cls):
        if field.name in data:
            value = data[field.name]
            kwargs[field.name] = tuple(value) if isinstance(value, list) else value
        elif field.default is MISSING:
            raise ValueError(f"{cls.__name__}: missing key {field.name!r}")
    return cls(**kwargs)


def validate_section(section: str, config: Any) -> None:
    """Shared checks: rates and shares in [0, 1], ranges with a sane order of bounds."""
    for field in fields(config):
        value = getattr(config, field.name)
        if field.name.endswith(("_rate", "_share")) and not 0.0 <= value <= 1.0:
            raise ValueError(f"{section}.{field.name} must be in [0, 1], got {value}")
        if isinstance(value, tuple) and len(value) == 2 and value[0] > value[1]:
            raise ValueError(
                f"{section}.{field.name}: lower bound {value[0]} is above upper bound {value[1]}"
            )
