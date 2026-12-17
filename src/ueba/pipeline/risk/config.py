"""Risk model configuration: a typed and strict view of ``configs/risk_model.yaml``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ueba.config import build_section
from ueba.domain.profile import RiskSensitivity

from .ml import DEFAULT_ML_FEATURES, ML_FEATURES
from .model import RiskWeights

CONTEXT_FACTORS = (
    "outside_work_time",
    "new_ip",
    "new_device",
    "external_ip",
    "sensitive_resource",
    "sensitive_resource_privileged",
    "rare_action",
    "export",
    "privilege_change",
    "privilege_change_privileged",
    "large_export",
)
BEHAVIOURAL_FACTORS = (
    "failed_logins",
    "frequency_burst",
    "unusual_login_hour",
    "after_unfamiliar_login",
    "sensitive_streak",
)
TRAINING_LABELS = ("normal", "any")


def _exact_mapping(
    data: Any, name: str, section: str, keys: tuple[str, ...], *, unit_interval: bool = True
) -> dict[str, float]:
    """A mapping that must name every expected key and nothing else.

    Factor weights have to lie in [0, 1]; multipliers only have to be positive.
    """
    if not isinstance(data, dict):
        raise ValueError(f"{section}.{name}: expected a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - set(keys))
    missing = sorted(set(keys) - set(data))
    if unknown or missing:
        raise ValueError(f"{section}.{name}: unknown keys {unknown}, missing keys {missing}")
    mapping = {key: float(value) for key, value in data.items()}
    for key, value in mapping.items():
        if unit_interval and not 0.0 <= value <= 1.0:
            raise ValueError(f"{section}.{name}.{key} must be in [0, 1], got {value}")
        if not unit_interval and value <= 0:
            raise ValueError(f"{section}.{name}.{key} must be positive, got {value}")
    return mapping


@dataclass(frozen=True, slots=True)
class ContextConfig:
    factors: Mapping[str, float]
    sensitivity_multipliers: Mapping[str, float]
    privileged_boost: float
    large_export_bytes: int

    def __post_init__(self) -> None:
        if self.privileged_boost <= 0:
            raise ValueError(
                f"context.privileged_boost must be positive, got {self.privileged_boost}"
            )
        if self.large_export_bytes < 1:
            raise ValueError(
                f"context.large_export_bytes must be positive, got {self.large_export_bytes}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContextConfig:
        levels = tuple(level.value for level in RiskSensitivity)
        return cls(
            factors=_exact_mapping(data.get("factors"), "factors", "context", CONTEXT_FACTORS),
            sensitivity_multipliers=_exact_mapping(
                data.get("sensitivity_multipliers"),
                "sensitivity_multipliers",
                "context",
                levels,
                unit_interval=False,
            ),
            privileged_boost=float(data["privileged_boost"]),
            large_export_bytes=int(data["large_export_bytes"]),
        )


@dataclass(frozen=True, slots=True)
class BehaviouralConfig:
    factors: Mapping[str, float]
    failed_logins_full: int
    frequency_tau: float
    sequence_tau_minutes: float
    sensitive_streak_full: int

    def __post_init__(self) -> None:
        if self.failed_logins_full < 1:
            raise ValueError(
                f"behavioural.failed_logins_full must be at least 1, got {self.failed_logins_full}"
            )
        if self.frequency_tau <= 0:
            raise ValueError(
                f"behavioural.frequency_tau must be positive, got {self.frequency_tau}"
            )
        if self.sequence_tau_minutes <= 0:
            raise ValueError(
                "behavioural.sequence_tau_minutes must be positive, "
                f"got {self.sequence_tau_minutes}"
            )
        if self.sensitive_streak_full < 1:
            raise ValueError(
                "behavioural.sensitive_streak_full must be at least 1, "
                f"got {self.sensitive_streak_full}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BehaviouralConfig:
        data = {
            **data,
            "factors": _exact_mapping(
                data.get("factors"), "factors", "behavioural", BEHAVIOURAL_FACTORS
            ),
        }
        return build_section(cls, data)


@dataclass(frozen=True, slots=True)
class MLConfig:
    enabled: bool = True
    features: tuple[str, ...] = DEFAULT_ML_FEATURES
    training_window_days: int = 5
    training_label: str = "normal"  # normal: only events labelled normal train the model
    n_estimators: int = 200
    max_samples: int = 256
    seed: int = 42
    low_quantile: float = 0.95
    high_quantile: float = 1.0

    def __post_init__(self) -> None:
        unknown = sorted(set(self.features) - set(ML_FEATURES))
        if unknown:
            raise ValueError(
                f"ml.features: unknown features {unknown}, expected a subset of {ML_FEATURES}"
            )
        if not self.features:
            raise ValueError("ml.features must name at least one feature")
        if self.training_label not in TRAINING_LABELS:
            raise ValueError(
                f"ml.training_label must be one of {TRAINING_LABELS}, got {self.training_label!r}"
            )
        if self.training_window_days < 0:
            raise ValueError("ml.training_window_days must be non-negative")
        if self.n_estimators < 1 or self.max_samples < 2:
            raise ValueError("ml.n_estimators must be at least 1 and ml.max_samples at least 2")
        if not 0.0 <= self.low_quantile < self.high_quantile <= 1.0:
            raise ValueError(
                "ml.low_quantile and ml.high_quantile must satisfy 0 <= low < high <= 1, "
                f"got {self.low_quantile} and {self.high_quantile}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MLConfig:
        return build_section(cls, data)


@dataclass(frozen=True, slots=True)
class RiskConfig:
    weights: RiskWeights
    threshold: float
    context: ContextConfig
    behavioural: BehaviouralConfig
    ml: MLConfig

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RiskConfig:
        if not isinstance(data, dict):
            raise ValueError("risk model config: expected a mapping at the top level")
        missing = [
            key for key in ("weights", "threshold", "context", "behavioural") if key not in data
        ]
        if missing:
            raise ValueError(f"RiskConfig: missing keys {missing}")
        threshold = float(data["threshold"])
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        return cls(
            weights=RiskWeights.from_dict(data["weights"]),
            threshold=threshold,
            context=ContextConfig.from_dict(data["context"]),
            behavioural=BehaviouralConfig.from_dict(data["behavioural"]),
            ml=build_section(MLConfig, data.get("ml", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> RiskConfig:
        with open(path, encoding="utf-8") as stream:
            return cls.from_dict(yaml.safe_load(stream))
