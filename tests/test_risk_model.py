from pathlib import Path

import pytest
import yaml

from ueba.domain.profile import RiskSensitivity
from ueba.pipeline.risk.config import (
    BEHAVIOURAL_FACTORS,
    CONTEXT_FACTORS,
    DEFAULT_ML_FEATURES,
    RiskConfig,
)
from ueba.pipeline.risk.model import Factor, FactorBag, RiskAssessment, RiskWeights, noisy_or

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "risk_model.yaml"


def load(**overrides) -> RiskConfig:
    """Load the shipped config with the given dotted-key overrides applied."""
    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    for key, value in overrides.items():
        section = data
        *parents, leaf = key.split(".")
        for parent in parents:
            section = section[parent]
        if value is ...:
            del section[leaf]
        else:
            section[leaf] = value
    return RiskConfig.from_dict(data)


# --- how factors combine -------------------------------------------------------


def test_noisy_or_of_a_single_factor_is_that_factor():
    assert noisy_or([]) == 0.0
    assert noisy_or([0.3]) == pytest.approx(0.3)
    assert noisy_or([0.3, 0.0, 0.0]) == pytest.approx(0.3)


def test_noisy_or_of_two_factors_is_less_than_their_sum():
    assert noisy_or([0.5, 0.5]) == pytest.approx(0.75)
    assert noisy_or([0.3, 0.3]) == pytest.approx(0.51)


def test_noisy_or_never_leaves_the_unit_interval():
    assert noisy_or([0.9, 0.9, 0.9, 0.9]) == pytest.approx(0.9999)
    assert noisy_or([1.0, 0.5]) == 1.0
    assert noisy_or([1.2, 0.3]) == 1.0


def test_weights_sum_to_one():
    assert RiskWeights(0.4, 0.35, 0.25).ml == 0.25

    with pytest.raises(ValueError, match="sum to 1"):
        RiskWeights(0.4, 0.4, 0.4)
    with pytest.raises(ValueError, match="weights.ml must be non-negative"):
        RiskWeights(0.5, 0.6, -0.1)


def test_weights_are_read_strictly():
    weights = RiskWeights.from_dict({"context": "0.4", "behavioural": 0.35, "ml": 0.25})

    assert (weights.context, weights.behavioural, weights.ml) == (0.4, 0.35, 0.25)

    with pytest.raises(ValueError, match=r"weights: missing \['ml'\]"):
        RiskWeights.from_dict({"context": 0.4, "behavioural": 0.6})
    with pytest.raises(ValueError, match=r"unknown keys \['isolation_forest'\]"):
        RiskWeights.from_dict(
            {"context": 0.4, "behavioural": 0.35, "ml": 0.25, "isolation_forest": 1.0}
        )


def test_a_factor_below_the_radar_is_left_out():
    bag = FactorBag("context")
    bag.add("faint", 0.9, strength=0.04)
    bag.add("disabled", 0.0, strength=1.0)

    assert bag.factors == []
    assert bag.score() == 0.0


def test_factors_of_one_component_overlap_instead_of_adding_up():
    bag = FactorBag("behavioural")
    bag.add("failed_logins", 0.9)
    bag.add("frequency_burst", 0.6, strength=0.5)

    assert bag.factors == [
        Factor("failed_logins", "behavioural", 1.0, 0.9),
        Factor("frequency_burst", "behavioural", 0.5, 0.3),
    ]
    assert bag.score() == pytest.approx(0.93)  # not 1.2


# --- the verdict on one event --------------------------------------------------


def assessment(score: float, threshold: float = 0.7) -> RiskAssessment:
    bag = FactorBag("context")
    bag.add("new_ip", 0.3)
    return RiskAssessment(
        score=score,
        threshold=threshold,
        context=score,
        behavioural=0.0,
        ml=0.0,
        contributions={"context": score, "behavioural": 0.0, "ml": 0.0},
        factors=tuple(bag.factors),
    )


def test_an_alert_is_an_event_at_or_above_the_threshold():
    assert assessment(0.7).is_alert
    assert not assessment(0.699999).is_alert
    assert assessment(0.6, threshold=0.6).is_alert


def test_the_assessment_explains_itself():
    payload = assessment(1 / 3).to_dict()

    assert set(payload) == {
        "score",
        "threshold",
        "is_alert",
        "components",
        "contributions",
        "factors",
    }
    assert payload["score"] == round(1 / 3, 6)
    assert payload["components"] == {
        "context": round(1 / 3, 6),
        "behavioural": 0.0,
        "ml": 0.0,
    }
    assert payload["factors"] == [
        {"name": "new_ip", "component": "context", "strength": 1.0, "standalone": 0.3}
    ]


# --- configuration -------------------------------------------------------------


def test_shipped_config_loads():
    config = load()

    assert (config.weights.context, config.weights.behavioural, config.weights.ml) == (
        0.4,
        0.35,
        0.25,
    )
    assert config.threshold == 0.6
    assert set(config.context.factors) == set(CONTEXT_FACTORS)
    assert set(config.behavioural.factors) == set(BEHAVIOURAL_FACTORS)
    assert set(config.context.sensitivity_multipliers) == {level.value for level in RiskSensitivity}
    assert config.ml.enabled
    assert config.ml.features == DEFAULT_ML_FEATURES


def test_the_ml_section_is_optional():
    config = load(ml=...)

    assert config.ml.enabled
    assert config.ml.features == DEFAULT_ML_FEATURES
    assert config.ml.training_label == "normal"


def test_multipliers_may_exceed_one_unlike_factor_weights():
    config = load(**{"context.sensitivity_multipliers.high": 1.5})

    assert config.context.sensitivity_multipliers["high"] == 1.5


def test_ml_features_are_read_as_a_tuple():
    config = load(**{"ml.features": ["is_new_ip", "log_size_bytes"]})

    assert config.ml.features == ("is_new_ip", "log_size_bytes")


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("threshold", 0, "threshold must be in"),
        ("threshold", 1.5, "threshold must be in"),
        ("threshold", "high", "could not convert"),
        ("weights.ml", 0.35, "sum to 1"),
        ("weights.ml", ..., "weights: missing"),
        ("context", ..., "missing keys"),
        ("context.privileged_boost", 0, "must be positive"),
        ("context.large_export_bytes", 0, "must be positive"),
        ("context.factors.new_ip", 1.5, "must be in"),
        ("context.factors.new_ip", ..., "missing keys"),
        ("context.factors.vpn", 0.2, "unknown keys"),
        ("context.sensitivity_multipliers.high", 0, "must be positive"),
        ("context.sensitivity_multipliers.high", ..., "missing keys"),
        ("context.sensitivity_multipliers", {"low": 1.0, "medium": 1.0}, "missing keys"),
        ("behavioural.factors", [0.5, 0.5], "expected a mapping"),
        ("behavioural.factors.failed_logins", 1.2, "must be in"),
        ("behavioural.failed_logins_full", 0, "at least 1"),
        ("behavioural.frequency_tau", 0, "must be positive"),
        ("behavioural.sequence_tau_minutes", -5, "must be positive"),
        ("behavioural.sensitive_streak_full", 0, "at least 1"),
        ("ml.features", ["is_new_ip", "gut_feeling"], "unknown features"),
        ("ml.features", [], "at least one"),
        ("ml.training_label", "attacks", "must be one of"),
        ("ml.training_window_days", -1, "non-negative"),
        ("ml.n_estimators", 0, "at least 1"),
        ("ml.max_samples", 1, "at least 2"),
        ("ml.low_quantile", 1.0, "low < high"),
        ("ml.trees", 100, "unknown keys"),
    ],
)
def test_invalid_values_are_rejected(key, value, message):
    with pytest.raises(ValueError, match=message):
        load(**{key: value})
