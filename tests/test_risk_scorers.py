import math
import random
from math import exp
from pathlib import Path

import joblib
import pytest

from ueba.domain.profile import RiskSensitivity
from ueba.pipeline.features import Features
from ueba.pipeline.risk.behavioural import BehaviouralScorer
from ueba.pipeline.risk.config import CONTEXT_FACTORS, ContextConfig, RiskConfig
from ueba.pipeline.risk.context import ContextualScorer
from ueba.pipeline.risk.ml import (
    DEFAULT_ML_FEATURES,
    ENCODERS,
    ML_FEATURES,
    IsolationForestScorer,
    SilentScorer,
)
from ueba.pipeline.risk.model import Factor

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "risk_model.yaml"

MEDIUM = RiskSensitivity.MEDIUM

#: An ordinary file read by an ordinary user in the middle of a working day.
QUIET = {
    "login_hour": 10,
    "is_work_time": 1,
    "failed_login_count_10m": 0,
    "is_new_ip": 0,
    "is_new_device": 0,
    "event_frequency_1h": 4,
    "frequency_ratio": 1.0,
    "privileged_user": 0,
    "event_type": "file_access",
    "is_unusual_login_hour": 0,
    "is_rare_action": 0,
    "is_sensitive_resource": 0,
    "is_external_ip": 0,
    "size_bytes": 0,
    "minutes_since_unfamiliar_login": -1,
    "sensitive_access_count_30m": 0,
}


def features(**overrides) -> Features:
    return Features(**{**QUIET, **overrides})


def ordinary_traffic(count: int) -> list[Features]:
    """Working-day traffic with natural scatter: the forest's idea of normal."""
    rng = random.Random(7)
    traffic = []
    for _ in range(count):
        export = rng.random() < 0.2
        traffic.append(
            features(
                login_hour=rng.randint(9, 17),
                event_frequency_1h=rng.randint(2, 12),
                frequency_ratio=rng.uniform(0.6, 1.4),
                is_new_ip=int(rng.random() < 0.05),
                is_sensitive_resource=int(rng.random() < 0.1),
                event_type="data_export" if export else "file_access",
                size_bytes=rng.randint(1, 3000) if export else 0,
            )
        )
    return traffic


@pytest.fixture(scope="module")
def config() -> RiskConfig:
    """The shipped risk model: its weights are the numbers these tests expect."""
    return RiskConfig.load(CONFIG_PATH)


# --- context -------------------------------------------------------------------


def test_an_ordinary_event_has_nothing_against_it(config):
    assert ContextualScorer(config.context).score(features(), MEDIUM) == (0.0, [])


@pytest.mark.parametrize(
    ("trigger", "name", "weight"),
    [
        ({"is_work_time": 0}, "outside_work_time", 0.30),
        ({"is_new_ip": 1}, "new_ip", 0.30),
        ({"is_new_device": 1}, "new_device", 0.35),
        ({"is_external_ip": 1}, "external_ip", 0.25),
        ({"is_sensitive_resource": 1}, "sensitive_resource", 0.30),
        ({"is_rare_action": 1}, "rare_action", 0.25),
        ({"event_type": "data_export"}, "export", 0.10),
        ({"event_type": "privilege_change"}, "privilege_change", 0.70),
        ({"size_bytes": 60_000_000}, "large_export", 0.50),
    ],
)
def test_every_context_factor_fires_on_its_own_trigger(config, trigger, name, weight):
    score, factors = ContextualScorer(config.context).score(features(**trigger), MEDIUM)

    assert factors == [Factor(name, "context", 1.0, weight)]
    assert score == pytest.approx(weight)


def test_simultaneous_factors_do_not_add_up(config):
    deviation = features(is_work_time=0, is_new_ip=1, is_external_ip=1)

    score, factors = ContextualScorer(config.context).score(deviation, MEDIUM)

    assert [factor.name for factor in factors] == ["outside_work_time", "new_ip", "external_ip"]
    assert score == pytest.approx(1 - 0.7 * 0.7 * 0.75)  # 0.63, not 0.85


def test_a_large_export_starts_one_byte_above_the_limit(config):
    scorer = ContextualScorer(config.context)
    limit = config.context.large_export_bytes

    assert scorer.score(features(size_bytes=limit), MEDIUM) == (0.0, [])
    huge = features(size_bytes=limit + 1)
    assert scorer.score(huge, MEDIUM)[0] == pytest.approx(0.5)


def test_sensitive_resources_are_routine_for_administrators(config):
    scorer = ContextualScorer(config.context)
    read = features(is_sensitive_resource=1)

    staff_score, staff_factors = scorer.score(read, MEDIUM)
    admin_score, admin_factors = scorer.score(
        features(is_sensitive_resource=1, privileged_user=1), MEDIUM
    )

    assert staff_score == pytest.approx(0.30)
    assert staff_factors == [Factor("sensitive_resource", "context", 1.0, 0.30)]
    assert admin_factors == [Factor("sensitive_resource", "context", 1.0, 0.10)]
    assert admin_score == pytest.approx(
        0.115
    )  # the factor is softer, the privileged account stricter


def test_role_changes_are_critical_only_for_ordinary_users(config):
    scorer = ContextualScorer(config.context)

    staff = scorer.score(features(event_type="privilege_change"), MEDIUM)[0]
    admin = scorer.score(features(event_type="privilege_change", privileged_user=1), MEDIUM)[0]

    assert staff == pytest.approx(0.70)
    assert admin == pytest.approx(0.115)


@pytest.mark.parametrize(
    ("sensitivity", "expected"),
    [(RiskSensitivity.LOW, 0.27), (MEDIUM, 0.30), (RiskSensitivity.HIGH, 0.33)],
)
def test_the_profile_sensitivity_scales_the_context(config, sensitivity, expected):
    scorer = ContextualScorer(config.context)

    assert scorer.score(features(is_new_ip=1), sensitivity)[0] == pytest.approx(expected)
    assert scorer.score(features(), sensitivity) == (0.0, [])  # nothing to scale


def test_a_deviation_of_a_privileged_account_weighs_more(config):
    scorer = ContextualScorer(config.context)
    admin = features(is_new_ip=1, privileged_user=1)

    score, factors = scorer.score(admin, MEDIUM)
    assert score == pytest.approx(0.345)
    assert factors == [Factor("new_ip", "context", 1.0, 0.30)]  # listed unscaled
    assert scorer.score(admin, RiskSensitivity.HIGH)[0] == pytest.approx(0.30 * 1.1 * 1.15)


def test_the_context_score_never_exceeds_one():
    everything = ContextConfig(
        factors=dict.fromkeys(CONTEXT_FACTORS, 1.0),
        sensitivity_multipliers={"low": 1.0, "medium": 1.0, "high": 1.0},
        privileged_boost=3.0,
        large_export_bytes=1,
    )
    worst_case = features(
        is_work_time=0,
        is_new_ip=1,
        is_new_device=1,
        is_external_ip=1,
        is_sensitive_resource=1,
        is_rare_action=1,
        event_type="privilege_change",
        size_bytes=10**9,
        privileged_user=1,
    )

    score, factors = ContextualScorer(everything).score(worst_case, RiskSensitivity.HIGH)

    assert score == 1.0
    assert len(factors) == 8


# --- behaviour -----------------------------------------------------------------


def test_an_uneventful_history_scores_zero(config):
    assert BehaviouralScorer(config.behavioural).score(features()) == (0.0, [])


def test_failed_logins_strengthen_with_every_attempt(config):
    scorer = BehaviouralScorer(config.behavioural)
    scores = [scorer.score(features(failed_login_count_10m=count))[0] for count in range(1, 8)]

    assert scores == pytest.approx([0.9 * min(count / 5, 1.0) for count in range(1, 8)])
    assert scores[0] < 0.2  # one failure is a typo...
    assert scores[4] == pytest.approx(0.9)  # ...the fifth is already a break-in


def test_only_a_load_above_the_usual_one_is_a_burst(config):
    scorer = BehaviouralScorer(config.behavioural)

    assert scorer.score(features(frequency_ratio=0.5)) == (0.0, [])
    one_and_a_half = scorer.score(features(frequency_ratio=2.5))[0]
    assert one_and_a_half == pytest.approx(0.6 * (1 - exp(-1)))
    assert scorer.score(features(frequency_ratio=31))[0] == pytest.approx(0.6, abs=1e-4)


def test_the_link_to_an_unfamiliar_login_fades_within_hours(config):
    scorer = BehaviouralScorer(config.behavioural)
    link = [
        scorer.score(features(minutes_since_unfamiliar_login=minutes))[0]
        for minutes in (-1, 0, 60, 240)
    ]

    assert link == pytest.approx([0.0, 0.7, 0.7 * exp(-1), 0.0])  # four hours later: forgotten


def test_sensitive_streaks_suspicion_for_ordinary_users_only(config):
    scorer = BehaviouralScorer(config.behavioural)
    streak = [scorer.score(features(sensitive_access_count_30m=count))[0] for count in (1, 2, 3, 7)]

    assert streak == pytest.approx([0.7 / 3, 0.7 * 2 / 3, 0.7, 0.7])
    routine = features(sensitive_access_count_30m=7, privileged_user=1)
    assert scorer.score(routine) == (0.0, [])  # administrators read sensitive files daily


def test_unusual_login_hour_is_all_or_nothing(config):
    score, factors = BehaviouralScorer(config.behavioural).score(features(is_unusual_login_hour=1))

    assert score == 0.5
    assert factors == [Factor("unusual_login_hour", "behavioural", 1.0, 0.5)]


def test_brute_force_combines_failed_logins_with_a_burst(config):
    storm = features(failed_login_count_10m=5, frequency_ratio=10)

    score, factors = BehaviouralScorer(config.behavioural).score(storm)

    assert [factor.name for factor in factors] == ["failed_logins", "frequency_burst"]
    assert score == pytest.approx(1 - (1 - 0.9) * (1 - 0.6 * (1 - exp(-9 / 1.5))))


# --- ML ------------------------------------------------------------------------


def test_the_silent_scorer_scores_nothing():
    scorer = SilentScorer()
    traffic = ordinary_traffic(3)

    assert scorer.score(traffic[0]) == 0.0
    assert scorer.score_many(traffic) == [0.0, 0.0, 0.0]


def test_an_untrained_forest_refuses_to_score_or_save(config):
    scorer = IsolationForestScorer(config.ml)

    with pytest.raises(RuntimeError, match="not trained"):
        scorer.score(features())
    with pytest.raises(RuntimeError, match="not trained"):
        scorer.score_many(ordinary_traffic(3))
    with pytest.raises(RuntimeError, match="nothing to save"):
        scorer.save("unused.joblib")
    assert not scorer.trained


def test_an_empty_batch_needs_no_model(config):
    assert IsolationForestScorer(config.ml).score_many([]) == []


def test_training_needs_more_than_one_event(config):
    with pytest.raises(ValueError, match="at least two"):
        IsolationForestScorer(config.ml).fit([features()])


def test_ordinary_traffic_maps_onto_zero_and_its_oddest_member_onto_one(config):
    scorer = IsolationForestScorer(config.ml)
    traffic = ordinary_traffic(300)
    scorer.fit(traffic)

    scores = scorer.score_many(traffic)

    assert scorer.trained
    assert sum(score == 0.0 for score in scores) >= 0.95 * len(traffic)  # the low quantile
    assert max(scores) == pytest.approx(1.0)  # the high quantile
    assert min(scores) >= 0.0


def test_an_event_far_from_anything_seen_is_as_anomalous_as_it_gets(config):
    scorer = IsolationForestScorer(config.ml)
    scorer.fit(ordinary_traffic(300))
    stranger = features(
        login_hour=3,
        is_work_time=0,
        failed_login_count_10m=30,
        event_frequency_1h=400,
        frequency_ratio=50,
        is_new_ip=1,
        is_new_device=1,
        is_sensitive_resource=1,
        size_bytes=10**9,
    )

    assert scorer.score(stranger) == pytest.approx(1.0)


def test_one_by_one_and_in_a_batch_give_the_same_scores(config):
    scorer = IsolationForestScorer(config.ml)
    training = ordinary_traffic(300)
    scorer.fit(training)
    scores = scorer.score_many(training)
    odd = [item for item, score in zip(training, scores, strict=True) if 0.0 < score < 1.0][:5]

    assert len(odd) == 5  # the comparison is worth something only on interior scores
    assert scorer.score_many(odd) == pytest.approx([scorer.score(item) for item in odd])


def test_a_trained_forest_survives_a_round_trip_through_disk(config, tmp_path):
    scorer = IsolationForestScorer(config.ml)
    training = ordinary_traffic(300)
    scorer.fit(training)
    path = tmp_path / "forest.joblib"
    scorer.save(path)

    loaded = IsolationForestScorer.load(path)

    assert loaded.trained
    assert loaded.score_many(training) == pytest.approx(scorer.score_many(training))

    joblib.dump({"not": "a scorer"}, path)
    with pytest.raises(ValueError, match="does not contain an IsolationForestScorer"):
        IsolationForestScorer.load(path)


def test_every_ml_feature_is_computable_from_the_features():
    assert set(DEFAULT_ML_FEATURES) <= set(ML_FEATURES) == set(ENCODERS)
    loud = features(
        login_hour=23,
        is_work_time=0,
        is_new_ip=1,
        is_new_device=1,
        is_sensitive_resource=1,
        is_external_ip=1,
        is_unusual_login_hour=1,
        is_rare_action=1,
        privileged_user=1,
        size_bytes=10**12,
        minutes_since_unfamiliar_login=17,
        event_type="privilege_change",
    )

    for item in (features(), loud):
        assert all(math.isfinite(encode(item)) for encode in ENCODERS.values())
