"""The adaptive model: the weights follow the feedback, the profiles learn from it."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from ueba.domain.events import EventStatus, EventType, Label, SecurityEvent
from ueba.generator.config import GeneratorConfig
from ueba.generator.timeline import build_dataset
from ueba.pipeline.baseline import Baseline
from ueba.pipeline.learning import ProfileLearner, ProfileLearningConfig
from ueba.pipeline.risk.adaptation import (
    AdaptationConfig,
    WeightAdaptor,
    error_target,
    weight_target,
)
from ueba.pipeline.risk.config import RiskConfig
from ueba.pipeline.risk.model import RiskWeights, weight_grid
from ueba.pipeline.runner import RiskPipeline

ROOT = Path(__file__).resolve().parents[1]
RISK_CONFIG_PATH = ROOT / "configs" / "risk_model.yaml"
GENERATOR_CONFIG_PATH = ROOT / "configs" / "generator.yaml"

START = RiskWeights(0.4, 0.35, 0.25)
DELAY = timedelta(hours=24)
NOW = datetime(2026, 3, 10, 12, tzinfo=UTC)


def moment(day: int, hour: int = 10, minute: int = 0) -> datetime:
    """Monday 2026-03-02 plus ``day`` days."""
    return datetime(2026, 3, 2 + day, hour, minute, tzinfo=UTC)


def make_event(when: datetime, label: Label = Label.NORMAL, **fields) -> SecurityEvent:
    """An ordinary read at the office desk, unless overridden."""
    return SecurityEvent(
        event_id=fields.get("event_id", "evt_1"),
        user_id=fields.get("user_id", "user_001"),
        event_type=fields.get("event_type", EventType.FILE_ACCESS),
        timestamp=when,
        ip_address=fields.get("ip_address", "192.168.1.10"),
        device_id=fields.get("device_id", "dev_001"),
        action=fields.get("action", "read_file"),
        status=EventStatus.SUCCESS,
        resource=fields.get("resource", "shared/templates"),
        size_bytes=None,
        label=label,
        scenario_id="brute_force_01" if label is Label.ATTACK else None,
        attack_type="brute_force" if label is Label.ATTACK else None,
    )


def fed(adaptor: WeightAdaptor, when: datetime, attack: bool, *scores: float) -> None:
    adaptor.observe(make_event(when, Label.ATTACK if attack else Label.NORMAL), *scores)


def mixed_window(adaptor: WeightAdaptor, now: datetime) -> None:
    """Two attacks and two ordinary events an hour before the feedback is due."""
    first = now - DELAY - timedelta(hours=1)
    for index, (attack, scores) in enumerate(
        [
            (True, (0.9, 0.8, 0.9)),
            (True, (0.9, 0.8, 0.9)),
            (False, (0.1, 0.0, 0.1)),
            (False, (0.1, 0.0, 0.2)),
        ]
    ):
        fed(adaptor, first + timedelta(minutes=index), attack, *scores)


def triple(weights: RiskWeights) -> np.ndarray:
    return np.array([weights.context, weights.behavioural, weights.ml])


def grid_of(step: float) -> np.ndarray:
    """The grid of weights as rows of C, B and M."""
    return np.array([triple(item) for item in weight_grid(step)])


# --- the formula -----------------------------------------------------------------


#: The quality of C, B and M on the mixed window, by both measures, worked out
#: by hand: see ``component_quality`` for what they mean.
ACCURACY = np.array([0.9, 0.9, 0.875])
PRECISION = np.array([0.9, 1.0, 1.8 / 2.1])


def share(quality: np.ndarray) -> np.ndarray:
    """The shares of the quality, whatever the weights are now."""
    return quality / quality.sum()


def relative(quality: np.ndarray) -> np.ndarray:
    """The weights scaled by the quality, back to 1."""
    scaled = triple(START) * quality
    return scaled / scaled.sum()


@pytest.mark.parametrize(
    ("name", "step", "target"),
    [
        ("accuracy", "share", share(ACCURACY)),
        ("accuracy", "relative", relative(ACCURACY)),
        ("precision", "share", share(PRECISION)),
        ("precision", "relative", relative(PRECISION)),
    ],
)
def test_the_weights_take_a_step_towards_where_the_quality_points(name, step, target):
    adaptor = WeightAdaptor(AdaptationConfig(alpha=0.5, quality=name, step=step), START, 0.6)
    mixed_window(adaptor, NOW)

    moved = adaptor.update(NOW)

    assert moved is not None
    assert triple(moved) == pytest.approx(0.5 * triple(START) + 0.5 * target)
    assert adaptor.history[0].events == 4
    assert adaptor.history[0].quality == pytest.approx(
        ACCURACY if name == "accuracy" else PRECISION
    )


def test_the_weights_stay_a_convex_combination_however_the_quality_compares():
    adaptor = WeightAdaptor(AdaptationConfig(alpha=0.7), START, 0.6)
    for day in range(6):  # a component that fires on ordinary events only, more and more
        when = moment(day)
        fed(adaptor, when, False, 0.2, 0.9, 0.0)
        fed(adaptor, when + timedelta(minutes=1), False, 0.2, 0.9, 0.0)
        fed(adaptor, when + timedelta(minutes=2), True, 0.2, 0.5, 0.0)
        adaptor.update(when + DELAY + timedelta(hours=2))

    assert len(adaptor.history) == 6
    for update in adaptor.history:
        values = triple(update.weights)
        assert (values >= 0).all()
        assert values.sum() == pytest.approx(1.0)


def test_an_alpha_of_one_never_moves_the_weights():
    adaptor = WeightAdaptor(AdaptationConfig(alpha=1.0), START, 0.6)
    mixed_window(adaptor, NOW)

    assert adaptor.update(NOW) == START
    assert [update.weights for update in adaptor.history] == [START]


def test_the_relative_step_leaves_the_weights_alike_where_the_components_perform_alike():
    alike = np.array([0.8, 0.8, 0.8])
    assert weight_target(alike, triple(START), "relative") == pytest.approx(triple(START))

    one_better = np.array([0.7, 0.9, 0.7])
    moved = weight_target(one_better, triple(START), "relative")
    assert moved[1] > START.behavioural and moved[0] < START.context


# --- the feedback ----------------------------------------------------------------


def test_feedback_that_has_not_arrived_yet_is_left_alone():
    adaptor = WeightAdaptor(AdaptationConfig(), START, 0.6)
    fed(adaptor, NOW - timedelta(hours=23), True, 0.9, 0.8, 0.9)
    fed(adaptor, NOW - timedelta(hours=23, minutes=-1), False, 0.1, 0.0, 0.1)

    assert adaptor.update(NOW) is None
    assert adaptor.history == []
    assert adaptor.weights == START


def test_an_update_needs_attacks_and_ordinary_events():
    adaptor = WeightAdaptor(AdaptationConfig(), START, 0.6)
    for minute in range(4):
        fed(adaptor, NOW - DELAY - timedelta(minutes=30 - minute), True, 0.9, 0.8, 0.9)
    assert adaptor.update(NOW) is None

    adaptor = WeightAdaptor(AdaptationConfig(), START, 0.6)
    for minute in range(4):
        fed(adaptor, NOW - DELAY - timedelta(minutes=30 - minute), False, 0.1, 0.0, 0.1)
    assert adaptor.update(NOW) is None
    assert adaptor.history == []


def test_the_errors_step_takes_the_combination_with_the_fewest_errors():
    # Behaviour separates the attacks from the ordinary events; context and ML do not.
    scores = np.array([(0.3, 0.9, 0.3), (0.3, 0.9, 0.3), (1.0, 0.0, 1.0), (1.0, 0.0, 1.0)])
    attacks = np.array([True, True, False, False])
    grid = grid_of(0.5)
    current = triple(START)

    target = error_target(scores, attacks, current, 0.6, grid)

    assert list(target) == pytest.approx([0.5, 0.5, 0.0])  # no errors, and the nearest such
    assert (scores[attacks] @ current < 0.6).all()  # the weights in force miss both attacks
    assert (scores[~attacks] @ current >= 0.6).all()  # and flag the ordinary events


def test_the_errors_step_leaves_the_weights_alone_on_a_window_without_errors():
    scores = np.array([(0.9, 0.9, 0.9), (0.9, 0.9, 0.9), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])
    attacks = np.array([True, True, False, False])

    target = error_target(
        scores, attacks, triple(START), 0.6, grid_of(0.05)
    )  # the weights in force are on this grid

    assert list(target) == pytest.approx(list(triple(START)))


def test_the_errors_step_goes_through_the_same_formula():
    adaptor = WeightAdaptor(AdaptationConfig(step="errors", grid_step=0.5), START, 0.6)
    first = NOW - DELAY - timedelta(hours=1)
    for minute, (attack, scores) in enumerate([(True, (0.3, 0.9, 0.3)), (False, (1.0, 0.0, 1.0))]):
        fed(adaptor, first + timedelta(minutes=minute), attack, *scores)

    moved = adaptor.update(NOW)

    assert triple(moved) == pytest.approx(0.8 * triple(START) + 0.2 * np.array([0.5, 0.5, 0.0]))


@pytest.mark.parametrize(
    "settings",
    [
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"window_events": 0},
        {"feedback_delay": timedelta(hours=-1)},
        {"quality": "recall"},
        {"step": "guess"},
        {"grid_step": 0.3},
    ],
)
def test_the_config_rejects_what_it_cannot_work_with(settings):
    with pytest.raises(ValueError, match="adaptation."):
        AdaptationConfig(**settings)


# --- the stream ------------------------------------------------------------------


def lines_of(dataset) -> list[str]:
    return [json.dumps(event.to_dict(), ensure_ascii=False) for event in dataset.events]


def test_the_stream_with_fixed_weights_scores_what_the_batch_scores():
    dataset = build_dataset(GeneratorConfig.load(GENERATOR_CONFIG_PATH), seed=42)
    lines = lines_of(dataset)
    risk = RiskConfig.load(RISK_CONFIG_PATH)

    batch = RiskPipeline(Baseline.from_dict(dataset.baseline), risk).process_batch(lines)
    stream = RiskPipeline(Baseline.from_dict(dataset.baseline), risk).process_stream(
        lines, chunk=777
    )

    assert [item.risk.score for item in stream.scored] == pytest.approx(
        [item.risk.score for item in batch.scored]
    )
    assert stream.weights == [] and stream.profiles == []
    assert stream.training == batch.training


def test_an_alpha_of_one_leaves_the_scores_of_the_batch_unchanged(small_org, small_risk):
    dataset = build_dataset(small_org(), seed=42)
    lines = lines_of(dataset)
    risk = small_risk

    batch = RiskPipeline(Baseline.from_dict(dataset.baseline), risk).process_batch(lines)
    stream = RiskPipeline(Baseline.from_dict(dataset.baseline), risk).process_stream(
        lines, adaptation=AdaptationConfig(alpha=1.0), chunk=300
    )

    assert [item.risk.score for item in stream.scored] == pytest.approx(
        [item.risk.score for item in batch.scored]
    )


def test_no_correction_comes_earlier_than_the_feedback_delay(small_org, small_risk):
    dataset = build_dataset(small_org(), seed=42)
    risk = small_risk
    delay = timedelta(hours=25)

    run = RiskPipeline(Baseline.from_dict(dataset.baseline), risk).process_stream(
        lines_of(dataset), adaptation=AdaptationConfig(feedback_delay=delay), chunk=100
    )

    first = run.scored[0].event.timestamp
    assert run.weights  # the feedback did arrive at some point
    assert all(update.at >= first + delay for update in run.weights)
    assert all(sum(triple(update.weights)) == pytest.approx(1.0) for update in run.weights)


def test_the_stream_adapts_the_weights_and_puts_the_model_back_as_it_was(small_org, small_risk):
    dataset = build_dataset(small_org(), seed=42)
    risk = small_risk
    pipeline = RiskPipeline(Baseline.from_dict(dataset.baseline), risk)
    profiles = dict(pipeline.baseline.profiles)

    run = pipeline.process_stream(
        lines_of(dataset),
        adaptation=AdaptationConfig(),
        learning=ProfileLearningConfig(),
        chunk=100,
    )

    assert run.weights and run.profiles  # both learnt something along the way
    assert pipeline.engine.weights == risk.weights
    assert pipeline.baseline.profiles == profiles


def test_the_stream_rejects_an_empty_chunk(small_org, small_risk):
    pipeline = RiskPipeline(Baseline.from_dict(build_dataset(small_org()).baseline), small_risk)
    with pytest.raises(ValueError, match="chunk"):
        pipeline.process_stream(lines_of(build_dataset(small_org())), chunk=0)


# --- profile learning ------------------------------------------------------------


def learner(small_org, confirmations: int = 3) -> ProfileLearner:
    """A learner over a real baseline; its feedback arrives at once."""
    dataset = build_dataset(small_org(), seed=42)
    return ProfileLearner(
        Baseline.from_dict(dataset.baseline),
        ProfileLearningConfig(confirmations=confirmations, feedback_delay=timedelta(0)),
    )


def person(profile_learner: ProfileLearner) -> str:
    """A person with a working day, not a service account."""
    return next(
        user_id
        for user_id, profile in profile_learner.baseline.profiles.items()
        if profile.work_hours[0] > 0
    )


def test_a_new_address_becomes_known_after_enough_confirmations(small_org):
    profile_learner = learner(small_org, confirmations=3)
    user = person(profile_learner)
    fresh = "10.99.0.7"
    assert fresh not in profile_learner.baseline.profile_for(user).known_ips
    for index in range(2):
        profile_learner.observe(make_event(moment(0, minute=index), ip_address=fresh, user_id=user))
    assert profile_learner.update(moment(1)) == []
    assert fresh not in profile_learner.baseline.profile_for(user).known_ips

    profile_learner.observe(make_event(moment(0, minute=2), ip_address=fresh, user_id=user))

    changes = profile_learner.update(moment(1))
    assert [(change.user_id, change.addresses) for change in changes] == [(user, (fresh,))]
    assert fresh in profile_learner.baseline.profile_for(user).known_ips
    assert [change.user_id for change in profile_learner.history] == [user]


def test_attacks_and_anomalies_teach_nothing(small_org):
    profile_learner = learner(small_org)
    user = person(profile_learner)
    fresh = "10.99.0.8"
    for index in range(5):
        profile_learner.observe(
            make_event(moment(0, minute=index), ip_address=fresh, user_id=user, label=Label.ATTACK)
        )
        profile_learner.observe(
            make_event(
                moment(0, minute=index), ip_address="10.99.0.9", user_id=user, label=Label.ANOMALY
            )
        )

    assert profile_learner.update(moment(1)) == []
    assert profile_learner.history == []


def test_working_hours_grow_around_confirmed_events_outside_them(small_org):
    profile_learner = learner(small_org)
    user = person(profile_learner)
    own = profile_learner.baseline.profile_for(user).known_ips[0]
    before = profile_learner.baseline.profile_for(user).work_hours

    for index in range(3):  # in the evening, after the profile's working day
        profile_learner.observe(
            make_event(moment(0, hour=22, minute=index), user_id=user, ip_address=own)
        )

    (change,) = profile_learner.update(moment(1))
    assert change.addresses == ()  # a known address teaches nothing new
    assert change.work_hours == (before[0], 23)
    assert profile_learner.baseline.profile_for(user).work_hours == (before[0], 23)

    profile_learner.restore()
    assert profile_learner.baseline.profile_for(user).work_hours == before


def test_a_confirmed_login_teaches_its_hour(small_org):
    profile_learner = learner(small_org)
    user = person(profile_learner)
    known = profile_learner.baseline.profile_for(user).typical_login_hours

    profile_learner.observe(
        make_event(
            moment(0, hour=23),
            user_id=user,
            event_type=EventType.LOGIN_SUCCESS,
            action="authentication",
        )
    )

    (change,) = profile_learner.update(moment(1))
    assert change.login_hours == (23,)
    assert profile_learner.baseline.profile_for(user).typical_login_hours == tuple(
        sorted((*known, 23))
    )


@pytest.mark.parametrize(
    "settings",
    [{"window_events": 0}, {"confirmations": 0}, {"feedback_delay": timedelta(hours=-1)}],
)
def test_the_learning_config_rejects_what_it_cannot_work_with(settings):
    with pytest.raises(ValueError, match="learning."):
        ProfileLearningConfig(**settings)
