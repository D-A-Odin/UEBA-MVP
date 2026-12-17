from pathlib import Path

import numpy as np
import pytest
import yaml

from ueba.evaluation.config import EvaluationConfig, ThresholdGrid
from ueba.evaluation.metrics import metrics_at, ranking, spread
from ueba.evaluation.scenarios import judge, summarise_types
from ueba.evaluation.sweep import ThresholdSummary, recommend, summarise, summarise_sweep, sweep

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "evaluation.yaml"

ATTACK = np.array([True, True, False, False])


def load(**overrides) -> EvaluationConfig:
    """Load the shipped evaluation config with dotted-key overrides applied."""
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
    return EvaluationConfig.from_dict(data)


def summary(threshold: float, found: float, alarms: float) -> ThresholdSummary:
    """A summary in which only the detection and the false-alarm rate matter."""
    ones, none = spread([1.0]), spread([0.0])
    return ThresholdSummary(
        threshold=threshold,
        seeds=1,
        detection=spread([found]),
        precision=ones,
        recall=ones,
        f1=ones,
        false_alarm_rate=spread([alarms]),
        normal_alarms=none,
        anomaly_alarms=none,
    )


# --- configuration -------------------------------------------------------------


def test_shipped_config_loads():
    config = load()

    assert len(config.seeds) == 10 and len(config.holdout_seeds) == 5
    assert config.positive_class == "attack"
    assert config.thresholds.values == pytest.approx(
        (0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
    )
    assert config.thesis_range == (0.6, 0.8)
    assert config.max_false_alarm_rate == 0.001
    assert config.ml_feature_sets == (("compact", "default"), ("full", "all"))
    assert config.performance.batch_sizes == (1, 16, 64, 256, 1024)


@pytest.mark.parametrize(
    ("grid", "expected"),
    [
        (ThresholdGrid(0.6, 0.8, 0.05), (0.6, 0.65, 0.7, 0.75, 0.8)),
        (ThresholdGrid(0.3, 0.9, 0.1), (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)),
        (ThresholdGrid(0.7, 1.0, 0.15), (0.7, 0.85, 1.0)),
    ],
)
def test_the_grid_runs_from_low_to_high_both_included(grid, expected):
    assert grid.values == pytest.approx(expected)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("seeds", [], "at least one"),
        ("seeds", [42, 42], "must not repeat"),
        ("seeds", ..., "missing key"),
        ("holdout_seeds", [42], "must not take part"),
        ("positive_class", "anomaly", "must be one of"),
        ("thresholds", {"low": 0.9, "high": 0.4, "step": 0.05}, "expected 0 <= low < high <= 1"),
        ("thresholds", {"low": 0.4, "high": 0.9, "step": 0}, "must be positive"),
        ("thresholds", {"low": 0.4, "high": 0.9, "step": 1.0}, "not wider"),
        ("thesis_range", [0.8, 0.6], "thesis_range"),
        ("max_false_alarm_rate", 1.5, "must be in"),
        ("weights_step", 0.3, "must divide 1"),
        ("weights_step", 0, "must be in"),
        ("ml_feature_sets", {"compact": "gut"}, "unknown choices"),
        ("ml_feature_sets", {}, "at least one set"),
        ("performance.batch_sizes", [], "positive sizes"),
        ("performance.batch_sizes", [16, 16], "must not repeat"),
        ("performance.repeats", 0, "at least 1"),
        ("unknown_key", 1, "unknown keys"),
    ],
)
def test_invalid_values_are_rejected(key, value, message):
    with pytest.raises(ValueError, match=message):
        load(**{key: value})


def test_feature_sets_may_be_renamed_and_reduced():
    config = load(ml_feature_sets={"wide": "all"})

    assert config.ml_feature_sets == (("wide", "all"),)


# --- event-level metrics -------------------------------------------------------


def test_metrics_at_a_threshold():
    metrics = metrics_at(np.array([0.9, 0.8, 0.2, 0.7]), ATTACK, 0.7)

    assert (metrics.tp, metrics.fp, metrics.fn, metrics.tn) == (2, 1, 0, 1)
    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.recall == 1.0
    assert metrics.f1 == pytest.approx(0.8)
    assert metrics.false_positive_rate == 0.5
    assert metrics.false_negative_rate == 0.0


def test_the_threshold_itself_is_an_alert():
    assert metrics_at(np.array([0.7]), np.array([True]), 0.7).tp == 1


def test_nothing_to_take_a_share_of_is_zero_not_an_error():
    no_alerts = metrics_at(np.array([0.1, 0.1]), np.array([True, False]), 0.9)

    assert (no_alerts.precision, no_alerts.recall, no_alerts.f1) == (0.0, 0.0, 0.0)

    only_attacks = metrics_at(np.array([0.9, 0.1]), np.array([True, True]), 0.5)

    assert only_attacks.false_positive_rate == 0.0
    assert only_attacks.recall == 0.5


def test_ranking_of_a_perfect_and_of_a_useless_scorer():
    perfect = ranking(np.array([0.9, 0.8, 0.2, 0.1]), ATTACK)
    tied = ranking(np.array([0.5, 0.5, 0.5, 0.5]), ATTACK)

    assert (perfect.roc_auc, perfect.pr_auc, perfect.prevalence) == (1.0, 1.0, 0.5)
    assert tied.roc_auc == 0.5
    assert tied.pr_auc == pytest.approx(0.5)


def test_ranking_needs_both_classes():
    with pytest.raises(ValueError, match="both positive and negative"):
        ranking(np.array([0.5, 0.5]), np.array([True, True]))


def test_spread_over_seeds():
    wide, single = spread([1.0, 2.0, 3.0]), spread([5.0])

    assert (wide.mean, wide.std, wide.minimum, wide.maximum) == (2.0, 1.0, 1.0, 3.0)
    assert (single.mean, single.std, single.minimum, single.maximum) == (5.0, 0.0, 5.0, 5.0)


# --- scenarios -----------------------------------------------------------------


def test_a_scenario_is_found_by_any_of_its_events(make_scored):
    scored = make_scored(
        7,
        [
            (0.3, "normal", None),
            (0.2, "attack", "brute_force_1"),
            (0.9, "attack", "brute_force_1"),
            (0.95, "attack", "brute_force_1"),
            (0.1, "normal", None),
            (0.4, "attack", "insider_1"),
            (0.5, "attack", "insider_1"),
        ],
    )

    found, missed = judge(scored, 0.7)

    assert (found.scenario_id, found.attack_type, found.events, found.peak) == (
        "brute_force_1",
        "brute",
        3,
        0.95,
    )
    assert (found.first_alert, found.missed_events, found.delay) == (1, 1, 60.0)
    assert found.detected
    assert (missed.first_alert, missed.missed_events) == (None, 2)
    assert not missed.detected


def test_detection_is_averaged_per_seed(make_scored):
    def rows(second_found: bool) -> list[tuple[float, str, str | None]]:
        return [
            (0.9, "attack", "theft_1"),
            (0.9 if second_found else 0.1, "attack", "insider_1"),
            (0.0, "normal", None),
        ]

    types = summarise_types(
        [judge(make_scored(1, rows(False)), 0.7), judge(make_scored(2, rows(True)), 0.7)]
    )

    assert [found.attack_type for found in types] == ["theft", "insider"]
    assert types[0].detection.mean == 1.0
    assert types[1].detection.mean == 0.5
    # The missed scenario of the first seed takes no share in the delay: it has none.
    assert types[1].missed_events.mean == 0.0 and types[1].detection.minimum == 0.0
    assert types[0].delay.mean == 0.0


# --- the sweep and the choice ---------------------------------------------------


def test_sweep_rows_count_scenarios_by_their_peak(make_scored):
    scored = make_scored(
        1,
        [
            (0.05, "normal", None),
            (0.9, "anomaly", None),
            (0.2, "attack", "a_1"),
            (0.8, "attack", "b_1"),
            (0.5, "normal", None),
        ],
    )

    low, high = sweep(scored, [0.5, 0.9])

    assert [row.scenarios_found for row in (low, high)] == [1, 0]
    assert (low.metrics.tp, low.metrics.fp, low.metrics.fn) == (1, 2, 1)
    assert low.alarms == {"anomaly": 1, "normal": 1}
    assert high.alarms == {"anomaly": 1}


def test_summaries_average_over_seeds(make_scored):
    good = make_scored(1, [(0.9, "attack", "a_1"), (0.1, "normal", None)])
    bad = make_scored(2, [(0.2, "attack", "a_1"), (0.5, "normal", None)])

    (summary_of_two,) = summarise_sweep([*sweep(good, [0.7]), *sweep(bad, [0.7])], [0.7])

    assert summary_of_two.seeds == 2
    assert (summary_of_two.detection.mean, summary_of_two.detection.minimum) == (0.5, 0.0)
    assert summary_of_two.precision.mean == 0.5  # no alert on the second seed: precision 0
    assert summary_of_two.recall.mean == 0.5
    assert summary_of_two.false_alarm_rate.mean == 0.0


def test_rows_of_one_threshold_are_expected(make_scored):
    scored = make_scored(1, [(0.9, "attack", "a_1"), (0.1, "normal", None)])

    with pytest.raises(ValueError, match="one threshold"):
        summarise(sweep(scored, [0.5, 0.7]))


def test_the_recommended_threshold_is_the_highest_of_the_best_within_budget():
    summaries = [
        summary(0.5, found=1.0, alarms=1e-4),
        summary(0.6, found=1.0, alarms=1e-5),
        summary(0.7, found=0.9, alarms=0.0),
    ]

    assert recommend(summaries, max_false_alarm_rate=1e-3).threshold == 0.6
    assert recommend(summaries, max_false_alarm_rate=0.0).threshold == 0.7


def test_more_scenarios_found_beats_a_higher_threshold():
    summaries = [summary(0.5, found=1.0, alarms=0.0), summary(0.6, found=0.99, alarms=0.0)]

    assert recommend(summaries, max_false_alarm_rate=1e-3).threshold == 0.5


def test_no_threshold_within_budget_means_no_recommendation():
    assert recommend([summary(0.7, found=0.9, alarms=0.2)], max_false_alarm_rate=1e-3) is None
