"""The experiment as a whole: the searches, the timings, the report and the command."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ueba.cli import main
from ueba.evaluation.ablation import ablate, component_scores
from ueba.evaluation.config import EvaluationConfig, PerformanceConfig
from ueba.evaluation.experiment import Evaluation, at_threshold, evaluate, score_seed
from ueba.evaluation.report import write_report
from ueba.evaluation.scored import collect
from ueba.evaluation.weights import search_weights
from ueba.generator.config import GeneratorConfig
from ueba.generator.timeline import build_dataset, write_dataset
from ueba.pipeline.risk.config import RiskConfig
from ueba.pipeline.risk.model import RiskWeights, weight_grid
from ueba.pipeline.runner import score_file

ROOT = Path(__file__).resolve().parents[1]
RISK_CONFIG_PATH = ROOT / "configs" / "risk_model.yaml"
GENERATOR_CONFIG_PATH = ROOT / "configs" / "generator.yaml"

#: Five thresholds, just wide enough to see the rule choose.
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
BUDGET = 1e-3
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def quick(**overrides) -> EvaluationConfig:
    """A run of seconds, not minutes."""
    small = PerformanceConfig(
        batch_sizes=(1, 64), events_per_batch_size=200, events_one_by_one=20, repeats=1
    )
    return EvaluationConfig(seeds=(42, 1), holdout_seeds=(7,), performance=small, **overrides)


@pytest.fixture(scope="module")
def small() -> Evaluation:
    return evaluate(
        quick(), RiskConfig.load(RISK_CONFIG_PATH), GeneratorConfig.load(GENERATOR_CONFIG_PATH)
    )


# --- what is measured is what generate and run produce -------------------------


def test_the_experiment_scores_what_generate_and_run_score(tmp_path):
    generator = GeneratorConfig.load(GENERATOR_CONFIG_PATH)
    risk = RiskConfig.load(RISK_CONFIG_PATH)
    paths = write_dataset(build_dataset(generator, seed=42), tmp_path)

    from_files = collect(
        score_file(paths["dataset"], paths["baseline"], RISK_CONFIG_PATH, tmp_path / "out.jsonl"),
        42,
        "attack",
    )
    in_memory = score_seed(generator, risk, 42, "attack")

    assert np.array_equal(from_files.scores, in_memory.scores)
    assert np.array_equal(from_files.labels, in_memory.labels)
    assert [group.scenario_id for group in from_files.groups] == [
        group.scenario_id for group in in_memory.groups
    ]


# --- the choice of the threshold -----------------------------------------------


def test_the_recommended_threshold_follows_the_rule(small):
    assert small.recommended.threshold == 0.6  # the shipped threshold: nothing to change
    assert small.recommended.detection.mean == 1.0  # every scenario on both seeds
    assert small.at_shipped.threshold == 0.6
    assert small.operating == 0.6
    assert [summary.threshold for summary in small.summaries] == pytest.approx(small.thresholds)


def test_the_holdout_seeds_only_check_the_choice(small):
    assert [scored.seed for scored in small.holdout] == [7]

    at_recommended = small.holdout_at_recommended

    assert at_recommended.threshold == 0.6
    assert at_recommended.detection.minimum == 1.0
    assert len(small.holdout_summaries) == len(small.summaries)


def test_every_scenario_is_judged_and_grouped_by_type(small):
    assert [len(verdicts) for verdicts in small.verdicts] == [32, 32]
    assert all(verdict.detected for verdict in small.verdicts[0])

    types = {found.attack_type: found for found in small.types}

    assert len(types) == 6
    assert all(found.detection.mean == 1.0 for found in types.values())
    assert types["anomalous_login"].missed_events.mean == 0.0  # the login itself alerts


def test_a_run_without_holdout_seeds_leaves_their_columns_empty(tmp_path):
    result = evaluate(
        replace(quick(), holdout_seeds=(), ml_feature_sets=(("compact", "default"),)),
        RiskConfig.load(RISK_CONFIG_PATH),
        GeneratorConfig.load(GENERATOR_CONFIG_PATH),
    )

    assert result.holdout == [] and result.holdout_summaries == []
    assert result.holdout_at_shipped is None and result.holdout_at_recommended is None
    assert result.feature_sets[0].holdout is None
    assert result.best_weights is not None and result.holdout_best_weights is None


# --- sets of ML features -------------------------------------------------------


def test_the_feature_sets_are_judged_by_the_same_rule(small):
    by_name = {result.name: result for result in small.feature_sets}

    assert set(by_name) == {"compact", "full"}
    assert len(by_name["compact"].features) == 8 and len(by_name["full"].features) == 20
    for result in small.feature_sets:
        assert result.recommended is not None
        assert (
            result.holdout is not None and result.holdout.threshold == result.recommended.threshold
        )
    assert small.chosen_feature_set in by_name


# --- components and weights ----------------------------------------------------


def test_component_scores_scale_their_weights_to_one(make_scored):
    scored = make_scored(1, [(0.0, "normal", None)], components=[(0.5, 0.25, 1.0)])
    weights = RiskWeights(0.4, 0.35, 0.25)

    assert component_scores(scored, weights, ("context",)) == pytest.approx([0.5])
    assert component_scores(scored, weights, ("context", "ml")) == pytest.approx([0.45 / 0.65])
    assert component_scores(scored, weights, ("context", "behavioural", "ml")) == pytest.approx(
        [0.2 + 0.0875 + 0.25]
    )
    zero_context = RiskWeights(0.0, 0.3, 0.7)
    assert component_scores(scored, zero_context, ("context",)) == pytest.approx([0.0])


def informative_behaviour() -> list[tuple[float, float, float]]:
    """Attacks stand out in the behaviour only.

    Half of the ordinary events look bad to the context rules, so a model that
    trusts the rules more than the behaviour misses every attack.
    """
    components = []
    for index in range(40):
        noisy_context = 0.95 if index % 2 else 0.0
        components.append((noisy_context, 0.2 * (index % 3) / 2, 0.0))  # ordinary
        if index % 10 == 0:
            components.append((0.0, 0.9, 0.0))  # an attack
    return components


def test_the_weights_search_finds_the_informative_component(make_scored):
    components = informative_behaviour()
    rows = [
        (0.0, "attack" if b == 0.9 else "normal", f"attack_{index // 10}" if b == 0.9 else None)
        for index, (_, b, _) in enumerate(components)
    ]
    scored = make_scored(3, rows, components)

    best = search_weights([scored], weight_grid(0.05), THRESHOLDS, BUDGET)[0]

    assert (best.weights.context, best.weights.behavioural, best.weights.ml) == (0.0, 1.0, 0.0)
    assert best.recommended.threshold == 0.9 and best.recommended.detection.mean == 1.0


def test_the_weight_grid_covers_every_combination():
    coarse, fine = weight_grid(0.5), weight_grid(0.05)

    assert len(coarse) == 6 and len(fine) == 231
    assert all(
        pytest.approx(1.0) == weights.context + weights.behavioural + weights.ml for weights in fine
    )


def test_the_ablation_names_every_combination(make_scored):
    components = informative_behaviour()
    rows = [
        (0.0, "attack" if b == 0.9 else "normal", f"attack_{index // 10}" if b == 0.9 else None)
        for index, (_, b, _) in enumerate(components)
    ]
    scored = make_scored(3, rows, components)

    rows_by_variant = ablate([scored], RiskWeights(0.4, 0.35, 0.25), THRESHOLDS, BUDGET)

    assert [row.variant for row in rows_by_variant] == ["C", "B", "M", "C+B", "C+B+M"]
    assert rows_by_variant[1].roc_auc.mean == 1.0  # the behaviour separates the classes
    assert rows_by_variant[0].roc_auc.mean < 0.5  # the rules point the wrong way
    behaviour = rows_by_variant[1]
    assert (behaviour.recommended.threshold, behaviour.recommended.detection.mean) == (0.9, 1.0)
    # The shipped weights bury the informative component under the noisy one.
    assert rows_by_variant[4].recommended.detection.mean == 0.0


def test_the_shipped_weights_are_found_inside_the_grid(small):
    shipped = small.shipped_weights_row

    assert shipped.weights == small.risk.weights
    assert shipped.recommended.threshold == 0.6


def test_at_threshold_applies_other_scores(make_scored):
    scored = make_scored(1, [(0.1, "attack", "a_1"), (0.9, "normal", None)])

    under_scores = at_threshold([scored], 0.5, lambda item: np.array([0.9, 0.1]))

    assert (under_scores.detection.mean, under_scores.false_alarm_rate.mean) == (1.0, 0.0)


# --- timings -------------------------------------------------------------------


def test_timings_cover_every_stage_and_batch_size(small):
    rows = {(row.stage, row.batch_size): row for row in small.performance}

    assert set(rows) == {
        ("features", 1),
        ("rules", 1),
        ("ml", 1),
        ("pipeline", 1),
        ("ml", 64),
        ("pipeline", 64),
    }
    for row in rows.values():
        assert row.p50 <= row.p95 <= row.p99
        assert row.throughput > 0 and row.events > 0
    assert (
        rows[("pipeline", 1)].p50 > rows[("pipeline", 64)].p50 * 10
    )  # a batch amortises the forest


# --- the report and the command ------------------------------------------------


def test_the_report_writes_the_summary_the_tables_and_the_figures(small, tmp_path):
    written = write_report(small, tmp_path)

    assert [path.name for path in written] == [
        "summary.md",
        "threshold_sweep.csv",
        "scenarios.csv",
        "feature_sets.csv",
        "ablation.csv",
        "ablation_types.csv",
        "weights.csv",
        "performance.csv",
        "score_distribution.png",
        "threshold_sweep.png",
        "ranking_curves.png",
        "components.png",
        "weights.png",
        "throughput.png",
    ]
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "## 7. Производительность" in summary
    assert "**Порог — 0.6.**" in summary
    assert "Совпадает с порогом в конфиге." in summary
    assert "(рекомендуемый)" not in summary  # the shipped block already says it
    assert "Контрольные seed | 7" in summary

    with open(tmp_path / "threshold_sweep.csv", encoding="utf-8", newline="") as stream:
        sweep_rows = list(csv.DictReader(stream))
    assert len(sweep_rows) == 2 * len(small.thresholds)  # the selection seeds only
    with open(tmp_path / "scenarios.csv", encoding="utf-8", newline="") as stream:
        scenarios = list(csv.DictReader(stream))
    assert len(scenarios) == 64
    for path in written[8:]:
        assert path.read_bytes().startswith(PNG_SIGNATURE)


QUICK_CONFIG = """
seeds: [42, 1]
positive_class: attack
thresholds: {low: 0.5, high: 0.8, step: 0.1}
ml_feature_sets: {compact: default}
weights_step: 0.1
performance:
  batch_sizes: [1, 64]
  events_per_batch_size: 200
  events_one_by_one: 20
  repeats: 1
"""


@pytest.fixture
def quick_config(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("config") / "evaluation.yaml"
    path.write_text(QUICK_CONFIG, encoding="utf-8")
    return path


def test_evaluate_command_judges_the_model_and_writes_a_report(quick_config, tmp_path, capsys):
    exit_code = main(
        ["evaluate", "--config", str(quick_config), "--out", str(tmp_path / "reports")]
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Recommended threshold 0.6 (configured 0.6): 100.0% of scenarios" in out
    assert (tmp_path / "reports" / "summary.md").exists()


def test_evaluate_command_can_judge_a_single_seed(quick_config, tmp_path, capsys):
    exit_code = main(
        ["evaluate", "--config", str(quick_config), "--seeds", "42", "--out", str(tmp_path)]
    )

    assert exit_code == 0
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| Seed выбора | 42 |" in summary
    assert "| Контрольные seed | нет |" in summary


def test_evaluate_command_explains_a_missing_config(tmp_path, capsys):
    exit_code = main(
        ["evaluate", "--config", str(tmp_path / "missing.yaml"), "--out", str(tmp_path)]
    )

    assert exit_code == 2
    assert "File not found" in capsys.readouterr().err
