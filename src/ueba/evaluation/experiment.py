"""The evaluation as one experiment: score every seed, judge the model, choose the settings."""

from __future__ import annotations

import json
import platform
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta

import numpy as np
import sklearn

from ueba.generator.config import GeneratorConfig
from ueba.generator.timeline import build_dataset
from ueba.pipeline.baseline import Baseline
from ueba.pipeline.risk.config import RiskConfig
from ueba.pipeline.risk.ml import ML_FEATURES
from ueba.pipeline.risk.model import COMPONENTS
from ueba.pipeline.runner import RiskPipeline

from .ablation import AblationRow, ablate, component_scores
from .config import EvaluationConfig, PerformanceConfig
from .metrics import Ranking, Spread, ranking, spread
from .performance import Latency, measure
from .scenarios import ScenarioVerdict, TypeSummary, judge, summarise_types
from .scored import Scored, collect
from .sweep import (
    SweepRow,
    ThresholdSummary,
    recommend,
    summarise,
    summarise_sweep,
    sweep,
    sweep_row,
)
from .weights import WeightRow, search_weights, weight_grid


def score_seed(
    generator: GeneratorConfig, risk: RiskConfig, seed: int, positive_class: str
) -> Scored:
    """Generate one dataset and score it in memory; nothing is written to disk."""
    dataset = build_dataset(generator, seed=seed)
    pipeline = RiskPipeline(Baseline.from_dict(dataset.baseline), risk)
    run = pipeline.process_batch(
        json.dumps(event.to_dict(), ensure_ascii=False) for event in dataset.events
    )
    return collect(run, seed, positive_class)


def at_threshold(
    scoreds: Sequence[Scored],
    threshold: float,
    scores_of: Callable[[Scored], np.ndarray] | None = None,
) -> ThresholdSummary:
    """The seeds summarised at one threshold, under the scores of ``scores_of``."""
    rows = [
        sweep_row(scored, threshold, None if scores_of is None else scores_of(scored))
        for scored in scoreds
    ]
    return summarise(rows)


@dataclass(frozen=True, slots=True)
class FeatureSetResult:
    """One numeric view of the event for the forest."""

    name: str
    choice: str
    features: tuple[str, ...]
    roc_auc: Spread
    pr_auc: Spread
    recommended: ThresholdSummary | None
    holdout: ThresholdSummary | None  # at the recommended threshold


@dataclass(slots=True)
class Evaluation:
    """Everything the report is built from."""

    config: EvaluationConfig
    risk: RiskConfig
    thresholds: tuple[float, ...]
    reference: Scored  # the first selection seed: the curves are drawn for it
    shipped: list[Scored]  # the selection seeds, the model as configured
    holdout: list[Scored]  # seeds that took no part in any choice
    selection_ranking: list[Ranking]
    holdout_ranking: list[Ranking]
    rows: list[SweepRow]  # the selection seeds at every threshold
    summaries: list[ThresholdSummary]
    holdout_summaries: list[ThresholdSummary]  # the holdout seeds at every threshold
    recommended: ThresholdSummary | None
    at_shipped: ThresholdSummary
    holdout_at_recommended: ThresholdSummary | None
    holdout_at_shipped: ThresholdSummary | None
    operating: float  # the threshold the scenario tables are judged at
    types: list[TypeSummary]
    verdicts: list[list[ScenarioVerdict]]
    feature_sets: list[FeatureSetResult]
    chosen_feature_set: str
    ablation: list[AblationRow]
    weights: list[WeightRow]
    best_weights: WeightRow | None
    shipped_weights_row: WeightRow | None  # the configured weights inside the grid
    holdout_best_weights: ThresholdSummary | None
    performance: list[Latency]
    environment: dict[str, str]


def evaluate(
    config: EvaluationConfig,
    risk: RiskConfig,
    generator: GeneratorConfig,
    progress: Callable[[str], None] | None = None,
) -> Evaluation:
    """Run the whole experiment: scoring, the sweep, the choices and the timings.

    ``progress`` is told what is going on: the whole run takes a minute.
    """

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    thresholds = tuple(config.thresholds.values)
    positive = config.positive_class
    say(f"scoring {len(config.seeds)} selection seeds")
    shipped = [score_seed(generator, risk, seed, positive) for seed in config.seeds]
    say(f"scoring {len(config.holdout_seeds)} holdout seeds")
    holdout = [score_seed(generator, risk, seed, positive) for seed in config.holdout_seeds]

    rows = [row for scored in shipped for row in sweep(scored, thresholds)]
    summaries = summarise_sweep(rows, thresholds)
    recommended = recommend(summaries, config.max_false_alarm_rate)
    at_shipped = at_threshold(shipped, risk.threshold)
    on_holdout = bool(holdout)
    holdout_summaries = (
        summarise_sweep(
            [row for scored in holdout for row in sweep(scored, thresholds)], thresholds
        )
        if on_holdout
        else []
    )
    holdout_at_shipped = at_threshold(holdout, risk.threshold) if on_holdout else None
    holdout_at_recommended = (
        at_threshold(holdout, recommended.threshold)
        if on_holdout and recommended is not None
        else None
    )

    operating = recommended.threshold if recommended is not None else risk.threshold
    verdicts = [judge(scored, operating) for scored in shipped]

    say("comparing the sets of ML features")
    feature_sets, chosen = _compare_feature_sets(
        config, risk, generator, shipped, rows, summaries, recommended, holdout
    )
    say("switching components out")
    ablation = ablate(shipped, risk.weights, thresholds, config.max_false_alarm_rate)
    grid = weight_grid(config.weights_step)
    say(f"searching {len(grid)} combinations of weights")
    weights = search_weights(shipped, grid, thresholds, config.max_false_alarm_rate)
    best = weights[0] if weights else None
    shipped_row = next(
        (row for row in weights if row.weights == risk.weights),
        None,
    )
    holdout_best = (
        at_threshold(
            holdout,
            best.recommended.threshold,
            lambda scored: component_scores(scored, best.weights, COMPONENTS),
        )
        if on_holdout and best is not None and best.recommended is not None
        else None
    )

    say("timing the pipeline")
    timings = measure_performance(generator, risk, config.seeds[0], config.performance, say)
    return Evaluation(
        config=config,
        risk=risk,
        thresholds=thresholds,
        reference=shipped[0],
        shipped=shipped,
        holdout=holdout,
        selection_ranking=[ranking(scored.scores, scored.positive) for scored in shipped],
        holdout_ranking=[ranking(scored.scores, scored.positive) for scored in holdout],
        rows=rows,
        summaries=summaries,
        holdout_summaries=holdout_summaries,
        recommended=recommended,
        at_shipped=at_shipped,
        holdout_at_recommended=holdout_at_recommended,
        holdout_at_shipped=holdout_at_shipped,
        operating=operating,
        types=summarise_types(verdicts),
        verdicts=verdicts,
        feature_sets=feature_sets,
        chosen_feature_set=chosen,
        ablation=ablation,
        weights=weights,
        best_weights=best,
        shipped_weights_row=shipped_row,
        holdout_best_weights=holdout_best,
        performance=timings,
        environment=_environment(),
    )


def _compare_feature_sets(
    config: EvaluationConfig,
    risk: RiskConfig,
    generator: GeneratorConfig,
    shipped: list[Scored],
    rows: list[SweepRow],
    summaries: list[ThresholdSummary],
    recommended: ThresholdSummary | None,
    holdout: list[Scored],
) -> tuple[list[FeatureSetResult], str]:
    """Judge every numeric view of the event and pick one by the same rule as the threshold.

    The view with the highest share of scenarios found at its own recommended
    threshold wins; of equals, the one with fewer false alarms; of equals, the
    risk config's own.
    """
    thresholds = list(config.thresholds.values)
    results = []
    for name, choice in config.ml_feature_sets:
        variant = (
            replace(risk, ml=replace(risk.ml, features=ML_FEATURES))
            if choice != "default"
            else risk
        )
        if choice == "default":
            used, used_rows, used_summaries, picked = shipped, rows, summaries, recommended
        else:
            used = [
                score_seed(generator, variant, seed, config.positive_class) for seed in config.seeds
            ]
            used_rows = [row for scored in used for row in sweep(scored, thresholds)]
            used_summaries = summarise_sweep(used_rows, thresholds)
            picked = recommend(used_summaries, config.max_false_alarm_rate)
        places = [ranking(scored.scores, scored.positive) for scored in used]
        on_holdout = None
        if picked is not None and holdout:
            checked = (
                holdout
                if choice == "default"
                else [
                    score_seed(generator, variant, seed, config.positive_class)
                    for seed in config.holdout_seeds
                ]
            )
            on_holdout = at_threshold(checked, picked.threshold)
        results.append(
            FeatureSetResult(
                name=name,
                choice=choice,
                features=variant.ml.features,
                roc_auc=spread([place.roc_auc for place in places]),
                pr_auc=spread([place.pr_auc for place in places]),
                recommended=picked,
                holdout=on_holdout,
            )
        )

    def order(result: FeatureSetResult) -> tuple[float, float, int]:
        found = result.recommended.detection.mean if result.recommended else -1.0
        alarms = result.recommended.false_alarm_rate.mean if result.recommended else 1.0
        return (found, -alarms, int(result.choice == "default"))

    return results, max(results, key=order).name


def measure_performance(
    generator: GeneratorConfig,
    risk: RiskConfig,
    seed: int,
    config: PerformanceConfig,
    say: Callable[[str], None] = lambda message: None,
) -> list[Latency]:
    """Time the pipeline on the dataset of ``seed`` after its opening days."""
    dataset = build_dataset(generator, seed=seed)
    lines = [json.dumps(event.to_dict(), ensure_ascii=False) for event in dataset.events]
    end = dataset.events[0].timestamp + timedelta(days=risk.ml.training_window_days)
    opening = [
        line for line, event in zip(lines, dataset.events, strict=True) if event.timestamp < end
    ]
    pipeline = RiskPipeline(Baseline.from_dict(dataset.baseline), risk)
    pipeline.process_batch(opening)  # trains the model on the opening days
    return measure(pipeline, lines[len(opening) :], opening, config)


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.release()} {platform.machine()}",
        "processor": platform.processor() or "unknown",
        "scikit-learn": sklearn.__version__,
    }
