"""What each component adds: the model scored with parts of it switched out."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ueba.pipeline.risk.model import COMPONENTS, RiskWeights

from .metrics import Spread, ranking, spread
from .scenarios import TypeSummary, judge, summarise_types
from .scored import Scored
from .sweep import ThresholdSummary, recommend, summarise_sweep, sweep

VARIANTS: tuple[tuple[str, ...], ...] = (
    ("context",),
    ("behavioural",),
    ("ml",),
    ("context", "behavioural"),
    ("context", "behavioural", "ml"),
)
LETTERS = {"context": "C", "behavioural": "B", "ml": "M"}


def component_scores(scored: Scored, weights: RiskWeights, components: Sequence[str]) -> np.ndarray:
    """The score built from some of the components, their weights scaled to sum to 1.

    The stored C, B and M are reused, so no event is scored a second time.
    """
    total = sum(getattr(weights, name) for name in components)
    if total == 0:
        return np.zeros(scored.events)
    columns = [COMPONENTS.index(name) for name in components]
    used = [getattr(weights, name) / total for name in components]
    return scored.components[:, columns] @ used


@dataclass(frozen=True, slots=True)
class AblationRow:
    """One combination of components, across the seeds.

    recommended: the threshold by the usual rule; None when no threshold of the
        grid fits the false-alarm budget. The model is judged at ``operating``:
        the recommended threshold, or failing that the one of the best F1.
    """

    variant: str
    components: tuple[str, ...]
    roc_auc: Spread
    pr_auc: Spread
    recommended: ThresholdSummary | None
    best_f1: ThresholdSummary  # the threshold of the grid with the highest mean F1
    operating: ThresholdSummary
    types: list[TypeSummary]  # at the operating threshold


def ablate(
    scoreds: Sequence[Scored],
    weights: RiskWeights,
    thresholds: Sequence[float],
    max_false_alarm_rate: float,
) -> list[AblationRow]:
    """Judge every combination of components on every seed.

    The areas need no threshold. The rest is judged at the threshold the usual
    rule picks, so that every combination gets the same false-alarm budget.
    """
    rows = []
    for components in VARIANTS:
        pairs = [(scored, component_scores(scored, weights, components)) for scored in scoreds]
        summaries = summarise_sweep(
            [row for scored, values in pairs for row in sweep(scored, thresholds, values)],
            thresholds,
        )
        recommended = recommend(summaries, max_false_alarm_rate)
        best_f1 = max(summaries, key=lambda summary: summary.f1.mean)
        operating = recommended if recommended is not None else best_f1
        places = [ranking(values, scored.positive) for scored, values in pairs]
        rows.append(
            AblationRow(
                variant="+".join(LETTERS[name] for name in components),
                components=components,
                roc_auc=spread([place.roc_auc for place in places]),
                pr_auc=spread([place.pr_auc for place in places]),
                recommended=recommended,
                best_f1=best_f1,
                operating=operating,
                types=summarise_types(
                    [judge(scored, operating.threshold, values) for scored, values in pairs]
                ),
            )
        )
    return rows
