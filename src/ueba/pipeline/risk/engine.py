"""Risk-score engine: R = w_c * C(e) + w_b * B(e) + w_m * M(e)."""

from __future__ import annotations

from ..baseline import Baseline
from ..features import EnrichedEvent
from .behavioural import BehaviouralScorer
from .config import RiskConfig
from .context import ContextualScorer
from .model import RiskAssessment, ScoredEvent


class RiskEngine:
    """Combines the three components and explains the result.

    The engine does not run the ML model itself: the caller passes the event's
    ML score in. That keeps the engine free of the model and lets a batch run
    score the ML component for many events in one call, which is orders of
    magnitude faster than one event at a time.

    The event is flagged as an alert when its score reaches the threshold.
    """

    def __init__(self, config: RiskConfig, baseline: Baseline) -> None:
        self._config = config
        self._baseline = baseline
        self.weights = config.weights  # the adaptive model corrects them as it goes
        self._context = ContextualScorer(config.context)
        self._behavioural = BehaviouralScorer(config.behavioural)

    def score(self, item: EnrichedEvent, ml: float) -> ScoredEvent:
        profile = self._baseline.profile_for(item.event.user_id)
        context, context_factors = self._context.score(item.features, profile.risk_sensitivity)
        behavioural, behavioural_factors = self._behavioural.score(item.features)

        weights = self.weights
        contributions = {
            "context": weights.context * context,
            "behavioural": weights.behavioural * behavioural,
            "ml": weights.ml * ml,
        }
        assessment = RiskAssessment(
            score=min(sum(contributions.values()), 1.0),
            threshold=self._config.threshold,
            context=context,
            behavioural=behavioural,
            ml=ml,
            contributions=contributions,
            factors=tuple(context_factors + behavioural_factors),
        )
        return ScoredEvent(item.event, item.features, assessment)
