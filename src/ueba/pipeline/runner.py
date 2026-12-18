"""In-process scoring pipeline: raw records in, scored events out."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from ueba.domain.events import Label

from .baseline import Baseline
from .enrich import Enricher, raw_lines, write_jsonl
from .features import EnrichedEvent
from .learning import ProfileChange, ProfileLearner, ProfileLearningConfig
from .normalize import ParseReport
from .risk.adaptation import AdaptationConfig, WeightAdaptor, WeightUpdate
from .risk.config import RiskConfig
from .risk.engine import RiskEngine
from .risk.ml import IsolationForestScorer, Scorer, SilentScorer, TrainableScorer
from .risk.model import ScoredEvent


@dataclass(slots=True)
class ScoredRun:
    scored: list[ScoredEvent]
    training: dict[str, Any]
    report: ParseReport


DEFAULT_CHUNK = 500  # events between two updates of the model


@dataclass(slots=True)
class StreamRun:
    """A run the way a live service works: chunk by chunk, with the model adapting."""

    scored: list[ScoredEvent]
    training: dict[str, Any]
    report: ParseReport
    weights: list[WeightUpdate]
    profiles: list[ProfileChange]


class RiskPipeline:
    """Normalisation, feature extraction and risk scoring.

    The ML component has to see some normal traffic before it can judge
    anything. In a live stream the trained model is loaded from disk and passed
    in; for experiments on a recorded dataset ``train`` fits it on the opening
    days of that dataset.
    """

    def __init__(self, baseline: Baseline, config: RiskConfig, ml: Scorer | None = None) -> None:
        if ml is None and config.ml.enabled and config.ml.training_window_days < 1:
            raise ValueError(
                "ml.training_window_days must be at least 1 unless a trained ML model is passed in"
            )
        self.config = config
        self.baseline = baseline
        self.enricher = Enricher(baseline)
        if ml is not None:
            self.ml: Scorer = ml
        else:
            self.ml = IsolationForestScorer(config.ml) if config.ml.enabled else SilentScorer()
        self.engine = RiskEngine(config, baseline)

    @property
    def report(self) -> ParseReport:
        return self.enricher.report

    def process(self, line: str | bytes) -> ScoredEvent | None:
        """Score one raw record; a malformed one is counted and skipped."""
        item = self.enricher.process_line(line)
        return None if item is None else self.engine.score(item, self.ml.score(item.features))

    def train(self, items: Sequence[EnrichedEvent]) -> dict[str, Any]:
        """Fit the ML scorer on the first days of the stream.

        With the default label filter only events labelled normal are used, which
        stands for a calibration period known to be clean.
        """
        config = self.config.ml
        if (
            not isinstance(self.ml, TrainableScorer)
            or config.training_window_days <= 0
            or not items
        ):
            return {"events": 0}
        start = min(item.event.timestamp for item in items)
        end = start + timedelta(days=config.training_window_days)
        window = [item for item in items if item.event.timestamp < end]
        if config.training_label == "normal":
            window = [item for item in window if item.event.label is Label.NORMAL]
        self.ml.fit([item.features for item in window])
        return {
            "events": len(window),
            "days": config.training_window_days,
            "from": start.isoformat(),
            "to": end.isoformat(),
        }

    def score_items(self, items: Sequence[EnrichedEvent]) -> list[ScoredEvent]:
        """Score enriched events: the ML model sees them all at once."""
        # The ML model is asked for all scores in one call: one event at a time is
        # about a thousand times slower per event.
        ml_scores = self.ml.score_many([item.features for item in items])
        return [self.engine.score(item, ml) for item, ml in zip(items, ml_scores, strict=True)]

    def process_batch(self, lines: Iterable[str | bytes]) -> ScoredRun:
        """Enrich everything, train, then score everything in stream order."""
        items = [item for line in lines if (item := self.enricher.process_line(line)) is not None]
        training = self.train(items)
        return ScoredRun(self.score_items(items), training, self.report)

    def process_stream(
        self,
        lines: Iterable[str | bytes],
        *,
        adaptation: AdaptationConfig | None = None,
        learning: ProfileLearningConfig | None = None,
        chunk: int = DEFAULT_CHUNK,
    ) -> StreamRun:
        """Score in chunks with the model adapting between them, all in one thread.

        The same adaptation as the stream services of ``ueba.stream``, without
        the transport. The opening days go as one batch: they train the ML model.
        The rest is enriched and scored chunk by chunk, so that a profile learned
        after one chunk is what the next one is judged against. After every chunk
        the weights and the profiles take the feedback that has arrived by then.
        Nothing adapts during the opening days, so the model meets a change right
        behind them cold — which makes this a quick stand-in for the cold start in
        tests; the study plays the stream itself. The pipeline is left as it was found.
        """
        if chunk < 1:
            raise ValueError("the chunk must hold at least one event")
        lines = list(lines)
        initial = self.engine.weights
        scored, training, position = self._opening(lines)
        adaptor = WeightAdaptor(adaptation, initial, self.config.threshold) if adaptation else None
        learner = ProfileLearner(self.baseline, learning) if learning else None
        while position < len(lines):
            items, position = self._next(lines, position, chunk)
            for item, assessment in zip(items, self.score_items(items), strict=True):
                if adaptor is not None:
                    adaptor.observe(
                        item.event,
                        assessment.risk.context,
                        assessment.risk.behavioural,
                        assessment.risk.ml,
                    )
                if learner is not None:
                    learner.observe(item.event)
                scored.append(assessment)
            if items:
                now = items[-1].event.timestamp
                if adaptor is not None and (weights := adaptor.update(now)) is not None:
                    self.engine.weights = weights
                if learner is not None:
                    learner.update(now)
        if learner is not None:
            learner.restore()
        self.engine.weights = initial
        return StreamRun(
            scored,
            training,
            self.report,
            adaptor.history if adaptor is not None else [],
            learner.history if learner is not None else [],
        )

    def _opening(self, lines: list[str | bytes]) -> tuple[list[ScoredEvent], dict[str, Any], int]:
        """Score the opening days as one batch: they train the ML model."""
        head: list[EnrichedEvent] = []
        position = 0
        start = end = None
        while position < len(lines):
            item = self.enricher.process_line(lines[position])
            position += 1
            if item is None:
                continue
            head.append(item)
            if start is None:
                start = item.event.timestamp
                end = start + timedelta(days=self.config.ml.training_window_days)
            elif item.event.timestamp >= end:
                break
        training = self.train(head)
        return self.score_items(head), training, position

    def _next(
        self, lines: list[str | bytes], position: int, size: int
    ) -> tuple[list[EnrichedEvent], int]:
        """Enrich up to ``size`` valid events from ``position``."""
        items: list[EnrichedEvent] = []
        while position < len(lines) and len(items) < size:
            item = self.enricher.process_line(lines[position])
            position += 1
            if item is not None:
                items.append(item)
        return items, position


def alert_counts(scored: Iterable[ScoredEvent]) -> dict[str, dict[str, int]]:
    """How many events of every label were flagged, out of how many."""
    total: Counter[str] = Counter()
    flagged: Counter[str] = Counter()
    for item in scored:
        label = item.event.label.value
        total[label] += 1
        flagged[label] += item.risk.is_alert
    return {
        label: {"alerts": flagged[label], "events": count} for label, count in sorted(total.items())
    }


def format_alert_counts(counts: dict[str, dict[str, int]]) -> str:
    return ", ".join(
        f"{label} {part['alerts']} of {part['events']}" for label, part in counts.items()
    )


def score_lines(lines: Iterable[str | bytes], baseline: Baseline, config: RiskConfig) -> ScoredRun:
    return RiskPipeline(baseline, config).process_batch(lines)


def score_file(
    data_path: str | Path,
    baseline_path: str | Path,
    config_path: str | Path,
    out_path: str | Path,
) -> ScoredRun:
    """Read raw JSONL events, score them and write the result as JSONL."""
    config = RiskConfig.load(config_path)
    run = score_lines(raw_lines(data_path), Baseline.load(baseline_path), config)
    write_jsonl(out_path, (item.to_dict() for item in run.scored))
    return run
