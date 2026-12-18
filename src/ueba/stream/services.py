"""The services of the stream: every one reads a topic, does its work, writes the next topic.

A service is a loop around ``step``: read up to a batch of records, process
them in the order they came, publish. The loop is left to the runner, so a
test can drive a service one step at a time.

Feedback — the verdicts on past events — goes to every service that owns a
state the verdict can teach. The enricher owns the profiles, so it learns
them; the scorer owns the weights, so it corrects them. A service that runs
ahead of another cannot teach it: by the time the scorer would learn an
address, the enricher has enriched the later events against the stale profile.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta
from typing import Any

from ueba.domain.events import Label, SecurityEvent
from ueba.pipeline.enrich import Enricher
from ueba.pipeline.features import EnrichedEvent
from ueba.pipeline.learning import ProfileLearner, ProfileLearningConfig
from ueba.pipeline.normalize import ParseReport
from ueba.pipeline.risk.adaptation import AdaptationConfig, WeightAdaptor, WeightUpdate
from ueba.pipeline.risk.model import RiskAssessment, RiskWeights, ScoredEvent
from ueba.pipeline.runner import RiskPipeline
from ueba.storage.base import Sink
from ueba.transport.base import ENRICHED, SCORED, Consumer, Producer, decode, encode

from . import DEFAULT_BATCH, POLL_SECONDS
from .feedback import Feedback


def _full(source: Consumer, batch: int, timeout: float, finished: Callable[[], bool]) -> list:
    """Up to ``batch`` records, waited for as long as the batch can still fill.

    ``finished`` tells whether the stage before is through: then what is there
    is all there is, and a short batch is taken as it is. A quiet hour of the
    stream is no reason to stop waiting.
    """
    messages = list(source.poll(batch, timeout))
    while len(messages) < batch and not finished():
        messages += source.poll(batch - len(messages), timeout)
    return messages


class EnricherService:
    """Raw records in, enriched events out; a malformed record is counted and dropped.

    What it publishes carries no ground-truth fields: the scorer must not see them.
    Given feedback and a learning config, the profiles learn from the confirmed
    ordinary events, and the next batch is enriched against what was learnt.
    """

    def __init__(
        self,
        enricher: Enricher,
        sink: Producer,
        *,
        learning: ProfileLearningConfig | None = None,
        feedback: Feedback | None = None,
    ) -> None:
        if learning and feedback is None:
            raise ValueError("the profiles learn only with feedback")
        self._enricher = enricher
        self._sink = sink
        self._feedback = feedback
        self._learner = ProfileLearner(enricher.baseline, learning) if learning else None

    @property
    def report(self) -> ParseReport:
        return self._enricher.report

    @property
    def learned(self) -> int:
        """How many profile updates the service has made."""
        return len(self._learner.history) if self._learner is not None else 0

    def step(
        self,
        source: Consumer,
        batch: int = DEFAULT_BATCH,
        timeout: float = POLL_SECONDS,
        *,
        until_full: Callable[[], bool] | None = None,
    ) -> int:
        """Read up to ``batch`` raw records, enrich them in order, publish them.

        Given ``until_full`` (whether the stage before is through), the batch is
        waited for: the profiles then change after every ``batch`` events,
        whatever the pace of the stream.
        """
        messages = (
            _full(source, batch, timeout, until_full) if until_full else source.poll(batch, timeout)
        )
        last: SecurityEvent | None = None
        for message in messages:
            item = self._enricher.process_line(message.value)
            if item is not None:
                self._sink.send(ENRICHED, item.event.user_id, encode(item.wire()))
                last = item.event
        source.acknowledge()
        if self._learner is not None and last is not None:
            for event in self._feedback.take(last.timestamp):
                self._learner.observe(event)
            self._learner.update(last.timestamp)
        return len(messages)

    def restore(self) -> None:
        """Put back the profiles the service started with."""
        if self._learner is not None:
            self._learner.restore()


class ScorerService:
    """Enriched events in, scored events out; with feedback, the weights are corrected.

    A whole batch goes to the ML model in one call: one event at a time costs
    hundreds of times more there. The batch is whatever has arrived, so a busy
    stream comes in batches and a quiet one is scored at once.

    The verdicts come from the ``Feedback`` of the deployment — the
    confirmations of an analyst — never from the events themselves, which carry
    no label on their way here. Given ``until_full``, the weights are corrected
    after every ``batch`` events, whatever the pace of the stream.
    """

    def __init__(
        self,
        pipeline: RiskPipeline,
        sink: Producer,
        *,
        adaptation: AdaptationConfig | None = None,
        feedback: Feedback | None = None,
    ) -> None:
        if adaptation and feedback is None:
            raise ValueError("the weights adapt only with feedback")
        self._pipeline = pipeline
        self._sink = sink
        self._feedback = feedback
        self._initial = pipeline.engine.weights
        self._adaptor = (
            WeightAdaptor(adaptation, self._initial, pipeline.config.threshold)
            if adaptation
            else None
        )
        self._delay = adaptation.feedback_delay if adaptation else timedelta(0)
        self._awaiting: dict[str, tuple[datetime, RiskAssessment]] = {}  # scored, verdict not in
        self.corrections = 0

    @property
    def weights(self) -> RiskWeights:
        return self._pipeline.engine.weights

    @property
    def history(self) -> list[WeightUpdate]:
        """Every correction of the weights, in order; nothing when they do not adapt."""
        return list(self._adaptor.history) if self._adaptor is not None else []

    def step(
        self,
        source: Consumer,
        batch: int = DEFAULT_BATCH,
        timeout: float = POLL_SECONDS,
        *,
        until_full: Callable[[], bool] | None = None,
    ) -> list[EnrichedEvent]:
        """Score up to ``batch`` enriched events and publish them; returns what was scored.

        A quiet topic costs nothing: the model is not asked about an empty batch.
        Given ``until_full`` (whether the stage before is through), the batch is
        waited for: the weights are then corrected after every ``batch`` events,
        whatever the pace of the stream.
        """
        messages = (
            _full(source, batch, timeout, until_full) if until_full else source.poll(batch, timeout)
        )
        if not messages:
            return []
        items = [EnrichedEvent.from_dict(decode(message.value)) for message in messages]
        scored = self._pipeline.score_items(items)
        for item, assessment in zip(items, scored, strict=True):
            self._sink.send(SCORED, item.event.user_id, encode(assessment.to_dict()))
        source.acknowledge()
        if self._adaptor is not None and scored:
            self._adapt(list(zip(items, scored, strict=True)))  # gone over twice inside
        return items

    def restore(self) -> None:
        """Put back the weights the service started with."""
        self._pipeline.engine.weights = self._initial

    def _adapt(self, scored: Iterable[tuple[EnrichedEvent, ScoredEvent]]) -> None:
        """Teach the weights with the verdicts due by the time of the batch."""
        for item, assessment in scored:
            self._awaiting[item.event.event_id] = (item.event.timestamp, assessment.risk)
        now = max(assessment.event.timestamp for _, assessment in scored)
        for event in self._feedback.take(now):
            waiting = self._awaiting.pop(event.event_id, None)
            if waiting is not None:  # the verdict tells what the components made of this event
                risk = waiting[1]
                self._adaptor.observe(event, risk.context, risk.behavioural, risk.ml)
        for event_id in [
            event_id for event_id, (at, _) in self._awaiting.items() if at <= now - self._delay
        ]:
            del self._awaiting[event_id]  # its verdict is not coming
        if (weights := self._adaptor.update(now)) is not None:
            self._pipeline.engine.weights = weights
            self.corrections += 1


class WriterService:
    """Reads scored events off the stream, stores them and counts the alerts by label.

    The stream carries no labels; ``labels`` brings them back from the dataset by ``event_id``.
    """

    def __init__(
        self,
        sink: Sink,
        labels: Mapping[str, Label],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._sink = sink
        self._labels = labels
        self._clock = clock
        self.stored = 0
        self.latencies: list[float] = []  # seconds from sending to storing, per record
        self.alerts: dict[str, dict[str, int]] = {}  # per label: flagged, out of how many

    def step(
        self, source: Consumer, batch: int = DEFAULT_BATCH, timeout: float = POLL_SECONDS
    ) -> list[dict[str, Any]]:
        """Store up to ``batch`` scored records; returns what was stored."""
        messages = source.poll(batch, timeout)
        records = [decode(message.value) for message in messages]
        self.latencies += [max(self._clock() - message.sent_at, 0.0) for message in messages]
        self._sink.write(records)
        self.stored += len(records)
        for record in records:
            label = self._labels.get(record["event"]["event_id"], Label.NORMAL).value
            counts = self.alerts.setdefault(label, {"alerts": 0, "events": 0})
            counts["events"] += 1
            counts["alerts"] += int(record["risk"]["is_alert"])
        source.acknowledge()
        return records

    def close(self) -> None:
        self._sink.close()
