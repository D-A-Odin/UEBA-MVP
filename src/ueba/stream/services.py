"""The services of the stream: every one reads a topic, does its work, writes the next topic.

A service is a loop around ``step``: read up to a batch of records, process
them in the order they came, publish. The loop is left to the runner, so a
test can drive a service one step at a time.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from ueba.domain.events import Label
from ueba.pipeline.enrich import Enricher
from ueba.pipeline.features import EnrichedEvent
from ueba.pipeline.normalize import ParseReport
from ueba.pipeline.runner import RiskPipeline
from ueba.storage.base import Sink
from ueba.transport.base import ENRICHED, SCORED, Consumer, Producer, decode, encode

from . import DEFAULT_BATCH, POLL_SECONDS


class EnricherService:
    """Raw records in, enriched events out; a malformed record is counted and dropped.

    What it publishes carries no ground-truth fields: the scorer must not see them.
    """

    def __init__(self, enricher: Enricher, sink: Producer) -> None:
        self._enricher = enricher
        self._sink = sink

    @property
    def report(self) -> ParseReport:
        return self._enricher.report

    def step(
        self, source: Consumer, batch: int = DEFAULT_BATCH, timeout: float = POLL_SECONDS
    ) -> int:
        """Read up to ``batch`` raw records, enrich them in order, publish them."""
        messages = source.poll(batch, timeout)
        for message in messages:
            item = self._enricher.process_line(message.value)
            if item is not None:
                self._sink.send(ENRICHED, item.event.user_id, encode(item.wire()))
        source.acknowledge()
        return len(messages)


class ScorerService:
    """Enriched events in, scored events out.

    A whole batch goes to the ML model in one call: one event at a time costs
    hundreds of times more there. The batch is whatever has arrived, so a busy
    stream comes in batches and a quiet one is scored at once.
    """

    def __init__(
        self, pipeline: RiskPipeline, sink: Producer, clock: Callable[[], float] = time.time
    ) -> None:
        self._pipeline = pipeline
        self._sink = sink
        self._clock = clock

    def step(
        self, source: Consumer, batch: int = DEFAULT_BATCH, timeout: float = POLL_SECONDS
    ) -> list[EnrichedEvent]:
        """Score up to ``batch`` enriched events and publish them; returns what was scored."""
        messages = source.poll(batch, timeout)
        items = [EnrichedEvent.from_dict(decode(message.value)) for message in messages]
        for item, assessment in zip(items, self._pipeline.score_items(items), strict=True):
            self._sink.send(SCORED, item.event.user_id, encode(assessment.to_dict()))
        source.acknowledge()
        return items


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
