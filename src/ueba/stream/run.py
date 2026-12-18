"""The whole stream in one process: the replayer, the services and the writer, each on a thread."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np

from ueba.domain.events import SecurityEvent
from ueba.pipeline.baseline import Baseline
from ueba.pipeline.enrich import Enricher
from ueba.pipeline.learning import ProfileLearningConfig
from ueba.pipeline.risk.adaptation import AdaptationConfig, WeightUpdate
from ueba.pipeline.risk.config import RiskConfig
from ueba.pipeline.risk.ml import Scorer
from ueba.pipeline.risk.model import RiskWeights
from ueba.pipeline.runner import RiskPipeline
from ueba.storage.base import Sink
from ueba.transport.base import ENRICHED, RAW, SCORED
from ueba.transport.inprocess import InProcessBroker

from . import DEFAULT_BATCH
from .feedback import FeedbackStore
from .replay import ReplayConfig, Replayer
from .services import EnricherService, ScorerService, WriterService

MILLISECONDS = 1_000


@dataclass(frozen=True, slots=True)
class StreamReport:
    """What a run of the stream came to.

    Latency is the time from sending a raw record to storing its scored event,
    in milliseconds. At speed 0 the queue grows as fast as the readers let it,
    so the latency is mostly waiting in it; a paced replay measures the work.
    """

    sent: int
    rejected: int
    stored: int
    seconds: float
    throughput: float
    p50: float
    p95: float
    p99: float
    training: dict[str, Any]
    alerts: dict[str, dict[str, int]]  # per label: flagged, out of how many
    corrections: int = 0  # of the weights, over the run
    learned: int = 0  # profile updates over the run
    weights_at_end: RiskWeights | None = None  # None when the weights did not adapt
    weight_history: tuple[WeightUpdate, ...] = ()  # every correction, in order


def read_lines(lines: Iterable[str | bytes]) -> tuple[list[SecurityEvent], list[bytes]]:
    """The lines that are events, in order, and the ones that are not."""
    events: list[SecurityEvent] = []
    broken: list[bytes] = []
    for line in lines:
        try:
            events.append(SecurityEvent.from_dict(json.loads(line)))
        except ValueError:  # not JSON, or not an event
            broken.append(line if isinstance(line, bytes) else line.encode("utf-8"))
    return events, broken


def train(
    baseline: Baseline, risk: RiskConfig, opening: Sequence[SecurityEvent]
) -> tuple[Scorer, dict[str, Any]]:
    """Fit the ML model on the opening days of the dataset.

    A throwaway pipeline does it: the state it builds is not the one the stream starts with.
    """
    trainer = RiskPipeline(baseline, risk)
    items = [item for event in opening if (item := trainer.enricher.process(event.to_dict()))]
    training = trainer.train(items)
    return trainer.ml, training


def run_stream(
    lines: Iterable[str | bytes],
    baseline: Baseline,
    risk: RiskConfig,
    sink: Sink,
    *,
    speed: float = 0.0,
    batch: int = DEFAULT_BATCH,
    ml: Scorer | None = None,
    adaptation: AdaptationConfig | None = None,
    learning: ProfileLearningConfig | None = None,
) -> StreamReport:
    """Play the dataset through the stream and store what comes out.

    The ML component is trained on the opening days of the dataset unless a
    trained model is passed in, as a live service would load one from disk.

    With ``adaptation`` or ``learning`` the scorer takes feedback: the labels
    of the dataset, due a delay after their events, as the confirmations of an
    analyst would be. The weights are corrected after every full batch, so the
    run does not depend on the pace of the stream. The baseline and the weights
    are left as they were found.
    """
    events, broken = read_lines(lines)
    training: dict[str, Any] = {}
    model = ml
    if model is None and risk.ml.enabled and events:
        end = events[0].timestamp + timedelta(days=risk.ml.training_window_days)
        model, training = train(
            baseline, risk, [event for event in events if event.timestamp < end]
        )

    # Each service that adapts gets its own copy of the verdicts: a verdict is handed out once.
    broker = InProcessBroker()
    producer = broker.producer()
    replayer = Replayer(producer, ReplayConfig(speed))
    enricher = EnricherService(
        Enricher(baseline),
        producer,
        learning=learning,
        feedback=FeedbackStore(events, learning.feedback_delay) if learning else None,
    )
    scorer = ScorerService(
        RiskPipeline(baseline, risk, ml=model),
        producer,
        adaptation=adaptation,
        feedback=FeedbackStore(events, adaptation.feedback_delay) if adaptation else None,
    )
    writer = WriterService(sink, {event.event_id: event.label for event in events})
    raw, enriched, scored = (broker.consumer(name) for name in (RAW, ENRICHED, SCORED))
    stages = [
        threading.Event() for _ in range(4)
    ]  # set when the replayer, then each service, is through
    failures: list[BaseException] = []

    def guard(index: int, work: Callable[[], None]) -> None:
        """Run a stage; whatever happens, tell the next one that this one is through."""
        try:
            work()
        except BaseException as error:  # the main thread re-raises it once every thread is done
            failures.append(error)
        finally:
            stages[index].set()

    def play() -> None:
        for value in broken:  # the records nobody can parse go first, unpaced
            producer.send(RAW, "", value)
        replayer.run(events)

    def upstream(index: int) -> Callable[[], bool]:
        """Whether the stage before is through: a service waits for a full batch until then."""
        return lambda: stages[index].is_set()

    def pump(index: int, step: Callable[[], int]) -> None:
        """Run a service until its topic is drained after the stage before it is through."""
        while step() or not stages[index - 1].is_set():
            pass

    threads = [
        threading.Thread(target=guard, args=(0, play), name="replayer"),
        threading.Thread(
            target=guard,
            args=(
                1,
                lambda: pump(
                    1,
                    lambda: enricher.step(raw, batch, until_full=upstream(0) if learning else None),
                ),
            ),
            name="enricher",
        ),
        threading.Thread(
            target=guard,
            args=(
                2,
                lambda: pump(
                    2,
                    lambda: len(
                        scorer.step(enriched, batch, until_full=upstream(1) if adaptation else None)
                    ),
                ),
            ),
            name="scorer",
        ),
        threading.Thread(
            target=guard,
            args=(3, lambda: pump(3, lambda: len(writer.step(scored, batch)))),
            name="writer",
        ),
    ]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    seconds = time.perf_counter() - started
    if failures:
        raise failures[0]

    latencies = np.array(writer.latencies) * MILLISECONDS
    p50, p95, p99 = (
        (float(value) for value in np.percentile(latencies, [50, 95, 99]))
        if len(latencies)
        else (0.0, 0.0, 0.0)
    )
    writer.close()
    report = StreamReport(
        sent=len(events) + len(broken),
        rejected=sum(enricher.report.rejected.values()),
        stored=writer.stored,
        seconds=seconds,
        throughput=writer.stored / seconds if seconds else 0.0,
        p50=p50,
        p95=p95,
        p99=p99,
        training=training,
        alerts=writer.alerts,
        corrections=scorer.corrections,
        learned=enricher.learned,
        weights_at_end=scorer.weights if adaptation is not None else None,
        weight_history=tuple(scorer.history),
    )
    enricher.restore()
    scorer.restore()
    return report
