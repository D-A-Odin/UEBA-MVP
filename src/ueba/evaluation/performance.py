"""Processing time per event and throughput: what the in-process pipeline costs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from ueba.pipeline.enrich import EnrichedEvent
from ueba.pipeline.features import Features
from ueba.pipeline.runner import RiskPipeline

from .config import PerformanceConfig

NANOSECONDS = 1_000  # in a microsecond
MICROSECONDS = 1_000_000  # in a second
WARM_UP_EVENTS = 2_000  # replayed, untimed, before every pass


@dataclass(frozen=True, slots=True)
class Latency:
    """One stage's processing time: microseconds per event and events per second.

    A sample is one batch: in a batch of 100 each event is charged a hundredth
    of the batch's time, so the percentiles of large batches are amortised.
    """

    stage: str
    batch_size: int
    events: int
    p50: float
    p95: float
    p99: float
    throughput: float


def _latency(stage: str, size: int, events: int, samples: list[float]) -> Latency:
    p50, p95, p99 = np.percentile(samples, [50, 95, 99])
    return Latency(
        stage=stage,
        batch_size=size,
        events=events,
        p50=float(p50),
        p95=float(p95),
        p99=float(p99),
        throughput=MICROSECONDS / float(np.mean(samples)),
    )


def _enrich(pipeline: RiskPipeline, lines: Sequence[str]) -> list[EnrichedEvent]:
    return [item for line in lines if (item := pipeline.enricher.process_line(line)) is not None]


def _restarted(pipeline: RiskPipeline, warm_up: Sequence[str]) -> RiskPipeline:
    """The pipeline with its trained model and the state it has after ``warm_up``."""
    fresh = RiskPipeline(pipeline.baseline, pipeline.config, ml=pipeline.ml)
    fresh.score_items(_enrich(fresh, warm_up))
    return fresh


def _samples(
    units: Sequence,
    size: int,
    repeats: int,
    start_over: Callable[[], RiskPipeline | None],
    run: Callable[[RiskPipeline | None, list], object],
) -> list[float]:
    """Microseconds per event of every batch, over ``repeats`` fresh passes.

    ``start_over`` runs before every pass and hands ``run`` its context: a
    pipeline with a warm state, or nothing for a stage that has none.
    """
    samples = []
    for _ in range(repeats):
        context = start_over()
        for start in range(0, len(units), size):
            batch = list(units[start : start + size])
            began = perf_counter_ns()
            run(context, batch)
            samples.append((perf_counter_ns() - began) / len(batch) / NANOSECONDS)
    return samples


def measure(
    pipeline: RiskPipeline,
    lines: Sequence[str],
    warm_up: Sequence[str],
    config: PerformanceConfig,
) -> list[Latency]:
    """Time the stages on ``lines``, which follow ``warm_up`` in the stream.

    ``pipeline`` must have trained its model on what comes before. Timings
    differ from run to run and from machine to machine; the quality metrics
    do not.
    """
    warm_up = list(warm_up[-WARM_UP_EVENTS:])
    # One untimed pass, only to get the feature vectors for the forest.
    items = _enrich(_restarted(pipeline, warm_up), lines)
    features = [item.features for item in items]

    def nothing() -> None:
        return None

    def extraction(fresh: RiskPipeline, batch: list[str]) -> None:
        _enrich(fresh, batch)

    def rules(_: None, batch: list[EnrichedEvent]) -> None:
        for item in batch:
            pipeline.engine.score(item, 0.0)

    def forest(_: None, batch: list[Features]) -> None:
        pipeline.ml.score_many(batch)

    def everything(fresh: RiskPipeline, batch: list[str]) -> None:
        fresh.score_items(_enrich(fresh, batch))

    def start_over() -> RiskPipeline:
        return _restarted(pipeline, warm_up)

    def timed(stage: str, units: Sequence, size: int, start_over, run) -> Latency:
        """Time one stage: every event of ``units`` once per pass."""
        samples = _samples(units, size, config.repeats, start_over, run)
        return _latency(stage, size, len(units) * config.repeats, samples)

    rows = [
        timed("features", lines[: config.events_one_by_one], 1, start_over, extraction),
        timed("rules", items, 1, nothing, rules),
    ]
    for size in config.batch_sizes:
        limit = config.events_one_by_one if size == 1 else config.events_per_batch_size
        rows.append(timed("ml", features[:limit], size, nothing, forest))
        rows.append(timed("pipeline", lines[:limit], size, start_over, everything))
    return rows
