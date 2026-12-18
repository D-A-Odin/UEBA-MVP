"""The static and the adaptive models on datasets where the organisation changes.

Experiment E3 of the plan: do the adaptive weights keep the false alarms down
after the change, and at what cost in recall? Experiment E5: how much that
depends on the settings of the weights. Every model sees the same events through
the stream services, with the labels arriving a day late, as the confirmations
of an analyst would. Two protocols bring the service to the change, see
``StudyConfig.protocol``: in ``warm`` it has adapted for a week, in ``cold`` it
has just been deployed.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Any

import numpy as np
import yaml

from ueba.config import build_section
from ueba.domain.events import SecurityEvent
from ueba.generator.config import DriftConfig, GeneratorConfig
from ueba.generator.timeline import Dataset, build_dataset
from ueba.pipeline.baseline import Baseline
from ueba.pipeline.learning import ProfileLearningConfig
from ueba.pipeline.risk.adaptation import QUALITIES, STEPS, AdaptationConfig, WeightUpdate
from ueba.pipeline.risk.config import RiskConfig
from ueba.pipeline.risk.model import COMPONENTS, RiskWeights, ScoredEvent, weight_grid
from ueba.pipeline.runner import DEFAULT_CHUNK
from ueba.storage.jsonl import MemorySink
from ueba.stream.run import run_stream, train

from .config import PROTOCOLS
from .experiment import environment
from .scored import Scored, collect
from .sweep import ThresholdSummary, masked_row, summarise

DEFAULT_ALPHA = AdaptationConfig().alpha


# --- what is compared ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StudyConfig:
    """What the comparison runs on.

    seeds: datasets the conclusions are drawn from.
    holdout_seeds: datasets that only check them.
    drifts: the changes the organisation goes through, each on its own datasets.
    feedback_delay_hours, window_events: how late the labels arrive and how much
        of them one update looks at; the same for the weights and the profiles.
    alphas, intervals, steps, qualities: the settings of the weights that the
        sensitivity goes over. The interval is the number of events between two
        updates, the size of a batch of the stream.
    protocol: how the service is brought to the change. ``warm``: it has run
        since the first event and meets the change with a week of adaptation
        behind it. ``cold``: it starts the day after the training window with
        the trained ML model and meets the change two days later, the way a
        fresh deployment does. The ML model is trained on the same opening days
        either way.
    """

    seeds: tuple[int, ...]
    drifts: tuple[tuple[str, DriftConfig], ...]
    holdout_seeds: tuple[int, ...] = ()
    feedback_delay_hours: float = 24.0
    window_events: int = 2000
    alphas: tuple[float, ...] = (0.7, 0.8, 0.9)
    intervals: tuple[int, ...] = (250, 500, 1000)
    steps: tuple[str, ...] = STEPS
    qualities: tuple[str, ...] = QUALITIES
    protocol: str = "warm"

    def __post_init__(self) -> None:
        if not self.seeds or not self.drifts:
            raise ValueError("the study needs seeds and at least one drift")
        if len(set(self.seeds)) != len(self.seeds) or len(set(self.holdout_seeds)) != len(
            self.holdout_seeds
        ):
            raise ValueError("seeds and holdout_seeds must not repeat")
        if overlap := sorted(set(self.seeds) & set(self.holdout_seeds)):
            raise ValueError(f"holdout seeds must not take part in the choice: {overlap}")
        names = [name for name, _ in self.drifts]
        if any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("drifts need names, each used once")
        if any(drift.day < 1 for _, drift in self.drifts):
            raise ValueError("every drift must start on day 1 or later")
        if self.feedback_delay_hours < 0 or self.window_events < 1:
            raise ValueError("feedback_delay_hours must not be negative, window_events at least 1")
        if not self.alphas or any(not 0.0 < alpha <= 1.0 for alpha in self.alphas):
            raise ValueError(f"alphas must lie in (0, 1], got {self.alphas}")
        if not self.intervals or any(interval < 1 for interval in self.intervals):
            raise ValueError(f"intervals must be at least 1, got {self.intervals}")
        for name, allowed, values in (
            ("steps", STEPS, self.steps),
            ("qualities", QUALITIES, self.qualities),
        ):
            if not values or sorted(set(values) - set(allowed)):
                raise ValueError(f"{name} must be picked from {allowed}, got {values}")
        if self.protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {PROTOCOLS}, got {self.protocol!r}")

    @property
    def delay(self) -> timedelta:
        return timedelta(hours=self.feedback_delay_hours)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StudyConfig:
        if not isinstance(data, dict):
            raise ValueError("study config: expected a mapping at the top level")
        drifts = data.get("drifts", {})
        if not isinstance(drifts, dict):
            raise ValueError("drifts: expected a mapping of names to drift settings")
        return build_section(
            cls,
            {
                **data,
                "drifts": tuple(
                    (str(name), build_section(DriftConfig, section))
                    for name, section in drifts.items()
                ),
            },
        )

    @classmethod
    def load(cls, path: str) -> StudyConfig:
        with open(path, encoding="utf-8") as stream:
            return cls.from_dict(yaml.safe_load(stream))


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One model of the comparison: what adapts in it."""

    name: str
    title: str  # in the report
    adaptation: AdaptationConfig | None
    learning: ProfileLearningConfig | None
    short: str = ""  # on a figure; the title when empty

    @property
    def label(self) -> str:
        return self.short or self.title


def models(config: StudyConfig) -> tuple[ModelSpec, ...]:
    """The models of the main comparison, the static one first."""
    delay, window = config.delay, config.window_events

    def weights(**settings: Any) -> AdaptationConfig:
        return AdaptationConfig(feedback_delay=delay, window_events=window, **settings)

    def profiles() -> ProfileLearningConfig:
        return ProfileLearningConfig(feedback_delay=delay, window_events=window)

    return (
        ModelSpec("static", "Статическая модель", None, None),
        ModelSpec("weights", "Веса по формуле из плана", weights(), None, "Веса: формула"),
        ModelSpec(
            "weights-precision",
            "Веса по формуле из плана, качество «точность»",
            weights(quality="precision"),
            None,
            "Веса: «точность»",
        ),
        ModelSpec(
            "weights-errors",
            "Веса по минимуму ошибок на окне",
            weights(step="errors"),
            None,
            "Веса: минимум ошибок",
        ),
        ModelSpec("profiles", "Адаптация профилей", None, profiles(), "Профили"),
        ModelSpec(
            "profiles-weights",
            "Профили и веса по формуле из плана",
            weights(),
            profiles(),
            "Профили + веса: формула",
        ),
        ModelSpec(
            "profiles-errors",
            "Профили и веса по минимуму ошибок",
            weights(step="errors"),
            profiles(),
            "Профили + веса: минимум ошибок",
        ),
    )


@dataclass(frozen=True, slots=True)
class Setting:
    """One way to adapt the weights: what the sensitivity tries."""

    step: str
    quality: str
    alpha: float
    interval: int  # events between two updates

    @property
    def label(self) -> str:
        return f"{self.step}, {self.quality}, alpha {self.alpha:g}, every {self.interval}"


def settings(config: StudyConfig) -> tuple[Setting, ...]:
    """The grid of the sensitivity.

    Every alpha runs at the default interval and every interval at the default
    alpha, for each way to measure the quality and each way to step; a setting
    that comes out twice is run once. ``errors`` measures no quality, so it runs
    with the first quality of the config only.
    """
    found: dict[tuple[str, str, float, int], Setting] = {}
    for step in config.steps:
        for quality in config.qualities[: 1 if step == "errors" else len(config.qualities)]:
            for alpha in config.alphas:
                found[step, quality, alpha, DEFAULT_CHUNK] = Setting(
                    step, quality, alpha, DEFAULT_CHUNK
                )
            for interval in config.intervals:
                found.setdefault(
                    (step, quality, DEFAULT_ALPHA, interval),
                    Setting(step, quality, DEFAULT_ALPHA, interval),
                )
    return tuple(found.values())


# --- what comes out ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WeightRecord:
    """One correction of the weights in one run."""

    day: int  # counted from 1
    weights: RiskWeights  # after the correction
    quality: tuple[float, float, float]  # of the feedback window
    events: int  # in the feedback window


@dataclass(frozen=True, slots=True)
class DailyPoint:
    """One day of the period over the seeds; the counts are summed."""

    day: int
    normal: int  # ordinary events, the mean over the seeds
    alarms: dict[str, int]  # false alarms on ordinary events, summed, per model
    stale: dict[str, int]  # of those, the ones on the users the change touched
    weights: dict[str, RiskWeights]  # at the end of the day, the mean over the seeds


@dataclass(frozen=True, slots=True)
class Explanation:
    """Why a model kept raising false alarms after the change.

    Counted on ordinary events of the selection seeds, from the day of the change.
    """

    alarms: int
    stale: int  # on the users the change touched
    components: tuple[float, float, float]  # mean C, B and M of those events
    hopeless: int  # even the smallest component reaches the threshold
    factors: Counter  # by name, the factors that fired
    quality: tuple[float, float, float] | None  # mean in the feedback windows after the change


@dataclass(frozen=True, slots=True)
class Ceiling:
    """What fixed weights could do after the change, chosen with hindsight.

    Every combination of the grid is judged on the selection seeds after the
    change, so the detector is given the answer no adaptation can know. It is
    the ceiling of anything that only moves the weights.
    """

    weights: RiskWeights  # the combination with the fewest false alarms, of equals the most found
    alarms: int  # its false alarms on ordinary events, summed over the seeds
    detection: float  # its share of scenarios found
    tried: int  # combinations in the grid
    better: int  # of them, the ones with fewer false alarms than the configured weights
    median: float  # false alarms over the grid


@dataclass(slots=True)
class Scenario:
    """One change the organisation goes through, every model on it."""

    name: str
    drift: DriftConfig
    days: int
    events: int  # per dataset, the mean over the seeds
    scenarios: int  # attack scenarios per dataset, the mean
    before: dict[str, ThresholdSummary]  # per model, the selection seeds before the change
    after: dict[str, ThresholdSummary]  # ... and after it
    holdout_after: dict[str, ThresholdSummary]  # the holdout seeds, after it
    daily: list[DailyPoint]
    explained: dict[str, Explanation]
    history: dict[str, list[list[WeightRecord]]]  # per model, per selection seed
    ceiling: Ceiling


@dataclass(frozen=True, slots=True)
class SensitivityRow:
    """The weights adapted one way: how the model fared."""

    setting: Setting
    before: ThresholdSummary
    after: ThresholdSummary


@dataclass(slots=True)
class Study:
    """Everything the report is built from."""

    config: StudyConfig
    risk: RiskConfig
    models: tuple[ModelSpec, ...]
    scenarios: list[Scenario]
    sensitivity: list[SensitivityRow]
    environment: dict[str, str]


# --- the experiment ---------------------------------------------------------------


@dataclass(slots=True)
class _Run:
    """One model on one dataset."""

    scored: Scored
    days: np.ndarray  # the day of every event, counted from 1
    stale: np.ndarray  # the event's user is one the change touched
    factors: list[tuple[str, ...]]  # the factors that fired, per event
    updates: list[WeightRecord]


def study(
    config: StudyConfig,
    risk: RiskConfig,
    generator: GeneratorConfig,
    progress: Callable[[str], None] | None = None,
) -> Study:
    """Run every model on every dataset of every drift, then the sensitivity.

    ``progress`` is told what is going on: the whole run takes about twenty minutes.
    """

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    for name, drift in config.drifts:
        if drift.day >= generator.period.days:
            raise ValueError(f"drift {name!r} starts on day {drift.day}; the period is too short")

    specs = models(config)
    threshold = risk.threshold
    protocol = config.protocol
    scenarios: list[Scenario] = []
    kept: list[tuple[list[str], dict[str, Any], frozenset[str]]] = []  # 1st drift, selection
    for name, drift in config.drifts:
        variant = replace(generator, drift=drift)
        start = variant.period.start
        runs = {group: {spec.name: [] for spec in specs} for group in ("selection", "holdout")}
        for group, seeds in (("selection", config.seeds), ("holdout", config.holdout_seeds)):
            for seed in seeds:
                say(f"drift {name!r}: seed {seed}")
                dataset = build_dataset(variant, seed=seed)
                lines = [
                    json.dumps(event.to_dict(), ensure_ascii=False) for event in dataset.events
                ]
                changed = _changed_users(dataset)
                if name == config.drifts[0][0] and group == "selection":
                    kept.append((lines, dataset.baseline, changed))
                for spec in specs:
                    runs[group][spec.name].append(
                        _run(
                            lines,
                            dataset.baseline,
                            risk,
                            seed,
                            spec,
                            start,
                            changed,
                            protocol=protocol,
                        )
                    )
        scenarios.append(
            _scenario(name, drift, variant.period.days, runs, threshold, specs, risk.weights)
        )

    grid = settings(config)
    say(f"sensitivity: {len(grid)} settings on {len(config.seeds)} seeds")
    first = config.drifts[0][1]
    sensitivity = []
    for setting in grid:
        adaptation = AdaptationConfig(
            alpha=setting.alpha,
            window_events=config.window_events,
            feedback_delay=config.delay,
            quality=setting.quality,
            step=setting.step,
        )
        spec = ModelSpec(setting.label, setting.label, adaptation, None)
        runs = [
            _run(
                lines,
                baseline,
                risk,
                seed,
                spec,
                generator.period.start,
                changed,
                chunk=setting.interval,
                protocol=protocol,
            )
            for (lines, baseline, changed), seed in zip(kept, config.seeds, strict=True)
        ]
        sensitivity.append(
            SensitivityRow(
                setting,
                _period(runs, threshold, first.day, before=True),
                _period(runs, threshold, first.day, before=False),
            )
        )
    return Study(
        config=config,
        risk=risk,
        models=specs,
        scenarios=scenarios,
        sensitivity=sensitivity,
        environment=environment(),
    )


@dataclass(frozen=True, slots=True)
class _Items:
    """What the stream stored, in the shape ``collect`` reads."""

    scored: list[ScoredEvent]


def _score(
    lines: Sequence[str],
    baseline: dict[str, Any],
    risk: RiskConfig,
    spec: ModelSpec,
    chunk: int,
    protocol: str,
) -> tuple[list[ScoredEvent], Sequence[WeightUpdate]]:
    """The live events scored by the stream the way ``spec`` does; the weight corrections.

    ``warm`` plays the whole dataset. ``cold`` trains the ML model on the opening
    days, then starts the service the day after them with that model — the way a
    deployment loads it — and scores only what comes after.
    """
    events = [SecurityEvent.from_dict(json.loads(line)) for line in lines]
    live: Sequence[str] = lines
    model = None
    if protocol == "cold":
        end = events[0].timestamp + timedelta(days=risk.ml.training_window_days)
        opening = [event for event in events if event.timestamp < end]
        model, _ = train(Baseline.from_dict(baseline), risk, opening)
        live = [line for line, event in zip(lines, events, strict=True) if event.timestamp >= end]
        if not live:
            raise ValueError("the cold protocol needs events after the training window")
    sink = MemorySink()
    report = run_stream(
        live,
        Baseline.from_dict(baseline),
        risk,
        sink,
        batch=chunk,
        ml=model,
        adaptation=spec.adaptation,
        learning=spec.learning,
    )
    by_id = {event.event_id: event for event in events}
    items = [
        ScoredEvent.from_record(record, by_id[record["event"]["event_id"]])
        for record in sink.records
    ]
    return items, report.weight_history


def _run(
    lines: Sequence[str],
    baseline: dict[str, Any],
    risk: RiskConfig,
    seed: int,
    spec: ModelSpec,
    start: date,
    changed: frozenset[str] = frozenset(),
    chunk: int = DEFAULT_CHUNK,
    protocol: str = "warm",
) -> _Run:
    """Score one dataset the way ``spec`` and ``protocol`` do.

    ``changed`` names the users the drift touched; without it no alarm counts
    as theirs.
    """
    items, history = _score(lines, baseline, risk, spec, chunk, protocol)
    events = [item.event for item in items]
    return _Run(
        scored=collect(_Items(items), seed, "attack"),
        days=np.array([(event.timestamp.date() - start).days + 1 for event in events]),
        stale=np.array([event.user_id in changed for event in events]),
        factors=[tuple(factor.name for factor in item.risk.factors) for item in items],
        updates=[
            WeightRecord(
                (update.at.date() - start).days + 1,
                update.weights,
                update.quality,
                update.events,
            )
            for update in history
        ],
    )


def _changed_users(dataset: Dataset) -> frozenset[str]:
    """The users a drift moved or shifted to other hours: the generator's truth."""
    drift = dataset.drift or {}
    return frozenset(drift.get("moved_users", ())) | frozenset(drift.get("shifted_users", ()))


def _period(
    runs: Sequence[_Run], threshold: float, drift_day: int, *, before: bool
) -> ThresholdSummary:
    """The runs summarised at ``threshold`` over the days before or after the change."""
    rows = [
        masked_row(
            run.scored,
            threshold,
            run.days < drift_day if before else run.days >= drift_day,
        )
        for run in runs
    ]
    return summarise(rows)


def _scenario(
    name: str,
    drift: DriftConfig,
    days: int,
    runs: dict[str, dict[str, list[_Run]]],
    threshold: float,
    specs: tuple[ModelSpec, ...],
    initial: RiskWeights,
) -> Scenario:
    """Judge every model on one drift: before the change, after it, on the holdout seeds."""
    selection, holdout = runs["selection"], runs["holdout"]
    first = selection[specs[0].name]
    return Scenario(
        name=name,
        drift=drift,
        days=days,
        events=round(sum(run.scored.events for run in first) / len(first)),
        scenarios=round(sum(len(run.scored.groups) for run in first) / len(first)),
        before={
            spec.name: _period(selection[spec.name], threshold, drift.day, before=True)
            for spec in specs
        },
        after={
            spec.name: _period(selection[spec.name], threshold, drift.day, before=False)
            for spec in specs
        },
        holdout_after={
            spec.name: _period(holdout[spec.name], threshold, drift.day, before=False)
            for spec in specs
            if holdout[spec.name]
        },
        daily=_daily(selection, days, drift.day, [spec.name for spec in specs], threshold, initial),
        explained={
            spec.name: _explain(selection[spec.name], drift.day, threshold) for spec in specs
        },
        history={spec.name: [run.updates for run in selection[spec.name]] for spec in specs},
        ceiling=_ceiling(selection[specs[0].name], drift.day, threshold, initial),
    )


def _ceiling(
    runs: Sequence[_Run], drift_day: int, threshold: float, configured: RiskWeights
) -> Ceiling:
    """Judge every combination of the grid on the days after the change, with hindsight.

    The runs are the static model's: ``configured`` is what they were scored
    with, and the other combinations are counted against its false alarms.
    """
    grid = np.array([(item.context, item.behavioural, item.ml) for item in weight_grid()])
    alarms = np.zeros(len(grid))
    found = np.zeros(len(grid))
    own = scenarios = 0
    for run in runs:
        after = np.flatnonzero(run.days >= drift_day)
        place = np.full(run.scored.events, -1)  # an after-the-change event's row, -1 otherwise
        place[after] = np.arange(len(after))
        parts = run.scored.components[after]
        flagged = (parts @ grid.T) >= threshold  # events by combinations
        ordinary = run.scored.labels[after] == "normal"
        alarms += (flagged & ordinary[:, None]).sum(axis=0)
        own_risks = parts @ [configured.context, configured.behavioural, configured.ml]
        own += int(((own_risks >= threshold) & ordinary).sum())
        for group in run.scored.groups:
            rows = place[group.indices]
            if len(rows := rows[rows >= 0]):
                found += flagged[rows].any(axis=0)  # the scenario, for every combination
                scenarios += 1
    best = min(range(len(grid)), key=lambda index: (alarms[index], -found[index]))
    return Ceiling(
        weights=RiskWeights(*grid[best]),
        alarms=int(alarms[best]),
        detection=float(found[best] / scenarios),
        tried=len(grid),
        better=int((alarms < own).sum()),
        median=float(np.median(alarms)),
    )


def _daily(
    selection: dict[str, list[_Run]],
    days: int,
    drift_day: int,
    names: Sequence[str],
    threshold: float,
    initial: RiskWeights,
) -> list[DailyPoint]:
    """Day by day, over the seeds: ordinary events, false alarms, the weights at day's end."""
    points: list[DailyPoint] = []
    for day in range(1, days + 1):
        alarms, stale, weights = {}, {}, {}
        normal = 0
        for name in names:
            counts, theirs, ends = [], [], []
            for run in selection[name]:
                today = run.days == day
                ordinary = today & (run.scored.labels == "normal")
                false = ordinary & (run.scored.scores >= threshold)
                normal += int(ordinary.sum())
                counts.append(int(false.sum()))
                theirs.append(int((false & run.stale).sum()))
                ends.append(_weights_at(run.updates, day, initial))
            alarms[name] = sum(counts)
            stale[name] = sum(theirs)
            weights[name] = mean_weights(ends)
        points.append(DailyPoint(day, normal // len(names), alarms, stale, weights))
    return points


def _weights_at(updates: Sequence[WeightRecord], day: int, initial: RiskWeights) -> RiskWeights:
    """The weights in force at the end of ``day``: after the last correction by then."""
    for record in reversed(updates):
        if record.day <= day:
            return record.weights
    return initial


def mean_weights(ends: Sequence[RiskWeights]) -> RiskWeights:
    """The mean over the seeds; the weights still sum to 1."""
    return RiskWeights(
        *(sum(getattr(end, part) for end in ends) / len(ends) for part in COMPONENTS)
    )


def _explain(runs: Sequence[_Run], drift_day: int, threshold: float) -> Explanation:
    """What the false alarms after the change are made of, over the seeds."""
    alarms = stale = hopeless = 0
    components = np.zeros(len(COMPONENTS))
    factors: Counter = Counter()
    windows: list[tuple[float, float, float]] = []
    for run in runs:
        false = (run.days >= drift_day) & (run.scored.labels == "normal")
        false &= run.scored.scores >= threshold
        alarms += int(false.sum())
        stale += int((false & run.stale).sum())
        parts = run.scored.components[false]
        components += parts.sum(axis=0)
        hopeless += int((parts.min(axis=1) >= threshold).sum())
        factors.update(name for index in np.flatnonzero(false) for name in run.factors[index])
        windows += [record.quality for record in run.updates if record.day > drift_day]
    quality = tuple(float(value) for value in np.mean(windows, axis=0)) if windows else None
    return Explanation(
        alarms=alarms,
        stale=stale,
        components=tuple(float(value) for value in components / max(alarms, 1)),
        hopeless=hopeless,
        factors=factors,
        quality=quality,
    )
