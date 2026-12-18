"""Figures of the report. The labels are in Russian: the figures go into the thesis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display: the report is written from a command line

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from ueba.pipeline.risk.model import RiskWeights  # noqa: E402

from .ablation import AblationRow  # noqa: E402
from .drift import DailyPoint  # noqa: E402
from .performance import Latency  # noqa: E402
from .scored import Scored  # noqa: E402
from .sweep import ThresholdSummary  # noqa: E402
from .weights import WeightRow  # noqa: E402

DPI = 150
LABELS = {"normal": "Обычные события", "anomaly": "Аномалии", "attack": "Атаки"}
COLORS = {"normal": "#2a9d8f", "anomaly": "#e9c46a", "attack": "#e76f51"}
SHIPPED, RECOMMENDED, HOLDOUT = "#6c757d", "#1d3557", "#c9184a"
STAGES = {"ml": "ML-модель", "pipeline": "Весь конвейер"}
PALETTE = ("#6c757d", "#c9184a", "#f4a261", "#e76f51", "#2a9d8f", "#8ecae6", "#1d3557")
COMPONENTS = {"context": "#e76f51", "behavioural": "#2a9d8f", "ml": "#457b9d"}
COMPONENT_LABELS = {
    "context": "Вес контекста (C)",
    "behavioural": "Вес поведения (B)",
    "ml": "Вес ML (M)",
}

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False, "font.size": 10})

#: A line to draw on a figure: position, colour, name.
Mark = tuple[float, str, str]


def _save(fig: matplotlib.figure.Figure, path: Path) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _marks(axis: matplotlib.axes.Axes, marks: Sequence[Mark]) -> None:
    for threshold, color, _ in marks:
        axis.axvline(threshold, color=color, linestyle="--", linewidth=1)


def score_distribution(scored: Scored, path: Path, marks: Sequence[Mark]) -> None:
    """Share of events of every label with a score no higher than R."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, color in COLORS.items():
        values = np.sort(scored.scores[scored.labels == label])
        if len(values):
            share = np.arange(1, len(values) + 1) / len(values)
            ax.step(values, share, where="post", color=color, label=LABELS[label])
    for threshold, color, name in marks:
        ax.axvline(threshold, color=color, linestyle="--", linewidth=1, label=name)
    ax.set(
        xlabel="Оценка риска R",
        ylabel="Доля событий с оценкой не выше R",
        ylim=(0, 1.02),
        xlim=(0, 1),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.grid(alpha=0.3)
    _save(fig, path)


def threshold_sweep(
    summaries: Sequence[ThresholdSummary],
    holdout: Sequence[ThresholdSummary],
    thesis_range: tuple[float, float],
    marks: Sequence[Mark],
    path: Path,
) -> None:
    """Scenarios found and false alarms against the threshold, over the seeds."""
    thresholds = [summary.threshold for summary in summaries]
    fig, (found, alarms) = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for axis in (found, alarms):
        axis.axvspan(*thesis_range, color="#e9ecef", label="Диапазон из диссертации")
        _marks(axis, marks)

    found.plot(
        thresholds,
        [summary.detection.mean * 100 for summary in summaries],
        color=SHIPPED,
        marker="o",
        label="Seed выбора",
    )
    found.fill_between(
        thresholds,
        [summary.detection.minimum * 100 for summary in summaries],
        [summary.detection.maximum * 100 for summary in summaries],
        color=SHIPPED,
        alpha=0.15,
    )
    if holdout:
        found.plot(
            [summary.threshold for summary in holdout],
            [summary.detection.mean * 100 for summary in holdout],
            color=HOLDOUT,
            linestyle=":",
            marker="o",
            label="Контрольные seed",
        )
    found.set(ylabel="Найдено сценариев, %", ylim=(40, 102))
    found.legend(loc="lower left")

    alarms.plot(
        thresholds,
        [summary.false_alarm_rate.mean * 1e5 for summary in summaries],
        color=SHIPPED,
        marker="o",
    )
    alarms.fill_between(
        thresholds,
        0,
        [summary.false_alarm_rate.maximum * 1e5 for summary in summaries],
        color=SHIPPED,
        alpha=0.15,
    )
    if holdout:
        alarms.plot(
            [summary.threshold for summary in holdout],
            [summary.false_alarm_rate.mean * 1e5 for summary in holdout],
            color=HOLDOUT,
            linestyle=":",
            marker="o",
        )
    alarms.set(ylabel="Ложные тревоги на 100 000 событий")
    for axis in (found, alarms):
        axis.set_xlabel("Порог")
        axis.grid(alpha=0.3)
    _save(fig, path)


def ranking_curves(scored: Scored, operating: float, path: Path) -> None:
    """ROC and precision-recall curves of one dataset, with the operating point."""
    false_rate, true_rate, _ = roc_curve(scored.positive, scored.scores)
    precision, recall, _ = precision_recall_curve(scored.positive, scored.scores)
    flagged = scored.scores >= operating
    positives, negatives = np.count_nonzero(scored.positive), np.count_nonzero(~scored.positive)
    hit = np.count_nonzero(flagged & scored.positive) / positives
    false = np.count_nonzero(flagged & ~scored.positive) / negatives
    name = f"Порог {operating:.2f}"

    fig, (roc, pr) = plt.subplots(1, 2, figsize=(11, 4))
    roc.plot(false_rate, true_rate, color=SHIPPED)
    roc.scatter([false], [hit], color=RECOMMENDED, zorder=3, label=name)
    roc.set(
        xscale="log",
        xlim=(1e-6, 1),
        ylim=(0, 1.02),
        xlabel="Доля ложных тревог",
        ylabel="Доля найденных атак",
        title="ROC",
    )
    roc.legend(loc="lower right")
    pr.plot(recall, precision, color=SHIPPED)
    pr.scatter(
        [hit], [precision[np.argmin(np.abs(recall - hit))]], color=RECOMMENDED, zorder=3, label=name
    )
    pr.set(
        xlim=(0, 1.02),
        ylim=(0, 1.02),
        xlabel="Полнота",
        ylabel="Точность",
        title="Precision-recall",
    )
    pr.legend(loc="lower left")
    for axis in (roc, pr):
        axis.grid(alpha=0.3)
    _save(fig, path)


def components(ablation: Sequence[AblationRow], path: Path) -> None:
    """Share of scenarios found by every combination of components, by attack type."""
    types = list(dict.fromkeys(summary.attack_type for row in ablation for summary in row.types))
    matrix = np.array(
        [
            [
                next(
                    (
                        found.detection.mean * 100
                        for found in row.types
                        if found.attack_type == name
                    ),
                    np.nan,
                )
                for name in types
            ]
            for row in ablation
        ]
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    image = ax.imshow(matrix, cmap="Greens", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(
        range(len(types)), [name.replace("_", " ") for name in types], rotation=20, ha="right"
    )
    ax.set_yticks(range(len(ablation)), [row.variant for row in ablation])
    for row, values in enumerate(matrix):
        for column, value in enumerate(values):
            if not np.isnan(value):
                shade = "black" if value < 70 else "white"
                ax.text(column, row, f"{value:.0f}", ha="center", va="center", color=shade)
    fig.colorbar(image, ax=ax, label="Найдено сценариев, %")
    _save(fig, path)


def weights_grid(
    rows: Sequence[WeightRow], step: float, marks: Sequence[tuple[WeightRow, str]], path: Path
) -> None:
    """The threshold each combination of weights is judged at: the higher, the more margin.

    The axes are the weights of the context and the behaviour; the rest goes to
    the ML component. A combination no threshold fits is left white.
    """
    size = round(1 / step)
    grid = np.full((size + 1, size + 1), np.nan)
    for row in rows:
        column, line = round(row.weights.context / step), round(row.weights.behavioural / step)
        if row.recommended is not None:
            grid[line, column] = row.recommended.threshold

    fig, ax = plt.subplots(figsize=(7, 5.5))
    image = ax.imshow(
        np.ma.masked_invalid(grid),
        cmap="YlGnBu",
        origin="lower",
        extent=(-0.5, size + 0.5, -0.5, size + 0.5),
        aspect="auto",
    )
    ax.set(
        xlabel="Вес контекста", ylabel="Вес поведения", title="Порог по правилу; остальное — вес ML"
    )
    ticks = np.arange(0, size + 1, 2)
    labels = [f"{tick * step:.1f}" for tick in ticks]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    for row, name in marks:
        ax.scatter(
            [row.weights.context / step],
            [row.weights.behavioural / step],
            facecolor="none",
            edgecolor=RECOMMENDED,
            s=120,
            label=name,
        )
    if marks:
        ax.legend(loc="upper right")
    fig.colorbar(image, ax=ax)
    _save(fig, path)


def throughput(rows: Sequence[Latency], path: Path) -> None:
    """Events per second against the batch size, for the forest and the whole pipeline."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for stage, color in (("ml", SHIPPED), ("pipeline", RECOMMENDED)):
        part = [row for row in rows if row.stage == stage]
        ax.plot(
            [row.batch_size for row in part],
            [row.throughput for row in part],
            marker="o",
            color=color,
            label=STAGES[stage],
        )
    ax.set(xscale="log", yscale="log", xlabel="Размер пакета, событий", ylabel="Событий в секунду")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    _save(fig, path)


def drift_alarms(
    daily: Sequence[DailyPoint],
    names: Sequence[str],
    titles: Mapping[str, str],
    drift_day: int,
    seeds: int,
    path: Path,
) -> None:
    """False alarms on ordinary events day by day, for every model: the mean over the seeds."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for index, name in enumerate(names):
        ax.plot(
            [point.day for point in daily],
            [point.alarms[name] / seeds for point in daily],
            marker="o",
            markersize=4,
            color=PALETTE[index % len(PALETTE)],
            label=titles[name],
        )
    ax.axvline(
        drift_day - 0.5, color="#1d3557", linestyle="--", linewidth=1, label="День изменения"
    )
    ax.set(
        xlabel="День периода",
        ylabel="Ложные тревоги на обычных событиях за день",
        xticks=[point.day for point in daily],
        ylim=(0, None),
    )
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, path)


def adaptive_weights(
    curves: Sequence[tuple[str, Sequence[tuple[float, RiskWeights]]]],
    initial: RiskWeights,
    drift_day: int,
    days: int,
    path: Path,
) -> None:
    """The weights over the days for every way to adapt them.

    A panel per way. Every point is one correction averaged over the seeds; the
    dotted lines are the weights the model started with.
    """
    fig, axes = plt.subplots(
        1, len(curves), figsize=(5.2 * len(curves), 4), sharey=True, squeeze=False
    )
    for ax, (title, points) in zip(axes[0], curves, strict=True):
        for part, color in COMPONENTS.items():
            ax.plot(
                [day for day, _ in points],
                [getattr(weights, part) for _, weights in points],
                marker="o",
                markersize=3,
                color=color,
                label=COMPONENT_LABELS[part],
            )
            ax.axhline(getattr(initial, part), color=color, linestyle=":", linewidth=1)
        ax.axvline(drift_day - 0.5, color="#1d3557", linestyle="--", linewidth=1)
        ax.set(title=title, xlabel="День периода", ylim=(0, 1), xticks=range(1, days + 1, 2))
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Вес")
    axes[0][0].legend(loc="upper right", fontsize=9)
    _save(fig, path)
