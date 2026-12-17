"""The evaluation as files: CSV tables, figures and a Markdown report."""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ueba.pipeline.risk.model import RiskWeights

from . import plots
from .ablation import AblationRow
from .experiment import Evaluation, FeatureSetResult
from .metrics import Ranking, Spread, spread
from .scenarios import TypeSummary
from .sweep import ThresholdSummary

REPORT_FILE = "summary.md"
PER_HUNDRED_THOUSAND = 1e5
TOP_WEIGHTS = 5

SWEEP_COLUMNS = (
    "seed",
    "threshold",
    "tp",
    "fp",
    "fn",
    "tn",
    "precision",
    "recall",
    "f1",
    "false_positive_rate",
    "false_negative_rate",
    "normal_alarms",
    "anomaly_alarms",
    "scenarios_found",
    "scenarios_total",
)

POSITIVE_CLASS_TEXT = {
    "attack": "`attack`; аномалии относятся к отрицательному классу: они необычны, но не атака",
    "attack_or_anomaly": "`attack` и `anomaly`",
}


# --- small formatters ----------------------------------------------------------


def _pm(value: Spread, digits: int = 3) -> str:
    return f"{value.mean:.{digits}f} ± {value.std:.{digits}f}"


def _percent(value: Spread, digits: int = 1) -> str:
    return f"{value.mean * 100:.{digits}f} %"


def _per_seed(value: Spread) -> str:
    return f"{value.mean:.1f}; максимум {value.maximum:.0f}"


def _per_hundred_thousand(summary: ThresholdSummary) -> str:
    return f"{summary.false_alarm_rate.mean * PER_HUNDRED_THOUSAND:.2f}"


def _found(summary: ThresholdSummary) -> str:
    return _percent(summary.detection)


def _threshold(summary: ThresholdSummary) -> str:
    return f"{summary.threshold:g}"


def _span(values: Sequence[int]) -> str:
    """A range of integers; one value when the minimum meets the maximum."""
    low, high = min(values), max(values)
    return f"{low}" if low == high else f"{low}–{high}"


def _weights(weights: RiskWeights) -> str:
    return f"({weights.context:g}, {weights.behavioural:g}, {weights.ml:g})"


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} с"
    minutes, rest = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes} мин {rest:02d} с"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} ч {minutes:02d} мин"


def _cell(summary: ThresholdSummary | None, render: Callable[[ThresholdSummary], str]) -> str:
    return "—" if summary is None else render(summary)


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> Path:
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _spread_of(places: Sequence[Ranking], name: str) -> Spread:
    return spread([getattr(place, name) for place in places])


def _at(summaries: Sequence[ThresholdSummary], threshold: float) -> ThresholdSummary:
    return next(summary for summary in summaries if summary.threshold == threshold)


def _type_of(row: AblationRow, attack_type: str) -> TypeSummary | None:
    return next((found for found in row.types if found.attack_type == attack_type), None)


# --- the report ----------------------------------------------------------------


def write_report(evaluation: Evaluation, out_dir: str | Path) -> list[Path]:
    """Write ``summary.md``, the CSV tables and the figures into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = out / REPORT_FILE
    report.write_text("\n".join(_markdown(evaluation)) + "\n", encoding="utf-8")
    return [report, *_write_tables(evaluation, out), *_draw_figures(evaluation, out)]


def _markdown(ev: Evaluation) -> list[str]:
    config, risk = ev.config, ev.risk
    seeds = ev.shipped
    anomalies = [int((scored.labels == "anomaly").sum()) for scored in seeds]
    blocks = _threshold_rows(
        f"Порог {risk.threshold:g} (как в конфиге)", ev.at_shipped, ev.holdout_at_shipped
    )
    if ev.recommended is not None and ev.operating != risk.threshold:
        blocks += [
            ["", "", ""],
            *_threshold_rows(
                f"Порог {ev.operating:g} (рекомендуемый)",
                _at(ev.summaries, ev.operating),
                ev.holdout_at_recommended,
            ),
        ]
    on_holdout = bool(ev.holdout_ranking)
    return [
        "# Оценка качества модели риска",
        "",
        *_table(
            ["Что", "Значение"],
            [
                [
                    "Модель",
                    f"`configs/risk_model.yaml`: веса {_weights(risk.weights)}, "
                    f"порог {risk.threshold:g}, ML-признаков: {len(risk.ml.features)}",
                ],
                ["Генератор", "`configs/generator.yaml`"],
                ["Seed выбора", ", ".join(map(str, config.seeds))],
                ["Контрольные seed", ", ".join(map(str, config.holdout_seeds)) or "нет"],
                ["Положительный класс", POSITIVE_CLASS_TEXT[config.positive_class]],
                [
                    "На одном датасете",
                    f"{_span([scored.events // 1000 for scored in seeds])} тыс. событий, "
                    f"{_span([len(scored.groups) for scored in seeds])} сценариев атак, "
                    f"{_span(anomalies)} аномалий",
                ],
                [
                    "Диапазон порога из диссертации",
                    f"{config.thesis_range[0]:g}–{config.thesis_range[1]:g}",
                ],
                [
                    "Правило выбора",
                    "наибольшая доля найденных сценариев при доле ложных тревог не выше "
                    f"{config.max_false_alarm_rate:.1%}; из равных — наибольший порог",
                ],
                [
                    "Окружение",
                    ", ".join(f"{key}: {value}" for key, value in ev.environment.items()),
                ],
                ["Создано", datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")],
            ],
        ),
        "",
        "## 1. Итог",
        "",
        *_verdict(ev),
        "",
        "Сценарий считается найденным, если хотя бы одно его событие достигло порога. "
        "Среднее ± стандартное отклонение по seed.",
        "",
        *_table(
            ["Показатель", "Seed выбора", "Контрольные seed"],
            [
                [
                    "ROC-AUC",
                    _pm(_spread_of(ev.selection_ranking, "roc_auc")),
                    _pm(_spread_of(ev.holdout_ranking, "roc_auc")) if on_holdout else "—",
                ],
                [
                    "PR-AUC (average precision)",
                    _pm(_spread_of(ev.selection_ranking, "pr_auc")),
                    _pm(_spread_of(ev.holdout_ranking, "pr_auc")) if on_holdout else "—",
                ],
                [
                    "Доля атак среди событий",
                    _pm(_spread_of(ev.selection_ranking, "prevalence"), 4),
                    _pm(_spread_of(ev.holdout_ranking, "prevalence"), 4) if on_holdout else "—",
                ],
                ["", "", ""],
                *blocks,
            ],
        ),
        "",
        *_sweep_section(ev),
        *_types_section(ev),
        *_feature_sets_section(ev),
        *_ablation_section(ev),
        *_weights_section(ev),
        *_performance_section(ev),
        *_files_section(),
    ]


def _verdict(ev: Evaluation) -> list[str]:
    risk = ev.risk
    default_set = next(name for name, choice in ev.config.ml_feature_sets if choice == "default")
    lines = []
    if ev.recommended is None:
        lines.append("- Ни один порог сетки не укладывается в бюджет ложных тревог.")
    else:
        found = ev.recommended
        line = (
            f"- **Порог — {found.threshold:g}.** "
            f"На seed выбора найдено {_percent(found.detection)} "
            f"сценариев при {_per_hundred_thousand(found)} ложных тревогах на 100 000 событий."
        )
        if found.threshold == risk.threshold:
            line += " Совпадает с порогом в конфиге."
        else:
            line += (
                f" Порог {risk.threshold:g}, как в конфиге, даёт "
                f"{_percent(ev.at_shipped.detection)} при {_per_hundred_thousand(ev.at_shipped)}."
            )
        if ev.holdout_at_recommended is not None:
            checked = ev.holdout_at_recommended
            line += (
                f" На контрольных seed: {_percent(checked.detection)} "
                f"при {_per_hundred_thousand(checked)}."
            )
        lines.append(line)
    chosen = next(result for result in ev.feature_sets if result.name == ev.chosen_feature_set)
    lines.append(
        f"- **Набор признаков ML.** По тому же правилу лучший — `{chosen.name}` "
        f"({len(chosen.features)} признаков)."
        + (
            " Совпадает с конфигом."
            if chosen.choice == "default"
            else f" В конфиге — `{default_set}`."
        )
    )
    own = ev.shipped_weights_row.recommended if ev.shipped_weights_row else None
    best = ev.best_weights.recommended if ev.best_weights else None
    if best is not None and own is not None:
        line = (
            f"- **Веса.** Лучшее сочетание сетки — {_weights(ev.best_weights.weights)}: "
            f"на seed выбора найдено {_percent(best.detection)} при пороге {best.threshold:g}. "
            f"Исходные {_weights(risk.weights)} — {_percent(own.detection)} "
            f"при пороге {own.threshold:g}."
        )
        if ev.holdout_best_weights is not None and ev.holdout_at_recommended is not None:
            line += (
                f" На контрольных seed: лучшее — {_percent(ev.holdout_best_weights.detection)}, "
                f"исходные — {_percent(ev.holdout_at_recommended.detection)}."
            )
        lines.append(line)
    return lines


def _threshold_rows(
    title: str, selection: ThresholdSummary, holdout: ThresholdSummary | None
) -> list[list[str]]:
    def pair(render: Callable[[ThresholdSummary], str]) -> list[str]:
        return [_cell(summary, render) for summary in (selection, holdout)]

    return [
        [f"**{title}**", "", ""],
        ["precision", *pair(lambda summary: _pm(summary.precision))],
        ["recall по событиям", *pair(lambda summary: _pm(summary.recall))],
        ["F1", *pair(lambda summary: _pm(summary.f1))],
        ["Найдено сценариев", *pair(_found)],
        ["Ложные тревоги на 100 000 событий", *pair(_per_hundred_thousand)],
        [
            "Из них на обычных событиях, за seed",
            *pair(lambda summary: _per_seed(summary.normal_alarms)),
        ],
        ["Тревоги на аномалиях, за seed", *pair(lambda summary: _per_seed(summary.anomaly_alarms))],
    ]


def _sweep_section(ev: Evaluation) -> list[str]:
    low, high = ev.config.thesis_range
    holdout = {summary.threshold: summary for summary in ev.holdout_summaries}
    rows = [
        [
            f"{summary.threshold:g}" + (" ★" if low <= summary.threshold <= high else ""),
            _percent(summary.detection),
            _pm(summary.precision),
            _pm(summary.recall),
            _pm(summary.f1),
            _per_hundred_thousand(summary),
            _per_seed(summary.normal_alarms),
            _per_seed(summary.anomaly_alarms),
            _cell(holdout.get(summary.threshold), _found),
        ]
        for summary in ev.summaries
    ]
    return [
        "## 2. Перебор порога",
        "",
        "★ — внутри диапазона из диссертации.",
        "",
        *_table(
            [
                "Порог",
                "Найдено сценариев",
                "Precision",
                "Recall",
                "F1",
                "Ложные тревоги на 100 000",
                "На обычных событиях, за seed",
                "Тревоги на аномалиях, за seed",
                "Найдено на контрольных seed",
            ],
            rows,
        ),
        "",
        "![Перебор порога](threshold_sweep.png)",
        "",
        f"Распределение оценок и кривые построены для seed {ev.reference.seed}.",
        "",
        "![Распределение оценок](score_distribution.png)",
        "",
        "![ROC и precision-recall](ranking_curves.png)",
        "",
    ]


def _types_section(ev: Evaluation) -> list[str]:
    return [
        f"## 3. Обнаружение по типам атак (порог {ev.operating:g})",
        "",
        *_table(
            [
                "Тип атаки",
                "Сценариев на seed",
                "Найдено",
                "Событий до первой тревоги",
                "Время до первой тревоги",
            ],
            [
                [
                    found.attack_type,
                    f"{found.scenarios_per_seed.mean:.1f}",
                    _percent(found.detection),
                    f"{found.missed_events.mean:.1f}",
                    _duration(found.delay.mean),
                ]
                for found in ev.types
            ],
        ),
        "",
    ]


def _feature_set_row(result: FeatureSetResult) -> list[str]:
    picked = result.recommended
    return [
        f"`{result.name}`",
        str(len(result.features)),
        _pm(result.roc_auc),
        _pm(result.pr_auc),
        _cell(picked, _threshold),
        _cell(picked, _found),
        _cell(picked, _per_hundred_thousand),
        _cell(result.holdout, _found),
        _cell(result.holdout, _per_hundred_thousand),
    ]


def _feature_sets_section(ev: Evaluation) -> list[str]:
    return [
        "## 4. Набор признаков ML",
        "",
        "Каждый набор судится по общему правилу: свой порог в рамках бюджета ложных тревог, "
        "потом проверка на контрольных seed.",
        "",
        *_table(
            [
                "Набор",
                "Признаков",
                "ROC-AUC",
                "PR-AUC",
                "Порог по правилу",
                "Найдено (выбор)",
                "Ложные на 100 000 (выбор)",
                "Найдено (контроль)",
                "Ложные на 100 000 (контроль)",
            ],
            [_feature_set_row(result) for result in ev.feature_sets],
        ),
        "",
        f"Лучший набор — `{ev.chosen_feature_set}`.",
        "",
    ]


def _ablation_section(ev: Evaluation) -> list[str]:
    rows = [
        [
            row.variant,
            _pm(row.roc_auc),
            _pm(row.pr_auc),
            _threshold(row.operating) + ("" if row.recommended is not None else "*"),
            _percent(row.operating.detection),
            _per_hundred_thousand(row.operating),
            f"{_pm(row.best_f1.f1)} при {row.best_f1.threshold:g}",
        ]
        for row in ev.ablation
    ]
    types = list(dict.fromkeys(found.attack_type for row in ev.ablation for found in row.types))
    matrix = [
        [row.variant]
        + [
            _percent(_type_of(row, name).detection, 0) if _type_of(row, name) else "—"
            for name in types
        ]
        for row in ev.ablation
    ]
    return [
        "## 5. Вклад компонентов",
        "",
        "C — контекст, B — поведение, M — ML. Площади от порога не зависят; остальное — "
        "при пороге по общему правилу.",
        "",
        *_table(
            [
                "Компоненты",
                "ROC-AUC",
                "PR-AUC",
                "Порог",
                "Найдено сценариев",
                "Ложные тревоги на 100 000",
                "Лучший F1 на сетке",
            ],
            rows,
        ),
        "",
        "Найдено сценариев по типам атак, при том же пороге:",
        "",
        *_table(["Компоненты", *types], matrix),
        "",
        *(
            [
                "* Ни один порог сетки не уложился в бюджет ложных тревог; "
                "показан порог лучшего F1.",
                "",
            ]
            if any(row.recommended is None for row in ev.ablation)
            else []
        ),
        "![Вклад компонентов](components.png)",
        "",
    ]


def _weights_section(ev: Evaluation) -> list[str]:
    top = [row for row in ev.weights[:TOP_WEIGHTS] if row.recommended is not None]
    lines = [
        "## 6. Веса компонентов",
        "",
        f"Сетка: {len(ev.weights)} сочетаний с шагом {ev.config.weights_step:g}. "
        "Каждое судится по общему правилу на seed выбора. Лучшие:",
        "",
        *_table(
            [
                "Веса (C, B, M)",
                "Порог по правилу",
                "Найдено сценариев",
                "Ложные тревоги на 100 000",
            ],
            [
                [
                    _weights(row.weights),
                    _threshold(row.recommended),
                    _percent(row.recommended.detection),
                    _per_hundred_thousand(row.recommended),
                ]
                for row in top
            ],
        ),
        "",
        "![Сетка весов](weights.png)",
        "",
    ]
    own = ev.shipped_weights_row.recommended if ev.shipped_weights_row else None
    if own is not None:
        lines += [
            f"Исходные веса {_weights(ev.risk.weights)}: порог {own.threshold:g} по правилу, "
            f"найдено {_percent(own.detection)}, "
            f"ложных тревог {_per_hundred_thousand(own)} на 100 000.",
            "",
        ]
    return lines


def _performance_section(ev: Evaluation) -> list[str]:
    single = [row for row in ev.performance if row.batch_size == 1]
    by_size = {(row.stage, row.batch_size): row for row in ev.performance}
    sizes = sorted({row.batch_size for row in ev.performance if row.batch_size > 1})

    def per_second(row) -> str:
        return f"{row.throughput:.0f}"

    return [
        "## 7. Производительность",
        "",
        f"Замеры на seed {ev.config.seeds[0]} после обучающих дней. Время на событие — "
        "в микросекундах; в пакете оно приходится на одно событие. От запуска к запуску "
        "и от машины к машине цифры меняются.",
        "",
        *_table(
            ["Этап", "p50", "p95", "p99", "Событий в секунду"],
            [
                [row.stage, f"{row.p50:.0f}", f"{row.p95:.0f}", f"{row.p99:.0f}", per_second(row)]
                for row in single
            ],
        ),
        "",
        *_table(
            [
                "Пакет, событий",
                "ML: мкс на событие",
                "ML: событий в секунду",
                "Конвейер: мкс на событие",
                "Конвейер: событий в секунду",
            ],
            [
                [
                    size,
                    f"{by_size[('ml', size)].p50:.0f}",
                    per_second(by_size[("ml", size)]),
                    f"{by_size[('pipeline', size)].p50:.0f}",
                    per_second(by_size[("pipeline", size)]),
                ]
                for size in sizes
            ],
        ),
        "",
        "![Пропускная способность](throughput.png)",
        "",
    ]


def _files_section() -> list[str]:
    return [
        "## Файлы",
        "",
        *_table(
            ["Файл", "Что в нём"],
            [
                ["`threshold_sweep.csv`", "перебор порога: строка на seed и порог"],
                ["`scenarios.csv`", "каждый сценарий на seed выбора: пик, найден ли, задержка"],
                ["`feature_sets.csv`", "наборы признаков ML"],
                [
                    "`ablation.csv`, `ablation_types.csv`",
                    "сочетания компонентов: показатели и обнаружение по типам атак",
                ],
                ["`weights.csv`", "сетка весов"],
                ["`performance.csv`", "задержки и пропускная способность"],
                ["`*.png`", "рисунки из отчёта"],
            ],
        ),
        "",
    ]


# --- tables --------------------------------------------------------------------


def _write_tables(ev: Evaluation, out: Path) -> list[Path]:
    feature_sets = [
        [
            result.name,
            result.choice,
            " ".join(result.features),
            f"{result.roc_auc.mean:.6f}",
            f"{result.roc_auc.std:.6f}",
            f"{result.pr_auc.mean:.6f}",
            f"{result.pr_auc.std:.6f}",
            _cell(result.recommended, _threshold),
            _cell(result.recommended, lambda summary: f"{summary.detection.mean:.6f}"),
            _cell(result.recommended, lambda summary: f"{summary.false_alarm_rate.mean:.8f}"),
            _cell(result.holdout, lambda summary: f"{summary.detection.mean:.6f}"),
            _cell(result.holdout, lambda summary: f"{summary.false_alarm_rate.mean:.8f}"),
        ]
        for result in ev.feature_sets
    ]
    ablation = [
        [
            row.variant,
            f"{row.roc_auc.mean:.6f}",
            f"{row.roc_auc.std:.6f}",
            f"{row.pr_auc.mean:.6f}",
            f"{row.pr_auc.std:.6f}",
            _cell(row.recommended, _threshold),
            _threshold(row.operating),
            f"{row.operating.detection.mean:.6f}",
            f"{row.operating.false_alarm_rate.mean:.8f}",
            _threshold(row.best_f1),
            f"{row.best_f1.f1.mean:.6f}",
        ]
        for row in ev.ablation
    ]
    ablation_types = [
        [
            row.variant,
            found.attack_type,
            f"{found.detection.mean:.6f}",
            f"{found.detection.minimum:.6f}",
            f"{found.missed_events.mean:.4f}",
            f"{found.delay.mean:.3f}",
        ]
        for row in ev.ablation
        for found in row.types
    ]
    weights = [
        [
            f"{row.weights.context:g}",
            f"{row.weights.behavioural:g}",
            f"{row.weights.ml:g}",
            _cell(row.recommended, _threshold),
            _cell(row.recommended, lambda summary: f"{summary.detection.mean:.6f}"),
            _cell(row.recommended, lambda summary: f"{summary.detection.minimum:.6f}"),
            _cell(row.recommended, lambda summary: f"{summary.false_alarm_rate.mean:.8f}"),
            _cell(row.recommended, lambda summary: f"{summary.normal_alarms.mean:.4f}"),
            _threshold(row.best_f1),
            f"{row.best_f1.f1.mean:.6f}",
        ]
        for row in ev.weights
    ]
    return [
        _write_csv(
            out / "threshold_sweep.csv",
            SWEEP_COLUMNS,
            ([row.to_dict()[name] for name in SWEEP_COLUMNS] for row in ev.rows),
        ),
        _write_csv(
            out / "scenarios.csv",
            (
                "seed",
                "scenario_id",
                "attack_type",
                "events",
                "peak",
                "detected",
                "first_alert",
                "missed_events",
                "delay_seconds",
            ),
            (
                [
                    seed,
                    verdict.scenario_id,
                    verdict.attack_type,
                    verdict.events,
                    f"{verdict.peak:.6f}",
                    int(verdict.detected),
                    "" if verdict.first_alert is None else verdict.first_alert,
                    verdict.missed_events,
                    f"{verdict.delay:.3f}",
                ]
                for seed, verdicts in zip(ev.config.seeds, ev.verdicts, strict=True)
                for verdict in verdicts
            ),
        ),
        _write_csv(
            out / "feature_sets.csv",
            (
                "name",
                "choice",
                "features",
                "roc_auc_mean",
                "roc_auc_std",
                "pr_auc_mean",
                "pr_auc_std",
                "recommended_threshold",
                "detection_mean",
                "false_alarm_rate_mean",
                "holdout_detection_mean",
                "holdout_false_alarm_rate_mean",
            ),
            feature_sets,
        ),
        _write_csv(
            out / "ablation.csv",
            (
                "variant",
                "roc_auc_mean",
                "roc_auc_std",
                "pr_auc_mean",
                "pr_auc_std",
                "recommended_threshold",
                "operating_threshold",
                "detection_mean",
                "false_alarm_rate_mean",
                "best_f1_threshold",
                "best_f1_mean",
            ),
            ablation,
        ),
        _write_csv(
            out / "ablation_types.csv",
            (
                "variant",
                "attack_type",
                "detection_mean",
                "detection_min",
                "missed_events_mean",
                "delay_mean_seconds",
            ),
            ablation_types,
        ),
        _write_csv(
            out / "weights.csv",
            (
                "context",
                "behavioural",
                "ml",
                "recommended_threshold",
                "detection_mean",
                "detection_min",
                "false_alarm_rate_mean",
                "normal_alarms_mean",
                "best_f1_threshold",
                "best_f1_mean",
            ),
            weights,
        ),
        _write_csv(
            out / "performance.csv",
            (
                "stage",
                "batch_size",
                "events",
                "p50_us",
                "p95_us",
                "p99_us",
                "throughput_events_per_s",
            ),
            (
                [
                    row.stage,
                    row.batch_size,
                    row.events,
                    f"{row.p50:.3f}",
                    f"{row.p95:.3f}",
                    f"{row.p99:.3f}",
                    f"{row.throughput:.1f}",
                ]
                for row in ev.performance
            ),
        ),
    ]


# --- figures -------------------------------------------------------------------


def _marks(ev: Evaluation) -> list[plots.Mark]:
    marks = [(ev.risk.threshold, plots.SHIPPED, f"Порог конфига {ev.risk.threshold:g}")]
    if ev.recommended is not None and ev.recommended.threshold != ev.risk.threshold:
        marks.append((ev.recommended.threshold, plots.RECOMMENDED, "Рекомендуемый порог"))
    return marks


def _draw_figures(ev: Evaluation, out: Path) -> list[Path]:
    score_distribution, threshold_sweep, curves, components, grid, speed = (
        out / name
        for name in (
            "score_distribution.png",
            "threshold_sweep.png",
            "ranking_curves.png",
            "components.png",
            "weights.png",
            "throughput.png",
        )
    )
    weight_marks = [
        (row, name)
        for row, name in (
            (ev.shipped_weights_row, "Веса конфига"),
            (ev.best_weights, "Лучшее сочетание"),
        )
        if row is not None
    ]
    marks = _marks(ev)
    plots.score_distribution(ev.reference, score_distribution, marks)
    plots.threshold_sweep(
        ev.summaries, ev.holdout_summaries, ev.config.thesis_range, marks, threshold_sweep
    )
    plots.ranking_curves(ev.reference, ev.operating, curves)
    plots.components(ev.ablation, components)
    plots.weights_grid(ev.weights, ev.config.weights_step, weight_marks, grid)
    plots.throughput(ev.performance, speed)
    return [score_distribution, threshold_sweep, curves, components, grid, speed]
