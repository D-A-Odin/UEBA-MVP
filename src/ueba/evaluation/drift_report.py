"""The comparison of the adaptive models as files: CSV tables, figures and a Markdown report."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ueba.generator.config import DriftConfig
from ueba.pipeline.risk.model import COMPONENTS, RiskWeights

from . import plots
from .drift import DEFAULT_CHUNK, Scenario, Setting, Study, WeightRecord, mean_weights
from .metrics import Spread, share
from .report import _per_hundred_thousand, _percent, _table, _weights, _write_csv
from .sweep import ThresholdSummary

REPORT_FILE = "adaptation.md"
ON_FIGURE = ("static", "weights", "weights-errors", "profiles", "profiles-errors")
ON_WEIGHTS = ("weights", "weights-errors")  # the ways to adapt the weights drawn over the days
WEIGHT_WAYS = ("weights", "weights-precision", "weights-errors")  # the ways to choose the step
CLOSE = 0.05  # a difference within this share counts as no difference
COMPONENT_NAMES = {"context": "контекста", "behavioural": "поведения", "ml": "ML-компоненты"}
LETTERS = "CBM"
PROTOCOL_TEXT = {
    "chunks": "обучающие дни — одним пакетом без обратной связи, дальше порциями: адаптация "
    "начинается после окна обучения, и модель встречает изменение без предыстории",
    "stream": "весь датасет через поток (`python -m ueba stream`): службы принимают обратную "
    "связь с первого пакета, и модель встречает изменение с историей адаптации",
}
FILES = (
    ("`adaptation_models.csv`", "каждая модель на каждом сценарии: показатели до и после"),
    ("`adaptation_daily.csv`", "ложные тревоги и веса по дням"),
    ("`adaptation_weights.csv`", "история весов: каждая поправка на каждом seed"),
    ("`adaptation_sensitivity.csv`", "чувствительность весов к настройкам"),
    ("`adaptation_ceiling.csv`", "лучшие веса задним числом"),
    ("`drift_alarms_*.png`, `adaptive_weights_*.png`", "рисунки из отчёта"),
)
SUMMARY_COLUMNS = (
    "precision_mean",
    "recall_mean",
    "recall_std",
    "f1_mean",
    "false_positive_rate_mean",
    "normal_alarms_mean",
    "normal_alarms_min",
    "normal_alarms_max",
    "anomaly_alarms_mean",
    "detection_mean",
    "detection_min",
)


# --- small formatters ----------------------------------------------------------


def _count(value: Spread, digits: int = 1) -> str:
    """A count per seed with its spread over the seeds."""
    return f"{value.mean:.{digits}f} ± {value.std:.{digits}f}"


def _short(weights: RiskWeights) -> str:
    """Weights with two decimals: enough to see where they went."""
    return f"({weights.context:.2f}, {weights.behavioural:.2f}, {weights.ml:.2f})"


def _percent_of(value: float) -> str:
    return f"{value * 100:.0f} %"


def _share(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f} %"


def _triple(values: Sequence[float]) -> str:
    return ", ".join(
        f"{letter} = {value:.2f}" for letter, value in zip(LETTERS, values, strict=False)
    )


def _moved(start: float, end: float) -> str:
    if abs(end - start) < 0.01:  # a hundredth of the weight is no move
        return "не меняется"
    return "растёт" if end > start else "падает"


def _verdict(own: float, base: float) -> str:
    if own < base * (1 - CLOSE):
        return "меньше"
    if own > base * (1 + CLOSE):
        return "больше"
    return "столько же"


def _describe(drift: DriftConfig) -> str:
    """A drift in words, without the final stop."""
    moving = hours = ""
    if drift.moved_share:
        place = (
            "которого нет и в реестре сетей"
            if drift.external
            else "который есть в реестре сетей, но не в профилях"
        )
        moving = (
            f"{drift.moved_share * 100:.0f} % сотрудников работают из нового диапазона "
            f"{', '.join(drift.new_office)} ({place})"
        )
    if drift.shifted_share:
        hours = (
            f"{drift.shifted_share * 100:.0f} % сотрудников переходят на график "
            f"на {drift.shift_hours} ч позже"
        )
    return f"С {drift.day}-го дня " + ", ".join(part for part in (moving, hours) if part)


def _setting_name(setting: Setting) -> str:
    """One way to adapt the weights, in words."""
    quality = "" if setting.step == "errors" else f", качество {setting.quality}"
    return (
        f"шаг `{setting.step}`{quality}, α = {setting.alpha:g}, каждые {setting.interval} событий"
    )


def _figure_name(stem: str, scenario: Scenario) -> str:
    return f"{stem}_{scenario.name}.png"


# --- the report ----------------------------------------------------------------


def write_study(study: Study, out_dir: str | Path) -> list[Path]:
    """Write ``adaptation.md``, the CSV tables and the figures into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = out / REPORT_FILE
    report.write_text("\n".join(_markdown(study)) + "\n", encoding="utf-8")
    return [report, *_write_tables(study, out), *_draw_figures(study, out)]


def _markdown(study: Study) -> list[str]:
    sections = [
        line
        for number, scenario in enumerate(study.scenarios, start=2)
        for line in _scenario_section(study, scenario, number)
    ]
    return [
        "# Адаптивная модель при изменении поведения",
        "",
        *_table(["Что", "Значение"], _setup_rows(study)),
        "",
        "## 1. Итог",
        "",
        *_verdict_lines(study),
        "",
        *sections,
        *_sensitivity_section(study),
        "## Файлы",
        "",
        *_table(["Файл", "Что в нём"], [list(pair) for pair in FILES]),
        "",
    ]


def _alpha_of(study: Study) -> float:
    return next(spec.adaptation.alpha for spec in study.models if spec.adaptation is not None)


def _setup_rows(study: Study) -> list[list[str]]:
    config, risk = study.config, study.risk
    learning = next(spec.learning.confirmations for spec in study.models if spec.learning)
    first = study.scenarios[0]
    drifts = "; ".join(f"`{name}` — {_describe(drift)}" for name, drift in config.drifts)
    return [
        [
            "Модель",
            f"`configs/risk_model.yaml`: веса {_weights(risk.weights)}, "
            f"порог {risk.threshold:g}, ML-признаков: {len(risk.ml.features)}",
        ],
        ["Генератор", "`configs/generator.yaml`"],
        ["Сценарии изменения", drifts],
        ["Seed выбора", ", ".join(map(str, config.seeds))],
        ["Контрольные seed", ", ".join(map(str, config.holdout_seeds)) or "нет"],
        [
            "Обратная связь",
            f"метки приходят через {config.feedback_delay_hours:g} ч и стоят за подтверждения "
            f"аналитика; одно обновление смотрит на последние {config.window_events} событий",
        ],
        ["Протокол", PROTOCOL_TEXT[config.protocol]],
        [
            "Адаптация весов",
            f"w ← α·w + (1 − α)·Δ, α = {_alpha_of(study):g} (в диссертации 0.7–0.9); "
            f"поправка каждые {DEFAULT_CHUNK} событий потока",
        ],
        [
            "Обучение профилей",
            f"адрес или час работы усваивается после {learning} подтверждённых обычных событий",
        ],
        [
            "На одном датасете",
            f"{first.events} событий, {first.days} дней, {first.scenarios} сценариев атак",
        ],
        ["Положительный класс", "`attack`; аномалии относятся к отрицательному классу"],
        [
            "Окружение",
            ", ".join(f"{key}: {value}" for key, value in study.environment.items()),
        ],
        ["Создано", datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")],
    ]


def _verdict_lines(study: Study) -> list[str]:
    scenario = study.scenarios[0]
    lines = [
        _hypothesis(scenario),
        "",
        *(
            f"- **{spec.title}.** {_capital(_compare(scenario, spec.name))}"
            for spec in study.models
            if spec.name != "static"
        ),
        f"- **Потолок весов.** {_capital(_ceiling_line(study, scenario))}",
    ]
    if scenario.holdout_after:
        lines.append("- **Контрольные seed.** " + _capital(_holdout_line(study, scenario)))
    if len(study.scenarios) > 1:
        others = ", ".join(f"«{other.name}»" for other in study.scenarios[1:])
        lines.append(f"- Остальные сценарии ({others}) — в своих разделах ниже.")
    return lines


def _capital(sentence: str) -> str:
    return sentence[0].upper() + sentence[1:]


def _hypothesis(scenario: Scenario) -> str:
    """Whether the formula of the plan keeps the false alarms down after the change."""
    static = scenario.after["static"].normal_alarms.mean
    plan = scenario.after["weights"].normal_alarms
    best_name = min(WEIGHT_WAYS, key=lambda name: scenario.after[name].normal_alarms.mean)
    best = scenario.after[best_name].normal_alarms.mean
    name = scenario.name
    tail = (
        f"После изменения на обычных событиях тревог за seed: у статической модели {static:.1f}, "
        f"у модели с весами по формуле из плана — {_count(plan)}, у лучшего из трёх способов "
        f"выбрать поправку Δ — {best:.1f}."
    )
    head = (
        "Гипотеза этапа: адаптация весов по формуле w ← α·w + (1 − α)·Δ снижает долю ложных "
        "тревог после изменения поведения."
    )
    if best_name == "weights" and best < static * (1 - CLOSE):
        return f"{head} На seed выбора сценария «{name}» она подтверждается. {tail}"
    if best < static * (1 - CLOSE):
        return (
            f"{head} На seed выбора сценария «{name}» она подтверждается, но не поправкой из "
            f"плана, а способом `{best_name}`. {tail}"
        )
    return (
        f"{head} На seed выбора сценария «{name}» она **не подтверждается**: ни один из способов "
        f"выбрать поправку Δ не даёт меньше тревог, чем статическая модель. {tail}"
    )


def _compare(scenario: Scenario, name: str) -> str:
    static, own = scenario.after["static"], scenario.after[name]
    return (
        f"после изменения {_count(own.normal_alarms)} ложных тревог на обычных событиях за seed "
        f"против {static.normal_alarms.mean:.1f} у статической модели "
        f"({_verdict(own.normal_alarms.mean, static.normal_alarms.mean)}), "
        f"найдено {_percent(own.detection)} сценариев против {_percent(static.detection)}."
    )


def _ceiling_line(study: Study, scenario: Scenario) -> str:
    ceiling = scenario.ceiling
    static = scenario.after["static"]
    own = static.normal_alarms.mean * static.seeds
    return (
        f"лучшее из {ceiling.tried} сочетаний весов, выбранное задним числом по данным после "
        f"изменения, — {_short(ceiling.weights)}; ложных тревог на обычных событиях в сумме по "
        f"seed выбора — {ceiling.alarms} (у настроенных {_short(study.risk.weights)} — {own:.0f}); "
        f"лучше настроенных сочетаний — {ceiling.better} из {ceiling.tried}, "
        f"медиана по сетке — {ceiling.median:.0f}."
    )


def _holdout_line(study: Study, scenario: Scenario) -> str:
    parts = [
        f"{spec.label} — {_count(summary.normal_alarms)}"
        for spec in study.models
        if (summary := scenario.holdout_after.get(spec.name)) is not None
    ]
    return "после изменения ложных тревог на обычных событиях за seed: " + ", ".join(parts) + "."


def _scenario_section(study: Study, scenario: Scenario, number: int) -> list[str]:
    alarms = _figure_name("drift_alarms", scenario)
    weights = _figure_name("adaptive_weights", scenario)
    return [
        f"## {number}. Сценарий «{scenario.name}»",
        "",
        _describe(scenario.drift) + ".",
        "",
        *_table(
            [
                "Модель",
                "До: тревог за seed",
                "После: тревог за seed",
                "на 100 000",
                "из них на затронутых",
                "Найдено сценариев",
                "Recall по событиям",
                "Контрольные seed: тревог за seed",
                "найдено",
            ],
            _scenario_rows(study, scenario),
        ),
        "",
        "Тревоги — на обычных событиях, среднее ± стандартное отклонение по seed. "
        "«На затронутых» — тревоги на сотрудниках, которых коснулось изменение: "
        "в среднем за seed и их доля. «Лучшие веса задним числом» — одно сочетание весов "
        "на все seed, выбранное по данным после изменения: так модель получает ответ, "
        "которого адаптация знать не может.",
        "",
        f"![Ложные тревоги по дням]({alarms})",
        "",
        "В среднем за seed по seed выбора; дни с малым числом событий — выходные.",
        "",
        f"![Веса по дням]({weights})",
        "",
        "### Из чего состоят ложные тревоги после изменения",
        "",
        "Сумма по seed выбора, обычные события, с дня изменения.",
        "",
        *_table(
            [
                "Модель",
                "Тревог",
                "на затронутых сотрудниках",
                "Средние C, B, M на них",
                "Неизбежны при любых весах",
                "Качество в окне обратной связи: C, B, M",
                "Веса: начало → конец периода",
            ],
            _explained_rows(study, scenario),
        ),
        "",
        *_why(scenario),  # ends with a blank line: the next section starts clean
    ]


def _scenario_rows(study: Study, scenario: Scenario) -> list[list[str]]:
    seeds = len(study.config.seeds)
    rows = []
    for spec in study.models:
        before, after = scenario.before[spec.name], scenario.after[spec.name]
        explained = scenario.explained[spec.name]
        holdout = scenario.holdout_after.get(spec.name)
        rows.append(
            [
                spec.title,
                _count(before.normal_alarms),
                _count(after.normal_alarms),
                _per_hundred_thousand(after),
                f"{explained.stale / seeds:.1f} "
                f"({_percent_of(share(explained.stale, explained.alarms))})",
                _percent(after.detection),
                _share(after.recall.mean),
                "—" if holdout is None else _count(holdout.normal_alarms),
                "—" if holdout is None else _percent(holdout.detection),
            ]
        )
    ceiling = scenario.ceiling
    rows.append(
        [
            "**Лучшие веса задним числом**",
            "—",
            f"{ceiling.alarms / seeds:.1f}",
            "—",
            "—",
            _share(ceiling.detection),
            "—",
            "—",
            "—",
        ]
    )
    return rows


def _explained_rows(study: Study, scenario: Scenario) -> list[list[str]]:
    initial = study.risk.weights
    return [
        [
            spec.title,
            str(explained.alarms),
            f"{explained.stale} ({_percent_of(share(explained.stale, explained.alarms))})",
            _triple(explained.components),
            str(explained.hopeless),
            "—" if explained.quality is None else _triple(explained.quality),
            f"{_short(initial)} → {_short(scenario.daily[-1].weights[spec.name])}",
        ]
        for spec in study.models
        if (explained := scenario.explained[spec.name]) is not None
    ]


def _why(scenario: Scenario) -> list[str]:
    """The false alarms after the change, accounted for: paragraphs separated by blank lines."""
    static = scenario.explained["static"]
    lowest = COMPONENT_NAMES[COMPONENTS[int(np.argmin(static.components))]]
    highest = COMPONENT_NAMES[COMPONENTS[int(np.argmax(static.components))]]
    paragraphs = [
        f"После изменения у статической модели ложных тревог на обычных событиях — "
        f"{static.alarms}; из них на сотрудниках, которых коснулось изменение, — "
        f"{static.stale} ({_percent_of(share(static.stale, static.alarms))}). "
        f"Средние компоненты на этих событиях: {_triple(static.components)}; "
        f"выше всех — оценка {highest}, ниже всех — {lowest}.",
        f"Остаться тревогой при любых весах (когда даже наименьший компонент не ниже порога) "
        f"обречены только {static.hopeless} из {static.alarms}; остальные могла бы снять "
        f"развесовка в пользу {lowest}.",
    ]
    learned = scenario.explained["profiles"].alarms
    if learned < scenario.ceiling.alarms:
        paragraphs.append(
            f"Потолок этого пути — строка «Лучшие веса задним числом»: даже выбранные с "
            f"знанием будущего веса дают больше тревог ({scenario.ceiling.alarms}), чем "
            f"обучение профилей ({learned})."
        )
    else:
        paragraphs.append("Потолок этого пути — строка «Лучшие веса задним числом».")
    plan = scenario.explained["weights"]
    if plan.quality is not None:
        start, end = scenario.daily[0].weights["weights"], scenario.daily[-1].weights["weights"]
        moves = ", ".join(
            f"вес {COMPONENT_NAMES[part]} {_moved(getattr(start, part), getattr(end, part))} "
            f"с {getattr(start, part):.2f} до {getattr(end, part):.2f}"
            for part in COMPONENTS
        )
        paragraphs.append(
            "Формула из плана двигает веса к долям качества компонентов в окне обратной связи. "
            f"После изменения среднее качество в окнах: {_triple(plan.quality)}. "
            f"От начала периода к концу {moves}."
        )
    return [line for paragraph in paragraphs for line in (paragraph, "")]


def _sensitivity_section(study: Study) -> list[str]:
    rows = study.sensitivity
    static = study.scenarios[0].after["static"].normal_alarms
    table = [
        [
            row.setting.step,
            "—" if row.setting.step == "errors" else row.setting.quality,
            f"{row.setting.alpha:g}",
            str(row.setting.interval),
            _count(row.before.normal_alarms),
            _count(row.after.normal_alarms),
            _percent(row.after.detection),
            _share(row.after.recall.mean),
        ]
        for row in rows
    ]
    best = min(rows, key=lambda row: row.after.normal_alarms.mean)
    own = best.after.normal_alarms
    if own.mean >= static.mean * (1 - CLOSE):
        verdict = (
            "Ни одна из настроек не даёт заметно меньше тревог, чем статическая модель "
            f"({_count(static)} за seed); лучшие — {_setting_name(best.setting)}: {_count(own)}."
        )
    else:
        verdict = (
            f"Лучшие настройки — {_setting_name(best.setting)}: {_count(own)} тревог "
            f"после изменения против {_count(static)} у статической модели; разница "
            + (
                "больше разброса по seed."
                if static.mean - own.mean > max(static.std, own.std)
                else "в пределах разброса по seed."
            )
        )
    return [
        f"## {len(study.scenarios) + 2}. Чувствительность весов к настройкам (E5)",
        "",
        f"Сценарий «{study.scenarios[0].name}», seed выбора, веса без обучения профилей. "
        "α и интервал меняются по очереди при прочих настройках по умолчанию "
        f"(α = {_alpha_of(study):g}, каждые {DEFAULT_CHUNK} событий).",
        "",
        *_table(
            [
                "Шаг Δ",
                "Качество",
                "α",
                "Интервал",
                "До: тревог за seed",
                "После: тревог за seed",
                "Найдено сценариев",
                "Recall по событиям",
            ],
            table,
        ),
        "",
        verdict,
        "",
    ]


# --- tables --------------------------------------------------------------------


def _summary_cells(summary: ThresholdSummary) -> list[str]:
    return [
        f"{summary.precision.mean:.6f}",
        f"{summary.recall.mean:.6f}",
        f"{summary.recall.std:.6f}",
        f"{summary.f1.mean:.6f}",
        f"{summary.false_alarm_rate.mean:.8f}",
        f"{summary.normal_alarms.mean:.4f}",
        f"{summary.normal_alarms.minimum:.0f}",
        f"{summary.normal_alarms.maximum:.0f}",
        f"{summary.anomaly_alarms.mean:.4f}",
        f"{summary.detection.mean:.6f}",
        f"{summary.detection.minimum:.6f}",
    ]


def _model_rows(study: Study) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for scenario in study.scenarios:
        for spec in study.models:
            for period, group, summary in (
                ("before", "selection", scenario.before[spec.name]),
                ("after", "selection", scenario.after[spec.name]),
                ("after", "holdout", scenario.holdout_after.get(spec.name)),
            ):
                if summary is not None:
                    rows.append(
                        [
                            scenario.name,
                            spec.name,
                            period,
                            group,
                            summary.seeds,
                            f"{study.risk.threshold:g}",
                            *_summary_cells(summary),
                        ]
                    )
    return rows


def _daily_rows(study: Study) -> list[list[Any]]:
    return [
        [
            scenario.name,
            point.day,
            spec.name,
            point.normal,
            point.alarms[spec.name],
            point.stale[spec.name],
            f"{point.weights[spec.name].context:.4f}",
            f"{point.weights[spec.name].behavioural:.4f}",
            f"{point.weights[spec.name].ml:.4f}",
        ]
        for scenario in study.scenarios
        for point in scenario.daily
        for spec in study.models
    ]


def _weight_rows(study: Study) -> list[list[Any]]:
    return [
        [
            scenario.name,
            spec.name,
            seed,
            index,
            record.day,
            record.events,
            f"{record.weights.context:g}",
            f"{record.weights.behavioural:g}",
            f"{record.weights.ml:g}",
            *(f"{value:.4f}" for value in record.quality),
        ]
        for scenario in study.scenarios
        for spec in study.models
        for seed, history in zip(study.config.seeds, scenario.history[spec.name], strict=True)
        for index, record in enumerate(history, start=1)
    ]


def _sensitivity_rows(study: Study) -> list[list[Any]]:
    return [
        [
            row.setting.step,
            row.setting.quality,
            f"{row.setting.alpha:g}",
            row.setting.interval,
            *_summary_cells(row.before),
            *_summary_cells(row.after),
        ]
        for row in study.sensitivity
    ]


def _ceiling_rows(study: Study) -> list[list[Any]]:
    return [
        [
            scenario.name,
            f"{scenario.ceiling.weights.context:g}",
            f"{scenario.ceiling.weights.behavioural:g}",
            f"{scenario.ceiling.weights.ml:g}",
            scenario.ceiling.alarms,
            f"{scenario.ceiling.detection:.6f}",
            scenario.ceiling.tried,
            scenario.ceiling.better,
            f"{scenario.ceiling.median:.1f}",
        ]
        for scenario in study.scenarios
    ]


def _write_tables(study: Study, out: Path) -> list[Path]:
    before_after = (
        *(f"before_{name}" for name in SUMMARY_COLUMNS),
        *(f"after_{name}" for name in SUMMARY_COLUMNS),
    )
    return [
        _write_csv(
            out / "adaptation_models.csv",
            ("scenario", "model", "period", "seed_group", "seeds", "threshold", *SUMMARY_COLUMNS),
            _model_rows(study),
        ),
        _write_csv(
            out / "adaptation_daily.csv",
            (
                "scenario",
                "day",
                "model",
                "normal_events_mean",
                "false_alarms",
                "on_changed_users",
                "context",
                "behavioural",
                "ml",
            ),
            _daily_rows(study),
        ),
        _write_csv(
            out / "adaptation_weights.csv",
            (
                "scenario",
                "model",
                "seed",
                "update",
                "day",
                "events",
                "context",
                "behavioural",
                "ml",
                "quality_context",
                "quality_behavioural",
                "quality_ml",
            ),
            _weight_rows(study),
        ),
        _write_csv(
            out / "adaptation_sensitivity.csv",
            ("step", "quality", "alpha", "interval", *before_after),
            _sensitivity_rows(study),
        ),
        _write_csv(
            out / "adaptation_ceiling.csv",
            (
                "scenario",
                "context",
                "behavioural",
                "ml",
                "false_alarms",
                "detection",
                "tried",
                "better_than_configured",
                "median_false_alarms",
            ),
            _ceiling_rows(study),
        ),
    ]


# --- figures -------------------------------------------------------------------


def _average(history: Sequence[Sequence[WeightRecord]]) -> list[tuple[float, RiskWeights]]:
    """The corrections averaged over the seeds: the k-th correction of every seed together."""
    shortest = min(map(len, history), default=0)
    return [
        (
            sum(run[index].day for run in history) / len(history),
            mean_weights([run[index].weights for run in history]),
        )
        for index in range(shortest)
    ]


def _draw_figures(study: Study, out: Path) -> list[Path]:
    titles = {spec.name: spec.label for spec in study.models}
    written: list[Path] = []
    for scenario in study.scenarios:
        alarms = out / _figure_name("drift_alarms", scenario)
        weights = out / _figure_name("adaptive_weights", scenario)
        plots.drift_alarms(
            scenario.daily,
            [name for name in ON_FIGURE if name in titles],
            titles,
            scenario.drift.day,
            len(study.config.seeds),
            alarms,
        )
        plots.adaptive_weights(
            [
                (titles[name], _average(scenario.history[name]))
                for name in ON_WEIGHTS
                if name in titles
            ],
            study.risk.weights,
            scenario.drift.day,
            scenario.days,
            weights,
        )
        written += [alarms, weights]
    return written
