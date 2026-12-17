# Потоковая UEBA-система с адаптивной моделью оценки риска (MVP)

MVP-прототип по теме магистерской диссертации **«Потоковая система контекстного и
поведенческого анализа событий информационной безопасности с адаптивной моделью
оценки риска»** (НГТУ им. Р.Е. Алексеева).

Система получает поток событий информационной безопасности, вычисляет для каждого
события оценку риска и выявляет аномальное поведение пользователей. Для тестирования
используется генератор синтетических событий с известной разметкой.

## Архитектура

```mermaid
flowchart LR
    G[Event Generator] -->|security_events_raw| K1[(Kafka)]
    K1 --> N[Normalization] --> F[Feature Extraction]
    F -->|security_events_enriched| K2[(Kafka)]
    K2 --> R[Risk-score Engine]
    R -->|security_events_scored| K3[(Kafka)]
    K3 --> CH[(ClickHouse)] --> GR[Grafana]
```

Модель риска: `R(e) = w_c·C(e) + w_b·B(e) + w_m·M(e)`, где `C` — контекстная оценка,
`B` — поведенческая, `M` — оценка Isolation Forest. Веса компонентов периодически
пересчитываются по накопленным ошибкам классификации.

Ядро (генератор, признаки, risk-engine, метрики) не зависит от внешних сервисов и
запускается in-process. Kafka, ClickHouse и Grafana подключаются как адаптеры.

## Структура репозитория

```
src/ueba/
  domain/       модели события и профиля пользователя
  generator/    синтетические события и сценарии атак
  pipeline/     нормализация, признаки, risk-score engine
  transport/    in-process и Kafka транспорт
  storage/      хранилища результатов (JSONL, ClickHouse)
  evaluation/   метрики качества и производительности
configs/        параметры генератора и модели риска
deploy/         docker-compose, схема ClickHouse, дашборды Grafana
docs/           план MVP и проектные решения
tests/          pytest
```

## Быстрый старт

Нужен Python 3.11+.

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows, Git Bash; в PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest                             # тесты
ruff check .                       # линтер
```

Для полного стека понадобится Docker и дополнительные зависимости:
`pip install -e ".[ml,kafka,clickhouse,plotting]"`.

## Статус

Реализован этап 0 (каркас проекта и доменные модели). Дальше — этап 1, генератор
синтетических событий. Подробный план с критериями приёмки:
[docs/mvp-plan.md](docs/mvp-plan.md).
