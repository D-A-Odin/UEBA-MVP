"""Assembly of the dataset: normal traffic with anomalies and attacks woven in."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Any

from ueba.domain.events import Label, SecurityEvent
from ueba.generator.attacks import Schedule, generate_anomalies, generate_attacks
from ueba.generator.behaviour import normal_events
from ueba.generator.config import GeneratorConfig
from ueba.generator.drift import UserDrift, assign_drift
from ueba.generator.events import materialize
from ueba.generator.org import build_organisation

DATASET_FILE = "dataset.jsonl"
BASELINE_FILE = "baseline.json"
SUMMARY_FILE = "summary.json"


@dataclass(frozen=True, slots=True)
class Dataset:
    events: list[SecurityEvent]
    baseline: dict[str, Any]
    drift: dict[str, Any] | None = None  # what changed and for whom; None without drift


def build_dataset(config: GeneratorConfig, seed: int | None = None) -> Dataset:
    """Synthetic events of the whole period in time order, plus the baseline for the detector."""
    seed = config.seed if seed is None else seed
    rng = Random(seed)
    org = build_organisation(config.organisation, config.behaviour, rng)
    humans = [user for user in org.users.values() if not user.is_service_account]
    drifts = assign_drift(org.users.values(), config.drift, config.period, rng)

    drafts = [
        draft
        for user in org.users.values()
        for draft in normal_events(
            user,
            config.behaviour,
            config.period,
            config.organisation.networks,
            rng,
            drifts.get(user.user_id),
        )
    ]
    schedule: Schedule = {}
    drafts += generate_anomalies(config.anomalies, org, humans, config.period, rng, schedule)
    drafts += generate_attacks(config.attacks, org, humans, config.period, rng, schedule)
    return Dataset(
        materialize(drafts),
        baseline=_baseline(config, org, seed),
        drift=_drift_summary(drifts),
    )


def _baseline(config: GeneratorConfig, org: Any, seed: int) -> dict[str, Any]:
    """What a detector knows before the stream starts: profiles and the environment."""
    networks = config.organisation.networks
    drift = config.drift
    # A range that is in the inventory is corporate from the start, even though
    # nobody has worked from it yet.
    known_move = drift.day and drift.moved_share and not drift.external
    return {
        "generated_by": "ueba-generator",
        "seed": seed,
        "period": {
            "start": config.period.start.isoformat(),
            "end": config.period.end.isoformat(),
        },
        "networks": {
            "office": list(networks.office) + (list(drift.new_office) if known_move else []),
            "vpn": list(networks.vpn),
            "services": list(networks.services),
            "external": list(networks.external),
        },
        "sensitive_resources": list(org.sensitive_resources),
        "users": {user_id: user.profile.to_dict() for user_id, user in org.users.items()},
    }


def _drift_summary(drifts: dict[str, UserDrift]) -> dict[str, Any] | None:
    """The drift for the summary file: ground truth, never shown to the detector."""
    if not drifts:
        return None
    return {
        "day": min(drift.day for drift in drifts.values()).isoformat(),
        "moved_users": sorted(user_id for user_id, drift in drifts.items() if drift.new_office_ip),
        "shifted_users": sorted(user_id for user_id, drift in drifts.items() if drift.shift_hours),
    }


def summarize(dataset: Dataset) -> dict[str, Any]:
    """Label and scenario counts of a dataset."""
    events = dataset.events
    attacks = [event for event in events if event.label is Label.ATTACK]
    anomalies = [event for event in events if event.label is Label.ANOMALY]
    scenarios = {event.scenario_id: event.attack_type for event in attacks}
    return {
        "seed": dataset.baseline["seed"],
        "events": len(events),
        "users": len({event.user_id for event in events}),
        "period": {
            "first_event": events[0].timestamp.isoformat() if events else None,
            "last_event": events[-1].timestamp.isoformat() if events else None,
        },
        "by_label": dict(Counter(event.label.value for event in events)),
        "by_event_type": dict(Counter(event.event_type.value for event in events)),
        "attacks": {
            "scenarios": dict(Counter(scenarios.values())),
            "events": dict(Counter(event.attack_type for event in attacks)),
        },
        "anomalies": {"events": dict(Counter(event.scenario_id for event in anomalies))},
        "drift": dataset.drift,
    }


def format_summary(summary: dict[str, Any]) -> str:
    total = max(summary["events"], 1)
    labels = ", ".join(
        f"{label} {count} ({count / total:.1%})" for label, count in summary["by_label"].items()
    )
    types = ", ".join(f"{name} {count}" for name, count in summary["by_event_type"].items())
    attacks = ", ".join(
        f"{name}: {count} scenarios, {summary['attacks']['events'].get(name, 0)} events"
        for name, count in summary["attacks"]["scenarios"].items()
    )
    anomalies = ", ".join(
        f"{name} {count}" for name, count in summary["anomalies"]["events"].items()
    )
    return "\n".join(
        [
            f"Events: {summary['events']} from {summary['users']} users, "
            f"{summary['period']['first_event']} .. {summary['period']['last_event']}",
            f"Labels: {labels}",
            f"Event types: {types}",
            f"Attack scenarios: {attacks or 'none'}",
            f"Anomalies: {anomalies or 'none'}",
            *(
                [
                    f"Drift from {drift['day']}: {len(drift['moved_users'])} users move,"
                    f" {len(drift['shifted_users'])} change hours"
                ]
                if (drift := summary.get("drift"))
                else []
            ),
        ]
    )


def write_dataset(dataset: Dataset, out_dir: str | Path) -> dict[str, Path]:
    """Write the dataset, the baseline and the summary into `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "dataset": out / DATASET_FILE,
        "baseline": out / BASELINE_FILE,
        "summary": out / SUMMARY_FILE,
    }
    with open(paths["dataset"], "w", encoding="utf-8", newline="\n") as stream:
        for event in dataset.events:
            stream.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
    _dump_json(paths["baseline"], dataset.baseline)
    _dump_json(paths["summary"], summarize(dataset))
    return paths


def _dump_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
