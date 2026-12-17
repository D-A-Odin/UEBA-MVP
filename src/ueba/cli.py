"""Command line interface: ``python -m ueba <command>``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from ueba.generator.config import GeneratorConfig
from ueba.generator.timeline import build_dataset, format_summary, summarize, write_dataset
from ueba.pipeline.enrich import enrich_file
from ueba.pipeline.runner import alert_counts, format_alert_counts, score_file

DEFAULT_CONFIG = "configs/generator.yaml"
DEFAULT_OUT = "data"
DEFAULT_DATA = "data/dataset.jsonl"
DEFAULT_BASELINE = "data/baseline.json"
DEFAULT_ENRICHED = "data/enriched.jsonl"
DEFAULT_RISK_CONFIG = "configs/risk_model.yaml"
DEFAULT_SCORED = "data/scored.jsonl"


def _generate(args: argparse.Namespace) -> int:
    config = GeneratorConfig.load(args.config)
    dataset = build_dataset(config, seed=args.seed)
    paths = write_dataset(dataset, args.out)
    print(format_summary(summarize(dataset)))
    print("Written: " + ", ".join(str(path) for path in paths.values()))
    return 0


def _enrich(args: argparse.Namespace) -> int:
    try:
        written, report = enrich_file(args.data, args.baseline, args.out)
    except FileNotFoundError as exc:
        print(
            f"File not found: {exc.filename}. Run 'python -m ueba generate' first.", file=sys.stderr
        )
        return 2
    print(f"Enriched {written} events into {args.out}")
    if report.rejected:
        rejected = sum(report.rejected.values())
        reasons = ", ".join(f"{reason}: {count}" for reason, count in report.rejected.most_common())
        print(f"Rejected {rejected} of {report.total} records ({reasons})")
    return 0


def _run(args: argparse.Namespace) -> int:
    try:
        run = score_file(args.data, args.baseline, args.config, args.out)
    except FileNotFoundError as exc:
        print(
            f"File not found: {exc.filename}. Run 'python -m ueba generate' first.", file=sys.stderr
        )
        return 2
    print(f"Scored {len(run.scored)} events into {args.out}")
    training = run.training
    if training.get("events"):
        print(
            f"ML model trained on {training['events']} events "
            f"from {training['days']} days ({training['from']} .. {training['to']})"
        )
    threshold = run.scored[0].risk.threshold if run.scored else 0.0
    alerts = sum(item.risk.is_alert for item in run.scored)
    print(
        f"Alerts (R >= {threshold}): {alerts} by label: "
        f"{format_alert_counts(alert_counts(run.scored))}"
    )
    if run.report.rejected:
        rejected = sum(run.report.rejected.values())
        print(f"Rejected {rejected} of {run.report.total} records")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ueba",
        description="Streaming UEBA prototype with an adaptive risk-score model",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="generate a labelled synthetic event dataset")
    generate.add_argument(
        "--config", default=DEFAULT_CONFIG, help=f"generator config (default: {DEFAULT_CONFIG})"
    )
    generate.add_argument(
        "--out", default=DEFAULT_OUT, help=f"output directory (default: {DEFAULT_OUT}/)"
    )
    generate.add_argument("--seed", type=int, help="overrides the seed from the config")
    generate.set_defaults(handler=_generate)

    enrich = commands.add_parser(
        "enrich", help="normalise raw events and extract features (stage before scoring)"
    )
    enrich.add_argument(
        "--data", default=DEFAULT_DATA, help=f"raw events (default: {DEFAULT_DATA})"
    )
    enrich.add_argument(
        "--baseline", default=DEFAULT_BASELINE, help=f"user profiles (default: {DEFAULT_BASELINE})"
    )
    enrich.add_argument(
        "--out", default=DEFAULT_ENRICHED, help=f"output file (default: {DEFAULT_ENRICHED})"
    )
    enrich.set_defaults(handler=_enrich)

    run = commands.add_parser("run", help="score events with the risk model and flag alerts")
    run.add_argument("--data", default=DEFAULT_DATA, help=f"raw events (default: {DEFAULT_DATA})")
    run.add_argument(
        "--baseline", default=DEFAULT_BASELINE, help=f"user profiles (default: {DEFAULT_BASELINE})"
    )
    run.add_argument(
        "--config",
        default=DEFAULT_RISK_CONFIG,
        help=f"risk model config (default: {DEFAULT_RISK_CONFIG})",
    )
    run.add_argument(
        "--out", default=DEFAULT_SCORED, help=f"output file (default: {DEFAULT_SCORED})"
    )
    run.set_defaults(handler=_run)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)
