"""Command line interface: ``python -m ueba <command>``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace

from ueba.evaluation.config import POSITIVE_CLASSES, PROTOCOLS
from ueba.generator.config import GeneratorConfig
from ueba.generator.timeline import build_dataset, format_summary, summarize, write_dataset
from ueba.pipeline.baseline import Baseline
from ueba.pipeline.enrich import enrich_file, raw_lines
from ueba.pipeline.risk.adaptation import STEPS
from ueba.pipeline.risk.config import RiskConfig
from ueba.pipeline.runner import alert_counts, format_alert_counts, score_file

DEFAULT_CONFIG = "configs/generator.yaml"
DEFAULT_OUT = "data"
DEFAULT_DATA = "data/dataset.jsonl"
DEFAULT_BASELINE = "data/baseline.json"
DEFAULT_ENRICHED = "data/enriched.jsonl"
DEFAULT_RISK_CONFIG = "configs/risk_model.yaml"
DEFAULT_SCORED = "data/scored.jsonl"
DEFAULT_STREAM_BATCH = 500
DEFAULT_EVALUATION_CONFIG = "configs/evaluation.yaml"
DEFAULT_STUDY_CONFIG = "configs/adaptation.yaml"
DEFAULT_REPORTS = "reports"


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


def _stream(args: argparse.Namespace) -> int:
    try:
        from ueba.pipeline.learning import ProfileLearningConfig
        from ueba.pipeline.risk.adaptation import AdaptationConfig
        from ueba.storage.jsonl import CountingSink, JsonlSink
        from ueba.stream.run import run_stream
    except ImportError as exc:
        print(f'Missing dependency: {exc.name}. Run: pip install -e ".[ml]"', file=sys.stderr)
        return 2
    try:
        config = RiskConfig.load(args.config)
        baseline = Baseline.load(args.baseline)
        lines = list(raw_lines(args.data))
    except FileNotFoundError as exc:
        print(
            f"File not found: {exc.filename}. Run 'python -m ueba generate' first.", file=sys.stderr
        )
        return 2
    sink = JsonlSink(args.out) if args.out else CountingSink()
    report = run_stream(
        lines,
        baseline,
        config,
        sink,
        speed=args.speed,
        batch=args.batch,
        adaptation=AdaptationConfig(step=args.adapt) if args.adapt else None,
        learning=ProfileLearningConfig() if args.learn else None,
    )
    if args.out:
        print(f"Stored {report.stored} scored events in {args.out}")
    print(
        f"{report.sent} events through the stream in {report.seconds:.2f} s: "
        f"{report.throughput:.0f} events per second"
    )
    print(
        f"Latency from sending to storing: p50 {report.p50:.1f} ms, "
        f"p95 {report.p95:.1f} ms, p99 {report.p99:.1f} ms"
    )
    training = report.training
    if training.get("events"):
        print(
            f"ML model trained on {training['events']} events "
            f"from {training['days']} days ({training['from']} .. {training['to']})"
        )
    if args.adapt:
        print(
            f"Weights: {_weights(config.weights)} -> {_weights(report.weights_at_end)} "
            f"after {report.corrections} corrections by the feedback"
        )
    if args.learn:
        print(f"Profiles: {report.learned} updates by the confirmed ordinary events")
    print(f"Alerts by label: {format_alert_counts(report.alerts)}")
    if report.rejected:
        print(f"Rejected {report.rejected} of {report.sent} records")
    return 0


def _weights(weights) -> str:
    return f"({weights.context:.2f}, {weights.behavioural:.2f}, {weights.ml:.2f})"


def _evaluate(args: argparse.Namespace) -> int:
    try:
        from ueba.evaluation.config import EvaluationConfig
        from ueba.evaluation.experiment import evaluate
        from ueba.evaluation.report import write_report
        from ueba.pipeline.risk.config import RiskConfig
    except ImportError as exc:
        print(
            f'Missing dependency: {exc.name}. Run: pip install -e ".[ml,plotting]"', file=sys.stderr
        )
        return 2
    try:
        config = EvaluationConfig.load(args.config)
        risk = RiskConfig.load(args.risk_config)
        generator = GeneratorConfig.load(args.generator)
    except FileNotFoundError as exc:
        print(f"File not found: {exc.filename}. Check the paths of the configs.", file=sys.stderr)
        return 2
    if args.seeds:  # a quick run: no holdout seeds to check against
        config = replace(config, seeds=tuple(args.seeds), holdout_seeds=())
    if args.positive_class:
        config = replace(config, positive_class=args.positive_class)

    def progress(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    result = evaluate(config, risk, generator, progress=progress)
    written = write_report(result, args.out)
    print(f"Report written to {written[0]} ({len(written)} files)")
    found = result.recommended
    if found is None:
        print("No threshold of the grid fits the false-alarm budget")
    else:
        print(
            f"Recommended threshold {found.threshold:g} (configured {result.risk.threshold:g}): "
            f"{found.detection.mean:.1%} of scenarios on the selection seeds, "
            f"{found.false_alarm_rate.mean * 100_000:.2f} false alarms per 100 000 events"
        )
    print(f"Best set of ML features: {result.chosen_feature_set}")
    best = result.best_weights.recommended if result.best_weights else None
    if best is not None:
        weights = result.best_weights.weights
        print(
            f"Best weights on the grid: ({weights.context:g}, {weights.behavioural:g}, "
            f"{weights.ml:g}) at threshold {best.threshold:g}: "
            f"{best.detection.mean:.1%} of scenarios"
        )
    return 0


def _adapt(args: argparse.Namespace) -> int:
    try:
        from ueba.evaluation.drift import StudyConfig, study
        from ueba.evaluation.drift_report import write_study
        from ueba.pipeline.risk.config import RiskConfig
    except ImportError as exc:
        print(
            f'Missing dependency: {exc.name}. Run: pip install -e ".[ml,plotting]"', file=sys.stderr
        )
        return 2
    try:
        config = StudyConfig.load(args.config)
        risk = RiskConfig.load(args.risk_config)
        generator = GeneratorConfig.load(args.generator)
    except FileNotFoundError as exc:
        print(f"File not found: {exc.filename}. Check the paths of the configs.", file=sys.stderr)
        return 2
    if args.seeds:  # a quick run: no holdout seeds to check against
        config = replace(config, seeds=tuple(args.seeds), holdout_seeds=())
    if args.drifts:
        chosen = tuple((name, drift) for name, drift in config.drifts if name in args.drifts)
        if not chosen:
            known = ", ".join(name for name, _ in config.drifts)
            print(
                f"No such drift in {args.config}: {args.drifts}; it names {known}", file=sys.stderr
            )
            return 2
        config = replace(config, drifts=chosen)
    if args.protocol:  # the other way to bring the model to the change
        config = replace(config, protocol=args.protocol)
    out = args.out or (  # the stream protocol keeps its tables apart from the chunk ones
        DEFAULT_REPORTS if config.protocol == "chunks" else f"{DEFAULT_REPORTS}/stream"
    )

    def progress(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    result = study(config, risk, generator, progress=progress)
    written = write_study(result, out)
    print(f"Report written to {written[0]} ({len(written)} files)")
    for scenario in result.scenarios:
        print(f"Drift {scenario.name!r}: false alarms on ordinary events per seed")
        for spec in result.models:
            before, after = scenario.before[spec.name], scenario.after[spec.name]
            print(
                f"  {spec.name:17} before {before.normal_alarms.mean:5.1f}  "
                f"after {after.normal_alarms.mean:6.1f}  "
                f"scenarios found {after.detection.mean:.1%}"
            )
        ceiling = scenario.ceiling
        best = ceiling.weights
        print(
            f"  best fixed weights with hindsight ({best.context:g}, {best.behavioural:g}, "
            f"{best.ml:g}): {ceiling.alarms / len(config.seeds):.1f}"
        )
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

    stream = commands.add_parser(
        "stream",
        help="play the dataset through the stream as a live service would: in-process transport",
    )
    stream.add_argument(
        "--data", default=DEFAULT_DATA, help=f"raw events (default: {DEFAULT_DATA})"
    )
    stream.add_argument(
        "--baseline", default=DEFAULT_BASELINE, help=f"user profiles (default: {DEFAULT_BASELINE})"
    )
    stream.add_argument(
        "--config",
        default=DEFAULT_RISK_CONFIG,
        help=f"risk model config (default: {DEFAULT_RISK_CONFIG})",
    )
    stream.add_argument(
        "--speed",
        type=float,
        default=0.0,
        help=(
            "0: as fast as the services keep up (default); 3600: an hour of the dataset per second"
        ),
    )
    stream.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_STREAM_BATCH,
        help=f"records one step of a service reads (default: {DEFAULT_STREAM_BATCH})",
    )
    stream.add_argument(
        "--out",
        default=None,
        help="store the scored events as JSONL at this path; by default nothing is stored",
    )
    stream.add_argument(
        "--adapt",
        choices=STEPS,
        help="correct the weights by the feedback on past events: the way to choose the step",
    )
    stream.add_argument(
        "--learn",
        action="store_true",
        help="let the profiles learn from the confirmed ordinary events",
    )
    stream.set_defaults(handler=_stream)

    evaluate = commands.add_parser(
        "evaluate", help="judge the model on datasets of several seeds and write a report"
    )
    evaluate.add_argument(
        "--config",
        default=DEFAULT_EVALUATION_CONFIG,
        help=f"evaluation config (default: {DEFAULT_EVALUATION_CONFIG})",
    )
    evaluate.add_argument(
        "--risk-config",
        default=DEFAULT_RISK_CONFIG,
        help=f"risk model under test (default: {DEFAULT_RISK_CONFIG})",
    )
    evaluate.add_argument(
        "--generator",
        default=DEFAULT_CONFIG,
        help=f"generator config (default: {DEFAULT_CONFIG})",
    )
    evaluate.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="judge only these seeds, without holdout seeds (a quick run)",
    )
    evaluate.add_argument(
        "--positive-class",
        choices=POSITIVE_CLASSES,
        help="overrides positive_class of the evaluation config",
    )
    evaluate.add_argument(
        "--out", default=DEFAULT_REPORTS, help=f"output directory (default: {DEFAULT_REPORTS}/)"
    )
    evaluate.set_defaults(handler=_evaluate)

    adapt = commands.add_parser(
        "adapt", help="compare the static and the adaptive models on datasets with drift"
    )
    adapt.add_argument(
        "--config",
        default=DEFAULT_STUDY_CONFIG,
        help=f"study config (default: {DEFAULT_STUDY_CONFIG})",
    )
    adapt.add_argument(
        "--risk-config",
        default=DEFAULT_RISK_CONFIG,
        help=f"risk model under test (default: {DEFAULT_RISK_CONFIG})",
    )
    adapt.add_argument(
        "--generator",
        default=DEFAULT_CONFIG,
        help=f"generator config (default: {DEFAULT_CONFIG})",
    )
    adapt.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="run only these seeds, without holdout seeds (a quick run)",
    )
    adapt.add_argument(
        "--drifts",
        nargs="+",
        metavar="NAME",
        help="run only the drift scenarios with these names",
    )
    adapt.add_argument(
        "--protocol",
        choices=PROTOCOLS,
        help="how the model is brought to the change: chunks (the config's default) adapts "
        "only after the training window; stream adapts from its first batch and keeps its "
        "tables in reports/stream",
    )
    adapt.add_argument(
        "--out",
        help=f"output directory (default: {DEFAULT_REPORTS}/; {DEFAULT_REPORTS}/stream "
        "for the stream protocol)",
    )
    adapt.set_defaults(handler=_adapt)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)
