"""Command line interface: ``python -m ueba <command>``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from ueba.generator.config import GeneratorConfig
from ueba.generator.timeline import build_dataset, format_summary, summarize, write_dataset

DEFAULT_CONFIG = "configs/generator.yaml"
DEFAULT_OUT = "data"


def _generate(args: argparse.Namespace) -> int:
    config = GeneratorConfig.load(args.config)
    dataset = build_dataset(config, seed=args.seed)
    paths = write_dataset(dataset, args.out)
    print(format_summary(summarize(dataset)))
    print("Written: " + ", ".join(str(path) for path in paths.values()))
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)
