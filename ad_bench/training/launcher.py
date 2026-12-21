"""Unified CLI launcher for training mechanisms (invoked by ``scripts/train.sh``)."""

import argparse
import os
import sys
from typing import List, Optional

from .registry import build_trainer, list_trainers
from .runtime import resolve_gpus


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ad_bench.training.launcher",
        description="Unified multi-GPU training launcher for LLM-Ads Bench mechanisms.",
    )
    parser.add_argument(
        "trainer",
        nargs="?",
        default=None,
        help="Registered trainer identifier (e.g. llm_auction). Use --list to inspect available trainers.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all registered trainers and their default configs, then exit.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML training configuration (defaults to the trainer's built-in config).",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated GPU device IDs (e.g. 0,1,2,3). Overrides GPU_LIST / NGPU env vars.",
    )
    parser.add_argument(
        "--ngpu",
        type=int,
        default=None,
        help="Number of GPUs starting from index 0 (used when --gpus / GPU_LIST are not set).",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Override a YAML field via dot path (repeatable, e.g. --set loop.epochs=3).",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Run only the named stage (e.g. simulate, train_pctr, build_dpo_pairs, train_dpo).",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="Run only the specified epoch index (0-based).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list:
        for spec in list_trainers():
            print(f"{spec.name:<16} {spec.default_config:<34} {spec.description}")
        return

    if not args.trainer:
        parser.error("a trainer name is required (or pass --list)")

    trainer = build_trainer(args.trainer)
    config_path = args.config or os.environ.get("CONFIG_FILE") or trainer.default_config
    config = trainer.load_config(config_path=config_path, set_overrides=args.overrides)
    gpus = resolve_gpus(gpus=args.gpus, ngpu=args.ngpu)

    print(
        f"[launcher] trainer={trainer.name} config={config_path} "
        f"ngpu={len(gpus)} gpus={','.join(gpus)}"
    )
    trainer.run(config=config, gpus=gpus, only_stage=args.only, only_epoch=args.epoch)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        sys.exit(1)
