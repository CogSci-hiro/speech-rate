"""Run the protected Step 8 adjacent partner-rate EEG gatekeeper."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import Any, Mapping

from rate.cli.commands.cercor_run_self_rate_eeg import run_rate_eeg_gatekeeper
from rate.revision import DEFAULT_REVISION_CONFIG_PATH

REQUIRES_CONFIG = False


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-run-partner-rate-eeg",
        help="Plan, start, or resume the protected Step 8 partner-rate EEG gatekeeper.",
    )
    parser.add_argument("--config", default=str(DEFAULT_REVISION_CONFIG_PATH))
    parser.add_argument("--canonical-metadata")
    parser.add_argument("--epoch-index")
    parser.add_argument("--epoch-validation")
    parser.add_argument("--epoch-manifest")
    parser.add_argument("--level", choices=["intermediate"], default="intermediate")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--permutation-workers", type=int, default=1)
    parser.add_argument("--resume-from-implementation-commit")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--execute-study",
        action="store_true",
        help="Explicitly authorize loading study EEG and fitting the frozen model.",
    )
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    return run_rate_eeg_gatekeeper(args, config, partner_rate=True)
