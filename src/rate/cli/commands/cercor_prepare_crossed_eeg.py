"""Prepare the exploratory crossed-alignment cohort and EEG inputs."""

from __future__ import annotations

import json
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping

from rate.revision.crossed_alignment import (
    CROSSED_CONFIG_PATH,
    default_input_paths,
    load_crossed_config,
    preparation_root,
    prepare_crossed_artifacts,
)

REQUIRES_CONFIG = False


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-prepare-crossed-eeg",
        help="Prepare protected exploratory crossed-alignment metadata and epochs.",
    )
    parser.add_argument("--config", default=str(CROSSED_CONFIG_PATH))
    parser.add_argument("--base-config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--extract-partner-offset",
        action="store_true",
        help="Read qualified continuous EEG and create the protected offset epochs.",
    )
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    spec = load_crossed_config(Path(args.config))
    inputs = default_input_paths(Path(args.base_config))
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "ready_for_preparation",
                    "study_eeg_model_fit": False,
                    "study_permutations": False,
                    "partner_offset_eeg_would_be_accessed": bool(
                        args.extract_partner_offset
                    ),
                    "configuration": spec,
                    "inputs": {key: str(value) for key, value in inputs.__dict__.items()},
                    "protected_output_root": str(preparation_root(args.base_config)),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    payload = prepare_crossed_artifacts(
        crossed_config_path=Path(args.config),
        base_config_path=Path(args.base_config),
        repository_root=Path.cwd(),
        extract_partner_offset=bool(args.extract_partner_offset),
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0

