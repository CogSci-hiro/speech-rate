"""Validate and display a protected Cerebral Cortex revision run plan."""

from __future__ import annotations

import json
import logging
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping

from rate.revision import (
    DEFAULT_REVISION_CONFIG_PATH,
    RevisionConfigError,
    RevisionRunSpec,
    RunLevel,
    load_cercor_revision_config,
    plan_revision_run,
)

LOGGER = logging.getLogger(__name__)
REQUIRES_CONFIG = False


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-revision-dry-run",
        help="Validate a protected revision plan without creating outputs.",
    )
    parser.add_argument("--config", default=str(DEFAULT_REVISION_CONFIG_PATH))
    parser.add_argument("--analysis-name", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument(
        "--level",
        choices=[level.value for level in RunLevel],
        default=RunLevel.DEVELOPMENT.value,
    )
    parser.add_argument(
        "--input",
        action="append",
        dest="inputs",
        help="Input path to resolve and identify; may be repeated. Defaults to the revision config.",
    )
    parser.add_argument(
        "--output-name",
        action="append",
        dest="output_names",
        help="Specific planned output filename; may be repeated.",
    )
    return parser


def register_subparser(subparsers) -> ArgumentParser:
    return add_subparser(subparsers)


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    """Print the complete validation plan without writing any file."""
    del config
    try:
        revision_config = load_cercor_revision_config(Path(args.config))
        run_spec = RevisionRunSpec(
            analysis_name=args.analysis_name,
            preprocessing_variant=args.variant,
            sample_id=args.sample_id,
            model_or_contrast_id=args.model_id,
            permutation_level=RunLevel(args.level),
        )
        input_paths = [Path(value) for value in (args.inputs or [args.config])]
        output_names = args.output_names or ["validation_summary.json"]
        plan = plan_revision_run(
            config=revision_config,
            spec=run_spec,
            repository_root=Path.cwd(),
            input_paths=input_paths,
            output_names=output_names,
        )
    except RevisionConfigError as exc:
        LOGGER.error("%s", exc)
        return 1

    print(json.dumps(plan.as_dict(), indent=2, sort_keys=True))
    return 0 if plan.qualifies else 1
