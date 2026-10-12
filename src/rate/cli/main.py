"""Entry point for the repository CLI."""

from __future__ import annotations

import argparse
import importlib
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from rate.config import ConfigValidationError, load_and_validate_config

LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"
LOGGER = logging.getLogger(__name__)

_COMMANDS = {
    "validate-config": "rate.cli.commands.validate_config",
    "write-manifest": "rate.cli.commands.write_manifest",
    "cercor-revision-dry-run": "rate.cli.commands.cercor_revision_dry_run",
    "cercor-build-metadata": "rate.cli.commands.cercor_build_metadata",
    "cercor-build-epochs": "rate.cli.commands.cercor_build_epochs",
    "cercor-validate-permutations": "rate.cli.commands.cercor_validate_permutations",
    "cercor-run-behavioural": "rate.cli.commands.cercor_run_behavioural",
    "cercor-figure-1-behavioural": "rate.cli.commands.cercor_figure_1_behavioural",
    "cercor-figure-2-self-rate": "rate.cli.commands.cercor_figure_2_self_rate",
    "cercor-figure-s1-preprocessing-coefficients": "rate.cli.commands.cercor_figure_2_preprocessing_comparison",
    "cercor-figure-2-preprocessing-partial-t": "rate.cli.commands.cercor_figure_2_preprocessing_partial_t",
    "cercor-figure-3-model-robustness": "rate.cli.commands.cercor_figure_3_model_robustness",
    "cercor-figure-s2-model-robustness-coefficients": "rate.cli.commands.cercor_figure_s2_model_robustness_coefficients",
    "cercor-figure-s3-leave-one-dyad-out": "rate.cli.commands.cercor_figure_s3_leave_one_dyad_out",
    "cercor-figure-s5-primary-eeg-diagnostics": "rate.cli.commands.cercor_figure_s5_primary_eeg_diagnostics",
    "cercor-figure-release-v1": "rate.cli.commands.cercor_figure_release_v1",
    "cercor-run-self-rate-eeg": "rate.cli.commands.cercor_run_self_rate_eeg",
    "cercor-run-partner-rate-eeg": "rate.cli.commands.cercor_run_partner_rate_eeg",
    "cercor-prepare-crossed-eeg": "rate.cli.commands.cercor_prepare_crossed_eeg",
    "cercor-run-crossed-eeg": "rate.cli.commands.cercor_run_crossed_eeg",
    "cercor-run-partner-offset-partner-rate-eeg": "rate.cli.commands.cercor_run_partner_offset_partner_rate_eeg",
    "cercor-prepare-self-rate-production-followups": "rate.cli.commands.cercor_prepare_self_rate_production_followups",
    "cercor-run-self-rate-production-followup": "rate.cli.commands.cercor_run_self_rate_production_followup",
    "dataset-index": "rate.cli.commands.dataset_index",
    "build-events": "rate.cli.commands.build_events",
    "preprocess-subject": "rate.cli.commands.preprocess_subject",
    "epoch-subject": "rate.cli.commands.epoch_subject",
    "lmeeeg-subject": "rate.cli.commands.lmeeeg_subject",
    "lmeeeg-group-stats": "rate.cli.commands.lmeeeg_group_stats",
    "lmeeeg-nested-group-stats": "rate.cli.commands.lmeeeg_nested_group_stats",
    "lmeeeg-commonality": "rate.cli.commands.lmeeeg_commonality",
    "lmeeeg-similarity": "rate.cli.commands.lmeeeg_similarity",
    "lmeeeg-variance-partition-fit": "rate.cli.commands.lmeeeg_variance_partition_fit",
    "lmeeeg-variance-partition-group-stats": "rate.cli.commands.lmeeeg_variance_partition_group_stats",
    "figures-behavioural": "rate.cli.commands.figures_behavioural",
    "figures-lmeeeg": "rate.cli.commands.figures_lmeeeg",
    "figures-lmeeeg-nested-supplement": "rate.cli.commands.figures_lmeeeg_nested_supplement",
    "figures-similarity": "rate.cli.commands.figures_similarity",
    "figures-lmeeeg-main-results": "rate.cli.commands.figures_lmeeeg_main_results",
    "figures-lmeeeg-variance-partition": "rate.cli.commands.figures_lmeeeg_variance_partition",
    "figures-lmeeeg-inference": "rate.cli.commands.figures_lmeeeg_inference",
}


def _load_command_module(module_path: str) -> object | None:
    try:
        return importlib.import_module(module_path)
    except Exception as exc:
        LOGGER.warning("Skipping CLI command module %s: %s", module_path, exc)
        return None


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the top-level parser with registered subcommands."""
    parser = argparse.ArgumentParser(
        prog="rate", description="speech-rate mass-univariate scaffold"
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True, metavar="<command>"
    )

    available_commands: dict[str, object] = {}
    for name, module_path in _COMMANDS.items():
        module = _load_command_module(module_path)
        if module is None:
            continue
        available_commands[name] = module
        add_subparser = getattr(module, "add_subparser", None) or getattr(
            module, "register_subparser", None
        )
        if add_subparser is None:
            raise RuntimeError(
                f"CLI command module for '{name}' is missing add_subparser()."
            )
        add_subparser(subparsers)

    parser.set_defaults(_available_commands=available_commands)
    return parser


def _load_command_config(
    args: argparse.Namespace, module: object
) -> Mapping[str, Any] | None:
    """Load validated config for commands that require the main config."""
    if not bool(getattr(module, "REQUIRES_CONFIG", False)):
        return None
    if not hasattr(args, "config"):
        raise RuntimeError("Internal error: subcommand args missing --config.")
    return load_and_validate_config(
        Path(args.config),
        schema_path=Path(getattr(args, "schema", "config/schema.json")),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI."""
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    available_commands = getattr(args, "_available_commands", {})
    module = available_commands.get(str(args.command))
    if module is None:
        raise RuntimeError(f"Unknown command: {args.command}")

    run = getattr(module, "run", None)
    if run is None:
        raise RuntimeError(f"CLI command module for '{args.command}' is missing run().")

    try:
        cfg = _load_command_config(args, module)
    except ConfigValidationError as exc:
        LOGGER.error("%s", exc)
        return 1

    exit_code = run(args, cfg)
    return int(exit_code) if exit_code is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
