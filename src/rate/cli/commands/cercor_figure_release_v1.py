"""Render the v1 manuscript EEG figures from exact saved milestones."""

from __future__ import annotations

import json
import hashlib
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping

import yaml

from rate.cli.commands.cercor_figure_2_preprocessing_comparison import (
    EARLY_BASELINE_RUN_ID,
    PREONSET_DETREND_RUN_ID,
    PRIMARY_RUN_ID,
)
from rate.cli.commands.cercor_figure_3_model_robustness import RUN_IDS
from rate.cli.commands.cercor_figure_s3_leave_one_dyad_out import _source_paths as s3_source_paths
from rate.viz.figure_2_preprocessing_comparison import (
    VARIANTS,
    discover_latest_successful_variant_output,
)
from rate.viz.figure_3_model_robustness import (
    FIGURE_3_PANELS,
    discover_latest_successful_followup_output,
)
from rate.viz.release_v1_figures import (
    build_release_v1_eeg_figures,
    validate_release_sources,
)
from rate.viz.supplementary_diagnostics import build_figure_s3_leave_one_dyad_out_preview


REQUIRES_CONFIG = False
OCCUPANCY_RUN_ID = (
    "self-rate-partner-speech-occupancy-sensitivity__primary-no-epoch-correction__"
    "complete-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
    "initial-500__cfg-3afb890d65d5__run-1cd95dad1a7a"
)


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-figure-release-v1",
        help="Render v1 Figure 4 and Figures S1–S3 from validated saved outputs.",
    )
    parser.add_argument("--config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--release-config", default="config/cercor_release_v1_2026.yaml")
    parser.add_argument("--viz-config", default="config/viz.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dpi", type=int, default=200)
    return parser


def _yaml(path: Path) -> Mapping[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(value, Mapping):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return value


def _occupancy_source(revision_root: Path) -> dict[str, Any]:
    run_dir = (
        revision_root
        / "post_review_sensitivities"
        / "partner_speech_occupancy"
        / OCCUPANCY_RUN_ID
    )
    outputs = run_dir / "outputs"
    return {
        "run_identity": OCCUPANCY_RUN_ID,
        "manifest_path": run_dir / "manifests" / "extension_1000_manifest.json",
        "maps_path": outputs / f"{OCCUPANCY_RUN_ID}__sensor_time_maps_1000.npz",
        "summary_path": outputs / f"{OCCUPANCY_RUN_ID}__summary_1000.json",
        "checkpoint_path": outputs / f"{OCCUPANCY_RUN_ID}__permutation_checkpoint.npz",
    }


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    repository_root = Path.cwd().resolve()
    base = _yaml(Path(args.config).resolve())
    decision = _yaml(Path(args.release_config).resolve()).get("cercor_release_v1_2026") or {}
    targets = decision.get("permutation_targets") or {}
    expected_targets = {
        "primary_self_rate": 5_000,
        "partner_rate": 1_000,
        "retained_self_rate_sensitivities": 1_000,
    }
    if targets != expected_targets:
        raise ValueError(f"Release permutation targets are not frozen: {targets}")
    revision_root = Path(base["cercor_revision_2026"]["paths"]["revised_output_root"]).resolve()
    output_root = Path(args.output_dir).resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite release figure directory: {output_root}")

    prep_dirs = {
        "primary": revision_root / "definitive" / PRIMARY_RUN_ID,
        "early_baseline": revision_root / "intermediate" / EARLY_BASELINE_RUN_ID,
        "preonset_detrend": revision_root / "intermediate" / PREONSET_DETREND_RUN_ID,
    }
    prep_targets = {"primary": 5_000, "early_baseline": 1_000, "preonset_detrend": 1_000}
    preprocessing_sources = [
        discover_latest_successful_variant_output(
            prep_dirs[str(spec["key"])],
            expected_variant=str(spec["preprocessing_variant"]),
            target_permutations=prep_targets[str(spec["key"])],
        )
        for spec in VARIANTS
    ]
    followup_sources = [
        discover_latest_successful_followup_output(
            revision_root / "intermediate" / RUN_IDS[str(spec["key"])],
            expected_analysis=str(spec["key"]),
            target_permutations=1_000,
        )
        for spec in FIGURE_3_PANELS
    ]
    primary, panels = validate_release_sources(
        preprocessing_sources=preprocessing_sources,
        followup_sources=followup_sources,
        occupancy_source=_occupancy_source(revision_root),
    )
    viz = _yaml(Path(args.viz_config).resolve())
    theme = dict((dict(viz.get("viz") or {}).get("theme")) or {})
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    manifest = build_release_v1_eeg_figures(
        primary=primary,
        figure_4_panels=panels,
        output_root=output_root,
        repository_root=repository_root,
        formats=("png", "pdf", "svg"),
        dpi=int(args.dpi),
        theme_config=theme,
    )

    s3 = s3_source_paths(revision_root)
    s3_manifest = build_figure_s3_leave_one_dyad_out_preview(
        influence_path=s3["influence_diagnostics"],
        followup_manifest_path=s3["followup_manifest"],
        primary_manifest_path=s3["primary_manifest"],
        output_dir=output_root / "figure_s3",
        repository_root=repository_root,
        formats=("png", "pdf", "svg"),
        dpi=int(args.dpi),
        figsize=(15.0, 5.8),
        font_scale=2.0,
        theme_config=theme,
    )
    manifest["figures"]["figure_s3"] = s3_manifest
    manifest_path = Path(manifest["manifest_path"])
    manifest.pop("manifest_sha256", None)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--release-config", default="config/cercor_release_v1_2026.yaml")
    parser.add_argument("--viz-config", default="config/viz.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dpi", type=int, default=200)
    raise SystemExit(run(parser.parse_args()))
