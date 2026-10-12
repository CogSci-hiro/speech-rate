"""Render Figure 3 from the three saved self-rate model-specification follow-ups."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping

import yaml

from rate.viz.figure_3_model_robustness import (
    FIGURE_3_PANELS,
    build_figure_3_model_robustness_preview,
    discover_latest_successful_followup_output,
)


LOGGER = logging.getLogger(__name__)
REQUIRES_CONFIG = False

RUN_IDS = {
    "duration_omitted": "self-rate-production-followup-duration-omitted__primary-no-epoch-correction__complete-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__preliminary-500__cfg-e40a97458840__run-db79f5c64b29",
    "within_between": "self-rate-production-followup-within-between__primary-no-epoch-correction__complete-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__preliminary-500__cfg-e40a97458840__run-3c554351d486",
    "prospective_specificity": "self-rate-production-followup-prospective-specificity__primary-no-epoch-correction__complete-case-4657-negative-time-64x128__self-rate-partial-t-two-sided-tfce__preliminary-500__cfg-e40a97458840__run-0b1d2a6b4c21",
}


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-figure-3-model-robustness",
        help="Render Figure 3 model-specification robustness signed partial-t plots.",
    )
    parser.add_argument("--config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--viz-config", default="config/viz.yaml")
    parser.add_argument("--duration-omitted-run-dir")
    parser.add_argument("--within-between-run-dir")
    parser.add_argument("--prospective-specificity-run-dir")
    parser.add_argument("--output-dir")
    return parser


def _load_yaml(path: Path) -> Mapping[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_output_dir(
    *, revision_root: Path, sources: list[Mapping[str, Any]], implementation_paths: list[Path]
) -> Path:
    digest = hashlib.sha256()
    for source in sources:
        for key in ("manifest_path", "maps_path", "summary_path"):
            path = Path(source[key])
            digest.update(str(path.resolve()).encode("utf-8"))
            digest.update(_sha256(path).encode("ascii"))
        digest.update(str(source["permutation_count"]).encode("ascii"))
    for path in implementation_paths:
        digest.update(str(path.resolve()).encode("utf-8"))
        digest.update(_sha256(path).encode("ascii"))
    run_hash = digest.hexdigest()[:12]
    return (
        revision_root
        / "development_only"
        / f"self-rate-figure-3-model-robustness__three-followups__partial-t-joint-plots__preview__run-{run_hash}"
        / "outputs"
    )


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    repository_root = Path.cwd().resolve()
    revision_config = _load_yaml(Path(args.config).resolve())
    viz_config_path = Path(args.viz_config).resolve()
    viz_config = _load_yaml(viz_config_path)
    revision_root = Path(
        revision_config["cercor_revision_2026"]["paths"]["revised_output_root"]
    ).resolve()
    supplied_dirs = {
        "duration_omitted": args.duration_omitted_run_dir,
        "within_between": args.within_between_run_dir,
        "prospective_specificity": args.prospective_specificity_run_dir,
    }
    run_dirs = {
        key: (
            Path(value).resolve()
            if value
            else revision_root / "intermediate" / RUN_IDS[key]
        )
        for key, value in supplied_dirs.items()
    }
    missing = [str(path) for path in run_dirs.values() if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing Figure 3 follow-up run directories: {missing}")
    sources = [
        discover_latest_successful_followup_output(
            run_dirs[spec["key"]], expected_analysis=str(spec["key"])
        )
        for spec in FIGURE_3_PANELS
    ]
    implementation_paths = [
        repository_root / "src/rate/viz/figure_3_model_robustness.py",
        repository_root / "src/rate/viz/figure_2_preprocessing_comparison.py",
        Path(__file__).resolve(),
        viz_config_path,
    ]
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else _default_output_dir(
            revision_root=revision_root,
            sources=sources,
            implementation_paths=implementation_paths,
        )
    )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite Figure 3 output directory: {output_dir}")

    viz = dict(viz_config.get("viz") or {})
    theme = dict(viz.get("theme") or {})
    figure_config = dict(
        ((viz.get("figures") or {}).get("figure_3_model_robustness_partial_t")) or {}
    )
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    manifest = build_figure_3_model_robustness_preview(
        sources=sources,
        output_dir=output_dir,
        repository_root=repository_root,
        requested_topomap_times_s=tuple(
            figure_config.get("requested_topomap_times_s", [-0.900, -0.650, -0.422])
        ),
        significance_threshold=float(figure_config.get("significance_threshold", 0.05)),
        montage=str(figure_config.get("montage", "biosemi64")),
        cmap=str(figure_config.get("topomap_cmap", "RdBu_r")),
        formats=tuple(figure_config.get("formats", viz.get("formats", ["png", "pdf"]))),
        dpi=int(figure_config.get("dpi", viz.get("dpi", 300))),
        figsize=tuple(figure_config.get("figsize", [18.0, 8.6])),
        thin_line_width=float(figure_config.get("thin_line_width", 0.65)),
        background_trace_alpha=float(figure_config.get("background_trace_alpha", 0.25)),
        significant_line_width=float(figure_config.get("significant_line_width", 1.5)),
        isolated_marker_size=float(figure_config.get("isolated_marker_size", 3.0)),
        topomap_contours=int(figure_config.get("topomap_contours", 3)),
        connector_color=str(figure_config.get("connector_color", "#B8BDC5")),
        connector_line_width=float(figure_config.get("connector_line_width", 0.8)),
        connector_alpha=float(figure_config.get("connector_alpha", 0.8)),
        font_size_scale=float(figure_config.get("font_size_scale", 3.0)),
        stack_panels_vertically=bool(
            figure_config.get("stack_panels_vertically", False)
        ),
        theme_config=theme,
    )
    LOGGER.info("Wrote Figure 3 model-robustness preview to %s", output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0
