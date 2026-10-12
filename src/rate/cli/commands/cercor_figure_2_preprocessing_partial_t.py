"""Render the three-panel signed partial-t preprocessing comparison preview."""

from __future__ import annotations

import hashlib
import json
import logging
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
from rate.viz.figure_2_preprocessing_comparison import (
    VARIANTS,
    build_preprocessing_partial_t_preview,
    discover_latest_successful_variant_output,
)

LOGGER = logging.getLogger(__name__)
REQUIRES_CONFIG = False


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-figure-2-preprocessing-partial-t",
        help="Render the signed partial-t preview for three EEG preprocessing variants.",
    )
    parser.add_argument("--config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--viz-config", default="config/viz.yaml")
    parser.add_argument("--primary-run-dir")
    parser.add_argument("--early-baseline-run-dir")
    parser.add_argument("--preonset-detrend-run-dir")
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


def _default_run_dirs(revision_root: Path) -> dict[str, Path]:
    return {
        "primary": revision_root / "definitive" / PRIMARY_RUN_ID,
        "early_baseline": revision_root / "intermediate" / EARLY_BASELINE_RUN_ID,
        "preonset_detrend": revision_root / "intermediate" / PREONSET_DETREND_RUN_ID,
    }


def _default_output_dir(
    *,
    revision_root: Path,
    sources: list[Mapping[str, Any]],
    implementation_paths: list[Path],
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
    run_id = (
        "self-rate-figure-2-preprocessing-comparison__three-variant__"
        "partial-t-joint-plots__preview__"
        f"run-{run_hash}"
    )
    return revision_root / "development_only" / run_id / "outputs"


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    repository_root = Path.cwd().resolve()
    revision_config_path = Path(args.config).resolve()
    viz_config_path = Path(args.viz_config).resolve()
    revision_config = _load_yaml(revision_config_path)
    revision_root = Path(
        revision_config["cercor_revision_2026"]["paths"]["revised_output_root"]
    ).resolve()
    defaults = _default_run_dirs(revision_root)
    run_dirs = {
        "primary": (
            Path(args.primary_run_dir).resolve()
            if args.primary_run_dir
            else defaults["primary"]
        ),
        "early_baseline": (
            Path(args.early_baseline_run_dir).resolve()
            if args.early_baseline_run_dir
            else defaults["early_baseline"]
        ),
        "preonset_detrend": (
            Path(args.preonset_detrend_run_dir).resolve()
            if args.preonset_detrend_run_dir
            else defaults["preonset_detrend"]
        ),
    }
    missing = [str(path) for path in run_dirs.values() if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Missing preprocessing-variant run directories: {missing}"
        )
    sources = [
        discover_latest_successful_variant_output(
            run_dirs[spec["key"]], expected_variant=spec["preprocessing_variant"]
        )
        for spec in VARIANTS
    ]
    implementation_paths = [
        repository_root / "src/rate/viz/figure_2_preprocessing_comparison.py",
        repository_root / "src/rate/viz/joint_weights.py",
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
        raise FileExistsError(
            f"Refusing to overwrite signed partial-t preview directory: {output_dir}"
        )

    viz_config = _load_yaml(viz_config_path)
    viz = dict(viz_config.get("viz") or {})
    theme = dict(viz.get("theme") or {})
    figure_config = dict(
        ((viz.get("figures") or {}).get("figure_2_preprocessing_partial_t")) or {}
    )
    formats = tuple(figure_config.get("formats", viz.get("formats", ["png", "pdf"])))
    dpi = int(figure_config.get("dpi", viz.get("dpi", 300)))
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

    manifest = build_preprocessing_partial_t_preview(
        sources=sources,
        output_dir=output_dir,
        repository_root=repository_root,
        requested_topomap_times_s=tuple(
            figure_config.get("requested_topomap_times_s", [-0.900, -0.650, -0.422])
        ),
        significance_threshold=float(figure_config.get("significance_threshold", 0.05)),
        montage=str(figure_config.get("montage", "biosemi64")),
        cmap=str(figure_config.get("topomap_cmap", "RdBu_r")),
        formats=formats,
        dpi=dpi,
        figsize=tuple(figure_config.get("figsize", [18.0, 6.4])),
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
    LOGGER.info("Wrote signed partial-t comparison preview to %s", output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0
