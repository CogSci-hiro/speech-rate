"""Render the protected revised Figure 2 from definitive self-rate EEG maps."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping

import yaml

from rate.viz.figure_2_self_rate import (
    EXPECTED_RUN_ID,
    build_revised_self_rate_figure,
)

LOGGER = logging.getLogger(__name__)
REQUIRES_CONFIG = False
PREVIOUS_FIGURE_RUN_ID = (
    "self-rate-figure-2__primary-no-epoch-correction__"
    "common-case-4747-negative-time-64x128__coefficients-joint-plot__"
    "definitive__src-1f345c1b9030__run-092c7429e526"
)


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-figure-2-self-rate",
        help="Render the protected MNE joint plot for definitive self-rate EEG coefficients.",
    )
    parser.add_argument("--config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--viz-config", default="config/viz.yaml")
    parser.add_argument("--maps")
    parser.add_argument("--summary")
    parser.add_argument("--source-manifest")
    parser.add_argument("--compatibility")
    parser.add_argument("--permutation-schedule-metadata")
    parser.add_argument("--previous-plotting-arrays")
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


def _source_paths(revision_root: Path) -> dict[str, Path]:
    run_dir = revision_root / "definitive" / EXPECTED_RUN_ID
    prefix = run_dir / "outputs" / EXPECTED_RUN_ID
    return {
        "maps": Path(f"{prefix}__self_rate_sensor_time_maps.npz"),
        "summary": Path(f"{prefix}__self_rate_gatekeeper_summary.json"),
        "source_manifest": (
            run_dir / "manifests" / f"{EXPECTED_RUN_ID}__run_provenance_manifest.json"
        ),
        "compatibility": Path(f"{prefix}__self_rate_compatibility_proof.json"),
        "permutation_schedule_metadata": Path(
            f"{prefix}__self_rate_permutation_schedule_metadata.json"
        ),
    }


def _default_output_dir(
    *,
    revision_root: Path,
    source_paths: Mapping[str, Path],
    implementation_paths: list[Path],
) -> Path:
    digest = hashlib.sha256()
    for path in [*source_paths.values(), *implementation_paths]:
        digest.update(str(path.resolve()).encode("utf-8"))
        digest.update(_sha256(path).encode("ascii"))
    run_hash = digest.hexdigest()[:12]
    run_id = (
        "self-rate-figure-2__primary-no-epoch-correction__"
        "common-case-4747-negative-time-64x128__coefficients-joint-plot__"
        f"definitive__src-1f345c1b9030__run-{run_hash}"
    )
    return revision_root / "definitive" / run_id / "outputs"


def _default_previous_plotting_arrays(revision_root: Path) -> Path:
    return (
        revision_root
        / "definitive"
        / PREVIOUS_FIGURE_RUN_ID
        / "outputs"
        / "figure_2_self_rate_plotting_arrays.npz"
    )


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    repository_root = Path.cwd().resolve()
    revision_config_path = Path(args.config).resolve()
    viz_config_path = Path(args.viz_config).resolve()
    revision_config = _load_yaml(revision_config_path)
    revision_root = Path(
        revision_config["cercor_revision_2026"]["paths"]["revised_output_root"]
    )
    defaults = _source_paths(revision_root)
    source_paths = {
        name: Path(getattr(args, name)).resolve() if getattr(args, name) else path
        for name, path in defaults.items()
    }
    missing = [str(path) for path in source_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing authoritative Figure 2 inputs: {missing}")
    previous_plotting_arrays_path = (
        Path(args.previous_plotting_arrays).resolve()
        if args.previous_plotting_arrays
        else _default_previous_plotting_arrays(revision_root)
    )
    if not previous_plotting_arrays_path.exists():
        raise FileNotFoundError(
            "Missing preceding Figure 2 plotting arrays for presentation-only comparison: "
            f"{previous_plotting_arrays_path}"
        )

    implementation_paths = [
        repository_root / "src/rate/viz/figure_2_self_rate.py",
        repository_root / "src/rate/viz/joint_weights.py",
        Path(__file__).resolve(),
        viz_config_path,
    ]
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else _default_output_dir(
            revision_root=revision_root,
            source_paths={
                **source_paths,
                "previous_plotting_arrays": previous_plotting_arrays_path,
            },
            implementation_paths=implementation_paths,
        )
    )
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite protected figure output directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=False)

    viz_config = _load_yaml(viz_config_path)
    viz = dict(viz_config.get("viz") or {})
    theme = dict(viz.get("theme") or {})
    figure_config = dict(((viz.get("figures") or {}).get("figure_2_self_rate")) or {})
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

    manifest = build_revised_self_rate_figure(
        maps_path=source_paths["maps"],
        summary_path=source_paths["summary"],
        source_manifest_path=source_paths["source_manifest"],
        compatibility_path=source_paths["compatibility"],
        permutation_schedule_metadata_path=source_paths[
            "permutation_schedule_metadata"
        ],
        previous_plotting_arrays_path=previous_plotting_arrays_path,
        output_dir=output_dir,
        repository_root=repository_root,
        requested_topomap_times_s=tuple(
            figure_config.get("requested_topomap_times_s", [-0.900, -0.650, -0.422])
        ),
        significance_threshold=float(
            figure_config.get("significance_threshold", 0.05)
        ),
        montage=str(figure_config.get("montage", "biosemi64")),
        cmap=str(figure_config.get("topomap_cmap", "RdBu_r")),
        formats=formats,
        dpi=dpi,
        thin_line_width=float(figure_config.get("thin_line_width", 0.65)),
        background_trace_alpha=float(
            figure_config.get("background_trace_alpha", 0.25)
        ),
        significant_line_width=float(
            figure_config.get("significant_line_width", 1.5)
        ),
        isolated_marker_size=float(
            figure_config.get("isolated_marker_size", 3.0)
        ),
        topomap_contours=int(figure_config.get("topomap_contours", 3)),
        connector_color=str(figure_config.get("connector_color", "#B8BDC5")),
        connector_line_width=float(
            figure_config.get("connector_line_width", 0.8)
        ),
        connector_alpha=float(figure_config.get("connector_alpha", 0.8)),
        theme_config=theme,
    )
    LOGGER.info("Wrote revised self-rate Figure 2 to %s", output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0
