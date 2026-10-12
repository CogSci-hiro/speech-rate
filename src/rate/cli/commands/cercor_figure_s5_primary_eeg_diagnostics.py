"""Render Supplementary Figure S5 from saved primary EEG diagnostics."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping

import yaml

from rate.viz.supplementary_diagnostics import (
    PRIMARY_RUN_ID,
    build_figure_s5_primary_eeg_diagnostics_preview,
)


LOGGER = logging.getLogger(__name__)
REQUIRES_CONFIG = False


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-figure-s5-primary-eeg-diagnostics",
        help="Render Supplementary Figure S5 primary EEG diagnostics.",
    )
    parser.add_argument("--config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--viz-config", default="config/viz.yaml")
    parser.add_argument("--stationarity-diagnostics")
    parser.add_argument("--observed-fit-diagnostics")
    parser.add_argument("--primary-manifest")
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
    run_dir = revision_root / "definitive" / PRIMARY_RUN_ID
    prefix = run_dir / "outputs" / PRIMARY_RUN_ID
    return {
        "stationarity_diagnostics": Path(f"{prefix}__self_rate_stationarity_diagnostics.json"),
        "observed_fit_diagnostics": Path(f"{prefix}__self_rate_observed_fit_diagnostics.json"),
        "primary_manifest": run_dir / "manifests" / f"{PRIMARY_RUN_ID}__run_provenance_manifest.json",
    }


def _default_output_dir(
    *, revision_root: Path, source_paths: Mapping[str, Path], implementation_paths: list[Path]
) -> Path:
    digest = hashlib.sha256()
    for path in [*source_paths.values(), *implementation_paths]:
        digest.update(str(path.resolve()).encode("utf-8"))
        digest.update(_sha256(path).encode("ascii"))
    return (
        revision_root
        / "development_only"
        / "self-rate-figure-s5__primary-eeg-diagnostics__saved-observed-model"
        / f"preview__run-{digest.hexdigest()[:12]}"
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
    defaults = _source_paths(revision_root)
    overrides = {
        "stationarity_diagnostics": args.stationarity_diagnostics,
        "observed_fit_diagnostics": args.observed_fit_diagnostics,
        "primary_manifest": args.primary_manifest,
    }
    sources = {
        name: Path(value).resolve() if value else defaults[name]
        for name, value in overrides.items()
    }
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing S5 saved sources: {missing}")
    implementation_paths = [
        repository_root / "src/rate/viz/supplementary_diagnostics.py",
        Path(__file__).resolve(),
        viz_config_path,
    ]
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else _default_output_dir(
            revision_root=revision_root,
            source_paths=sources,
            implementation_paths=implementation_paths,
        )
    )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite Supplementary Figure S5 output: {output_dir}")
    figure_config = dict(
        ((dict(viz_config.get("viz") or {}).get("figures") or {}).get("figure_s5_primary_eeg_diagnostics"))
        or {}
    )
    theme = dict((dict(viz_config.get("viz") or {}).get("theme")) or {})
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    manifest = build_figure_s5_primary_eeg_diagnostics_preview(
        stationarity_path=sources["stationarity_diagnostics"],
        observed_fit_diagnostics_path=sources["observed_fit_diagnostics"],
        primary_manifest_path=sources["primary_manifest"],
        output_dir=output_dir,
        repository_root=repository_root,
        formats=tuple(figure_config.get("formats", ["png", "pdf", "svg"])),
        dpi=int(figure_config.get("dpi", dict(viz_config.get("viz") or {}).get("dpi", 300))),
        figsize=tuple(figure_config.get("figsize", [17.8, 5.7])),
        histogram_bins=int(figure_config.get("histogram_bins", 40)),
        font_scale=float(figure_config.get("font_scale", 1.0)),
        theme_config=theme,
    )
    LOGGER.info("Wrote Supplementary Figure S5 to %s", output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0
