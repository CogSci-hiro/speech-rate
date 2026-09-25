"""Render the protected revised behavioural Figure 1."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Mapping

import yaml

from rate.viz.behavioural_revision import build_revised_behavioural_figure

LOGGER = logging.getLogger(__name__)
REQUIRES_CONFIG = False

SOURCE_RUN_ID = (
    "behavioural-gatekeeper__primary-no-epoch-correction__"
    "primary-4747-and-joint-lag2-4642__adjacent-within-and-conditional-lag2__"
    "definitive__cfg-543658ffe1b4__run-cf195d937bde"
)


def add_subparser(subparsers) -> ArgumentParser:
    parser = subparsers.add_parser(
        "cercor-figure-1-behavioural",
        help="Render the protected four-panel behavioural Figure 1 from saved Step 6 models.",
    )
    parser.add_argument("--config", default="config/cercor_revision_2026.yaml")
    parser.add_argument("--viz-config", default="config/viz.yaml")
    parser.add_argument(
        "--r-script",
        default="workflow/scripts/extract_behavioural_figure_sources.R",
    )
    parser.add_argument("--analysis-table")
    parser.add_argument("--model-objects")
    parser.add_argument("--coefficients")
    parser.add_argument("--confidence-intervals")
    parser.add_argument("--likelihood-ratio-tests")
    parser.add_argument("--source-manifest")
    parser.add_argument("--legacy-plot-data")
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
    run_dir = revision_root / "definitive" / SOURCE_RUN_ID
    prefix = run_dir / "outputs" / SOURCE_RUN_ID
    return {
        "analysis_table": Path(f"{prefix}__behavioural_analysis_table.csv"),
        "model_objects": Path(f"{prefix}__behavioural_model_objects.rds"),
        "coefficients": Path(f"{prefix}__behavioural_coefficients.csv"),
        "confidence_intervals": Path(f"{prefix}__behavioural_confidence_intervals.csv"),
        "likelihood_ratio_tests": Path(f"{prefix}__behavioural_likelihood_ratio_tests.csv"),
        "source_manifest": run_dir / "manifests" / f"{SOURCE_RUN_ID}__run_provenance_manifest.json",
        "legacy_plot_data": revision_root.parent
        / "stats"
        / "behavioural_residuals"
        / "trialwise_residuals.csv",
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
        "behavioural-figure-1__primary-no-epoch-correction__"
        "primary-4747-and-joint-lag2-4642__four-panel-summary__"
        f"definitive__src-cf195d937bde__run-{run_hash}"
    )
    return revision_root / "definitive" / run_id / "outputs"


def run(args: Namespace, config: Mapping[str, Any] | None = None) -> int:
    del config
    repository_root = Path.cwd().resolve()
    revision_config_path = Path(args.config).resolve()
    viz_config_path = Path(args.viz_config).resolve()
    r_script_path = Path(args.r_script).resolve()
    revision_config = _load_yaml(revision_config_path)
    revision = revision_config["cercor_revision_2026"]
    revision_root = Path(revision["paths"]["revised_output_root"])
    defaults = _source_paths(revision_root)
    source_paths = {
        name: Path(getattr(args, name)).resolve() if getattr(args, name) else path
        for name, path in defaults.items()
    }
    missing = [str(path) for path in source_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing authoritative behavioural inputs: {missing}")

    implementation_paths = [
        repository_root / "src/rate/viz/behavioural_revision.py",
        Path(__file__).resolve(),
        r_script_path,
        viz_config_path,
    ]
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else _default_output_dir(
            revision_root=revision_root,
            source_paths=source_paths,
            implementation_paths=implementation_paths,
        )
    )
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite protected figure output directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=False)

    prediction_path = output_dir / "figure_1_panel_c_population_prediction.csv"
    coefficient_source_path = output_dir / "figure_1_panel_d_coefficients.csv"
    model_metadata_path = output_dir / "figure_1_saved_model_metadata.json"
    command = [
        "Rscript",
        str(r_script_path),
        str(source_paths["model_objects"]),
        str(source_paths["analysis_table"]),
        str(source_paths["coefficients"]),
        str(source_paths["confidence_intervals"]),
        str(source_paths["likelihood_ratio_tests"]),
        str(prediction_path),
        str(coefficient_source_path),
        str(model_metadata_path),
    ]
    environment = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment[name] = "1"
    subprocess.run(command, cwd=repository_root, env=environment, check=True)

    viz_config = _load_yaml(viz_config_path)
    viz = dict(viz_config.get("viz") or {})
    theme = dict(viz.get("theme") or {})
    behavioural = dict(((viz.get("figures") or {}).get("behavioural")) or {})
    speech_rate = dict(behavioural.get("speech_rate") or {})
    formats = tuple(speech_rate.get("formats", viz.get("formats", ["png", "pdf"])))
    dpi = int(speech_rate.get("dpi", viz.get("dpi", 300)))

    manifest = build_revised_behavioural_figure(
        analysis_table_path=source_paths["analysis_table"],
        prediction_source_path=prediction_path,
        coefficient_source_path=coefficient_source_path,
        model_metadata_path=model_metadata_path,
        source_manifest_path=source_paths["source_manifest"],
        model_objects_path=source_paths["model_objects"],
        coefficients_path=source_paths["coefficients"],
        confidence_intervals_path=source_paths["confidence_intervals"],
        likelihood_ratio_tests_path=source_paths["likelihood_ratio_tests"],
        legacy_plot_data_path=source_paths["legacy_plot_data"],
        output_dir=output_dir,
        repository_root=repository_root,
        figure_config=speech_rate,
        theme_config=theme,
        formats=formats,
        dpi=dpi,
    )
    LOGGER.info("Wrote revised behavioural Figure 1 to %s", output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0
