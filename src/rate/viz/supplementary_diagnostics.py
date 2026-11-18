"""Supplementary diagnostic figures from immutable Cerebral Cortex outputs.

The routines in this module are intentionally plotting-only.  They validate the
saved provenance records before creating descriptive diagnostics and never load
epochs, fit models, or run permutations.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from rate.revision.epochs import numeric_array_hash
from rate.viz.figure_2_preprocessing_comparison import _git_state, _write_json_new, _write_text_new
from rate.viz.theme import apply_theme, get_theme_color


PRIMARY_FORMULA = (
    "EEG ~ self_rate + latency + duration_s + time_within_run + run + (1 | subject_id)"
)
PRIMARY_REDUCED_FORMULA = "EEG ~ latency + duration_s + time_within_run + run + (1 | subject_id)"
PRIMARY_RUN_ID = (
    "self-rate-eeg-gatekeeper__primary-no-epoch-correction__"
    "common-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
    "definitive__cfg-e4af4a5a352e__run-1f345c1b9030"
)
EXPECTED_FEATURES = 8_192
EXPECTED_CHANNELS = 64
EXPECTED_TIMES = 128
EXPECTED_SELF_RATE_SD = 1.5327869097645777
EXPECTED_STATIONARITY_SEQUENCES = 1_941_504
EXPECTED_EVALUABLE_BLOCKS = 237


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _manifest_outputs(manifest: Mapping[str, Any]) -> dict[Path, Mapping[str, Any]]:
    result: dict[Path, Mapping[str, Any]] = {}
    for record in manifest.get("outputs") or []:
        raw_path = record.get("canonical_path") or record.get("path")
        if raw_path:
            result[Path(str(raw_path)).resolve()] = record
    return result


def _require_manifest_hash(
    path: Path, manifest_outputs: Mapping[Path, Mapping[str, Any]]
) -> str:
    record = manifest_outputs.get(path.resolve())
    if record is None:
        relocated = [
            candidate
            for recorded_path, candidate in manifest_outputs.items()
            if recorded_path.name == path.name
        ]
        if len(relocated) == 1:
            record = relocated[0]
    if record is None:
        raise ValueError(f"Source manifest does not identify {path.name}")
    expected = str(record.get("sha256") or "")
    observed = _sha256(path)
    if not expected or observed != expected:
        raise ValueError(
            f"Source hash mismatch for {path.name}: expected={expected}, observed={observed}"
        )
    return observed


def _validate_primary_manifest(manifest_path: Path) -> tuple[dict[str, Any], dict[Path, Mapping[str, Any]]]:
    manifest = _load_json(manifest_path)
    lifecycle = manifest.get("lifecycle") or {}
    if lifecycle.get("status") != "success" or not bool(lifecycle.get("complete")):
        raise ValueError("Primary Step 7 manifest is not complete and successful")
    checks = {
        "run_identity": PRIMARY_RUN_ID,
        "analysis_identifier": "self_rate_eeg_gatekeeper",
        "reporting_level": "definitive",
    }
    mismatches = {
        name: {"expected": expected, "observed": manifest.get(name)}
        for name, expected in checks.items()
        if manifest.get(name) != expected
    }
    if mismatches:
        raise ValueError(f"Primary Step 7 identity mismatch: {mismatches}")
    design = manifest.get("scientific_design") or {}
    expected_design = {
        "preprocessing_variant": "primary_no_epoch_correction",
        "model_formula": PRIMARY_FORMULA,
        "permutation_count": 5_000,
        "confirmatory_interval_s": {
            "start": -2.0,
            "end": 0.0,
            "end_inclusive": False,
        },
    }
    mismatches = {
        name: {"expected": expected, "observed": design.get(name)}
        for name, expected in expected_design.items()
        if design.get(name) != expected
    }
    if mismatches:
        raise ValueError(f"Primary Step 7 scientific-design mismatch: {mismatches}")
    selected = manifest.get("selected_events") or {}
    if {
        "total_trials": selected.get("total_trials"),
        "participants": selected.get("participants"),
        "dyads": selected.get("dyads"),
    } != {"total_trials": 4_747, "participants": 30, "dyads": 15}:
        raise ValueError("Primary Step 7 selected-event identity mismatch")
    return manifest, _manifest_outputs(manifest)


def _style_axis(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, color="#D7DCE2", linewidth=0.8, alpha=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#9CA3AF")
    ax.spines["left"].set_color("#9CA3AF")


def _apply_axis_font_scale(
    ax: plt.Axes,
    *,
    font_scale: float,
    x_tick_base_size: float | None = None,
) -> None:
    """Scale the otherwise theme-derived axis labels and tick labels uniformly."""
    scale = float(font_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("font_scale must be a finite positive number")
    ax.xaxis.label.set_fontsize(float(matplotlib.rcParams["axes.labelsize"]) * scale)
    ax.yaxis.label.set_fontsize(float(matplotlib.rcParams["axes.labelsize"]) * scale)
    ax.tick_params(
        axis="x",
        labelsize=(
            float(x_tick_base_size)
            if x_tick_base_size is not None
            else float(matplotlib.rcParams["xtick.labelsize"])
        )
        * scale,
    )
    ax.tick_params(axis="y", labelsize=float(matplotlib.rcParams["ytick.labelsize"]) * scale)


def _save_figure(
    figure: plt.Figure,
    *,
    output_stem: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    output_paths: list[Path] = []
    for output_format in formats:
        path = output_stem.with_suffix(f".{str(output_format).lower()}")
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite figure output: {path}")
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
        output_paths.append(path)
    return output_paths


def _s3_source_validation(
    *,
    influence_path: Path,
    followup_manifest_path: Path,
    primary_manifest_path: Path,
) -> dict[str, Any]:
    """Load the immutable leave-one-dyad-out records and verify their provenance."""
    influence = _load_json(influence_path)
    followup_manifest = _load_json(followup_manifest_path)
    followup_lifecycle = followup_manifest.get("lifecycle") or {}
    if followup_lifecycle.get("status") != "success" or not bool(
        followup_lifecycle.get("complete")
    ):
        raise ValueError("The duration-omitted follow-up manifest is not successful")
    followup_outputs = _manifest_outputs(followup_manifest)
    influence_sha = _require_manifest_hash(influence_path, followup_outputs)

    primary_manifest, primary_outputs = _validate_primary_manifest(primary_manifest_path)
    maps_path = Path(str(influence.get("comparison_maps") or "")).resolve()
    summary_path = Path(str(influence.get("comparison_summary") or "")).resolve()
    if not maps_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("The LODO record does not point to saved primary maps and summary")
    maps_sha = _require_manifest_hash(maps_path, primary_outputs)
    summary_sha = _require_manifest_hash(summary_path, primary_outputs)
    if maps_sha != str(influence.get("comparison_maps_sha256") or ""):
        raise ValueError("LODO comparison-map hash disagrees with the primary manifest")

    summary = _load_json(summary_path)
    if summary.get("full_formula") != PRIMARY_FORMULA:
        raise ValueError("LODO comparison summary is not the duration-adjusted primary model")
    if int((summary.get("permutations") or {}).get("count") or 0) != 5_000:
        raise ValueError("LODO comparison summary is not the definitive 5,000-permutation run")
    components = summary.get("components") or []
    if len(components) != 1 or int(components[0].get("node_count") or 0) != 286:
        raise ValueError("Primary summary does not identify the expected 286-node reference component")
    with np.load(maps_path, allow_pickle=False) as archive:
        beta_v = np.asarray(archive["beta_v"], dtype=float)
        corrected_p = np.asarray(archive["corrected_p"], dtype=float)
    if beta_v.shape != (EXPECTED_CHANNELS, EXPECTED_TIMES) or corrected_p.shape != beta_v.shape:
        raise ValueError("Primary reference maps do not have the expected 64 x 128 geometry")
    if not np.isfinite(beta_v).all() or not np.isfinite(corrected_p).all():
        raise ValueError("Primary reference maps contain non-finite values")
    component_mask = corrected_p <= 0.05
    if int(component_mask.sum()) != 286:
        raise ValueError("Saved primary corrected-p mask does not contain the 286 reference nodes")
    if numeric_array_hash(beta_v) != (summary.get("map_hashes") or {}).get("beta_v"):
        raise ValueError("Primary beta map numeric hash differs from its summary")
    if numeric_array_hash(corrected_p) != (summary.get("map_hashes") or {}).get("corrected_p"):
        raise ValueError("Primary corrected-p numeric hash differs from its summary")

    expected_definition = "definitive_step7_nodewise_corrected_p_le_0.05"
    if influence.get("primary_component_definition") != expected_definition:
        raise ValueError("LODO reference-component definition is unexpected")
    if int(influence.get("primary_component_nodes") or 0) != int(component_mask.sum()):
        raise ValueError("LODO reference-component node count disagrees with the primary mask")
    if int(influence.get("dyads_requested") or 0) != 15 or int(
        influence.get("dyads_successful") or 0
    ) != 15:
        raise ValueError("LODO record does not contain 15 successful refits")
    if int(influence.get("permutations_run", -1)) != 0 or bool(influence.get("inferential_test")):
        raise ValueError("LODO record is not a descriptive observed-model diagnostic")

    scaling = influence.get("scaling") or {}
    self_rate = (scaling.get("variables") or {}).get("self_rate") or {}
    self_rate_sd = float(self_rate.get("standard_deviation", np.nan))
    if (
        not bool(influence.get("scaling_constants_fixed_to_original_step7"))
        or scaling.get("method") != "pooled_z_score"
        or self_rate.get("source_units") != "syllables_per_second"
        or not np.isclose(self_rate_sd, EXPECTED_SELF_RATE_SD, rtol=0.0, atol=1e-15)
    ):
        raise ValueError("LODO refit scaling is not the saved fixed original Step 7 scaling")

    records = influence.get("records") or []
    if not isinstance(records, list) or len(records) != 15:
        raise ValueError("LODO record does not have exactly 15 entries")
    normalized: list[dict[str, Any]] = []
    reference_values: list[float] = []
    for record in records:
        if record.get("status") != "success":
            raise ValueError("LODO record contains an unsuccessful refit")
        comparison = record.get("comparison") or {}
        if int(comparison.get("primary_component_nodes") or 0) != 286:
            raise ValueError("LODO refit used a different component size")
        if int(comparison.get("primary_component_sign_flip_nodes", -1)) != 0:
            raise ValueError("LODO refit has a sign reversal in the reference component")
        candidate = float(comparison.get("primary_component_candidate_mean_beta_v", np.nan))
        reference = float(comparison.get("primary_component_reference_mean_beta_v", np.nan))
        correlation = float(comparison.get("primary_component_correlation", np.nan))
        if not np.isfinite([candidate, reference, correlation]).all():
            raise ValueError("LODO record has a non-finite stored component summary")
        if not -1.0 <= correlation <= 1.0:
            raise ValueError("LODO correlation lies outside Pearson's r range")
        reference_values.append(reference)
        normalized.append(
            {
                "dyad_omitted": str(record.get("dyad_omitted")),
                "retained_rows": int(record.get("retained_rows") or 0),
                "mean_beta_v_per_pooled_sd": candidate,
                "mean_coefficient_uv_per_syllable_per_second": candidate
                * 1e6
                / self_rate_sd,
                "reference_mean_beta_v_per_pooled_sd": reference,
                "reference_mean_coefficient_uv_per_syllable_per_second": reference
                * 1e6
                / self_rate_sd,
                "pattern_correlation": correlation,
                "reference_component_sign_flip_nodes": int(
                    comparison.get("primary_component_sign_flip_nodes")
                ),
            }
        )
    ordered = sorted(normalized, key=lambda item: item["dyad_omitted"])
    dyads = [item["dyad_omitted"] for item in ordered]
    if len(set(dyads)) != 15 or any(not value.startswith("dyad-") for value in dyads):
        raise ValueError("LODO dyad identifiers are not 15 unique saved dyad IDs")
    if not np.allclose(reference_values, reference_values[0], rtol=0.0, atol=1e-20):
        raise ValueError("LODO records do not share a single full-sample reference mean")

    stored_model = str(influence.get("model") or "")
    stored_model_duration_omitted = "duration_s" not in stored_model
    return {
        "records": ordered,
        "reference_coefficient_uv_per_syllable_per_second": float(reference_values[0])
        * 1e6
        / self_rate_sd,
        "self_rate_sd": self_rate_sd,
        "correlation_range": [
            float(min(item["pattern_correlation"] for item in ordered)),
            float(max(item["pattern_correlation"] for item in ordered)),
        ],
        "correlation_median": float(
            np.median([item["pattern_correlation"] for item in ordered])
        ),
        "stored_lodo_model": stored_model,
        "stored_lodo_model_duration_omitted": stored_model_duration_omitted,
        "stored_lodo_model_discrepancy": not stored_model_duration_omitted,
        "source": {
            "influence_diagnostics": str(influence_path),
            "influence_diagnostics_sha256": influence_sha,
            "followup_manifest": str(followup_manifest_path),
            "followup_manifest_sha256": _sha256(followup_manifest_path),
            "primary_manifest": str(primary_manifest_path),
            "primary_manifest_sha256": _sha256(primary_manifest_path),
            "primary_maps": str(maps_path),
            "primary_maps_sha256": maps_sha,
            "primary_summary": str(summary_path),
            "primary_summary_sha256": summary_sha,
        },
        "reference_component": {
            "definition": expected_definition,
            "nodes": int(component_mask.sum()),
            "direction": components[0].get("direction"),
            "time_range_s": components[0].get("time_range_s"),
            "channel_union": components[0].get("channel_union"),
            "mask_numeric_hash": numeric_array_hash(component_mask.astype(np.uint8)),
        },
        "primary_manifest_lifecycle": primary_manifest.get("lifecycle"),
    }


def build_figure_s3_leave_one_dyad_out_preview(
    *,
    influence_path: Path,
    followup_manifest_path: Path,
    primary_manifest_path: Path,
    output_dir: Path,
    repository_root: Path,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
    figsize: Sequence[float] = (15.0, 5.8),
    font_scale: float = 1.0,
    theme_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render S3 using the saved LODO summaries without refitting any model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    validated = _s3_source_validation(
        influence_path=Path(influence_path).resolve(),
        followup_manifest_path=Path(followup_manifest_path).resolve(),
        primary_manifest_path=Path(primary_manifest_path).resolve(),
    )
    records = validated["records"]
    values = pd.DataFrame(records)
    theme = apply_theme(theme_config)
    self_color = get_theme_color("self", theme)
    reference_color = get_theme_color("reference", theme)
    neutral_color = get_theme_color("neutral", theme)

    figure, axes = plt.subplots(1, 2, figsize=tuple(figsize), constrained_layout=False)
    positions = np.arange(len(values), dtype=float)
    labels = values["dyad_omitted"].tolist()
    coefficients = values["mean_coefficient_uv_per_syllable_per_second"].to_numpy(dtype=float)
    correlations = values["pattern_correlation"].to_numpy(dtype=float)
    reference = float(validated["reference_coefficient_uv_per_syllable_per_second"])

    coefficient_axis, correlation_axis = axes
    coefficient_axis.axhline(0.0, color=reference_color, linewidth=0.8, alpha=0.8, zorder=1)
    coefficient_axis.axhline(
        reference,
        color=reference_color,
        linestyle="--",
        linewidth=1.2,
        label="Full-sample reference",
        zorder=2,
    )
    coefficient_axis.scatter(
        positions, coefficients, s=48, color=self_color, edgecolor="#FFFFFF", linewidth=0.7, zorder=3
    )
    coefficient_axis.set_title(
        "A. Coefficient stability", loc="left", fontsize=14 * font_scale, fontweight="semibold"
    )
    coefficient_axis.set_ylabel("Mean self-rate coefficient\n(µV per syllable/s)")
    coefficient_axis.set_xlabel("Omitted dyad")
    coefficient_axis.legend(loc="lower left", fontsize=9 * font_scale)
    _style_axis(coefficient_axis)

    correlation_axis.axhline(
        1.0,
        color=reference_color,
        linestyle="--",
        linewidth=1.2,
        label="Perfect correspondence",
        zorder=2,
    )
    correlation_axis.scatter(
        positions, correlations, s=48, color=self_color, edgecolor="#FFFFFF", linewidth=0.7, zorder=3
    )
    correlation_axis.set_title(
        "B. Pattern stability", loc="left", fontsize=14 * font_scale, fontweight="semibold"
    )
    correlation_axis.set_ylabel("Correlation with full-sample map\nover fixed reference nodes")
    correlation_axis.set_xlabel("Omitted dyad")
    lower = min(0.65, float(correlations.min()) - 0.03)
    correlation_axis.set_ylim(lower, 1.015)
    correlation_axis.legend(loc="lower left", fontsize=9 * font_scale)
    _style_axis(correlation_axis)

    for axis in axes:
        axis.set_xticks(positions, labels, rotation=45, ha="right")
        axis.set_xlim(-0.65, len(labels) - 0.35)
        _apply_axis_font_scale(axis, font_scale=font_scale, x_tick_base_size=8.5)
    figure.subplots_adjust(left=0.08, right=0.985, top=0.94, bottom=0.14, wspace=0.28)

    output_stem = output_dir / "figure_s3_leave_one_dyad_out_influence"
    output_paths = _save_figure(
        figure, output_stem=output_stem, formats=formats, dpi=int(dpi)
    )
    plt.close(figure)

    values_path = output_dir / "figure_s3_leave_one_dyad_out_plotting_values.csv"
    if values_path.exists():
        raise FileExistsError(f"Refusing to overwrite figure output: {values_path}")
    values.to_csv(values_path, index=False)
    caption = (
        "Supplementary Figure S3. Descriptive leave-one-dyad-out influence diagnostics. "
        "Each point is one saved refit (15 total) evaluated over the fixed 286-node positive "
        "definitive Step 7 reference component (nodewise corrected p <= .05). Panel A shows "
        "the mean self-rate coefficient in µV per syllable/s after converting the saved beta "
        "values by the fixed original pooled self-rate SD (1.5328 syllables/s); the dashed line "
        "is the full-sample reference mean over the same nodes. Panel B shows the saved Pearson "
        "correlation between each refit and the full-sample beta map over those fixed nodes; the "
        "dashed line is r = 1. Although the influence file is stored with the duration-omitted "
        "follow-up, its own provenance records refits of the duration-adjusted primary formula, "
        "including upcoming duration, against the definitive primary Step 7 map. It therefore "
        "cannot be described as a duration-omitted model diagnostic. These are descriptive, "
        "selection-dependent influence summaries, not independent replications, cross-validation, "
        "or repeated significance tests; refit significance is neither shown nor claimed."
    )
    alt_text = (
        "Two-panel leave-one-dyad-out diagnostic. Fifteen burgundy points show mean self-rate "
        f"coefficients around the full-sample dashed reference in panel A; panel B correlations "
        f"range from {float(correlations.min()):.3f} to {float(correlations.max()):.3f} below "
        "the dashed r equals 1 line. A footnote states that the stored refits retain duration."
    )
    caption_path = output_dir / "figure_s3_leave_one_dyad_out_caption.txt"
    alt_path = output_dir / "figure_s3_leave_one_dyad_out_alt_text.txt"
    _write_text_new(caption_path, caption + "\n")
    _write_text_new(alt_path, alt_text + "\n")
    provenance = {
        "figure": "Supplementary Figure S3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": validated["source"],
        "reference_component": validated["reference_component"],
        "stored_lodo_model": validated["stored_lodo_model"],
        "stored_lodo_model_duration_omitted": validated[
            "stored_lodo_model_duration_omitted"
        ],
        "stored_lodo_model_discrepancy": validated["stored_lodo_model_discrepancy"],
        "transformations": {
            "coefficient_conversion": "saved beta_v_per_pooled_SD * 1e6 / fixed original self-rate SD",
            "self_rate_sd_syllables_per_second": validated["self_rate_sd"],
            "pattern_correlation": "saved Pearson correlation over the fixed reference nodes; no reconstruction",
            "refitting_or_permutations_run": False,
        },
        "plotting": {
            "formats": [str(value).lower() for value in formats],
            "dpi": int(dpi),
            "figsize_inches": list(figsize),
            "font_scale": float(font_scale),
            "ordered_dyads": labels,
            "zero_reference_line_panel_a": True,
            "full_sample_reference_line_panel_a": reference,
            "perfect_correlation_reference_line_panel_b": 1.0,
        },
        "output_files": {path.name: _sha256(path) for path in output_paths},
        "plotting_values": {"path": str(values_path), "sha256": _sha256(values_path)},
        "caption": {"path": str(caption_path), "sha256": _sha256(caption_path)},
        "alt_text": {"path": str(alt_path), "sha256": _sha256(alt_path)},
        "repository_git": _git_state(repository_root),
    }
    provenance_path = output_dir / "figure_s3_leave_one_dyad_out_provenance.json"
    _write_json_new(provenance_path, provenance)
    return {
        "figure": "Supplementary Figure S3",
        "output_dir": str(output_dir),
        "output_paths": [str(path) for path in output_paths],
        "caption_path": str(caption_path),
        "alt_text_path": str(alt_path),
        "provenance_path": str(provenance_path),
        "source": validated["source"],
        "stored_lodo_model_discrepancy": validated["stored_lodo_model_discrepancy"],
        "correlation_range": validated["correlation_range"],
        "correlation_median": validated["correlation_median"],
    }


def _warning_summary(metric: Mapping[str, Any]) -> dict[str, Any]:
    distribution = metric.get("distribution") or {}
    denominator = int(distribution.get("count") or 0)
    fraction = float(metric.get("fraction_exceeding", np.nan))
    if denominator <= 0 or not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("Invalid saved stationarity warning summary")
    unrounded_count = fraction * denominator
    count = int(round(unrounded_count))
    if not np.isclose(unrounded_count, count, rtol=0.0, atol=1e-9):
        raise ValueError(
            "The saved unrounded stationarity fraction cannot be exactly reconstructed as a count"
        )
    return {
        "threshold": float(metric.get("threshold", np.nan)),
        "denominator": denominator,
        "warning_count": count,
        "warning_count_recorded_separately": False,
        "warning_count_derivation": (
            "exact reconstruction from the saved full-precision fraction_exceeding and "
            "saved distribution.count; no rounded percentage was used"
        ),
        "warning_fraction": fraction,
        "positive_infinity_count": int(metric.get("positive_infinity_count") or 0),
        "unevaluable_count": int(metric.get("unevaluable_count") or 0),
        "distribution_summary": dict(distribution),
    }


def _s5_source_validation(
    *,
    stationarity_path: Path,
    observed_fit_diagnostics_path: Path,
    primary_manifest_path: Path,
) -> dict[str, Any]:
    """Load only retained primary diagnostic values and check their identities."""
    primary_manifest, primary_outputs = _validate_primary_manifest(primary_manifest_path)
    stationarity_sha = _require_manifest_hash(stationarity_path, primary_outputs)
    observed_sha = _require_manifest_hash(observed_fit_diagnostics_path, primary_outputs)
    stationarity = _load_json(stationarity_path)
    if stationarity.get("sequence_definition") != "participant_by_run_trials_for_each_channel_by_time_feature":
        raise ValueError("Unexpected stationarity sequence definition")
    if int(stationarity.get("evaluable_block_count") or 0) != EXPECTED_EVALUABLE_BLOCKS:
        raise ValueError("Unexpected count of evaluable stationarity blocks")
    if not bool(stationarity.get("diagnostic_only")):
        raise ValueError("Stationarity output is not marked diagnostic-only")
    metrics = stationarity.get("metrics") or {}
    required_metrics = {
        "absolute_end_to_end_linear_drift_residual_sd": 1.0,
        "half_variance_ratio_either_direction": 4.0,
    }
    warnings: dict[str, dict[str, Any]] = {}
    for name, threshold in required_metrics.items():
        if name not in metrics:
            raise ValueError(f"Stationarity output lacks {name}")
        summary = _warning_summary(metrics[name])
        if summary["denominator"] != EXPECTED_STATIONARITY_SEQUENCES:
            raise ValueError("Unexpected stationarity sequence denominator")
        if not np.isclose(summary["threshold"], threshold, rtol=0.0, atol=0.0):
            raise ValueError("Saved stationarity threshold differs from the frozen threshold")
        if summary["positive_infinity_count"] != 0 or summary["unevaluable_count"] != 0:
            raise ValueError("Saved primary stationarity diagnostics contain unevaluable sequences")
        warnings[name] = summary

    observed = _load_json(observed_fit_diagnostics_path)
    if observed.get("role") != "observed_full_model":
        raise ValueError("Feature diagnostics are not from the observed full model")
    features = observed.get("features") or []
    if not isinstance(features, list) or len(features) != EXPECTED_FEATURES:
        raise ValueError("Observed feature diagnostics do not contain 8,192 features")
    frame = pd.DataFrame(features)
    required_columns = {
        "location",
        "time",
        "converged",
        "random_intercept_variance_microvolts_squared",
        "residual_variance_microvolts_squared",
        "scale_invariant_icc",
    }
    missing = sorted(required_columns.difference(frame.columns))
    if missing:
        raise ValueError(f"Observed feature diagnostics lack columns: {missing}")
    locations = pd.to_numeric(frame["location"], errors="raise").to_numpy(dtype=int)
    times = pd.to_numeric(frame["time"], errors="raise").to_numpy(dtype=int)
    if (
        locations.min() != 0
        or locations.max() != EXPECTED_CHANNELS - 1
        or times.min() != 0
        or times.max() != EXPECTED_TIMES - 1
        or len(set(zip(locations.tolist(), times.tolist(), strict=True))) != EXPECTED_FEATURES
    ):
        raise ValueError("Observed feature diagnostics do not cover every saved sensor-time feature")
    if not frame["converged"].astype(bool).all():
        raise ValueError("Observed feature diagnostics contain non-converged features")
    random_variance = pd.to_numeric(
        frame["random_intercept_variance_microvolts_squared"], errors="raise"
    ).to_numpy(dtype=float)
    residual_variance = pd.to_numeric(
        frame["residual_variance_microvolts_squared"], errors="raise"
    ).to_numpy(dtype=float)
    icc = pd.to_numeric(frame["scale_invariant_icc"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(random_variance).all() or not np.isfinite(residual_variance).all() or not np.isfinite(icc).all():
        raise ValueError("Observed feature diagnostics contain non-finite variance components or ICCs")
    if np.any(random_variance < 0.0) or np.any(residual_variance <= 0.0) or np.any(icc < 0.0):
        raise ValueError("Observed feature diagnostics contain invalid variance components or ICCs")
    derived_icc = random_variance / (random_variance + residual_variance)
    if not np.allclose(icc, derived_icc, rtol=1e-10, atol=1e-15):
        raise ValueError("Saved ICCs disagree with the documented variance-component definition")
    summary_icc = ((observed.get("summary") or {}).get("icc") or {})
    if int(summary_icc.get("finite_count") or 0) != EXPECTED_FEATURES:
        raise ValueError("Observed feature-diagnostic ICC denominator is unexpected")
    if int(summary_icc.get("non_finite_count", -1)) != 0:
        raise ValueError("Observed feature-diagnostic ICCs include non-finite values")
    if not np.isclose(float(summary_icc.get("mean", np.nan)), float(np.mean(icc)), rtol=0.0, atol=1e-15):
        raise ValueError("Observed feature-diagnostic ICC mean differs from saved values")

    return {
        "warnings": warnings,
        "icc": icc,
        "icc_derived_from_variance_components_verified": True,
        "sequence_definition": stationarity["sequence_definition"],
        "evaluable_block_count": EXPECTED_EVALUABLE_BLOCKS,
        "source": {
            "primary_manifest": str(primary_manifest_path),
            "primary_manifest_sha256": _sha256(primary_manifest_path),
            "stationarity_diagnostics": str(stationarity_path),
            "stationarity_diagnostics_sha256": stationarity_sha,
            "observed_full_model_feature_diagnostics": str(observed_fit_diagnostics_path),
            "observed_full_model_feature_diagnostics_sha256": observed_sha,
        },
        "primary_manifest_lifecycle": primary_manifest.get("lifecycle"),
    }


def _plot_saved_distribution_boxplot(
    ax: plt.Axes,
    *,
    panel_title: str,
    metric_label: str,
    warning: Mapping[str, Any],
    warning_color: str,
    neutral_color: str,
    font_scale: float,
) -> None:
    """Draw a summary boxplot using only the retained distribution statistics."""
    summary = dict(warning["distribution_summary"])
    summary_values = {
        name: float(summary.get(name, np.nan))
        for name in ("min", "q25", "median", "q75", "max")
    }
    ordered = [summary_values[name] for name in ("min", "q25", "median", "q75", "max")]
    if not np.isfinite(ordered).all() or any(left > right for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Saved stationarity summary quantiles are invalid")
    threshold = float(warning["threshold"])
    minimum, q25, median, q75, maximum = ordered
    if threshold <= 0.0 or minimum < 0.0:
        raise ValueError("Stationarity summary boxplots require non-negative metrics and a positive threshold")
    upper_limit = max(maximum, threshold) * 1.35
    ax.set_xscale("symlog", linthresh=threshold, linscale=0.8, base=10)
    ax.set_xlim(0.0, upper_limit)
    if maximum <= 4.0 * threshold:
        ticks = np.unique(np.asarray([0.0, threshold / 2.0, threshold, maximum]))
    else:
        positive_ticks = [threshold / 4.0, threshold]
        next_decade = 10.0 ** np.ceil(np.log10(threshold))
        while next_decade < upper_limit:
            positive_ticks.append(next_decade)
            next_decade *= 10.0
        ticks = np.asarray([0.0, *positive_ticks])
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{value:g}" for value in ticks])
    ax.axvspan(threshold, upper_limit, color=warning_color, alpha=0.08, zorder=0)
    ax.axvline(
        threshold,
        color=warning_color,
        linestyle="--",
        linewidth=1.15,
        alpha=0.9,
        zorder=2,
    )
    ax.hlines(0.0, minimum, maximum, color=neutral_color, linewidth=1.4, zorder=3)
    ax.vlines([minimum, maximum], -0.13, 0.13, color=neutral_color, linewidth=1.4, zorder=3)
    ax.fill_betweenx(
        [-0.18, 0.18],
        q25,
        q75,
        color="#E5E7EB",
        edgecolor=neutral_color,
        linewidth=1.25,
        zorder=4,
    )
    ax.vlines(median, -0.18, 0.18, color=warning_color, linewidth=2.1, zorder=5)
    ax.set_title(panel_title, loc="left", fontsize=14 * font_scale, fontweight="semibold")
    ax.set_xlabel(metric_label)
    ax.set_yticks([])
    ax.set_ylim(-0.48, 0.52)
    _style_axis(ax, grid_axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_facecolor("#FFFFFF")
    _apply_axis_font_scale(ax, font_scale=font_scale)


def build_figure_s5_primary_eeg_diagnostics_preview(
    *,
    stationarity_path: Path,
    observed_fit_diagnostics_path: Path,
    primary_manifest_path: Path,
    output_dir: Path,
    repository_root: Path,
    formats: Sequence[str] = ("png", "pdf", "svg"),
    dpi: int = 300,
    figsize: Sequence[float] = (17.8, 5.7),
    histogram_bins: int = 40,
    font_scale: float = 1.0,
    theme_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Render S5 from the saved primary diagnostic summaries and feature ICCs."""
    if int(histogram_bins) < 5:
        raise ValueError("histogram_bins must be at least 5")
    output_dir.mkdir(parents=True, exist_ok=True)
    validated = _s5_source_validation(
        stationarity_path=Path(stationarity_path).resolve(),
        observed_fit_diagnostics_path=Path(observed_fit_diagnostics_path).resolve(),
        primary_manifest_path=Path(primary_manifest_path).resolve(),
    )
    theme = apply_theme(theme_config)
    warning_color = get_theme_color("self", theme)
    icc_color = get_theme_color("other", theme)
    neutral_color = get_theme_color("neutral", theme)
    reference_color = get_theme_color("reference", theme)
    drift = validated["warnings"]["absolute_end_to_end_linear_drift_residual_sd"]
    variance = validated["warnings"]["half_variance_ratio_either_direction"]
    icc = np.asarray(validated["icc"], dtype=float)

    figure, axes = plt.subplots(1, 3, figsize=tuple(figsize), constrained_layout=False)
    _plot_saved_distribution_boxplot(
        axes[0],
        panel_title="A. Residual drift",
        metric_label="Absolute end-to-end linear drift\n(residual SD; symlog scale)",
        warning=drift,
        warning_color=warning_color,
        neutral_color=neutral_color,
        font_scale=font_scale,
    )
    _plot_saved_distribution_boxplot(
        axes[1],
        panel_title="B. Half-to-half variance",
        metric_label="Half-to-half variance ratio\n(symlog scale)",
        warning=variance,
        warning_color=warning_color,
        neutral_color=neutral_color,
        font_scale=font_scale,
    )
    maximum_icc = float(icc.max())
    edges = np.linspace(0.0, maximum_icc, int(histogram_bins) + 1)
    histogram_counts, histogram_edges = np.histogram(icc, bins=edges)
    if not np.array_equal(histogram_edges, edges) or int(histogram_counts.sum()) != int(icc.size):
        raise ValueError("ICC histogram bins do not exactly cover the saved ICC values")
    axes[2].hist(
        icc,
        bins=edges,
        weights=np.full(icc.size, 1.0 / icc.size),
        color=icc_color,
        edgecolor="#FFFFFF",
        linewidth=0.35,
        zorder=3,
    )
    axes[2].axvline(0.0, color=reference_color, linewidth=0.8, zorder=4)
    axes[2].set_xlim(0.0, maximum_icc * 1.02)
    axes[2].set_title(
        "C. Participant random-intercept ICC",
        loc="left",
        fontsize=14 * font_scale,
        fontweight="semibold",
    )
    axes[2].set_xlabel("Participant random-intercept ICC")
    axes[2].set_ylabel("Proportion of sensor-time features")
    _style_axis(axes[2])
    _apply_axis_font_scale(axes[2], font_scale=font_scale)
    figure.subplots_adjust(left=0.065, right=0.99, top=0.94, bottom=0.14, wspace=0.34)

    output_stem = output_dir / "figure_s5_primary_eeg_diagnostics"
    output_paths = _save_figure(
        figure, output_stem=output_stem, formats=formats, dpi=int(dpi)
    )
    plt.close(figure)
    values_frame = pd.DataFrame(
        {
            "feature_index": np.arange(icc.size, dtype=int),
            "participant_random_intercept_icc": icc,
        }
    )
    values_path = output_dir / "figure_s5_primary_eeg_icc_values.csv"
    if values_path.exists():
        raise FileExistsError(f"Refusing to overwrite figure output: {values_path}")
    values_frame.to_csv(values_path, index=False)
    stationarity_boxplot_sidecar = {
        "figure": "Supplementary Figure S5",
        "source": "saved stationarity_diagnostics.json distribution summaries",
        "per_sequence_metric_values_saved": False,
        "residual_arrays_saved": False,
        "reconstructed_from_residuals": False,
        "representation": {
            "box": "saved q25 to q75",
            "median_line": "saved median",
            "whiskers": "saved finite minimum and maximum; not 1.5-IQR whiskers",
            "reference": "saved frozen warning threshold",
            "warning_region": "metric values greater than the frozen threshold",
            "axis_scale": "symlog with linthresh equal to the saved warning threshold",
            "infinite_values": "reported in annotations and not assigned a finite plotting position",
        },
        "panels": {
            "residual_drift": dict(drift),
            "half_to_half_variance": dict(variance),
        },
    }
    stationarity_boxplot_sidecar_path = (
        output_dir / "figure_s5_stationarity_boxplot_sidecar.json"
    )
    _write_json_new(stationarity_boxplot_sidecar_path, stationarity_boxplot_sidecar)
    histogram_sidecar = {
        "figure": "Supplementary Figure S5",
        "statistic": "saved observed-full-model participant random-intercept ICC",
        "feature_count": int(icc.size),
        "median_exact": float(np.median(icc)),
        "minimum": float(icc.min()),
        "maximum": maximum_icc,
        "binning": {
            "bin_count": int(histogram_bins),
            "range": [float(edges[0]), float(edges[-1])],
            "first_bin": {
                "left_inclusive": float(edges[0]),
                "right_exclusive": float(edges[1]),
                "count": int(histogram_counts[0]),
                "proportion": float(histogram_counts[0] / icc.size),
                "interpretation": (
                    "Values in this interval are near zero, not necessarily exactly zero."
                ),
            },
        },
        "bins": [
            {
                "index": int(index),
                "left_inclusive": float(edges[index]),
                "right_boundary": float(edges[index + 1]),
                "right_inclusive": bool(index == len(histogram_counts) - 1),
                "count": int(count),
                "proportion": float(count / icc.size),
            }
            for index, count in enumerate(histogram_counts)
        ],
    }
    histogram_sidecar_path = output_dir / "figure_s5_primary_eeg_icc_histogram_sidecar.json"
    _write_json_new(histogram_sidecar_path, histogram_sidecar)
    caption = (
        "Supplementary Figure S5. Primary EEG diagnostic summaries for the duration-adjusted "
        "self-rate analysis with primary no-epoch-correction preprocessing (4,747 events, 30 "
        "participants, 15 dyads; definitive 5,000-permutation analysis). Panels A and B use the "
        "retained distribution summaries of evaluated residual sequences: boxes span the saved "
        "25th to 75th percentiles, central lines are saved medians, and whiskers are the saved "
        "finite minima and maxima (not conventional 1.5-IQR whiskers). The axes use a symmetric-log "
        "scale to show the complete saved finite ranges. Dashed lines and light shading mark the "
        "prespecified warning regions: absolute end-to-end drift greater than 1 residual SD "
        "(401,504 / 1,941,504; 20.68%) and bidirectional half-to-half variance ratio greater than 4 "
        "(276,656 / 1,941,504; 14.25%), respectively. The saved full-precision fractions and "
        "denominators recover these integer numerators exactly; the stationarity file did not store "
        "separate numerator fields. No per-sequence metrics or reduced-model residual arrays were "
        "retained, so these panels cannot show detailed distribution shape. An evaluated sequence "
        "is the chronological trial residual sequence for one participant-by-run block and one "
        "channel-time feature, using residuals from the saved reduced model EEG ~ latency + "
        "duration_s + time_within_run + run + (1 | subject_id). Blocks with fewer than four trials "
        "were skipped; a metric value with zero residual SD would be unevaluable, but the saved drift "
        "and variance summaries record zero unevaluable values. Panel C shows the unchanged "
        "distribution of observed full-model participant random-intercept ICCs across 8,192 "
        "sensor-time features. Near-zero ICCs indicate little estimated participant-intercept variance "
        "relative to residual variance under this model; they do not establish identical EEG or "
        "identical rate slopes between participants. Warnings were diagnostic-only and triggered no "
        "exclusions or changes to the model or permutation procedure. These summaries document "
        "limitations; they do not establish stationarity or validate the randomization assumptions."
    )
    alt_text = (
        "Three primary-model diagnostics. Panels A and B are saved-summary boxplots, not detailed "
        "histograms: boxes are the saved interquartile ranges, central lines are saved medians, and "
        "whiskers are saved finite minima and maxima on symmetric-log axes. Dashed vertical lines "
        "show thresholds of 1 residual SD for drift and 4 for the variance ratio. The accompanying "
        "caption records 20.68 percent (401,504 of 1,941,504 evaluable sequences) above the drift "
        "threshold and 14.25 percent (276,656 of 1,941,504) above the variance threshold. Both saved summaries have zero infinite and zero "
        "unevaluable values. Panel C is an unchanged linear-scale participant random-intercept ICC "
        f"histogram across 8,192 sensor-time features, with a tall first near-zero bin and a right "
        f"tail reaching {maximum_icc:.3f}."
    )
    caption_path = output_dir / "figure_s5_primary_eeg_diagnostics_caption.txt"
    alt_path = output_dir / "figure_s5_primary_eeg_diagnostics_alt_text.txt"
    _write_text_new(caption_path, caption + "\n")
    _write_text_new(alt_path, alt_text + "\n")
    provenance = {
        "figure": "Supplementary Figure S5",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": validated["source"],
        "source_model": "observed_full_primary_duration_adjusted_self-rate_model",
        "transformations": {
            "stationarity_panels": (
                "per-sequence metric arrays and residual arrays are absent; boxplot statistics are "
                "loaded directly from saved distribution summaries, and warning numerators are exact "
                "reconstructions from full-precision saved fractions and saved denominators, not "
                "rounded percentages"
            ),
            "icc": "saved observed-full-model ICCs used directly and independently checked against saved variance components",
            "icc_formula": "random_intercept_variance / (random_intercept_variance + residual_variance)",
            "refitting_or_permutations_run": False,
        },
        "plotting": {
            "formats": [str(value).lower() for value in formats],
            "dpi": int(dpi),
            "figsize_inches": list(figsize),
            "font_scale": float(font_scale),
            "icc_histogram_bins": int(histogram_bins),
            "icc_histogram_range": [0.0, maximum_icc],
            "stationarity_representation": "summary boxplots from saved min/q25/median/q75/max",
            "stationarity_sequence_definition": validated["sequence_definition"],
            "evaluable_block_count": validated["evaluable_block_count"],
            "icc_derived_from_variance_components_verified": validated[
                "icc_derived_from_variance_components_verified"
            ],
        },
        "stationarity_provenance": {
            "per_sequence_metrics_saved": False,
            "residual_arrays_saved": False,
            "metrics_loaded_directly_from_saved_summaries": True,
            "metrics_reconstructed": False,
            "residual_model_role": "saved reduced_model",
            "residual_model_formula": PRIMARY_REDUCED_FORMULA,
            "tested_self_rate_predictor_included": False,
            "evaluated_sequence": (
                "chronological trial residuals within one participant-by-run block for one "
                "channel-time feature"
            ),
            "minimum_trials_per_evaluable_block": 4,
            "blocks_shorter_than_minimum": "skipped before metric calculation",
            "evaluable_block_count": validated["evaluable_block_count"],
            "unevaluable_metric_value_rule": "zero residual SD yields NaN for SD-standardized metrics",
            "saved_unevaluable_counts": {
                name: int(value["unevaluable_count"])
                for name, value in validated["warnings"].items()
            },
            "warning_count_provenance": {
                name: {
                    "warning_count": int(value["warning_count"]),
                    "denominator": int(value["denominator"]),
                    "warning_count_recorded_separately": bool(
                        value["warning_count_recorded_separately"]
                    ),
                    "derivation": value["warning_count_derivation"],
                }
                for name, value in validated["warnings"].items()
            },
        },
        "warnings": validated["warnings"],
        "icc_summary": {
            "count": int(icc.size),
            "minimum": float(icc.min()),
            "median": float(np.median(icc)),
            "maximum": maximum_icc,
            "mean": float(np.mean(icc)),
        },
        "output_files": {path.name: _sha256(path) for path in output_paths},
        "icc_values": {"path": str(values_path), "sha256": _sha256(values_path)},
        "icc_histogram_sidecar": {
            "path": str(histogram_sidecar_path),
            "sha256": _sha256(histogram_sidecar_path),
            "first_bin": histogram_sidecar["binning"]["first_bin"],
        },
        "stationarity_boxplot_sidecar": {
            "path": str(stationarity_boxplot_sidecar_path),
            "sha256": _sha256(stationarity_boxplot_sidecar_path),
        },
        "caption": {"path": str(caption_path), "sha256": _sha256(caption_path)},
        "alt_text": {"path": str(alt_path), "sha256": _sha256(alt_path)},
        "repository_git": _git_state(repository_root),
    }
    provenance_path = output_dir / "figure_s5_primary_eeg_diagnostics_provenance.json"
    _write_json_new(provenance_path, provenance)
    return {
        "figure": "Supplementary Figure S5",
        "output_dir": str(output_dir),
        "output_paths": [str(path) for path in output_paths],
        "caption_path": str(caption_path),
        "alt_text_path": str(alt_path),
        "provenance_path": str(provenance_path),
        "icc_histogram_sidecar_path": str(histogram_sidecar_path),
        "stationarity_boxplot_sidecar_path": str(stationarity_boxplot_sidecar_path),
        "source": validated["source"],
        "warning_fractions": {
            "residual_drift": drift["warning_fraction"],
            "half_to_half_variance": variance["warning_fraction"],
        },
        "warning_counts": {
            "residual_drift": int(drift["warning_count"]),
            "half_to_half_variance": int(variance["warning_count"]),
        },
        "icc_range": [float(icc.min()), maximum_icc],
    }
