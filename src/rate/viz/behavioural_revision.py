"""Protected four-panel behavioural Figure 1 for the 2026 revision."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
import numpy as np
import pandas as pd

from rate.revision.metadata import event_id_set_hash, ordered_id_hash
from rate.viz.behavioural import (
    _build_dyad_palette,
    _plot_subject_median_rainplot,
    _require_columns,
    _scaled_fontsize,
)
from rate.viz.theme import apply_theme, get_role_palette

EXPECTED_PRIMARY_ROWS = 4_747
EXPECTED_JOINT_ROWS = 4_642
EXPECTED_PARTICIPANTS = 30
EXPECTED_DYADS = 15


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite figure output: {path}")
    path.write_text(text, encoding="utf-8")


def _write_json_new(path: Path, payload: Mapping[str, Any]) -> None:
    _write_text_new(
        path,
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )


def _write_csv_new(path: Path, dataframe: pd.DataFrame) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite figure output: {path}")
    dataframe.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.casefold()
    if not normalized.isin({"true", "false", "1", "0"}).all():
        raise ValueError("lag2_available contains values that cannot be interpreted as boolean.")
    return normalized.isin({"true", "1"})


def validate_authoritative_behavioural_sample(dataframe: pd.DataFrame) -> dict[str, int]:
    """Fail unless the frozen primary and joint-lag-2 sample identities are present."""
    _require_columns(
        dataframe,
        [
            "event_id",
            "subject_id",
            "dyad_id",
            "self_rate",
            "other_rate_within",
            "lag2_available",
        ],
        source_path=Path("behavioural_analysis_table.csv"),
    )
    counts = {
        "primary_rows": int(len(dataframe)),
        "joint_lag2_rows": int(_as_bool(dataframe["lag2_available"]).sum()),
        "participants": int(dataframe["subject_id"].nunique()),
        "dyads": int(dataframe["dyad_id"].nunique()),
        "unique_event_ids": int(dataframe["event_id"].nunique()),
    }
    expected = {
        "primary_rows": EXPECTED_PRIMARY_ROWS,
        "joint_lag2_rows": EXPECTED_JOINT_ROWS,
        "participants": EXPECTED_PARTICIPANTS,
        "dyads": EXPECTED_DYADS,
        "unique_event_ids": EXPECTED_PRIMARY_ROWS,
    }
    if counts != expected:
        raise ValueError(
            f"Authoritative behavioural sample mismatch: {counts}; expected {expected}."
        )
    required_numeric = dataframe[["self_rate", "other_rate_within"]].to_numpy(dtype=float)
    if not np.isfinite(required_numeric).all():
        raise ValueError("Primary behavioural plotting variables contain non-finite values.")
    return counts


def _validate_source_manifest(
    *,
    dataframe: pd.DataFrame,
    source_manifest_path: Path,
    source_output_paths: Sequence[Path],
) -> dict[str, Any]:
    manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    lifecycle = manifest.get("lifecycle") or {}
    if lifecycle.get("status") != "success" or not bool(lifecycle.get("complete")):
        raise ValueError(
            "Authoritative behavioural source manifest is not complete and successful."
        )
    selected = manifest.get("selected_events") or {}
    primary = selected.get("primary") or {}
    joint = selected.get("joint_lag2_complete") or {}
    primary_ids = dataframe["event_id"].astype(str).tolist()
    joint_ids = (
        dataframe.loc[_as_bool(dataframe["lag2_available"]), "event_id"]
        .astype(str)
        .tolist()
    )
    checks = {
        "primary_rows": (int(primary.get("rows", -1)), len(primary_ids)),
        "primary_ordered_hash": (
            str(primary.get("ordered_event_ids_sha256", "")),
            ordered_id_hash(primary_ids),
        ),
        "primary_set_hash": (
            str(primary.get("event_id_set_sha256", "")),
            event_id_set_hash(primary_ids),
        ),
        "joint_rows": (int(joint.get("rows", -1)), len(joint_ids)),
        "joint_ordered_hash": (
            str(joint.get("ordered_event_ids_sha256", "")),
            ordered_id_hash(joint_ids),
        ),
        "joint_set_hash": (
            str(joint.get("event_id_set_sha256", "")),
            event_id_set_hash(joint_ids),
        ),
    }
    mismatches = {
        name: {"manifest": expected, "observed": observed}
        for name, (expected, observed) in checks.items()
        if expected != observed
    }
    if mismatches:
        raise ValueError(f"Behavioural event identity disagrees with source manifest: {mismatches}")

    output_hashes = {
        Path(str(item["canonical_path"])).resolve(): str(item["sha256"])
        for item in manifest.get("outputs", [])
        if item.get("canonical_path") and item.get("sha256")
    }
    missing_outputs = [
        str(path)
        for path in source_output_paths
        if path.resolve() not in output_hashes
    ]
    if missing_outputs:
        raise ValueError(f"Source manifest does not identify required outputs: {missing_outputs}")
    hash_mismatches = {
        str(path): {
            "manifest": output_hashes[path.resolve()],
            "observed": _sha256(path),
        }
        for path in source_output_paths
        if output_hashes[path.resolve()] != _sha256(path)
    }
    if hash_mismatches:
        raise ValueError(f"Source artifact hash mismatch: {hash_mismatches}")
    return {
        "run_identity": str(manifest.get("run_identity", "")),
        "lifecycle_status": "success",
        "primary_ordered_event_ids_sha256": checks["primary_ordered_hash"][1],
        "primary_event_id_set_sha256": checks["primary_set_hash"][1],
        "joint_ordered_event_ids_sha256": checks["joint_ordered_hash"][1],
        "joint_event_id_set_sha256": checks["joint_set_hash"][1],
        "source_output_hashes_verified": True,
    }


def _subject_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    return (
        dataframe.groupby("subject_id", as_index=False)
        .agg(
            median_rate=("self_rate", "median"),
            mean_rate=("self_rate", "mean"),
            n_events=("self_rate", "size"),
            dyad_id=("dyad_id", "first"),
        )
        .sort_values(["dyad_id", "subject_id"])
        .reset_index(drop=True)
    )


def _legacy_style_identity(
    *,
    legacy_plot_data_path: Path,
    subject_summary: pd.DataFrame,
    min_trials_per_subject: int,
    theme: Mapping[str, Any],
) -> tuple[dict[str, tuple[float, float, float]], dict[str, Any]]:
    legacy = pd.read_csv(legacy_plot_data_path)
    _require_columns(
        legacy,
        ["subject_id", "dyad_id", "self_rate"],
        source_path=legacy_plot_data_path,
    )
    legacy = legacy.dropna(subset=["subject_id", "dyad_id", "self_rate"]).copy()
    counts = legacy.groupby("subject_id").size()
    retained = counts[counts >= min_trials_per_subject].index
    legacy = legacy[legacy["subject_id"].isin(retained)].copy()
    legacy_summary = (
        legacy.groupby("subject_id", as_index=False)
        .agg(dyad_id=("dyad_id", "first"))
        .sort_values(["dyad_id", "subject_id"])
        .reset_index(drop=True)
    )
    legacy_subject_dyad = dict(
        zip(
            legacy_summary["subject_id"].astype(str),
            legacy_summary["dyad_id"].astype(str),
            strict=True,
        )
    )
    current_subject_dyad = dict(
        zip(
            subject_summary["subject_id"].astype(str),
            subject_summary["dyad_id"].astype(str),
            strict=True,
        )
    )
    missing_subjects = sorted(set(current_subject_dyad).difference(legacy_subject_dyad))
    changed_links = {
        subject: {
            "legacy_dyad": legacy_subject_dyad.get(subject),
            "current_dyad": dyad,
        }
        for subject, dyad in current_subject_dyad.items()
        if legacy_subject_dyad.get(subject) != dyad
    }
    if missing_subjects or changed_links:
        raise ValueError(
            "Primary participant/dyad identities do not preserve the legacy plot: "
            f"missing={missing_subjects}, changed={changed_links}."
        )
    retained_legacy_order = [
        subject
        for subject in legacy_summary["subject_id"].astype(str)
        if subject in current_subject_dyad
    ]
    current_order = subject_summary["subject_id"].astype(str).tolist()
    if retained_legacy_order != current_order:
        raise ValueError("Retained participant ordering differs from the legacy behavioural plot.")

    legacy_dyads = legacy_summary["dyad_id"].astype(str).drop_duplicates().tolist()
    full_palette = _build_dyad_palette(legacy_dyads, theme_config=theme)
    current_dyads = subject_summary["dyad_id"].astype(str).drop_duplicates().tolist()
    dyad_to_color = {dyad: full_palette[dyad] for dyad in current_dyads}
    return dyad_to_color, {
        "legacy_subject_count": int(len(legacy_summary)),
        "legacy_dyad_count": int(len(legacy_dyads)),
        "legacy_dyad_order": legacy_dyads,
        "retained_subject_order_matches": True,
        "retained_subject_dyad_links_match": True,
        "retained_dyad_colors_from_full_legacy_palette": True,
        "excluded_legacy_subjects": sorted(set(legacy_subject_dyad).difference(current_subject_dyad)),
        "excluded_legacy_dyads": sorted(set(legacy_dyads).difference(current_dyads)),
    }


def _plot_population_prediction(
    *,
    ax: plt.Axes,
    prediction: pd.DataFrame,
    line_color: str,
    line_width: float,
    font_scale: float,
) -> None:
    x = prediction["other_rate_within"].to_numpy(dtype=float)
    predicted = prediction["predicted_self_rate"].to_numpy(dtype=float)
    lower = prediction["confidence_lower"].to_numpy(dtype=float)
    upper = prediction["confidence_upper"].to_numpy(dtype=float)
    ax.set_facecolor((0.98, 0.98, 0.99))
    ax.fill_between(x, lower, upper, color=line_color, alpha=0.16, linewidth=0.0)
    ax.plot(x, predicted, linewidth=line_width, color=line_color, alpha=0.98)
    ax.grid(axis="both", color="0.90", linewidth=0.8, alpha=0.8)
    ax.set_title(
        "C. Population within-participant\nadjacent-rate association",
        fontsize=_scaled_fontsize(11, font_scale),
    )
    ax.set_xlabel(
        "Adjacent partner-rate deviation from\nparticipant mean (syllables/s)",
        fontsize=_scaled_fontsize(10, font_scale),
    )
    ax.set_ylabel(
        "Adjusted predicted self\narticulation rate (syllables/s)",
        fontsize=_scaled_fontsize(10, font_scale),
    )
    ax.tick_params(axis="both", labelsize=_scaled_fontsize(8, font_scale))
    ax.set_xlim(float(x.min()), float(x.max()))


def _plot_coefficients(
    *,
    ax: plt.Axes,
    coefficients: pd.DataFrame,
    color: str,
    reference_color: str,
    font_scale: float,
) -> None:
    labels = [
        "Adjacent partner rate\nPrimary model (n = 4,747)",
        "Adjacent partner rate\nJoint lag-2 model (n = 4,642)",
        "Lag-2 partner rate\nJoint lag-2 model (n = 4,642)",
    ]
    estimates = coefficients["estimate"].to_numpy(dtype=float)
    lower = coefficients["confidence_lower"].to_numpy(dtype=float)
    upper = coefficients["confidence_upper"].to_numpy(dtype=float)
    y = np.arange(len(coefficients), dtype=float)[::-1]
    xerr = np.vstack([estimates - lower, upper - estimates])

    ax.set_facecolor((0.98, 0.98, 0.99))
    ax.axvline(0.0, color=reference_color, linewidth=1.2, alpha=0.9, zorder=1)
    ax.errorbar(
        estimates,
        y,
        xerr=xerr,
        fmt="o",
        color=color,
        ecolor=color,
        elinewidth=2.4,
        capsize=5.0,
        capthick=1.8,
        markersize=9.0,
        markeredgecolor="white",
        markeredgewidth=0.9,
        alpha=0.98,
        zorder=3,
    )
    ax.set_yticks(y, labels)
    ax.grid(axis="x", color="0.90", linewidth=0.8, alpha=0.8)
    ax.set_title(
        "D. Within-participant rate\ncoefficients (95% CI)",
        fontsize=_scaled_fontsize(11, font_scale),
    )
    ax.set_xlabel(
        "Change in self articulation rate per\n1 syllable/s change in partner rate",
        fontsize=_scaled_fontsize(10, font_scale),
    )
    ax.tick_params(axis="both", labelsize=_scaled_fontsize(8, font_scale))
    padding = max(float((upper.max() - lower.min()) * 0.12), 0.01)
    ax.set_xlim(float(min(lower.min(), 0.0) - padding), float(max(upper.max(), 0.0) + padding))
    ax.set_ylim(-0.65, len(coefficients) - 0.35)


def _git_state(repository_root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    status = run("status", "--short").splitlines()
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(status),
        "status_short": status,
    }


def _software_versions() -> dict[str, str]:
    packages = ("matplotlib", "numpy", "pandas", "scipy", "seaborn")
    versions = {name: importlib.metadata.version(name) for name in packages}
    versions["python"] = platform.python_version()
    return versions


def build_revised_behavioural_figure(
    *,
    analysis_table_path: Path,
    prediction_source_path: Path,
    coefficient_source_path: Path,
    model_metadata_path: Path,
    source_manifest_path: Path,
    model_objects_path: Path,
    coefficients_path: Path,
    confidence_intervals_path: Path,
    likelihood_ratio_tests_path: Path,
    legacy_plot_data_path: Path,
    output_dir: Path,
    repository_root: Path,
    figure_config: Mapping[str, Any] | None = None,
    theme_config: Mapping[str, Any] | None = None,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
) -> dict[str, Any]:
    """Render and document the protected four-panel behavioural Figure 1."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_config = dict(figure_config or {})
    theme = apply_theme(theme_config)
    palette = get_role_palette(theme)
    font_scale = float(figure_config.get("font_scale", 3.0))
    histogram_bins = int(figure_config.get("histogram_bins", 30))
    histogram_color = str(figure_config.get("histogram_color", theme["colors"]["neutral"]))
    line_color = str(figure_config.get("regression_line_color", palette["other"]))
    line_width = float(figure_config.get("regression_line_width", 2.4))
    rng = np.random.default_rng(int(figure_config.get("random_seed", 42)))

    data = pd.read_csv(analysis_table_path, na_values=["<NA>"])
    counts = validate_authoritative_behavioural_sample(data)
    source_output_paths = [
        analysis_table_path,
        model_objects_path,
        coefficients_path,
        confidence_intervals_path,
        likelihood_ratio_tests_path,
    ]
    source_manifest_validation = _validate_source_manifest(
        dataframe=data,
        source_manifest_path=source_manifest_path,
        source_output_paths=source_output_paths,
    )
    prediction = pd.read_csv(prediction_source_path)
    coefficients = pd.read_csv(coefficient_source_path)
    model_metadata = json.loads(model_metadata_path.read_text(encoding="utf-8"))

    _require_columns(
        prediction,
        [
            "other_rate_within",
            "predicted_self_rate",
            "confidence_lower",
            "confidence_upper",
        ],
        source_path=prediction_source_path,
    )
    _require_columns(
        coefficients,
        [
            "row_label",
            "sample_size",
            "estimate",
            "confidence_lower",
            "confidence_upper",
            "ci_method",
        ],
        source_path=coefficient_source_path,
    )
    if len(coefficients) != 3:
        raise ValueError("Panel D must contain exactly three prespecified coefficient rows.")
    if set(coefficients["ci_method"].astype(str)) != {"profile_likelihood"}:
        raise ValueError("Panel D confidence intervals must consistently use profile likelihood.")
    if not np.array_equal(coefficients["sample_size"].astype(int), [4_747, 4_642, 4_642]):
        raise ValueError("Panel D sample sizes do not match the frozen model samples.")
    if not (
        (coefficients["confidence_lower"] <= coefficients["estimate"])
        & (coefficients["estimate"] <= coefficients["confidence_upper"])
    ).all():
        raise ValueError("A Panel D coefficient is outside its confidence interval.")
    observed_support = (
        float(data["other_rate_within"].min()),
        float(data["other_rate_within"].max()),
    )
    prediction_support = (
        float(prediction["other_rate_within"].min()),
        float(prediction["other_rate_within"].max()),
    )
    if not np.allclose(observed_support, prediction_support, rtol=0.0, atol=1e-12):
        raise ValueError(
            "Panel C support "
            f"{prediction_support} does not match observed support {observed_support}."
        )

    subject_summary = _subject_summary(data)
    valid_dyads = subject_summary["dyad_id"].astype(str).drop_duplicates().tolist()
    dyad_to_color, legacy_style = _legacy_style_identity(
        legacy_plot_data_path=legacy_plot_data_path,
        subject_summary=subject_summary,
        min_trials_per_subject=int(figure_config.get("min_trials_per_subject", 5)),
        theme=theme,
    )
    subject_summary["dyad_color"] = subject_summary["dyad_id"].astype(str).map(
        {dyad: to_hex(color) for dyad, color in dyad_to_color.items()}
    )
    subject_summary.insert(0, "plot_order", np.arange(1, len(subject_summary) + 1))

    panel_a_path = output_dir / "figure_1_panel_a_event_rates.csv"
    panel_b_path = output_dir / "figure_1_panel_b_participant_medians.csv"
    _write_csv_new(panel_a_path, data[["event_id", "subject_id", "dyad_id", "self_rate"]])
    _write_csv_new(panel_b_path, subject_summary)

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    ax_hist, ax_subject, ax_prediction, ax_coefficients = axes.ravel()
    ax_hist.hist(
        data["self_rate"].to_numpy(dtype=float),
        bins=histogram_bins,
        color=histogram_color,
        edgecolor="none",
        linewidth=0.0,
    )
    ax_hist.set_title(
        "A. Distribution of\nself articulation rate",
        fontsize=_scaled_fontsize(11, font_scale),
    )
    ax_hist.set_xlabel(
        "IPU articulation rate (syllables/s)",
        fontsize=_scaled_fontsize(10, font_scale),
    )
    ax_hist.set_ylabel("Count", fontsize=_scaled_fontsize(10, font_scale))
    ax_hist.tick_params(axis="both", labelsize=_scaled_fontsize(8, font_scale))

    _plot_subject_median_rainplot(
        ax=ax_subject,
        subject_summary=subject_summary,
        dyad_to_color=dyad_to_color,
        point_size=float(figure_config.get("point_size", 70)),
        dot_center_y=float(figure_config.get("dot_center_y", 0.0)),
        dot_spread_y=float(figure_config.get("dot_spread_y", 0.10)),
        jitter_sd=float(figure_config.get("jitter_sd", 0.012)),
        connector_alpha=float(figure_config.get("connector_alpha", 0.75)),
        dot_alpha=float(figure_config.get("dot_alpha", 0.95)),
        rng=rng,
        font_scale=font_scale,
        title="B. Participant median\nself articulation rate",
        xlabel="Median self articulation rate\n(syllables/s)",
    )
    _plot_population_prediction(
        ax=ax_prediction,
        prediction=prediction,
        line_color=line_color,
        line_width=line_width,
        font_scale=font_scale,
    )
    _plot_coefficients(
        ax=ax_coefficients,
        coefficients=coefficients,
        color=line_color,
        reference_color=str(theme["colors"]["reference"]),
        font_scale=font_scale,
    )
    fig.tight_layout(pad=1.4, h_pad=4.0, w_pad=3.0)

    figure_paths: list[Path] = []
    for fmt in formats:
        figure_path = output_dir / f"behavioural_figure_1_revised.{fmt}"
        if figure_path.exists():
            raise FileExistsError(f"Refusing to overwrite figure output: {figure_path}")
        fig.savefig(figure_path, dpi=dpi, bbox_inches="tight")
        figure_paths.append(figure_path)
    plt.close(fig)

    caption = (
        "Figure 1. Behavioural speech-rate summary. (A) Distribution of self IPU articulation "
        "rates in the primary sample (n = 4,747 events). (B) Participant median self "
        "articulation rates; paired participants are connected and coloured by dyad (30 "
        "participants, 15 dyads). (C) Population fixed-effect prediction from the primary "
        "within–between mixed model across the observed support of within-participant adjacent "
        "partner-rate deviations. The band is a 95% confidence interval for the adjusted mean, "
        "calculated from the complete fixed-effect design matrix and covariance matrix; random "
        "effects are excluded. Other-rate between-participant deviation is held at zero, and "
        "latency, within-run time, and numeric run are held at their primary-model sample means. "
        "(D) Within-participant adjacent-rate coefficients from the primary and joint lag-2 "
        "models and the lag-2 coefficient from the joint model, with profile-likelihood 95% "
        "confidence intervals. Lag-2 is the eligible partner IPU immediately preceding the "
        "selected adjacent partner IPU, retained only when it ended strictly before self onset. "
        "Panel D does not directly test differences between adjacent and lag-2 coefficients."
    )
    alt_text = (
        "Four-panel behavioural figure. Panel A is a grey histogram of 4,747 self IPU "
        "articulation rates. Panel B retains the existing raincloud-style participant-median "
        "display, with 30 participant points paired and coloured across 15 dyads. Panel C shows "
        "a gently positive blue population-level association between the deviation of adjacent "
        "partner rate from each participant's encountered-partner mean and adjusted predicted "
        "self articulation rate, with a pale blue 95% mean-confidence band. Panel D shows three "
        "horizontal coefficients with profile-likelihood 95% intervals and a vertical zero "
        "line: the two adjacent-rate estimates are positive, while the joint-model lag-2 "
        "estimate is near zero and its interval crosses zero. Lag-2 is the eligible partner IPU "
        "immediately preceding the selected adjacent partner IPU and is retained only when it "
        "ended strictly before self onset. The panel does not directly compare adjacent and "
        "lag-2 coefficients."
    )
    caption_path = output_dir / "behavioural_figure_1_caption.txt"
    alt_text_path = output_dir / "behavioural_figure_1_alt_text.txt"
    _write_text_new(caption_path, caption + "\n")
    _write_text_new(alt_text_path, alt_text + "\n")

    source_paths = [
        analysis_table_path,
        model_objects_path,
        coefficients_path,
        confidence_intervals_path,
        likelihood_ratio_tests_path,
        legacy_plot_data_path,
        source_manifest_path,
    ]
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "figure": "revised behavioural Figure 1",
        "layout": "2 x 2",
        "sample_counts": counts,
        "source_manifest_validation": source_manifest_validation,
        "units": {
            "panels_a_b_c": "syllables/s",
            "panel_d": "change in self syllables/s per 1 syllable/s change in partner rate",
        },
        "panel_a": {
            "source": str(panel_a_path),
            "histogram_bins": histogram_bins,
            "observed_rate_support": {
                "minimum": float(data["self_rate"].min()),
                "maximum": float(data["self_rate"].max()),
            },
            "axis_limits": "matplotlib automatic limits; no observations clipped",
        },
        "panel_b": {
            "source": str(panel_b_path),
            "ordered_subject_ids": subject_summary["subject_id"].astype(str).tolist(),
            "ordered_dyads": valid_dyads,
            "dyad_colors": {dyad: to_hex(color) for dyad, color in dyad_to_color.items()},
            "legacy_style_identity": legacy_style,
        },
        "panel_c": {
            "source": str(prediction_source_path),
            **model_metadata["panel_c"],
        },
        "panel_d": {
            "source": str(coefficient_source_path),
            **model_metadata["panel_d"],
        },
        "models": {
            "source_model_objects": str(model_objects_path),
            "identifiers": model_metadata["source_models"],
            "primary_formula": model_metadata["primary_formula"],
            "joint_formula": model_metadata["joint_formula"],
        },
        "style": {
            "preserved_from": "config/viz.yaml behavioural speech_rate and paper theme",
            "histogram_color": histogram_color,
            "regression_and_coefficient_color": line_color,
            "font_scale": font_scale,
            "dpi": dpi,
            "formats": list(formats),
        },
        "source_inputs": [
            {"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in source_paths
        ],
        "software": {
            "python_environment": _software_versions(),
            "r_environment": model_metadata.get("software", {}),
        },
        "git": _git_state(repository_root),
    }
    metadata_path = output_dir / "behavioural_figure_1_metadata.json"
    _write_json_new(metadata_path, metadata)

    output_paths = [
        *figure_paths,
        panel_a_path,
        panel_b_path,
        prediction_source_path,
        coefficient_source_path,
        model_metadata_path,
        caption_path,
        alt_text_path,
        metadata_path,
    ]
    manifest = {
        "status": "complete",
        "figure": "revised behavioural Figure 1",
        "source_run_manifest": str(source_manifest_path),
        "outputs": [
            {"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in output_paths
        ],
        "validation": {
            "authoritative_sample_identity": "passed",
            "source_manifest_output_hashes": "passed",
            "panel_c_observed_support": "passed",
            "panel_d_saved_coefficients_and_profile_intervals": "passed",
            "participant_and_dyad_counts": "passed",
            "retained_participant_order_dyad_links_and_colors": "passed",
            "direct_adjacent_vs_lag2_test_performed": False,
        },
    }
    manifest_path = output_dir / "behavioural_figure_1_provenance_manifest.json"
    _write_json_new(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest
