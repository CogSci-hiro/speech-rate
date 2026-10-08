"""Frozen metadata for the post-review partner-occupancy self-rate sensitivity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from rate.config import load_yaml_config
from rate.revision.config import (
    RevisionConfig,
    RevisionConfigError,
    configuration_hash,
)
from rate.revision.eeg_gatekeeper import prepare_self_rate_metadata
from rate.revision.metadata import (
    canonical_table_hash,
    event_id_set_hash,
    ordered_id_hash,
)

CONFIG_PATH = Path("config/cercor_self_rate_partner_occupancy_sensitivity_2026.yaml")
CONFIG_SHA256 = "3afb890d65d54823873132b3f7976cd005eeb6f0cb829d8836eaeae05f93bdc5"
EXPECTED_ROWS = 4747
EXPECTED_PARTICIPANTS = 30
EXPECTED_DYADS = 15
EXPECTED_ORDERED_IDS_SHA256 = (
    "7b9693f70d9461cc5ab129e5a929835a2e4e3571abdd7b2e68ae6d64829fbdd6"
)
EXPECTED_CANONICAL_TABLE_SHA256 = (
    "ebf775528aa57a5450f4faf0da0f0570c8d04a9a93804e62989650cef99f3478"
)


def load_sensitivity_config(path: Path | str = CONFIG_PATH) -> Mapping[str, Any]:
    payload = load_yaml_config(Path(path).resolve())
    if set(payload) != {"cercor_self_rate_partner_occupancy_sensitivity_2026"}:
        raise RevisionConfigError("Partner-occupancy sensitivity configuration root changed.")
    actual = configuration_hash(payload)
    if actual != CONFIG_SHA256:
        raise RevisionConfigError(
            f"Partner-occupancy sensitivity configuration hash changed: {actual}."
        )
    return payload["cercor_self_rate_partner_occupancy_sensitivity_2026"]


def _design_matrix(table: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    return np.column_stack(
        [np.ones(len(table)), *[table[column].to_numpy(dtype=float) for column in columns]]
    )


def _vif(matrix: np.ndarray, columns: Sequence[str]) -> Mapping[str, float]:
    result: dict[str, float] = {}
    for index, column in enumerate(columns, start=1):
        response = matrix[:, index]
        nuisance = np.delete(matrix, index, axis=1)
        coefficients, *_ = np.linalg.lstsq(nuisance, response, rcond=None)
        residual = response - nuisance @ coefficients
        total = float(np.sum((response - response.mean()) ** 2))
        residual_sum = float(np.sum(residual**2))
        if total <= 0.0 or residual_sum <= 0.0:
            raise RevisionConfigError(f"Cannot calculate finite VIF for {column}.")
        r_squared = 1.0 - residual_sum / total
        result[column] = float(1.0 / max(1.0 - r_squared, np.finfo(float).eps))
    return result


def _correlations(table: pd.DataFrame, columns: Sequence[str]) -> Mapping[str, Any]:
    frame = table.loc[:, list(columns)].astype(float)
    return {
        "columns": list(columns),
        "pearson": frame.corr(method="pearson").to_numpy(dtype=float).tolist(),
        "spearman": frame.corr(method="spearman").to_numpy(dtype=float).tolist(),
    }


def prepare_partner_occupancy_metadata(
    canonical: pd.DataFrame,
    *,
    config: RevisionConfig,
) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    """Reuse and audit canonical all-partner occupancy on the frozen Step-7 cohort."""
    if len(canonical) != EXPECTED_ROWS:
        raise RevisionConfigError(
            f"Partner-occupancy sensitivity has {len(canonical)} rows; expected {EXPECTED_ROWS}."
        )
    ordered_hash = ordered_id_hash(canonical["event_id"].astype(str))
    if ordered_hash != EXPECTED_ORDERED_IDS_SHA256:
        raise RevisionConfigError("Partner-occupancy ordered event identities changed.")
    table_hash = canonical_table_hash(canonical)
    if table_hash != EXPECTED_CANONICAL_TABLE_SHA256:
        raise RevisionConfigError("Partner-occupancy canonical table hash changed.")

    required = {
        "partner_speech_occupancy_pre",
        "partner_speech_duration_pre_s",
        "partner_ipu_count_pre",
        "partner_speech_present_at_self_onset",
        "dyad_id",
    }
    missing = sorted(required.difference(canonical.columns))
    if missing:
        raise RevisionConfigError(f"Canonical occupancy fields are missing: {missing}.")

    occupancy_raw = pd.to_numeric(
        canonical["partner_speech_occupancy_pre"], errors="raise"
    ).to_numpy(dtype=float)
    duration_raw = pd.to_numeric(
        canonical["partner_speech_duration_pre_s"], errors="raise"
    ).to_numpy(dtype=float)
    count_raw = pd.to_numeric(
        canonical["partner_ipu_count_pre"], errors="raise"
    ).to_numpy(dtype=float)
    if not (
        np.isfinite(occupancy_raw).all()
        and np.isfinite(duration_raw).all()
        and np.isfinite(count_raw).all()
    ):
        raise RevisionConfigError("Canonical partner occupancy contains non-finite values.")
    if np.any((occupancy_raw < 0.0) | (occupancy_raw > 1.0)):
        raise RevisionConfigError("Canonical partner occupancy is outside [0, 1].")
    if np.any((duration_raw < 0.0) | (duration_raw > 2.0)):
        raise RevisionConfigError("Canonical partner speech duration is outside [0, 2] seconds.")
    if not np.allclose(duration_raw, 2.0 * occupancy_raw, rtol=0.0, atol=1e-10):
        raise RevisionConfigError("Canonical occupancy and covered duration disagree.")
    if np.any(count_raw < 0.0) or not np.allclose(count_raw, np.round(count_raw)):
        raise RevisionConfigError("Canonical occupancy annotation counts are invalid.")

    metadata, primary_scaling = prepare_self_rate_metadata(canonical, config=config)
    if not np.array_equal(
        metadata["event_id"].astype(str).to_numpy(),
        canonical["event_id"].astype(str).to_numpy(),
    ):
        raise RevisionConfigError("Primary metadata preparation changed event order.")
    occupancy_mean = float(np.mean(occupancy_raw))
    occupancy_sd = float(np.std(occupancy_raw, ddof=0))
    if not np.isfinite(occupancy_sd) or occupancy_sd <= 0.0:
        raise RevisionConfigError("Partner occupancy cannot be standardized.")
    metadata["partner_speech_occupancy"] = (
        occupancy_raw - occupancy_mean
    ) / occupancy_sd

    full_columns = (
        "self_rate",
        "latency",
        "duration_s",
        "time_within_run",
        "run",
        "partner_speech_occupancy",
    )
    reduced_columns = tuple(name for name in full_columns if name != "self_rate")
    full = _design_matrix(metadata, full_columns)
    reduced = _design_matrix(metadata, reduced_columns)
    full_rank = int(np.linalg.matrix_rank(full))
    reduced_rank = int(np.linalg.matrix_rank(reduced))
    if full_rank != full.shape[1] or reduced_rank != reduced.shape[1]:
        raise RevisionConfigError("Partner-occupancy fixed-effect design is rank deficient.")

    continuous = (
        "self_rate",
        "latency",
        "duration_s",
        "time_within_run",
        "partner_speech_occupancy",
    )
    occupancy_scaling = {
        "source_column": "partner_speech_occupancy_pre",
        "source_units": "proportion_of_two_second_window",
        "mean": occupancy_mean,
        "standard_deviation": occupancy_sd,
        "ddof": 0,
        "population_rows": len(metadata),
    }
    audit = {
        "rows": len(metadata),
        "participants": int(metadata["subject_id"].nunique()),
        "dyads": int(canonical["dyad_id"].nunique()),
        "ordered_event_ids_sha256": ordered_hash,
        "event_id_set_sha256": event_id_set_hash(metadata["event_id"].astype(str)),
        "canonical_table_sha256": table_hash,
        "event_order_unchanged": True,
        "primary_predictor_scaling": primary_scaling,
        "primary_scaling_unchanged": True,
        "occupancy_scaling": occupancy_scaling,
        "scaling": {
            **dict(primary_scaling),
            "variables": {
                **dict(primary_scaling["variables"]),
                "partner_speech_occupancy": occupancy_scaling,
            },
        },
        "occupancy_provenance": {
            "canonical_source_column": "partner_speech_occupancy_pre",
            "duration_source_column": "partner_speech_duration_pre_s",
            "annotation_count_source_column": "partner_ipu_count_pre",
            "all_partner_speech_not_selected_ipu_only": True,
            "interval_union_avoids_double_counting": True,
            "window": "[self_onset-2.0, self_onset)",
            "zero_is_annotated_occupancy_not_verified_silence": True,
        },
        "occupancy_distribution": {
            "minimum": float(np.min(occupancy_raw)),
            "maximum": float(np.max(occupancy_raw)),
            "mean": occupancy_mean,
            "standard_deviation": occupancy_sd,
            "median": float(np.median(occupancy_raw)),
            "quartile_1": float(np.quantile(occupancy_raw, 0.25)),
            "quartile_3": float(np.quantile(occupancy_raw, 0.75)),
            "zero_count": int(np.sum(occupancy_raw == 0.0)),
            "one_count": int(np.sum(occupancy_raw == 1.0)),
            "missing_count": 0,
            "annotation_count_minimum": int(np.min(count_raw)),
            "annotation_count_maximum": int(np.max(count_raw)),
            "speech_present_at_self_onset_count": int(
                canonical["partner_speech_present_at_self_onset"].astype(bool).sum()
            ),
        },
        "correlations": _correlations(metadata, continuous),
        "design": {
            "full_columns": ["Intercept", *full_columns],
            "full_rank": full_rank,
            "full_condition_number": float(np.linalg.cond(full)),
            "reduced_columns": ["Intercept", *reduced_columns],
            "reduced_rank": reduced_rank,
            "reduced_condition_number": float(np.linalg.cond(reduced)),
            "variance_inflation_factors": _vif(full, full_columns),
        },
    }
    if audit["participants"] != EXPECTED_PARTICIPANTS or audit["dyads"] != EXPECTED_DYADS:
        raise RevisionConfigError("Partner-occupancy cohort participant/dyad counts changed.")
    return metadata.reset_index(drop=True), audit


def run_identity(ordered_ids_sha256: str = EXPECTED_ORDERED_IDS_SHA256) -> str:
    payload = {
        "analysis": "self_rate_partner_speech_occupancy",
        "configuration_sha256": CONFIG_SHA256,
        "ordered_event_ids_sha256": ordered_ids_sha256,
        "schedule_capacity": 5000,
    }
    digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()[:12]
    return (
        "self-rate-partner-speech-occupancy-sensitivity__"
        "primary-no-epoch-correction__complete-case-4747-negative-time-64x128__"
        "self-rate-partial-t-two-sided-tfce__initial-500__"
        f"cfg-{CONFIG_SHA256[:12]}__run-{digest}"
    )
