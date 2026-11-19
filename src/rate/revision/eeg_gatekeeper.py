"""Protected Step 7 self-rate EEG gatekeeper utilities.

The module keeps channel/time geometry, TFCE, stationarity diagnostics, and
resumable null accumulation explicit. Study inputs are loaded only by the CLI's
non-dry-run execution path.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from rate.revision.config import RevisionConfig, RevisionConfigError
from rate.revision.epochs import (
    epoch_index_hash,
    epoch_index_scientific_hash,
    numeric_array_hash,
    update_ordered_data_hash,
)
from rate.revision.metadata import (
    RATE_ATOL,
    RATE_RTOL,
    TIME_ATOL_S,
    canonical_table_hash,
    ordered_id_hash,
)
from rate.revision.mixed_model import summarize_feature_diagnostics
from rate.revision.paths import atomic_temporary_path, atomic_write_bytes
from rate.revision.permutation import PermutationSchedule

EXPECTED_OBSERVATIONS = 4747
EXPECTED_CHANNELS = 64
EXPECTED_NEGATIVE_SAMPLES = 128
EXPECTED_ORDERED_EVENT_IDS_SHA256 = (
    "7b9693f70d9461cc5ab129e5a929835a2e4e3571abdd7b2e68ae6d64829fbdd6"
)
EXPECTED_CANONICAL_TABLE_SHA256 = (
    "ebf775528aa57a5450f4faf0da0f0570c8d04a9a93804e62989650cef99f3478"
)
EXPECTED_PRIMARY_EPOCH_DATA_SHA256 = (
    "aa0395e82efc83af8272f775a4c7f041bafdae98405775f3830953592b9d608b"
)
EXPECTED_CHANNEL_ORDER_SHA256 = (
    "b0fd4d69aaae1fe9d2f09f5f869e44fe7d320661dc08bfc6d13967f5eb896a8e"
)
EXPECTED_EPOCH_INDEX_SHA256 = (
    "ba61254d85fc230246882404409454129d57c98137d7b0f547e76b3729beaa23"
)
EXPECTED_EPOCH_INDEX_SCIENTIFIC_SHA256 = (
    "adb5791e6d64fddd660549afb08a5e3cf90bf0cc56e6de5fbaab7d089010eced"
)


@dataclass(frozen=True)
class AdjacencyBundle:
    sensor: sparse.csr_array
    combined: sparse.csr_array
    channel_names: tuple[str, ...]
    audit: Mapping[str, Any]


@dataclass(frozen=True)
class SignedTfceMaps:
    positive: np.ndarray
    negative: np.ndarray
    signed_by_observed_t: np.ndarray


@dataclass(frozen=True)
class FullModelMaps:
    beta: np.ndarray
    standard_error: np.ndarray
    t: np.ndarray
    design_matrix: np.ndarray
    column_names: tuple[str, ...]
    diagnostics: Mapping[str, Any]
    feature_diagnostics: pd.DataFrame


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _normalise_channel(value: str) -> str:
    return "".join(char for char in str(value).casefold() if char.isalnum())


def _dense_binary_hash(matrix: sparse.spmatrix | sparse.sparray) -> str:
    dense = np.ascontiguousarray((matrix.toarray() != 0).astype(np.uint8))
    return hashlib.sha256(dense.tobytes()).hexdigest()


def _sparse_binary_hash(matrix: sparse.spmatrix | sparse.sparray) -> str:
    canonical = sparse.csr_array(matrix, dtype=np.uint8)
    canonical.sum_duplicates()
    canonical.sort_indices()
    digest = hashlib.sha256()
    digest.update(json.dumps(list(canonical.shape), separators=(",", ":")).encode())
    digest.update(b"\0")
    for values in (canonical.indptr, canonical.indices, canonical.data):
        array = np.ascontiguousarray(values)
        digest.update(array.dtype.str.encode())
        digest.update(b"\0")
        digest.update(array.tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_biosemi64_adjacency(
    channel_names: Sequence[str], *, n_times: int, config: RevisionConfig
) -> AdjacencyBundle:
    """Resolve and validate the frozen acquisition-template adjacency."""
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    try:
        import mne
    except Exception as exc:  # pragma: no cover - dependency failure
        raise RevisionConfigError(
            "MNE is required for frozen sensor adjacency."
        ) from exc

    requested = tuple(str(value) for value in channel_names)
    if len(requested) != EXPECTED_CHANNELS or len(set(requested)) != len(requested):
        raise RevisionConfigError("Frozen epoch channels must be 64 unique names.")
    template, template_names = mne.channels.read_ch_adjacency("biosemi64")
    template_names = tuple(str(value) for value in template_names)
    requested_index = {
        _normalise_channel(value): index for index, value in enumerate(requested)
    }
    template_index = {
        _normalise_channel(value): index for index, value in enumerate(template_names)
    }
    if len(requested_index) != len(requested) or len(template_index) != len(
        template_names
    ):
        raise RevisionConfigError("Channel normalization is not bijective.")
    missing = sorted(set(requested_index).difference(template_index))
    extra = sorted(set(template_index).difference(requested_index))
    if missing or extra:
        raise RevisionConfigError(
            f"biosemi64 channel-set mismatch after narrow normalization: missing={missing}, extra={extra}."
        )
    order = np.asarray(
        [template_index[_normalise_channel(value)] for value in requested], dtype=int
    )
    sensor = sparse.csr_array(template[order][:, order], dtype=np.uint8)
    sensor.data[:] = 1
    sensor.setdiag(0)
    sensor.eliminate_zeros()
    if (sensor != sensor.T).nnz:
        raise RevisionConfigError("Frozen sensor adjacency is not symmetric.")
    degrees = np.asarray(sensor.sum(axis=1)).ravel().astype(int)
    if np.any(degrees == 0):
        raise RevisionConfigError(
            "Frozen sensor adjacency contains an isolated sensor."
        )
    component_count = int(connected_components(sensor, directed=False)[0])
    if component_count != 1:
        raise RevisionConfigError(
            f"Frozen sensor adjacency has {component_count} connected components."
        )
    settings = config.revision["inference"]["tfce"]["adjacency"]
    matrix_hash = _dense_binary_hash(sensor)
    edge_count = int(sensor.nnz // 2)
    degree_distribution = {
        str(value): int(np.sum(degrees == value)) for value in sorted(set(degrees))
    }
    if matrix_hash != settings["expected_matrix_sha256"]:
        raise RevisionConfigError(
            f"biosemi64 matrix hash changed: {matrix_hash} != {settings['expected_matrix_sha256']}."
        )
    if edge_count != int(settings["expected_undirected_edge_count"]):
        raise RevisionConfigError("biosemi64 edge count changed.")
    if degree_distribution != settings["expected_degree_distribution"]:
        raise RevisionConfigError("biosemi64 degree distribution changed.")
    if n_times not in {EXPECTED_NEGATIVE_SAMPLES, 64}:
        raise RevisionConfigError(
            "Verified temporal adjacency requires either 128 self-onset samples "
            "or 64 exploratory partner-offset samples."
        )

    temporal = sparse.diags(
        [np.ones(n_times - 1, dtype=np.uint8)] * 2,
        offsets=[-1, 1],
        shape=(n_times, n_times),
        format="csr",
        dtype=np.uint8,
    )
    combined = sparse.kron(sensor, sparse.eye(n_times, dtype=np.uint8), format="csr")
    combined += sparse.kron(
        sparse.eye(len(requested), dtype=np.uint8), temporal, format="csr"
    )
    combined.data[:] = 1
    combined.setdiag(0)
    combined.eliminate_zeros()
    expected_combined_edges = edge_count * n_times + len(requested) * (n_times - 1)
    if int(combined.nnz // 2) != expected_combined_edges:
        raise RevisionConfigError(
            "Combined sensor-time adjacency edge count is invalid."
        )
    mapping = [
        {
            "epoch_index": index,
            "epoch_name": name,
            "template_index": int(order[index]),
            "template_name": template_names[int(order[index])],
        }
        for index, name in enumerate(requested)
    ]
    audit = {
        "mne_version": str(mne.__version__),
        "template_identity": "mne.channels.read_ch_adjacency('biosemi64')",
        "normalization": settings["channel_normalization"],
        "exact_order_equal_before_reordering": list(requested) == list(template_names),
        "mapping": mapping,
        "sensor_matrix_sha256": matrix_hash,
        "sensor_matrix_hash_algorithm": settings["matrix_hash_algorithm"],
        "sensor_undirected_edge_count": edge_count,
        "sensor_degree_distribution": degree_distribution,
        "sensor_connected_components": component_count,
        "combined_shape": list(combined.shape),
        "combined_undirected_edge_count": int(combined.nnz // 2),
        "combined_sparse_sha256": _sparse_binary_hash(combined),
        "combined_sparse_hash_algorithm": "sha256_csr_shape_indptr_indices_data",
        "flattening": settings["flattening"],
        "first_last_time_connected": bool(combined[0, n_times - 1]),
    }
    return AdjacencyBundle(
        sensor=sensor, combined=combined, channel_names=requested, audit=audit
    )


def prepare_self_rate_metadata(
    canonical: pd.DataFrame, *, config: RevisionConfig
) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    """Bind the model table to the frozen rows and pooled ddof=0 scaling."""
    if canonical_table_hash(canonical) != EXPECTED_CANONICAL_TABLE_SHA256:
        raise RevisionConfigError("Canonical metadata table hash changed.")
    event_ids = canonical["event_id"].astype(str).tolist()
    if len(canonical) != EXPECTED_OBSERVATIONS:
        raise RevisionConfigError("Self-rate EEG metadata must contain 4,747 rows.")
    if ordered_id_hash(event_ids) != EXPECTED_ORDERED_EVENT_IDS_SHA256:
        raise RevisionConfigError("Self-rate EEG ordered event identities changed.")
    source_columns = {
        "event_id": "event_id",
        "self_participant_id": "subject_id",
        "run_progression_numeric": "run",
        "self_onset_s": "self_ipu_onset",
        "self_rate": "self_rate",
        "latency_s": "latency",
        "self_duration_s": "duration_s",
        "time_within_run": "time_within_run",
    }
    missing = sorted(set(source_columns).difference(canonical.columns))
    if missing:
        raise RevisionConfigError(
            f"Canonical metadata lacks EEG model fields: {missing}"
        )
    table = canonical[list(source_columns)].rename(columns=source_columns).copy()
    table["subject_id"] = table["subject_id"].astype(str)
    table["run"] = pd.to_numeric(table["run"], errors="raise")
    table["self_ipu_onset"] = pd.to_numeric(table["self_ipu_onset"], errors="raise")
    scaled = ("self_rate", "latency", "duration_s", "time_within_run")
    scaling: dict[str, Any] = {
        "method": "pooled_z_score",
        "ddof": 0,
        "population_rows": len(table),
        "variables": {},
        "run_standardized": False,
    }
    for column in scaled:
        values = pd.to_numeric(table[column], errors="raise").to_numpy(dtype=float)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=0))
        if not np.isfinite(values).all() or not np.isfinite(sd) or sd <= 0:
            raise RevisionConfigError(f"Cannot standardize EEG predictor {column!r}.")
        table[column] = (values - mean) / sd
        scaling["variables"][column] = {
            "source_units": (
                "syllables_per_second"
                if column == "self_rate"
                else (
                    "seconds"
                    if column in {"latency", "duration_s"}
                    else "frozen_normalized_progression"
                )
            ),
            "mean": mean,
            "standard_deviation": sd,
        }
    numeric = table[[*scaled, "run", "self_ipu_onset"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise RevisionConfigError(
            "Prepared EEG model metadata contains non-finite values."
        )
    if table["subject_id"].nunique() != 30:
        raise RevisionConfigError(
            "Self-rate EEG metadata does not contain 30 participants."
        )
    primary = config.revision["eeg_models"]["self_rate_primary"]
    scaling["full_formula"] = primary["full_formula"]
    scaling["reduced_formula"] = primary["reduced_formula"]
    return table.reset_index(drop=True), scaling


def prepare_partner_rate_metadata(
    canonical: pd.DataFrame, *, config: RevisionConfig
) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    """Bind Step 8 to the selected adjacent partner IPU and frozen rows."""
    if canonical_table_hash(canonical) != EXPECTED_CANONICAL_TABLE_SHA256:
        raise RevisionConfigError("Canonical metadata table hash changed.")
    event_ids = canonical["event_id"].astype(str).tolist()
    if len(canonical) != EXPECTED_OBSERVATIONS:
        raise RevisionConfigError("Partner-rate EEG metadata must contain 4,747 rows.")
    if ordered_id_hash(event_ids) != EXPECTED_ORDERED_EVENT_IDS_SHA256:
        raise RevisionConfigError("Partner-rate EEG ordered event identities changed.")

    primary = config.revision["eeg_models"]["partner_rate_primary"]
    configured = primary["source_columns"]
    source_columns = {
        "event_id": "event_id",
        "self_participant_id": "subject_id",
        "run_progression_numeric": "run",
        "self_onset_s": "self_ipu_onset",
        configured["selected_partner_ipu_id"]: "selected_partner_ipu_id",
        configured["partner_rate"]: "partner_rate",
        configured["partner_syllable_count"]: "partner_syllable_count",
        configured["partner_duration_s"]: "partner_duration_s",
        configured["partner_offset_s"]: "partner_offset_s",
        configured["latency"]: "latency",
        "latency_class": "latency_class",
        "time_within_run": "time_within_run",
    }
    missing = sorted(set(source_columns).difference(canonical.columns))
    if missing:
        raise RevisionConfigError(
            f"Canonical metadata lacks partner-rate EEG fields: {missing}"
        )
    table = canonical[list(source_columns)].rename(columns=source_columns).copy()
    table["event_id"] = table["event_id"].astype(str)
    table["subject_id"] = table["subject_id"].astype(str)
    table["selected_partner_ipu_id"] = table["selected_partner_ipu_id"].astype(str)
    if table["event_id"].duplicated().any():
        raise RevisionConfigError("Partner-rate EEG event identities are not unique.")
    if table["selected_partner_ipu_id"].str.strip().eq("").any():
        raise RevisionConfigError("A selected adjacent partner IPU identity is empty.")

    numeric_columns = (
        "run",
        "self_ipu_onset",
        "partner_rate",
        "partner_syllable_count",
        "partner_duration_s",
        "partner_offset_s",
        "latency",
        "time_within_run",
    )
    for column in numeric_columns:
        table[column] = pd.to_numeric(table[column], errors="raise")
    numeric = table[list(numeric_columns)].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise RevisionConfigError(
            "Prepared partner-rate EEG metadata contains non-finite values."
        )
    if np.any(table["partner_duration_s"].to_numpy(float) <= 0.0):
        raise RevisionConfigError("Selected partner IPU duration must be positive.")
    if np.any(table["partner_syllable_count"].to_numpy(float) <= 0.0):
        raise RevisionConfigError(
            "Selected partner IPU syllable count must be positive."
        )
    reconstructed_rate = table["partner_syllable_count"].to_numpy(float) / table[
        "partner_duration_s"
    ].to_numpy(float)
    if not np.allclose(
        table["partner_rate"].to_numpy(float),
        reconstructed_rate,
        rtol=RATE_RTOL,
        atol=RATE_ATOL,
    ):
        raise RevisionConfigError(
            "Partner rate does not reconstruct from the selected IPU count/duration."
        )
    reconstructed_latency = table["self_ipu_onset"].to_numpy(float) - table[
        "partner_offset_s"
    ].to_numpy(float)
    if not np.allclose(
        table["latency"].to_numpy(float),
        reconstructed_latency,
        rtol=0.0,
        atol=TIME_ATOL_S,
    ):
        raise RevisionConfigError(
            "Latency does not reconstruct from self onset and selected partner offset."
        )
    class_counts = table["latency_class"].astype(str).value_counts().to_dict()
    expected_class_counts = {
        "positive_latency": 3675,
        "negative_latency": 1070,
        "zero_latency": 2,
    }
    if class_counts != expected_class_counts:
        raise RevisionConfigError(
            f"Frozen latency-class counts changed: {class_counts}."
        )
    if set(class_counts) != set(primary["retain_latency_classes"]):
        raise RevisionConfigError("A frozen latency class was omitted or added.")
    if table["subject_id"].nunique() != 30:
        raise RevisionConfigError(
            "Partner-rate EEG metadata does not contain 30 participants."
        )

    scaled = ("partner_rate", "latency", "partner_duration_s", "time_within_run")
    scaling: dict[str, Any] = {
        "method": "pooled_z_score",
        "ddof": 0,
        "population_rows": len(table),
        "variables": {},
        "run_standardized": False,
        "selected_partner_ipu_identity_verified": True,
        "partner_rate_reconstruction_verified": True,
        "latency_reconstruction_verified": True,
        "latency_class_counts": expected_class_counts,
    }
    for column in scaled:
        values = table[column].to_numpy(dtype=float)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=0))
        if not np.isfinite(sd) or sd <= 0:
            raise RevisionConfigError(
                f"Cannot standardize partner-rate EEG predictor {column!r}."
            )
        table[column] = (values - mean) / sd
        scaling["variables"][column] = {
            "source_units": (
                "syllables_per_second"
                if column == "partner_rate"
                else (
                    "seconds"
                    if column in {"latency", "partner_duration_s"}
                    else "frozen_normalized_progression"
                )
            ),
            "mean": mean,
            "standard_deviation": sd,
        }
    scaling["full_formula"] = primary["full_formula"]
    scaling["reduced_formula"] = primary["reduced_formula"]
    return table.reset_index(drop=True), scaling


def to_lmeeeg_formula(frozen_formula: str) -> str:
    """Translate only the symbolic outcome name required by installed lmeeeg."""
    normalized = " ".join(str(frozen_formula).split())
    if not normalized.startswith("EEG ~ "):
        raise RevisionConfigError(
            "Frozen Step 7 formula must use the EEG symbolic outcome."
        )
    translated = "y ~ " + normalized.removeprefix("EEG ~ ")
    if translated.count("~") != 1:
        raise RevisionConfigError("Formula outcome translation changed model syntax.")
    return translated


def validate_primary_epoch_inputs(
    *,
    canonical: pd.DataFrame,
    epoch_index: pd.DataFrame,
    transformation_validation: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Prove Step 3/4 row, geometry, channel, and data identities before loading EEG."""
    return validate_epoch_inputs(
        canonical=canonical,
        epoch_index=epoch_index,
        transformation_validation=transformation_validation,
        variant="primary_no_epoch_correction",
        expected_epoch_index_sha256=EXPECTED_EPOCH_INDEX_SHA256,
        expected_epoch_index_scientific_sha256=(
            EXPECTED_EPOCH_INDEX_SCIENTIFIC_SHA256
        ),
        expected_epoch_data_sha256=EXPECTED_PRIMARY_EPOCH_DATA_SHA256,
    )


def validate_epoch_inputs(
    *,
    canonical: pd.DataFrame,
    epoch_index: pd.DataFrame,
    transformation_validation: Mapping[str, Any],
    variant: str,
    expected_epoch_index_sha256: str,
    expected_epoch_index_scientific_sha256: str,
    expected_epoch_data_sha256: str,
) -> Mapping[str, Any]:
    """Prove row, geometry, channel, variant, and transformed-data identities."""
    event_ids = canonical["event_id"].astype(str).tolist()
    indexed_ids = epoch_index["event_id"].astype(str).tolist()
    if indexed_ids != event_ids:
        raise RevisionConfigError(
            "Epoch index rows do not match canonical metadata order."
        )
    observed_epoch_index_sha256 = epoch_index_hash(epoch_index)
    observed_scientific_sha256 = epoch_index_scientific_hash(epoch_index)
    relocated_epoch_paths = observed_epoch_index_sha256 != expected_epoch_index_sha256
    if relocated_epoch_paths and (
        os.environ.get("RATE_REPRO_CHECKOUT_VERIFIED") != "1"
        or observed_scientific_sha256 != expected_epoch_index_scientific_sha256
    ):
        raise RevisionConfigError("Ordered epoch-index hash changed.")
    if not relocated_epoch_paths and (
        observed_scientific_sha256 != expected_epoch_index_scientific_sha256
    ):
        raise RevisionConfigError("Ordered epoch-index scientific hash changed.")
    if not np.array_equal(
        epoch_index["global_epoch_index"].to_numpy(dtype=int),
        np.arange(EXPECTED_OBSERVATIONS),
    ):
        raise RevisionConfigError(
            "Global epoch indices are not contiguous frozen row order."
        )
    if set(epoch_index["variant"].astype(str)) != {variant}:
        raise RevisionConfigError(f"Epoch index is not variant {variant!r}.")
    validation = transformation_validation
    if validation.get("status") != "ok" or validation.get("variant") != variant:
        raise RevisionConfigError(
            f"Epoch validation is not successful for {variant!r}."
        )
    if validation["counts"]["epochs"] != EXPECTED_OBSERVATIONS:
        raise RevisionConfigError("Epoch validation count changed.")
    if validation["counts"]["participants"] != 30:
        raise RevisionConfigError("Epoch participant count changed.")
    if validation["counts"]["dyads"] != 15:
        raise RevisionConfigError("Epoch dyad count changed.")
    if validation["channels"]["count"] != EXPECTED_CHANNELS:
        raise RevisionConfigError("Epoch channel count changed.")
    if validation["channels"]["order_sha256"] != EXPECTED_CHANNEL_ORDER_SHA256:
        raise RevisionConfigError("Epoch channel-order hash changed.")
    geometry = validation["geometry"]
    if (
        float(geometry["sfreq_hz"]) != 64.0
        or float(geometry["tmin_s"]) != -2.0
        or float(geometry["tmax_s"]) != 0.5
        or int(geometry["n_samples"]) != 161
    ):
        raise RevisionConfigError("Epoch time geometry changed.")
    if geometry["confirmatory_negative_sample_count"] != EXPECTED_NEGATIVE_SAMPLES:
        raise RevisionConfigError("Epoch negative-time sample count changed.")
    if geometry["t_zero_in_confirmatory_mask"]:
        raise RevisionConfigError("Epoch confirmatory mask includes time zero.")
    hashes = validation["hashes"]
    if hashes["canonical_metadata_input"] != EXPECTED_CANONICAL_TABLE_SHA256:
        raise RevisionConfigError("Epoch canonical-table identity changed.")
    if hashes["ordered_event_ids_after"] != EXPECTED_ORDERED_EVENT_IDS_SHA256:
        raise RevisionConfigError("Epoch ordered event identity changed.")
    expected_validation_index_sha256 = (
        observed_epoch_index_sha256
        if relocated_epoch_paths
        else expected_epoch_index_sha256
    )
    if (
        hashes["ordered_epoch_index_after_serialization"]
        != expected_validation_index_sha256
    ):
        raise RevisionConfigError("Epoch validation index identity changed.")
    if (
        hashes["ordered_reloaded_data_sha256"] != expected_epoch_data_sha256
        or hashes["ordered_transformed_data_sha256"] != expected_epoch_data_sha256
    ):
        raise RevisionConfigError("Epoch transformed-data identity changed.")
    future = validation["transformation_validation"]["future_information_diagnostic"]
    if float(future["synthetic_preonset_max_absolute_difference"][variant]) != 0.0:
        raise RevisionConfigError("Epoch correction uses future information.")
    if (
        variant == "sensitivity_early_baseline"
        and float(
            validation["transformation_validation"]["early_baseline_max_absolute_mean"]
        )
        > 1e-15
    ):
        raise RevisionConfigError("Early-baseline transformation validation changed.")
    if variant == "sensitivity_preonset_detrend" and (
        float(
            validation["transformation_validation"][
                "detrend_max_absolute_fitted_intercept"
            ]
        )
        > 1e-15
        or float(
            validation["transformation_validation"]["detrend_max_absolute_fitted_slope"]
        )
        > 1e-15
    ):
        raise RevisionConfigError("Pre-onset detrending validation changed.")
    files = tuple(dict.fromkeys(epoch_index["epoch_file"].astype(str)))
    missing = [path for path in files if not Path(path).is_file()]
    if missing:
        raise RevisionConfigError(f"Epoch file is missing: {missing[0]}")
    return {
        "status": "ok",
        "variant": variant,
        "canonical_table_sha256": EXPECTED_CANONICAL_TABLE_SHA256,
        "ordered_event_ids_sha256": EXPECTED_ORDERED_EVENT_IDS_SHA256,
        "ordered_epoch_index_sha256": observed_epoch_index_sha256,
        "historical_ordered_epoch_index_sha256": expected_epoch_index_sha256,
        "ordered_epoch_index_scientific_sha256": observed_scientific_sha256,
        "epoch_file_paths_relocated": relocated_epoch_paths,
        "epoch_data_sha256": expected_epoch_data_sha256,
        "primary_epoch_data_sha256": (
            expected_epoch_data_sha256
            if variant == "primary_no_epoch_correction"
            else None
        ),
        "channel_order_sha256": EXPECTED_CHANNEL_ORDER_SHA256,
        "epoch_files": len(files),
        "rows": len(epoch_index),
        "channels": validation["channels"]["ordered_names"],
        "negative_samples": EXPECTED_NEGATIVE_SAMPLES,
        "full_time_vector_sha256": geometry["time_vector_sha256"],
    }


def load_primary_negative_epoch_cube(
    *, epoch_index: pd.DataFrame, expected_channels: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, str]:
    """Load frozen Step 4 files participant-wise and verify their aggregate identity."""
    return load_negative_epoch_cube(
        epoch_index=epoch_index,
        expected_channels=expected_channels,
        expected_epoch_data_sha256=EXPECTED_PRIMARY_EPOCH_DATA_SHA256,
        variant="primary_no_epoch_correction",
    )


def load_negative_epoch_cube(
    *,
    epoch_index: pd.DataFrame,
    expected_channels: Sequence[str],
    expected_epoch_data_sha256: str,
    variant: str,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Load one qualified frozen variant and return only strict pre-onset samples."""
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    try:
        import mne
    except Exception as exc:  # pragma: no cover - dependency failure
        raise RevisionConfigError(
            "MNE is required to load primary epoch files."
        ) from exc
    response = np.empty(
        (len(epoch_index), len(expected_channels), EXPECTED_NEGATIVE_SAMPLES),
        dtype=np.float64,
    )
    aggregate = hashlib.sha256()
    negative_times: np.ndarray | None = None
    for epoch_file, rows in epoch_index.groupby("epoch_file", sort=False):
        rows = rows.sort_values("subject_epoch_index", kind="mergesort")
        epochs = mne.read_epochs(str(epoch_file), preload=True, verbose="ERROR")
        if tuple(epochs.ch_names) != tuple(expected_channels):
            raise RevisionConfigError(f"Channel order changed in {epoch_file}.")
        if epochs.metadata is None:
            raise RevisionConfigError(f"Epoch metadata is missing in {epoch_file}.")
        embedded_ids = epochs.metadata["event_id"].astype(str).tolist()
        expected_ids = rows["event_id"].astype(str).tolist()
        if embedded_ids != expected_ids:
            raise RevisionConfigError(f"Embedded event order changed in {epoch_file}.")
        data = epochs.get_data(copy=True).astype(np.float64, copy=False)
        update_ordered_data_hash(aggregate, embedded_ids, data)
        mask = np.asarray((epochs.times >= -2.0) & (epochs.times < 0.0), dtype=bool)
        if int(mask.sum()) != EXPECTED_NEGATIVE_SAMPLES:
            raise RevisionConfigError(f"Negative-time mask changed in {epoch_file}.")
        current_times = np.asarray(epochs.times[mask], dtype=float)
        if negative_times is None:
            negative_times = current_times
        elif not np.array_equal(negative_times, current_times):
            raise RevisionConfigError(
                "Negative-time vectors differ across epoch files."
            )
        global_indices = rows["global_epoch_index"].to_numpy(dtype=int)
        response[global_indices] = data[:, :, mask]
        del data, epochs
    if aggregate.hexdigest() != expected_epoch_data_sha256:
        raise RevisionConfigError(f"Reloaded {variant} epoch data hash changed.")
    if negative_times is None or not np.all(np.diff(negative_times) > 0):
        raise RevisionConfigError("Negative-time axis is absent or non-monotonic.")
    if negative_times[0] < -2.0 or np.any(negative_times >= 0.0):
        raise RevisionConfigError("Negative-time axis violates -2 <= t < 0.")
    if not np.isfinite(response).all():
        raise RevisionConfigError(
            f"{variant} epoch response contains non-finite values."
        )
    return response, negative_times, numeric_array_hash(negative_times)


def fit_full_model_maps(
    response: np.ndarray,
    metadata: pd.DataFrame,
    *,
    formula: str,
    effect: str,
    group_column: str = "subject_id",
    numerical_fitting: Mapping[str, Any] | None = None,
) -> FullModelMaps:
    """Fit the actual lmeEEG model and retain the frozen coefficient maps."""
    from rate.revision.permutation import _fit_lmeeeg_response

    result = _fit_lmeeeg_response(
        response,
        metadata,
        formula=formula,
        group_column=group_column,
        store_fitted_random_effects=False,
        store_marginal_eeg=True,
        numerical_fitting=numerical_fitting,
    )
    names = tuple(str(value) for value in result.design_spec.fixed_column_names)
    if (
        effect not in names
        or effect not in result.ols_betas
        or effect not in result.ols_t_values
    ):
        raise RevisionConfigError(f"Full model lacks tested effect {effect!r}.")
    design = np.asarray(result.design_spec.fixed_design_matrix, dtype=float)
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise RevisionConfigError("Full self-rate fixed design is rank deficient.")
    scale_factor = float(
        result.backend_metadata["response_numerical_fitting"]["response_scale_factor"]
    )
    beta = np.asarray(result.ols_betas[effect], dtype=float) / scale_factor
    t_values = np.asarray(result.ols_t_values[effect], dtype=float)
    effect_index = names.index(effect)
    xtx_inverse = np.linalg.inv(design.T @ design)
    standard_error = (
        np.sqrt(
            np.asarray(result.ols_residual_variance, dtype=float)
            * float(xtx_inverse[effect_index, effect_index])
        )
        / scale_factor
    )
    if not all(
        np.isfinite(values).all() for values in (beta, standard_error, t_values)
    ):
        raise RevisionConfigError("Observed beta, SE, or partial-t map is non-finite.")
    diagnostics = (
        summarize_feature_diagnostics(result.feature_diagnostics)
        if numerical_fitting is not None
        else {
            "features": int(len(result.feature_diagnostics)),
            "converged_features": int(result.feature_diagnostics["converged"].sum()),
            "boundary_warning_features": int(
                result.feature_diagnostics["boundary_warning"].sum()
            ),
        }
    ) | {
        "response_numerical_fitting": result.backend_metadata[
            "response_numerical_fitting"
        ]
    }
    return FullModelMaps(
        beta=beta,
        standard_error=standard_error,
        t=t_values,
        design_matrix=design,
        column_names=names,
        diagnostics=diagnostics,
        feature_diagnostics=result.feature_diagnostics.copy(deep=True),
    )


def fit_full_t_only(
    response: np.ndarray,
    metadata: pd.DataFrame,
    *,
    formula: str,
    effect: str,
    expected_design: np.ndarray,
    expected_columns: Sequence[str],
    numerical_fitting: Mapping[str, Any] | None = None,
    diagnostics_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> np.ndarray:
    """Refit one permuted response and assert immutable design rows."""
    fitted = fit_full_model_maps(
        response,
        metadata,
        formula=formula,
        effect=effect,
        group_column="subject_id",
        numerical_fitting=numerical_fitting,
    )
    if fitted.column_names != tuple(expected_columns) or not np.array_equal(
        fitted.design_matrix, expected_design
    ):
        raise RevisionConfigError("Full fixed design changed during permutation refit.")
    if diagnostics_callback is not None:
        diagnostics_callback(fitted.diagnostics)
    return fitted.t


def _tfce_positive(
    values: np.ndarray,
    *,
    adjacency: sparse.spmatrix | sparse.sparray,
    parameters: Mapping[str, float],
) -> np.ndarray:
    try:
        from mne.stats.cluster_level import _find_clusters
    except Exception as exc:  # pragma: no cover - dependency failure
        raise RevisionConfigError("MNE TFCE implementation is unavailable.") from exc
    required = {"start", "step", "h_power", "e_power"}
    if set(parameters) != required:
        raise RevisionConfigError(
            f"TFCE parameters must be explicit and exactly {sorted(required)}."
        )
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise RevisionConfigError("TFCE input must be a finite channel-by-time map.")
    if adjacency.shape != (array.size, array.size):
        raise RevisionConfigError(
            "Combined adjacency does not match flattened TFCE nodes."
        )
    _, transformed = _find_clusters(
        array.ravel(order="C"),
        threshold={key: float(value) for key, value in parameters.items()},
        tail=1,
        adjacency=sparse.coo_array(adjacency),
    )
    return np.asarray(transformed, dtype=float).reshape(array.shape, order="C")


def signed_two_sided_tfce(
    statistic: np.ndarray,
    *,
    adjacency: sparse.spmatrix | sparse.sparray,
    parameters: Mapping[str, float],
) -> SignedTfceMaps:
    """Compute positive and negative TFCE separately and preserve t-map direction."""
    values = np.asarray(statistic, dtype=float)
    positive = _tfce_positive(values, adjacency=adjacency, parameters=parameters)
    negative = _tfce_positive(-values, adjacency=adjacency, parameters=parameters)
    signed = np.where(values >= 0, positive, -negative)
    return SignedTfceMaps(
        positive=positive, negative=negative, signed_by_observed_t=signed
    )


def null_maximum(tfce: SignedTfceMaps) -> float:
    return float(max(np.max(tfce.positive), np.max(tfce.negative)))


def corrected_p_from_null_maxima(
    observed: SignedTfceMaps, null_maxima: np.ndarray
) -> np.ndarray:
    maxima = np.asarray(null_maxima, dtype=float)
    if maxima.ndim != 1 or len(maxima) < 1 or not np.isfinite(maxima).all():
        raise RevisionConfigError("Null maxima must be one finite non-empty vector.")
    observed_unsigned = np.maximum(observed.positive, observed.negative)
    return (
        1 + np.sum(maxima[:, None, None] >= observed_unsigned[None, :, :], axis=0)
    ) / (len(maxima) + 1)


def summarize_significant_components(
    *,
    t_map: np.ndarray,
    tfce_map: np.ndarray,
    corrected_p: np.ndarray,
    adjacency: sparse.spmatrix | sparse.sparray,
    channel_names: Sequence[str],
    times_s: np.ndarray,
    alpha: float,
) -> list[Mapping[str, Any]]:
    """Summarize same-sign connected corrected nodes without extra thresholds."""
    t_values = np.asarray(t_map, dtype=float)
    tfce_values = np.asarray(tfce_map, dtype=float)
    p_values = np.asarray(corrected_p, dtype=float)
    if not (t_values.shape == tfce_values.shape == p_values.shape):
        raise RevisionConfigError("Component maps have inconsistent shapes.")
    n_channels, n_times = t_values.shape
    if adjacency.shape != (t_values.size, t_values.size):
        raise RevisionConfigError("Component adjacency shape is invalid.")
    components: list[Mapping[str, Any]] = []
    for direction, sign_mask in (
        ("positive", t_values > 0),
        ("negative", t_values < 0),
    ):
        selected = np.flatnonzero(((p_values <= alpha) & sign_mask).ravel(order="C"))
        if not len(selected):
            continue
        subgraph = sparse.csr_array(adjacency)[selected][:, selected]
        count, labels = connected_components(subgraph, directed=False)
        for component_index in range(int(count)):
            nodes = selected[labels == component_index]
            channels = nodes // n_times
            times = nodes % n_times
            absolute_t = np.abs(t_values.ravel(order="C")[nodes])
            peak_node = int(nodes[int(np.argmax(absolute_t))])
            peak_channel, peak_time = divmod(peak_node, n_times)
            components.append(
                {
                    "direction": direction,
                    "time_range_s": [
                        float(times_s[times].min()),
                        float(times_s[times].max()),
                    ],
                    "channel_union": [
                        str(channel_names[index])
                        for index in sorted(set(channels.tolist()))
                    ],
                    "node_count": int(len(nodes)),
                    "peak_absolute_t": float(abs(t_values[peak_channel, peak_time])),
                    "peak_channel": str(channel_names[peak_channel]),
                    "peak_time_s": float(times_s[peak_time]),
                    "maximum_tfce": float(
                        np.max(np.abs(tfce_values.ravel(order="C")[nodes]))
                    ),
                    "minimum_corrected_p": float(
                        np.min(p_values.ravel(order="C")[nodes])
                    ),
                }
            )
    return components


def _distribution(values: np.ndarray) -> Mapping[str, Any]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {
            "count": 0,
            "min": None,
            "q25": None,
            "median": None,
            "q75": None,
            "max": None,
        }
    quantiles = np.quantile(finite, [0.0, 0.25, 0.5, 0.75, 1.0])
    return dict(zip(("min", "q25", "median", "q75", "max"), map(float, quantiles))) | {
        "count": int(len(finite))
    }


def stationarity_diagnostics(
    residuals: np.ndarray,
    *,
    blocks: Sequence[Any],
    thresholds: Mapping[str, float],
    severe_fraction: float,
) -> Mapping[str, Any]:
    """Evaluate frozen diagnostics across trial sequences for every response feature."""
    values = np.asarray(residuals, dtype=float)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise RevisionConfigError(
            "Stationarity residuals must be a finite row-channel-time cube."
        )
    metric_parts: dict[str, list[np.ndarray]] = {
        "absolute_end_to_end_linear_drift_residual_sd": [],
        "absolute_half_mean_difference_residual_sd": [],
        "half_variance_ratio_either_direction": [],
        "wrap_jump_over_median_ordinary_adjacent_absolute_jump": [],
        "absolute_lag1_autocorrelation": [],
    }
    for block in blocks:
        indices = np.asarray(block.chronological_indices, dtype=int)
        if len(indices) < 4:
            continue
        sequence = values[indices].reshape(len(indices), -1)
        sd = np.std(sequence, axis=0, ddof=0)
        usable = sd > 0
        x = np.arange(len(indices), dtype=float)
        centered_x = x - x.mean()
        slope = centered_x @ sequence / float(centered_x @ centered_x)
        drift = np.full(sequence.shape[1], np.nan)
        drift[usable] = np.abs(slope[usable] * (len(indices) - 1) / sd[usable])
        split = len(indices) // 2
        first, second = sequence[:split], sequence[split:]
        half_mean = np.full(sequence.shape[1], np.nan)
        half_mean[usable] = np.abs(
            (first.mean(axis=0)[usable] - second.mean(axis=0)[usable]) / sd[usable]
        )
        first_var = np.var(first, axis=0, ddof=0)
        second_var = np.var(second, axis=0, ddof=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.maximum(first_var / second_var, second_var / first_var)
        ratio[(first_var == 0) & (second_var == 0)] = 1.0
        ordinary = np.abs(np.diff(sequence, axis=0))
        median_jump = np.median(ordinary, axis=0)
        wrap = np.abs(sequence[-1] - sequence[0])
        wrap_ratio = np.divide(
            wrap,
            median_jump,
            out=np.where(wrap > 0, np.inf, 0.0),
            where=median_jump > 0,
        )
        first_lag = sequence[:-1]
        second_lag = sequence[1:]
        first_centered = first_lag - first_lag.mean(axis=0)
        second_centered = second_lag - second_lag.mean(axis=0)
        denominator = np.sqrt(
            np.sum(first_centered**2, axis=0) * np.sum(second_centered**2, axis=0)
        )
        autocorrelation = np.divide(
            np.sum(first_centered * second_centered, axis=0),
            denominator,
            out=np.full(sequence.shape[1], np.nan),
            where=denominator > 0,
        )
        metric_parts["absolute_end_to_end_linear_drift_residual_sd"].append(drift)
        metric_parts["absolute_half_mean_difference_residual_sd"].append(half_mean)
        metric_parts["half_variance_ratio_either_direction"].append(ratio)
        metric_parts["wrap_jump_over_median_ordinary_adjacent_absolute_jump"].append(
            wrap_ratio
        )
        metric_parts["absolute_lag1_autocorrelation"].append(np.abs(autocorrelation))

    assembled = {
        name: np.concatenate(parts) if parts else np.asarray([], dtype=float)
        for name, parts in metric_parts.items()
    }
    threshold_by_metric = {
        "absolute_end_to_end_linear_drift_residual_sd": float(
            thresholds["absolute_end_to_end_linear_drift_residual_sd"]
        ),
        "absolute_half_mean_difference_residual_sd": float(
            thresholds["absolute_half_mean_difference_residual_sd"]
        ),
        "half_variance_ratio_either_direction": float(
            thresholds["half_variance_ratio_either_direction"]
        ),
        "wrap_jump_over_median_ordinary_adjacent_absolute_jump": float(
            thresholds["wrap_jump_over_median_ordinary_adjacent_absolute_jump"]
        ),
        "absolute_lag1_autocorrelation": float(
            thresholds["absolute_lag1_autocorrelation_report_only"]
        ),
    }
    summaries: dict[str, Any] = {}
    severe_metrics: list[str] = []
    first_four = set(list(threshold_by_metric)[:4])
    for name, metric_values in assembled.items():
        evaluable = metric_values[~np.isnan(metric_values)]
        finite = metric_values[np.isfinite(metric_values)]
        threshold = threshold_by_metric[name]
        fraction = float(np.mean(evaluable > threshold)) if len(evaluable) else None
        summaries[name] = {
            "threshold": threshold,
            "distribution": _distribution(finite),
            "fraction_exceeding": fraction,
            "positive_infinity_count": int(np.sum(np.isposinf(metric_values))),
            "unevaluable_count": int(np.sum(np.isnan(metric_values))),
        }
        if name in first_four and fraction is not None and fraction > severe_fraction:
            severe_metrics.append(name)
    return {
        "sequence_definition": "participant_by_run_trials_for_each_channel_by_time_feature",
        "evaluable_block_count": int(
            sum(len(block.chronological_indices) >= 4 for block in blocks)
        ),
        "severe_warning_fraction": float(severe_fraction),
        "severe_warning": bool(severe_metrics),
        "severe_metrics": severe_metrics,
        "metrics": summaries,
        "diagnostic_only": True,
    }


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = atomic_temporary_path(path, marker="tmp")
    if temporary.exists():
        raise RevisionConfigError(f"Checkpoint temporary path exists: {temporary}")
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_resumable_null_batches(
    *,
    schedule: PermutationSchedule,
    statistic_for_row_map: Callable[[np.ndarray], np.ndarray],
    tfce_for_statistic: Callable[[np.ndarray], SignedTfceMaps],
    checkpoint_path: Path,
    batch_size: int,
    resume: bool,
    before_checkpoint: Callable[[int], None] | None = None,
    batch_evaluator: Callable[[int, np.ndarray], np.ndarray] | None = None,
    target_permutations: int | None = None,
    checkpoint_metadata: Mapping[str, Any] | None = None,
    allow_completed_prefix_report: bool = False,
) -> np.ndarray:
    """Accumulate null maxima in index order and atomically checkpoint each batch.

    ``batch_evaluator`` is an execution-only hook for deterministic concurrent
    evaluation. It receives the first permutation index and the corresponding
    contiguous row-map batch, and must return one ordered maximum per row map.
    The parent remains the sole checkpoint writer.
    """
    if batch_size < 1:
        raise RevisionConfigError("Permutation batch size must be positive.")
    target = (
        schedule.n_permutations
        if target_permutations is None
        else int(target_permutations)
    )
    if target < 1 or target > schedule.n_permutations:
        raise RevisionConfigError("Execution target is outside the schedule capacity.")
    maxima = np.full(schedule.n_permutations, np.nan, dtype=float)
    metadata_json = (
        json.dumps(checkpoint_metadata, separators=(",", ":"), sort_keys=True)
        if checkpoint_metadata is not None
        else None
    )
    metadata_sha256 = (
        hashlib.sha256(metadata_json.encode("utf-8")).hexdigest()
        if metadata_json is not None
        else None
    )
    start = 0
    if checkpoint_path.exists():
        if not resume:
            raise RevisionConfigError(
                "Checkpoint exists; pass --resume to continue it."
            )
        with np.load(checkpoint_path, allow_pickle=False) as stored:
            stored_hash = str(stored["schedule_sha256"].item())
            completed = int(stored["completed_permutations"].item())
            restored = np.asarray(stored["null_maxima"], dtype=float)
            stored_metadata_sha256 = (
                str(stored["checkpoint_metadata_sha256"].item())
                if "checkpoint_metadata_sha256" in stored
                else None
            )
        if stored_hash != schedule.schedule_sha256 or restored.shape != maxima.shape:
            raise RevisionConfigError(
                "Checkpoint schedule identity or dimensions changed."
            )
        if completed < 0 or completed > schedule.n_permutations:
            raise RevisionConfigError("Checkpoint completion count is invalid.")
        if completed > target and not allow_completed_prefix_report:
            raise RevisionConfigError(
                "Execution target cannot regress below checkpoint completion."
            )
        if stored_metadata_sha256 != metadata_sha256:
            raise RevisionConfigError(
                "Checkpoint scientific, input, variant, or backend identity changed."
            )
        if (
            not np.isfinite(restored[:completed]).all()
            or np.isfinite(restored[completed:]).any()
        ):
            raise RevisionConfigError("Checkpoint completion mask is inconsistent.")
        maxima = restored
        start = completed
    for batch_start in range(start, target, batch_size):
        batch_end = min(target, batch_start + batch_size)
        if batch_evaluator is None:
            for permutation_index in range(batch_start, batch_end):
                statistic = statistic_for_row_map(schedule.row_maps[permutation_index])
                maxima[permutation_index] = null_maximum(tfce_for_statistic(statistic))
        else:
            evaluated = np.asarray(
                batch_evaluator(batch_start, schedule.row_maps[batch_start:batch_end]),
                dtype=float,
            )
            if evaluated.shape != (batch_end - batch_start,):
                raise RevisionConfigError(
                    "Parallel batch evaluator returned the wrong number of maxima."
                )
            if not np.isfinite(evaluated).all():
                raise RevisionConfigError(
                    "Parallel batch evaluator returned non-finite maxima."
                )
            maxima[batch_start:batch_end] = evaluated
        if before_checkpoint is not None:
            before_checkpoint(batch_end)
        checkpoint_arrays: dict[str, np.ndarray] = {
            "schedule_sha256": np.asarray(schedule.schedule_sha256),
            "completed_permutations": np.asarray(batch_end, dtype=np.int64),
            "null_maxima": maxima,
        }
        if metadata_json is not None and metadata_sha256 is not None:
            checkpoint_arrays["checkpoint_metadata_json"] = np.asarray(metadata_json)
            checkpoint_arrays["checkpoint_metadata_sha256"] = np.asarray(
                metadata_sha256
            )
        atomic_save_npz(checkpoint_path, **checkpoint_arrays)
    if not np.isfinite(maxima[:target]).all():
        raise RevisionConfigError(
            "Completed null checkpoint contains non-finite maxima."
        )
    if not allow_completed_prefix_report and np.isfinite(maxima[target:]).any():
        raise RevisionConfigError(
            "Checkpoint contains maxima beyond the execution target."
        )
    return maxima[:target]


def gate_outcome(minimum_corrected_p: float) -> str:
    if minimum_corrected_p <= 0.05:
        return "provisional_pass"
    if minimum_corrected_p <= 0.10:
        return "inconclusive_boundary_zone"
    return "provisional_failure"


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_bytes(path, _json_bytes(payload))
