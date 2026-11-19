"""Protected result-independent epoch extraction for the Cerebral Cortex revision."""

from __future__ import annotations

import gc
import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import signal

from rate.eeg.io import read_raw_eeg
from rate.revision.config import RevisionConfig, RevisionConfigError
from rate.revision.metadata import (
    CANONICAL_COLUMNS,
    canonical_table_hash,
    event_id_set_hash,
    ordered_id_hash,
)
from rate.util import read_parquet_dataframe, write_parquet_dataframe

EXPECTED_ORDERED_EVENT_IDS_SHA256 = (
    "7b9693f70d9461cc5ab129e5a929835a2e4e3571abdd7b2e68ae6d64829fbdd6"
)
EXPECTED_EVENT_ID_SET_SHA256 = (
    "43ead6bcc47a342e6ad71d4a12b04d1c7050c0c82ed601dda223260c197c7ce2"
)
EXPECTED_CANONICAL_TABLE_SHA256 = (
    "ebf775528aa57a5450f4faf0da0f0570c8d04a9a93804e62989650cef99f3478"
)
EXPECTED_OBSERVATIONS = 4747
EXPECTED_PARTICIPANTS = 30
EXPECTED_DYADS = 15
LEGACY_MAX_ABSOLUTE_TOLERANCE_V = 1e-9
LEGACY_RMS_TOLERANCE_V = 1e-10
VARIANT_ORDER = (
    "primary_no_epoch_correction",
    "sensitivity_early_baseline",
    "sensitivity_preonset_detrend",
    "legacy_whole_epoch_correction",
)


@dataclass(frozen=True)
class EpochTimeGeometry:
    sfreq_hz: float
    tmin_s: float
    tmax_s: float
    times_s: np.ndarray
    confirmatory_mask: np.ndarray
    detrend_fit_mask: np.ndarray
    early_baseline_mask: np.ndarray


@dataclass(frozen=True)
class SourceInventory:
    table: pd.DataFrame
    source_paths: tuple[Path, ...]
    participants: tuple[str, ...]


def channel_order_hash(channel_names: Sequence[str]) -> str:
    return hashlib.sha256(
        "\n".join(str(value) for value in channel_names).encode()
    ).hexdigest()


def numeric_array_hash(array: np.ndarray) -> str:
    values = np.ascontiguousarray(np.asarray(array, dtype="<f8"))
    payload = json.dumps(list(values.shape), separators=(",", ":")).encode() + b"\0"
    return hashlib.sha256(payload + values.tobytes()).hexdigest()


def epoch_index_hash(table: pd.DataFrame) -> str:
    """Hash the ordered epoch-index values with deterministic serialization."""
    buffer = io.StringIO()
    table.to_csv(buffer, index=False, lineterminator="\n", na_rep="<NA>")
    return hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()


def epoch_index_scientific_hash(table: pd.DataFrame) -> str:
    """Hash epoch-index content while excluding the relocatable file path."""
    if "epoch_file" not in table.columns:
        raise RevisionConfigError("Ordered epoch index lacks epoch_file.")
    return epoch_index_hash(table.drop(columns=["epoch_file"]))


def update_ordered_data_hash(
    digest: Any, event_ids: Sequence[str], data: np.ndarray
) -> None:
    values = np.ascontiguousarray(np.asarray(data, dtype="<f8"))
    digest.update("\n".join(str(value) for value in event_ids).encode())
    digest.update(b"\0")
    digest.update(json.dumps(list(values.shape), separators=(",", ":")).encode())
    digest.update(b"\0")
    digest.update(values.tobytes())


def load_and_validate_canonical_metadata(path: Path) -> pd.DataFrame:
    """Load the frozen Step 3 table and bind extraction to all recorded hashes."""
    table = read_parquet_dataframe(path)
    if tuple(table.columns) != CANONICAL_COLUMNS:
        raise RevisionConfigError("Canonical epoch input columns differ from Step 3.")
    event_ids = table["event_id"].astype(str).tolist()
    checks = {
        "ordered event-ID": (
            ordered_id_hash(event_ids),
            EXPECTED_ORDERED_EVENT_IDS_SHA256,
        ),
        "event-ID set": (event_id_set_hash(event_ids), EXPECTED_EVENT_ID_SET_SHA256),
        "canonical table": (
            canonical_table_hash(table),
            EXPECTED_CANONICAL_TABLE_SHA256,
        ),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            raise RevisionConfigError(
                f"Step 3 {label} hash mismatch: actual={actual}, expected={expected}."
            )
    if len(table) != EXPECTED_OBSERVATIONS:
        raise RevisionConfigError(
            f"Canonical epoch input has {len(table)} rows, expected 4747."
        )
    if table["self_participant_id"].nunique() != EXPECTED_PARTICIPANTS:
        raise RevisionConfigError(
            "Canonical epoch input does not contain 30 participants."
        )
    if table["dyad_id"].nunique() != EXPECTED_DYADS:
        raise RevisionConfigError("Canonical epoch input does not contain 15 dyads.")
    if not table["event_id"].is_unique:
        raise RevisionConfigError("Canonical epoch input contains duplicate event IDs.")
    return table.reset_index(drop=True)


def resolve_source_inventory(
    canonical: pd.DataFrame, dataset_index: pd.DataFrame
) -> SourceInventory:
    """Resolve exactly one saved continuous file for every canonical run context."""
    required = {"dyad_id", "subject_id", "task", "run", "eeg_path", "status"}
    missing = sorted(required.difference(dataset_index.columns))
    if missing:
        raise RevisionConfigError(f"Dataset index lacks epoch source fields: {missing}")
    index = dataset_index.copy()
    index["run"] = pd.to_numeric(index["run"], errors="raise").astype(int)
    contexts = canonical[
        ["dyad_id", "self_participant_id", "task", "run"]
    ].drop_duplicates()
    contexts = contexts.rename(columns={"self_participant_id": "subject_id"})
    contexts["run"] = pd.to_numeric(contexts["run"], errors="raise").astype(int)
    counts = (
        canonical.groupby(["dyad_id", "self_participant_id", "task", "run"], sort=False)
        .size()
        .rename("canonical_epoch_count")
        .reset_index()
        .rename(columns={"self_participant_id": "subject_id"})
    )
    contexts = contexts.merge(
        counts,
        on=["dyad_id", "subject_id", "task", "run"],
        how="left",
        validate="one_to_one",
    )
    try:
        merged = contexts.merge(
            index,
            on=["dyad_id", "subject_id", "task", "run"],
            how="left",
            validate="one_to_one",
            suffixes=("", "_index"),
        )
    except pd.errors.MergeError as exc:
        raise RevisionConfigError(
            "Canonical run contexts do not map one-to-one to the dataset index."
        ) from exc
    missing_rows = merged["eeg_path"].isna()
    if missing_rows.any():
        first = merged.loc[missing_rows].iloc[0]
        raise RevisionConfigError(
            "Missing source continuous mapping for "
            f"{first['subject_id']} task={first['task']} run={first['run']}."
        )
    invalid_status = merged["status"].astype(str).str.casefold() != "ok"
    if invalid_status.any():
        first = merged.loc[invalid_status].iloc[0]
        raise RevisionConfigError(
            f"Canonical source row is not runnable: {first['subject_id']} run={first['run']} "
            f"status={first['status']!r}."
        )
    merged["eeg_path"] = merged["eeg_path"].map(
        lambda value: str(Path(str(value)).resolve())
    )
    missing_files = [value for value in merged["eeg_path"] if not Path(value).is_file()]
    if missing_files:
        raise RevisionConfigError(f"Missing source continuous file: {missing_files[0]}")
    participants = tuple(canonical["self_participant_id"].drop_duplicates().astype(str))
    paths = tuple(Path(value) for value in merged["eeg_path"])
    return SourceInventory(
        table=merged[
            [
                "dyad_id",
                "subject_id",
                "task",
                "run",
                "canonical_epoch_count",
                "eeg_path",
            ]
        ].reset_index(drop=True),
        source_paths=paths,
        participants=participants,
    )


def build_time_geometry(config: RevisionConfig) -> EpochTimeGeometry:
    revision = config.revision
    sfreq = float(revision["paths"]["continuous_input_sampling_hz"])
    extraction = revision["eeg_time"]["extraction_window_s"]
    tmin = float(extraction["start"])
    tmax = float(extraction["end"])
    samples_minus_one = (tmax - tmin) * sfreq
    if not np.isclose(samples_minus_one, round(samples_minus_one), atol=1e-12):
        raise RevisionConfigError(
            "Frozen epoch limits do not align to the sampling grid."
        )
    times = tmin + np.arange(int(round(samples_minus_one)) + 1) / sfreq
    confirmatory = (times >= -2.0) & (times < 0.0)
    detrend_fit = (times >= -2.0) & (times < 0.0)
    baseline_settings = revision["epoch_variants"]["variants"][
        "sensitivity_early_baseline"
    ]["baseline"]
    early = (times >= float(baseline_settings["start_s"])) & (
        times <= float(baseline_settings["end_s"])
    )
    if confirmatory.sum() != 128 or np.any(times[confirmatory] >= 0.0):
        raise RevisionConfigError(
            "Confirmatory time mask is not exactly 128 negative samples."
        )
    zero = np.flatnonzero(times == 0.0)
    if len(zero) != 1 or confirmatory[zero[0]] or detrend_fit[zero[0]]:
        raise RevisionConfigError(
            "The t=0 sample entered a protected negative-time mask."
        )
    return EpochTimeGeometry(
        sfreq_hz=sfreq,
        tmin_s=tmin,
        tmax_s=tmax,
        times_s=times,
        confirmatory_mask=confirmatory,
        detrend_fit_mask=detrend_fit,
        early_baseline_mask=early,
    )


def _subtract_preonset_linear_fit(
    data: np.ndarray, times: np.ndarray, fit_mask: np.ndarray
) -> np.ndarray:
    fit_times = times[fit_mask]
    design = np.column_stack([np.ones(len(fit_times)), fit_times])
    flattened = data[..., fit_mask].reshape(-1, len(fit_times)).T
    coefficients, _, _, _ = np.linalg.lstsq(design, flattened, rcond=None)
    fitted = (np.column_stack([np.ones(len(times)), times]) @ coefficients).T.reshape(
        data.shape
    )
    return data - fitted


def apply_epoch_variant(
    data: np.ndarray,
    geometry: EpochTimeGeometry,
    variant: str,
) -> np.ndarray:
    """Apply only one frozen epoch-level transformation."""
    if variant not in VARIANT_ORDER:
        raise RevisionConfigError(f"Unknown frozen epoch variant: {variant}")
    values = np.asarray(data, dtype=float)
    if values.ndim != 3 or values.shape[-1] != len(geometry.times_s):
        raise RevisionConfigError(
            "Epoch data shape does not match frozen time geometry."
        )
    if variant == "primary_no_epoch_correction":
        return values.copy()
    if variant == "sensitivity_early_baseline":
        baseline = values[..., geometry.early_baseline_mask].mean(
            axis=-1, keepdims=True
        )
        return values - baseline
    if variant == "sensitivity_preonset_detrend":
        return _subtract_preonset_linear_fit(
            values, geometry.times_s, geometry.detrend_fit_mask
        )
    detrended = signal.detrend(values, axis=-1, type="linear")
    return detrended - detrended.mean(axis=-1, keepdims=True)


def _line_fit_metrics(
    data: np.ndarray, times: np.ndarray, mask: np.ndarray
) -> tuple[float, float]:
    values = data[..., mask]
    x = times[mask]
    centered_x = x - x.mean()
    slope = np.sum(values * centered_x, axis=-1) / np.sum(centered_x**2)
    intercept = values.mean(axis=-1) - slope * x.mean()
    return float(np.max(np.abs(intercept))), float(np.max(np.abs(slope)))


def future_information_diagnostic(geometry: EpochTimeGeometry) -> dict[str, Any]:
    """Show which transformations can propagate post-onset changes backward."""
    base = np.zeros((2, 2, len(geometry.times_s)), dtype=float)
    base[..., geometry.confirmatory_mask] = np.linspace(
        -1.0, 1.0, int(geometry.confirmatory_mask.sum())
    )
    changed = base.copy()
    changed[..., geometry.times_s >= 0.0] = 100.0 * np.linspace(
        0.0, 1.0, int((geometry.times_s >= 0.0).sum())
    )
    differences: dict[str, float] = {}
    for variant in VARIANT_ORDER:
        left = apply_epoch_variant(base, geometry, variant)
        right = apply_epoch_variant(changed, geometry, variant)
        differences[variant] = float(
            np.max(
                np.abs(
                    left[..., geometry.confirmatory_mask]
                    - right[..., geometry.confirmatory_mask]
                )
            )
        )
    if any(differences[name] != 0.0 for name in VARIANT_ORDER[:3]):
        raise RevisionConfigError(
            "A revised epoch transformation used future information."
        )
    if differences["legacy_whole_epoch_correction"] <= 0.0:
        raise RevisionConfigError(
            "Legacy diagnostic did not demonstrate future-information dependence."
        )
    return {
        "synthetic_preonset_max_absolute_difference": differences,
        "expected_interpretation": (
            "Only the legacy whole-epoch operation changes pre-onset values when "
            "otherwise identical post-onset samples are perturbed."
        ),
    }


def _subject_source_data(
    subject_metadata: pd.DataFrame,
    inventory: SourceInventory,
    geometry: EpochTimeGeometry,
    expected_channels: Sequence[str] | None,
) -> tuple[np.ndarray, pd.DataFrame, Any, list[dict[str, Any]], list[str]]:
    data_chunks: list[np.ndarray] = []
    metadata_chunks: list[pd.DataFrame] = []
    source_rows: list[dict[str, Any]] = []
    first_info = None
    channel_names = list(expected_channels) if expected_channels is not None else []
    inventory_lookup = inventory.table.set_index(
        ["dyad_id", "subject_id", "task", "run"]
    )
    for key, event_rows in subject_metadata.groupby(
        ["dyad_id", "self_participant_id", "task", "run"], sort=False
    ):
        dyad, subject, task, run = key
        lookup_key = (str(dyad), str(subject), str(task), int(run))
        try:
            source = inventory_lookup.loc[lookup_key]
        except KeyError as exc:
            raise RevisionConfigError(
                f"Missing source inventory row for {lookup_key}."
            ) from exc
        raw_path = Path(str(source["eeg_path"]))
        raw = read_raw_eeg(raw_path, preload=True, verbose="ERROR")
        try:
            sfreq = float(raw.info["sfreq"])
            if sfreq != geometry.sfreq_hz:
                raise RevisionConfigError(
                    f"Sampling-frequency mismatch in {raw_path}: {sfreq} != {geometry.sfreq_hz}."
                )
            if channel_names and raw.ch_names != channel_names:
                raise RevisionConfigError(f"Channel order differs in {raw_path}.")
            if not channel_names:
                channel_names = list(raw.ch_names)
            if list(raw.info["bads"]):
                raise RevisionConfigError(
                    f"Unexpected residual bad-channel state in {raw_path}: {raw.info['bads']}"
                )
            bad_annotations = [
                str(value)
                for value in raw.annotations.description
                if str(value).casefold().startswith("bad")
            ]
            if bad_annotations:
                raise RevisionConfigError(
                    f"BAD annotations would introduce rejection ambiguity in {raw_path}."
                )
            if first_info is None:
                first_info = raw.info.copy()
            event_samples = raw.first_samp + np.rint(
                event_rows["self_onset_s"].to_numpy(float) * sfreq
            ).astype(int)
            start_offset = int(round(geometry.tmin_s * sfreq))
            end_offset = int(round(geometry.tmax_s * sfreq))
            starts = event_samples + start_offset
            ends = event_samples + end_offset
            in_bounds = (starts >= raw.first_samp) & (ends <= raw.last_samp)
            if not in_bounds.all():
                first_bad = event_rows.loc[~in_bounds, "event_id"].iloc[0]
                raise RevisionConfigError(
                    f"Canonical event {first_bad} is outside recording bounds in {raw_path}."
                )
            run_data = np.stack(
                [
                    raw.get_data(
                        start=int(start - raw.first_samp),
                        stop=int(end - raw.first_samp + 1),
                    )
                    for start, end in zip(starts, ends, strict=True)
                ]
            )
            if run_data.shape[2] != len(geometry.times_s):
                raise RevisionConfigError(f"Epoch sample count differs in {raw_path}.")
            run_metadata = event_rows.copy()
            run_metadata["source_event_sample"] = event_samples
            data_chunks.append(run_data)
            metadata_chunks.append(run_metadata)
            source_rows.append(
                {
                    "dyad_id": str(dyad),
                    "subject_id": str(subject),
                    "task": str(task),
                    "run": int(run),
                    "source_continuous_path": str(raw_path),
                    "canonical_epoch_count": int(len(event_rows)),
                    "sfreq_hz": sfreq,
                    "first_samp": int(raw.first_samp),
                    "last_samp": int(raw.last_samp),
                    "n_times": int(raw.n_times),
                    "n_channels": int(len(raw.ch_names)),
                    "channel_order_sha256": channel_order_hash(raw.ch_names),
                    "bad_channels": list(raw.info["bads"]),
                    "annotation_count": int(len(raw.annotations)),
                    "bad_annotation_count": int(len(bad_annotations)),
                    "event_to_sample": "raw.first_samp + rint(self_onset_s * sfreq)",
                    "out_of_bounds_count": 0,
                    "resampled_during_epoching": False,
                    "rejected_during_epoching": False,
                }
            )
        finally:
            del raw
            gc.collect()
    if first_info is None:
        raise RevisionConfigError(
            "No source recordings were extracted for a participant."
        )
    data = np.concatenate(data_chunks, axis=0)
    metadata = pd.concat(metadata_chunks, ignore_index=True)
    if (
        metadata["event_id"].astype(str).tolist()
        != subject_metadata["event_id"].astype(str).tolist()
    ):
        raise RevisionConfigError(
            "Subject event order changed during source extraction."
        )
    return data, metadata, first_info, source_rows, channel_names


def _make_epochs(
    data: np.ndarray,
    metadata: pd.DataFrame,
    info: Any,
    geometry: EpochTimeGeometry,
    variant: str,
):
    import mne

    event_samples = np.arange(len(metadata), dtype=int) * (len(geometry.times_s) + 1)
    events = np.column_stack(
        [
            event_samples,
            np.zeros(len(metadata), dtype=int),
            np.ones(len(metadata), dtype=int),
        ]
    )
    epochs = mne.EpochsArray(
        data,
        info,
        events=events,
        event_id={"self_onset": 1},
        tmin=geometry.tmin_s,
        baseline=None,
        metadata=metadata,
        verbose="ERROR",
    )
    if variant == "sensitivity_early_baseline":
        epochs.baseline = (-2.0, -1.5)
    elif variant == "legacy_whole_epoch_correction":
        epochs.baseline = (-2.0, 0.5)
    return epochs


def _safe_save_epochs(epochs: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = (
        destination.parent / f".{destination.stem}.building-{os.getpid()}-epo.fif"
    )
    if destination.exists() or temporary.exists():
        raise RevisionConfigError(f"Refusing to overwrite epoch output: {destination}")
    try:
        epochs.save(temporary, overwrite=False, fmt="double", verbose="ERROR")
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _safe_write_json(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.building-{os.getpid()}"
    if destination.exists() or temporary.exists():
        raise RevisionConfigError(f"Refusing to overwrite epoch output: {destination}")
    try:
        temporary.write_text(
            json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _safe_write_parquet(table: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.building-{os.getpid()}"
    if destination.exists() or temporary.exists():
        raise RevisionConfigError(f"Refusing to overwrite epoch output: {destination}")
    try:
        write_parquet_dataframe(table, temporary)
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _compare_legacy(
    generated: np.ndarray,
    event_ids: Sequence[str],
    channel_names: Sequence[str],
    legacy_path: Path,
) -> tuple[float, float, int]:
    from rate.epochs.io import read_epochs

    existing = read_epochs(legacy_path, preload=True)
    if existing.metadata is None or "event_id" not in existing.metadata:
        raise RevisionConfigError(f"Legacy epochs lack event IDs: {legacy_path}")
    if existing.ch_names != list(channel_names):
        raise RevisionConfigError(f"Legacy channel order differs: {legacy_path}")
    stored_ids = existing.metadata["event_id"].astype(str).tolist()
    if len(stored_ids) != len(set(stored_ids)):
        raise RevisionConfigError(
            f"Legacy epochs contain duplicate event IDs: {legacy_path}"
        )
    lookup = {event_id: index for index, event_id in enumerate(stored_ids)}
    missing = [event_id for event_id in event_ids if event_id not in lookup]
    if missing:
        raise RevisionConfigError(f"Legacy epochs lack canonical event {missing[0]}.")
    indices = [lookup[event_id] for event_id in event_ids]
    legacy_data = existing.get_data(copy=True)[indices]
    difference = generated - legacy_data
    maximum = float(np.max(np.abs(difference)))
    rms = float(np.sqrt(np.mean(difference**2)))
    del existing, legacy_data, difference
    gc.collect()
    return maximum, rms, int(generated.size)


def variant_output_names(participants: Sequence[str]) -> tuple[str, ...]:
    return (
        *(f"epochs-{subject}-epo.fif" for subject in participants),
        "ordered_epoch_index.parquet",
        "source_continuous_inventory.json",
        "transformation_validation.json",
    )


def extract_epoch_variant(
    *,
    canonical: pd.DataFrame,
    inventory: SourceInventory,
    config: RevisionConfig,
    variant: str,
    output_paths: Mapping[str, Path],
    source_identities: Mapping[str, Mapping[str, Any]],
    legacy_epochs_root: Path | None = None,
) -> Mapping[str, Any]:
    """Extract, transform, serialize, reload, and validate one complete variant."""
    if variant not in VARIANT_ORDER:
        raise RevisionConfigError(f"Unknown frozen epoch variant: {variant}")
    expected_names = set(variant_output_names(inventory.participants))
    if set(output_paths) != expected_names:
        raise RevisionConfigError(
            "Protected epoch output plan is incomplete or unexpected."
        )
    geometry = build_time_geometry(config)
    transformed_digest = hashlib.sha256()
    reloaded_digest = hashlib.sha256()
    source_digest = hashlib.sha256()
    expected_channels: list[str] | None = None
    created: list[Path] = []
    index_rows: list[pd.DataFrame] = []
    reloaded_metadata: list[pd.DataFrame] = []
    source_rows: list[dict[str, Any]] = []
    participant_counts: dict[str, int] = {}
    maximum_primary_difference = 0.0
    maximum_baseline_mean = 0.0
    maximum_fit_intercept = 0.0
    maximum_fit_slope = 0.0
    legacy_maximum = 0.0
    legacy_sum_squares = 0.0
    legacy_value_count = 0
    try:
        for subject_index, subject in enumerate(inventory.participants):
            subject_metadata = canonical[
                canonical["self_participant_id"].astype(str) == subject
            ].copy()
            source_data, metadata, info, run_rows, channel_names = _subject_source_data(
                subject_metadata,
                inventory,
                geometry,
                expected_channels,
            )
            if expected_channels is None:
                expected_channels = list(channel_names)
            event_ids = metadata["event_id"].astype(str).tolist()
            update_ordered_data_hash(source_digest, event_ids, source_data)
            transformed = apply_epoch_variant(source_data, geometry, variant)
            if variant == "primary_no_epoch_correction":
                maximum_primary_difference = max(
                    maximum_primary_difference,
                    float(np.max(np.abs(transformed - source_data))),
                )
            elif variant == "sensitivity_early_baseline":
                maximum_baseline_mean = max(
                    maximum_baseline_mean,
                    float(
                        np.max(
                            np.abs(
                                transformed[..., geometry.early_baseline_mask].mean(
                                    axis=-1
                                )
                            )
                        )
                    ),
                )
            elif variant == "sensitivity_preonset_detrend":
                intercept, slope = _line_fit_metrics(
                    transformed, geometry.times_s, geometry.detrend_fit_mask
                )
                maximum_fit_intercept = max(maximum_fit_intercept, intercept)
                maximum_fit_slope = max(maximum_fit_slope, slope)
            else:
                intercept, slope = _line_fit_metrics(
                    transformed,
                    geometry.times_s,
                    np.ones(len(geometry.times_s), dtype=bool),
                )
                maximum_fit_intercept = max(maximum_fit_intercept, intercept)
                maximum_fit_slope = max(maximum_fit_slope, slope)
                if legacy_epochs_root is None:
                    raise RevisionConfigError(
                        "Legacy comparison root was not supplied."
                    )
                legacy_path = legacy_epochs_root / subject / "epochs-self_ipu_onset.fif"
                if not legacy_path.is_file():
                    raise RevisionConfigError(
                        f"Legacy epoch file is missing: {legacy_path}"
                    )
                maximum, rms, value_count = _compare_legacy(
                    transformed, event_ids, channel_names, legacy_path
                )
                legacy_maximum = max(legacy_maximum, maximum)
                legacy_sum_squares += (rms**2) * value_count
                legacy_value_count += value_count

            update_ordered_data_hash(transformed_digest, event_ids, transformed)
            embedded_metadata = metadata[
                [
                    "event_id",
                    "self_participant_id",
                    "dyad_id",
                    "task",
                    "run",
                    "source_event_sample",
                ]
            ].copy()
            epochs = _make_epochs(
                transformed, embedded_metadata, info, geometry, variant
            )
            logical_name = f"epochs-{subject}-epo.fif"
            destination = output_paths[logical_name]
            _safe_save_epochs(epochs, destination)
            created.append(destination)

            from rate.epochs.io import read_epochs

            reloaded = read_epochs(destination, preload=True)
            if reloaded.metadata is None:
                raise RevisionConfigError(
                    f"Reloaded epochs lack metadata: {destination}"
                )
            reload_ids = reloaded.metadata["event_id"].astype(str).tolist()
            if reload_ids != event_ids:
                raise RevisionConfigError(
                    f"Event order changed after serialization: {destination}"
                )
            if reloaded.ch_names != list(channel_names):
                raise RevisionConfigError(
                    f"Channel order changed after serialization: {destination}"
                )
            if not np.array_equal(reloaded.times, geometry.times_s):
                raise RevisionConfigError(
                    f"Time vector changed after serialization: {destination}"
                )
            reload_data = reloaded.get_data(copy=True)
            if not np.array_equal(reload_data, transformed):
                raise RevisionConfigError(
                    f"Epoch values changed after double-precision reload: {destination}"
                )
            update_ordered_data_hash(reloaded_digest, reload_ids, reload_data)
            reloaded_metadata.append(reloaded.metadata.copy())
            participant_counts[subject] = int(len(reloaded))
            subject_index_frame = pd.DataFrame(
                {
                    "global_epoch_index": subject_metadata.index.to_numpy(int),
                    "subject_epoch_index": np.arange(len(metadata), dtype=int),
                    "event_id": event_ids,
                    "self_participant_id": subject,
                    "variant": variant,
                    "source_event_sample": metadata["source_event_sample"].to_numpy(
                        int
                    ),
                    "epoch_file": str(destination),
                }
            )
            index_rows.append(subject_index_frame)
            for row in run_rows:
                identity = source_identities.get(
                    str(Path(row["source_continuous_path"]).resolve())
                )
                if identity is None:
                    raise RevisionConfigError(
                        f"Source identity missing for {row['source_continuous_path']}."
                    )
                row["input_identity"] = dict(identity)
                source_rows.append(row)
            del source_data, transformed, epochs, reloaded, reload_data
            gc.collect()

        epoch_index = pd.concat(index_rows, ignore_index=True)
        if (
            epoch_index["event_id"].astype(str).tolist()
            != canonical["event_id"].astype(str).tolist()
        ):
            raise RevisionConfigError(
                "Global event order changed during epoch serialization."
            )
        embedded_metadata_after = pd.concat(reloaded_metadata, ignore_index=True)
        embedded_ids = embedded_metadata_after["event_id"].astype(str).tolist()
        if embedded_ids != canonical["event_id"].astype(str).tolist():
            raise RevisionConfigError(
                "Embedded metadata event order changed after serialization."
            )
        if transformed_digest.hexdigest() != reloaded_digest.hexdigest():
            raise RevisionConfigError(
                "Ordered EEG data hash changed after serialization."
            )
        if sum(participant_counts.values()) != EXPECTED_OBSERVATIONS:
            raise RevisionConfigError(
                "Complete variant does not contain exactly 4,747 epochs."
            )
        if len(participant_counts) != EXPECTED_PARTICIPANTS:
            raise RevisionConfigError(
                "Complete variant does not contain 30 participants."
            )
        if legacy_value_count:
            legacy_rms = float(np.sqrt(legacy_sum_squares / legacy_value_count))
            if (
                legacy_maximum > LEGACY_MAX_ABSOLUTE_TOLERANCE_V
                or legacy_rms > LEGACY_RMS_TOLERANCE_V
            ):
                raise RevisionConfigError(
                    "Regenerated legacy output disagrees with the submitted path: "
                    f"max={legacy_maximum}, rms={legacy_rms}."
                )
        else:
            legacy_rms = None

        for row in source_rows:
            row["variant"] = variant
        source_inventory_payload = {
            "variant": variant,
            "source_recording_count": len(source_rows),
            "sources": source_rows,
        }
        summary = {
            "status": "ok",
            "reporting_level": "development",
            "variant": variant,
            "role": config.revision["epoch_variants"]["variants"][variant]["role"],
            "legacy_confirmatory": False,
            "counts": {
                "epochs": EXPECTED_OBSERVATIONS,
                "participants": EXPECTED_PARTICIPANTS,
                "dyads": EXPECTED_DYADS,
                "source_recordings": len(source_rows),
                "per_participant": participant_counts,
            },
            "geometry": {
                "sfreq_hz": geometry.sfreq_hz,
                "tmin_s": geometry.tmin_s,
                "tmax_s": geometry.tmax_s,
                "n_samples": len(geometry.times_s),
                "time_vector_sha256": numeric_array_hash(geometry.times_s),
                "confirmatory_mask_expression": "-2.0 <= t < 0.0",
                "confirmatory_negative_sample_count": int(
                    geometry.confirmatory_mask.sum()
                ),
                "detrend_fit_negative_sample_count": int(
                    geometry.detrend_fit_mask.sum()
                ),
                "t_zero_sample_count": int((geometry.times_s == 0.0).sum()),
                "t_zero_in_confirmatory_mask": False,
                "t_zero_in_detrend_fit_mask": False,
            },
            "channels": {
                "count": len(expected_channels or []),
                "ordered_names": list(expected_channels or []),
                "order_sha256": channel_order_hash(expected_channels or []),
            },
            "hashes": {
                "ordered_event_ids_before": EXPECTED_ORDERED_EVENT_IDS_SHA256,
                "ordered_event_ids_after": ordered_id_hash(
                    epoch_index["event_id"].astype(str).tolist()
                ),
                "event_id_set_before": EXPECTED_EVENT_ID_SET_SHA256,
                "event_id_set_after": event_id_set_hash(
                    epoch_index["event_id"].astype(str).tolist()
                ),
                "canonical_metadata_input": EXPECTED_CANONICAL_TABLE_SHA256,
                "ordered_source_slices_sha256": source_digest.hexdigest(),
                "ordered_transformed_data_sha256": transformed_digest.hexdigest(),
                "ordered_reloaded_data_sha256": reloaded_digest.hexdigest(),
            },
            "transformation_validation": {
                "primary_max_absolute_source_slice_difference": maximum_primary_difference,
                "early_baseline_max_absolute_mean": maximum_baseline_mean,
                "detrend_max_absolute_fitted_intercept": maximum_fit_intercept,
                "detrend_max_absolute_fitted_slope": maximum_fit_slope,
                "future_information_diagnostic": future_information_diagnostic(
                    geometry
                ),
            },
            "legacy_reproduction": {
                "comparison_available": bool(legacy_value_count),
                "maximum_absolute_disagreement_v": legacy_maximum
                if legacy_value_count
                else None,
                "rms_disagreement_v": legacy_rms,
                "maximum_tolerance_v": LEGACY_MAX_ABSOLUTE_TOLERANCE_V,
                "rms_tolerance_v": LEGACY_RMS_TOLERANCE_V,
                "operation_order": "linear detrend over full epoch, then full-epoch mean baseline subtraction",
                "confirmatory_role": False,
            },
            "operations": {
                "new_filtering": False,
                "new_ica": False,
                "new_interpolation": False,
                "new_rejection": False,
                "new_resampling": False,
                "bad_channel_changes": False,
                "annotation_rejection": False,
            },
            "anomalies": {
                "boundary": 0,
                "annotation": 0,
                "missing_source": 0,
                "channel": 0,
                "sampling_frequency": 0,
                "event_mapping": 0,
            },
        }
        epoch_index_before = epoch_index_hash(epoch_index)
        _safe_write_parquet(epoch_index, output_paths["ordered_epoch_index.parquet"])
        created.append(output_paths["ordered_epoch_index.parquet"])
        epoch_index_reloaded = read_parquet_dataframe(
            output_paths["ordered_epoch_index.parquet"]
        )
        try:
            pd.testing.assert_frame_equal(
                epoch_index_reloaded, epoch_index, check_dtype=False
            )
        except AssertionError as exc:
            raise RevisionConfigError(
                "Ordered epoch index changed during Parquet serialization."
            ) from exc
        epoch_index_after = epoch_index_hash(epoch_index_reloaded)
        if epoch_index_after != epoch_index_before:
            raise RevisionConfigError(
                "Ordered epoch-index hash changed after serialization."
            )
        summary["hashes"].update(
            {
                "ordered_epoch_index_before_serialization": epoch_index_before,
                "ordered_epoch_index_after_serialization": epoch_index_after,
                "embedded_metadata_event_ids_after": ordered_id_hash(embedded_ids),
            }
        )
        _safe_write_json(
            source_inventory_payload, output_paths["source_continuous_inventory.json"]
        )
        created.append(output_paths["source_continuous_inventory.json"])
        _safe_write_json(summary, output_paths["transformation_validation.json"])
        created.append(output_paths["transformation_validation.json"])
        return summary
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
