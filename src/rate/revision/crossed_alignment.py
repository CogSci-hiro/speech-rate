"""Prospective exploratory crossed-alignment EEG preparation and validation."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from rate.config import load_yaml_config
from rate.eeg.io import read_raw_eeg
from rate.revision.config import (
    RevisionConfigError,
    configuration_hash,
    load_cercor_revision_config,
)
from rate.revision.eeg_gatekeeper import (
    EXPECTED_CHANNEL_ORDER_SHA256,
    build_biosemi64_adjacency,
    validate_primary_epoch_inputs,
)
from rate.revision.epochs import (
    channel_order_hash,
    load_and_validate_canonical_metadata,
    numeric_array_hash,
    update_ordered_data_hash,
)
from rate.revision.metadata import (
    canonical_table_hash,
    event_id_set_hash,
    load_shifted_annotation_intervals,
    ordered_id_hash,
)
from rate.revision.paths import RevisionOutputGuard
from rate.revision.identity import RevisionRunSpec, RunLevel, build_run_identity
from rate.revision.permutation import (
    build_permutation_blocks,
    generate_permutation_schedule,
    save_schedule_bundle,
)
from rate.revision.provenance import capture_git_state, sha256_file, utc_now
from rate.util import write_parquet_dataframe

CROSSED_CONFIG_PATH = Path("config/cercor_crossed_alignment_2026.yaml")
CROSSED_CONFIG_SHA256 = (
    "f842e229cc26100328be716dcd32c16eb24fcc30d96845f05d520ecdb0a16b47"
)
BASE_CONFIG_SHA256 = (
    "026bab8f4550a586cfbb1bc6d058417e04796fe8b18d202607f3866364ed7b49"
)
EXPECTED_ROWS = 3660
EXPECTED_ORDERED_IDS_SHA256 = (
    "ae88fd56a83cd52c8a20dbc9aa12da8e5a448063f2027beb4616f229fe6bef9c"
)
EXPECTED_SET_IDS_SHA256 = (
    "f4097f5a2f45c9b552bf412a87384630dec8452fdeed4b9ba618156cfa137389"
)
METADATA_RUN_ID = (
    "canonical-metadata__primary-no-epoch-correction__common-case__"
    "predictor-metadata-only__development__cfg-d7082225dc85__run-411971317192"
)
EPOCH_RUN_ID = (
    "epoch-extraction__primary-no-epoch-correction__common-case__"
    "result-independent-epochs__development__cfg-d7082225dc85__run-fce7535c0e34"
)
EVENTS_PATH = Path(
    "/Users/hiro/Datasets/working/speech-rate-finalising/events/events.csv"
)
PREPARATION_OUTPUT_NAMES = (
    "cohort.parquet",
    "inclusion_mapping.parquet",
    "model_metadata_self_onset.parquet",
    "model_metadata_partner_offset.parquet",
    "model_design_audit.json",
    "occupancy_summary.json",
    "self_onset_epoch_index.parquet",
    "partner_offset_epoch_index.parquet",
    "partner_offset_extraction_validation.json",
    "permutation_schedule.npz",
    "permutation_schedule_metadata.json",
    "adjacency_self_onset.json",
    "adjacency_partner_offset.json",
    "preparation_manifest.json",
)


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _json_hash(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def load_crossed_config(path: Path | str = CROSSED_CONFIG_PATH) -> Mapping[str, Any]:
    source = Path(path).resolve()
    payload = load_yaml_config(source)
    if set(payload) != {"cercor_crossed_alignment_2026"}:
        raise RevisionConfigError("Crossed-alignment configuration root changed.")
    actual = configuration_hash(payload)
    if actual != CROSSED_CONFIG_SHA256:
        raise RevisionConfigError(
            f"Crossed-alignment configuration hash changed: {actual}."
        )
    return payload["cercor_crossed_alignment_2026"]


def preparation_run_identity() -> str:
    digest = _json_hash(
        {
            "analysis": "exploratory_crossed_alignment_eeg_preparation",
            "config": CROSSED_CONFIG_SHA256,
            "sample": EXPECTED_ORDERED_IDS_SHA256,
        }
    )[:12]
    return (
        "exploratory-crossed-alignment-eeg-preparation__"
        "primary-no-epoch-correction__positive-latency-deduplicated-3660__"
        f"metadata-and-eeg-inputs__development__cfg-{CROSSED_CONFIG_SHA256[:12]}__"
        f"run-{digest}"
    )


@dataclass(frozen=True)
class CrossedInputPaths:
    canonical: Path
    epoch_index: Path
    epoch_validation: Path
    epoch_manifest: Path
    source_inventory: Path
    events: Path


def default_input_paths(base_config_path: Path | str) -> CrossedInputPaths:
    base = load_cercor_revision_config(base_config_path)
    if base.config_hash != BASE_CONFIG_SHA256:
        raise RevisionConfigError("Base revision configuration identity changed.")
    root = Path(base.revision["paths"]["revised_output_root"])
    reproduction = os.environ.get("RATE_REPRO_EXECUTION") == "1"
    metadata_run_id = (
        build_run_identity(
            base,
            RevisionRunSpec(
                analysis_name="canonical_metadata",
                preprocessing_variant="primary_no_epoch_correction",
                sample_id="common_case",
                model_or_contrast_id="predictor_metadata_only",
                permutation_level=RunLevel.DEVELOPMENT,
            ),
        )
        if reproduction
        else METADATA_RUN_ID
    )
    epoch_run_id = (
        build_run_identity(
            base,
            RevisionRunSpec(
                analysis_name="epoch_extraction",
                preprocessing_variant="primary_no_epoch_correction",
                sample_id="common_case",
                model_or_contrast_id="result_independent_epochs",
                permutation_level=RunLevel.DEVELOPMENT,
            ),
        )
        if reproduction
        else EPOCH_RUN_ID
    )
    metadata_root = root / "development_only" / metadata_run_id
    epoch_root = root / "development_only" / epoch_run_id
    events_path = Path(os.environ.get("RATE_REPRO_EVENTS_PATH", str(EVENTS_PATH)))
    return CrossedInputPaths(
        canonical=metadata_root / "outputs" / f"{metadata_run_id}__canonical_metadata.parquet",
        epoch_index=epoch_root / "outputs" / f"{epoch_run_id}__ordered_epoch_index.parquet",
        epoch_validation=epoch_root / "outputs" / f"{epoch_run_id}__transformation_validation.json",
        epoch_manifest=epoch_root / "manifests" / f"{epoch_run_id}__run_provenance_manifest.json",
        source_inventory=epoch_root / "outputs" / f"{epoch_run_id}__source_continuous_inventory.json",
        events=events_path,
    )


def preparation_root(base_config_path: Path | str = "config/cercor_revision_2026.yaml") -> Path:
    base = load_cercor_revision_config(base_config_path)
    guard = RevisionOutputGuard.from_config(base)
    return guard.resolve_relative(
        Path("development_only") / preparation_run_identity(), must_not_exist=False
    )


def preparation_outputs(root: Path) -> dict[str, Path]:
    run_id = preparation_run_identity()
    return {
        name: root / "outputs" / f"{run_id}__{name}"
        for name in PREPARATION_OUTPUT_NAMES
        if name != "preparation_manifest.json"
    } | {
        "preparation_manifest.json": root
        / "manifests"
        / f"{run_id}__preparation_manifest.json"
    }


def _source_inventory_table(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    table = pd.DataFrame(payload["sources"])
    required = {
        "dyad_id",
        "subject_id",
        "task",
        "run",
        "source_continuous_path",
        "sfreq_hz",
        "n_channels",
        "channel_order_sha256",
        "first_samp",
        "last_samp",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise RevisionConfigError(f"Source inventory lacks columns: {missing}")
    return table


def build_extension_cohort(
    canonical: pd.DataFrame, source_inventory: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, Mapping[str, Any]]:
    """Apply positive latency then deterministic within-recording anchor deduplication."""
    if canonical_table_hash(canonical) != (
        "ebf775528aa57a5450f4faf0da0f0570c8d04a9a93804e62989650cef99f3478"
    ):
        raise RevisionConfigError("Canonical metadata identity changed.")
    source = source_inventory[
        ["dyad_id", "subject_id", "task", "run", "source_continuous_path"]
    ].rename(columns={"subject_id": "self_participant_id", "source_continuous_path": "source_recording"})
    enriched = canonical.merge(
        source,
        on=["dyad_id", "self_participant_id", "task", "run"],
        how="left",
        validate="many_to_one",
    )
    if enriched["source_recording"].isna().any():
        raise RevisionConfigError("A canonical event lacks a source recording.")
    positive = enriched.loc[enriched["latency_s"].astype(float) > 0.0].copy()
    keys = ["self_participant_id", "source_recording", "selected_other_ipu_id"]
    ordered = positive.sort_values(
        [*keys, "latency_s", "event_id"], kind="mergesort"
    )
    retained = ordered.drop_duplicates(keys, keep="first")
    retained_ids = set(retained["event_id"].astype(str))
    anchor_choice = retained.set_index(keys)["event_id"].astype(str)
    mapping = enriched[
        [
            "event_id",
            "self_participant_id",
            "partner_participant_id",
            "dyad_id",
            "task",
            "run",
            "source_recording",
            "selected_other_ipu_id",
            "latency_s",
        ]
    ].copy()
    mapping["positive_latency_eligible"] = mapping["latency_s"].astype(float) > 0.0
    mapping["retained"] = mapping["event_id"].astype(str).isin(retained_ids)
    mapping["exclusion_reason"] = np.where(
        ~mapping["positive_latency_eligible"],
        "nonpositive_latency",
        np.where(mapping["retained"], "retained", "duplicate_partner_anchor"),
    )
    mapping["retained_event_for_anchor"] = None
    positive_mapping = mapping.loc[mapping["positive_latency_eligible"]]
    for index, row in positive_mapping.iterrows():
        key = (
            row["self_participant_id"],
            row["source_recording"],
            row["selected_other_ipu_id"],
        )
        mapping.at[index, "retained_event_for_anchor"] = str(anchor_choice.loc[key])
    final = enriched.loc[enriched["event_id"].astype(str).isin(retained_ids)].copy()
    final = final.reset_index(drop=True)
    if len(positive) != 3675 or len(final) != EXPECTED_ROWS:
        raise RevisionConfigError("Crossed cohort counts changed.")
    event_ids = final["event_id"].astype(str).tolist()
    if ordered_id_hash(event_ids) != EXPECTED_ORDERED_IDS_SHA256:
        raise RevisionConfigError("Crossed cohort ordered event identity changed.")
    if event_id_set_hash(event_ids) != EXPECTED_SET_IDS_SHA256:
        raise RevisionConfigError("Crossed cohort event set changed.")
    if final["self_participant_id"].nunique() != 30 or final["dyad_id"].nunique() != 15:
        raise RevisionConfigError("Crossed cohort participant or dyad count changed.")
    if final.duplicated(keys).any():
        raise RevisionConfigError("Crossed cohort retains a duplicate partner anchor.")
    multiplicity = positive.groupby(keys, sort=False).size()
    if int((multiplicity > 1).sum()) != 15 or int(multiplicity[multiplicity > 1].sum()) != 30:
        raise RevisionConfigError("Positive-latency duplicate-anchor counts changed.")
    changed_blocks = 0
    inversions = 0
    for _, rows in final.groupby(["self_participant_id", "task", "run"], sort=True):
        onset = rows.sort_values(["self_onset_s", "event_id"], kind="mergesort")["event_id"].astype(str).tolist()
        offset = rows.sort_values(["other_offset_s", "event_id"], kind="mergesort")["event_id"].astype(str).tolist()
        changed_blocks += onset != offset
        positions = {value: index for index, value in enumerate(onset)}
        sequence = [positions[value] for value in offset]
        inversions += sum(
            sequence[left] > sequence[right]
            for left in range(len(sequence))
            for right in range(left + 1, len(sequence))
        )
    if changed_blocks or inversions:
        raise RevisionConfigError("Anchor chronologies no longer permit one schedule.")
    audit = {
        "canonical_rows": len(canonical),
        "positive_latency_rows_before_deduplication": len(positive),
        "positive_latency_unique_anchors": int(len(multiplicity)),
        "positive_latency_duplicate_anchor_groups": int((multiplicity > 1).sum()),
        "positive_latency_duplicate_affected_rows": int(multiplicity[multiplicity > 1].sum()),
        "excluded_duplicate_rows": int(len(positive) - len(final)),
        "final_rows": len(final),
        "participants": int(final["self_participant_id"].nunique()),
        "dyads": int(final["dyad_id"].nunique()),
        "source_recordings": int(final["source_recording"].nunique()),
        "ordered_event_ids_sha256": ordered_id_hash(event_ids),
        "event_id_set_sha256": event_id_set_hash(event_ids),
        "per_participant_counts": {
            str(key): int(value)
            for key, value in final.groupby("self_participant_id").size().items()
        },
        "chronology": {
            "participant_recording_blocks": int(
                final.groupby(["self_participant_id", "task", "run"]).ngroups
            ),
            "changed_blocks_between_anchors": changed_blocks,
            "inversions_between_anchors": inversions,
            "shared_schedule_permitted": True,
        },
    }
    return final, mapping, audit


def _merge_intervals(values: np.ndarray) -> np.ndarray:
    merged: list[list[float]] = []
    for start, end in sorted(map(tuple, np.asarray(values, dtype=float))):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([float(start), float(end)])
        else:
            merged[-1][1] = max(merged[-1][1], float(end))
    return np.asarray(merged, dtype=float).reshape((-1, 2))


def interval_union_occupancy(
    intervals: np.ndarray, *, start: float, end: float
) -> float:
    if not end > start:
        raise RevisionConfigError("Occupancy window must have positive duration.")
    merged = _merge_intervals(intervals)
    if not len(merged):
        return 0.0
    clipped = np.maximum(
        0.0,
        np.minimum(merged[:, 1], float(end)) - np.maximum(merged[:, 0], float(start)),
    )
    return float(clipped.sum() / (end - start))


def add_alignment_occupancies(
    cohort: pd.DataFrame, annotations: pd.DataFrame, *, alignment: str
) -> pd.DataFrame:
    if alignment not in {"self_onset", "partner_offset"}:
        raise RevisionConfigError(f"Unknown alignment: {alignment}")
    anchor_column, start_offset = (
        ("self_onset_s", -2.0) if alignment == "self_onset" else ("other_offset_s", -1.0)
    )
    grouped = {
        key: _merge_intervals(rows[["t_onset", "t_offset"]].to_numpy(float))
        for key, rows in annotations.groupby(["subject_id", "task", "run"], sort=False)
    }
    result = cohort.copy()
    self_values: list[float] = []
    partner_values: list[float] = []
    selected_values: list[float] = []
    for row in result.itertuples(index=False):
        anchor = float(getattr(row, anchor_column))
        start, end = anchor + start_offset, anchor
        self_values.append(
            interval_union_occupancy(
                grouped[(row.self_participant_id, row.task, int(row.run))],
                start=start,
                end=end,
            )
        )
        partner_values.append(
            interval_union_occupancy(
                grouped[(row.partner_participant_id, row.task, int(row.run))],
                start=start,
                end=end,
            )
        )
        selected_values.append(
            max(
                0.0,
                min(float(row.other_offset_s), end)
                - max(float(row.other_onset_s), start),
            )
            / (end - start)
        )
    result["self_speech_occupancy_raw"] = self_values
    result["any_partner_speech_occupancy"] = partner_values
    result["selected_partner_speech_occupancy"] = selected_values
    if alignment == "partner_offset":
        result["no_annotated_self_speech"] = (
            result["self_speech_occupancy_raw"].to_numpy(float) == 0.0
        )
    return result


SHARED_PREDICTORS = (
    "self_rate",
    "partner_rate",
    "self_duration_s",
    "partner_duration_s",
    "latency",
    "time_within_run",
)
FULL_FIXED_COLUMNS = ("Intercept", *SHARED_PREDICTORS, "run", "self_speech_occupancy")


def _distribution(values: Sequence[float]) -> Mapping[str, float]:
    array = np.asarray(values, dtype=float)
    q = np.quantile(array, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {
        "minimum": float(q[0]),
        "p05": float(q[1]),
        "p25": float(q[2]),
        "median": float(q[3]),
        "p75": float(q[4]),
        "p95": float(q[5]),
        "maximum": float(q[6]),
        "mean": float(array.mean()),
        "standard_deviation": float(array.std(ddof=0)),
    }


def _design_audit(table: pd.DataFrame) -> Mapping[str, Any]:
    names = list(FULL_FIXED_COLUMNS)
    matrix = np.column_stack(
        [np.ones(len(table)), *[table[name].to_numpy(float) for name in names[1:]]]
    )
    rank = int(np.linalg.matrix_rank(matrix))
    if rank != matrix.shape[1]:
        raise RevisionConfigError("Crossed full fixed design is rank deficient.")
    predictor_names = names[1:]
    predictors = matrix[:, 1:]
    correlations = np.corrcoef(predictors, rowvar=False)
    off_diagonal = np.abs(correlations - np.eye(len(predictor_names)))
    max_index = np.unravel_index(int(np.argmax(off_diagonal)), off_diagonal.shape)
    vif: dict[str, float] = {}
    for index, name in enumerate(predictor_names):
        others = np.delete(predictors, index, axis=1)
        target = predictors[:, index]
        fitted = np.column_stack([np.ones(len(table)), others]) @ np.linalg.lstsq(
            np.column_stack([np.ones(len(table)), others]), target, rcond=None
        )[0]
        residual = target - fitted
        r2 = 1.0 - float(np.sum(residual**2) / np.sum((target - target.mean()) ** 2))
        vif[name] = float(1.0 / (1.0 - r2))
    reduced: dict[str, Any] = {}
    for effect in ("self_rate", "partner_rate"):
        keep = [index for index, name in enumerate(names) if name != effect]
        reduced_matrix = matrix[:, keep]
        reduced[effect] = {
            "columns": [names[index] for index in keep],
            "rank": int(np.linalg.matrix_rank(reduced_matrix)),
            "condition_number": float(np.linalg.cond(reduced_matrix)),
            "removed_only": effect,
        }
        if reduced[effect]["rank"] != reduced_matrix.shape[1]:
            raise RevisionConfigError(f"Reduced {effect} design is rank deficient.")
    return {
        "rows": len(table),
        "full_columns": names,
        "full_rank": rank,
        "full_condition_number": float(np.linalg.cond(matrix)),
        "maximum_absolute_predictor_correlation": {
            "value": float(off_diagonal[max_index]),
            "pair": [predictor_names[max_index[0]], predictor_names[max_index[1]]],
        },
        "variance_inflation_factors": vif,
        "reduced_designs": reduced,
    }


def prepare_model_metadata(
    onset: pd.DataFrame, offset: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, Mapping[str, Any]]:
    source_columns = {
        "event_id": "event_id",
        "self_participant_id": "subject_id",
        "run_progression_numeric": "run",
        "self_onset_s": "self_ipu_onset",
        "other_offset_s": "partner_offset",
        "self_rate": "self_rate",
        "other_rate": "partner_rate",
        "self_duration_s": "self_duration_s",
        "other_duration_s": "partner_duration_s",
        "latency_s": "latency",
        "time_within_run": "time_within_run",
        "source_recording": "source_recording",
    }
    tables: dict[str, pd.DataFrame] = {}
    for alignment, frame in (("self_onset", onset), ("partner_offset", offset)):
        table = frame[list(source_columns)].rename(columns=source_columns).copy()
        table["self_speech_occupancy_raw"] = frame[
            "self_speech_occupancy_raw"
        ].to_numpy(float)
        table["any_partner_speech_occupancy"] = frame[
            "any_partner_speech_occupancy"
        ].to_numpy(float)
        table["selected_partner_speech_occupancy"] = frame[
            "selected_partner_speech_occupancy"
        ].to_numpy(float)
        if alignment == "partner_offset":
            table["no_annotated_self_speech"] = frame[
                "no_annotated_self_speech"
            ].to_numpy(bool)
        table["subject_id"] = table["subject_id"].astype(str)
        tables[alignment] = table
    shared_scaling: dict[str, Any] = {}
    for name in SHARED_PREDICTORS:
        values = tables["self_onset"][name].to_numpy(float)
        mean, sd = float(values.mean()), float(values.std(ddof=0))
        if not np.isfinite(values).all() or not np.isfinite(sd) or sd <= 0.0:
            raise RevisionConfigError(f"Cannot scale crossed predictor {name}.")
        shared_scaling[name] = {"mean": mean, "standard_deviation": sd, "ddof": 0}
        for table in tables.values():
            table[name] = (table[name].to_numpy(float) - mean) / sd
    occupancy_scaling: dict[str, Any] = {}
    for alignment, table in tables.items():
        values = table["self_speech_occupancy_raw"].to_numpy(float)
        mean, sd = float(values.mean()), float(values.std(ddof=0))
        if not np.isfinite(sd) or sd <= 0.0:
            raise RevisionConfigError(f"Cannot scale {alignment} self occupancy.")
        table["self_speech_occupancy"] = (values - mean) / sd
        occupancy_scaling[alignment] = {
            "mean": mean,
            "standard_deviation": sd,
            "ddof": 0,
        }
    if not np.array_equal(
        tables["self_onset"][list(SHARED_PREDICTORS)].to_numpy(float),
        tables["partner_offset"][list(SHARED_PREDICTORS)].to_numpy(float),
    ):
        raise RevisionConfigError("Shared scaled predictors differ across alignments.")
    audits = {
        alignment: _design_audit(table) for alignment, table in tables.items()
    }
    return (
        tables["self_onset"].reset_index(drop=True),
        tables["partner_offset"].reset_index(drop=True),
        {
            "method": "pooled_population_z_score",
            "ddof": 0,
            "shared": shared_scaling,
            "alignment_specific_occupancy": occupancy_scaling,
            "designs": audits,
        },
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.building-{os.getpid()}"
    if path.exists() or temporary.exists():
        raise RevisionConfigError(f"Refusing to overwrite {path}.")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_parquet(path: Path, table: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RevisionConfigError(f"Refusing to overwrite {path}.")
    temporary = path.parent / f".{path.name}.building-{os.getpid()}"
    try:
        write_parquet_dataframe(table, temporary)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _time_vector(start: float, samples: int, sfreq: float = 64.0) -> np.ndarray:
    values = start + np.arange(samples, dtype=float) / sfreq
    if values[-1] >= 0.0 or np.any(values >= 0.0):
        raise RevisionConfigError("Crossed time vector includes its anchor.")
    return values


def _subset_self_onset_index(
    cohort: pd.DataFrame, source_index: pd.DataFrame
) -> pd.DataFrame:
    indexed = source_index.set_index("event_id", drop=False)
    missing = [value for value in cohort["event_id"].astype(str) if value not in indexed.index]
    if missing:
        raise RevisionConfigError(f"Self-onset epoch index lacks {missing[0]}.")
    result = indexed.loc[cohort["event_id"].astype(str)].reset_index(drop=True).copy()
    result = result.rename(columns={"global_epoch_index": "source_global_epoch_index"})
    result.insert(0, "global_epoch_index", np.arange(len(result), dtype=int))
    result["alignment"] = "self_onset"
    result["window_start_s"] = -2.0
    result["window_end_exclusive_s"] = 0.0
    result["n_samples"] = 128
    if result["event_id"].astype(str).tolist() != cohort["event_id"].astype(str).tolist():
        raise RevisionConfigError("Self-onset subset order changed.")
    return result


def _extract_partner_offset_epochs(
    cohort: pd.DataFrame,
    inventory: pd.DataFrame,
    *,
    output_dir: Path,
    final_output_dir: Path,
    run_id: str,
    expected_channels: Sequence[str],
) -> tuple[pd.DataFrame, Mapping[str, Any], tuple[Path, ...]]:
    import mne

    lookup = inventory.set_index(["dyad_id", "subject_id", "task", "run"])
    index_rows: list[dict[str, Any]] = []
    source_audit: list[dict[str, Any]] = []
    files: list[Path] = []
    aggregate = hashlib.sha256()
    expected_times = _time_vector(-1.0, 64)
    global_index = 0
    for subject, subject_rows in cohort.groupby("self_participant_id", sort=False):
        chunks: list[np.ndarray] = []
        metadata_chunks: list[pd.DataFrame] = []
        first_info = None
        for key, rows in subject_rows.groupby(["dyad_id", "task", "run"], sort=False):
            dyad, task, run = key
            source = lookup.loc[(str(dyad), str(subject), str(task), int(run))]
            raw_path = Path(str(source["source_continuous_path"]))
            raw = read_raw_eeg(raw_path, preload=True, verbose="ERROR")
            try:
                if float(raw.info["sfreq"]) != 64.0 or len(raw.ch_names) != 64:
                    raise RevisionConfigError(f"Offset source geometry changed: {raw_path}")
                if tuple(raw.ch_names) != tuple(expected_channels):
                    raise RevisionConfigError(f"Offset source channel order changed: {raw_path}")
                if raw.info["bads"] or any(
                    str(value).casefold().startswith("bad")
                    for value in raw.annotations.description
                ):
                    raise RevisionConfigError(f"Offset source has rejection state: {raw_path}")
                centers = raw.first_samp + np.rint(
                    rows["other_offset_s"].to_numpy(float) * 64.0
                ).astype(int)
                starts = centers - 64
                if np.any(starts < raw.first_samp) or np.any(centers - 1 > raw.last_samp):
                    raise RevisionConfigError(f"Offset epoch is out of bounds: {raw_path}")
                data = np.stack(
                    [
                        raw.get_data(
                            start=int(start - raw.first_samp),
                            stop=int(center - raw.first_samp),
                        )
                        for start, center in zip(starts, centers, strict=True)
                    ]
                ).astype(np.float64, copy=False)
                if data.shape[1:] != (64, 64) or not np.isfinite(data).all():
                    raise RevisionConfigError(f"Invalid offset epoch data: {raw_path}")
                current = rows.copy()
                current["source_event_sample"] = centers
                chunks.append(data)
                metadata_chunks.append(current)
                if first_info is None:
                    first_info = raw.info.copy()
                source_audit.append(
                    {
                        "subject_id": str(subject),
                        "dyad_id": str(dyad),
                        "task": str(task),
                        "run": int(run),
                        "source_continuous_path": str(raw_path),
                        "events": len(rows),
                        "first_samp": int(raw.first_samp),
                        "last_samp": int(raw.last_samp),
                        "anchor_to_sample": "raw.first_samp + rint(other_offset_s * 64.0)",
                        "maximum_anchor_quantization_s": 1.0 / 128.0,
                    }
                )
            finally:
                del raw
                gc.collect()
        data = np.concatenate(chunks, axis=0)
        metadata = pd.concat(metadata_chunks, ignore_index=True)
        if metadata["event_id"].astype(str).tolist() != subject_rows["event_id"].astype(str).tolist():
            raise RevisionConfigError(f"Offset extraction order changed for {subject}.")
        events = np.column_stack(
            [np.arange(len(metadata), dtype=int) * 65, np.zeros(len(metadata), dtype=int), np.ones(len(metadata), dtype=int)]
        )
        epochs = mne.EpochsArray(
            data,
            first_info,
            events=events,
            event_id={"selected_partner_offset": 1},
            tmin=-1.0,
            baseline=None,
            metadata=metadata[["event_id", "selected_other_ipu_id", "self_participant_id", "task", "run"]],
            verbose="ERROR",
        )
        if not np.array_equal(epochs.times, expected_times):
            raise RevisionConfigError("Offset EpochsArray time vector changed.")
        filename = f"{run_id}__partner-offset-epochs-{subject}-epo.fif"
        actual_path = output_dir / filename
        final_path = final_output_dir / filename
        epochs.save(actual_path, overwrite=False, fmt="double", verbose="ERROR")
        update_ordered_data_hash(aggregate, metadata["event_id"].astype(str), data)
        for subject_epoch_index, row in metadata.reset_index(drop=True).iterrows():
            index_rows.append(
                {
                    "global_epoch_index": global_index,
                    "event_id": str(row["event_id"]),
                    "subject_id": str(subject),
                    "task": str(row["task"]),
                    "run": int(row["run"]),
                    "selected_partner_ipu_id": str(row["selected_other_ipu_id"]),
                    "source_event_sample": int(row["source_event_sample"]),
                    "subject_epoch_index": int(subject_epoch_index),
                    "epoch_file": str(final_path),
                    "alignment": "partner_offset",
                    "window_start_s": -1.0,
                    "window_end_exclusive_s": 0.0,
                    "n_samples": 64,
                }
            )
            global_index += 1
        files.append(final_path)
        del data, epochs
        gc.collect()
    index = pd.DataFrame(index_rows)
    if index["event_id"].tolist() != cohort["event_id"].astype(str).tolist():
        raise RevisionConfigError("Offset epoch index differs from frozen cohort.")
    reload_digest = hashlib.sha256()
    for final_path in files:
        actual_path = output_dir / final_path.name
        epochs = mne.read_epochs(actual_path, preload=True, verbose="ERROR")
        if tuple(epochs.ch_names) != tuple(expected_channels) or not np.array_equal(epochs.times, expected_times):
            raise RevisionConfigError(f"Reloaded offset epoch geometry changed: {actual_path}")
        ids = epochs.metadata["event_id"].astype(str).tolist()
        values = epochs.get_data(copy=True).astype(np.float64, copy=False)
        if not np.isfinite(values).all():
            raise RevisionConfigError(f"Reloaded offset epochs are non-finite: {actual_path}")
        update_ordered_data_hash(reload_digest, ids, values)
        del values, epochs
    if aggregate.hexdigest() != reload_digest.hexdigest():
        raise RevisionConfigError("Offset source and reloaded epoch hashes differ.")
    validation = {
        "status": "ok",
        "alignment": "partner_offset",
        "rows": len(index),
        "participants": int(index["subject_id"].nunique()),
        "epoch_files": len(files),
        "shape": [len(index), 64, 64],
        "sfreq_hz": 64.0,
        "time_start_s": -1.0,
        "time_end_s": float(expected_times[-1]),
        "t_zero_included": False,
        "time_vector_sha256": numeric_array_hash(expected_times),
        "channel_order_sha256": channel_order_hash(expected_channels),
        "source_ordered_data_sha256": aggregate.hexdigest(),
        "reloaded_ordered_data_sha256": reload_digest.hexdigest(),
        "source_to_epoch_agreement": True,
        "finite_samples": True,
        "out_of_bounds_events": 0,
        "source_recordings": source_audit,
    }
    return index, validation, tuple(files)


def prepare_crossed_artifacts(
    *,
    crossed_config_path: Path | str = CROSSED_CONFIG_PATH,
    base_config_path: Path | str = "config/cercor_revision_2026.yaml",
    repository_root: Path | str = ".",
    extract_partner_offset: bool,
) -> Mapping[str, Any]:
    """Build the protected cohort, design, schedule, and optional offset epochs."""
    spec = load_crossed_config(crossed_config_path)
    base = load_cercor_revision_config(base_config_path)
    inputs = default_input_paths(base_config_path)
    missing = [str(path) for path in inputs.__dict__.values() if not Path(path).exists()]
    if missing:
        raise RevisionConfigError(f"Missing crossed-alignment inputs: {missing}")
    canonical = load_and_validate_canonical_metadata(inputs.canonical)
    source_index = pd.read_parquet(inputs.epoch_index)
    transformation = json.loads(inputs.epoch_validation.read_text(encoding="utf-8"))
    compatibility = validate_primary_epoch_inputs(
        canonical=canonical,
        epoch_index=source_index,
        transformation_validation=transformation,
    )
    inventory = _source_inventory_table(inputs.source_inventory)
    cohort, mapping, cohort_audit = build_extension_cohort(canonical, inventory)
    annotations = load_shifted_annotation_intervals(pd.read_csv(inputs.events))
    onset = add_alignment_occupancies(cohort, annotations, alignment="self_onset")
    offset = add_alignment_occupancies(cohort, annotations, alignment="partner_offset")
    onset_model, offset_model, design_audit = prepare_model_metadata(onset, offset)
    no_self = offset_model["no_annotated_self_speech"].to_numpy(bool)
    occupancy_summary = {
        "definitions": spec["occupancy"],
        "self_onset": {
            name: _distribution(onset[name])
            for name in (
                "self_speech_occupancy_raw",
                "selected_partner_speech_occupancy",
                "any_partner_speech_occupancy",
            )
        },
        "partner_offset": {
            name: _distribution(offset[name])
            for name in (
                "self_speech_occupancy_raw",
                "selected_partner_speech_occupancy",
                "any_partner_speech_occupancy",
            )
        },
        "partner_offset_no_annotated_self_speech": {
            "events": int(no_self.sum()),
            "participants": int(offset_model.loc[no_self, "subject_id"].nunique()),
            "dyads": int(cohort.loc[no_self, "dyad_id"].nunique()),
            "per_participant_minimum": int(offset_model.loc[no_self].groupby("subject_id").size().min()),
            "per_participant_maximum": int(offset_model.loc[no_self].groupby("subject_id").size().max()),
        },
    }
    block_table = onset_model.copy()
    block_table["self_ipu_onset"] = cohort["self_onset_s"].to_numpy(float)
    blocks = build_permutation_blocks(
        block_table, expected_event_ids=cohort["event_id"].astype(str).tolist()
    )
    schedule = generate_permutation_schedule(
        blocks,
        n_permutations=int(spec["permutation"]["capacity"]),
        seed=int(spec["permutation"]["seed"]),
    )
    channels = tuple(str(value) for value in compatibility["channels"])
    onset_adjacency = build_biosemi64_adjacency(channels, n_times=128, config=base)
    offset_adjacency = build_biosemi64_adjacency(channels, n_times=64, config=base)
    self_index = _subset_self_onset_index(cohort, source_index)
    final_root = preparation_root(base_config_path)
    if final_root.exists():
        raise RevisionConfigError(f"Refusing to overwrite crossed preparation: {final_root}")
    staging = final_root.parent / f".{final_root.name}.building-{os.getpid()}"
    if staging.exists():
        raise RevisionConfigError(f"Crossed staging path exists: {staging}")
    staging_outputs = preparation_outputs(staging)
    final_outputs = preparation_outputs(final_root)
    started = utc_now()
    try:
        staging_outputs["cohort.parquet"].parent.mkdir(parents=True, exist_ok=False)
        staging_outputs["preparation_manifest.json"].parent.mkdir(parents=True, exist_ok=False)
        _write_parquet(staging_outputs["cohort.parquet"], cohort)
        _write_parquet(staging_outputs["inclusion_mapping.parquet"], mapping)
        _write_parquet(staging_outputs["model_metadata_self_onset.parquet"], onset_model)
        _write_parquet(staging_outputs["model_metadata_partner_offset.parquet"], offset_model)
        _atomic_write_json(staging_outputs["model_design_audit.json"], design_audit)
        _atomic_write_json(staging_outputs["occupancy_summary.json"], occupancy_summary)
        _write_parquet(staging_outputs["self_onset_epoch_index.parquet"], self_index)
        save_schedule_bundle(
            schedule,
            schedule_path=staging_outputs["permutation_schedule.npz"],
            metadata_path=staging_outputs["permutation_schedule_metadata.json"],
        )
        _atomic_write_json(staging_outputs["adjacency_self_onset.json"], onset_adjacency.audit)
        _atomic_write_json(staging_outputs["adjacency_partner_offset.json"], offset_adjacency.audit)
        if extract_partner_offset:
            offset_index, offset_validation, offset_files = _extract_partner_offset_epochs(
                cohort,
                inventory,
                output_dir=staging_outputs["partner_offset_epoch_index.parquet"].parent,
                final_output_dir=final_outputs["partner_offset_epoch_index.parquet"].parent,
                run_id=preparation_run_identity(),
                expected_channels=channels,
            )
            _write_parquet(staging_outputs["partner_offset_epoch_index.parquet"], offset_index)
            _atomic_write_json(
                staging_outputs["partner_offset_extraction_validation.json"], offset_validation
            )
        else:
            offset_files = ()
            _write_parquet(staging_outputs["partner_offset_epoch_index.parquet"], pd.DataFrame())
            _atomic_write_json(
                staging_outputs["partner_offset_extraction_validation.json"],
                {"status": "not_extracted_metadata_only"},
            )
        artifact_records = []
        for name, path in staging_outputs.items():
            if name == "preparation_manifest.json":
                continue
            artifact_records.append(
                {
                    "logical_name": name,
                    "path": str(final_outputs[name]),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        for final_path in offset_files:
            staged_path = staging_outputs["partner_offset_epoch_index.parquet"].parent / final_path.name
            artifact_records.append(
                {
                    "logical_name": "partner_offset_epoch_file",
                    "path": str(final_path),
                    "size_bytes": staged_path.stat().st_size,
                    "sha256": sha256_file(staged_path),
                }
            )
        git = capture_git_state(repository_root)
        manifest = {
            "schema_version": "1.0.0",
            "run_identity": preparation_run_identity(),
            "scientific_role": "exploratory_crossed_alignment_preparation",
            "configuration": {
                "path": str(Path(crossed_config_path).resolve()),
                "sha256": CROSSED_CONFIG_SHA256,
                "base_revision_sha256": base.config_hash,
                "resolved": spec,
            },
            "git": git.as_dict(),
            "lifecycle": {
                "status": "success",
                "complete": True,
                "started_at_utc": started,
                "completed_at_utc": utc_now(),
            },
            "cohort": cohort_audit,
            "occupancy": occupancy_summary,
            "design": design_audit,
            "schedule": {
                "seed": schedule.seed,
                "capacity": schedule.n_permutations,
                "schedule_sha256": schedule.schedule_sha256,
                "block_identity_sha256": blocks.block_identity_sha256,
                "shared_across_four_tests": True,
            },
            "inputs": [
                {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in inputs.__dict__.values()
            ],
            "outputs": artifact_records,
            "eeg_access": {
                "self_onset": "qualified_historical_epoch_files_reused_by_exact_event_index",
                "partner_offset": "extracted_from_qualified_continuous_recordings" if extract_partner_offset else "not_accessed",
                "study_model_fit": False,
                "study_permutations": False,
            },
            "validation": {
                "base_epoch_compatibility": compatibility,
                "self_onset_time_vector_sha256": numeric_array_hash(_time_vector(-2.0, 128)),
                "partner_offset_time_vector_sha256": numeric_array_hash(_time_vector(-1.0, 64)),
                "channel_order_sha256": EXPECTED_CHANNEL_ORDER_SHA256,
                "all_required_rows_preserved": True,
                "unique_partner_offset_anchors": True,
            },
            "memory_estimates": {
                "self_onset_response_bytes_float64": EXPECTED_ROWS * 64 * 128 * 8,
                "partner_offset_response_bytes_float64": EXPECTED_ROWS * 64 * 64 * 8,
                "recommended_permutation_workers": 5,
                "worker_note": "five workers is the verified project ceiling; keep BLAS threads at one",
            },
            "limitations": spec["limitations"],
        }
        _atomic_write_json(staging_outputs["preparation_manifest.json"], manifest)
        os.rename(staging, final_root)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def load_prepared_manifest(
    base_config_path: Path | str = "config/cercor_revision_2026.yaml",
) -> Mapping[str, Any]:
    root = preparation_root(base_config_path)
    path = preparation_outputs(root)["preparation_manifest.json"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("lifecycle", {}).get("status") != "success"
        or not payload.get("lifecycle", {}).get("complete")
        or payload.get("configuration", {}).get("sha256") != CROSSED_CONFIG_SHA256
        or payload.get("cohort", {}).get("ordered_event_ids_sha256")
        != EXPECTED_ORDERED_IDS_SHA256
    ):
        raise RevisionConfigError("Crossed preparation manifest is incomplete or changed.")
    for record in payload.get("outputs", []):
        path = Path(record["path"])
        if not path.exists() or path.stat().st_size != int(record["size_bytes"]):
            raise RevisionConfigError(f"Prepared output missing or resized: {path}")
        if sha256_file(path) != record["sha256"]:
            raise RevisionConfigError(f"Prepared output hash changed: {path}")
    return payload


def bonferroni_four(p_map: np.ndarray) -> np.ndarray:
    values = np.asarray(p_map, dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0):
        raise RevisionConfigError("Map p-values are outside [0, 1].")
    return np.minimum(1.0, 4.0 * values)

