"""Deterministic canonical metadata for the Cerebral Cortex revision."""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from rate.events.io import load_ipu_annotations
from rate.revision.config import RevisionConfig, RevisionConfigError
from rate.util import write_parquet_dataframe

RATE_RTOL = 1e-10
RATE_ATOL = 1e-10
TIME_ATOL_S = 1e-8
PAUSE_PROVENANCE_WARNING = (
    "The upstream repository does not document whether IPUs were constructed with a "
    "200-ms pause threshold; no pause threshold is inferred or asserted."
)

CANONICAL_COLUMNS = (
    "event_id",
    "self_participant_id",
    "partner_participant_id",
    "dyad_id",
    "task",
    "run",
    "within_run_event_order",
    "self_ipu_id",
    "selected_other_ipu_id",
    "self_onset_s",
    "self_offset_s",
    "other_onset_s",
    "other_offset_s",
    "latency_s",
    "latency_class",
    "time_within_run",
    "run_progression_numeric",
    "self_syllable_count",
    "other_syllable_count",
    "self_duration_s",
    "other_duration_s",
    "self_rate",
    "other_rate",
    "participant_mean_other_rate",
    "grand_mean_other_rate",
    "other_rate_within",
    "other_rate_between",
    "lag2_other_event_id",
    "lag2_other_rate",
    "lag2_other_duration_s",
    "lag2_other_syllable_count",
    "lag2_offset_to_self_onset_s",
    "lag2_available",
    "lag2_timing_violation",
    "partner_speech_duration_pre_s",
    "partner_speech_occupancy_pre",
    "partner_ipu_count_pre",
    "partner_speech_present_at_self_onset",
)

FORBIDDEN_COLUMN_TOKENS = (
    "eeg",
    "amplitude",
    "beta",
    "p_value",
    "pvalue",
    "t_value",
    "f_value",
    "fitted",
    "predicted",
    "residual",
)


@dataclass(frozen=True)
class CanonicalMetadataResult:
    table: pd.DataFrame
    trial_counts: pd.DataFrame
    validation_summary: Mapping[str, Any]
    data_dictionary: Mapping[str, Any]


def ordered_id_hash(event_ids: Sequence[str]) -> str:
    """Hash event IDs in their deterministic table order."""
    payload = "\n".join(str(value) for value in event_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def event_id_set_hash(event_ids: Sequence[str]) -> str:
    """Hash the sorted event-ID set independently of row order."""
    values = [str(value) for value in event_ids]
    if len(values) != len(set(values)):
        raise RevisionConfigError("Cannot hash an event-ID set containing duplicates.")
    return ordered_id_hash(sorted(values))


def canonical_table_bytes(table: pd.DataFrame) -> bytes:
    """Serialize logical table contents deterministically for hashing and CSV output."""
    buffer = io.StringIO()
    table.to_csv(
        buffer,
        index=False,
        lineterminator="\n",
        float_format="%.17g",
        na_rep="<NA>",
        columns=list(CANONICAL_COLUMNS),
    )
    return buffer.getvalue().encode("utf-8")


def canonical_table_hash(table: pd.DataFrame) -> str:
    return hashlib.sha256(canonical_table_bytes(table)).hexdigest()


def latency_class(values: pd.Series, *, atol: float = TIME_ATOL_S) -> pd.Series:
    numeric = values.to_numpy(dtype=float)
    labels = np.where(
        numeric > atol,
        "positive_latency",
        np.where(numeric < -atol, "negative_latency", "zero_latency"),
    )
    return pd.Series(labels, index=values.index, dtype="string")


def _normalise_events(events: pd.DataFrame) -> pd.DataFrame:
    required = {
        "event_id",
        "subject_id",
        "speaker",
        "listener",
        "dyad_id",
        "task",
        "run",
        "t_onset",
        "t_offset",
        "latency",
        "time_within_run",
        "duration_s",
        "syllables",
        "self_rate",
        "other_rate",
        "other_n_syllables",
        "other_ipu_duration",
        "annotations_path",
    }
    missing = sorted(required.difference(events.columns))
    if missing:
        raise RevisionConfigError(
            f"Submitted events table is missing columns: {missing}"
        )
    normalised = events.copy()
    if not normalised["event_id"].is_unique:
        raise RevisionConfigError(
            "Submitted events table contains duplicate event_id values."
        )
    normalised["run"] = pd.to_numeric(normalised["run"], errors="raise").astype(int)
    for column in (
        "t_onset",
        "t_offset",
        "latency",
        "time_within_run",
        "duration_s",
        "syllables",
        "self_rate",
        "other_rate",
        "other_n_syllables",
        "other_ipu_duration",
    ):
        normalised[column] = pd.to_numeric(normalised[column], errors="coerce")
    return normalised


def _submitted_common_events(
    events: pd.DataFrame,
    selection: pd.DataFrame,
    config: RevisionConfig,
) -> pd.DataFrame:
    if "event_id" not in selection:
        raise RevisionConfigError("Submitted common-case selection lacks event_id.")
    selected_ids = selection["event_id"].astype(str).tolist()
    if len(selected_ids) != len(set(selected_ids)):
        raise RevisionConfigError(
            "Submitted common-case selection contains duplicate event IDs."
        )
    event_index = events.set_index("event_id", drop=False)
    missing_ids = [
        event_id for event_id in selected_ids if event_id not in event_index.index
    ]
    if missing_ids:
        raise RevisionConfigError(
            f"Submitted selection event IDs are absent from events table; first={missing_ids[0]!r}."
        )
    common = event_index.loc[selected_ids].reset_index(drop=True)
    order_columns = ["subject_id", "run", "t_onset", "event_id"]
    deterministic = common.sort_values(order_columns, kind="mergesort").reset_index(
        drop=True
    )
    if deterministic["event_id"].tolist() != selected_ids:
        first = next(
            index
            for index, (actual, expected) in enumerate(
                zip(deterministic["event_id"], selected_ids, strict=True)
            )
            if actual != expected
        )
        raise RevisionConfigError(
            "Submitted event-ID sequence differs from frozen deterministic order at "
            f"row {first}: deterministic={deterministic.loc[first, 'event_id']!r}, "
            f"submitted={selected_ids[first]!r}."
        )
    expected = config.revision["population"]["common_case"]["observations"]
    if len(common) != expected:
        raise RevisionConfigError(
            f"Submitted common-case selection has {len(common)} rows; expected {expected}."
        )
    return deterministic


def identify_selected_partner_events(
    events: pd.DataFrame,
    common_events: pd.DataFrame,
    *,
    window_s: float = 1.0,
) -> pd.DataFrame:
    """Recover stable partner event IDs and verify the submitted nearest-offset match."""
    groups = {
        key: frame.reset_index(drop=True)
        for key, frame in events.groupby(["dyad_id", "task", "run"], sort=False)
    }
    records: list[dict[str, Any]] = []
    for self_row in common_events.itertuples(index=False):
        key = (self_row.dyad_id, self_row.task, self_row.run)
        group = groups[key]
        candidates = group[group["speaker"].astype(str) != str(self_row.speaker)]
        candidates = candidates[
            (candidates["t_offset"] >= float(self_row.t_onset) - window_s)
            & (candidates["t_offset"] < float(self_row.t_onset) + window_s)
        ].copy()
        if candidates.empty:
            raise RevisionConfigError(
                f"No eligible partner candidate for {self_row.event_id}."
            )
        candidates["_absolute_offset_delta"] = (
            candidates["t_offset"] - float(self_row.t_onset)
        ).abs()
        minimum_delta = float(candidates["_absolute_offset_delta"].min())
        nearest = candidates[
            np.isclose(
                candidates["_absolute_offset_delta"],
                minimum_delta,
                rtol=0.0,
                atol=TIME_ATOL_S,
            )
        ].copy()
        feature_match = nearest[
            np.isclose(
                nearest["t_offset"],
                float(self_row.t_onset) - float(self_row.latency),
                atol=TIME_ATOL_S,
            )
            & np.isclose(
                nearest["self_rate"],
                float(self_row.other_rate),
                rtol=RATE_RTOL,
                atol=RATE_ATOL,
            )
            & np.isclose(
                nearest["duration_s"],
                float(self_row.other_ipu_duration),
                atol=TIME_ATOL_S,
            )
            & np.isclose(
                nearest["syllables"], float(self_row.other_n_syllables), atol=RATE_ATOL
            )
        ]
        if len(feature_match) != 1:
            raise RevisionConfigError(
                f"Selected partner reconstruction for {self_row.event_id} produced {len(feature_match)} matches."
            )
        partner = feature_match.iloc[0]
        if str(partner["speaker"]) != str(self_row.listener):
            raise RevisionConfigError(
                f"Stored partner identity disagrees for {self_row.event_id}."
            )
        records.append(
            {
                "event_id": str(self_row.event_id),
                "selected_other_ipu_id": str(partner["event_id"]),
                "partner_participant_id": str(partner["speaker"]),
                "other_onset_s": float(partner["t_onset"]),
                "other_offset_s": float(partner["t_offset"]),
                "other_duration_s": float(partner["duration_s"]),
                "other_syllable_count": float(partner["syllables"]),
                "other_rate_reconstructed": float(partner["self_rate"]),
            }
        )
    return pd.DataFrame.from_records(records)


def add_within_between_partner_rate(table: pd.DataFrame) -> pd.DataFrame:
    """Add the prospectively frozen participant within-between decomposition."""
    enriched = table.copy()
    participant_means = enriched.groupby("self_participant_id", sort=False)[
        "other_rate"
    ].mean()
    grand_mean = float(participant_means.mean())
    enriched["participant_mean_other_rate"] = enriched["self_participant_id"].map(
        participant_means
    )
    enriched["grand_mean_other_rate"] = grand_mean
    enriched["other_rate_within"] = (
        enriched["other_rate"] - enriched["participant_mean_other_rate"]
    )
    enriched["other_rate_between"] = (
        enriched["participant_mean_other_rate"] - grand_mean
    )
    return enriched


def add_sequence_lag2(
    table: pd.DataFrame,
    eligible_events: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add the amended sequence-predecessor lag and compare the prior definition."""
    enriched = table.copy()
    sequences: dict[tuple[str, str, int, str], pd.DataFrame] = {}
    positions: dict[tuple[str, str, int, str], dict[str, int]] = {}
    for key, frame in eligible_events.groupby(
        ["dyad_id", "task", "run", "speaker"], sort=False
    ):
        ordered = frame.sort_values(
            ["t_onset", "t_offset", "event_id"], kind="mergesort"
        ).reset_index(drop=True)
        sequences[key] = ordered
        positions[key] = {
            str(value): index for index, value in enumerate(ordered["event_id"])
        }

    lag_records: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for row in enriched.itertuples(index=False):
        key = (row.dyad_id, row.task, int(row.run), row.partner_participant_id)
        sequence = sequences.get(key)
        if sequence is None or row.selected_other_ipu_id not in positions[key]:
            raise RevisionConfigError(
                f"Selected partner IPU not found in its sequence: {row.event_id}"
            )
        selected_position = positions[key][row.selected_other_ipu_id]
        predecessor = (
            sequence.iloc[selected_position - 1] if selected_position > 0 else None
        )
        sequence_candidate_id = (
            None if predecessor is None else str(predecessor["event_id"])
        )
        timing_violation = bool(
            predecessor is not None
            and float(predecessor["t_offset"]) >= float(row.self_onset_s)
        )
        available = predecessor is not None and not timing_violation
        if predecessor is None:
            missing_reason = "sequence_boundary"
        elif timing_violation:
            missing_reason = "candidate_not_strictly_before_self_onset"
        else:
            missing_reason = None

        partner_events = sequence[
            sequence["t_offset"] < float(row.self_onset_s)
        ].sort_values(["t_offset", "t_onset", "event_id"], kind="mergesort")
        old_candidate = partner_events.iloc[-2] if len(partner_events) >= 2 else None
        old_candidate_id = (
            None if old_candidate is None else str(old_candidate["event_id"])
        )

        lag_records.append(
            {
                "lag2_other_event_id": sequence_candidate_id if available else pd.NA,
                "lag2_other_rate": float(predecessor["self_rate"])
                if available
                else np.nan,
                "lag2_other_duration_s": float(predecessor["duration_s"])
                if available
                else np.nan,
                "lag2_other_syllable_count": float(predecessor["syllables"])
                if available
                else np.nan,
                "lag2_offset_to_self_onset_s": (
                    float(row.self_onset_s) - float(predecessor["t_offset"])
                    if available
                    else np.nan
                ),
                "lag2_available": bool(available),
                "lag2_timing_violation": timing_violation,
            }
        )
        audit_rows.append(
            {
                "event_id": row.event_id,
                "latency_class": row.latency_class,
                "old_candidate_id": old_candidate_id,
                "new_sequence_candidate_id": sequence_candidate_id,
                "new_available": bool(available),
                "timing_violation": timing_violation,
                "missing_reason": missing_reason,
                "definitions_differ": old_candidate_id != sequence_candidate_id,
            }
        )

    lag_frame = pd.DataFrame.from_records(lag_records, index=enriched.index)
    for column in lag_frame:
        enriched[column] = lag_frame[column]
    audit = pd.DataFrame.from_records(audit_rows)
    return enriched, _lag2_audit_summary(audit)


def _lag2_audit_summary(audit: pd.DataFrame) -> dict[str, Any]:
    def summary(frame: pd.DataFrame) -> dict[str, int]:
        old_available = frame["old_candidate_id"].notna()
        new_candidate = frame["new_sequence_candidate_id"].notna()
        return {
            "total": int(len(frame)),
            "available": int(frame["new_available"].sum()),
            "missing": int((~frame["new_available"]).sum()),
            "timing_violations": int(frame["timing_violation"].sum()),
            "definitions_different": int(frame["definitions_differ"].sum()),
            "definitions_same": int((~frame["definitions_differ"]).sum()),
            "both_candidates_present": int((old_available & new_candidate).sum()),
            "old_only": int((old_available & ~new_candidate).sum()),
            "new_only": int((~old_available & new_candidate).sum()),
            "both_missing": int((~old_available & ~new_candidate).sum()),
        }

    return {
        "overall": summary(audit),
        "by_latency_class": {
            label: summary(audit[audit["latency_class"] == label])
            for label in ("positive_latency", "negative_latency", "zero_latency")
        },
        "comparison_definition": (
            "old=second-most-recent eligible IPU completed before self onset; "
            "new=immediate predecessor of selected partner IPU before timing safeguard"
        ),
    }


def merge_intervals(
    intervals: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Merge overlapping or touching half-open intervals deterministically."""
    ordered = sorted(
        (float(start), float(end)) for start, end in intervals if end > start
    )
    merged: list[list[float]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def occupancy_for_onset(
    self_onset_s: float,
    partner_intervals: Sequence[tuple[float, float]],
    *,
    window_s: float = 2.0,
) -> dict[str, Any]:
    """Compute partner interval-union occupancy over [onset-window, onset)."""
    onset = float(self_onset_s)
    window_start = onset - float(window_s)
    intersecting: list[tuple[float, float]] = []
    speech_present = False
    for raw_start, raw_end in partner_intervals:
        start = float(raw_start)
        end = float(raw_end)
        if start <= onset < end:
            speech_present = True
        if start < onset and end > window_start:
            clipped_start = max(start, window_start)
            clipped_end = min(end, onset)
            if clipped_end > clipped_start:
                intersecting.append((clipped_start, clipped_end))
    merged = merge_intervals(intersecting)
    duration = float(sum(end - start for start, end in merged))
    if duration < -TIME_ATOL_S or duration > window_s + TIME_ATOL_S:
        raise RevisionConfigError(
            f"Invalid occupancy duration {duration} for onset {onset}."
        )
    duration = min(max(duration, 0.0), float(window_s))
    return {
        "partner_speech_duration_pre_s": duration,
        "partner_speech_occupancy_pre": duration / float(window_s),
        "partner_ipu_count_pre": len(intersecting),
        "partner_speech_present_at_self_onset": speech_present,
    }


def load_shifted_annotation_intervals(events: pd.DataFrame) -> pd.DataFrame:
    """Load all positive-duration source IPUs and align them without reading EEG."""
    records: list[pd.DataFrame] = []
    for annotations_path, canonical in events.groupby("annotations_path", sort=True):
        contexts = canonical[
            ["dyad_id", "subject_id", "speaker", "task", "run"]
        ].drop_duplicates()
        if len(contexts) != 1:
            raise RevisionConfigError(
                f"Annotation path maps to multiple contexts: {annotations_path}"
            )
        context = contexts.iloc[0]
        raw = load_ipu_annotations(Path(str(annotations_path))).copy()
        raw["source_row"] = np.arange(1, len(raw) + 1, dtype=int)
        raw["duration_s"] = raw["t_offset"] - raw["t_onset"]
        raw = raw[raw["duration_s"] > 0].copy()
        eligible = raw[(raw["duration_s"] >= 0.3) & (raw["syllables"] >= 3)].copy()
        eligible = eligible.sort_values(
            ["t_onset", "t_offset", "source_row"], kind="mergesort"
        )
        canonical_ordered = canonical.sort_values(
            ["t_onset", "t_offset", "event_id"], kind="mergesort"
        )
        if len(eligible) != len(canonical_ordered):
            raise RevisionConfigError(
                f"Canonical/source eligible count mismatch for {annotations_path}: "
                f"source={len(eligible)}, canonical={len(canonical_ordered)}."
            )
        if not np.allclose(
            eligible["duration_s"].to_numpy(float),
            canonical_ordered["duration_s"].to_numpy(float),
            rtol=0.0,
            atol=TIME_ATOL_S,
        ) or not np.allclose(
            eligible["syllables"].to_numpy(float),
            canonical_ordered["syllables"].to_numpy(float),
            rtol=0.0,
            atol=RATE_ATOL,
        ):
            raise RevisionConfigError(
                f"Cannot align source annotations to canonical events: {annotations_path}"
            )
        onset_shift = canonical_ordered["t_onset"].to_numpy(float) - eligible[
            "t_onset"
        ].to_numpy(float)
        offset_shift = canonical_ordered["t_offset"].to_numpy(float) - eligible[
            "t_offset"
        ].to_numpy(float)
        if not np.allclose(
            onset_shift, onset_shift[0], rtol=0.0, atol=TIME_ATOL_S
        ) or not np.allclose(offset_shift, onset_shift[0], rtol=0.0, atol=TIME_ATOL_S):
            raise RevisionConfigError(
                f"Annotation anchor shift is not constant for {annotations_path}"
            )
        shift = float(onset_shift[0])
        raw["t_onset"] = raw["t_onset"].astype(float) + shift
        raw["t_offset"] = raw["t_offset"].astype(float) + shift
        raw["dyad_id"] = context["dyad_id"]
        raw["subject_id"] = str(context["subject_id"])
        raw["task"] = context["task"]
        raw["run"] = int(context["run"])
        raw["source_annotation_id"] = [
            f"{context['subject_id']}_{context['task']}_run-{int(context['run'])}_ann-{index:05d}"
            for index in raw["source_row"]
        ]
        records.append(
            raw[
                [
                    "source_annotation_id",
                    "dyad_id",
                    "subject_id",
                    "task",
                    "run",
                    "t_onset",
                    "t_offset",
                    "duration_s",
                    "syllables",
                ]
            ]
        )
    if not records:
        raise RevisionConfigError("No source annotation intervals were available.")
    return pd.concat(records, ignore_index=True)


def add_partner_occupancy(
    table: pd.DataFrame, annotations: pd.DataFrame
) -> pd.DataFrame:
    """Add partner speech union-duration measures without self-speaker intervals."""
    interval_groups = {
        key: list(
            zip(
                frame["t_onset"].astype(float),
                frame["t_offset"].astype(float),
                strict=True,
            )
        )
        for key, frame in annotations.groupby(
            ["dyad_id", "task", "run", "subject_id"], sort=False
        )
    }
    records: list[dict[str, Any]] = []
    for row in table.itertuples(index=False):
        key = (row.dyad_id, row.task, int(row.run), row.partner_participant_id)
        if row.self_participant_id == row.partner_participant_id:
            raise RevisionConfigError(
                f"Self speaker supplied as occupancy partner: {row.event_id}"
            )
        intervals = interval_groups.get(key)
        if intervals is None:
            raise RevisionConfigError(
                f"Missing partner annotation intervals for {row.event_id}"
            )
        records.append(occupancy_for_onset(row.self_onset_s, intervals))
    occupancy = pd.DataFrame.from_records(records, index=table.index)
    enriched = table.copy()
    for column in occupancy:
        enriched[column] = occupancy[column]
    return enriched


def build_canonical_metadata(
    events: pd.DataFrame,
    submitted_selection: pd.DataFrame,
    annotations: pd.DataFrame,
    config: RevisionConfig,
) -> CanonicalMetadataResult:
    """Build and validate one result-free canonical revision metadata table."""
    events = _normalise_events(events)
    common = _submitted_common_events(events, submitted_selection, config)
    partners = identify_selected_partner_events(events, common)
    table = pd.DataFrame(
        {
            "event_id": common["event_id"].astype(str),
            "self_participant_id": common["subject_id"].astype(str),
            "partner_participant_id": partners["partner_participant_id"].astype(str),
            "dyad_id": common["dyad_id"].astype(str),
            "task": common["task"].astype(str),
            "run": common["run"].astype(int),
            "self_ipu_id": common["event_id"].astype(str),
            "selected_other_ipu_id": partners["selected_other_ipu_id"].astype(str),
            "self_onset_s": common["t_onset"].astype(float),
            "self_offset_s": common["t_offset"].astype(float),
            "other_onset_s": partners["other_onset_s"].astype(float),
            "other_offset_s": partners["other_offset_s"].astype(float),
            "latency_s": common["latency"].astype(float),
            "time_within_run": common["time_within_run"].astype(float),
            "run_progression_numeric": common["run"].astype(int),
            "self_syllable_count": common["syllables"].astype(float),
            "other_syllable_count": partners["other_syllable_count"].astype(float),
            "self_duration_s": common["duration_s"].astype(float),
            "other_duration_s": partners["other_duration_s"].astype(float),
            "self_rate": common["self_rate"].astype(float),
            "other_rate": partners["other_rate_reconstructed"].astype(float),
        }
    )
    table["within_run_event_order"] = (
        table.groupby(
            ["self_participant_id", "dyad_id", "task", "run"], sort=False
        ).cumcount()
        + 1
    )
    table["latency_class"] = latency_class(table["latency_s"])
    table = add_within_between_partner_rate(table)
    table, lag2_audit = add_sequence_lag2(table, events)
    table = add_partner_occupancy(table, annotations)
    table = table.loc[:, list(CANONICAL_COLUMNS)]
    validation = validate_canonical_metadata(
        table,
        submitted_event_ids=submitted_selection["event_id"].astype(str).tolist(),
        config=config,
        lag2_audit=lag2_audit,
    )
    return CanonicalMetadataResult(
        table=table,
        trial_counts=build_trial_counts(table),
        validation_summary=validation,
        data_dictionary=build_data_dictionary(),
    )


def validate_canonical_metadata(
    table: pd.DataFrame,
    *,
    submitted_event_ids: Sequence[str],
    config: RevisionConfig,
    lag2_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail closed on every frozen sample and integrity assertion."""
    revision = config.revision
    expected = revision["population"]
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    check(
        tuple(table.columns) == CANONICAL_COLUMNS,
        "Canonical columns or order differ from specification.",
    )
    check(
        "duration_s" not in table.columns, "Ambiguous duration_s alias is prohibited."
    )
    forbidden = [
        column
        for column in table.columns
        if any(token in column.casefold() for token in FORBIDDEN_COLUMN_TOKENS)
    ]
    check(not forbidden, f"Forbidden EEG/outcome/model columns present: {forbidden}")
    check(table["event_id"].is_unique, "event_id is not unique.")
    check(
        not table.duplicated(["self_participant_id", "event_id"]).any(),
        "Duplicated participant-event rows found.",
    )
    check(
        len(table) == expected["common_case"]["observations"],
        "Common-case row count differs.",
    )
    check(
        table["self_participant_id"].nunique()
        == expected["common_case"]["participants"],
        "Participant count differs.",
    )
    check(
        table["dyad_id"].nunique() == expected["common_case"]["dyads"],
        "Dyad count differs.",
    )
    class_counts = table["latency_class"].value_counts().to_dict()
    for label, expected_count in (
        ("positive_latency", expected["latency_subsets"]["positive"]["observations"]),
        ("negative_latency", expected["latency_subsets"]["negative"]["observations"]),
        ("zero_latency", expected["latency_subsets"]["zero"]["observations"]),
    ):
        check(class_counts.get(label, 0) == expected_count, f"{label} count differs.")

    nonnullable = [
        column for column in CANONICAL_COLUMNS if not column.startswith("lag2_")
    ]
    check(
        not table[nonnullable].isna().any().any(), "Unexpected missing required values."
    )
    check(
        (table["self_participant_id"] != table["partner_participant_id"]).all(),
        "Self and partner identities are not distinct.",
    )
    partner_relative_offset = table["other_offset_s"] - table["self_onset_s"]
    check(
        (
            (partner_relative_offset >= -1.0 - TIME_ATOL_S)
            & (partner_relative_offset < 1.0)
        ).all(),
        "Selected partner offset violates the frozen window.",
    )
    check(
        (table["self_duration_s"] >= 0.3 - TIME_ATOL_S).all(), "Self IPU below 300 ms."
    )
    check(
        (table["other_duration_s"] >= 0.3 - TIME_ATOL_S).all(),
        "Partner IPU below 300 ms.",
    )
    check((table["self_syllable_count"] >= 3).all(), "Self IPU below three syllables.")
    check(
        (table["other_syllable_count"] >= 3).all(), "Partner IPU below three syllables."
    )
    check(
        np.allclose(
            table["self_rate"],
            table["self_syllable_count"] / table["self_duration_s"],
            rtol=RATE_RTOL,
            atol=RATE_ATOL,
        ),
        "Self rate does not reconstruct from count/duration.",
    )
    check(
        np.allclose(
            table["other_rate"],
            table["other_syllable_count"] / table["other_duration_s"],
            rtol=RATE_RTOL,
            atol=RATE_ATOL,
        ),
        "Partner rate does not reconstruct from count/duration.",
    )
    check(
        np.allclose(
            table["latency_s"],
            table["self_onset_s"] - table["other_offset_s"],
            rtol=0.0,
            atol=TIME_ATOL_S,
        ),
        "Latency does not reconstruct from self onset and partner offset.",
    )
    check(
        table["event_id"].tolist() == list(submitted_event_ids),
        "Event-ID sequence changed.",
    )
    sorted_ids = table.sort_values(
        ["self_participant_id", "run", "self_onset_s", "event_id"], kind="mergesort"
    )["event_id"].tolist()
    check(
        sorted_ids == table["event_id"].tolist(),
        "Canonical ordering is not deterministic.",
    )

    within_means = (
        table.groupby("self_participant_id")["other_rate_within"].mean().abs()
    )
    check(
        float(within_means.max()) < 1e-12,
        "Within-participant partner rates are not centered.",
    )
    between_unique = table.groupby("self_participant_id")["other_rate_between"].nunique(
        dropna=False
    )
    check(
        (between_unique == 1).all(),
        "Between-participant component varies within participant.",
    )
    reconstructed = (
        table["other_rate_within"]
        + table["other_rate_between"]
        + table["grand_mean_other_rate"]
    )
    check(
        np.allclose(reconstructed, table["other_rate"], rtol=RATE_RTOL, atol=RATE_ATOL),
        "Within-between components do not reconstruct partner rate.",
    )
    retained_lag = table["lag2_available"]
    check(
        (table.loc[retained_lag, "lag2_offset_to_self_onset_s"] > 0.0).all(),
        "A retained lag-2 IPU did not end strictly before self onset.",
    )
    check(
        table.loc[retained_lag, "lag2_other_event_id"].notna().all(),
        "An available lag-2 row lacks its event ID.",
    )
    check(
        (
            table.loc[retained_lag, "lag2_other_event_id"]
            != table.loc[retained_lag, "selected_other_ipu_id"]
        ).all(),
        "A lag-2 IPU reused the selected adjacent IPU.",
    )
    check(
        table["partner_speech_occupancy_pre"].between(0.0, 1.0).all(),
        "Occupancy outside [0, 1].",
    )
    check(
        table["partner_speech_duration_pre_s"].between(0.0, 2.0).all(),
        "Partner speech duration outside [0, 2] seconds.",
    )
    if failures:
        raise RevisionConfigError(
            "Canonical metadata validation failed:\n- " + "\n- ".join(failures)
        )

    event_ids = table["event_id"].astype(str).tolist()
    occupancy = table["partner_speech_occupancy_pre"].astype(float)
    lag_distance = table.loc[retained_lag, "lag2_offset_to_self_onset_s"].astype(float)
    return {
        "status": "ok",
        "validation_checks": [
            "frozen_counts",
            "unique_event_ids",
            "same_context_distinct_speakers",
            "partner_offset_window",
            "ipu_thresholds",
            "rate_reconstruction",
            "latency_reconstruction",
            "submitted_event_sequence",
            "deterministic_order",
            "within_between_reconstruction",
            "lag2_strictly_before_self_onset",
            "occupancy_bounds_and_interval_union",
            "forbidden_column_scan",
        ],
        "counts": {
            "observations": int(len(table)),
            "participants": int(table["self_participant_id"].nunique()),
            "dyads": int(table["dyad_id"].nunique()),
            "latency_classes": {key: int(value) for key, value in class_counts.items()},
        },
        "hashes": {
            "ordered_event_ids_sha256": ordered_id_hash(event_ids),
            "event_id_set_sha256": event_id_set_hash(event_ids),
            "canonical_table_sha256": canonical_table_hash(table),
            "canonical_table_hash_serialization": "UTF-8 CSV; fixed column order; %.17g floats; <NA> missing",
        },
        "within_between": {
            "grand_mean_definition": "unweighted_mean_of_participant_specific_means",
            "grand_mean_other_rate": float(table["grand_mean_other_rate"].iloc[0]),
            "maximum_absolute_participant_within_mean": float(within_means.max()),
            "standardised_columns_generated": False,
            "standardisation_deferred_to_design_matrix": True,
        },
        "lag2": {
            **dict(lag2_audit),
            "minimum_retained_offset_to_self_onset_s": float(lag_distance.min())
            if len(lag_distance)
            else None,
            "all_retained_strictly_before_self_onset": True,
        },
        "occupancy": {
            "minimum": float(occupancy.min()),
            "maximum": float(occupancy.max()),
            "duration_minimum_s": float(table["partner_speech_duration_pre_s"].min()),
            "duration_maximum_s": float(table["partner_speech_duration_pre_s"].max()),
            "window": "[self_onset-2.0, self_onset)",
            "post_onset_information_used": False,
        },
        "anomalies": [],
        "warnings": [PAUSE_PROVENANCE_WARNING],
    }


def build_trial_counts(table: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for dimension, columns in (
        ("participant", ["self_participant_id"]),
        ("dyad", ["dyad_id"]),
        ("run", ["run"]),
    ):
        counts = (
            table.groupby(columns, sort=True).size().rename("trial_count").reset_index()
        )
        counts.insert(0, "dimension", dimension)
        counts["group_id"] = counts[columns].astype(str).agg("|".join, axis=1)
        frames.append(counts[["dimension", "group_id", "trial_count"]])
    return pd.concat(frames, ignore_index=True)


def build_data_dictionary() -> dict[str, Any]:
    """Return privacy-minimised definitions for every canonical column."""
    source = {
        "event_id": ("identifier", "none", "Stable submitted self-event identifier."),
        "self_participant_id": (
            "identifier",
            "none",
            "Pseudonymous responding participant identifier.",
        ),
        "partner_participant_id": (
            "identifier",
            "none",
            "Pseudonymous selected partner identifier.",
        ),
        "dyad_id": ("identifier", "none", "Pseudonymous dyad identifier."),
        "task": ("identifier", "none", "Task label."),
        "run": ("identifier", "none", "Run label represented as an integer."),
        "within_run_event_order": (
            "derived",
            "ordinal",
            "One-based self-event order within participant, dyad, task, and run.",
        ),
        "self_ipu_id": (
            "renamed",
            "none",
            "Alias of event_id identifying the self IPU explicitly.",
        ),
        "selected_other_ipu_id": (
            "derived",
            "none",
            "Stable canonical event ID of the nearest eligible selected partner IPU.",
        ),
        "self_onset_s": ("renamed", "seconds", "Canonical self-IPU onset."),
        "self_offset_s": ("renamed", "seconds", "Canonical self-IPU offset."),
        "other_onset_s": ("derived", "seconds", "Selected partner-IPU onset."),
        "other_offset_s": ("derived", "seconds", "Selected partner-IPU offset."),
        "latency_s": (
            "renamed",
            "seconds",
            "Self onset minus selected partner offset.",
        ),
        "latency_class": (
            "derived",
            "category",
            "Positive, negative, or zero latency.",
        ),
        "time_within_run": (
            "source",
            "proportion",
            "Submitted normalized time within run.",
        ),
        "run_progression_numeric": (
            "derived",
            "integer",
            "Explicit numeric run progression.",
        ),
        "self_syllable_count": ("renamed", "syllables", "Self-IPU syllable count."),
        "other_syllable_count": (
            "derived",
            "syllables",
            "Selected partner-IPU syllable count.",
        ),
        "self_duration_s": (
            "renamed",
            "seconds",
            "Self-IPU offset minus onset; explicit alias of submitted duration_s.",
        ),
        "other_duration_s": (
            "derived",
            "seconds",
            "Selected partner-IPU offset minus onset.",
        ),
        "self_rate": (
            "source",
            "syllables/second",
            "Self syllable count divided by self duration.",
        ),
        "other_rate": (
            "derived",
            "syllables/second",
            "Selected partner syllable count divided by partner duration.",
        ),
        "participant_mean_other_rate": (
            "derived",
            "syllables/second",
            "Trial-weighted mean partner rate for responding participant.",
        ),
        "grand_mean_other_rate": (
            "derived",
            "syllables/second",
            "Unweighted mean of 30 participant-specific partner-rate means.",
        ),
        "other_rate_within": (
            "derived",
            "syllables/second",
            "Other rate minus responding-participant mean.",
        ),
        "other_rate_between": (
            "derived",
            "syllables/second",
            "Participant mean partner rate minus unweighted grand mean.",
        ),
        "lag2_other_event_id": (
            "control",
            "none",
            "Sequence predecessor ID when it ends strictly before self onset.",
        ),
        "lag2_other_rate": (
            "control",
            "syllables/second",
            "Rate of available sequence-predecessor partner IPU.",
        ),
        "lag2_other_duration_s": (
            "control",
            "seconds",
            "Duration of available sequence-predecessor partner IPU.",
        ),
        "lag2_other_syllable_count": (
            "control",
            "syllables",
            "Syllable count of available sequence predecessor.",
        ),
        "lag2_offset_to_self_onset_s": (
            "control",
            "seconds",
            "Self onset minus lag-2 partner offset; positive when retained.",
        ),
        "lag2_available": (
            "control",
            "boolean",
            "Whether a valid completed sequence predecessor is available.",
        ),
        "lag2_timing_violation": (
            "control",
            "boolean",
            "Sequence predecessor existed but did not end strictly before self onset.",
        ),
        "partner_speech_duration_pre_s": (
            "control",
            "seconds",
            "Union duration of all partner speech in [self onset-2, self onset).",
        ),
        "partner_speech_occupancy_pre": (
            "control",
            "proportion",
            "Partner speech union duration divided by 2 seconds.",
        ),
        "partner_ipu_count_pre": (
            "control",
            "count",
            "Number of source partner IPUs intersecting the pre-onset window before merging.",
        ),
        "partner_speech_present_at_self_onset": (
            "control",
            "boolean",
            "Partner interval contains self onset under [start, end) convention.",
        ),
    }
    columns = {
        column: {"category": category, "unit": unit, "definition": definition}
        for column, (category, unit, definition) in source.items()
    }
    return {
        "schema_version": "1.0.0",
        "columns": columns,
        "unavailable_provenance_facts": [
            "Whether upstream IPU construction used a 200-ms pause threshold is undocumented."
        ],
        "privacy": {
            "pseudonymous_identifiers_only": True,
            "excluded_content": [
                "names",
                "contact_information",
                "transcripts",
                "utterance_text",
                "audio",
                "EEG",
            ],
        },
    }


def write_canonical_outputs(
    result: CanonicalMetadataResult,
    output_paths: Mapping[str, Path],
) -> None:
    """Write every generated file without overwriting and clean partial outputs."""
    required = {
        "canonical_metadata.parquet",
        "canonical_metadata.csv",
        "validation_summary.json",
        "trial_counts.csv",
        "data_dictionary.json",
    }
    if set(output_paths) != required:
        raise RevisionConfigError(
            f"Unexpected canonical output plan: {sorted(output_paths)}"
        )
    created: list[Path] = []
    temporary: list[Path] = []
    try:
        for logical_name, destination in output_paths.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temp = destination.parent / f".{destination.name}.building-{os.getpid()}"
            if destination.exists() or temp.exists():
                raise RevisionConfigError(
                    f"Refusing to overwrite canonical output: {destination}"
                )
            temporary.append(temp)
            if logical_name.endswith(".parquet"):
                write_parquet_dataframe(result.table, temp)
            elif logical_name == "canonical_metadata.csv":
                temp.write_bytes(canonical_table_bytes(result.table))
            elif logical_name == "trial_counts.csv":
                result.trial_counts.to_csv(temp, index=False, lineterminator="\n")
            elif logical_name == "validation_summary.json":
                temp.write_text(
                    json.dumps(result.validation_summary, indent=2, sort_keys=True)
                    + "\n",
                    encoding="utf-8",
                )
            elif logical_name == "data_dictionary.json":
                temp.write_text(
                    json.dumps(result.data_dictionary, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            os.link(temp, destination)
            created.append(destination)
            temp.unlink()
        temporary.clear()
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
