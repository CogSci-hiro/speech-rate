"""Protected metadata for the minimum self-rate production follow-ups."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from rate.config import load_yaml_config
from rate.revision.config import RevisionConfigError, configuration_hash, load_cercor_revision_config
from rate.revision.crossed_alignment import default_input_paths, interval_union_occupancy
from rate.revision.metadata import event_id_set_hash, ordered_id_hash
from rate.revision.paths import RevisionOutputGuard

CONFIG_PATH = Path("config/cercor_self_rate_production_followups_2026.yaml")
CONFIG_SHA256 = "e40a97458840f62e1bdbefd7883e5766f184f4773407765bcde732199ca1b630"
EXPECTED_ROWS = 4747
EXPECTED_ORDERED_IDS_SHA256 = "7b9693f70d9461cc5ab129e5a929835a2e4e3571abdd7b2e68ae6d64829fbdd6"


def load_followup_config(path: Path | str = CONFIG_PATH) -> Mapping[str, Any]:
    payload = load_yaml_config(Path(path).resolve())
    if set(payload) != {"cercor_self_rate_production_followups_2026"}:
        raise RevisionConfigError("Self-rate follow-up configuration root changed.")
    actual = configuration_hash(payload)
    if actual != CONFIG_SHA256:
        raise RevisionConfigError(f"Self-rate follow-up configuration hash changed: {actual}.")
    return payload["cercor_self_rate_production_followups_2026"]


def preparation_identity() -> str:
    payload = json.dumps({"analysis": "self_rate_production_followups_preparation", "config": CONFIG_SHA256, "sample": EXPECTED_ORDERED_IDS_SHA256}, separators=(",", ":"), sort_keys=True)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    return f"self-rate-production-followups-preparation__common-case-4747__metadata-only__development__cfg-{CONFIG_SHA256[:12]}__run-{digest}"


def preparation_root(base_config_path: Path | str = "config/cercor_revision_2026.yaml") -> Path:
    base = load_cercor_revision_config(base_config_path)
    return RevisionOutputGuard.from_config(base).resolve_relative(Path("development_only") / preparation_identity(), must_not_exist=False)


def preparation_outputs(root: Path) -> dict[str, Path]:
    identity = preparation_identity()
    names = ("within_between_metadata.parquet", "prospective_metadata.parquet", "previous_self_selection.parquet", "metadata_audit.json")
    outputs = {name: root / "outputs" / f"{identity}__{name}" for name in names}
    outputs["manifest"] = root / "manifests" / f"{identity}__preparation_manifest.json"
    return outputs


def _scale(table: pd.DataFrame, columns: Sequence[str]) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    result = table.copy()
    constants: dict[str, Any] = {}
    for column in columns:
        values = result[column].to_numpy(float)
        mean, sd = float(values.mean()), float(values.std(ddof=0))
        if not np.isfinite(values).all() or not np.isfinite(sd) or sd <= 0.0:
            raise RevisionConfigError(f"Cannot scale follow-up predictor {column}.")
        result[column] = (values - mean) / sd
        constants[column] = {"mean": mean, "standard_deviation": sd, "ddof": 0}
    return result, constants


def _design_audit(table: pd.DataFrame, full: Sequence[str], reduced: Sequence[str]) -> Mapping[str, Any]:
    full_matrix = np.column_stack([np.ones(len(table)), *[table[name].to_numpy(float) for name in full]])
    reduced_matrix = np.column_stack([np.ones(len(table)), *[table[name].to_numpy(float) for name in reduced]])
    full_rank, reduced_rank = int(np.linalg.matrix_rank(full_matrix)), int(np.linalg.matrix_rank(reduced_matrix))
    if full_rank != full_matrix.shape[1] or reduced_rank != reduced_matrix.shape[1]:
        raise RevisionConfigError("Follow-up fixed-effect design is rank deficient.")
    return {"full_columns": ["Intercept", *full], "full_rank": full_rank, "full_condition_number": float(np.linalg.cond(full_matrix)), "reduced_columns": ["Intercept", *reduced], "reduced_rank": reduced_rank, "reduced_condition_number": float(np.linalg.cond(reduced_matrix))}


def prepare_within_between(canonical: pd.DataFrame) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    if len(canonical) != EXPECTED_ROWS or ordered_id_hash(canonical["event_id"].astype(str)) != EXPECTED_ORDERED_IDS_SHA256:
        raise RevisionConfigError("Original cohort identity changed.")
    table = canonical[["event_id", "self_participant_id", "dyad_id", "task", "run", "self_onset_s", "self_rate", "self_duration_s", "latency_s", "time_within_run", "run_progression_numeric"]].rename(columns={"self_participant_id": "subject_id", "self_onset_s": "self_ipu_onset", "latency_s": "latency", "run_progression_numeric": "run_numeric"}).copy()
    means = table.groupby("subject_id", sort=False)["self_rate"].transform("mean")
    table["self_rate_between"] = means
    table["self_rate_within"] = table["self_rate"] - means
    reconstruction_error = float(np.max(np.abs(table["self_rate"] - (table["self_rate_within"] + table["self_rate_between"]))))
    centering = table.groupby("subject_id", sort=False)["self_rate_within"].mean().abs()
    if reconstruction_error > 1e-12 or float(centering.max()) > 1e-12:
        raise RevisionConfigError("Within-between self-rate decomposition failed.")
    table["run"] = table["run_numeric"].to_numpy(float)
    scaled = ("self_rate_within", "self_rate_between", "self_duration_s", "latency", "time_within_run")
    table, constants = _scale(table, scaled)
    full = (*scaled, "run")
    reduced = ("self_rate_between", "self_duration_s", "latency", "time_within_run", "run")
    audit = {"rows": len(table), "participants": int(table["subject_id"].nunique()), "dyads": int(table["dyad_id"].nunique()), "ordered_event_ids_sha256": ordered_id_hash(table["event_id"].astype(str)), "event_id_set_sha256": event_id_set_hash(table["event_id"].astype(str)), "reconstruction_max_abs_error": reconstruction_error, "maximum_absolute_participant_within_mean": float(centering.max()), "scaling": constants, "run_standardized": False, "design": _design_audit(table, full, reduced)}
    return table.reset_index(drop=True), audit


def prepare_prospective_specificity(canonical: pd.DataFrame, annotations: pd.DataFrame, source_inventory: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, Mapping[str, Any]]:
    if len(canonical) != EXPECTED_ROWS or ordered_id_hash(canonical["event_id"].astype(str)) != EXPECTED_ORDERED_IDS_SHA256:
        raise RevisionConfigError("Original cohort identity changed.")
    sources = source_inventory[["dyad_id", "subject_id", "task", "run", "source_continuous_path"]].rename(columns={"subject_id": "self_participant_id", "source_continuous_path": "source_recording"})
    targets = canonical.merge(sources, on=["dyad_id", "self_participant_id", "task", "run"], how="left", validate="many_to_one")
    if targets["source_recording"].isna().any():
        raise RevisionConfigError("A target lacks a source recording.")
    groups = {(str(k[0]), str(k[1]), str(k[2]), int(k[3])): g.sort_values(["t_offset", "source_annotation_id"], kind="mergesort") for k, g in annotations.groupby(["dyad_id", "subject_id", "task", "run"], sort=False)}
    records: list[dict[str, Any]] = []
    for row in targets.itertuples(index=False):
        key = (str(row.dyad_id), str(row.self_participant_id), str(row.task), int(row.run))
        group = groups.get(key, pd.DataFrame())
        positive = group.loc[np.isfinite(group.get("duration_s", pd.Series(dtype=float))) & (group.get("duration_s", pd.Series(dtype=float)) > 0.0)] if len(group) else group
        eligible = positive.loc[(positive["duration_s"] >= 0.3) & (positive["syllables"] >= 3) & np.isfinite(positive["syllables"])] if len(positive) else positive
        prior = eligible.loc[eligible["t_offset"] < float(row.self_onset_s)] if len(eligible) else eligible
        selected = None
        if len(prior):
            latest = float(prior["t_offset"].max())
            selected = prior.loc[np.isclose(prior["t_offset"], latest, rtol=0.0, atol=1e-12)].sort_values("source_annotation_id", kind="mergesort").iloc[0]
        intervals = positive[["t_onset", "t_offset"]].to_numpy(float) if len(positive) else np.empty((0, 2))
        occupancy = interval_union_occupancy(intervals, start=float(row.self_onset_s) - 2.0, end=float(row.self_onset_s)) / 2.0
        record = {"event_id": str(row.event_id), "source_recording": str(row.source_recording), "previous_self_available": selected is not None, "exclusion_reason": None if selected is not None else "no_prior_rate_eligible_self_ipu", "self_speech_occupancy_raw": float(occupancy)}
        if selected is not None:
            gap = float(row.self_onset_s) - float(selected["t_offset"])
            rate = float(selected["syllables"]) / float(selected["duration_s"])
            if not np.isfinite(rate) or gap <= 0.0:
                raise RevisionConfigError("Selected previous-self timing or rate is invalid.")
            record |= {"previous_self_id": str(selected["source_annotation_id"]), "previous_self_onset_s": float(selected["t_onset"]), "previous_self_offset_s": float(selected["t_offset"]), "previous_self_duration_s": float(selected["duration_s"]), "previous_self_syllables": float(selected["syllables"]), "previous_self_rate_raw": rate, "previous_self_gap_s_raw": gap}
        records.append(record)
    selection = pd.DataFrame.from_records(records)
    complete = targets.merge(selection.loc[selection["previous_self_available"]], on=["event_id", "source_recording"], how="inner", validate="one_to_one")
    table = complete[["event_id", "self_participant_id", "dyad_id", "task", "run", "self_onset_s", "self_rate", "self_duration_s", "latency_s", "time_within_run", "run_progression_numeric", "source_recording", "previous_self_id", "previous_self_onset_s", "previous_self_offset_s", "previous_self_rate_raw", "previous_self_gap_s_raw", "self_speech_occupancy_raw"]].rename(columns={"self_participant_id": "subject_id", "self_onset_s": "self_ipu_onset", "latency_s": "latency", "run_progression_numeric": "run_numeric", "previous_self_rate_raw": "previous_self_rate", "previous_self_gap_s_raw": "previous_self_gap_s", "self_speech_occupancy_raw": "self_speech_occupancy"}).copy()
    table["run"] = table["run_numeric"].to_numpy(float)
    for source, prefix in (("self_rate", "self_rate"), ("previous_self_rate", "previous_self_rate")):
        means = table.groupby("subject_id", sort=False)[source].transform("mean")
        table[f"{prefix}_between"] = means
        table[f"{prefix}_within"] = table[source] - means
        if float(table.groupby("subject_id", sort=False)[f"{prefix}_within"].mean().abs().max()) > 1e-12:
            raise RevisionConfigError(f"Within-participant centering failed for {source}.")
    scaled = ("self_rate_within", "self_rate_between", "previous_self_rate_within", "previous_self_rate_between", "self_duration_s", "latency", "time_within_run", "previous_self_gap_s", "self_speech_occupancy")
    table, constants = _scale(table, scaled)
    full = (*scaled, "run")
    reduced = tuple(name for name in full if name != "self_rate_within")
    audit = {"original_rows": EXPECTED_ROWS, "complete_case_rows": len(table), "excluded_rows": EXPECTED_ROWS - len(table), "exclusion_counts": selection["exclusion_reason"].fillna("retained").value_counts().to_dict(), "participants": int(table["subject_id"].nunique()), "dyads": int(table["dyad_id"].nunique()), "ordered_event_ids_sha256": ordered_id_hash(table["event_id"].astype(str)), "event_id_set_sha256": event_id_set_hash(table["event_id"].astype(str)), "source_recordings": int(table[["subject_id", "source_recording"]].drop_duplicates().shape[0]), "strictly_positive_gap": bool((complete["previous_self_gap_s_raw"] > 0).all()), "gap_raw_s": {"minimum": float(complete["previous_self_gap_s_raw"].min()), "median": float(complete["previous_self_gap_s_raw"].median()), "maximum": float(complete["previous_self_gap_s_raw"].max())}, "occupancy_raw": {"minimum": float(complete["self_speech_occupancy_raw"].min()), "median": float(complete["self_speech_occupancy_raw"].median()), "maximum": float(complete["self_speech_occupancy_raw"].max())}, "scaling": constants, "run_standardized": False, "design": _design_audit(table, full, reduced)}
    return table.reset_index(drop=True), selection.reset_index(drop=True), audit
