"""Protected preparation and provenance for the Step 6 behavioural gatekeeper."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from rate.revision.config import (
    REVISION_ID,
    RevisionConfig,
    RevisionConfigError,
    configuration_hash,
)
from rate.revision.metadata import (
    canonical_table_hash,
    event_id_set_hash,
    ordered_id_hash,
)
from rate.revision.paths import atomic_write_bytes
from rate.revision.provenance import get_package_versions, get_r_version

EXPECTED_CANONICAL_TABLE_SHA256 = (
    "ebf775528aa57a5450f4faf0da0f0570c8d04a9a93804e62989650cef99f3478"
)
EXPECTED_ORDERED_EVENT_IDS_SHA256 = (
    "7b9693f70d9461cc5ab129e5a929835a2e4e3571abdd7b2e68ae6d64829fbdd6"
)
EXPECTED_EVENT_ID_SET_SHA256 = (
    "43ead6bcc47a342e6ad71d4a12b04d1c7050c0c82ed601dda223260c197c7ce2"
)
EXPECTED_PRODUCER_CONFIG_SHA256 = (
    "d7082225dc85c8b88b59e2d33a392efb2e8380634d4860215876752706b27759"
)
EXPECTED_CURRENT_CONFIG_SHA256 = (
    "026bab8f4550a586cfbb1bc6d058417e04796fe8b18d202607f3866364ed7b49"
)
EXPECTED_PRIMARY_ROWS = 4747
EXPECTED_LAG2_ROWS = 4642
EXPECTED_PARTICIPANTS = 30
EXPECTED_DYADS = 15

ANALYSIS_COLUMNS = (
    "event_id",
    "self_participant_id",
    "dyad_id",
    "self_rate",
    "other_rate",
    "other_rate_within",
    "other_rate_between",
    "latency_s",
    "time_within_run",
    "run_progression_numeric",
    "self_duration_s",
    "lag2_other_rate",
    "lag2_available",
    "lag2_timing_violation",
    "lag2_offset_to_self_onset_s",
)


@dataclass(frozen=True)
class BehaviouralPreparedData:
    """Validated model table and result-independent row provenance."""

    table: pd.DataFrame
    row_identities: Mapping[str, Any]


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _zscore(values: pd.Series) -> pd.Series:
    numeric = values.astype(float)
    scale = float(numeric.std(ddof=0))
    if not np.isfinite(scale) or scale <= 0:
        raise RevisionConfigError("Cannot standardize a constant or non-finite column.")
    return (numeric - float(numeric.mean())) / scale


def prepare_behavioural_data(
    canonical: pd.DataFrame, config: RevisionConfig
) -> BehaviouralPreparedData:
    """Validate the frozen table and derive only prospectively specified columns."""
    if config.config_hash != EXPECTED_CURRENT_CONFIG_SHA256:
        raise RevisionConfigError(
            "Behavioural execution requires configuration "
            f"{EXPECTED_CURRENT_CONFIG_SHA256}; got {config.config_hash}."
        )
    missing = sorted(set(ANALYSIS_COLUMNS).difference(canonical.columns))
    if missing:
        raise RevisionConfigError(
            f"Canonical metadata lacks behavioural columns: {missing}."
        )
    if canonical_table_hash(canonical) != EXPECTED_CANONICAL_TABLE_SHA256:
        raise RevisionConfigError(
            "Canonical table hash does not match the frozen input."
        )

    event_ids = canonical["event_id"].astype(str).tolist()
    ordered_hash = ordered_id_hash(event_ids)
    set_hash = event_id_set_hash(event_ids)
    if ordered_hash != EXPECTED_ORDERED_EVENT_IDS_SHA256:
        raise RevisionConfigError("Canonical ordered event-ID hash mismatch.")
    if set_hash != EXPECTED_EVENT_ID_SET_SHA256:
        raise RevisionConfigError("Canonical event-ID set hash mismatch.")
    if len(canonical) != EXPECTED_PRIMARY_ROWS:
        raise RevisionConfigError(
            f"Primary behavioural sample has {len(canonical)} rows, not 4,747."
        )
    if canonical["event_id"].duplicated().any():
        raise RevisionConfigError("Canonical behavioural event IDs are not unique.")

    table = canonical.loc[:, ANALYSIS_COLUMNS].copy()
    table = table.rename(
        columns={
            "self_participant_id": "subject_id",
            "latency_s": "latency",
            "run_progression_numeric": "run",
            "self_duration_s": "duration_s",
            "lag2_other_rate": "other_rate_lag2",
        }
    )
    table["subject_id"] = table["subject_id"].astype(str)
    table["dyad_id"] = table["dyad_id"].astype(str)
    if table["subject_id"].nunique() != EXPECTED_PARTICIPANTS:
        raise RevisionConfigError("Primary sample does not contain 30 participants.")
    if table["dyad_id"].nunique() != EXPECTED_DYADS:
        raise RevisionConfigError("Primary sample does not contain 15 dyads.")

    required_primary = [
        "self_rate",
        "other_rate_within",
        "other_rate_between",
        "latency",
        "time_within_run",
        "run",
        "duration_s",
    ]
    if not np.isfinite(table[required_primary].to_numpy(dtype=float)).all():
        raise RevisionConfigError(
            "Primary behavioural variables contain missing/non-finite values."
        )
    if bool(table["lag2_timing_violation"].any()):
        raise RevisionConfigError(
            "Canonical metadata contains a lag-2 timing violation."
        )

    available = table["lag2_available"].astype(bool)
    if int(available.sum()) != EXPECTED_LAG2_ROWS:
        raise RevisionConfigError(
            f"Lag-2-complete sample has {int(available.sum())} rows, not 4,642."
        )
    if table.loc[available, "other_rate_lag2"].isna().any():
        raise RevisionConfigError("Available lag-2 rows contain missing lag-2 rates.")
    if table.loc[~available, "other_rate_lag2"].notna().any():
        raise RevisionConfigError(
            "Unavailable lag-2 rows contain populated lag-2 rates."
        )
    if not bool((table.loc[available, "lag2_offset_to_self_onset_s"] > 0).all()):
        raise RevisionConfigError(
            "A retained lag-2 IPU did not end strictly before self onset."
        )

    joint = table.loc[available]
    participant_means = joint.groupby("subject_id", sort=True)["other_rate_lag2"].mean()
    if len(participant_means) != EXPECTED_PARTICIPANTS:
        raise RevisionConfigError("Lag-2 sample does not retain all 30 participants.")
    grand_mean = float(participant_means.mean())
    table["participant_mean_other_rate_lag2"] = table["subject_id"].map(
        participant_means
    )
    table["grand_mean_other_rate_lag2"] = grand_mean
    table["other_rate_lag2_within"] = (
        table["other_rate_lag2"] - table["participant_mean_other_rate_lag2"]
    )
    table["other_rate_lag2_between"] = (
        table["participant_mean_other_rate_lag2"] - grand_mean
    )
    table["self_rate_z"] = _zscore(table["self_rate"])
    table["other_rate_within_z"] = _zscore(table["other_rate_within"])

    joint_within_means = (
        table.loc[available]
        .groupby("subject_id", sort=True)["other_rate_lag2_within"]
        .mean()
    )
    if float(joint_within_means.abs().max()) > 1e-12:
        raise RevisionConfigError(
            "Lag-2 within-participant centering failed validation."
        )

    primary_ids = table["event_id"].astype(str).tolist()
    joint_ids = table.loc[available, "event_id"].astype(str).tolist()
    missing_ids = table.loc[~available, "event_id"].astype(str).tolist()
    row_identities = {
        "canonical_table_sha256": EXPECTED_CANONICAL_TABLE_SHA256,
        "primary": {
            "rows": len(primary_ids),
            "ordered_event_ids_sha256": ordered_id_hash(primary_ids),
            "event_id_set_sha256": event_id_set_hash(primary_ids),
            "event_ids": primary_ids,
            "models": [
                "primary_full",
                "primary_reduced",
                "duration_adjusted_legacy_sensitivity",
                "primary_standardized_refit",
            ],
            "missingness_by_required_variable": {
                column: int(table[column].isna().sum()) for column in required_primary
            },
        },
        "joint_lag2_complete": {
            "rows": len(joint_ids),
            "ordered_event_ids_sha256": ordered_id_hash(joint_ids),
            "event_id_set_sha256": event_id_set_hash(joint_ids),
            "event_ids": joint_ids,
            "models": ["joint_full", "joint_reduced"],
        },
        "excluded_from_joint": {
            "reason": "lag2_unavailable_no_imputation",
            "rows": len(missing_ids),
            "event_ids": missing_ids,
        },
        "lag2": {
            "retained_all_strictly_before_self_onset": True,
            "minimum_offset_to_self_onset_s": float(
                table.loc[available, "lag2_offset_to_self_onset_s"].min()
            ),
            "timing_violations": int(table["lag2_timing_violation"].sum()),
        },
    }
    return BehaviouralPreparedData(table=table, row_identities=row_identities)


def _metadata_semantics(revision: Mapping[str, Any]) -> dict[str, Any]:
    behavioural = revision["behavioural"]
    local = behavioural["local_specificity"]
    local_keys = (
        "amendment",
        "partner_pool",
        "canonical_minimum_duration_s",
        "canonical_minimum_syllables",
        "sequence_order_by",
        "selected_adjacent_anchor",
        "selection",
        "never_cross_boundaries",
        "never_reuse_selected_adjacent_ipu",
        "additional_time_window_s",
        "require_candidate_offset_strictly_before_self_onset",
        "timing_violation_action",
        "predictor",
        "predictor_name",
        "missing_lag2_action",
        "centering",
    )
    return {
        "population": copy.deepcopy(revision["population"]),
        "events": copy.deepcopy(revision["events"]),
        "behavioural_common_case_observations": behavioural["common_case_observations"],
        "behavioural_centering": copy.deepcopy(behavioural["centering"]),
        "behavioural_local_specificity_metadata": {
            key: copy.deepcopy(local[key]) for key in local_keys
        },
        "partner_overlap_controls": copy.deepcopy(revision["partner_overlap_controls"]),
    }


def _pre_amendment_behavioural_semantics(
    revision: Mapping[str, Any],
) -> dict[str, Any]:
    behavioural = copy.deepcopy(dict(revision["behavioural"]))
    for key in (
        "inference_controls_amendment",
        "optimiser",
        "convergence",
        "singularity",
    ):
        behavioural.pop(key, None)
    reporting = behavioural["reporting"]
    for key in (
        "confirmatory_inference",
        "coefficient_table_inference",
        "diagnostics_detail",
    ):
        reporting.pop(key, None)
    local = behavioural["local_specificity"]
    for key in (
        "standalone_adjacent_or_lag2_models",
        "joint_formula",
        "comparison_sample_observations",
        "incremental_marginal_r2",
    ):
        local.pop(key, None)
    return behavioural


def _changed_paths(left: Any, right: Any, prefix: str = "") -> list[str]:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        paths: list[str] = []
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in left or key not in right:
                paths.append(path)
            else:
                paths.extend(_changed_paths(left[key], right[key], path))
        return paths
    if left != right:
        return [prefix]
    return []


def build_compatibility_proof(
    producer_manifest: Mapping[str, Any], config: RevisionConfig
) -> dict[str, Any]:
    """Prove that post-production amendments did not change input semantics."""
    producer_hash = str(producer_manifest["configuration"]["sha256"])
    producer_snapshot = producer_manifest["configuration"]["snapshot"]
    if configuration_hash(producer_snapshot) != producer_hash:
        raise RevisionConfigError("Producer configuration snapshot hash is invalid.")
    historical_producer = producer_hash == EXPECTED_PRODUCER_CONFIG_SHA256
    clean_reproduction_producer = (
        producer_hash == config.config_hash
        and os.environ.get("RATE_REPRO_EXECUTION") == "1"
        and producer_manifest.get("git", {}).get("dirty") is False
    )
    if not historical_producer and not clean_reproduction_producer:
        raise RevisionConfigError("Unexpected canonical metadata producer hash.")
    if config.config_hash != EXPECTED_CURRENT_CONFIG_SHA256:
        raise RevisionConfigError("Unexpected behavioural consumer hash.")

    producer_revision = producer_snapshot[REVISION_ID]
    current_revision = config.revision
    producer_semantics = _metadata_semantics(producer_revision)
    current_semantics = _metadata_semantics(current_revision)
    producer_semantics_hash = configuration_hash(producer_semantics)
    current_semantics_hash = configuration_hash(current_semantics)
    compatible = producer_semantics_hash == current_semantics_hash
    if not compatible:
        raise RevisionConfigError(
            "Canonical metadata semantics changed between producer and consumer."
        )

    producer_selected = producer_manifest["selected_events"]
    if producer_selected["ordered_event_ids_sha256"] != (
        EXPECTED_ORDERED_EVENT_IDS_SHA256
    ):
        raise RevisionConfigError("Producer manifest event hash mismatch.")
    if int(producer_selected["total_trials"]) != EXPECTED_PRIMARY_ROWS:
        raise RevisionConfigError("Producer manifest row count mismatch.")
    producer_behavioural = _pre_amendment_behavioural_semantics(producer_revision)
    current_behavioural = _pre_amendment_behavioural_semantics(current_revision)
    producer_behavioural_hash = configuration_hash(producer_behavioural)
    current_behavioural_hash = configuration_hash(current_behavioural)
    if producer_behavioural_hash != current_behavioural_hash:
        raise RevisionConfigError(
            "Pre-existing behavioural analysis settings changed after metadata production."
        )
    changed_paths = _changed_paths(producer_revision, current_revision)
    relocated_output_path = "paths.revised_output_root"
    if relocated_output_path in changed_paths:
        relocation = config.operational_overrides
        producer_output_root = producer_revision["paths"]["revised_output_root"]
        consumer_output_root = current_revision["paths"]["revised_output_root"]
        valid_relocation = (
            relocation.get("kind") == "isolated_reproduction_output_root"
            and relocation.get("scientific_settings_changed") is False
            and producer_output_root == relocation.get("frozen_source_value")
            and consumer_output_root == relocation.get("effective_value")
        )
        if not valid_relocation:
            raise RevisionConfigError(
                "Producer/consumer output-root change is not the declared isolated "
                "reproduction relocation."
            )
    allowed_prefixes = (
        relocated_output_path,
        "inference.permutation_scheme",
        "behavioural.inference_controls_amendment",
        "behavioural.optimiser",
        "behavioural.convergence",
        "behavioural.singularity",
        "behavioural.reporting.confirmatory_inference",
        "behavioural.reporting.coefficient_table_inference",
        "behavioural.reporting.diagnostics_detail",
        "behavioural.local_specificity.standalone_adjacent_or_lag2_models",
        "behavioural.local_specificity.joint_formula",
        "behavioural.local_specificity.comparison_sample_observations",
        "behavioural.local_specificity.incremental_marginal_r2",
        "eeg_models.self_rate_primary.numerical_fitting",
        "eeg_models.partner_rate_primary",
        "provenance_manifest.required_fields",
    )
    unexpected_changes = [
        path
        for path in changed_paths
        if not any(
            path == allowed or path.startswith(f"{allowed}.")
            for allowed in allowed_prefixes
        )
    ]
    if unexpected_changes:
        raise RevisionConfigError(
            "Unexpected producer/consumer configuration changes: "
            f"{unexpected_changes}."
        )
    return {
        "status": "compatible",
        "compatible": True,
        "producer_configuration_sha256": producer_hash,
        "producer_kind": (
            "qualified_historical_dirty_producer"
            if historical_producer
            else "clean_isolated_reproduction_producer"
        ),
        "consumer_configuration_sha256": config.config_hash,
        "metadata_semantics": {
            "producer_sha256": producer_semantics_hash,
            "consumer_sha256": current_semantics_hash,
            "identical": compatible,
            "included_sections": sorted(producer_semantics),
        },
        "pre_existing_behavioural_analysis_semantics": {
            "producer_sha256": producer_behavioural_hash,
            "consumer_sha256": current_behavioural_hash,
            "identical": True,
        },
        "all_configuration_changes": changed_paths,
        "all_configuration_changes_allowed": True,
        "allowed_post_production_changes": [
            "declared isolated reproduction output-root relocation",
            "uniform cyclic permutation amendment (EEG inference only)",
            "behavioural optimizer, convergence, singularity, inference-reporting, and diagnostic implementation controls",
            "withdrawal marker for non-frozen standalone lag-2 comparisons",
            "prospective Step 8 adjacent partner-rate EEG model specification",
        ],
        "canonical_identity": {
            "canonical_table_sha256": EXPECTED_CANONICAL_TABLE_SHA256,
            "ordered_event_ids_sha256": EXPECTED_ORDERED_EVENT_IDS_SHA256,
            "event_id_set_sha256": EXPECTED_EVENT_ID_SET_SHA256,
        },
        "verified_at_utc": _utc_now(),
    }


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RevisionConfigError(f"Expected a JSON object at {path}.")
    return payload


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_bytes(path, _json_bytes(payload))


def write_running_manifest(
    path: Path,
    *,
    config: RevisionConfig,
    run_identity: str,
    git: Mapping[str, Any],
    inputs: Sequence[Mapping[str, Any]],
    outputs: Sequence[Path],
    compatibility: Mapping[str, Any],
    row_identities: Mapping[str, Any],
    model_specification: Mapping[str, Any],
    command: Sequence[str],
) -> dict[str, Any]:
    payload = {
        "schema_version": "behavioural-gatekeeper-1.0.0",
        "revision_id": REVISION_ID,
        "analysis_identifier": "behavioural_gatekeeper",
        "run_identity": run_identity,
        "reporting_level": "definitive",
        "lifecycle": {
            "status": "running",
            "complete": False,
            "started_at_utc": _utc_now(),
            "completed_at_utc": None,
        },
        "git": dict(git),
        "configuration": {
            "path": str(config.source_path),
            "sha256": config.config_hash,
            "structure_sha256": config.structure_hash,
            "snapshot": config.snapshot(),
        },
        "compatibility_proof": dict(compatibility),
        "selected_events": copy.deepcopy(dict(row_identities)),
        "scientific_design": copy.deepcopy(dict(model_specification)),
        "inputs": list(inputs),
        "planned_outputs": [str(path) for path in outputs],
        "outputs": [],
        "invocation": list(command),
        "environment": {
            "python_version": platform.python_version(),
            "r_version": get_r_version(),
            "python_packages": get_package_versions(),
        },
        "random_seeds": {
            "profile_ci": None,
            "parametric_bootstrap_fallback": 2026090341,
        },
        "execution_scope": {
            "loads_eeg": False,
            "fits_behavioural_models": True,
            "fits_eeg_models": False,
            "generates_manuscript_figures": False,
        },
    }
    if path.exists():
        raise RevisionConfigError(f"Refusing to overwrite manifest: {path}")
    write_json_atomic(path, payload)
    return payload


def finish_manifest(
    path: Path,
    payload: Mapping[str, Any],
    *,
    output_identities: Sequence[Mapping[str, Any]],
    success: bool,
    error: str | None = None,
) -> None:
    updated = copy.deepcopy(dict(payload))
    updated["lifecycle"].update(
        status="success" if success else "failure",
        complete=bool(success),
        completed_at_utc=_utc_now(),
    )
    updated["outputs"] = list(output_identities)
    if error is not None:
        updated["error"] = error
    write_json_atomic(path, updated)


def run_r_backend(r_script: Path, arguments: Sequence[Path]) -> dict[str, str]:
    """Run one sequential R process without shell expansion or parallel workers."""
    result = subprocess.run(
        ["Rscript", str(r_script), *(str(value) for value in arguments)],
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        message = "\n".join(
            part for part in (result.stdout.strip(), result.stderr.strip()) if part
        )
        raise RevisionConfigError(
            f"Behavioural R backend failed with code {result.returncode}:\n{message}"
        )
    return {"stdout": result.stdout, "stderr": result.stderr}


def write_text_atomic(path: Path, value: str) -> None:
    atomic_write_bytes(path, value.encode("utf-8"))


def sha256_bytes(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
