"""Verified constrained residual-permutation backend for the Cerebral Cortex revision."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator

from rate.revision.config import RevisionConfigError
from rate.revision.metadata import ordered_id_hash
from rate.revision.mixed_model import (
    NumericalFitControls,
    controlled_lmeeeg_backend,
    summarize_feature_diagnostics,
)
from rate.revision.provenance import sha256_file

SCHEDULE_SCHEMA_PATH = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "cercor_revision_permutation_schedule.schema.json"
)
SCHEDULE_SCHEMA_VERSION = "1.0.0"
SCHEDULE_ALGORITHM = "uniform_direct_product_cyclic_shifts_excluding_global_identity"
REQUIRED_BLOCK_COLUMNS = (
    "event_id",
    "subject_id",
    "run",
    "self_ipu_onset",
)


@dataclass(frozen=True)
class PermutationBlock:
    block_index: int
    subject_id: str
    run: str
    chronological_indices: np.ndarray
    chronological_event_ids: tuple[str, ...]

    @property
    def size(self) -> int:
        return int(len(self.chronological_indices))

    @property
    def movable(self) -> bool:
        return self.size > 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "block_index": self.block_index,
            "subject_id": self.subject_id,
            "run": self.run,
            "size": self.size,
            "movable": self.movable,
            "chronological_row_indices": self.chronological_indices.tolist(),
            "chronological_event_ids": list(self.chronological_event_ids),
        }


@dataclass(frozen=True)
class PermutationBlocks:
    event_ids: tuple[str, ...]
    blocks: tuple[PermutationBlock, ...]
    ordered_event_ids_sha256: str
    block_identity_sha256: str

    @property
    def n_rows(self) -> int:
        return len(self.event_ids)

    @property
    def movable_blocks(self) -> tuple[PermutationBlock, ...]:
        return tuple(block for block in self.blocks if block.movable)

    @property
    def singleton_blocks(self) -> tuple[PermutationBlock, ...]:
        return tuple(block for block in self.blocks if not block.movable)

    @property
    def transformation_count(self) -> int:
        return math.prod(block.size for block in self.movable_blocks)


@dataclass(frozen=True)
class PermutationSchedule:
    blocks: PermutationBlocks
    seed: int
    effective_seed: int
    row_maps: np.ndarray
    offsets: np.ndarray
    identity_redraws: int
    duplicate_redraws: int
    schedule_sha256: str

    @property
    def n_permutations(self) -> int:
        return int(self.row_maps.shape[0])

    def metadata(
        self, *, schedule_file: str, schedule_file_sha256: str
    ) -> dict[str, Any]:
        return {
            "schema_version": SCHEDULE_SCHEMA_VERSION,
            "algorithm": SCHEDULE_ALGORITHM,
            "seed": self.seed,
            "effective_seed": self.effective_seed,
            "n_permutations": self.n_permutations,
            "n_rows": self.blocks.n_rows,
            "ordered_event_ids_sha256": self.blocks.ordered_event_ids_sha256,
            "block_identity_sha256": self.blocks.block_identity_sha256,
            "schedule_sha256": self.schedule_sha256,
            "schedule_file": schedule_file,
            "schedule_file_sha256": schedule_file_sha256,
            "movable_block_count": len(self.blocks.movable_blocks),
            "singleton_block_count": len(self.blocks.singleton_blocks),
            "complete_transformation_space_size": str(self.blocks.transformation_count),
            "admissible_nonidentity_schedule_count": str(
                self.blocks.transformation_count - 1
            ),
            "identity_redraws": self.identity_redraws,
            "duplicate_redraws": self.duplicate_redraws,
            "blocks": [block.as_dict() for block in self.blocks.blocks],
            "invariants": {
                "bijection_each_schedule": True,
                "within_participant_run_only": True,
                "same_row_map_all_features": True,
                "individual_zero_offsets_allowed": True,
                "global_identity_excluded": True,
                "global_schedules_unique": True,
                "schedule_independent_of_response_predictors_variant_and_results": True,
            },
        }


@dataclass(frozen=True)
class ReducedModelState:
    fitted_values: np.ndarray
    residuals: np.ndarray
    fixed_design_matrix: np.ndarray
    fixed_column_names: tuple[str, ...]
    fixed_design_rank: int
    formula: str
    residual_definition: str
    maximum_reconstruction_error: float
    diagnostics: Mapping[str, Any]
    feature_diagnostics: pd.DataFrame


@dataclass(frozen=True)
class ConstrainedPermutationResult:
    effect: str
    correction: str
    tail: int
    observed_raw_statistic: np.ndarray
    observed_corrected_statistic: np.ndarray
    corrected_p_values: np.ndarray
    permutation_statistic_maps: np.ndarray
    null_max_distribution: np.ndarray
    reduced_state: ReducedModelState
    schedule: PermutationSchedule
    full_design_rank: int
    model_fit_count: int
    backend_metadata: Mapping[str, Any]


def _json_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _update_int_array_hash(digest: Any, values: np.ndarray) -> None:
    array = np.ascontiguousarray(np.asarray(values, dtype="<i8"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(b"\0")
    digest.update(array.tobytes())


def build_permutation_blocks(
    metadata: pd.DataFrame,
    *,
    expected_event_ids: Sequence[str] | None = None,
) -> PermutationBlocks:
    """Build deterministic chronological participant-by-run cyclic blocks."""
    missing = sorted(set(REQUIRED_BLOCK_COLUMNS).difference(metadata.columns))
    if missing:
        raise RevisionConfigError(f"Permutation metadata lacks columns: {missing}")
    table = metadata.loc[:, REQUIRED_BLOCK_COLUMNS].copy().reset_index(drop=True)
    if table.isna().any().any():
        raise RevisionConfigError("Permutation block metadata contains missing values.")
    event_ids = tuple(table["event_id"].astype(str))
    if len(event_ids) == 0:
        raise RevisionConfigError("Permutation metadata is empty.")
    if len(event_ids) != len(set(event_ids)):
        raise RevisionConfigError("Permutation event IDs are duplicated.")
    if expected_event_ids is not None and event_ids != tuple(
        str(value) for value in expected_event_ids
    ):
        raise RevisionConfigError(
            "Permutation rows differ from the required event IDs or ordering."
        )
    onsets = pd.to_numeric(table["self_ipu_onset"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(onsets).all():
        raise RevisionConfigError(
            "Permutation chronology contains non-finite self-onset times."
        )
    table["subject_id"] = table["subject_id"].astype(str)
    table["run"] = table["run"].astype(str)
    table["event_id"] = table["event_id"].astype(str)
    table["self_ipu_onset"] = onsets

    blocks: list[PermutationBlock] = []
    grouped = table.groupby(["subject_id", "run"], sort=True, dropna=False)
    for block_index, ((subject, run), rows) in enumerate(grouped):
        ordered = rows.sort_values(["self_ipu_onset", "event_id"], kind="mergesort")
        indices = ordered.index.to_numpy(dtype=int)
        if len(indices) == 0:
            raise RevisionConfigError(
                "Permutation construction produced an empty block."
            )
        blocks.append(
            PermutationBlock(
                block_index=block_index,
                subject_id=str(subject),
                run=str(run),
                chronological_indices=indices,
                chronological_event_ids=tuple(ordered["event_id"].astype(str)),
            )
        )
    covered = np.concatenate([block.chronological_indices for block in blocks])
    if not np.array_equal(np.sort(covered), np.arange(len(table), dtype=int)):
        raise RevisionConfigError(
            "Permutation blocks do not cover every row exactly once."
        )
    block_payload = [
        {
            "subject_id": block.subject_id,
            "run": block.run,
            "event_ids": list(block.chronological_event_ids),
        }
        for block in blocks
    ]
    return PermutationBlocks(
        event_ids=event_ids,
        blocks=tuple(blocks),
        ordered_event_ids_sha256=ordered_id_hash(event_ids),
        block_identity_sha256=_json_hash(block_payload),
    )


def _effective_schedule_seed(blocks: PermutationBlocks, seed: int) -> int:
    payload = {
        "algorithm": SCHEDULE_ALGORITHM,
        "seed": int(seed),
        "ordered_event_ids_sha256": blocks.ordered_event_ids_sha256,
        "block_identity_sha256": blocks.block_identity_sha256,
    }
    return int.from_bytes(bytes.fromhex(_json_hash(payload))[:8], "little")


def _schedule_hash(
    *,
    blocks: PermutationBlocks,
    seed: int,
    effective_seed: int,
    row_maps: np.ndarray,
    offsets: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {
                "algorithm": SCHEDULE_ALGORITHM,
                "seed": int(seed),
                "effective_seed": int(effective_seed),
                "ordered_event_ids_sha256": blocks.ordered_event_ids_sha256,
                "block_identity_sha256": blocks.block_identity_sha256,
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
    )
    digest.update(b"\0")
    _update_int_array_hash(digest, row_maps)
    digest.update(b"\0")
    _update_int_array_hash(digest, offsets)
    return digest.hexdigest()


def generate_permutation_schedule(
    blocks: PermutationBlocks,
    *,
    n_permutations: int,
    seed: int,
) -> PermutationSchedule:
    """Sample unique nonidentity elements from the complete cyclic direct product."""
    if isinstance(n_permutations, bool) or n_permutations < 1:
        raise RevisionConfigError("Permutation count must be a positive integer.")
    if not blocks.movable_blocks:
        raise RevisionConfigError(
            "At least one participant-run block must contain more than one row."
        )
    available = blocks.transformation_count - 1
    if n_permutations > available:
        raise RevisionConfigError(
            f"Requested {n_permutations} unique schedules but only {available} "
            "nonidentity cyclic transformations exist."
        )
    effective_seed = _effective_schedule_seed(blocks, seed)
    rng = np.random.default_rng(effective_seed)
    row_maps = np.empty((n_permutations, blocks.n_rows), dtype=np.int64)
    offsets = np.zeros((n_permutations, len(blocks.blocks)), dtype=np.int64)
    seen: set[tuple[int, ...]] = set()
    identity_redraws = 0
    duplicate_redraws = 0
    permutation_index = 0
    while permutation_index < n_permutations:
        candidate = tuple(
            int(rng.integers(0, block.size)) if block.movable else 0
            for block in blocks.blocks
        )
        movable_offsets = tuple(
            candidate[block.block_index] for block in blocks.movable_blocks
        )
        if not any(movable_offsets):
            identity_redraws += 1
            continue
        if candidate in seen:
            duplicate_redraws += 1
            continue
        seen.add(candidate)
        row_map = np.arange(blocks.n_rows, dtype=np.int64)
        for block, offset in zip(blocks.blocks, candidate, strict=True):
            indices = block.chronological_indices
            row_map[indices] = np.roll(indices, int(offset))
        row_maps[permutation_index] = row_map
        offsets[permutation_index] = np.asarray(candidate, dtype=np.int64)
        permutation_index += 1
    schedule = PermutationSchedule(
        blocks=blocks,
        seed=int(seed),
        effective_seed=effective_seed,
        row_maps=row_maps,
        offsets=offsets,
        identity_redraws=identity_redraws,
        duplicate_redraws=duplicate_redraws,
        schedule_sha256=_schedule_hash(
            blocks=blocks,
            seed=seed,
            effective_seed=effective_seed,
            row_maps=row_maps,
            offsets=offsets,
        ),
    )
    validate_permutation_schedule(schedule)
    return schedule


def validate_permutation_schedule(
    schedule: PermutationSchedule,
    *,
    metadata: pd.DataFrame | None = None,
    expected_event_ids: Sequence[str] | None = None,
) -> None:
    """Fail closed unless every schedule preserves the frozen row/block invariants."""
    blocks = schedule.blocks
    if metadata is not None:
        rebuilt = build_permutation_blocks(
            metadata, expected_event_ids=expected_event_ids
        )
        if (
            rebuilt.event_ids != blocks.event_ids
            or rebuilt.block_identity_sha256 != blocks.block_identity_sha256
        ):
            raise RevisionConfigError(
                "Serialized schedule block or row identity differs from metadata."
            )
    if schedule.row_maps.shape != (schedule.n_permutations, blocks.n_rows):
        raise RevisionConfigError("Permutation row-map dimensions are invalid.")
    if schedule.offsets.shape != (schedule.n_permutations, len(blocks.blocks)):
        raise RevisionConfigError("Permutation offset dimensions are invalid.")
    seen: set[tuple[int, ...]] = set()
    identity = np.arange(blocks.n_rows, dtype=np.int64)
    for permutation_index, row_map in enumerate(schedule.row_maps):
        if not np.array_equal(np.sort(row_map), identity):
            raise RevisionConfigError(
                f"Permutation {permutation_index} is not a row bijection."
            )
        if np.array_equal(row_map, identity):
            raise RevisionConfigError(
                f"Permutation {permutation_index} is the excluded global identity."
            )
        key = tuple(int(value) for value in row_map)
        if key in seen:
            raise RevisionConfigError(
                f"Permutation {permutation_index} duplicates a global schedule."
            )
        seen.add(key)
        for block in blocks.blocks:
            indices = block.chronological_indices
            offset = int(schedule.offsets[permutation_index, block.block_index])
            expected = np.roll(indices, offset)
            if offset < 0 or offset >= block.size:
                raise RevisionConfigError(
                    f"Permutation {permutation_index} has an invalid block offset."
                )
            if not np.array_equal(row_map[indices], expected):
                raise RevisionConfigError(
                    f"Permutation {permutation_index} moves rows outside a block "
                    "or is not the recorded circular shift."
                )
            if not block.movable and offset != 0:
                raise RevisionConfigError("A singleton block was moved.")
    actual_hash = _schedule_hash(
        blocks=blocks,
        seed=schedule.seed,
        effective_seed=schedule.effective_seed,
        row_maps=schedule.row_maps,
        offsets=schedule.offsets,
    )
    if actual_hash != schedule.schedule_sha256:
        raise RevisionConfigError("Permutation schedule hash mismatch.")


def apply_row_map(response: np.ndarray, row_map: np.ndarray) -> np.ndarray:
    """Apply one event-row mapping identically to every trailing response feature."""
    values = np.asarray(response, dtype=float)
    mapping = np.asarray(row_map, dtype=int)
    if values.ndim < 2:
        raise RevisionConfigError(
            "A shared permutation response must have rows plus feature dimensions."
        )
    if mapping.shape != (values.shape[0],):
        raise RevisionConfigError("Permutation row map does not match response rows.")
    if not np.array_equal(np.sort(mapping), np.arange(values.shape[0])):
        raise RevisionConfigError("Permutation row map is not a bijection.")
    return values[mapping, ...]


def reconstruct_permuted_response(
    fitted_reduced: np.ndarray,
    residual_reduced: np.ndarray,
    row_map: np.ndarray,
) -> np.ndarray:
    fitted = np.asarray(fitted_reduced, dtype=float)
    residual = np.asarray(residual_reduced, dtype=float)
    if fitted.shape != residual.shape or fitted.ndim != 3:
        raise RevisionConfigError(
            "Reduced fitted values and residuals must be matching row-channel-time cubes."
        )
    reconstructed = fitted + apply_row_map(residual, row_map)
    if not np.isfinite(reconstructed).all():
        raise RevisionConfigError(
            "Permutation reconstruction introduced non-finite values."
        )
    return reconstructed


def _infer_variable_types(
    metadata: pd.DataFrame, *, group_column: str
) -> dict[str, str]:
    types: dict[str, str] = {}
    for column in metadata.columns:
        if column == group_column:
            types[column] = "group"
        elif pd.api.types.is_numeric_dtype(metadata[column]):
            types[column] = "numeric"
        else:
            types[column] = "categorical"
    return types


def _fit_lmeeeg_response(
    response: np.ndarray,
    metadata: pd.DataFrame,
    *,
    formula: str,
    group_column: str,
    store_fitted_random_effects: bool = True,
    store_marginal_eeg: bool = True,
    numerical_fitting: Mapping[str, Any] | None = None,
):
    from lmeeeg import fit_lmm_mass_univariate
    from lmeeeg.api.fit import FitConfig

    values = np.asarray(response, dtype=float)
    if values.ndim != 3 or values.shape[0] != len(metadata):
        raise RevisionConfigError(
            "Mixed-model response must be row-channel-time and match metadata."
        )
    if not np.isfinite(values).all() or metadata.isna().any().any():
        raise RevisionConfigError(
            "Mixed-model inputs contain missing or non-finite values."
        )
    controls = (
        NumericalFitControls.from_config(numerical_fitting)
        if numerical_fitting is not None
        else None
    )
    scale_factor = controls.response_scale_factor if controls is not None else 1.0
    fitting_values = values * scale_factor
    backend_context = (
        controlled_lmeeeg_backend(controls) if controls is not None else nullcontext()
    )
    try:
        with backend_context:
            result = fit_lmm_mass_univariate(
                eeg=fitting_values,
                metadata=metadata.reset_index(drop=True).copy(),
                formula=formula,
                variable_types=_infer_variable_types(
                    metadata, group_column=group_column
                ),
                fit_intercept=True,
                config=FitConfig(
                    show_progress=False,
                    store_fitted_random_effects=store_fitted_random_effects,
                    store_marginal_eeg=store_marginal_eeg,
                    output_dtype=np.float64,
                    spatial_chunk_size=8,
                    time_chunk_size=32,
                ),
            )
    except Exception as exc:
        raise RevisionConfigError(f"lmeeeg mixed-model fit failed: {exc}") from exc
    diagnostics = result.feature_diagnostics
    if len(diagnostics) != values.shape[1] * values.shape[2]:
        raise RevisionConfigError("Mixed-model diagnostics omit response features.")
    if not diagnostics["converged"].to_numpy(dtype=bool).all():
        failed = int((~diagnostics["converged"].to_numpy(dtype=bool)).sum())
        failed_details = diagnostics.loc[
            ~diagnostics["converged"].to_numpy(dtype=bool),
            ["location", "time", "message"],
        ].head(3)
        raise RevisionConfigError(
            f"Mixed-model fit failed to converge for {failed} features: "
            f"{failed_details.to_dict(orient='records')}."
        )
    result.backend_metadata["response_numerical_fitting"] = (
        controls.as_dict()
        if controls is not None
        else {
            "input_unit": "unchanged",
            "fitting_unit": "unchanged",
            "output_unit": "unchanged",
            "response_scale_factor": 1.0,
            "optimizers": ["lmeeeg_backend_default"],
        }
    )
    return result


def fit_reduced_model_state(
    response: np.ndarray,
    metadata: pd.DataFrame,
    *,
    reduced_formula: str,
    group_column: str = "subject_id",
    numerical_fitting: Mapping[str, Any] | None = None,
) -> ReducedModelState:
    """Fit the actual reduced lmeeeg model and obtain conditional residuals."""
    result = _fit_lmeeeg_response(
        response,
        metadata,
        formula=reduced_formula,
        group_column=group_column,
        store_fitted_random_effects=True,
        store_marginal_eeg=False,
        numerical_fitting=numerical_fitting,
    )
    design = np.asarray(result.design_spec.fixed_design_matrix, dtype=float)
    rank = int(np.linalg.matrix_rank(design))
    if rank != design.shape[1]:
        raise RevisionConfigError(
            "Reduced fixed-effect design matrix is rank deficient."
        )
    columns = tuple(str(value) for value in result.design_spec.fixed_column_names)
    beta_maps = np.stack(
        [
            np.asarray(result.fixed_effects_maps[column], dtype=float)
            for column in columns
        ]
    )
    fixed_fitted = np.einsum("np,pct->nct", design, beta_maps)
    random_fitted = result.fitted_random_effects
    if random_fitted is None:
        raise RevisionConfigError(
            "Reduced lmeeeg fit did not retain conditional random-effect contributions."
        )
    scale_factor = float(
        result.backend_metadata["response_numerical_fitting"][
            "response_scale_factor"
        ]
    )
    fitted = (fixed_fitted + np.asarray(random_fitted, dtype=float)) / scale_factor
    residuals = np.asarray(response, dtype=float) - fitted
    error = float(np.max(np.abs(fitted + residuals - response)))
    if not np.isfinite(fitted).all() or not np.isfinite(residuals).all():
        raise RevisionConfigError(
            "Reduced-model fitted values or conditional residuals are non-finite."
        )
    return ReducedModelState(
        fitted_values=fitted,
        residuals=residuals,
        fixed_design_matrix=design,
        fixed_column_names=columns,
        fixed_design_rank=rank,
        formula=reduced_formula,
        residual_definition=(
            "conditional response residual: observed response minus reduced-model "
            "fixed fitted value and participant random-intercept BLUP"
        ),
        maximum_reconstruction_error=error,
        diagnostics=(
            summarize_feature_diagnostics(result.feature_diagnostics)
            if numerical_fitting is not None
            else {
                "features": int(len(result.feature_diagnostics)),
                "converged_features": int(
                    result.feature_diagnostics["converged"].sum()
                ),
                "boundary_warning_features": int(
                    result.feature_diagnostics["boundary_warning"].sum()
                ),
            }
        )
        | {
            "response_numerical_fitting": result.backend_metadata[
                "response_numerical_fitting"
            ]
        },
        feature_diagnostics=result.feature_diagnostics.copy(deep=True),
    )


def _fit_full_t_statistic(
    response: np.ndarray,
    metadata: pd.DataFrame,
    *,
    full_formula: str,
    effect: str,
    group_column: str,
    numerical_fitting: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, int, Mapping[str, Any], tuple[str, ...], np.ndarray]:
    result = _fit_lmeeeg_response(
        response,
        metadata,
        formula=full_formula,
        group_column=group_column,
        store_fitted_random_effects=False,
        store_marginal_eeg=True,
        numerical_fitting=numerical_fitting,
    )
    design = np.asarray(result.design_spec.fixed_design_matrix, dtype=float)
    rank = int(np.linalg.matrix_rank(design))
    if rank != design.shape[1]:
        raise RevisionConfigError("Full fixed-effect design matrix is rank deficient.")
    if effect not in result.ols_t_values:
        raise RevisionConfigError(f"Full lmeeeg fit lacks tested effect {effect!r}.")
    statistic = np.asarray(result.ols_t_values[effect], dtype=float)
    if not np.isfinite(statistic).all():
        raise RevisionConfigError(
            "Full-model statistic map contains non-finite values."
        )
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
    return (
        statistic,
        rank,
        diagnostics,
        tuple(str(value) for value in result.design_spec.fixed_column_names),
        design,
    )


def _tfce_transform(
    statistic: np.ndarray,
    *,
    threshold: Mapping[str, float] | None,
    tail: int,
    adjacency: Any,
) -> np.ndarray:
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    try:
        from mne.stats.cluster_level import _find_clusters, _setup_adjacency
    except Exception as exc:  # pragma: no cover - environment-dependent import
        raise RevisionConfigError("MNE is required for TFCE correction.") from exc
    values = np.asarray(statistic, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise RevisionConfigError("TFCE requires a finite channel-by-time map.")
    n_channels, n_times = values.shape
    prepared_adjacency = adjacency
    flattened = False
    if adjacency is not None:
        prepared_adjacency = _setup_adjacency(
            adjacency=adjacency,
            n_tests=n_channels * n_times,
            n_times=n_times,
        )
        flattened = True
    if threshold is None:
        raise RevisionConfigError(
            "TFCE parameters must be supplied explicitly by the revision configuration."
        )
    if set(threshold) != {"start", "step", "h_power", "e_power"}:
        raise RevisionConfigError(
            "TFCE requires explicit start, step, h_power, and e_power values."
        )
    tfce_threshold = {str(key): float(value) for key, value in threshold.items()}
    sample = values.T.ravel() if flattened else values.T
    _, transformed = _find_clusters(
        sample,
        threshold=tfce_threshold,
        tail=tail,
        adjacency=prepared_adjacency,
    )
    return np.asarray(transformed, dtype=float).reshape(n_times, n_channels).T


def corrected_statistic_map(
    statistic: np.ndarray,
    *,
    correction: str,
    tail: int,
    threshold: Mapping[str, float] | None = None,
    adjacency: Any = None,
) -> np.ndarray:
    values = np.asarray(statistic, dtype=float)
    if not np.isfinite(values).all():
        raise RevisionConfigError("Statistic map contains non-finite values.")
    if tail not in {-1, 0, 1}:
        raise RevisionConfigError("Permutation tail must be -1, 0, or 1.")
    if correction == "maxstat":
        return values.copy()
    if correction == "tfce":
        return _tfce_transform(
            values, threshold=threshold, tail=tail, adjacency=adjacency
        )
    raise RevisionConfigError(
        f"Unsupported constrained permutation correction: {correction!r}."
    )


def extremeness(values: np.ndarray, *, tail: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if tail == 0:
        return np.abs(array)
    if tail == 1:
        return array
    if tail == -1:
        return -array
    raise RevisionConfigError("Permutation tail must be -1, 0, or 1.")


def monte_carlo_corrected_p_values(
    observed_statistic: np.ndarray,
    permutation_statistic_maps: np.ndarray,
    *,
    tail: int,
) -> tuple[np.ndarray, np.ndarray]:
    observed = np.asarray(observed_statistic, dtype=float)
    null_maps = np.asarray(permutation_statistic_maps, dtype=float)
    if null_maps.ndim != observed.ndim + 1 or null_maps.shape[1:] != observed.shape:
        raise RevisionConfigError(
            "Permutation statistic maps do not match the observed map."
        )
    if not np.isfinite(observed).all() or not np.isfinite(null_maps).all():
        raise RevisionConfigError(
            "Observed or permutation statistics contain non-finite values."
        )
    null_max = np.max(
        extremeness(null_maps, tail=tail), axis=tuple(range(1, null_maps.ndim))
    )
    observed_extreme = extremeness(observed, tail=tail)
    corrected = (
        1
        + np.sum(
            null_max.reshape((-1,) + (1,) * observed.ndim)
            >= observed_extreme[None, ...],
            axis=0,
        )
    ) / (len(null_max) + 1)
    return np.asarray(corrected, dtype=float), np.asarray(null_max, dtype=float)


def run_constrained_lmeeeg_permutation(
    response: np.ndarray,
    metadata: pd.DataFrame,
    *,
    full_formula: str,
    reduced_formula: str,
    effect: str,
    schedule: PermutationSchedule,
    group_column: str = "subject_id",
    correction: str = "tfce",
    tail: int = 0,
    threshold: Mapping[str, float] | None = None,
    adjacency: Any = None,
) -> ConstrainedPermutationResult:
    """Run actual reduced reconstruction and full lmeeeg refits for one test."""
    validate_permutation_schedule(
        schedule,
        metadata=metadata,
        expected_event_ids=schedule.blocks.event_ids,
    )
    values = np.asarray(response, dtype=float)
    if values.shape[0] != schedule.blocks.n_rows:
        raise RevisionConfigError("Response rows do not match permutation schedule.")
    reduced = fit_reduced_model_state(
        values,
        metadata,
        reduced_formula=reduced_formula,
        group_column=group_column,
    )
    (
        observed_raw,
        full_rank,
        observed_diagnostics,
        full_columns,
        full_design,
    ) = _fit_full_t_statistic(
        values,
        metadata,
        full_formula=full_formula,
        effect=effect,
        group_column=group_column,
    )
    if effect not in full_columns:
        raise RevisionConfigError(
            f"Tested effect {effect!r} is absent from the full fixed design."
        )
    expected_reduced_columns = tuple(
        column for column in full_columns if column != effect
    )
    if reduced.fixed_column_names != expected_reduced_columns:
        raise RevisionConfigError(
            "Reduced model must exclude only the tested fixed-effect column while "
            "retaining every nuisance column in the same order."
        )
    nuisance_indices = [
        full_columns.index(column) for column in expected_reduced_columns
    ]
    if not np.array_equal(
        reduced.fixed_design_matrix,
        full_design[:, nuisance_indices],
    ):
        raise RevisionConfigError(
            "Full and reduced fixed designs do not retain identical nuisance rows."
        )
    observed_corrected = corrected_statistic_map(
        observed_raw,
        correction=correction,
        tail=tail,
        threshold=threshold,
        adjacency=adjacency,
    )
    permutation_maps = np.empty(
        (schedule.n_permutations,) + observed_corrected.shape, dtype=float
    )
    maximum_shared_reconstruction_error = 0.0
    for permutation_index, row_map in enumerate(schedule.row_maps):
        permuted_response = reconstruct_permuted_response(
            reduced.fitted_values, reduced.residuals, row_map
        )
        maximum_shared_reconstruction_error = max(
            maximum_shared_reconstruction_error,
            float(
                np.max(
                    np.abs(
                        permuted_response
                        - reduced.fitted_values
                        - apply_row_map(reduced.residuals, row_map)
                    )
                )
            ),
        )
        (
            permuted_raw,
            permuted_rank,
            _,
            permuted_columns,
            permuted_design,
        ) = _fit_full_t_statistic(
            permuted_response,
            metadata,
            full_formula=full_formula,
            effect=effect,
            group_column=group_column,
        )
        if permuted_rank != full_rank:
            raise RevisionConfigError(
                f"Full fixed-design rank changed in permutation {permutation_index}."
            )
        if permuted_columns != full_columns or not np.array_equal(
            permuted_design, full_design
        ):
            raise RevisionConfigError(
                f"Full fixed design rows changed in permutation {permutation_index}."
            )
        permutation_maps[permutation_index] = corrected_statistic_map(
            permuted_raw,
            correction=correction,
            tail=tail,
            threshold=threshold,
            adjacency=adjacency,
        )
    corrected_p, null_max = monte_carlo_corrected_p_values(
        observed_corrected, permutation_maps, tail=tail
    )
    return ConstrainedPermutationResult(
        effect=effect,
        correction=correction,
        tail=tail,
        observed_raw_statistic=observed_raw,
        observed_corrected_statistic=observed_corrected,
        corrected_p_values=corrected_p,
        permutation_statistic_maps=permutation_maps,
        null_max_distribution=null_max,
        reduced_state=reduced,
        schedule=schedule,
        full_design_rank=full_rank,
        model_fit_count=schedule.n_permutations + 2,
        backend_metadata={
            "engine": "local_verified_wrapper_over_lmeeeg_fit_lmm_mass_univariate",
            "installed_lmeeeg_inference_api_used": False,
            "unsupported_explicit_map_forced_through_lmeeeg": False,
            "reduced_residual_definition": reduced.residual_definition,
            "full_model_refit_each_permutation": True,
            "same_metadata_and_design_rows_each_refit": True,
            "shared_row_map_all_channel_time_features": True,
            "maximum_reconstruction_error": reduced.maximum_reconstruction_error,
            "maximum_permuted_reconstruction_error": maximum_shared_reconstruction_error,
            "observed_fit_diagnostics": dict(observed_diagnostics),
        },
    )


def _schedule_bundle_payload(
    schedule: PermutationSchedule,
    *,
    schedule_file: Path,
) -> dict[str, Any]:
    return schedule.metadata(
        schedule_file=schedule_file.name,
        schedule_file_sha256=sha256_file(schedule_file),
    )


def validate_schedule_metadata(payload: Mapping[str, Any]) -> None:
    schema = json.loads(SCHEDULE_SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = sorted(
        Draft202012Validator(schema).iter_errors(payload),
        key=lambda error: list(error.path),
    )
    if errors:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
            for error in errors
        )
        raise RevisionConfigError(f"Permutation schedule schema failure: {details}")


def save_schedule_bundle(
    schedule: PermutationSchedule,
    *,
    schedule_path: Path,
    metadata_path: Path,
) -> Mapping[str, Any]:
    """Atomically write a deterministic logical schedule and validated block table."""
    validate_permutation_schedule(schedule)
    schedule_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    if schedule_path.exists() or metadata_path.exists():
        raise RevisionConfigError("Refusing to overwrite a permutation schedule.")
    schedule_temp = (
        schedule_path.parent / f".{schedule_path.name}.building-{os.getpid()}"
    )
    metadata_temp = (
        metadata_path.parent / f".{metadata_path.name}.building-{os.getpid()}"
    )
    if schedule_temp.exists() or metadata_temp.exists():
        raise RevisionConfigError(
            "A permutation schedule temporary path already exists."
        )
    created: list[Path] = []
    try:
        with schedule_temp.open("wb") as stream:
            np.savez_compressed(
                stream,
                event_ids=np.asarray(schedule.blocks.event_ids, dtype=str),
                row_maps=np.asarray(schedule.row_maps, dtype="<i8"),
                offsets=np.asarray(schedule.offsets, dtype="<i8"),
                seed=np.asarray([schedule.seed], dtype="<i8"),
                effective_seed=np.asarray([schedule.effective_seed], dtype="<u8"),
                identity_redraws=np.asarray([schedule.identity_redraws], dtype="<i8"),
                duplicate_redraws=np.asarray([schedule.duplicate_redraws], dtype="<i8"),
            )
        os.link(schedule_temp, schedule_path)
        created.append(schedule_path)
        payload = _schedule_bundle_payload(schedule, schedule_file=schedule_path)
        validate_schedule_metadata(payload)
        metadata_temp.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.link(metadata_temp, metadata_path)
        created.append(metadata_path)
        return payload
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    finally:
        schedule_temp.unlink(missing_ok=True)
        metadata_temp.unlink(missing_ok=True)


def load_schedule_bundle(
    *,
    schedule_path: Path,
    metadata_path: Path,
    metadata: pd.DataFrame,
) -> PermutationSchedule:
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_schedule_metadata(payload)
    if sha256_file(schedule_path) != payload["schedule_file_sha256"]:
        raise RevisionConfigError("Serialized permutation schedule file hash mismatch.")
    blocks = build_permutation_blocks(metadata)
    if [block.as_dict() for block in blocks.blocks] != payload["blocks"]:
        raise RevisionConfigError("Serialized permutation block table changed.")
    with np.load(schedule_path, allow_pickle=False) as stored:
        stored_event_ids = tuple(stored["event_ids"].astype(str).tolist())
        if stored_event_ids != blocks.event_ids:
            raise RevisionConfigError("Serialized permutation event IDs changed.")
        schedule = PermutationSchedule(
            blocks=blocks,
            seed=int(stored["seed"][0]),
            effective_seed=int(stored["effective_seed"][0]),
            row_maps=np.asarray(stored["row_maps"], dtype=np.int64),
            offsets=np.asarray(stored["offsets"], dtype=np.int64),
            identity_redraws=int(stored["identity_redraws"][0]),
            duplicate_redraws=int(stored["duplicate_redraws"][0]),
            schedule_sha256=str(payload["schedule_sha256"]),
        )
    if (
        schedule.seed != payload["seed"]
        or schedule.effective_seed != payload["effective_seed"]
        or schedule.n_permutations != payload["n_permutations"]
        or blocks.n_rows != payload["n_rows"]
    ):
        raise RevisionConfigError("Serialized permutation schedule metadata changed.")
    if (
        blocks.ordered_event_ids_sha256 != payload["ordered_event_ids_sha256"]
        or blocks.block_identity_sha256 != payload["block_identity_sha256"]
    ):
        raise RevisionConfigError("Serialized permutation block identity changed.")
    validate_permutation_schedule(schedule, metadata=metadata)
    return schedule


def synthetic_validation_dataset() -> tuple[pd.DataFrame, np.ndarray]:
    """Return deterministic structured synthetic data; never accesses study inputs."""
    rng = np.random.default_rng(2026090351)
    rows: list[dict[str, Any]] = []
    for subject_index in range(8):
        for run in range(2):
            for within_run in range(5):
                rows.append(
                    {
                        "event_id": f"synthetic-s{subject_index:02d}-r{run}-e{within_run}",
                        "subject_id": f"synthetic-{subject_index:02d}",
                        "run": run,
                        "self_ipu_onset": float(within_run * 1.25),
                    }
                )
    metadata = pd.DataFrame(rows)
    n_rows = len(metadata)
    metadata["nuisance"] = rng.normal(size=n_rows)
    metadata["target"] = rng.normal(size=n_rows)
    participant_intercepts = {
        subject: float(rng.normal(scale=1.5))
        for subject in metadata["subject_id"].unique()
    }
    random_intercept = metadata["subject_id"].map(participant_intercepts).to_numpy()
    autocorrelated = np.zeros(n_rows, dtype=float)
    for _, block_rows in metadata.groupby(["subject_id", "run"], sort=True):
        previous = 0.0
        for row_index in block_rows.index:
            previous = 0.7 * previous + float(rng.normal(scale=0.7))
            autocorrelated[row_index] = previous
    nuisance_component = 3.5 * metadata["nuisance"].to_numpy() + random_intercept
    null_response = nuisance_component + autocorrelated
    positive_response = (
        nuisance_component + 2.5 * metadata["target"].to_numpy() + autocorrelated
    )
    response = np.stack([null_response, positive_response], axis=1)[:, None, :]
    return metadata, response


def _circular_autocorrelation(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return np.asarray(
        [np.sum(array * np.roll(array, lag)) for lag in range(len(array))],
        dtype=float,
    )


def run_synthetic_backend_validation(
    *,
    n_permutations: int,
    seed: int,
) -> tuple[Mapping[str, Any], PermutationSchedule]:
    """Exercise the production mixed-model/refit path on synthetic data only."""
    metadata, response = synthetic_validation_dataset()
    blocks = build_permutation_blocks(metadata)
    schedule = generate_permutation_schedule(
        blocks, n_permutations=n_permutations, seed=seed
    )
    result = run_constrained_lmeeeg_permutation(
        response,
        metadata,
        full_formula="y ~ nuisance + target + (1|subject_id)",
        reduced_formula="y ~ nuisance + (1|subject_id)",
        effect="target",
        schedule=schedule,
        correction="tfce",
        tail=0,
        threshold={"start": 0.0, "step": 0.2, "h_power": 2.0, "e_power": 0.5},
        adjacency=None,
    )
    first_map = schedule.row_maps[0]
    permuted_residual = apply_row_map(result.reduced_state.residuals, first_map)
    reconstructed = reconstruct_permuted_response(
        result.reduced_state.fitted_values,
        result.reduced_state.residuals,
        first_map,
    )
    nuisance_preservation_error = float(
        np.max(
            np.abs(
                reconstructed - permuted_residual - result.reduced_state.fitted_values
            )
        )
    )
    sentinel = np.broadcast_to(
        np.arange(len(metadata), dtype=float)[:, None, None],
        (len(metadata), 2, 3),
    ).copy()
    mapped_sentinel = apply_row_map(sentinel, first_map)
    shared_mapping_error = float(
        np.max(np.abs(mapped_sentinel - first_map.astype(float)[:, None, None]))
    )
    autocorrelation_error = 0.0
    for block in blocks.blocks:
        indices = block.chronological_indices
        offset = int(schedule.offsets[0, block.block_index])
        for feature in range(response.shape[2]):
            original = result.reduced_state.residuals[indices, 0, feature]
            shifted = np.roll(original, offset)
            autocorrelation_error = max(
                autocorrelation_error,
                float(
                    np.max(
                        np.abs(
                            _circular_autocorrelation(original)
                            - _circular_autocorrelation(shifted)
                        )
                    )
                ),
            )
    observed_extreme = extremeness(result.observed_corrected_statistic, tail=0)
    null_feature_observed = float(observed_extreme[0, 0])
    positive_feature_observed = float(observed_extreme[0, 1])
    positive_exceeds_null = bool(
        positive_feature_observed > float(np.max(result.null_max_distribution))
    )
    if not positive_exceeds_null:
        raise RevisionConfigError(
            "Synthetic positive effect was not more extreme than the null permutations."
        )
    if nuisance_preservation_error > 1e-12 or shared_mapping_error != 0.0:
        raise RevisionConfigError(
            "Synthetic reconstruction did not preserve nuisance fit or shared mapping."
        )
    if autocorrelation_error > 1e-10:
        raise RevisionConfigError(
            "Circular shifting did not preserve within-block circular autocorrelation."
        )
    summary = {
        "status": "ok",
        "scope": "synthetic_backend_validation_only",
        "study_eeg_loaded": False,
        "study_predictors_loaded": False,
        "study_model_fitted": False,
        "simulation": {
            "participants": int(metadata["subject_id"].nunique()),
            "runs_per_participant": 2,
            "events_per_run": 5,
            "residual_process": "within-block AR(1)",
            "residual_ar_coefficient": 0.7,
            "nuisance_coefficient": 3.5,
            "null_target_coefficient": 0.0,
            "positive_target_coefficient": 2.5,
        },
        "schedule": {
            "algorithm": SCHEDULE_ALGORITHM,
            "seed": seed,
            "effective_seed": schedule.effective_seed,
            "n_permutations": schedule.n_permutations,
            "schedule_sha256": schedule.schedule_sha256,
            "ordered_event_ids_sha256": blocks.ordered_event_ids_sha256,
            "block_identity_sha256": blocks.block_identity_sha256,
            "rows": blocks.n_rows,
            "blocks": len(blocks.blocks),
            "movable_blocks": len(blocks.movable_blocks),
            "singleton_blocks": len(blocks.singleton_blocks),
            "identity_redraws": schedule.identity_redraws,
            "duplicate_redraws": schedule.duplicate_redraws,
        },
        "freedman_lane": {
            "residual_definition": result.reduced_state.residual_definition,
            "maximum_observed_reconstruction_error": result.reduced_state.maximum_reconstruction_error,
            "maximum_permuted_reconstruction_error": result.backend_metadata[
                "maximum_permuted_reconstruction_error"
            ],
            "nuisance_preservation_error": nuisance_preservation_error,
            "full_model_refit_each_permutation": True,
            "mixed_model_fit_count": result.model_fit_count,
            "reduced_design_rank": result.reduced_state.fixed_design_rank,
            "full_design_rank": result.full_design_rank,
        },
        "temporal_and_mapping": {
            "maximum_circular_autocorrelation_error": autocorrelation_error,
            "shared_channel_time_mapping_error": shared_mapping_error,
        },
        "statistics": {
            "correction": result.correction,
            "tail": result.tail,
            "monte_carlo_formula": "(1 + count(null_max >= observed_extremeness)) / (B + 1)",
            "null_feature_observed_tfce": null_feature_observed,
            "null_feature_corrected_p": float(result.corrected_p_values[0, 0]),
            "positive_feature_observed_tfce": positive_feature_observed,
            "positive_feature_corrected_p": float(result.corrected_p_values[0, 1]),
            "positive_feature_exceeds_every_null_maximum": positive_exceeds_null,
            "null_distribution_min": float(np.min(result.null_max_distribution)),
            "null_distribution_max": float(np.max(result.null_max_distribution)),
        },
        "api": dict(result.backend_metadata),
    }
    return summary, schedule
