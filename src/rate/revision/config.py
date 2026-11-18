"""Loading and fail-closed validation for the frozen Cerebral Cortex revision."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from rate.config import ConfigValidationError, load_yaml_config

REVISION_ID = "cercor_revision_2026"
DEFAULT_REVISION_CONFIG_PATH = Path("config/cercor_revision_2026.yaml")

# SHA-256 of the complete key/container/type structure of the frozen YAML. Values
# are intentionally excluded: semantic constraints below provide useful errors,
# while this fingerprint catches missing, unknown, and mistyped fields everywhere.
FROZEN_STRUCTURE_SHA256 = (
    "fada350741e47f783de14f73dc6a4e7a8c77f38d5cf461f13604bb5441ed4a95"
)
FROZEN_SCIENTIFIC_SETTINGS_SHA256 = (
    "659fb10ab95ec7edf46d87e110bbcb74fd0c2dc3d82171a7f7e983dfe5f62d2b"
)

FROZEN_VARIANTS = {
    "primary_no_epoch_correction",
    "sensitivity_early_baseline",
    "sensitivity_preonset_detrend",
    "legacy_whole_epoch_correction",
}
PERMUTATION_LEVELS = ("smoke", "intermediate", "definitive")
PERMUTATION_COUNTS = {"smoke": 25, "intermediate": 1000, "definitive": 5000}
SEED_CONTRASTS = (
    "self_rate",
    "other_rate",
    "difference_rate",
    "nested_drop_self_rate",
    "nested_drop_other_rate",
    "other_rate_positive_latency",
    "other_rate_occupancy_adjusted",
    "self_rate_no_duration",
)


class RevisionConfigError(ConfigValidationError):
    """Raised when the frozen revision configuration is unsafe or inconsistent."""


@dataclass(frozen=True)
class RevisionConfig:
    """Validated revision configuration exposed to future workflow code."""

    source_path: Path
    data: Mapping[str, Any]
    config_hash: str
    structure_hash: str
    operational_overrides: Mapping[str, Any] = field(default_factory=dict)
    source_data: Mapping[str, Any] | None = None

    @property
    def revision(self) -> Mapping[str, Any]:
        """Return the validated revision section."""
        return self.data[REVISION_ID]

    def snapshot(self) -> dict[str, Any]:
        """Return a defensive copy suitable for provenance serialization."""
        source = self.source_data if self.source_data is not None else self.data
        return copy.deepcopy(dict(source))


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _effective_configuration(raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply the opt-in output relocation used by the isolated v1 workflow.

    The frozen source file and its hash remain the scientific configuration
    identity.  Only the machine-specific output root is replaced, and the
    replacement is recorded explicitly in every manifest snapshot.
    """
    effective = copy.deepcopy(dict(raw))
    requested = os.environ.get("RATE_REPRO_OUTPUT_ROOT")
    if not requested:
        return effective, {}

    output_root = Path(requested).expanduser().resolve(strict=False)
    if not output_root.is_absolute() or output_root.name != REVISION_ID:
        raise RevisionConfigError(
            f"RATE_REPRO_OUTPUT_ROOT must be an absolute path ending in {REVISION_ID!r}."
        )
    if output_root.exists() and output_root.is_symlink():
        raise RevisionConfigError("RATE_REPRO_OUTPUT_ROOT may not be a symlink.")

    protected_text = os.environ.get("RATE_REPRO_PROTECTED_ROOTS", "")
    protected = [
        Path(value).expanduser().resolve(strict=False)
        for value in protected_text.split(os.pathsep)
        if value
    ]
    repository_text = os.environ.get("RATE_REPRO_REPOSITORY_ROOT")
    if not protected or not repository_text:
        raise RevisionConfigError(
            "Output relocation requires RATE_REPRO_PROTECTED_ROOTS and "
            "RATE_REPRO_REPOSITORY_ROOT so isolation can be checked."
        )
    repository = Path(repository_text).expanduser().resolve(strict=False)
    forbidden = [repository, *protected]
    for root in forbidden:
        if _is_relative_to(output_root, root) or _is_relative_to(root, output_root):
            raise RevisionConfigError(
                f"Reproduction output root overlaps a protected path: {root}"
            )

    original = str(effective[REVISION_ID]["paths"]["revised_output_root"])
    effective[REVISION_ID]["paths"]["revised_output_root"] = str(output_root)
    return effective, {
        "kind": "isolated_reproduction_output_root",
        "environment_variable": "RATE_REPRO_OUTPUT_ROOT",
        "frozen_source_value": original,
        "effective_value": str(output_root),
        "scientific_settings_changed": False,
    }


def canonical_json(payload: Mapping[str, Any]) -> str:
    """Serialize a mapping deterministically for hashing and manifests."""
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )


def configuration_hash(payload: Mapping[str, Any]) -> str:
    """Return the deterministic SHA-256 of a complete configuration snapshot."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def configuration_structure_hash(payload: Mapping[str, Any]) -> str:
    """Hash every mapping key, container position, and scalar type."""
    structure: list[tuple[str, str]] = []

    def visit(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            structure.append((path, "object"))
            for key in sorted(value):
                if not isinstance(key, str):
                    raise RevisionConfigError(
                        f"Configuration key at {path} is not a string: {key!r}"
                    )
                visit(value[key], f"{path}.{key}")
            return
        if isinstance(value, list):
            structure.append((path, "array"))
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
            return
        if value is None:
            scalar_type = "null"
        elif isinstance(value, bool):
            scalar_type = "boolean"
        elif isinstance(value, int):
            scalar_type = "integer"
        elif isinstance(value, float):
            scalar_type = "number"
        elif isinstance(value, str):
            scalar_type = "string"
        else:
            raise RevisionConfigError(
                f"Unsupported value type at {path}: {type(value).__name__}"
            )
        structure.append((path, scalar_type))

    visit(payload, "$")
    encoded = json.dumps(structure, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def scientific_settings_hash(revision: Mapping[str, Any]) -> str:
    """Hash frozen decisions while excluding operational state and machine path."""
    scientific = copy.deepcopy(dict(revision))
    scientific["paths"].pop("revised_output_root")
    scientific["protocol"].pop("status")
    scientific["protocol"].pop("execution_enabled")
    scientific["inference"].pop("implementation_status")
    scientific["provenance_manifest"].pop("implementation_status")
    return configuration_hash(scientific)


def load_cercor_revision_config(
    path: Path | str = DEFAULT_REVISION_CONFIG_PATH,
) -> RevisionConfig:
    """Load and validate the authoritative Cerebral Cortex revision YAML."""
    source_path = Path(path).expanduser().resolve()
    raw = load_yaml_config(source_path)
    _validate_required_sections(raw)
    structure_hash = configuration_structure_hash(raw)
    if structure_hash != FROZEN_STRUCTURE_SHA256:
        raise RevisionConfigError(
            "Revision configuration structure differs from the frozen specification "
            f"(expected {FROZEN_STRUCTURE_SHA256}, got {structure_hash}). "
            "A field is missing, unknown, reordered in a scientific list, or has the wrong type."
        )
    source_hash = configuration_hash(raw)
    effective, operational_overrides = _effective_configuration(raw)
    _validate_scientific_invariants(effective[REVISION_ID])
    return RevisionConfig(
        source_path=source_path,
        data=effective,
        config_hash=source_hash,
        structure_hash=structure_hash,
        operational_overrides=operational_overrides,
        source_data=copy.deepcopy(raw),
    )


def _validate_required_sections(payload: Mapping[str, Any]) -> None:
    if set(payload) != {REVISION_ID}:
        raise RevisionConfigError(
            f"Configuration root must contain only {REVISION_ID!r}."
        )
    revision = payload.get(REVISION_ID)
    if not isinstance(revision, Mapping):
        raise RevisionConfigError(f"{REVISION_ID} must be an object.")
    required = {
        "protocol",
        "paths",
        "population",
        "events",
        "eeg_time",
        "epoch_variants",
        "inference",
        "behavioural",
        "eeg_models",
        "partner_overlap_controls",
        "direct_contrast",
        "nested_models",
        "variance_partition",
        "superseded_analyses",
        "provenance_manifest",
        "decision_gates",
    }
    missing = sorted(required.difference(revision))
    unknown = sorted(set(revision).difference(required))
    if missing or unknown:
        raise RevisionConfigError(
            f"Invalid revision sections; missing={missing}, unknown={unknown}."
        )


def _value(mapping: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = mapping
    for part in dotted_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise RevisionConfigError(
                f"Missing required revision setting: {dotted_path}"
            )
        current = current[part]
    return current


def _require_equal(mapping: Mapping[str, Any], path: str, expected: Any) -> None:
    actual = _value(mapping, path)
    if actual != expected:
        raise RevisionConfigError(
            f"Frozen setting {path} must be {expected!r}; got {actual!r}."
        )


def _validate_scientific_invariants(revision: Mapping[str, Any]) -> None:
    frozen_values = {
        "protocol.id": REVISION_ID,
        "protocol.frozen_date": "2026-09-03",
        "paths.revision_namespace": REVISION_ID,
        "population.complete_analysed_participants": 32,
        "population.common_case.observations": 4747,
        "population.common_case.participants": 30,
        "population.common_case.dyads": 15,
        "population.common_case.row_key": "event_id",
        "population.common_case.order_key": [
            "subject_id",
            "run",
            "self_ipu_onset",
            "event_id",
        ],
        "population.common_case.require_identical_rows_for_comparative_models": True,
        "population.common_case.require_identical_rows_across_permutations": True,
        "population.latency_subsets.positive.observations": 3675,
        "population.latency_subsets.negative.observations": 1070,
        "population.latency_subsets.zero.observations": 2,
        "events.minimum_ipu_duration_s": 0.3,
        "events.minimum_syllables": 3,
        "eeg_time.extraction_window_s.start": -2.0,
        "eeg_time.extraction_window_s.end": 0.5,
        "eeg_time.confirmatory_pre_onset_window_s.start": -2.0,
        "eeg_time.confirmatory_pre_onset_window_s.end": 0.0,
        "eeg_time.confirmatory_pre_onset_window_s.end_inclusive": False,
        "eeg_time.confirmatory_pre_onset_window_s.expected_samples_at_64_hz": 128,
        "epoch_variants.primary": "primary_no_epoch_correction",
    }
    for path, expected in frozen_values.items():
        _require_equal(revision, path, expected)

    latency_total = sum(
        int(_value(revision, f"population.latency_subsets.{label}.observations"))
        for label in ("positive", "negative", "zero")
    )
    if latency_total != 4747:
        raise RevisionConfigError(
            "Latency subset counts must sum to the 4,747 common-case observations."
        )

    output_root = Path(str(_value(revision, "paths.revised_output_root"))).expanduser()
    if output_root.name != REVISION_ID:
        raise RevisionConfigError(
            f"Revised output root must end with the namespace {REVISION_ID!r}."
        )

    _validate_time_windows(revision)
    _validate_epoch_variants(revision)
    _validate_permutations(revision)
    _validate_self_rate_eeg_inference(revision)
    _validate_partner_rate_eeg_inference(revision)
    _validate_direct_contrast(revision)
    _validate_local_specificity(revision)
    _validate_behavioural_inference_controls(revision)
    frozen_hash = scientific_settings_hash(revision)
    if frozen_hash != FROZEN_SCIENTIFIC_SETTINGS_SHA256:
        raise RevisionConfigError(
            "Scientific settings differ from the frozen protocol "
            f"(expected {FROZEN_SCIENTIFIC_SETTINGS_SHA256}, got {frozen_hash})."
        )


def _validate_time_windows(revision: Mapping[str, Any]) -> None:
    start = float(_value(revision, "eeg_time.confirmatory_pre_onset_window_s.start"))
    end = float(_value(revision, "eeg_time.confirmatory_pre_onset_window_s.end"))
    inclusive = bool(
        _value(revision, "eeg_time.confirmatory_pre_onset_window_s.end_inclusive")
    )
    if start >= end:
        raise RevisionConfigError("Confirmatory time interval must have start < end.")
    if end > 0 or (math.isclose(end, 0.0) and inclusive):
        raise RevisionConfigError(
            "Confirmatory time interval must not contain any sample with t >= 0."
        )
    extraction_start = float(_value(revision, "eeg_time.extraction_window_s.start"))
    extraction_end = float(_value(revision, "eeg_time.extraction_window_s.end"))
    if start < extraction_start or end > extraction_end:
        raise RevisionConfigError(
            "Confirmatory interval must be contained within the extraction interval."
        )
    sfreq = float(_value(revision, "paths.continuous_input_sampling_hz"))
    expected_samples = int(
        _value(
            revision,
            "eeg_time.confirmatory_pre_onset_window_s.expected_samples_at_64_hz",
        )
    )
    calculated_samples = int(round((end - start) * sfreq))
    if calculated_samples != expected_samples:
        raise RevisionConfigError(
            f"Confirmatory interval implies {calculated_samples} samples, not the frozen {expected_samples}."
        )


def _validate_epoch_variants(revision: Mapping[str, Any]) -> None:
    variants = _value(revision, "epoch_variants.variants")
    if not isinstance(variants, Mapping) or set(variants) != FROZEN_VARIANTS:
        raise RevisionConfigError(
            f"Epoch variants must be exactly {sorted(FROZEN_VARIANTS)}; got {sorted(variants) if isinstance(variants, Mapping) else variants!r}."
        )
    if variants["primary_no_epoch_correction"]["baseline"] is not None:
        raise RevisionConfigError(
            "Primary revised preprocessing must not apply baseline correction."
        )
    if variants["primary_no_epoch_correction"]["detrend"] is not None:
        raise RevisionConfigError(
            "Primary revised preprocessing must not apply epoch-wise detrending."
        )

    for variant_id, settings in variants.items():
        if variant_id == "legacy_whole_epoch_correction":
            if settings.get("definitive") is not False:
                raise RevisionConfigError(
                    "Legacy whole-epoch correction must be non-definitive."
                )
            continue
        baseline = settings.get("baseline")
        if baseline is not None:
            end = float(baseline["end_s"])
            inclusive = bool(baseline["end_inclusive"])
            if end > 0 or (math.isclose(end, 0.0) and inclusive):
                raise RevisionConfigError(
                    f"Revised variant {variant_id} uses post-onset baseline information."
                )
        detrend = settings.get("detrend")
        if detrend is not None:
            if detrend.get("fit_time_expression") != "t < 0":
                raise RevisionConfigError(
                    f"Revised variant {variant_id} must fit its trend using only t < 0."
                )
            if detrend.get("prohibit_fit_information_at_or_after_onset") is not True:
                raise RevisionConfigError(
                    f"Revised variant {variant_id} does not prohibit post-onset trend fitting."
                )
        if settings.get("confirmatory_time_expression") != "t < 0":
            raise RevisionConfigError(
                f"Revised variant {variant_id} must restrict confirmatory inference to t < 0."
            )


def _validate_permutations(revision: Mapping[str, Any]) -> None:
    inference = _value(revision, "inference")
    if inference["method"] != "reduced_model_freedman_lane_equivalent":
        raise RevisionConfigError(
            "Inference must use the frozen nuisance-aware reduced-model construction."
        )
    kind = str(_value(revision, "inference.permutation_scheme.kind"))
    if "shuffle" in kind and "circular_shift" not in kind:
        raise RevisionConfigError(
            "Unrestricted individual-trial shuffling is prohibited."
        )
    if kind != "circular_shift_reduced_model_residuals":
        raise RevisionConfigError(
            "Definitive inference must use the frozen constrained residual-shift target."
        )
    scheme = inference["permutation_scheme"]
    expected_scheme_values = {
        "group_by": ["subject_id", "run"],
        "order_by": ["self_ipu_onset", "event_id"],
        "offset_sampling.distribution": "uniform_discrete",
        "offset_sampling.support": "0_to_n_events_in_group_minus_1_inclusive",
        "offset_sampling.applies_to": "groups_with_more_than_one_event",
        "groups_with_fewer_than_two_events": "retain_fixed_and_report_count",
        "individual_movable_blocks_may_receive_zero": True,
        "exclude_only_global_identity": True,
        "unique_global_schedules_within_run": True,
        "duplicate_schedule_action": "deterministic_redraw",
        "transformation_space": "direct_product_of_within_block_cyclic_groups",
        "one_shift_for_all_features_of_event": True,
        "preserve_neighbor_order": True,
        "preserve_overlapping_epoch_relationships": True,
        "preserve_rows_and_sample_size": True,
        "prohibit_missingness_changes": True,
        "prohibit_ordinary_trial_shuffle_fallback": True,
        "schedule_independent_of": [
            "eeg_values",
            "predictor_values",
            "preprocessing_variant",
            "observed_statistics",
        ],
    }
    for path, expected in expected_scheme_values.items():
        _require_equal(scheme, path, expected)
    amendment = scheme["amendment"]
    if amendment["date"] != "2026-09-03" or amendment["timing"] != (
        "before_any_revised_scientific_model_or_result_was_inspected"
    ):
        raise RevisionConfigError(
            "The circular-shift amendment record is missing or inconsistent."
        )
    stages = inference["permutation_stages"]
    if set(stages) != set(PERMUTATION_LEVELS):
        raise RevisionConfigError(
            f"Permutation stages must be exactly {PERMUTATION_LEVELS}."
        )
    all_seeds: list[int] = []
    for level in PERMUTATION_LEVELS:
        stage = stages[level]
        count = stage["n_permutations"]
        if isinstance(count, bool) or not isinstance(count, int):
            raise RevisionConfigError(
                f"Permutation count for {level} must be an integer."
            )
        if count != PERMUTATION_COUNTS[level]:
            qualifier = "at least " if level == "definitive" else "exactly "
            raise RevisionConfigError(
                f"Permutation count for {level} must be {qualifier}{PERMUTATION_COUNTS[level]}; got {count}."
            )
        seeds = stage["seeds"]
        if set(seeds) != set(SEED_CONTRASTS):
            raise RevisionConfigError(
                f"Seed keys for {level} do not match the frozen contrasts."
            )
        namespace = int(stage["seed_namespace"])
        for offset, contrast in enumerate(SEED_CONTRASTS, start=1):
            seed = seeds[contrast]
            if (
                isinstance(seed, bool)
                or not isinstance(seed, int)
                or seed != namespace * 10 + offset
            ):
                raise RevisionConfigError(
                    f"Invalid frozen seed for {level}.{contrast}: {seed!r}."
                )
            all_seeds.append(seed)
    if len(all_seeds) != len(set(all_seeds)):
        raise RevisionConfigError(
            "All permutation seeds must be unique across stages and contrasts."
        )

    status = inference["implementation_status"]
    expected_status_keys = {
        "permutation_backend",
        "self_rate_primary",
        "partner_rate_primary",
        "self_rate_preprocessing_sensitivities",
        "joint_models",
        "direct_contrast",
        "f_statistics",
    }
    if not isinstance(status, Mapping) or set(status) != expected_status_keys:
        raise RevisionConfigError(
            "Inference implementation status must contain the exact per-analysis states."
        )
    if status["permutation_backend"] != "verified_ready":
        raise RevisionConfigError(
            "The constrained permutation backend is not verified."
        )
    if (
        status["self_rate_preprocessing_sensitivities"]
        != "verified_ready_for_preliminary_execution"
    ):
        raise RevisionConfigError(
            "Self-rate preprocessing sensitivities are not qualified for execution."
        )
    for key in ("joint_models", "direct_contrast", "f_statistics"):
        if not str(status[key]).startswith("unqualified_"):
            raise RevisionConfigError(f"{key} must remain explicitly unqualified.")

    sensitivity = inference["self_rate_preprocessing_sensitivity_amendment"]
    expected_sensitivity = {
        "date": "2026-09-15",
        "timing": "before_either_self_rate_preprocessing_sensitivity_inferential_run",
        "result_informed": False,
        "variants": [
            "sensitivity_early_baseline",
            "sensitivity_preonset_detrend",
        ],
        "initial_execution_target": 500,
        "extension_targets": [1000, 5000],
        "initial_stage_label": "preliminary_priority_guiding_not_manuscript_final",
        "inherit_intermediate_gate_thresholds": False,
        "run_both_regardless_of_first_result": True,
        "automatic_extension_from_observed_result": False,
        "eventual_manuscript_stopping_policy": "not_decided_by_this_amendment",
        "scientific_run_identity_independent_of_execution_target": True,
        "preserve_target_specific_summaries": True,
    }
    for key, expected in expected_sensitivity.items():
        if sensitivity.get(key) != expected:
            raise RevisionConfigError(
                f"Self-rate sensitivity amendment {key} must be {expected!r}."
            )
    sensitivity_schedule = sensitivity["schedule"]
    expected_schedule = {
        "seed": 2026090321,
        "capacity": 5000,
        "prefix_targets": [500, 1000, 5000],
        "same_across_preprocessing_variants": True,
        "first_1000_compatible_with_existing_intermediate_schedule": True,
        "historical_definitive_seed": 2026090331,
        "replaces_historical_definitive_schedule": False,
    }
    if sensitivity_schedule != expected_schedule:
        raise RevisionConfigError(
            "Self-rate sensitivity schedule settings changed from the amendment."
        )
    corrected = sensitivity["corrected_p_value"]
    if corrected != {
        "use_actual_completed_count": True,
        "denominator_at_initial_target": 501,
    }:
        raise RevisionConfigError(
            "Self-rate sensitivity corrected-p execution settings changed."
        )


def _validate_direct_contrast(revision: Mapping[str, Any]) -> None:
    _require_equal(
        revision, "direct_contrast.mean_rate", "(self_rate_z + other_rate_z) / 2"
    )
    _require_equal(
        revision, "direct_contrast.difference_rate", "(self_rate_z - other_rate_z) / 2"
    )
    _require_equal(
        revision,
        "direct_contrast.coefficient_identity",
        "beta_difference_rate = beta_self_rate - beta_other_rate",
    )
    _require_equal(revision, "direct_contrast.require_algebraic_verification", True)
    _require_equal(
        revision,
        "direct_contrast.require_synthetic_unit_test_before_scientific_fit",
        True,
    )


def _validate_self_rate_eeg_inference(revision: Mapping[str, Any]) -> None:
    """Reject drift from the prospective Step 7 inference amendment."""
    expected = {
        "inference.self_rate_gatekeeper_amendment.date": "2026-09-03",
        "inference.self_rate_gatekeeper_amendment.timing": "before_corrected_eeg_analysis",
        "inference.self_rate_gatekeeper_amendment.result_informed": False,
        "inference.tfce.start": 0.0,
        "inference.tfce.step": 0.2,
        "inference.tfce.height_power": 2.0,
        "inference.tfce.extent_power": 0.5,
        "inference.tfce.tails": "two_sided_separate_signed_tfce_with_joint_maximum",
        "inference.tfce.retain_original_t_sign_for_direction": True,
        "inference.tfce.adjacency.sensor_template": "mne_packaged_biosemi64",
        "inference.tfce.adjacency.require_bijective_exact_channel_set": True,
        "inference.tfce.adjacency.prohibit_drop_substitution_or_result_derived_graph": True,
        "inference.tfce.adjacency.reorder_to_frozen_epoch_channel_order": True,
        "inference.tfce.adjacency.matrix_representation": "symmetric_binary_zero_diagonal",
        "inference.tfce.adjacency.require_no_isolated_sensors": True,
        "inference.tfce.adjacency.require_connected_sensor_graph": True,
        "inference.tfce.adjacency.expected_matrix_sha256": "c34d58a54a55adf389124cda599272c7af51d9a9e40b8434799b3444ec3e7da0",
        "inference.tfce.adjacency.expected_undirected_edge_count": 211,
        "inference.tfce.adjacency.temporal": "immediately_consecutive_samples_only_no_first_last_wrap",
        "inference.tfce.adjacency.combined": "sensor_neighbors_same_time_or_same_sensor_consecutive_time",
        "inference.tfce.adjacency.flattening": "c_order_channel_major_flat_index_equals_channel_index_times_n_times_plus_time_index",
        "eeg_models.self_rate_primary.full_formula": "EEG ~ self_rate + latency + duration_s + time_within_run + run + (1 | subject_id)",
        "eeg_models.self_rate_primary.reduced_formula": "EEG ~ latency + duration_s + time_within_run + run + (1 | subject_id)",
        "eeg_models.self_rate_primary.tested_predictor": "self_rate",
        "eeg_models.self_rate_primary.statistic": "partial_t_for_standardized_self_rate",
        "eeg_models.self_rate_primary.eeg_units": "volts",
        "eeg_models.self_rate_primary.numerical_fitting.amendment.date": "2026-09-06",
        "eeg_models.self_rate_primary.numerical_fitting.amendment.trigger": "one_reproducible_reduced_model_feature_nonconvergence_in_original_volt_scale_fit",
        "eeg_models.self_rate_primary.numerical_fitting.amendment.timing": "before_any_focal_full_model_tfce_or_permutation_result_was_available",
        "eeg_models.self_rate_primary.numerical_fitting.amendment.result_informed": False,
        "eeg_models.self_rate_primary.numerical_fitting.amendment.scientific_model_and_inferential_procedure_unchanged": True,
        "eeg_models.self_rate_primary.numerical_fitting.response_scaling.input_unit": "volts",
        "eeg_models.self_rate_primary.numerical_fitting.response_scaling.fitting_unit": "microvolts",
        "eeg_models.self_rate_primary.numerical_fitting.response_scaling.output_unit": "volts",
        "eeg_models.self_rate_primary.numerical_fitting.response_scaling.scale_factor": 1000000.0,
        "eeg_models.self_rate_primary.numerical_fitting.response_scaling.apply_before_every_model_fit": True,
        "eeg_models.self_rate_primary.numerical_fitting.response_scaling.apply_to_observed_and_reconstructed_permutation_responses": True,
        "eeg_models.self_rate_primary.numerical_fitting.response_scaling.source_eeg_and_event_hashes_unchanged": True,
        "eeg_models.self_rate_primary.numerical_fitting.optimizer.reml": True,
        "eeg_models.self_rate_primary.numerical_fitting.optimizer.sequence": [
            "lbfgs",
            "bfgs",
            "cg",
        ],
        "eeg_models.self_rate_primary.numerical_fitting.optimizer.maxiter": 2000,
        "eeg_models.self_rate_primary.numerical_fitting.optimizer.disp": False,
        "eeg_models.self_rate_primary.numerical_fitting.optimizer.full_output": True,
        "eeg_models.self_rate_primary.numerical_fitting.optimizer.square_root_covariance_parameterization": True,
        "eeg_models.self_rate_primary.numerical_fitting.optimizer.warm_start_next_from_previous_final_parameters": True,
        "eeg_models.self_rate_primary.numerical_fitting.optimizer.stop_at_first_convergence": True,
        "eeg_models.self_rate_primary.numerical_fitting.optimizer.choice_independent_of_focal_effect": True,
        "eeg_models.self_rate_primary.numerical_fitting.optimizer.all_optimizer_failure_action": "fail_entire_gate",
        "eeg_models.self_rate_primary.numerical_fitting.diagnostics.record_every_attempt": True,
        "eeg_models.self_rate_primary.numerical_fitting.diagnostics.raw_library_boundary_warning_label": "unit_dependent_absolute_covariance_threshold",
        "eeg_models.self_rate_primary.numerical_fitting.diagnostics.boundary_warning_action": "diagnostic_only",
        "eeg_models.self_rate_primary.map_representation.shape": [64, 128],
        "eeg_models.self_rate_primary.map_representation.axis_order": [
            "channel",
            "time",
        ],
        "eeg_models.self_rate_primary.map_representation.t_units": "dimensionless",
        "eeg_models.self_rate_primary.map_representation.microvolt_display_conversion": "beta_only",
        "eeg_models.self_rate_primary.significant_components.threshold": "corrected_p <= 0.05",
        "eeg_models.self_rate_primary.significant_components.split_positive_and_negative_t_before_components": True,
        "eeg_models.self_rate_primary.intermediate_gate.n_permutations": 1000,
        "eeg_models.self_rate_primary.intermediate_gate.seed": 2026090321,
        "eeg_models.self_rate_primary.intermediate_gate.minimum_possible_p": "1 / 1001",
        "eeg_models.self_rate_primary.stationarity_diagnostics.non_finite_residual_action": "hard_failure",
        "eeg_models.self_rate_primary.stationarity_diagnostics.diagnostic_warnings_only": True,
        "eeg_models.self_rate_primary.stationarity_diagnostics.severe_warning_fraction": 0.10,
        "eeg_models.self_rate_primary.stationarity_diagnostics.severe_warning_applies_to_first_four_thresholds_only": True,
    }
    for path, value in expected.items():
        _require_equal(revision, path, value)

    _require_equal(
        revision,
        "eeg_models.self_rate_primary.numerical_fitting.response_scaling.convert_back_to_volts",
        ["beta", "standard_error", "fitted_values", "residuals"],
    )
    _require_equal(
        revision,
        "eeg_models.self_rate_primary.numerical_fitting.response_scaling.scale_invariant_outputs",
        ["t", "tfce", "corrected_p"],
    )
    _require_equal(
        revision,
        "eeg_models.self_rate_primary.numerical_fitting.diagnostics.record",
        [
            "optimizer",
            "convergence_status",
            "iteration_history",
            "warnings",
            "final_selected_optimizer",
            "random_intercept_variance_microvolts_squared",
            "residual_variance_microvolts_squared",
            "scale_invariant_icc",
            "covariance_singularity",
            "hessian_diagnostics",
        ],
    )
    _require_equal(
        revision,
        "eeg_models.self_rate_primary.numerical_fitting.diagnostics.hard_failures",
        [
            "all_optimizers_nonconverged",
            "non_finite_results",
            "failed_reconstruction",
            "unusable_covariance",
        ],
    )

    expected_degrees = {"3": 3, "4": 4, "5": 11, "6": 6, "7": 14, "8": 26}
    _require_equal(
        revision,
        "inference.tfce.adjacency.expected_degree_distribution",
        expected_degrees,
    )
    expected_stationarity = {
        "absolute_end_to_end_linear_drift_residual_sd": 1.0,
        "absolute_half_mean_difference_residual_sd": 1.0,
        "half_variance_ratio_either_direction": 4.0,
        "wrap_jump_over_median_ordinary_adjacent_absolute_jump": 5.0,
        "absolute_lag1_autocorrelation_report_only": 0.8,
    }
    _require_equal(
        revision,
        "eeg_models.self_rate_primary.stationarity_diagnostics.thresholds",
        expected_stationarity,
    )


def _validate_partner_rate_eeg_inference(revision: Mapping[str, Any]) -> None:
    """Reject drift from the prospective Step 8 partner-rate amendment."""
    expected = {
        "eeg_models.partner_rate_primary.amendment.date": "2026-09-14",
        "eeg_models.partner_rate_primary.amendment.timing": "before_any_step8_partner_rate_eeg_model_call_or_result",
        "eeg_models.partner_rate_primary.amendment.result_informed": False,
        "eeg_models.partner_rate_primary.amendment.purpose": "resolve_partner_rate_duration_covariate_and_execution_specification",
        "eeg_models.partner_rate_primary.amendment.previous_ambiguity": "shared_primary_eeg_wording_named_upcoming_self_ipu_duration_without_a_partner_rate_specific_formula",
        "eeg_models.partner_rate_primary.amendment.resolution": "use_total_duration_of_the_exact_selected_adjacent_partner_ipu",
        "eeg_models.partner_rate_primary.full_formula": "EEG ~ partner_rate + latency + partner_duration_s + time_within_run + run + (1 | subject_id)",
        "eeg_models.partner_rate_primary.reduced_formula": "EEG ~ latency + partner_duration_s + time_within_run + run + (1 | subject_id)",
        "eeg_models.partner_rate_primary.tested_predictor": "partner_rate",
        "eeg_models.partner_rate_primary.statistic": "partial_t_for_standardized_partner_rate",
        "eeg_models.partner_rate_primary.source_columns.selected_partner_ipu_id": "selected_other_ipu_id",
        "eeg_models.partner_rate_primary.source_columns.partner_rate": "other_rate",
        "eeg_models.partner_rate_primary.source_columns.partner_syllable_count": "other_syllable_count",
        "eeg_models.partner_rate_primary.source_columns.partner_duration_s": "other_duration_s",
        "eeg_models.partner_rate_primary.source_columns.partner_offset_s": "other_offset_s",
        "eeg_models.partner_rate_primary.source_columns.latency": "latency_s",
        "eeg_models.partner_rate_primary.identities.partner_rate": "partner_syllable_count_divided_by_partner_duration_s",
        "eeg_models.partner_rate_primary.identities.latency": "self_onset_s_minus_partner_offset_s",
        "eeg_models.partner_rate_primary.identities.require_same_selected_partner_ipu": True,
        "eeg_models.partner_rate_primary.retain_latency_classes": [
            "negative_latency",
            "zero_latency",
            "positive_latency",
        ],
        "eeg_models.partner_rate_primary.numerical_fitting_source": "eeg_models.self_rate_primary.numerical_fitting",
        "eeg_models.partner_rate_primary.map_and_inference_source": "eeg_models.self_rate_primary_and_inference_tfce",
        "eeg_models.partner_rate_primary.beta_units": "volts_per_one_pooled_sd_increase_in_partner_rate",
        "eeg_models.partner_rate_primary.intermediate_gate.n_permutations": 1000,
        "eeg_models.partner_rate_primary.intermediate_gate.seed": 2026090322,
        "eeg_models.partner_rate_primary.intermediate_gate.minimum_possible_p": "1 / 1001",
        "eeg_models.partner_rate_primary.intermediate_gate.provisional_pass": "minimum_corrected_p <= 0.05",
        "eeg_models.partner_rate_primary.intermediate_gate.inconclusive_boundary": "0.05 < minimum_corrected_p <= 0.10",
        "eeg_models.partner_rate_primary.intermediate_gate.provisional_failure": "minimum_corrected_p > 0.10",
        "eeg_models.partner_rate_primary.intermediate_gate.escalation_recommendation_only": True,
        "eeg_models.partner_rate_primary.intermediate_gate.prohibit_5000_permutation_execution": True,
        "eeg_models.partner_rate_primary.intermediate_gate.manuscript_status": "intermediate_result_not_final",
        "eeg_models.partner_rate_primary.intermediate_gate.escalation_recommendation.provisional_pass": "recommend_later_definitive_escalation_for_final_precision",
        "eeg_models.partner_rate_primary.intermediate_gate.escalation_recommendation.inconclusive_boundary": "recommend_later_definitive_escalation_to_resolve_boundary",
        "eeg_models.partner_rate_primary.intermediate_gate.escalation_recommendation.provisional_failure": "do_not_recommend_escalation_because_1000_permutations_are_adequate_above_0.10",
        "eeg_models.partner_rate_primary.historical_comparison.role": "descriptive_only",
        "eeg_models.partner_rate_primary.historical_comparison.interval_s": [
            -0.8,
            -0.4,
        ],
        "eeg_models.partner_rate_primary.historical_comparison.sensor_region": "posterior",
        "eeg_models.partner_rate_primary.historical_comparison.prohibit_selection_or_retuning": True,
    }
    for path, value in expected.items():
        _require_equal(revision, path, value)

    stage = revision["inference"]["permutation_stages"]["intermediate"]
    primary = revision["eeg_models"]["partner_rate_primary"]
    if primary["intermediate_gate"]["n_permutations"] != stage["n_permutations"]:
        raise RevisionConfigError(
            "Partner-rate intermediate permutation count differs from the frozen stage."
        )
    if primary["intermediate_gate"]["seed"] != stage["seeds"]["other_rate"]:
        raise RevisionConfigError(
            "Partner-rate intermediate seed differs from the frozen other-rate seed."
        )


def _validate_local_specificity(revision: Mapping[str, Any]) -> None:
    expected = {
        "behavioural.local_specificity.amendment.date": "2026-09-03",
        "behavioural.local_specificity.amendment.timing": "before_examining_revised_scientific_results",
        "behavioural.local_specificity.partner_pool": "same_partner_speaker_dyad_task_run_canonical_eligible_partner_ipus",
        "behavioural.local_specificity.sequence_order_by": [
            "partner_onset",
            "partner_offset",
            "stable_annotation_or_event_id",
        ],
        "behavioural.local_specificity.selected_adjacent_anchor": "selected_partner_ipu_identifier",
        "behavioural.local_specificity.selection": "immediately_preceding_eligible_ipu_in_partner_sequence",
        "behavioural.local_specificity.never_cross_boundaries": [
            "partner_speaker",
            "dyad_id",
            "task",
            "run",
        ],
        "behavioural.local_specificity.never_reuse_selected_adjacent_ipu": True,
        "behavioural.local_specificity.additional_time_window_s": None,
        "behavioural.local_specificity.require_candidate_offset_strictly_before_self_onset": True,
        "behavioural.local_specificity.timing_violation_action": "mark_unavailable_and_report",
    }
    for path, value in expected.items():
        _require_equal(revision, path, value)


def _validate_behavioural_inference_controls(revision: Mapping[str, Any]) -> None:
    """Reject any drift from the prospective Step 6 inference amendment."""
    expected = {
        "behavioural.inference_controls_amendment.date": "2026-09-03",
        "behavioural.inference_controls_amendment.timing": "before_scientific_execution",
        "behavioural.inference_controls_amendment.result_informed": False,
        "behavioural.inference_controls_amendment.standalone_adjacent_and_lag2_comparisons": "withdrawn_because_they_conflicted_with_the_frozen_joint_specificity_model",
        "behavioural.optimiser.primary.name": "bobyqa",
        "behavioural.optimiser.primary.maxfun": 200000,
        "behavioural.optimiser.primary.derivatives_enabled": True,
        "behavioural.optimiser.retry_after_primary_convergence_failure.name": "nloptwrap",
        "behavioural.optimiser.retry_after_primary_convergence_failure.maxeval": 200000,
        "behavioural.optimiser.retain_primary_if_both_converge": True,
        "behavioural.optimiser.agreement.absolute_log_likelihood_tolerance": 0.0001,
        "behavioural.optimiser.agreement.focal_coefficient_tolerance": "1e-4 * (1 + abs(primary_focal_coefficient))",
        "behavioural.optimiser.agreement.material_disagreement_action": "stop_without_selecting_more_favourable_result",
        "behavioural.optimiser.random_effect_simplification_allowed_only_after": "both_optimisers_fail_or_model_remains_singular",
        "behavioural.convergence.optimizer_code": 0,
        "behavioural.convergence.no_lme4_convergence_warning": True,
        "behavioural.convergence.require_finite_estimates_and_likelihood": True,
        "behavioural.convergence.maximum_absolute_scaled_gradient": 0.002,
        "behavioural.convergence.require_finite_positive_definite_hessian": True,
        "behavioural.convergence.minimum_to_maximum_hessian_eigenvalue_ratio": 0.000001,
        "behavioural.convergence.record_all_raw_diagnostics": True,
        "behavioural.singularity.method": "lme4::isSingular",
        "behavioural.singularity.tolerance": 0.0001,
        "behavioural.reporting.confirmatory_inference.method": "maximum_likelihood_likelihood_ratio_test",
        "behavioural.reporting.confirmatory_inference.identical_rows_nuisance_and_random_effects": True,
        "behavioural.reporting.confirmatory_inference.reduced_model_change": "remove_only_tested_fixed_effect_and_retain_corresponding_random_slope",
        "behavioural.reporting.confirmatory_inference.report": [
            "likelihood_ratio_chi_square",
            "df_1",
            "p_value",
        ],
        "behavioural.reporting.confirmatory_inference.decision_gate_source": True,
        "behavioural.reporting.coefficient_table_inference.method": "lmerTest_Satterthwaite",
        "behavioural.reporting.diagnostics_detail.warning_only_no_observation_deletion_or_unplanned_model_selection": True,
        "behavioural.local_specificity.standalone_adjacent_or_lag2_models": False,
        "behavioural.local_specificity.comparison_sample_observations": 4642,
        "behavioural.local_specificity.joint_formula": "self_rate ~ other_rate_within + other_rate_between + other_rate_lag2_within + other_rate_lag2_between + latency + time_within_run + run + (1 | subject_id) + (0 + other_rate_within | subject_id) + (1 | dyad_id)",
        "behavioural.local_specificity.incremental_marginal_r2": "joint_full_minus_joint_reduced_without_immediate_other_rate_within_fixed_effect_same_rows_and_random_structure",
    }
    for path, value in expected.items():
        _require_equal(revision, path, value)

    expected_diagnostics = {
        "residual_versus_fitted_summaries",
        "standardized_residuals",
        "qq_data",
        "residual_skewness",
        "residual_excess_kurtosis",
        "design_condition_number",
        "vif_or_gvif",
        "participant_cooks_distances",
        "participant_dfbetas",
        "leave_one_participant_out_focal_coefficients",
    }
    actual_diagnostics = set(
        _value(revision, "behavioural.reporting.diagnostics_detail.record")
    )
    if actual_diagnostics != expected_diagnostics:
        raise RevisionConfigError(
            "Behavioural diagnostic outputs differ from the prospective amendment."
        )

    expected_thresholds = {
        "absolute_standardized_residual": 5.0,
        "proportion_absolute_standardized_residual_above_3": 0.01,
        "absolute_skewness": 1.0,
        "excess_kurtosis": 3.0,
        "condition_number_warning": 30.0,
        "condition_number_severe": 100.0,
        "vif_warning": 5.0,
        "vif_severe": 10.0,
        "participant_cooks_distance": "4 / 30",
        "absolute_participant_dfbeta": "2 / sqrt(30)",
        "leave_one_participant_out_sign_reversal": True,
        "leave_one_participant_out_relative_coefficient_change": 0.5,
    }
    thresholds = _value(revision, "behavioural.reporting.diagnostics_detail.thresholds")
    if thresholds != expected_thresholds:
        raise RevisionConfigError(
            "Behavioural diagnostic thresholds differ from the prospective amendment."
        )
