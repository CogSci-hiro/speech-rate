"""Focused regression tests for Step 7 level selection and dry-run safety."""

from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from rate.cli.commands import cercor_run_self_rate_eeg as step7_runner
from rate.revision import (
    GitState,
    RevisionConfigError,
    RevisionOutputGuard,
    RevisionRunSpec,
    RunLevel,
    ScientificRunMetadata,
    build_run_identity,
    load_cercor_revision_config,
)
from rate.revision.eeg_gatekeeper import (
    fit_full_model_maps,
    fit_full_t_only,
    null_maximum,
    run_resumable_null_batches,
    signed_two_sided_tfce,
    to_lmeeeg_formula,
)
from rate.revision.permutation import (
    build_permutation_blocks,
    fit_reduced_model_state,
    generate_permutation_schedule,
    reconstruct_permuted_response,
)

FROZEN_CONFIG = Path("config/cercor_revision_2026.yaml")


def _step7_spec(level: RunLevel) -> RevisionRunSpec:
    return RevisionRunSpec(
        analysis_name="self_rate_eeg_gatekeeper",
        preprocessing_variant="primary_no_epoch_correction",
        sample_id="common_case_4747_negative_time_64x128",
        model_or_contrast_id="self_rate_partial_t_two_sided_tfce",
        permutation_level=level,
    )


@pytest.mark.parametrize(
    ("level", "permutations", "seed", "reporting_status"),
    [
        (
            RunLevel.INTERMEDIATE,
            1000,
            2026090321,
            "intermediate_provisional_not_manuscript_final",
        ),
        (RunLevel.DEFINITIVE, 5000, 2026090331, "definitive_reported"),
    ],
)
def test_step7_stage_is_selected_from_requested_level(
    level: RunLevel,
    permutations: int,
    seed: int,
    reporting_status: str,
) -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)

    stage = step7_runner._step7_stage(config, level)

    assert stage["n_permutations"] == permutations
    assert stage["seeds"]["self_rate"] == seed
    assert step7_runner._reporting_status(level) == reporting_status


def test_step7_unsupported_level_fails_closed() -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)

    with pytest.raises(RevisionConfigError, match="intermediate and definitive"):
        step7_runner._step7_stage(config, RunLevel.DEVELOPMENT)
    with pytest.raises(RevisionConfigError, match="intermediate and definitive"):
        step7_runner._reporting_status(RunLevel.DEVELOPMENT)


def test_sensitivity_routing_target_and_preliminary_label() -> None:
    args = Namespace(
        preprocessing_variant="sensitivity_early_baseline",
        execution_target=500,
        level="intermediate",
    )
    assert step7_runner._sensitivity_execution_settings(args, partner_rate=False) == (
        "sensitivity_early_baseline",
        500,
    )
    assert (
        step7_runner._reporting_status(RunLevel.INTERMEDIATE, sensitivity_target=500)
        == "preliminary_priority_guiding_not_manuscript_final"
    )
    assert step7_runner._sensitivity_output_names(500)[-1] == (
        "self_rate_gatekeeper_summary_500.json"
    )
    assert step7_runner._reporting_status(
        RunLevel.INTERMEDIATE, sensitivity_target=1000
    ) == "authorized_extension_reporting_milestone_not_stopping_gate"
    assert step7_runner._reporting_status(
        RunLevel.INTERMEDIATE, sensitivity_target=5000
    ) == "authorized_extension_final_5000_permutations"


def test_sensitivity_target_is_required_and_primary_rejects_target() -> None:
    with pytest.raises(RevisionConfigError, match="requires --execution-target"):
        step7_runner._sensitivity_execution_settings(
            Namespace(
                preprocessing_variant="sensitivity_preonset_detrend",
                execution_target=None,
                level="intermediate",
            ),
            partner_rate=False,
        )
    with pytest.raises(RevisionConfigError, match="reserved"):
        step7_runner._sensitivity_execution_settings(
            Namespace(
                preprocessing_variant="primary_no_epoch_correction",
                execution_target=500,
                level="intermediate",
            ),
            partner_rate=False,
        )


def test_sensitivity_scientific_identity_is_target_independent() -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)
    spec = RevisionRunSpec(
        analysis_name="self_rate_eeg_preprocessing_sensitivity",
        preprocessing_variant="sensitivity_early_baseline",
        sample_id="common_case_4747_negative_time_64x128",
        model_or_contrast_id="self_rate_partial_t_two_sided_tfce",
        permutation_level=RunLevel.INTERMEDIATE,
    )
    identity = build_run_identity(config, spec)
    assert identity.endswith("__cfg-026bab8f4550__run-3f67ce57d9e6")
    assert "500" not in identity
    assert "sensitivity-early-baseline" in identity


def test_sensitivity_extension_manifest_schema_accepts_authorized_lineage(
    tmp_path: Path,
) -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)
    spec = RevisionRunSpec(
        analysis_name="self_rate_eeg_preprocessing_sensitivity",
        preprocessing_variant="sensitivity_early_baseline",
        sample_id="common_case_4747_negative_time_64x128",
        model_or_contrast_id="self_rate_partial_t_two_sided_tfce",
        permutation_level=RunLevel.INTERMEDIATE,
    )
    state = GitState(
        commit_hash="a" * 40,
        branch="revision/cercor-major-2026",
        detached=False,
        dirty=False,
        dirty_files=(),
        dirty_diff_sha256=None,
    )
    parent_manifest = tmp_path / "parent.json"
    plan = SimpleNamespace(
        config=config,
        spec=spec,
        run_identity=build_run_identity(config, spec),
        git_state=state,
        input_identities=(),
        output_paths=(tmp_path / "output.npz",),
        manifest_path=parent_manifest,
        validation_checks=("synthetic_manifest_check",),
        failures=(),
        warnings=(),
    )
    args = Namespace(
        resume=False,
        config=str(FROZEN_CONFIG),
        level=RunLevel.INTERMEDIATE.value,
        batch_size=5,
        permutation_workers=5,
        resume_from_implementation_commit=None,
        preprocessing_variant="sensitivity_early_baseline",
        execution_target=500,
    )
    step7_runner._load_or_create_manifest(
        args=args,
        plan=plan,
        scientific=ScientificRunMetadata(permutation_count=500),
    )
    extension_plan = SimpleNamespace(
        **{**vars(plan), "manifest_path": tmp_path / "extension.json"}
    )
    qualification = {
        "status": "qualified",
        "analysis": "sensitivity_early_baseline",
        "completed_permutations": 500,
        "schedule_sha256": "b" * 64,
        "prefix_500_null_maxima_sha256": "c" * 64,
        "parent_manifest": str(parent_manifest),
        "parent_manifest_sha256": "d" * 64,
        "parent_checkpoint": str(tmp_path / "checkpoint.npz"),
        "historical_500_checkpoint_sha256": "e" * 64,
        "extension_configuration_sha256": "f" * 64,
        "historical_snapshot_inventory": str(tmp_path / "snapshot.json"),
        "historical_snapshot_inventory_sha256": "1" * 64,
    }

    step7_runner._bootstrap_sensitivity_extension_manifest(
        path=extension_plan.manifest_path,
        parent_manifest=parent_manifest,
        plan=extension_plan,
        qualification=qualification,
    )

    payload = json.loads(extension_plan.manifest_path.read_text())
    assert payload["execution_control"]["automatic_extension_authorized"] is True
    assert payload["extension_authorization"]["fixed_final_target"] == 5000
    assert payload["parent_checkpoint_lineage"] == qualification

    payload["lifecycle"] |= {"status": "interrupted", "complete": False}
    step7_runner._write_manifest(extension_plan.manifest_path, payload)
    resumed, _ = step7_runner._load_or_create_manifest(
        args=Namespace(
            **{
                **vars(args),
                "resume": True,
                "execution_target": 1000,
            }
        ),
        plan=extension_plan,
        scientific=ScientificRunMetadata(permutation_count=1000),
    )
    assert resumed["lifecycle"]["status"] == "running"
    assert resumed["lifecycle"]["complete"] is False
    assert resumed["lifecycle"]["completed_at_utc"] is None

    source_commit = extension_plan.git_state.commit_hash
    changed_plan = SimpleNamespace(
        **{
            **vars(extension_plan),
            "git_state": GitState(
                commit_hash="9" * 40,
                branch="revision/cercor-major-2026",
                detached=False,
                dirty=False,
                dirty_files=(),
                dirty_diff_sha256=None,
            ),
        }
    )
    resumed, _ = step7_runner._load_or_create_manifest(
        args=Namespace(
            **{
                **vars(args),
                "resume": True,
                "execution_target": 1000,
                "resume_from_implementation_commit": source_commit,
            }
        ),
        plan=changed_plan,
        scientific=ScientificRunMetadata(permutation_count=1000),
    )
    assert resumed["implementation_resume_history"][-1] == {
        "authorized_source_commit": source_commit,
        "resumed_implementation_commit": "9" * 40,
        "reason": "authorized permutation-extension implementation handoff",
        "scientific_configuration_changed": False,
        "permutation_workers": 5,
    }


def test_sensitivity_master_schedule_has_stable_500_and_1000_prefixes() -> None:
    metadata = pd.DataFrame(
        [
            {
                "event_id": f"s{subject}-e{trial}",
                "subject_id": f"s{subject}",
                "run": 1,
                "self_ipu_onset": trial,
            }
            for subject in range(7)
            for trial in range(4)
        ]
    )
    blocks = build_permutation_blocks(metadata)
    master = generate_permutation_schedule(
        blocks, n_permutations=5000, seed=step7_runner.SENSITIVITY_SCHEDULE_SEED
    )
    prefix_500 = generate_permutation_schedule(
        blocks, n_permutations=500, seed=step7_runner.SENSITIVITY_SCHEDULE_SEED
    )
    prefix_1000 = generate_permutation_schedule(
        blocks, n_permutations=1000, seed=step7_runner.SENSITIVITY_SCHEDULE_SEED
    )
    np.testing.assert_array_equal(master.row_maps[:500], prefix_500.row_maps)
    np.testing.assert_array_equal(master.offsets[:500], prefix_500.offsets)
    np.testing.assert_array_equal(master.row_maps[:1000], prefix_1000.row_maps)
    np.testing.assert_array_equal(master.offsets[:1000], prefix_1000.offsets)


def test_exact_self_rate_model_and_scaling_remain_frozen() -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG).revision
    primary = config["eeg_models"]["self_rate_primary"]
    assert primary["full_formula"] == (
        "EEG ~ self_rate + latency + duration_s + time_within_run + run + "
        "(1 | subject_id)"
    )
    assert primary["reduced_formula"] == (
        "EEG ~ latency + duration_s + time_within_run + run + (1 | subject_id)"
    )
    assert config["eeg_models"]["scaling"]["run_standardized"] is False
    assert primary["numerical_fitting"]["response_scaling"]["scale_factor"] == 1e6


@pytest.mark.parametrize("workers", [0, 6])
def test_step7_parallel_worker_limit_fails_closed(workers: int) -> None:
    args = Namespace(
        permutation_workers=workers,
        resume=False,
        resume_from_implementation_commit=None,
    )
    with pytest.raises(RevisionConfigError, match="permits 1-5"):
        step7_runner._validate_execution_amendment(args, RunLevel.DEFINITIVE)


def test_step7_five_worker_calibration_is_authorized() -> None:
    args = Namespace(
        permutation_workers=5,
        resume=False,
        resume_from_implementation_commit=None,
    )
    step7_runner._validate_execution_amendment(args, RunLevel.DEFINITIVE)


def test_step7_parallel_workers_are_definitive_only() -> None:
    args = Namespace(
        permutation_workers=2,
        resume=False,
        resume_from_implementation_commit=None,
    )
    with pytest.raises(RevisionConfigError, match="only for definitive"):
        step7_runner._validate_execution_amendment(args, RunLevel.INTERMEDIATE)


def test_step7_parallel_and_serial_batches_are_identical(tmp_path: Path) -> None:
    rng = np.random.default_rng(20260911)
    rows: list[dict[str, object]] = []
    for subject_index in range(8):
        for run in range(2):
            for trial in range(5):
                rows.append(
                    {
                        "event_id": f"s{subject_index}-r{run}-t{trial}",
                        "subject_id": f"s{subject_index}",
                        "run": float(run),
                        "self_ipu_onset": float(trial),
                        "self_rate": float(rng.normal()),
                        "latency": float(rng.normal()),
                        "duration_s": float(rng.normal()),
                        "time_within_run": float(trial),
                    }
                )
    metadata = pd.DataFrame(rows)
    subject_effect = (
        metadata["subject_id"]
        .map({f"s{index}": float(rng.normal()) for index in range(8)})
        .to_numpy()
    )
    signal = (
        metadata["self_rate"].to_numpy()
        + 0.3 * metadata["latency"].to_numpy()
        + subject_effect
        + rng.normal(scale=0.5, size=len(metadata))
    )
    response = np.stack(
        [signal + rng.normal(scale=0.1, size=len(metadata)) for _ in range(2)],
        axis=1,
    )[:, None, :]
    full_formula = to_lmeeeg_formula(
        "EEG ~ self_rate + latency + duration_s + time_within_run + run + (1 | subject_id)"
    )
    reduced_formula = to_lmeeeg_formula(
        "EEG ~ latency + duration_s + time_within_run + run + (1 | subject_id)"
    )
    numerical = load_cercor_revision_config(FROZEN_CONFIG).revision["eeg_models"][
        "self_rate_primary"
    ]["numerical_fitting"]
    reduced = fit_reduced_model_state(
        response,
        metadata,
        reduced_formula=reduced_formula,
        numerical_fitting=numerical,
    )
    observed = fit_full_model_maps(
        response,
        metadata,
        formula=full_formula,
        effect="self_rate",
        numerical_fitting=numerical,
    )
    schedule = generate_permutation_schedule(
        build_permutation_blocks(metadata), n_permutations=5, seed=20260911
    )
    adjacency = sparse.csr_array([[0, 1], [1, 0]])
    tfce_parameters = {"start": 0.0, "step": 0.2, "h_power": 2.0, "e_power": 0.5}

    serial_diagnostics: list[Mapping[str, object]] = []

    def statistic_for_row_map(row_map: np.ndarray) -> np.ndarray:
        return fit_full_t_only(
            reconstruct_permuted_response(
                reduced.fitted_values, reduced.residuals, row_map
            ),
            metadata,
            formula=full_formula,
            effect="self_rate",
            expected_design=observed.design_matrix,
            expected_columns=observed.column_names,
            numerical_fitting=numerical,
            diagnostics_callback=serial_diagnostics.append,
        )

    def tfce_for_statistic(statistic: np.ndarray):
        return signed_two_sided_tfce(
            statistic, adjacency=adjacency, parameters=tfce_parameters
        )

    serial = run_resumable_null_batches(
        schedule=schedule,
        statistic_for_row_map=statistic_for_row_map,
        tfce_for_statistic=tfce_for_statistic,
        checkpoint_path=tmp_path / "serial.npz",
        batch_size=5,
        resume=False,
    )
    parallel_diagnostics: list[Mapping[str, object]] = []
    with step7_runner._parallel_batch_evaluator(
        workers=5,
        fitted_values=reduced.fitted_values,
        residuals=reduced.residuals,
        model_metadata=metadata,
        formula=full_formula,
        effect="self_rate",
        expected_design=observed.design_matrix,
        expected_columns=observed.column_names,
        numerical_fitting=numerical,
        adjacency=adjacency,
        tfce_parameters=tfce_parameters,
        diagnostics_callback=parallel_diagnostics.append,
    ) as evaluator:
        parallel = run_resumable_null_batches(
            schedule=schedule,
            statistic_for_row_map=lambda _: np.asarray([[np.nan]]),
            tfce_for_statistic=lambda _: null_maximum,
            checkpoint_path=tmp_path / "parallel.npz",
            batch_size=5,
            resume=False,
            batch_evaluator=evaluator,
        )

    np.testing.assert_array_equal(parallel, serial)
    assert len(serial_diagnostics) == len(parallel_diagnostics) == 5


def test_step7_definitive_identity_and_namespace_cannot_fall_back() -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)
    definitive_identity = build_run_identity(config, _step7_spec(RunLevel.DEFINITIVE))
    intermediate_identity = build_run_identity(
        config, _step7_spec(RunLevel.INTERMEDIATE)
    )

    assert definitive_identity == (
        "self-rate-eeg-gatekeeper__primary-no-epoch-correction__"
        "common-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
        "definitive__cfg-026bab8f4550__run-34cc33786094"
    )
    assert intermediate_identity == (
        "self-rate-eeg-gatekeeper__primary-no-epoch-correction__"
        "common-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
        "intermediate__cfg-026bab8f4550__run-8c6b3c7010e4"
    )
    assert "__definitive__" in definitive_identity
    assert definitive_identity != intermediate_identity
    output = RevisionOutputGuard.from_config(config).resolve_run_output(
        run_identity=definitive_identity,
        level=RunLevel.DEFINITIVE,
        logical_name="self_rate_gatekeeper_summary.json",
        must_not_exist=False,
    )
    assert output.parent.parent.parent.name == "definitive"
    assert "intermediate" not in output.parts


def test_step7_definitive_manifest_records_requested_design(tmp_path: Path) -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)
    level = RunLevel.DEFINITIVE
    stage = step7_runner._step7_stage(config, level)
    spec = _step7_spec(level)
    manifest_path = tmp_path / "definitive_manifest.json"
    plan = SimpleNamespace(
        config=config,
        spec=spec,
        run_identity=build_run_identity(config, spec),
        git_state=GitState(
            commit_hash="a" * 40,
            branch="revision/cercor-major-2026",
            detached=False,
            dirty=False,
            dirty_files=(),
            dirty_diff_sha256=None,
        ),
        input_identities=(),
        output_paths=(tmp_path / "scientific_output.npz",),
        manifest_path=manifest_path,
        validation_checks=("synthetic_manifest_check",),
        failures=(),
        warnings=(),
    )
    primary = config.revision["eeg_models"]["self_rate_primary"]
    scientific = ScientificRunMetadata(
        ordered_event_ids_sha256="b" * 64,
        total_trials=4747,
        participants=30,
        dyads=15,
        model_formula=primary["full_formula"],
        null_or_reduced_formula=primary["reduced_formula"],
        fixed_effects=(
            "self_rate",
            "latency",
            "duration_s",
            "time_within_run",
            "run",
        ),
        random_effects=("participant_random_intercept_lmeeeg_approximation",),
        predictor_scaling={"self_rate": "pooled_z_score"},
        permutation_method="participant_run_circular_residual_shift",
        exchangeability_blocks=("subject_id", "run"),
        permutation_count=int(stage["n_permutations"]),
        random_seed=int(stage["seeds"]["self_rate"]),
        sensor_adjacency_identity="c" * 64,
    )
    args = Namespace(
        resume=False,
        config=str(FROZEN_CONFIG),
        level=level.value,
        batch_size=5,
        permutation_workers=1,
        resume_from_implementation_commit=None,
    )

    payload, _ = step7_runner._load_or_create_manifest(
        args=args,
        plan=plan,
        scientific=scientific,
    )

    assert payload["reporting_level"] == "definitive"
    assert payload["run_spec"]["permutation_level"] == "definitive"
    assert payload["scientific_design"]["permutation_count"] == 5000
    assert payload["scientific_design"]["random_seed"] == 2026090331
    assert all("Intermediate" not in warning for warning in payload["warnings"])
    assert json.loads(manifest_path.read_text()) == payload


def test_step7_resume_records_only_authorized_implementation_handoff(
    tmp_path: Path,
) -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)
    spec = _step7_spec(RunLevel.DEFINITIVE)
    source_state = GitState(
        commit_hash=step7_runner.AUTHORIZED_PARALLEL_RESUME_SOURCE_COMMIT,
        branch="revision/cercor-major-2026",
        detached=False,
        dirty=False,
        dirty_files=(),
        dirty_diff_sha256=None,
    )
    manifest_path = tmp_path / "handoff_manifest.json"
    plan = SimpleNamespace(
        config=config,
        spec=spec,
        run_identity=build_run_identity(config, spec),
        git_state=source_state,
        input_identities=(),
        output_paths=(tmp_path / "output.npz",),
        manifest_path=manifest_path,
        validation_checks=("synthetic_manifest_check",),
        failures=(),
        warnings=(),
    )
    initial_args = Namespace(
        resume=False,
        config=str(FROZEN_CONFIG),
        level=RunLevel.DEFINITIVE.value,
        batch_size=5,
        permutation_workers=1,
        resume_from_implementation_commit=None,
    )
    step7_runner._load_or_create_manifest(
        args=initial_args,
        plan=plan,
        scientific=ScientificRunMetadata(permutation_count=5000),
    )
    resumed_plan = SimpleNamespace(
        **{
            **vars(plan),
            "git_state": GitState(
                commit_hash="b" * 40,
                branch="revision/cercor-major-2026",
                detached=False,
                dirty=False,
                dirty_files=(),
                dirty_diff_sha256=None,
            ),
        }
    )
    bad_args = Namespace(
        **{
            **vars(initial_args),
            "resume": True,
            "permutation_workers": 3,
        }
    )
    with pytest.raises(RevisionConfigError, match="exact authorized source"):
        step7_runner._load_or_create_manifest(
            args=bad_args,
            plan=resumed_plan,
            scientific=ScientificRunMetadata(permutation_count=5000),
        )

    good_args = Namespace(
        **{
            **vars(bad_args),
            "resume_from_implementation_commit": (
                step7_runner.AUTHORIZED_PARALLEL_RESUME_SOURCE_COMMIT
            ),
        }
    )
    payload, _ = step7_runner._load_or_create_manifest(
        args=good_args,
        plan=resumed_plan,
        scientific=ScientificRunMetadata(permutation_count=5000),
    )

    assert payload["git"]["commit_hash"] == source_state.commit_hash
    assert payload["execution_backend"]["permutation_workers"] == 3
    assert payload["implementation_resume_history"] == [
        {
            "authorized_source_commit": source_state.commit_hash,
            "resumed_implementation_commit": "b" * 40,
            "reason": "2026-09-11 controlled parallel-execution amendment",
            "scientific_configuration_changed": False,
            "permutation_workers": 3,
        }
    ]


@pytest.mark.parametrize(
    ("level", "permutations", "seed"),
    [
        (RunLevel.INTERMEDIATE, 1000, 2026090321),
        (RunLevel.DEFINITIVE, 5000, 2026090331),
    ],
)
def test_step7_dry_run_never_loads_or_fits_study_data(
    monkeypatch,
    tmp_path: Path,
    level: RunLevel,
    permutations: int,
    seed: int,
) -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)
    input_paths = tuple(
        tmp_path / name for name in ("canonical", "index", "validation", "manifest")
    )
    for path in input_paths:
        path.write_text("{}")
    epoch_file = tmp_path / "epochs.fif"
    epoch_file.write_bytes(b"synthetic")
    canonical = pd.DataFrame({"dyad_id": ["d1"]})
    epoch_index = pd.DataFrame({"event_id": ["e1"], "epoch_file": [str(epoch_file)]})
    metadata = pd.DataFrame(
        {
            "event_id": ["e1"],
            "subject_id": ["s1"],
            "run": [1],
            "self_ipu_onset": [0.0],
        }
    )
    observed_schedule: dict[str, int] = {}
    planning_options: dict[str, bool] = {}
    printed: list[str] = []

    monkeypatch.setattr(step7_runner, "load_cercor_revision_config", lambda _: config)
    monkeypatch.setattr(step7_runner, "_default_paths", lambda _: input_paths)
    monkeypatch.setattr(
        step7_runner,
        "load_and_validate_canonical_metadata",
        lambda _: canonical,
    )
    monkeypatch.setattr(step7_runner.pd, "read_parquet", lambda _: epoch_index)
    monkeypatch.setattr(
        step7_runner,
        "validate_primary_epoch_inputs",
        lambda **_: {"channels": ["Cz"], "negative_samples": 128},
    )
    monkeypatch.setattr(
        step7_runner,
        "prepare_self_rate_metadata",
        lambda *_, **__: (metadata, {"variables": {}}),
    )
    monkeypatch.setattr(
        step7_runner,
        "build_biosemi64_adjacency",
        lambda *_, **__: SimpleNamespace(audit={"sensor_matrix_sha256": "c" * 64}),
    )
    monkeypatch.setattr(
        step7_runner,
        "build_permutation_blocks",
        lambda *_, **__: object(),
    )

    def fake_schedule(_, *, n_permutations: int, seed: int):
        observed_schedule.update(n_permutations=n_permutations, seed=seed)
        return SimpleNamespace(schedule_sha256="d" * 64)

    monkeypatch.setattr(
        step7_runner,
        "generate_permutation_schedule",
        fake_schedule,
    )
    monkeypatch.setattr(
        step7_runner,
        "_validate_completed_intermediate_manifest",
        lambda *_: {"status": "ok"},
    )
    identity = build_run_identity(config, _step7_spec(level))
    fake_plan = SimpleNamespace(
        qualifies=True,
        validation_checks=(),
        as_dict=lambda: {
            "proposed_run_identity": identity,
            "reporting_level": level.value,
            "qualifies": True,
            "failures": [],
        },
    )

    def fake_plan_revision_run(**kwargs):
        planning_options["require_permutation_backend"] = kwargs[
            "require_permutation_backend"
        ]
        return fake_plan

    monkeypatch.setattr(step7_runner, "plan_revision_run", fake_plan_revision_run)
    monkeypatch.setattr(step7_runner, "replace", lambda plan, **_: plan)
    monkeypatch.setattr("builtins.print", printed.append)

    def forbidden(*_, **__):
        raise AssertionError("dry run entered the scientific execution path")

    for name in (
        "load_primary_negative_epoch_cube",
        "fit_reduced_model_state",
        "fit_full_model_maps",
        "fit_full_t_only",
    ):
        monkeypatch.setattr(step7_runner, name, forbidden)

    result = step7_runner.run(
        Namespace(
            config=str(FROZEN_CONFIG),
            canonical_metadata=None,
            epoch_index=None,
            epoch_validation=None,
            level=level.value,
            batch_size=5,
            permutation_workers=1,
            resume_from_implementation_commit=None,
            resume=False,
            dry_run=True,
            execute_study=False,
        )
    )
    displayed = json.loads(printed[-1])

    assert result == 0
    assert observed_schedule == {"n_permutations": permutations, "seed": seed}
    assert planning_options == {
        "require_permutation_backend": level is not RunLevel.DEFINITIVE
    }
    assert displayed["step7_assertions"]["study_eeg_loaded"] is False
    assert displayed["step7_assertions"]["model_fitted"] is False
    assert displayed["step7_assertions"]["reporting_level"] == level.value
    assert displayed["proposed_run_identity"] == identity


@pytest.mark.parametrize(
    ("level", "minimum_p", "expected"),
    [
        (RunLevel.INTERMEDIATE, 0.05, "provisional_pass"),
        (RunLevel.INTERMEDIATE, 0.051, "inconclusive_boundary_zone"),
        (RunLevel.DEFINITIVE, 0.05, "passed"),
        (RunLevel.DEFINITIVE, 0.051, "failed"),
    ],
)
def test_step7_gate_labels_follow_reporting_level(
    level: RunLevel,
    minimum_p: float,
    expected: str,
) -> None:
    assert (
        step7_runner._gate_outcome_for_level(
            minimum_p,
            level=level,
            alpha=0.05,
        )
        == expected
    )
