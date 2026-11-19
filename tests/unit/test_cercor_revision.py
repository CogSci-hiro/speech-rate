"""Synthetic tests for protected Cerebral Cortex revision infrastructure."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Callable

import pytest
import yaml

from rate.revision import (
    GitState,
    RevisionConfigError,
    RevisionManifestSession,
    RevisionOutputGuard,
    RevisionRunSpec,
    RunLevel,
    ScientificRunMetadata,
    UnsafeRevisionPathError,
    base_manifest_payload,
    build_run_identity,
    capture_git_state,
    load_cercor_revision_config,
    plan_revision_run,
)
from rate.revision.paths import atomic_temporary_path, atomic_write_bytes

FROZEN_CONFIG = Path("config/cercor_revision_2026.yaml")


def _payload() -> dict:
    return yaml.safe_load(FROZEN_CONFIG.read_text(encoding="utf-8"))


def _write_mutated_config(
    tmp_path: Path,
    mutate: Callable[[dict], None] | None = None,
    *,
    output_root: Path | None = None,
) -> Path:
    payload = _payload()
    revision = payload["cercor_revision_2026"]
    if output_root is not None:
        revision["paths"]["revised_output_root"] = str(output_root)
    if mutate is not None:
        mutate(payload)
    path = tmp_path / "cercor_revision_2026.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    return path


def _temporary_config(tmp_path: Path):
    root = tmp_path / "legacy" / "cercor_revision_2026"
    return load_cercor_revision_config(
        _write_mutated_config(tmp_path, output_root=root)
    )


def _spec(
    *,
    level: RunLevel = RunLevel.DEVELOPMENT,
    model: str = "self_rate",
    variant: str = "primary_no_epoch_correction",
) -> RevisionRunSpec:
    return RevisionRunSpec(
        analysis_name="eeg_primary",
        preprocessing_variant=variant,
        sample_id="common_case",
        model_or_contrast_id=model,
        permutation_level=level,
    )


def _clean_git_state() -> GitState:
    return GitState(
        commit_hash="a" * 40,
        branch="revision/cercor-major-2026",
        detached=False,
        dirty=False,
        dirty_files=(),
        dirty_diff_sha256=None,
    )


def _development_plan(tmp_path: Path):
    config = _temporary_config(tmp_path)
    return plan_revision_run(
        config=config,
        spec=_spec(),
        repository_root=Path.cwd(),
        input_paths=[config.source_path],
        output_names=["sensor_time_statistics.npy"],
        git_state=_clean_git_state(),
    )


def test_non_permutation_definitive_plan_ignores_eeg_backend_gate(
    tmp_path: Path,
) -> None:
    config = _temporary_config(tmp_path)
    plan = plan_revision_run(
        config=config,
        spec=_spec(level=RunLevel.DEFINITIVE),
        repository_root=Path.cwd(),
        input_paths=[config.source_path],
        output_names=["behavioural_coefficients.csv"],
        git_state=_clean_git_state(),
        require_permutation_backend=False,
    )

    assert plan.qualifies
    assert not any("permutation backend" in failure for failure in plan.failures)


def _manifest_payload(plan):
    return base_manifest_payload(
        config=plan.config,
        run_spec=plan.spec,
        run_identity=plan.run_identity,
        git_state=plan.git_state,
        input_identities=plan.input_identities,
        planned_outputs=plan.output_paths,
        command="rate synthetic-test",
        arguments=["--synthetic"],
        working_directory=Path.cwd(),
        scientific=ScientificRunMetadata(),
        validation_checks=plan.validation_checks,
        validation_failures=plan.failures,
        warnings=plan.warnings,
    )


def test_loads_frozen_revision_configuration() -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)

    assert config.revision["population"]["common_case"]["observations"] == 4747
    local_specificity = config.revision["behavioural"]["local_specificity"]
    assert (
        local_specificity["selection"]
        == "immediately_preceding_eligible_ipu_in_partner_sequence"
    )
    assert (
        local_specificity["require_candidate_offset_strictly_before_self_onset"] is True
    )
    assert local_specificity["additional_time_window_s"] is None
    assert (
        config.revision["inference"]["permutation_stages"]["definitive"][
            "n_permutations"
        ]
        == 5000
    )
    assert len(config.config_hash) == 64
    behavioural = config.revision["behavioural"]
    assert behavioural["optimiser"]["primary"] == {
        "name": "bobyqa",
        "maxfun": 200000,
        "derivatives_enabled": True,
    }
    assert behavioural["singularity"] == {
        "method": "lme4::isSingular",
        "tolerance": 0.0001,
        "action": "follow_only_frozen_random_effect_simplification_sequence",
    }
    assert (
        behavioural["local_specificity"]["standalone_adjacent_or_lag2_models"] is False
    )
    tfce = config.revision["inference"]["tfce"]
    assert tfce["start"] == 0.0
    assert tfce["step"] == 0.2
    assert tfce["height_power"] == 2.0
    assert tfce["extent_power"] == 0.5
    assert tfce["adjacency"]["sensor_template"] == "mne_packaged_biosemi64"
    primary = config.revision["eeg_models"]["self_rate_primary"]
    assert primary["full_formula"].startswith("EEG ~ self_rate + latency")
    assert primary["reduced_formula"].startswith("EEG ~ latency")
    assert primary["intermediate_gate"]["seed"] == 2026090321
    numerical = primary["numerical_fitting"]
    assert numerical["response_scaling"] == {
        "input_unit": "volts",
        "fitting_unit": "microvolts",
        "output_unit": "volts",
        "scale_factor": 1000000.0,
        "apply_before_every_model_fit": True,
        "apply_to_observed_and_reconstructed_permutation_responses": True,
        "convert_back_to_volts": [
            "beta",
            "standard_error",
            "fitted_values",
            "residuals",
        ],
        "scale_invariant_outputs": ["t", "tfce", "corrected_p"],
        "source_eeg_and_event_hashes_unchanged": True,
    }
    assert numerical["optimizer"]["sequence"] == ["lbfgs", "bfgs", "cg"]
    assert numerical["optimizer"]["maxiter"] == 2000
    partner = config.revision["eeg_models"]["partner_rate_primary"]
    assert partner["full_formula"] == (
        "EEG ~ partner_rate + latency + partner_duration_s + time_within_run + run "
        "+ (1 | subject_id)"
    )
    assert partner["reduced_formula"] == (
        "EEG ~ latency + partner_duration_s + time_within_run + run "
        "+ (1 | subject_id)"
    )
    assert partner["intermediate_gate"] == {
        "n_permutations": 1000,
        "seed": 2026090322,
        "minimum_possible_p": "1 / 1001",
        "provisional_pass": "minimum_corrected_p <= 0.05",
        "inconclusive_boundary": "0.05 < minimum_corrected_p <= 0.10",
        "provisional_failure": "minimum_corrected_p > 0.10",
        "escalation_recommendation_only": True,
        "prohibit_5000_permutation_execution": True,
        "manuscript_status": "intermediate_result_not_final",
        "escalation_recommendation": {
            "provisional_pass": "recommend_later_definitive_escalation_for_final_precision",
            "inconclusive_boundary": "recommend_later_definitive_escalation_to_resolve_boundary",
            "provisional_failure": "do_not_recommend_escalation_because_1000_permutations_are_adequate_above_0.10",
        },
    }


def test_partner_rate_formula_and_selected_ipu_binding_cannot_drift(
    tmp_path: Path,
) -> None:
    def mutate_formula(payload: dict) -> None:
        payload["cercor_revision_2026"]["eeg_models"]["partner_rate_primary"][
            "full_formula"
        ] = "EEG ~ partner_rate + latency + duration_s + (1 | subject_id)"

    with pytest.raises(RevisionConfigError, match="full_formula"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate_formula))

    def mutate_binding(payload: dict) -> None:
        payload["cercor_revision_2026"]["eeg_models"]["partner_rate_primary"][
            "source_columns"
        ]["partner_duration_s"] = "self_duration_s"

    with pytest.raises(RevisionConfigError, match="partner_duration_s"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate_binding))


def test_self_rate_tfce_step_cannot_drift(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        payload["cercor_revision_2026"]["inference"]["tfce"]["step"] = 0.01

    with pytest.raises(RevisionConfigError, match="inference.tfce.step"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_self_rate_formula_cannot_drift(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        payload["cercor_revision_2026"]["eeg_models"]["self_rate_primary"][
            "full_formula"
        ] = "EEG ~ self_rate + latency + (1 | subject_id)"

    with pytest.raises(RevisionConfigError, match="full_formula"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_self_rate_numerical_fitting_controls_cannot_drift(tmp_path: Path) -> None:
    def mutate_scale(payload: dict) -> None:
        primary = payload["cercor_revision_2026"]["eeg_models"]["self_rate_primary"]
        primary["numerical_fitting"]["response_scaling"]["scale_factor"] = 1000.0

    with pytest.raises(RevisionConfigError, match="scale_factor"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate_scale))

    def mutate_optimizers(payload: dict) -> None:
        primary = payload["cercor_revision_2026"]["eeg_models"]["self_rate_primary"]
        primary["numerical_fitting"]["optimizer"]["sequence"] = [
            "bfgs",
            "lbfgs",
            "cg",
        ]

    with pytest.raises(RevisionConfigError, match="optimizer.sequence"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate_optimizers))


def test_behavioural_inference_controls_cannot_drift(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        behavioural = payload["cercor_revision_2026"]["behavioural"]
        behavioural["convergence"]["maximum_absolute_scaled_gradient"] = 0.01

    with pytest.raises(RevisionConfigError, match="maximum_absolute_scaled_gradient"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_standalone_lag2_model_cannot_be_enabled(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        local = payload["cercor_revision_2026"]["behavioural"]["local_specificity"]
        local["standalone_adjacent_or_lag2_models"] = True

    with pytest.raises(RevisionConfigError, match="standalone_adjacent_or_lag2_models"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_lag2_timing_safeguard_cannot_be_disabled(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        local = payload["cercor_revision_2026"]["behavioural"]["local_specificity"]
        local["require_candidate_offset_strictly_before_self_onset"] = False

    with pytest.raises(RevisionConfigError, match="strictly_before_self_onset"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_missing_required_field_is_rejected(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        del payload["cercor_revision_2026"]["population"]["common_case"]["observations"]

    with pytest.raises(RevisionConfigError):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_invalid_field_type_is_rejected(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        payload["cercor_revision_2026"]["population"]["common_case"][
            "observations"
        ] = "4747"

    with pytest.raises(RevisionConfigError):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_unknown_preprocessing_variant_is_rejected(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        variants = payload["cercor_revision_2026"]["epoch_variants"]["variants"]
        variants["outcome_informed_variant"] = dict(
            variants["primary_no_epoch_correction"]
        )

    with pytest.raises(RevisionConfigError):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_confirmatory_window_reaching_zero_is_rejected(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        window = payload["cercor_revision_2026"]["eeg_time"][
            "confirmatory_pre_onset_window_s"
        ]
        window["end_inclusive"] = True

    with pytest.raises(RevisionConfigError, match="t >= 0|end_inclusive"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_post_onset_baseline_is_rejected(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        variants = payload["cercor_revision_2026"]["epoch_variants"]["variants"]
        variants["sensitivity_early_baseline"]["baseline"]["end_s"] = 0.1

    with pytest.raises(RevisionConfigError, match="post-onset baseline"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_post_onset_detrending_is_rejected(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        variants = payload["cercor_revision_2026"]["epoch_variants"]["variants"]
        variants["sensitivity_preonset_detrend"]["detrend"][
            "fit_time_expression"
        ] = "t <= 0.5"

    with pytest.raises(RevisionConfigError, match="only t < 0"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_insufficient_definitive_permutations_are_rejected(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        stages = payload["cercor_revision_2026"]["inference"]["permutation_stages"]
        stages["definitive"]["n_permutations"] = 4999

    with pytest.raises(RevisionConfigError, match="at least 5000"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_unrestricted_trial_permutation_is_rejected(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        scheme = payload["cercor_revision_2026"]["inference"]["permutation_scheme"]
        scheme["kind"] = "unrestricted_trial_shuffle"

    with pytest.raises(RevisionConfigError, match="circular_shift|shuffling"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_uniform_complete_cyclic_shift_rule_is_frozen() -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)
    scheme = config.revision["inference"]["permutation_scheme"]

    assert scheme["offset_sampling"] == {
        "distribution": "uniform_discrete",
        "support": "0_to_n_events_in_group_minus_1_inclusive",
        "applies_to": "groups_with_more_than_one_event",
    }
    assert scheme["individual_movable_blocks_may_receive_zero"] is True
    assert scheme["exclude_only_global_identity"] is True
    assert scheme["unique_global_schedules_within_run"] is True
    assert scheme["duplicate_schedule_action"] == "deterministic_redraw"
    assert (
        scheme["transformation_space"] == "direct_product_of_within_block_cyclic_groups"
    )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("individual_movable_blocks_may_receive_zero", False),
        ("exclude_only_global_identity", False),
        ("unique_global_schedules_within_run", False),
        ("transformation_space", "middle_half_offsets"),
    ],
)
def test_cyclic_shift_safeguards_cannot_change(
    tmp_path: Path, field: str, replacement: object
) -> None:
    def mutate(payload: dict) -> None:
        scheme = payload["cercor_revision_2026"]["inference"]["permutation_scheme"]
        scheme[field] = replacement

    with pytest.raises(RevisionConfigError, match=field):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_middle_half_shift_rule_is_no_longer_accepted(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        scheme = payload["cercor_revision_2026"]["inference"]["permutation_scheme"]
        scheme["offset_sampling"]["support"] = "middle_half_nonzero_offsets"

    with pytest.raises(RevisionConfigError, match="offset_sampling.support"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_silent_common_sample_change_is_rejected(tmp_path: Path) -> None:
    def mutate(payload: dict) -> None:
        payload["cercor_revision_2026"]["population"]["common_case"][
            "observations"
        ] = 4746

    with pytest.raises(RevisionConfigError, match="4747"):
        load_cercor_revision_config(_write_mutated_config(tmp_path, mutate))


def test_output_outside_namespace_is_rejected(tmp_path: Path) -> None:
    guard = RevisionOutputGuard(tmp_path / "cercor_revision_2026")

    with pytest.raises(UnsafeRevisionPathError, match="Absolute"):
        guard.resolve_relative(tmp_path / "legacy" / "result.npy")


def test_path_traversal_is_rejected(tmp_path: Path) -> None:
    guard = RevisionOutputGuard(tmp_path / "cercor_revision_2026")

    with pytest.raises(UnsafeRevisionPathError, match="traversal|escapes"):
        guard.resolve_relative("../submitted/results.npy")


def test_symlink_escape_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "cercor_revision_2026"
    outside = tmp_path / "submitted"
    root.mkdir()
    outside.mkdir()
    (root / "escape").symlink_to(outside, target_is_directory=True)
    guard = RevisionOutputGuard(root)

    with pytest.raises(UnsafeRevisionPathError, match="escapes|Symlink"):
        guard.resolve_relative("escape/result.npy")


def test_existing_output_is_not_overwritten(tmp_path: Path) -> None:
    guard = RevisionOutputGuard(tmp_path / "cercor_revision_2026")
    run_identity = "analysis__variant__sample__model__development__cfg-123__run-456"
    output = guard.resolve_run_output(
        run_identity=run_identity,
        level=RunLevel.DEVELOPMENT,
        logical_name="sensor_time_statistics.npy",
    )
    output.parent.mkdir(parents=True)
    output.write_bytes(b"existing")

    with pytest.raises(UnsafeRevisionPathError, match="overwrite"):
        guard.resolve_run_output(
            run_identity=run_identity,
            level=RunLevel.DEVELOPMENT,
            logical_name="sensor_time_statistics.npy",
        )


def test_generic_output_name_is_rejected(tmp_path: Path) -> None:
    guard = RevisionOutputGuard(tmp_path / "cercor_revision_2026")

    with pytest.raises(UnsafeRevisionPathError, match="specific filename"):
        guard.resolve_run_output(
            run_identity="specific-run-identity",
            level=RunLevel.DEFINITIVE,
            logical_name="results.npy",
        )


def test_configuration_hash_is_deterministic() -> None:
    first = load_cercor_revision_config(FROZEN_CONFIG)
    second = load_cercor_revision_config(FROZEN_CONFIG)

    assert first.config_hash == second.config_hash


def test_run_identity_is_deterministic(tmp_path: Path) -> None:
    config = _temporary_config(tmp_path)

    assert build_run_identity(config, _spec()) == build_run_identity(config, _spec())


def test_scientifically_different_runs_have_different_identities(
    tmp_path: Path,
) -> None:
    config = _temporary_config(tmp_path)

    assert build_run_identity(config, _spec(model="self_rate")) != build_run_identity(
        config, _spec(model="difference_rate")
    )


def test_git_state_records_clean_and_dirty_worktrees(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    subprocess.run(
        ["git", "config", "user.email", "tests@example.invalid"],
        cwd=repository,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Revision Tests"], cwd=repository, check=True
    )
    tracked = repository / "tracked.txt"
    tracked.write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=repository, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "fixture"], cwd=repository, check=True)

    clean = capture_git_state(repository)
    tracked.write_text("dirty\n", encoding="utf-8")
    dirty = capture_git_state(repository)

    assert clean.dirty is False
    assert clean.dirty_diff_sha256 is None
    assert dirty.dirty is True
    assert dirty.dirty_files == ("tracked.txt",)
    assert dirty.dirty_diff_sha256 is not None


def test_manifest_completes_atomically(tmp_path: Path) -> None:
    plan = _development_plan(tmp_path)
    payload = _manifest_payload(plan)

    with RevisionManifestSession(plan.manifest_path, payload):
        running = json.loads(plan.manifest_path.read_text(encoding="utf-8"))
        assert running["lifecycle"] == {
            "status": "running",
            "complete": False,
            "started_at_utc": running["lifecycle"]["started_at_utc"],
            "completed_at_utc": None,
        }
        plan.output_paths[0].parent.mkdir(parents=True, exist_ok=True)
        plan.output_paths[0].write_bytes(b"synthetic output")

    completed = json.loads(plan.manifest_path.read_text(encoding="utf-8"))
    assert completed["lifecycle"]["status"] == "success"
    assert completed["lifecycle"]["complete"] is True
    assert completed["runtime_seconds"] >= 0
    assert completed["outputs"][0]["identity_method"] == "streaming_sha256"
    assert completed["outputs"][0]["sha256"] is not None
    assert not list(plan.manifest_path.parent.glob(f".{plan.manifest_path.name}.tmp-*"))


def test_atomic_temporary_name_is_short_for_long_protected_output(
    tmp_path: Path,
) -> None:
    destination = tmp_path / ("x" * 240 + ".json")
    temporary = atomic_temporary_path(destination, marker="building")
    assert len(temporary.name.encode("utf-8")) < 255
    atomic_write_bytes(destination, b"protected")
    assert destination.read_bytes() == b"protected"
    assert not temporary.exists()


def test_manifest_records_validated_metadata_atomically(tmp_path: Path) -> None:
    plan = _development_plan(tmp_path)
    payload = _manifest_payload(plan)
    session = RevisionManifestSession(plan.manifest_path, payload).start()

    session.record_validated_metadata(
        ordered_event_ids_sha256="b" * 64,
        total_trials=4747,
        participants=30,
        dyads=15,
        validation_checks=["canonical_metadata_integrity"],
        warnings=["synthetic warning"],
    )
    running = json.loads(plan.manifest_path.read_text(encoding="utf-8"))

    assert running["selected_events"] == {
        "ordered_event_ids_sha256": "b" * 64,
        "total_trials": 4747,
        "participants": 30,
        "dyads": 15,
    }
    assert "canonical_metadata_integrity" in running["validation_results"]["checks"]
    assert "synthetic warning" in running["warnings"]
    session.fail(RuntimeError("test cleanup"))


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (RuntimeError("synthetic failure"), "failure"),
        (KeyboardInterrupt(), "interrupted"),
    ],
)
def test_failed_or_interrupted_manifest_stays_incomplete(
    tmp_path: Path, error: BaseException, expected_status: str
) -> None:
    plan = _development_plan(tmp_path)
    session = RevisionManifestSession(
        plan.manifest_path, _manifest_payload(plan)
    ).start()

    session.fail(error, interrupted=isinstance(error, KeyboardInterrupt))

    payload = json.loads(plan.manifest_path.read_text(encoding="utf-8"))
    assert payload["lifecycle"]["status"] == expected_status
    assert payload["lifecycle"]["complete"] is False
    assert payload["lifecycle"]["completed_at_utc"] is not None


def test_missing_planned_output_marks_manifest_failed(tmp_path: Path) -> None:
    plan = _development_plan(tmp_path)

    with pytest.raises(RevisionConfigError, match="planned outputs are missing"):
        with RevisionManifestSession(plan.manifest_path, _manifest_payload(plan)):
            pass

    payload = json.loads(plan.manifest_path.read_text(encoding="utf-8"))
    assert payload["lifecycle"]["status"] == "failure"
    assert payload["lifecycle"]["complete"] is False


def test_manifest_session_revalidates_protected_output_paths(tmp_path: Path) -> None:
    plan = _development_plan(tmp_path)
    payload = _manifest_payload(plan)
    payload["planned_outputs"] = [
        str(tmp_path / "submitted" / "sensor_time_statistics.npy")
    ]

    with pytest.raises(UnsafeRevisionPathError, match="escapes"):
        RevisionManifestSession(plan.manifest_path, payload).start()

    assert not plan.manifest_path.exists()


def test_development_output_is_labelled_and_separated(tmp_path: Path) -> None:
    plan = _development_plan(tmp_path)

    assert plan.qualifies
    assert all(
        "/development_only/" in str(path)
        for path in (*plan.output_paths, plan.manifest_path)
    )
    assert all(
        plan.run_identity in path.name
        for path in (*plan.output_paths, plan.manifest_path)
    )
    assert "/definitive/" not in str(plan.output_paths[0])


def test_definitive_dirty_git_state_fails_closed(tmp_path: Path) -> None:
    config = _temporary_config(tmp_path)
    dirty = GitState(
        commit_hash="b" * 40,
        branch="revision/cercor-major-2026",
        detached=False,
        dirty=True,
        dirty_files=("source.py",),
        dirty_diff_sha256="c" * 64,
    )
    plan = plan_revision_run(
        config=config,
        spec=_spec(level=RunLevel.DEFINITIVE),
        repository_root=Path.cwd(),
        input_paths=[config.source_path],
        output_names=["sensor_time_statistics.npy"],
        git_state=dirty,
    )

    assert not plan.qualifies
    assert any("dirty" in failure for failure in plan.failures)
    assert not any("backend status" in failure for failure in plan.failures)


def test_definitive_reproduction_branch_requires_verified_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _temporary_config(tmp_path)
    reproduction = GitState(
        commit_hash="b" * 40,
        branch="codex/reproducibility-refactor-v1",
        detached=False,
        dirty=False,
        dirty_files=(),
        dirty_diff_sha256=None,
    )
    kwargs = {
        "config": config,
        "spec": _spec(level=RunLevel.DEFINITIVE),
        "repository_root": Path.cwd(),
        "input_paths": [config.source_path],
        "output_names": ["sensor_time_statistics.npy"],
        "git_state": reproduction,
    }

    assert not plan_revision_run(**kwargs).qualifies
    monkeypatch.setenv("RATE_REPRO_EXECUTION", "1")
    monkeypatch.setenv("RATE_REPRO_CHECKOUT_VERIFIED", "1")

    assert plan_revision_run(**kwargs).qualifies
