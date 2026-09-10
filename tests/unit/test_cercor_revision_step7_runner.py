"""Focused regression tests for Step 7 level selection and dry-run safety."""

from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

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


def test_step7_definitive_identity_and_namespace_cannot_fall_back() -> None:
    config = load_cercor_revision_config(FROZEN_CONFIG)
    definitive_identity = build_run_identity(config, _step7_spec(RunLevel.DEFINITIVE))
    intermediate_identity = build_run_identity(
        config, _step7_spec(RunLevel.INTERMEDIATE)
    )

    assert definitive_identity == (
        "self-rate-eeg-gatekeeper__primary-no-epoch-correction__"
        "common-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
        "definitive__cfg-e4af4a5a352e__run-1f345c1b9030"
    )
    assert intermediate_identity == (
        "self-rate-eeg-gatekeeper__primary-no-epoch-correction__"
        "common-case-4747-negative-time-64x128__self-rate-partial-t-two-sided-tfce__"
        "intermediate__cfg-e4af4a5a352e__run-213d39a8f9dc"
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
