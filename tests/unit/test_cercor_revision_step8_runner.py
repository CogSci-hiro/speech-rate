"""Focused fail-closed tests for the Step 8 partner-rate EEG gatekeeper."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from rate.cli.main import build_arg_parser
from rate.cli.commands import cercor_run_self_rate_eeg as shared_runner
from rate.revision import (
    RevisionConfigError,
    RevisionRunSpec,
    RunLevel,
    build_permutation_blocks,
    build_run_identity,
    generate_permutation_schedule,
    load_cercor_revision_config,
)
from rate.revision.eeg_gatekeeper import (
    SignedTfceMaps,
    corrected_p_from_null_maxima,
    prepare_partner_rate_metadata,
)
from rate.revision.epochs import load_and_validate_canonical_metadata

FROZEN_CONFIG = Path("config/cercor_revision_2026.yaml")


@pytest.fixture(scope="module")
def config():
    return load_cercor_revision_config(FROZEN_CONFIG)


@pytest.fixture(scope="module")
def canonical(config):
    root = Path(config.revision["paths"]["revised_output_root"])
    path, _, _, _ = shared_runner._default_paths(root)
    return load_and_validate_canonical_metadata(path)


def test_step8_formula_and_gate_are_exactly_frozen(config) -> None:
    model = config.revision["eeg_models"]["partner_rate_primary"]
    assert model["full_formula"] == (
        "EEG ~ partner_rate + latency + partner_duration_s + time_within_run + "
        "run + (1 | subject_id)"
    )
    assert model["reduced_formula"] == (
        "EEG ~ latency + partner_duration_s + time_within_run + run + "
        "(1 | subject_id)"
    )
    assert model["tested_predictor"] == "partner_rate"
    assert model["beta_units"] == "volts_per_one_pooled_sd_increase_in_partner_rate"
    assert model["intermediate_gate"]["n_permutations"] == 1000
    assert model["intermediate_gate"]["seed"] == 2026090322
    assert model["intermediate_gate"]["prohibit_5000_permutation_execution"]


def test_step8_metadata_binds_exact_selected_partner_ipu(canonical, config) -> None:
    table, scaling = prepare_partner_rate_metadata(canonical, config=config)
    assert len(table) == 4747
    assert table["subject_id"].nunique() == 30
    assert table["event_id"].tolist() == canonical["event_id"].astype(str).tolist()
    assert (
        table["selected_partner_ipu_id"].tolist()
        == canonical["selected_other_ipu_id"].astype(str).tolist()
    )
    assert scaling["selected_partner_ipu_identity_verified"]
    assert scaling["partner_rate_reconstruction_verified"]
    assert scaling["latency_reconstruction_verified"]
    assert scaling["latency_class_counts"] == {
        "positive_latency": 3675,
        "negative_latency": 1070,
        "zero_latency": 2,
    }


@pytest.mark.parametrize(
    ("column", "replacement", "message"),
    [
        ("selected_other_ipu_id", "", "identity is empty"),
        ("other_rate", -123.0, "does not reconstruct"),
        ("other_duration_s", -1.0, "duration must be positive"),
        ("latency_s", 123.0, "Latency does not reconstruct"),
    ],
)
def test_step8_metadata_fails_closed_on_partner_binding_drift(
    canonical, config, column: str, replacement: object, message: str
) -> None:
    changed = canonical.copy()
    changed.loc[0, column] = replacement
    # Preserve the frozen whole-table identity gate only for this targeted unit test.
    original = shared_runner.prepare_partner_rate_metadata.__globals__[
        "canonical_table_hash"
    ]
    shared_runner.prepare_partner_rate_metadata.__globals__["canonical_table_hash"] = (
        lambda _: shared_runner.prepare_partner_rate_metadata.__globals__[
            "EXPECTED_CANONICAL_TABLE_SHA256"
        ]
    )
    try:
        with pytest.raises(RevisionConfigError, match=message):
            prepare_partner_rate_metadata(changed, config=config)
    finally:
        shared_runner.prepare_partner_rate_metadata.__globals__[
            "canonical_table_hash"
        ] = original


def test_step8_scaling_is_pooled_ddof_zero_and_run_unscaled(canonical, config) -> None:
    table, scaling = prepare_partner_rate_metadata(canonical, config=config)
    for column in ("partner_rate", "latency", "partner_duration_s", "time_within_run"):
        assert np.mean(table[column].to_numpy(float)) == pytest.approx(0.0, abs=1e-12)
        assert np.std(table[column].to_numpy(float), ddof=0) == pytest.approx(1.0)
    np.testing.assert_array_equal(
        table["run"].to_numpy(float),
        canonical["run_progression_numeric"].to_numpy(float),
    )
    assert scaling["ddof"] == 0
    assert not scaling["run_standardized"]


def test_step8_schedule_is_deterministic_unique_and_nonidentity(
    canonical, config
) -> None:
    table, _ = prepare_partner_rate_metadata(canonical, config=config)
    blocks = build_permutation_blocks(
        table, expected_event_ids=table["event_id"].astype(str).tolist()
    )
    first = generate_permutation_schedule(blocks, n_permutations=1000, seed=2026090322)
    second = generate_permutation_schedule(blocks, n_permutations=1000, seed=2026090322)
    assert first.schedule_sha256 == second.schedule_sha256
    np.testing.assert_array_equal(first.row_maps, second.row_maps)
    assert len({row.tobytes() for row in first.row_maps}) == 1000
    identity = np.arange(len(table))
    assert not any(np.array_equal(row, identity) for row in first.row_maps)


def test_step8_cli_cannot_request_definitive_or_5000() -> None:
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["cercor-run-partner-rate-eeg", "--level", "definitive"])
    with pytest.raises(SystemExit):
        parser.parse_args(["cercor-run-partner-rate-eeg", "--permutations", "5000"])


def test_step8_cross_commit_resume_is_narrowly_authorized() -> None:
    base = Namespace(
        permutation_workers=5,
        resume=True,
        resume_from_implementation_commit=(
            shared_runner.AUTHORIZED_STEP8_RESUME_SOURCE_COMMIT
        ),
    )
    shared_runner._validate_execution_amendment(
        base, RunLevel.INTERMEDIATE, partner_rate=True
    )
    base.resume_from_implementation_commit = "0" * 40
    with pytest.raises(RevisionConfigError, match="exact authorized"):
        shared_runner._validate_execution_amendment(
            base, RunLevel.INTERMEDIATE, partner_rate=True
        )


def test_step8_identity_and_outputs_are_separate_from_step7(config) -> None:
    spec = RevisionRunSpec(
        analysis_name="partner_rate_eeg_gatekeeper",
        preprocessing_variant="primary_no_epoch_correction",
        sample_id="common_case_4747_negative_time_64x128",
        model_or_contrast_id="adjacent_partner_rate_partial_t_two_sided_tfce",
        permutation_level=RunLevel.INTERMEDIATE,
    )
    identity = build_run_identity(config, spec)
    assert identity.startswith("partner-rate-eeg-gatekeeper__")
    assert "__intermediate__" in identity
    assert "self-rate-eeg-gatekeeper" not in identity
    assert all(
        name.startswith("partner_rate_") for name in shared_runner.PARTNER_OUTPUT_NAMES
    )
    assert set(shared_runner.PARTNER_OUTPUT_NAMES).isdisjoint(
        shared_runner.OUTPUT_NAMES
    )


def test_step8_completed_step7_compatibility_proof(config) -> None:
    root = Path(config.revision["paths"]["revised_output_root"])
    proof = shared_runner._validate_completed_step7_definitive_manifest(config, root)
    assert proof["status"] == "ok"
    assert proof["permutation_count"] == 5000
    assert proof["all_recorded_output_hashes_match"]
    assert proof["step7_scientific_configuration_resolves_identically"]


def test_step8_dry_run_never_loads_study_eeg(monkeypatch) -> None:
    monkeypatch.setattr(
        shared_runner,
        "load_primary_negative_epoch_cube",
        lambda **_: pytest.fail("dry run loaded study EEG"),
    )
    args = Namespace(
        config=str(FROZEN_CONFIG),
        canonical_metadata=None,
        epoch_index=None,
        epoch_validation=None,
        level="intermediate",
        batch_size=5,
        permutation_workers=5,
        resume=True,
        resume_from_implementation_commit=None,
        dry_run=True,
        execute_study=False,
    )
    assert shared_runner.run_rate_eeg_gatekeeper(args, partner_rate=True) == 0


def test_plus_one_corrected_p_is_used() -> None:
    observed = SignedTfceMaps(
        positive=np.asarray([[4.0, 2.0]]),
        negative=np.zeros((1, 2)),
        signed_by_observed_t=np.asarray([[4.0, 2.0]]),
    )
    null = np.asarray([1.0, 3.0, 5.0])
    corrected = corrected_p_from_null_maxima(observed, null)
    np.testing.assert_array_equal(corrected, np.asarray([[0.5, 0.75]]))


def test_step8_stationarity_is_diagnostic_only(config) -> None:
    stationarity = config.revision["eeg_models"]["self_rate_primary"][
        "stationarity_diagnostics"
    ]
    assert stationarity["diagnostic_warnings_only"]
    assert stationarity["prohibit_method_filter_exclusion_or_model_change"]


def test_historical_comparison_does_not_select_channels_or_times() -> None:
    overlap = shared_runner._historical_partner_comparison(
        [{"time_range_s": [-0.7, -0.5]}], interval_s=(-0.8, -0.4)
    )
    absent = shared_runner._historical_partner_comparison([], interval_s=(-0.8, -0.4))
    assert overlap["label"].startswith("reproduces")
    assert absent["label"].startswith("weakens")
    assert overlap["contradiction_not_inferred_without_a_frozen_historical_sign_map"]
