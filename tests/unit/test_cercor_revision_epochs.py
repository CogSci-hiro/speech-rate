"""Synthetic tests for protected Cerebral Cortex epoch extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rate.revision import RevisionConfigError, load_cercor_revision_config
from rate.revision.epochs import (
    VARIANT_ORDER,
    SourceInventory,
    _make_epochs,
    _safe_save_epochs,
    _subject_source_data,
    apply_epoch_variant,
    build_time_geometry,
    channel_order_hash,
    epoch_index_hash,
    epoch_index_scientific_hash,
    future_information_diagnostic,
    numeric_array_hash,
    resolve_source_inventory,
    variant_output_names,
)


@pytest.fixture(scope="module")
def geometry():
    config = load_cercor_revision_config("config/cercor_revision_2026.yaml")
    return build_time_geometry(config)


def test_time_geometry_uses_actual_coordinates_and_excludes_zero(geometry) -> None:
    assert geometry.sfreq_hz == 64.0
    assert geometry.times_s[0] == -2.0
    assert geometry.times_s[-1] == 0.5
    assert len(geometry.times_s) == 161
    assert geometry.confirmatory_mask.sum() == 128
    assert geometry.detrend_fit_mask.sum() == 128
    assert geometry.early_baseline_mask.sum() == 33
    zero_index = np.flatnonzero(geometry.times_s == 0.0).item()
    assert not geometry.confirmatory_mask[zero_index]
    assert not geometry.detrend_fit_mask[zero_index]
    assert np.all(geometry.times_s[geometry.confirmatory_mask] < 0.0)


def _future_perturbation_pair(geometry) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260903)
    base = rng.normal(size=(3, 2, len(geometry.times_s)))
    changed = base.copy()
    changed[..., geometry.times_s >= 0.0] += rng.normal(
        scale=1e6,
        size=changed[..., geometry.times_s >= 0.0].shape,
    )
    return base, changed


@pytest.mark.parametrize("variant", VARIANT_ORDER[:3])
def test_revised_variants_cannot_propagate_future_changes_preonset(
    geometry, variant: str
) -> None:
    base, changed = _future_perturbation_pair(geometry)
    left = apply_epoch_variant(base, geometry, variant)
    right = apply_epoch_variant(changed, geometry, variant)

    np.testing.assert_array_equal(
        left[..., geometry.confirmatory_mask],
        right[..., geometry.confirmatory_mask],
    )


def test_legacy_diagnostic_expectedly_propagates_future_changes(geometry) -> None:
    base, changed = _future_perturbation_pair(geometry)
    left = apply_epoch_variant(base, geometry, "legacy_whole_epoch_correction")
    right = apply_epoch_variant(changed, geometry, "legacy_whole_epoch_correction")

    assert (
        np.max(
            np.abs(
                left[..., geometry.confirmatory_mask]
                - right[..., geometry.confirmatory_mask]
            )
        )
        > 0.0
    )
    diagnostic = future_information_diagnostic(geometry)
    differences = diagnostic["synthetic_preonset_max_absolute_difference"]
    assert all(differences[name] == 0.0 for name in VARIANT_ORDER[:3])
    assert differences["legacy_whole_epoch_correction"] > 0.0


def test_primary_is_exact_source_slice(geometry) -> None:
    data = np.arange(2 * 3 * len(geometry.times_s), dtype=float).reshape(2, 3, -1)
    actual = apply_epoch_variant(data, geometry, "primary_no_epoch_correction")

    np.testing.assert_array_equal(actual, data)
    assert actual is not data


def test_early_baseline_mean_is_zero(geometry) -> None:
    rng = np.random.default_rng(1)
    data = rng.normal(size=(4, 3, len(geometry.times_s))) + 10.0
    actual = apply_epoch_variant(data, geometry, "sensitivity_early_baseline")

    np.testing.assert_allclose(
        actual[..., geometry.early_baseline_mask].mean(axis=-1), 0.0, atol=1e-14
    )


def test_preonset_detrend_fits_only_negative_samples(geometry) -> None:
    times = geometry.times_s
    data = np.broadcast_to(3.0 + 7.0 * times, (2, 4, len(times))).copy()
    data[..., times >= 0.0] += 1000.0
    actual = apply_epoch_variant(data, geometry, "sensitivity_preonset_detrend")

    np.testing.assert_allclose(actual[..., geometry.detrend_fit_mask], 0.0, atol=1e-12)


def test_hashes_include_channel_order_shape_and_time_values(geometry) -> None:
    assert channel_order_hash(["A", "B"]) != channel_order_hash(["B", "A"])
    assert numeric_array_hash(geometry.times_s) != numeric_array_hash(
        geometry.times_s[::-1]
    )
    index = pd.DataFrame({"event_id": ["a", "b"], "sample": [1, 2]})
    assert epoch_index_hash(index) != epoch_index_hash(index.iloc[::-1])


def test_epoch_index_scientific_hash_excludes_only_relocatable_path() -> None:
    original = pd.DataFrame(
        {
            "event_id": ["a", "b"],
            "source_event_sample": [10, 20],
            "epoch_file": ["/old/sub-1.fif", "/old/sub-2.fif"],
        }
    )
    relocated = original.copy()
    relocated["epoch_file"] = ["/new/sub-1.fif", "/new/sub-2.fif"]
    changed = relocated.copy()
    changed.loc[0, "source_event_sample"] = 11

    assert epoch_index_hash(original) != epoch_index_hash(relocated)
    assert epoch_index_scientific_hash(original) == epoch_index_scientific_hash(
        relocated
    )
    assert epoch_index_scientific_hash(original) != epoch_index_scientific_hash(
        changed
    )


def test_serialization_preserves_data_time_channels_and_metadata(
    tmp_path: Path, geometry
) -> None:
    mne = pytest.importorskip("mne")
    data = np.arange(2 * 2 * len(geometry.times_s), dtype=float).reshape(2, 2, -1)
    info = mne.create_info(["C1", "C2"], geometry.sfreq_hz, ch_types="eeg")
    metadata = pd.DataFrame({"event_id": ["event-a", "event-b"]})
    epochs = _make_epochs(
        data,
        metadata,
        info,
        geometry,
        "primary_no_epoch_correction",
    )
    destination = tmp_path / "synthetic-epo.fif"

    _safe_save_epochs(epochs, destination)
    reloaded = mne.read_epochs(destination, preload=True, verbose="ERROR")

    np.testing.assert_array_equal(reloaded.get_data(copy=True), data)
    np.testing.assert_array_equal(reloaded.times, geometry.times_s)
    assert reloaded.ch_names == ["C1", "C2"]
    assert reloaded.metadata["event_id"].tolist() == ["event-a", "event-b"]
    with pytest.raises(RevisionConfigError, match="overwrite"):
        _safe_save_epochs(epochs, destination)


def _canonical_contexts() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": ["e1", "e2"],
            "dyad_id": ["d1", "d1"],
            "self_participant_id": ["p1", "p1"],
            "task": ["talk", "talk"],
            "run": [1, 1],
            "self_onset_s": [2.5, 3.0],
        }
    )


def test_source_inventory_requires_one_to_one_runnable_mapping(tmp_path: Path) -> None:
    source = tmp_path / "source.fif"
    source.write_bytes(b"placeholder")
    index = pd.DataFrame(
        {
            "dyad_id": ["d1"],
            "subject_id": ["p1"],
            "task": ["talk"],
            "run": [1],
            "eeg_path": [str(source)],
            "status": ["ok"],
        }
    )

    inventory = resolve_source_inventory(_canonical_contexts(), index)

    assert inventory.participants == ("p1",)
    assert inventory.source_paths == (source.resolve(),)
    assert inventory.table.loc[0, "canonical_epoch_count"] == 2
    duplicated = pd.concat([index, index], ignore_index=True)
    with pytest.raises(RevisionConfigError, match="one-to-one"):
        resolve_source_inventory(_canonical_contexts(), duplicated)


def _write_raw(path: Path, *, channel_names=("C1", "C2"), first_samp=100) -> None:
    mne = pytest.importorskip("mne")
    info = mne.create_info(list(channel_names), 64.0, ch_types="eeg")
    samples = np.arange(len(channel_names) * 500, dtype=float).reshape(
        len(channel_names), 500
    )
    raw = mne.io.RawArray(samples, info, first_samp=first_samp, verbose="ERROR")
    raw.save(path, overwrite=False, verbose="ERROR")


def test_source_extraction_uses_raw_start_rounding_and_preserves_order(
    tmp_path: Path, geometry
) -> None:
    raw_path = tmp_path / "source_raw.fif"
    _write_raw(raw_path)
    canonical = _canonical_contexts()
    inventory = SourceInventory(
        table=pd.DataFrame(
            {
                "dyad_id": ["d1"],
                "subject_id": ["p1"],
                "task": ["talk"],
                "run": [1],
                "canonical_epoch_count": [2],
                "eeg_path": [str(raw_path)],
            }
        ),
        source_paths=(raw_path,),
        participants=("p1",),
    )

    data, metadata, _, rows, channels = _subject_source_data(
        canonical, inventory, geometry, None
    )

    assert data.shape == (2, 2, 161)
    assert metadata["event_id"].tolist() == ["e1", "e2"]
    assert metadata["source_event_sample"].tolist() == [260, 292]
    assert rows[0]["event_to_sample"] == "raw.first_samp + rint(self_onset_s * sfreq)"
    assert rows[0]["out_of_bounds_count"] == 0
    assert channels == ["C1", "C2"]


def test_source_extraction_fails_on_boundary_or_channel_change(
    tmp_path: Path, geometry
) -> None:
    first = tmp_path / "first_raw.fif"
    second = tmp_path / "second_raw.fif"
    _write_raw(first)
    _write_raw(second, channel_names=("C2", "C1"))
    canonical = _canonical_contexts()
    table = pd.DataFrame(
        {
            "dyad_id": ["d1"],
            "subject_id": ["p1"],
            "task": ["talk"],
            "run": [1],
            "canonical_epoch_count": [2],
            "eeg_path": [str(first)],
        }
    )
    inventory = SourceInventory(table, (first,), ("p1",))
    too_early = canonical.copy()
    too_early.loc[0, "self_onset_s"] = 1.0
    with pytest.raises(RevisionConfigError, match="outside recording bounds"):
        _subject_source_data(too_early, inventory, geometry, None)

    changed = table.copy()
    changed["eeg_path"] = str(second)
    with pytest.raises(RevisionConfigError, match="Channel order"):
        _subject_source_data(
            canonical,
            SourceInventory(changed, (second,), ("p1",)),
            geometry,
            ["C1", "C2"],
        )


def test_variant_output_names_are_complete_and_subject_specific() -> None:
    names = variant_output_names(["sub-001", "sub-002"])

    assert names[:2] == ("epochs-sub-001-epo.fif", "epochs-sub-002-epo.fif")
    assert names[-3:] == (
        "ordered_epoch_index.parquet",
        "source_continuous_inventory.json",
        "transformation_validation.json",
    )
