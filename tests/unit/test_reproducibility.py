from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from rate import reproducibility
from rate.revision.provenance import recorded_output_hash, verify_recorded_output


def _config(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    roots = {
        name: tmp_path / name
        for name in (
            "snapshot",
            "evidence",
            "annotations",
            "raw_bids",
            "ica",
            "saved_results",
            "work",
            "output",
            "r_library",
        )
    }
    for path in roots.values():
        path.mkdir()
    payload = {
        "reproducibility": {
            "schema_version": 1,
            "snapshot_root": str(roots["snapshot"]),
            "evidence_root": str(roots["evidence"]),
            "annotations_root": str(roots["annotations"]),
            "raw_bids_root": str(roots["raw_bids"]),
            "ica_root": str(roots["ica"]),
            "saved_results_root": str(roots["saved_results"]),
            "work_root": str(roots["work"]),
            "output_root": str(roots["output"]),
            "r_library_root": str(roots["r_library"]),
        }
    }
    config = tmp_path / "reproducibility.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return config, roots


def test_root_validation_rejects_protected_output(tmp_path: Path) -> None:
    config, roots = _config(tmp_path)
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    payload["reproducibility"]["output_root"] = str(roots["snapshot"] / "results")
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(reproducibility.ReproductionError, match="overlaps protected"):
        reproducibility.load_reproduction_config(config)


@pytest.fixture
def standard_snapshot(tmp_path: Path) -> Path:
    snapshot = tmp_path / "preserved study"
    for relative in (
        "evidence/speech-rate-finalising/cercor_revision_2026",
        "inputs/hyperscanning-working-annotations",
        "inputs/hyperscanning-bids",
        "inputs/precomputed_ica",
    ):
        (snapshot / relative).mkdir(parents=True)
    return snapshot


def test_configure_with_only_snapshot_root(
    standard_snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    destination = tmp_path / "local.yaml"

    settings = reproducibility.configure_reproduction(standard_snapshot, destination)
    local_root = tmp_path / ".local" / "share" / "speech-rate"
    run = local_root / "runs" / "accepted-v1"
    library = local_root / "environment" / "R-4.5.3" / "library"

    assert settings["r_library_root"] == str(library)
    assert not local_root.exists()
    library.mkdir(parents=True)
    config, paths = reproducibility.load_reproduction_config(destination)
    evidence = standard_snapshot / "evidence" / "speech-rate-finalising"
    assert paths.snapshot_root == standard_snapshot
    assert paths.evidence_root == evidence
    assert paths.saved_results_root == evidence / "cercor_revision_2026"
    assert paths.annotations_root == standard_snapshot / "inputs/hyperscanning-working-annotations"
    assert paths.raw_bids_root == standard_snapshot / "inputs/hyperscanning-bids"
    assert paths.ica_root == standard_snapshot / "inputs/precomputed_ica"
    assert paths.work_root == run / "work"
    assert paths.output_root == run / "output"
    assert config["resources"] == {"permutation_workers": 5, "permutation_batch_size": 5}

    original = destination.read_bytes()
    with pytest.raises(reproducibility.ReproductionError, match="already exists"):
        reproducibility.configure_reproduction(standard_snapshot, destination)
    assert destination.read_bytes() == original


def test_configure_separates_run_and_library_overrides(
    standard_snapshot: Path, tmp_path: Path,
) -> None:
    run = tmp_path / "another run"
    library = tmp_path / "existing library"
    library.mkdir()
    destination = tmp_path / "local.yaml"
    reproducibility.configure_reproduction(
        standard_snapshot, destination, run_root=run, r_library_root=library,
    )

    _, paths = reproducibility.load_reproduction_config(destination)
    assert paths.work_root == run / "work"
    assert paths.output_root == run / "output"
    assert paths.r_library_root == library
    assert not run.exists()


def test_configure_rejects_missing_or_unsafe_roots(
    standard_snapshot: Path, tmp_path: Path,
) -> None:
    destination = tmp_path / "local.yaml"
    for snapshot, run, error in (
        (tmp_path / "missing", tmp_path / "run", "Required preserved roots"),
        (standard_snapshot, standard_snapshot / "run", "overlaps protected"),
    ):
        with pytest.raises(reproducibility.ReproductionError, match=error):
            reproducibility.configure_reproduction(snapshot, destination, run_root=run)
        assert not destination.exists()

    protected_config = standard_snapshot / "local.yaml"
    with pytest.raises(reproducibility.ReproductionError, match="may not be in protected"):
        reproducibility.configure_reproduction(
            standard_snapshot, protected_config, run_root=tmp_path / "run",
        )
    assert not protected_config.exists()

    work = tmp_path / "existing run" / "work"
    work.mkdir(parents=True)
    (work / "checkpoint").touch()
    with pytest.raises(reproducibility.ReproductionError, match="must be new or empty"):
        reproducibility.configure_reproduction(
            standard_snapshot, destination, run_root=work.parent,
        )
    assert not destination.exists()


def test_execution_environment_isolated_from_user_state(tmp_path: Path) -> None:
    config, roots = _config(tmp_path)

    environment = reproducibility.execution_environment(config)

    assert environment["R_LIBS_USER"] == str(roots["r_library"])
    assert environment["R_LIBS_SITE"] == str(roots["r_library"])
    assert environment["MNE_DONTWRITE_HOME"] == "true"
    assert environment["MPLCONFIGDIR"].startswith(str(roots["work"]))
    assert environment["NUMBA_CACHE_DIR"].startswith(str(roots["work"]))


def test_prepare_inputs_only_relocates_path_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, roots = _config(tmp_path)
    (roots["evidence"] / "events").mkdir()
    (roots["evidence"] / "dataset").mkdir()
    (roots["evidence"] / "lmeeeg" / "both_effect").mkdir(parents=True)
    annotation = roots["annotations"] / "ipu_v1" / "a.csv"
    annotation.parent.mkdir(parents=True)
    annotation.write_text("onset,offset\n0,1\n", encoding="utf-8")
    eeg = roots["evidence"] / "preprocessing" / "a.fif"
    eeg.parent.mkdir()
    eeg.write_bytes(b"eeg")
    events = pd.DataFrame(
        {"event_id": ["a", "b"], "value": [1.0, 2.0], "annotations_path": [
            "/old/data/annotations/ipu_v1/a.csv",
            "/old/data/annotations/ipu_v1/a.csv",
        ]}
    )
    index = pd.DataFrame(
        {
            "status": ["ok"],
            "eeg_path": ["/old/speech-rate-finalising/preprocessing/a.fif"],
            "raw_eeg_path": ["/old/hyperscanning-bids/a.bdf"],
            "audio_path": ["/old/hyperscanning-bids/a.wav"],
            "annotations_path": ["/old/data/annotations/ipu_v1/a.csv"],
            "scientific": [7],
        }
    )
    selection = pd.DataFrame(
        {
            "event_id": ["a", "b"],
            "subject_id": ["s1", "s2"],
            "dyad_id": ["d1", "d1"],
        }
    )
    events.to_csv(roots["evidence"] / "events" / "events.csv", index=False)
    index.to_parquet(roots["evidence"] / "dataset" / "index.parquet", index=False)
    selection.to_parquet(
        roots["evidence"] / "lmeeeg" / "both_effect" / "selection.parquet",
        index=False,
    )
    monkeypatch.setattr(
        reproducibility,
        "EXPECTED_COUNTS",
        {"events": 2, "participants": 2, "dyads": 1},
    )
    monkeypatch.setattr(
        reproducibility,
        "EXPECTED_ORDERED_EVENT_IDS_SHA256",
        hashlib.sha256(b"a\nb").hexdigest(),
    )

    manifest_path = roots["work"] / "starting_inputs" / "manifest.json"
    manifest = reproducibility.prepare_inputs(config, manifest_path)
    relocated = pd.read_csv(roots["work"] / "starting_inputs" / "events.csv")
    relocated_index = pd.read_parquet(
        roots["work"] / "starting_inputs" / "dataset_index.parquet"
    )

    assert manifest["counts"]["selection_rows"] == 2
    assert manifest["ordered_event_ids_sha256"] == hashlib.sha256(b"a\nb").hexdigest()
    assert relocated["value"].tolist() == [1.0, 2.0]
    assert relocated["annotations_path"].tolist() == [str(annotation), str(annotation)]
    assert relocated_index.loc[0, "scientific"] == 7
    assert relocated_index.loc[0, "eeg_path"] == str(eeg)
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["status"] == "success"


def test_relocated_manifest_output_requires_unique_name_and_hash(tmp_path: Path) -> None:
    relocated = tmp_path / "snapshot" / "artifact.csv"
    relocated.parent.mkdir()
    relocated.write_text("x\n1\n", encoding="utf-8")
    digest = hashlib.sha256(relocated.read_bytes()).hexdigest()
    manifest = {
        "outputs": [
            {
                "canonical_path": "/historical/results/artifact.csv",
                "sha256": digest,
            }
        ]
    }

    assert recorded_output_hash(manifest, relocated) == digest
    assert verify_recorded_output(manifest, relocated) == digest
    relocated.write_text("x\n2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_recorded_output(manifest, relocated)


def test_frozen_release_specification() -> None:
    observed = reproducibility.validate_frozen_specification()
    assert observed["cohort"] == {"events": 4747, "participants": 30, "dyads": 15}
    assert observed["targets"]["primary_self_rate"] == 5000
    assert observed["targets"]["partner_rate"] == 1000
