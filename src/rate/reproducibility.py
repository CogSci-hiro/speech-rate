"""Small orchestration helpers for the accepted-paper v1 reproduction.

This module deliberately does not implement scientific analysis.  It validates
local roots, relocates path columns in preserved starting tables, launches the
existing frozen CLIs, and records their manifests for Snakemake.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import yaml

from rate.revision.metadata import ordered_id_hash

V1_BASE_COMMIT = "0af0fbbee7ea64fd78bd7abb549feca5a7c7ede0"
REVISION_NAMESPACE = "cercor_revision_2026"
EXPECTED_COUNTS = {"events": 4747, "participants": 30, "dyads": 15}
EXPECTED_ORDERED_EVENT_IDS_SHA256 = (
    "7b9693f70d9461cc5ab129e5a929835a2e4e3571abdd7b2e68ae6d64829fbdd6"
)
EXPECTED_TARGETS = {
    "primary_self_rate": 5000,
    "partner_rate": 1000,
    "retained_self_rate_sensitivities": 1000,
}
SNAPSHOT_SUBPATHS = {
    "evidence_root": "evidence/speech-rate-finalising",
    "annotations_root": "inputs/hyperscanning-working-annotations",
    "raw_bids_root": "inputs/hyperscanning-bids",
    "ica_root": "inputs/precomputed_ica",
    "saved_results_root": "evidence/speech-rate-finalising/cercor_revision_2026",
}
THREAD_ENVIRONMENT = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


class ReproductionError(RuntimeError):
    """Raised when an orchestration or isolation invariant fails."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _resolved(value: Any, *, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ReproductionError(f"{label} must be a non-empty absolute path.")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ReproductionError(f"{label} must be absolute: {path}")
    return path.resolve(strict=False)


@dataclass(frozen=True)
class ReproductionPaths:
    repository_root: Path
    snapshot_root: Path
    evidence_root: Path
    annotations_root: Path
    raw_bids_root: Path
    ica_root: Path
    work_root: Path
    output_root: Path
    revision_root: Path
    saved_results_root: Path
    r_library_root: Path

    @property
    def protected_roots(self) -> tuple[Path, ...]:
        return (
            self.snapshot_root,
            self.evidence_root,
            self.annotations_root,
            self.raw_bids_root,
            self.ica_root,
            self.saved_results_root,
        )


def load_reproduction_config(path: Path | str) -> tuple[dict[str, Any], ReproductionPaths]:
    source = Path(path).expanduser().resolve()
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or set(payload) != {"reproducibility"}:
        raise ReproductionError("Local config must contain only a reproducibility root.")
    config = dict(payload["reproducibility"] or {})
    paths = _reproduction_paths(config)
    _validate_roots(paths)
    return config, paths


def _reproduction_paths(config: Mapping[str, Any]) -> ReproductionPaths:
    if config.get("schema_version") != 1:
        raise ReproductionError("Unsupported reproducibility schema_version.")

    repository = Path(__file__).resolve().parents[2]
    snapshot = _resolved(config.get("snapshot_root"), label="snapshot_root")
    evidence = _resolved(config.get("evidence_root"), label="evidence_root")
    annotations = _resolved(config.get("annotations_root"), label="annotations_root")
    raw_bids = _resolved(config.get("raw_bids_root"), label="raw_bids_root")
    ica = _resolved(config.get("ica_root"), label="ica_root")
    work = _resolved(config.get("work_root"), label="work_root")
    output = _resolved(config.get("output_root"), label="output_root")
    saved = _resolved(config.get("saved_results_root"), label="saved_results_root")
    r_library = _resolved(config.get("r_library_root"), label="r_library_root")
    revision = output / REVISION_NAMESPACE
    return ReproductionPaths(
        repository_root=repository,
        snapshot_root=snapshot,
        evidence_root=evidence,
        annotations_root=annotations,
        raw_bids_root=raw_bids,
        ica_root=ica,
        work_root=work,
        output_root=output,
        revision_root=revision,
        saved_results_root=saved,
        r_library_root=r_library,
    )


def _validate_roots(
    paths: ReproductionPaths, *, require_r_library: bool = True
) -> None:
    required_dirs = {
        "snapshot_root": paths.snapshot_root,
        "evidence_root": paths.evidence_root,
        "annotations_root": paths.annotations_root,
        "raw_bids_root": paths.raw_bids_root,
        "ica_root": paths.ica_root,
        "saved_results_root": paths.saved_results_root,
    }
    missing = [f"{name}: {path}" for name, path in required_dirs.items() if not path.is_dir()]
    if require_r_library and not paths.r_library_root.is_dir():
        missing.append(f"r_library_root: {paths.r_library_root}")
    if missing:
        raise ReproductionError("Required preserved roots are missing:\n" + "\n".join(missing))
    for target_name, target in (("work_root", paths.work_root), ("output_root", paths.output_root)):
        if target.exists() and target.is_symlink():
            raise ReproductionError(f"{target_name} may not be a symlink: {target}")
        for protected in (paths.repository_root, *paths.protected_roots):
            if _is_relative_to(target, protected) or _is_relative_to(protected, target):
                raise ReproductionError(
                    f"{target_name} overlaps protected input {protected}: {target}"
                )
    if _is_relative_to(paths.output_root, paths.work_root) or _is_relative_to(
        paths.work_root, paths.output_root
    ):
        raise ReproductionError("work_root and output_root must be disjoint.")
    for protected in (paths.repository_root, paths.output_root, *paths.protected_roots):
        if _is_relative_to(paths.r_library_root, protected) or _is_relative_to(
            protected, paths.r_library_root
        ):
            raise ReproductionError(
                f"r_library_root may not be inside protected/output path {protected}."
            )


def configure_reproduction(
    snapshot_root: Path | str,
    config_path: Path | str = "config/reproducibility.local.yaml",
    *,
    run_root: Path | str | None = None,
    r_library_root: Path | str | None = None,
) -> dict[str, str]:
    """Write a new local config for the standard preservation layout."""
    destination = Path(config_path).expanduser()
    if destination.exists() or destination.is_symlink():
        raise ReproductionError(f"Local config already exists; left unchanged: {destination}")

    local_root = Path.home() / ".local" / "share" / "speech-rate"
    snapshot = _resolved(str(snapshot_root), label="snapshot_root")
    run = _resolved(
        str(local_root / "runs" / "accepted-v1" if run_root is None else run_root),
        label="run_root",
    )
    library = _resolved(
        str(
            local_root / "environment" / "R-4.5.3" / "library"
            if r_library_root is None
            else r_library_root
        ),
        label="r_library_root",
    )
    root_settings = {
        "snapshot_root": str(snapshot),
        **{name: str(snapshot / relative) for name, relative in SNAPSHOT_SUBPATHS.items()},
        "work_root": str(run / "work"),
        "output_root": str(run / "output"),
        "r_library_root": str(library),
    }
    config = {
        "schema_version": 1,
        **root_settings,
        "resources": {"permutation_workers": 5, "permutation_batch_size": 5},
    }
    paths = _reproduction_paths(config)
    _validate_roots(paths, require_r_library=False)
    if any(_is_relative_to(destination.resolve(), root) for root in paths.protected_roots):
        raise ReproductionError(f"Local config may not be in protected inputs: {destination}")
    for name in ("work_root", "output_root"):
        target = Path(root_settings[name])
        if target.is_symlink() or (
            target.exists() and (not target.is_dir() or any(target.iterdir()))
        ):
            raise ReproductionError(
                f"{name} must be new or empty for setup: {target}. "
                "Choose a new --run-root or use the existing config to resume."
            )

    content = yaml.safe_dump({"reproducibility": config}, sort_keys=False)
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return {"config": str(destination.resolve()), **root_settings}


def execution_environment(config_path: Path | str) -> dict[str, str]:
    _, paths = load_reproduction_config(config_path)
    environment = dict(os.environ)
    environment.update(THREAD_ENVIRONMENT)
    environment.update(
        {
            "PYTHONPATH": str(paths.repository_root / "src"),
            "RATE_REPRO_EXECUTION": "1",
            "RATE_REPRO_REPOSITORY_ROOT": str(paths.repository_root),
            "RATE_REPRO_OUTPUT_ROOT": str(paths.revision_root),
            "RATE_REPRO_EVENTS_PATH": str(paths.work_root / "starting_inputs" / "events.csv"),
            "RATE_REPRO_PROTECTED_ROOTS": os.pathsep.join(
                str(path) for path in paths.protected_roots
            ),
            "R_LIBS_USER": str(paths.r_library_root),
            "R_LIBS_SITE": str(paths.r_library_root),
            "MNE_DONTWRITE_HOME": "true",
            "MPLCONFIGDIR": str(paths.work_root / "runtime_cache" / "matplotlib"),
            "NUMBA_CACHE_DIR": str(paths.work_root / "runtime_cache" / "numba"),
        }
    )
    return environment


def assert_isolated_v1_checkout(repository_root: Path | str) -> dict[str, Any]:
    """Require a clean checkout descended from the verified v1 candidate."""
    root = Path(repository_root).resolve()

    def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=root, check=check, capture_output=True, text=True
        )

    head = git("rev-parse", "HEAD").stdout.strip()
    branch = git("branch", "--show-current").stdout.strip()
    status = git("status", "--porcelain=v1", "--untracked-files=all").stdout
    ancestor = git("merge-base", "--is-ancestor", V1_BASE_COMMIT, head, check=False)
    import rate

    import_origin = Path(rate.__file__).resolve()
    if status:
        raise ReproductionError("Full execution requires a clean isolated checkout.")
    if ancestor.returncode != 0:
        raise ReproductionError(f"Checkout is not descended from verified v1 {V1_BASE_COMMIT}.")
    if not branch.startswith("codex/reproducibility-"):
        raise ReproductionError(
            "Full execution is restricted to a codex/reproducibility-* branch."
        )
    if not _is_relative_to(import_origin, root):
        raise ReproductionError(f"rate import resolves outside this checkout: {import_origin}")
    return {
        "head": head,
        "branch": branch,
        "v1_base": V1_BASE_COMMIT,
        "import_origin": str(import_origin),
        "clean": True,
    }


def _map_preserved_path(
    value: Any,
    *,
    evidence_root: Path,
    annotations_root: Path,
    raw_bids_root: Path,
) -> Any:
    if not isinstance(value, str) or not value:
        return value
    path = Path(value)
    text = path.as_posix()
    markers = (
        ("/speech-rate-finalising/", evidence_root),
        ("/data/annotations/", annotations_root),
        ("/hyperscanning-bids/", raw_bids_root),
    )
    for marker, root in markers:
        if marker in text:
            suffix = text.split(marker, 1)[1]
            return str(root / suffix)
    return value


def _atomic_dataframe(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        if path.suffix == ".csv":
            table.to_csv(temporary, index=False)
        elif path.suffix == ".parquet":
            table.to_parquet(temporary, index=False)
        else:
            raise ReproductionError(f"Unsupported table format: {path}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_yaml(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        yaml.safe_dump(dict(payload), sort_keys=False), encoding="utf-8"
    )
    os.replace(temporary, path)


def prepare_inputs(config_path: Path | str, manifest_path: Path | str) -> dict[str, Any]:
    """Relocate path columns while retaining all scientific table values."""
    _, paths = load_reproduction_config(config_path)
    destination = paths.work_root / "starting_inputs"
    events_source = paths.evidence_root / "events" / "events.csv"
    index_source = paths.evidence_root / "dataset" / "index.parquet"
    selection_source = paths.evidence_root / "lmeeeg" / "both_effect" / "selection.parquet"
    sources = (events_source, index_source, selection_source)
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        raise ReproductionError("Missing declared starting inputs: " + ", ".join(missing))

    events = pd.read_csv(events_source)
    index = pd.read_parquet(index_source)
    selection = pd.read_parquet(selection_source)
    observed_selection = {
        "events": int(len(selection)),
        "participants": int(selection["subject_id"].nunique()),
        "dyads": int(selection["dyad_id"].nunique()),
    }
    if observed_selection != EXPECTED_COUNTS:
        raise ReproductionError(
            f"Preserved common-case selection has unexpected cohort counts: "
            f"{observed_selection} != {EXPECTED_COUNTS}"
        )
    ordered_selection_hash = ordered_id_hash(selection["event_id"].astype(str))
    if ordered_selection_hash != EXPECTED_ORDERED_EVENT_IDS_SHA256:
        raise ReproductionError(
            "Preserved common-case selection has an unexpected event order: "
            f"{ordered_selection_hash}"
        )
    events_output = destination / "events.csv"
    index_output = destination / "dataset_index.parquet"
    selection_output = destination / "selection.parquet"
    saved_config_output = paths.work_root / "runtime_configs" / "saved_results.yaml"

    relocated_events = events.copy()
    relocated_events["annotations_path"] = relocated_events["annotations_path"].map(
        lambda value: _map_preserved_path(
            value,
            evidence_root=paths.evidence_root,
            annotations_root=paths.annotations_root,
            raw_bids_root=paths.raw_bids_root,
        )
    )
    relocated_index = index.copy()
    path_columns = ("eeg_path", "raw_eeg_path", "audio_path", "annotations_path")
    for column in path_columns:
        relocated_index[column] = relocated_index[column].map(
            lambda value: _map_preserved_path(
                value,
                evidence_root=paths.evidence_root,
                annotations_root=paths.annotations_root,
                raw_bids_root=paths.raw_bids_root,
            )
        )

    scientific_event_columns = [name for name in events.columns if name != "annotations_path"]
    if not events[scientific_event_columns].equals(relocated_events[scientific_event_columns]):
        raise ReproductionError("Event relocation changed a scientific column.")
    scientific_index_columns = [name for name in index.columns if name not in path_columns]
    if not index[scientific_index_columns].equals(relocated_index[scientific_index_columns]):
        raise ReproductionError("Dataset relocation changed a scientific column.")

    annotation_paths = sorted({Path(value) for value in relocated_events["annotations_path"]})
    missing_annotations = [str(path) for path in annotation_paths if not path.is_file()]
    if missing_annotations:
        raise ReproductionError(
            f"Relocated event annotations are missing ({len(missing_annotations)}); first: "
            f"{missing_annotations[0]}"
        )
    ok_index = relocated_index.loc[relocated_index["status"].eq("ok")]
    missing_eeg = [str(path) for path in ok_index["eeg_path"].map(Path) if not path.is_file()]
    if missing_eeg:
        raise ReproductionError(
            f"Relocated preprocessed EEG inputs are missing ({len(missing_eeg)}); first: "
            f"{missing_eeg[0]}"
        )

    _atomic_dataframe(relocated_events, events_output)
    _atomic_dataframe(relocated_index, index_output)
    _atomic_dataframe(selection, selection_output)
    base_config_source = paths.repository_root / "config" / "cercor_revision_2026.yaml"
    saved_config = yaml.safe_load(base_config_source.read_text(encoding="utf-8"))
    saved_config["cercor_revision_2026"]["paths"]["revised_output_root"] = str(
        paths.saved_results_root
    )
    _atomic_yaml(saved_config, saved_config_output)
    payload = {
        "schema_version": 1,
        "status": "success",
        "complete": True,
        "created_at_utc": utc_now(),
        "boundary": "preserved-analysis-ready-derivatives-to-paper",
        "copies_only_path_columns": True,
        "sources": [
            {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
            for path in sources
        ],
        "outputs": [
            {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
            for path in (events_output, index_output, selection_output, saved_config_output)
        ],
        "counts": {
            "event_rows_before_common_case_selection": len(events),
            "dataset_rows": len(index),
            "selection_rows": len(selection),
            "annotation_files": len(annotation_paths),
            "qualified_continuous_recordings": len(ok_index),
            "retained_participants": observed_selection["participants"],
            "retained_dyads": observed_selection["dyads"],
        },
        "ordered_event_ids_sha256": ordered_selection_hash,
        "limitations": [
            "The common-case selection and preprocessed continuous EEG are declared starting inputs.",
            "Manual ICA classification and annotation decisions are not recomputed.",
        ],
    }
    _atomic_json(payload, Path(manifest_path))
    return payload


def _extract_json(text: str) -> Mapping[str, Any] | None:
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if not text[index + end :].strip() and isinstance(value, Mapping):
            return value
    return None


def _manifest_from_result(result: Mapping[str, Any]) -> Path | None:
    for key in ("manifest", "manifest_path"):
        value = result.get(key)
        if isinstance(value, str):
            return Path(value)
    outputs = result.get("outputs")
    if isinstance(outputs, Mapping):
        value = outputs.get("manifest")
        if isinstance(value, str):
            return Path(value)
    return None


def _manifest_complete(payload: Mapping[str, Any]) -> bool:
    lifecycle = payload.get("lifecycle")
    if isinstance(lifecycle, Mapping):
        return bool(lifecycle.get("complete")) and lifecycle.get("status") == "success"
    status = payload.get("status")
    if status is None and isinstance(payload.get("figures"), Mapping):
        return bool(payload.get("manifest_path")) and bool(payload.get("validation"))
    return status in {"success", "complete"} and bool(payload.get("complete", True))


def _verify_manifest_outputs(payload: Mapping[str, Any]) -> None:
    output_records = list(payload.get("outputs", []))
    figures = payload.get("figures")
    if isinstance(figures, Mapping):
        for figure in figures.values():
            if isinstance(figure, Mapping):
                output_records.extend(figure.get("outputs", []))
    for item in output_records:
        if not isinstance(item, Mapping):
            continue
        value = item.get("canonical_path", item.get("path"))
        if not isinstance(value, str):
            continue
        path = Path(value)
        if not path.is_file():
            raise ReproductionError(f"Completed manifest output is missing: {path}")
        expected = item.get("sha256")
        if isinstance(expected, str) and sha256_file(path) != expected:
            raise ReproductionError(f"Completed manifest output hash changed: {path}")


def run_stage(
    *,
    config_path: Path | str,
    stage: str,
    state_path: Path | str,
    log_path: Path | str,
    command: Sequence[str],
    output_override: bool = True,
    resume_manifest_glob: str | None = None,
    completed_manifest: Path | str | None = None,
) -> dict[str, Any]:
    """Run one frozen CLI and publish a Snakemake state record on success."""
    _, paths = load_reproduction_config(config_path)
    environment = execution_environment(config_path)
    assert_isolated_v1_checkout(paths.repository_root)
    environment["RATE_REPRO_CHECKOUT_VERIFIED"] = "1"
    if not output_override:
        environment.pop("RATE_REPRO_OUTPUT_ROOT", None)
    log = Path(log_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    (paths.work_root / "runtime_cache" / "matplotlib").mkdir(
        parents=True, exist_ok=True
    )
    (paths.work_root / "runtime_cache" / "numba").mkdir(parents=True, exist_ok=True)
    effective_command = list(command)
    recovered_manifest: Path | None = None
    explicit_manifest = Path(completed_manifest) if completed_manifest is not None else None
    if explicit_manifest is not None and explicit_manifest.is_file():
        explicit_payload = json.loads(explicit_manifest.read_text(encoding="utf-8"))
        if _manifest_complete(explicit_payload):
            _verify_manifest_outputs(explicit_payload)
            recovered_manifest = explicit_manifest
            result = {
                "status": "success",
                "manifest": str(explicit_manifest),
                "recovered_from_complete_manifest": True,
            }
            completed = None
        else:
            result = {}
            completed = subprocess.run(
                effective_command,
                cwd=paths.repository_root,
                env=environment,
                capture_output=True,
                text=True,
            )
    elif resume_manifest_glob:
        candidates = sorted(paths.revision_root.glob(resume_manifest_glob))
        if len(candidates) > 1:
            raise ReproductionError(
                f"Resume glob for {stage} matched multiple manifests: {candidates}"
            )
        if candidates:
            recovered_manifest = candidates[0]
            recovered_payload = json.loads(recovered_manifest.read_text(encoding="utf-8"))
            if _manifest_complete(recovered_payload):
                _verify_manifest_outputs(recovered_payload)
                result: Mapping[str, Any] = {
                    "status": "success",
                    "manifest": str(recovered_manifest),
                    "recovered_from_complete_manifest": True,
                }
                completed = None
            else:
                if "--resume" not in effective_command:
                    effective_command.append("--resume")
                result = {}
                completed = subprocess.run(
                    effective_command,
                    cwd=paths.repository_root,
                    env=environment,
                    capture_output=True,
                    text=True,
                )
        else:
            result = {}
            completed = subprocess.run(
                effective_command,
                cwd=paths.repository_root,
                env=environment,
                capture_output=True,
                text=True,
            )
    else:
        result = {}
        completed = subprocess.run(
            effective_command,
            cwd=paths.repository_root,
            env=environment,
            capture_output=True,
            text=True,
        )

    stdout = completed.stdout if completed is not None else ""
    stderr = completed.stderr if completed is not None else ""
    log_command = effective_command
    log.write_text(
        "COMMAND\n" + json.dumps(log_command) + "\n\nSTDOUT\n" + stdout
        + "\nSTDERR\n" + stderr,
        encoding="utf-8",
    )
    if completed is not None and completed.returncode != 0:
        raise ReproductionError(
            f"Stage {stage} failed with exit code {completed.returncode}; see {log}."
        )
    if completed is not None:
        parsed = _extract_json(completed.stdout)
        if parsed is None:
            raise ReproductionError(f"Stage {stage} emitted no final JSON object; see {log}.")
        result = parsed
    manifest_path = _manifest_from_result(result)
    manifest_payload: Mapping[str, Any] | None = None
    if manifest_path is not None:
        if not manifest_path.is_file():
            raise ReproductionError(f"Stage {stage} manifest is missing: {manifest_path}")
        manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not _manifest_complete(manifest_payload):
            raise ReproductionError(f"Stage {stage} manifest is not complete/successful.")
    state = {
        "schema_version": 1,
        "stage": stage,
        "status": "success",
        "complete": True,
        "completed_at_utc": utc_now(),
        "command": effective_command,
        "log": str(log),
        "result": result,
        "manifest": (
            {
                "path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
            }
            if manifest_path is not None
            else None
        ),
        "runtime": {
            "repository_root": str(paths.repository_root),
            "rate_import_origin": str(Path(__file__).resolve()),
            "single_thread_numerical_libraries": THREAD_ENVIRONMENT,
        },
    }
    _atomic_json(state, Path(state_path))
    return state


def verify_environment(
    config_path: Path | str, state_path: Path | str, log_path: Path | str
) -> dict[str, Any]:
    """Verify the pinned Python/R runtimes before any scientific stage."""
    _, paths = load_reproduction_config(config_path)
    environment = execution_environment(config_path)
    commands = (
        [sys.executable, "environment/verify_environment.py"],
        ["Rscript", "environment/verify_r_environment.R"],
    )
    transcripts: list[str] = []
    for command in commands:
        completed = subprocess.run(
            command,
            cwd=paths.repository_root,
            env=environment,
            capture_output=True,
            text=True,
        )
        transcripts.append(
            "COMMAND\n"
            + json.dumps(command)
            + "\n\nSTDOUT\n"
            + completed.stdout
            + "\nSTDERR\n"
            + completed.stderr
        )
        if completed.returncode != 0:
            log = Path(log_path)
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("\n\n".join(transcripts), encoding="utf-8")
            raise ReproductionError(
                f"Environment verification failed with exit code "
                f"{completed.returncode}; see {log}."
            )
    log = Path(log_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("\n\n".join(transcripts), encoding="utf-8")
    repository = paths.repository_root
    state = {
        "schema_version": 1,
        "status": "success",
        "complete": True,
        "completed_at_utc": utc_now(),
        "python": sys.version,
        "rate_import_origin": str(Path(__file__).resolve()),
        "r_library_root": str(paths.r_library_root),
        "locks": {
            name: sha256_file(repository / "environment" / name)
            for name in (
                "requirements-reproducibility.lock.txt",
                "r-packages-reproducibility.lock.tsv",
            )
        },
        "log": str(log),
    }
    _atomic_json(state, Path(state_path))
    return state


def validate_frozen_specification() -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[2]
    release = yaml.safe_load(
        (repository / "config" / "cercor_release_v1_2026.yaml").read_text(encoding="utf-8")
    )["cercor_release_v1_2026"]
    targets = release["permutation_targets"]
    if targets != EXPECTED_TARGETS:
        raise ReproductionError(f"Release permutation targets changed: {targets}")
    base = yaml.safe_load(
        (repository / "config" / "cercor_revision_2026.yaml").read_text(encoding="utf-8")
    )["cercor_revision_2026"]
    common = base["population"]["common_case"]
    observed = {
        "events": common["observations"],
        "participants": common["participants"],
        "dyads": common["dyads"],
    }
    if observed != EXPECTED_COUNTS:
        raise ReproductionError(f"Frozen cohort counts changed: {observed}")
    return {"status": "success", "targets": targets, "cohort": observed}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command_name", required=True)
    configure = subparsers.add_parser("configure", help="Write a new local Snakemake config")
    configure.add_argument("--snapshot-root", required=True)
    configure.add_argument("--run-root")
    configure.add_argument("--r-library-root")
    configure.add_argument("--config", default="config/reproducibility.local.yaml")
    prepare = subparsers.add_parser("prepare-inputs")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--manifest", required=True)
    validate = subparsers.add_parser("validate-config")
    validate.add_argument("--config", required=True)
    stage = subparsers.add_parser("run-stage")
    stage.add_argument("--config", required=True)
    stage.add_argument("--stage", required=True)
    stage.add_argument("--state", required=True)
    stage.add_argument("--log", required=True)
    stage.add_argument("--no-output-override", action="store_true")
    stage.add_argument("--resume-manifest-glob")
    stage.add_argument("--completed-manifest")
    stage.add_argument("stage_command", nargs=argparse.REMAINDER)
    environment = subparsers.add_parser("verify-environment")
    environment.add_argument("--config", required=True)
    environment.add_argument("--state", required=True)
    environment.add_argument("--log", required=True)
    subparsers.add_parser("validate-frozen")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command_name == "configure":
            payload = {
                "status": "success",
                **configure_reproduction(
                    args.snapshot_root,
                    args.config,
                    run_root=args.run_root,
                    r_library_root=args.r_library_root,
                ),
            }
        elif args.command_name == "prepare-inputs":
            payload = prepare_inputs(args.config, args.manifest)
        elif args.command_name == "validate-config":
            _, paths = load_reproduction_config(args.config)
            payload = {"status": "success", "paths": {k: str(v) for k, v in vars(paths).items()}}
        elif args.command_name == "validate-frozen":
            payload = validate_frozen_specification()
        elif args.command_name == "verify-environment":
            payload = verify_environment(args.config, args.state, args.log)
        else:
            command = list(args.stage_command)
            if command and command[0] == "--":
                command = command[1:]
            if not command:
                raise ReproductionError("run-stage requires a command after --.")
            payload = run_stage(
                config_path=args.config,
                stage=args.stage,
                state_path=args.state,
                log_path=args.log,
                command=command,
                output_override=not args.no_output_override,
                resume_manifest_glob=args.resume_manifest_glob,
                completed_manifest=args.completed_manifest,
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, ReproductionError) as exc:
        print(f"reproduction error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
