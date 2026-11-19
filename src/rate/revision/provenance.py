"""Provenance capture and atomic manifest lifecycle for revision runs."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from jsonschema import Draft202012Validator

from rate.revision.config import REVISION_ID, RevisionConfig, RevisionConfigError
from rate.revision.identity import RevisionRunSpec, RunLevel
from rate.revision.paths import (
    RevisionOutputGuard,
    UnsafeRevisionPathError,
    atomic_write_bytes,
)

MANIFEST_SCHEMA_PATH = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "cercor_revision_manifest.schema.json"
)
HASH_SIZE_LIMIT_BYTES = 512 * 1024 * 1024
CRITICAL_HASH_SUFFIXES = {".csv", ".json", ".tsv", ".txt", ".yaml", ".yml"}
PROVENANCE_PACKAGES = (
    "jsonschema",
    "lmeeeg",
    "mne",
    "numpy",
    "pandas",
    "patsy",
    "pyarrow",
    "PyYAML",
    "rate",
    "scikit-learn",
    "statsmodels",
)
HISTORICAL_EXECUTION_BRANCH = "revision/cercor-major-2026"
REPRODUCTION_BRANCH_PREFIX = "codex/reproducibility-"


@dataclass(frozen=True)
class GitState:
    commit_hash: str
    branch: str | None
    detached: bool
    dirty: bool
    dirty_files: tuple[str, ...]
    dirty_diff_sha256: str | None

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["dirty_files"] = list(self.dirty_files)
        return payload


def execution_branch_allowed(state: GitState | Mapping[str, Any]) -> bool:
    """Allow the historical branch or a pre-verified isolated reproduction branch."""
    if isinstance(state, Mapping):
        branch = state.get("branch")
        detached = bool(state.get("detached"))
    else:
        branch = state.branch
        detached = state.detached
    if not detached and branch == HISTORICAL_EXECUTION_BRANCH:
        return True
    return bool(
        not detached
        and isinstance(branch, str)
        and branch.startswith(REPRODUCTION_BRANCH_PREFIX)
        and os.environ.get("RATE_REPRO_EXECUTION") == "1"
        and os.environ.get("RATE_REPRO_CHECKOUT_VERIFIED") == "1"
    )


@dataclass(frozen=True)
class InputIdentity:
    path: str
    canonical_path: str
    exists: bool
    size_bytes: int | None
    mtime_ns: int | None
    identity_method: str
    sha256: str | None
    identity_note: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScientificRunMetadata:
    """Scientific fields required for a reportable revision manifest."""

    ordered_event_ids_sha256: str | None = None
    total_trials: int | None = None
    participants: int | None = None
    dyads: int | None = None
    model_formula: str | None = None
    null_or_reduced_formula: str | None = None
    fixed_effects: tuple[str, ...] = ()
    random_effects: tuple[str, ...] = ()
    predictor_scaling: Mapping[str, Any] = field(default_factory=dict)
    permutation_method: str | None = None
    exchangeability_blocks: tuple[str, ...] = ()
    permutation_count: int | None = None
    random_seed: int | None = None
    sensor_adjacency_identity: str | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recorded_output_hash(manifest: Mapping[str, Any], path: Path | str) -> str:
    """Find an output hash after a preservation snapshot relocates its root.

    Historical manifests retain their original absolute canonical paths.  An
    exact path match is preferred; a unique filename match is accepted only
    because the observed file is then verified against the recorded SHA-256.
    """
    requested = Path(path).resolve()
    records = [
        (Path(str(item.get("canonical_path") or item.get("path"))).resolve(), str(item["sha256"]))
        for item in manifest.get("outputs", [])
        if (item.get("canonical_path") or item.get("path")) and item.get("sha256")
    ]
    exact = [digest for recorded, digest in records if recorded == requested]
    if len(exact) == 1:
        return exact[0]
    by_name = [digest for recorded, digest in records if recorded.name == requested.name]
    if len(by_name) != 1:
        raise ValueError(
            f"Manifest does not identify {requested.name} uniquely after root relocation."
        )
    return by_name[0]


def verify_recorded_output(manifest: Mapping[str, Any], path: Path | str) -> str:
    """Verify a manifest output at its original or relocated absolute path."""
    candidate = Path(path)
    expected = recorded_output_hash(manifest, candidate)
    observed = sha256_file(candidate)
    if observed != expected:
        raise ValueError(
            f"Source artifact hash mismatch for {candidate}: "
            f"expected={expected}, observed={observed}"
        )
    return observed


def identify_input(path: Path | str, *, force_hash: bool = False) -> InputIdentity:
    """Identify an input cryptographically or with explicit metadata-only identity."""
    supplied = Path(path).expanduser()
    canonical = supplied.resolve(strict=False)
    if not canonical.is_file():
        return InputIdentity(
            path=str(supplied),
            canonical_path=str(canonical),
            exists=False,
            size_bytes=None,
            mtime_ns=None,
            identity_method="missing",
            sha256=None,
            identity_note="Input did not exist when provenance was planned.",
        )
    stat = canonical.stat()
    should_hash = (
        force_hash
        or canonical.suffix.lower() in CRITICAL_HASH_SUFFIXES
        or stat.st_size <= HASH_SIZE_LIMIT_BYTES
    )
    if should_hash:
        return InputIdentity(
            path=str(supplied),
            canonical_path=str(canonical),
            exists=True,
            size_bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            identity_method="streaming_sha256",
            sha256=sha256_file(canonical),
            identity_note="Cryptographic identity computed by streaming SHA-256.",
        )
    return InputIdentity(
        path=str(supplied),
        canonical_path=str(canonical),
        exists=True,
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        identity_method="metadata_only",
        sha256=None,
        identity_note=(
            f"File exceeded the {HASH_SIZE_LIMIT_BYTES}-byte automatic hashing threshold; "
            "identity is canonical path, byte size, and nanosecond modification time, not a cryptographic hash."
        ),
    )


def capture_git_state(cwd: Path | str) -> GitState:
    """Capture commit, branch, dirty files, and a deterministic dirty-state hash."""
    root = Path(cwd).resolve()

    def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=root, check=check, capture_output=True, text=True
        )

    try:
        commit = git("rev-parse", "HEAD").stdout.strip()
        branch_result = git("symbolic-ref", "--quiet", "--short", "HEAD", check=False)
        branch = branch_result.stdout.strip() or None
        status = git("status", "--porcelain=v1", "--untracked-files=all").stdout
        dirty_files = tuple(line[3:] for line in status.splitlines() if len(line) >= 4)
        dirty = bool(dirty_files)
        if dirty:
            tracked_diff = git("diff", "--binary", "HEAD", "--").stdout
            dirty_hash = hashlib.sha256(
                (status + "\0" + tracked_diff).encode("utf-8")
            ).hexdigest()
        else:
            dirty_hash = None
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        raise RevisionConfigError(
            f"Unable to establish Git provenance in {root}: {exc}"
        ) from exc
    return GitState(
        commit_hash=commit,
        branch=branch,
        detached=branch is None,
        dirty=dirty,
        dirty_files=dirty_files,
        dirty_diff_sha256=dirty_hash,
    )


def get_r_version() -> str:
    try:
        result = subprocess.run(
            ["Rscript", "--version"], check=True, capture_output=True, text=True
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return "unavailable"
    return (result.stdout or result.stderr).strip().splitlines()[0]


def get_package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in PROVENANCE_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def validate_manifest_payload(
    payload: Mapping[str, Any], schema_path: Path = MANIFEST_SCHEMA_PATH
) -> None:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    errors = sorted(
        Draft202012Validator(schema).iter_errors(payload),
        key=lambda error: list(error.path),
    )
    if errors:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
            for error in errors
        )
        raise RevisionConfigError(
            f"Revision manifest schema validation failed: {details}"
        )


def base_manifest_payload(
    *,
    config: RevisionConfig,
    run_spec: RevisionRunSpec,
    run_identity: str,
    git_state: GitState,
    input_identities: Sequence[InputIdentity],
    planned_outputs: Sequence[Path],
    command: str,
    arguments: Sequence[str],
    working_directory: Path,
    scientific: ScientificRunMetadata,
    validation_checks: Sequence[str],
    validation_failures: Sequence[str],
    warnings: Sequence[str],
) -> dict[str, Any]:
    interval = config.revision["eeg_time"]["confirmatory_pre_onset_window_s"]
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "revision_id": REVISION_ID,
        "analysis_identifier": run_spec.analysis_name,
        "run_identity": run_identity,
        "run_spec": run_spec.as_dict(),
        "reporting_level": run_spec.permutation_level.value,
        "lifecycle": {
            "status": "running",
            "complete": False,
            "started_at_utc": utc_now(),
            "completed_at_utc": None,
        },
        "git": git_state.as_dict(),
        "configuration": {
            "path": str(config.source_path),
            "snapshot": config.snapshot(),
            "sha256": config.config_hash,
            "structure_sha256": config.structure_hash,
            "operational_overrides": dict(config.operational_overrides),
        },
        "invocation": {
            "command": command,
            "arguments": list(arguments),
            "working_directory": str(working_directory.resolve()),
        },
        "environment": {
            "python_version": platform.python_version(),
            "r_version": get_r_version(),
            "packages": get_package_versions(),
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
        },
        "inputs": [item.as_dict() for item in input_identities],
        "selected_events": {
            "ordered_event_ids_sha256": scientific.ordered_event_ids_sha256,
            "total_trials": scientific.total_trials,
            "participants": scientific.participants,
            "dyads": scientific.dyads,
        },
        "scientific_design": {
            "model_formula": scientific.model_formula,
            "null_or_reduced_formula": scientific.null_or_reduced_formula,
            "fixed_effects": list(scientific.fixed_effects),
            "random_effects": list(scientific.random_effects),
            "predictor_scaling": dict(scientific.predictor_scaling),
            "preprocessing_variant": run_spec.preprocessing_variant,
            "confirmatory_interval_s": {
                "start": interval["start"],
                "end": interval["end"],
                "end_inclusive": interval["end_inclusive"],
            },
            "permutation_method": scientific.permutation_method,
            "exchangeability_blocks": list(scientific.exchangeability_blocks),
            "permutation_count": scientific.permutation_count,
            "random_seed": scientific.random_seed,
            "sensor_adjacency_identity": scientific.sensor_adjacency_identity,
        },
        "planned_outputs": [str(path) for path in planned_outputs],
        "outputs": [],
        "runtime_seconds": None,
        "warnings": list(warnings),
        "validation_results": {
            "passed": not validation_failures,
            "checks": list(validation_checks),
            "failures": list(validation_failures),
        },
    }
    validate_manifest_payload(payload)
    return payload


def assert_definitive_manifest_ready(payload: Mapping[str, Any]) -> None:
    """Reject a definitive run whose execution provenance is incomplete or unsafe."""
    if payload["reporting_level"] != RunLevel.DEFINITIVE.value:
        return
    failures = list(payload["validation_results"]["failures"])
    git = payload["git"]
    if git["dirty"]:
        failures.append("Definitive runs require a clean Git worktree.")
    if not execution_branch_allowed(git):
        failures.append(
            "Definitive runs require the historical revision branch or a verified "
            "isolated reproduction branch."
        )
    if any(not item["exists"] for item in payload["inputs"]):
        failures.append("A required definitive input is missing.")
    selected = payload["selected_events"]
    for field_name in (
        "ordered_event_ids_sha256",
        "total_trials",
        "participants",
        "dyads",
    ):
        if selected[field_name] is None:
            failures.append(
                f"Definitive selected-event provenance is missing {field_name}."
            )
    design = payload["scientific_design"]
    for field_name in (
        "model_formula",
        "permutation_method",
        "permutation_count",
        "random_seed",
        "sensor_adjacency_identity",
    ):
        if design[field_name] is None:
            failures.append(
                f"Definitive scientific provenance is missing {field_name}."
            )
    if (
        not design["fixed_effects"]
        or not design["random_effects"]
        or not design["predictor_scaling"]
    ):
        failures.append(
            "Definitive model effects and predictor scaling must be recorded."
        )
    if design["permutation_count"] is not None and design["permutation_count"] < 5000:
        failures.append(
            "Definitive inferential manifests require at least 5,000 permutations."
        )
    if failures:
        raise RevisionConfigError(
            "Definitive run provenance is incomplete:\n- "
            + "\n- ".join(dict.fromkeys(failures))
        )


class RevisionManifestSession:
    """Atomic running/success/failure lifecycle for one revision manifest."""

    def __init__(self, manifest_path: Path, payload: Mapping[str, Any]) -> None:
        self.path = manifest_path
        self.payload = json.loads(json.dumps(payload))
        self._started_monotonic: float | None = None
        self._started = False

    def start(self) -> "RevisionManifestSession":
        if self.path.exists():
            raise RevisionConfigError(
                f"Refusing to overwrite existing manifest: {self.path}"
            )
        if not self.payload["validation_results"]["passed"]:
            failures = self.payload["validation_results"]["failures"]
            raise RevisionConfigError(
                "Scientific execution blocked by failed validation:\n- "
                + "\n- ".join(failures)
            )
        self._validate_protected_paths()
        assert_definitive_manifest_ready(self.payload)
        self._started_monotonic = time.monotonic()
        self._started = True
        self._write()
        return self

    def complete(self, *, warnings: Iterable[str] = ()) -> Path:
        self._require_started()
        output_identities = [
            identify_input(Path(path)) for path in self.payload["planned_outputs"]
        ]
        missing_outputs = [
            item.canonical_path for item in output_identities if not item.exists
        ]
        if missing_outputs:
            raise RevisionConfigError(
                f"Cannot complete manifest; planned outputs are missing: {missing_outputs}"
            )
        self.payload["outputs"] = [item.as_dict() for item in output_identities]
        self.payload["lifecycle"].update(
            status="success", complete=True, completed_at_utc=utc_now()
        )
        self.payload["runtime_seconds"] = max(
            0.0, time.monotonic() - float(self._started_monotonic)
        )
        self.payload["warnings"].extend(str(item) for item in warnings)
        self._write()
        return self.path

    def record_validated_metadata(
        self,
        *,
        ordered_event_ids_sha256: str,
        total_trials: int,
        participants: int,
        dyads: int,
        validation_checks: Sequence[str],
        warnings: Iterable[str] = (),
    ) -> None:
        """Atomically enrich a running manifest after metadata validation."""
        self._require_started()
        if self.payload["lifecycle"]["status"] != "running":
            raise RevisionConfigError(
                "Validated metadata can only be recorded in a running manifest."
            )
        self.payload["selected_events"] = {
            "ordered_event_ids_sha256": str(ordered_event_ids_sha256),
            "total_trials": int(total_trials),
            "participants": int(participants),
            "dyads": int(dyads),
        }
        existing_checks = list(self.payload["validation_results"]["checks"])
        self.payload["validation_results"]["checks"] = list(
            dict.fromkeys(
                [*existing_checks, *(str(item) for item in validation_checks)]
            )
        )
        self.payload["warnings"].extend(str(item) for item in warnings)
        self._write()

    def fail(self, error: BaseException, *, interrupted: bool = False) -> Path:
        self._require_started()
        self.payload["lifecycle"].update(
            status="interrupted" if interrupted else "failure",
            complete=False,
            completed_at_utc=utc_now(),
        )
        self.payload["runtime_seconds"] = max(
            0.0, time.monotonic() - float(self._started_monotonic)
        )
        self.payload["warnings"].append(f"{type(error).__name__}: {error}")
        self._write()
        return self.path

    def __enter__(self) -> "RevisionManifestSession":
        return self.start()

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc is None:
            try:
                self.complete()
            except BaseException as completion_error:
                self.fail(
                    completion_error,
                    interrupted=isinstance(
                        completion_error, (KeyboardInterrupt, SystemExit)
                    ),
                )
                raise
        else:
            self.fail(exc, interrupted=isinstance(exc, (KeyboardInterrupt, SystemExit)))
        return False

    def _require_started(self) -> None:
        if not self._started or self._started_monotonic is None:
            raise RevisionConfigError("Manifest session has not been started.")

    def _validate_protected_paths(self) -> None:
        snapshot = self.payload["configuration"]["snapshot"][REVISION_ID]
        configured_paths = dict(snapshot["paths"])
        override = self.payload["configuration"].get("operational_overrides") or {}
        if override.get("kind") == "isolated_reproduction_output_root":
            configured_paths["revised_output_root"] = override["effective_value"]
        guard = RevisionOutputGuard(
            Path(configured_paths["revised_output_root"]),
            namespace=configured_paths["revision_namespace"],
        )
        level = RunLevel(self.payload["reporting_level"])
        run_identity = self.payload["run_identity"]
        expected_manifest = guard.manifest_path(run_identity=run_identity, level=level)
        if self.path.resolve(strict=False) != expected_manifest:
            raise UnsafeRevisionPathError(
                "Manifest path does not match the protected run plan: "
                f"{self.path} != {expected_manifest}"
            )
        expected_output_parent = (
            guard.root / level.directory_name / run_identity / "outputs"
        )
        for raw_path in self.payload["planned_outputs"]:
            planned = Path(raw_path)
            try:
                relative = planned.resolve(strict=False).relative_to(guard.root)
            except ValueError as exc:
                raise UnsafeRevisionPathError(
                    f"Planned output escapes the protected revision root: {planned}"
                ) from exc
            checked = guard.resolve_relative(relative)
            if checked.parent != expected_output_parent or not checked.name.startswith(
                f"{run_identity}__"
            ):
                raise UnsafeRevisionPathError(
                    "Planned output is not versioned inside its protected run directory: "
                    f"{checked}"
                )

    def _write(self) -> None:
        validate_manifest_payload(self.payload)
        content = (json.dumps(self.payload, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        atomic_write_bytes(self.path, content)
