"""Dry-run planning and pre-execution validation for protected revision runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from rate.revision.config import RevisionConfig, RevisionConfigError
from rate.revision.identity import RevisionRunSpec, RunLevel, build_run_identity
from rate.revision.paths import RevisionOutputGuard, UnsafeRevisionPathError
from rate.revision.provenance import (
    GitState,
    InputIdentity,
    capture_git_state,
    execution_branch_allowed,
    identify_input,
)


@dataclass(frozen=True)
class RevisionRunPlan:
    config: RevisionConfig
    spec: RevisionRunSpec
    run_identity: str
    git_state: GitState
    input_identities: tuple[InputIdentity, ...]
    output_paths: tuple[Path, ...]
    manifest_path: Path
    validation_checks: tuple[str, ...]
    warnings: tuple[str, ...]
    failures: tuple[str, ...]

    @property
    def qualifies(self) -> bool:
        return not self.failures

    def require_safe(self) -> None:
        if self.failures:
            raise RevisionConfigError(
                "Revision run plan is unsafe:\n- " + "\n- ".join(self.failures)
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "resolved_configuration": self.config.snapshot(),
            "configuration_hash": self.config.config_hash,
            "configuration_path": str(self.config.source_path),
            "git_state": self.git_state.as_dict(),
            "proposed_run_identity": self.run_identity,
            "run_spec": self.spec.as_dict(),
            "resolved_input_paths": [item.as_dict() for item in self.input_identities],
            "protected_output_paths": [str(path) for path in self.output_paths],
            "planned_manifest_path": str(self.manifest_path),
            "reporting_level": self.spec.permutation_level.value,
            "qualifies": self.qualifies,
            "validation_checks": list(self.validation_checks),
            "warnings": list(self.warnings),
            "failures": list(self.failures),
        }


def plan_revision_run(
    *,
    config: RevisionConfig,
    spec: RevisionRunSpec,
    repository_root: Path | str,
    input_paths: Sequence[Path | str],
    output_names: Sequence[str],
    git_state: GitState | None = None,
    require_permutation_backend: bool = True,
) -> RevisionRunPlan:
    """Plan paths and provenance without creating any output."""
    checks = [
        "revision_configuration_loaded_and_validated",
        "run_identity_contains_all_required_scientific_dimensions",
        "output_paths_resolved_inside_protected_namespace",
        "output_paths_do_not_exist",
        "input_identities_resolved",
        "git_state_recorded",
    ]
    warnings: list[str] = []
    failures: list[str] = []
    state = git_state or capture_git_state(repository_root)
    identities = tuple(identify_input(path) for path in input_paths)
    missing = [item.canonical_path for item in identities if not item.exists]
    if missing:
        failures.append(f"Missing input paths: {missing}")

    run_identity = build_run_identity(config, spec)
    guard = RevisionOutputGuard.from_config(config)
    output_paths: tuple[Path, ...] = ()
    manifest_path: Path
    try:
        output_paths = guard.plan_outputs(
            run_identity=run_identity,
            level=spec.permutation_level,
            logical_names=output_names,
        )
        manifest_path = guard.manifest_path(
            run_identity=run_identity, level=spec.permutation_level
        )
    except UnsafeRevisionPathError as exc:
        failures.append(str(exc))
        fallback = guard.root / spec.permutation_level.directory_name / run_identity
        manifest_path = fallback / "UNSAFE_NOT_WRITABLE.json"

    if state.dirty:
        message = f"Git worktree is dirty: {list(state.dirty_files)}"
        if spec.permutation_level is RunLevel.DEFINITIVE:
            failures.append(message)
        else:
            warnings.append(message)
    if not execution_branch_allowed(state):
        message = (
            f"Git branch is {state.branch!r}; expected the historical revision branch "
            "or a verified isolated reproduction branch."
        )
        if spec.permutation_level is RunLevel.DEFINITIVE:
            failures.append(message)
        else:
            warnings.append(message)

    if require_permutation_backend:
        configured_status = config.revision["inference"]["implementation_status"]
        backend_status = (
            str(configured_status["permutation_backend"])
            if isinstance(configured_status, dict)
            else str(configured_status)
        )
        if backend_status != "verified_ready":
            message = f"Constrained permutation backend status is {backend_status!r}."
            if spec.permutation_level is RunLevel.DEFINITIVE:
                failures.append(message)
            else:
                warnings.append(message)

    return RevisionRunPlan(
        config=config,
        spec=spec,
        run_identity=run_identity,
        git_state=state,
        input_identities=identities,
        output_paths=output_paths,
        manifest_path=manifest_path,
        validation_checks=tuple(checks),
        warnings=tuple(warnings),
        failures=tuple(failures),
    )
