"""Fail-closed output path protection for revision artifacts."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rate.revision.config import REVISION_ID, RevisionConfig, RevisionConfigError
from rate.revision.identity import RunLevel

GENERIC_OUTPUT_NAMES = {
    "data.npy",
    "manifest.json",
    "output.npy",
    "output.json",
    "results.npy",
    "results.json",
}


class UnsafeRevisionPathError(RevisionConfigError):
    """Raised when a proposed output could escape or overwrite protected paths."""


def atomic_temporary_path(path: Path, *, marker: str) -> Path:
    """Return a short deterministic sibling name safe below NAME_MAX."""
    if not re.fullmatch(r"[a-z0-9_-]+", marker):
        raise UnsafeRevisionPathError(f"Unsafe atomic temporary marker: {marker!r}.")
    identity = hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:20]
    return path.parent / f".{identity}.{marker}-{os.getpid()}"


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class RevisionOutputGuard:
    """Resolve revision outputs without creating or overwriting them."""

    root: Path
    namespace: str = REVISION_ID

    @classmethod
    def from_config(cls, config: RevisionConfig) -> "RevisionOutputGuard":
        paths = config.revision["paths"]
        return cls(
            root=Path(str(paths["revised_output_root"])),
            namespace=str(paths["revision_namespace"]),
        )

    def __post_init__(self) -> None:
        lexical_root = self.root.expanduser().absolute()
        if lexical_root.name != self.namespace:
            raise UnsafeRevisionPathError(
                f"Revision root must end in the protected namespace {self.namespace!r}: {lexical_root}"
            )
        if lexical_root.exists() and lexical_root.is_symlink():
            raise UnsafeRevisionPathError(
                f"Revision root itself may not be a symlink: {lexical_root}"
            )
        object.__setattr__(self, "root", lexical_root.resolve(strict=False))

    @property
    def legacy_root(self) -> Path:
        """Return the legacy parent while keeping the revision child permissible."""
        return self.root.parent

    def resolve_relative(
        self, relative_path: str | Path, *, must_not_exist: bool = True
    ) -> Path:
        """Resolve one relative output path and reject traversal or symlink escape."""
        relative = Path(relative_path)
        if relative.is_absolute():
            raise UnsafeRevisionPathError(
                f"Absolute output substitution is prohibited: {relative}"
            )
        if any(part in {"", ".", ".."} for part in relative.parts):
            raise UnsafeRevisionPathError(
                f"Output path traversal is prohibited: {relative}"
            )
        candidate_lexical = self.root.joinpath(relative)
        candidate = candidate_lexical.resolve(strict=False)
        if not _is_relative_to(candidate, self.root):
            raise UnsafeRevisionPathError(
                f"Output escapes the protected revision namespace: {candidate}"
            )
        if _is_relative_to(candidate, self.legacy_root) and not _is_relative_to(
            candidate, self.root
        ):
            raise UnsafeRevisionPathError(
                f"Output resolves inside the legacy namespace: {candidate}"
            )
        self._reject_existing_symlink_escape(candidate_lexical)
        if must_not_exist and candidate.exists():
            raise UnsafeRevisionPathError(
                f"Refusing to overwrite existing revision output: {candidate}"
            )
        return candidate

    def resolve_run_output(
        self,
        *,
        run_identity: str,
        level: RunLevel,
        logical_name: str,
        subdirectory: str = "outputs",
        must_not_exist: bool = True,
    ) -> Path:
        """Resolve a versioned output beneath the run and reporting-level directories."""
        name = Path(logical_name)
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", run_identity):
            raise UnsafeRevisionPathError(
                f"Unsafe run identity path component: {run_identity!r}."
            )
        if (
            name.name != logical_name
            or name.is_absolute()
            or logical_name.casefold() in GENERIC_OUTPUT_NAMES
        ):
            raise UnsafeRevisionPathError(
                f"Output name must be a specific filename, not {logical_name!r}."
            )
        if not name.suffix:
            raise UnsafeRevisionPathError(
                f"Output name must include a file extension: {logical_name!r}."
            )
        filename = f"{run_identity}__{logical_name}"
        relative = Path(level.directory_name) / run_identity / subdirectory / filename
        return self.resolve_relative(relative, must_not_exist=must_not_exist)

    def plan_outputs(
        self,
        *,
        run_identity: str,
        level: RunLevel,
        logical_names: Iterable[str],
    ) -> tuple[Path, ...]:
        return tuple(
            self.resolve_run_output(
                run_identity=run_identity, level=level, logical_name=name
            )
            for name in logical_names
        )

    def manifest_path(
        self, *, run_identity: str, level: RunLevel, must_not_exist: bool = True
    ) -> Path:
        return self.resolve_run_output(
            run_identity=run_identity,
            level=level,
            logical_name="run_provenance_manifest.json",
            subdirectory="manifests",
            must_not_exist=must_not_exist,
        )

    def _reject_existing_symlink_escape(self, lexical_candidate: Path) -> None:
        current = self.root
        relative_parts = lexical_candidate.relative_to(self.root).parts
        for part in relative_parts[:-1]:
            current = current / part
            if current.is_symlink():
                target = current.resolve(strict=False)
                if not _is_relative_to(target, self.root):
                    raise UnsafeRevisionPathError(
                        f"Symlink escapes revision namespace: {current} -> {target}"
                    )


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Atomically replace a manifest file using a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = atomic_temporary_path(path, marker="tmp")
    if temporary.exists():
        raise UnsafeRevisionPathError(
            f"Atomic-write temporary path already exists: {temporary}"
        )
    try:
        with temporary.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
