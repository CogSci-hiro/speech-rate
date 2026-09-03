"""Deterministic identities for Cerebral Cortex revision runs."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from enum import Enum

from rate.revision.config import FROZEN_VARIANTS, RevisionConfig, RevisionConfigError


class RunLevel(str, Enum):
    """Reporting status of a planned revision run."""

    DEVELOPMENT = "development"
    INTERMEDIATE = "intermediate"
    DEFINITIVE = "definitive"

    @property
    def directory_name(self) -> str:
        return "development_only" if self is RunLevel.DEVELOPMENT else self.value


@dataclass(frozen=True)
class RevisionRunSpec:
    """Scientifically identifying fields for a revision run."""

    analysis_name: str
    preprocessing_variant: str
    sample_id: str
    model_or_contrast_id: str
    permutation_level: RunLevel

    def __post_init__(self) -> None:
        for field_name in ("analysis_name", "sample_id", "model_or_contrast_id"):
            value = getattr(self, field_name)
            if not value or not value.strip():
                raise RevisionConfigError(
                    f"Run identity field {field_name} must not be empty."
                )
        if self.preprocessing_variant not in FROZEN_VARIANTS:
            raise RevisionConfigError(
                f"Unknown preprocessing variant: {self.preprocessing_variant!r}."
            )

    def as_dict(self) -> dict[str, str]:
        payload = asdict(self)
        payload["permutation_level"] = self.permutation_level.value
        return payload


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    if not slug:
        raise RevisionConfigError(
            f"Cannot derive a safe run-identity component from {value!r}."
        )
    return slug


def build_run_identity(config: RevisionConfig, spec: RevisionRunSpec) -> str:
    """Build a deterministic identity that changes with any scientific dimension."""
    identity_payload = {"config_hash": config.config_hash, "run_spec": spec.as_dict()}
    digest = hashlib.sha256(
        json.dumps(identity_payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
    ).hexdigest()[:12]
    components = (
        _slug(spec.analysis_name),
        _slug(spec.preprocessing_variant),
        _slug(spec.sample_id),
        _slug(spec.model_or_contrast_id),
        spec.permutation_level.value,
        f"cfg-{config.config_hash[:12]}",
        f"run-{digest}",
    )
    return "__".join(components)
