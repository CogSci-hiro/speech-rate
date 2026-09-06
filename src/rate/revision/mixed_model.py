"""Controlled numerical MixedLM adapter for the Cerebral Cortex revision."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from lmeeeg.backends.lmm.base import LMMBackendResult

from rate.revision.config import RevisionConfigError


@dataclass(frozen=True)
class NumericalFitControls:
    """Frozen numerical controls applied at the lmeEEG fitting boundary."""

    response_scale_factor: float
    input_unit: str
    fitting_unit: str
    output_unit: str
    optimizers: tuple[str, ...]
    reml: bool
    maxiter: int
    disp: bool
    full_output: bool
    use_sqrt: bool

    @classmethod
    def from_config(cls, numerical_fitting: Mapping[str, Any]) -> "NumericalFitControls":
        scaling = numerical_fitting["response_scaling"]
        optimizer = numerical_fitting["optimizer"]
        controls = cls(
            response_scale_factor=float(scaling["scale_factor"]),
            input_unit=str(scaling["input_unit"]),
            fitting_unit=str(scaling["fitting_unit"]),
            output_unit=str(scaling["output_unit"]),
            optimizers=tuple(str(value) for value in optimizer["sequence"]),
            reml=bool(optimizer["reml"]),
            maxiter=int(optimizer["maxiter"]),
            disp=bool(optimizer["disp"]),
            full_output=bool(optimizer["full_output"]),
            use_sqrt=bool(optimizer["square_root_covariance_parameterization"]),
        )
        controls.validate()
        return controls

    def validate(self) -> None:
        if self.response_scale_factor != 1e6:
            raise RevisionConfigError("Step 7 response scale factor must be exactly 1e6.")
        if (self.input_unit, self.fitting_unit, self.output_unit) != (
            "volts",
            "microvolts",
            "volts",
        ):
            raise RevisionConfigError("Step 7 response units differ from the amendment.")
        if self.optimizers != ("lbfgs", "bfgs", "cg"):
            raise RevisionConfigError("Step 7 optimizer sequence differs from the amendment.")
        if not self.reml or self.maxiter != 2000 or self.disp or not self.full_output:
            raise RevisionConfigError("Step 7 MixedLM fit controls differ from the amendment.")
        if not self.use_sqrt:
            raise RevisionConfigError("Step 7 requires square-root covariance parameters.")

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_unit": self.input_unit,
            "fitting_unit": self.fitting_unit,
            "output_unit": self.output_unit,
            "response_scale_factor": self.response_scale_factor,
            "optimizers": list(self.optimizers),
            "reml": self.reml,
            "maxiter": self.maxiter,
            "disp": self.disp,
            "full_output": self.full_output,
            "square_root_covariance_parameterization": self.use_sqrt,
        }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else str(number)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "todense"):
        return _json_safe(np.asarray(value.todense()))
    return {"type": type(value).__name__, "representation": str(value)}


def _warning_records(caught: Sequence[warnings.WarningMessage]) -> list[dict[str, str]]:
    return [
        {
            "category": warning.category.__name__,
            "message": str(warning.message),
        }
        for warning in caught
    ]


class ControlledStatsModelsLMMBackend:
    """lmeEEG-compatible backend with frozen per-feature optimizer retries."""

    def __init__(self, controls: NumericalFitControls):
        self.controls = controls

    def fit_mass_univariate(
        self,
        eeg: np.ndarray,
        metadata: pd.DataFrame,
        design_spec: Any,
        show_progress: bool = True,
        store_fitted_random_effects: bool = False,
        store_marginal_eeg: bool = True,
        output_dtype: np.dtype | None = None,
    ) -> LMMBackendResult:
        from rich.progress import (
            BarColumn,
            Progress,
            SpinnerColumn,
            TextColumn,
            TimeElapsedColumn,
            TimeRemainingColumn,
        )

        values = np.asarray(eeg)
        n_observations, n_locations, n_times = values.shape
        n_features = n_locations * n_times
        if output_dtype is None:
            output_dtype = values.dtype
        fixed_maps = {
            column: np.full((n_locations, n_times), np.nan, dtype=float)
            for column in design_spec.fixed_column_names
        }
        fitted_random_effects = (
            np.full(values.shape, np.nan, dtype=output_dtype)
            if store_fitted_random_effects
            else None
        )
        marginal_eeg = (
            np.full(values.shape, np.nan, dtype=output_dtype)
            if store_marginal_eeg
            else None
        )
        random_variance = np.full((n_locations, n_times), np.nan, dtype=float)
        residual_variance = np.full((n_locations, n_times), np.nan, dtype=float)
        diagnostics_rows: list[dict[str, Any]] = []
        mixed_formula = design_spec.parsed_formula.fixed_formula
        group_variable = design_spec.group_variable

        progress = None
        if show_progress:
            progress = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
            )
        with progress or nullcontext() as active_progress:
            task_id = (
                active_progress.add_task("Fitting mixed models", total=n_features)
                if active_progress is not None
                else None
            )
            for location_index in range(n_locations):
                for time_index in range(n_times):
                    feature_vector = values[:, location_index, time_index]
                    feature_data = metadata.copy(deep=False)
                    feature_data["y"] = feature_vector
                    mixed_model = smf.mixedlm(
                        mixed_formula,
                        data=feature_data,
                        groups=feature_data[group_variable],
                        re_formula="1",
                        use_sqrt=self.controls.use_sqrt,
                    )
                    attempts: list[dict[str, Any]] = []
                    start_params = None
                    selected_optimizer: str | None = None
                    final_result = None
                    for optimizer in self.controls.optimizers:
                        result = None
                        error: str | None = None
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            try:
                                result = mixed_model.fit(
                                    start_params=start_params,
                                    reml=self.controls.reml,
                                    method=optimizer,
                                    maxiter=self.controls.maxiter,
                                    disp=self.controls.disp,
                                    full_output=self.controls.full_output,
                                )
                            except Exception as exc:  # pragma: no cover - rare backend failure
                                error = f"{type(exc).__name__}: {exc}"
                        converged = bool(
                            result is not None and getattr(result, "converged", False)
                        )
                        attempt = {
                            "optimizer": optimizer,
                            "warm_started_from_previous": start_params is not None,
                            "converged": converged,
                            "iteration_history": _json_safe(
                                None if result is None else getattr(result, "hist", None)
                            ),
                            "warnings": _warning_records(caught),
                            "error": error,
                        }
                        attempts.append(attempt)
                        if result is not None:
                            final_result = result
                            start_params = result.params_object
                        if converged:
                            selected_optimizer = optimizer
                            break

                    feature_random_variance = np.nan
                    feature_residual_variance = np.nan
                    icc = np.nan
                    covariance_singular = False
                    covariance_usable = False
                    hessian_finite = False
                    hessian_positive_definite = False
                    hessian_singular = True
                    hessian_min_eigenvalue = np.nan
                    hessian_max_eigenvalue = np.nan
                    hessian_eigenvalue_ratio = np.nan
                    finite_results = False
                    result_error: str | None = None
                    all_warning_messages = [
                        warning["message"]
                        for attempt in attempts
                        for warning in attempt["warnings"]
                    ]
                    raw_boundary_warning_count = sum(
                        "boundary of the parameter space" in message.lower()
                        for message in all_warning_messages
                    )
                    covariance_singular = any(
                        "covariance is singular" in message.lower()
                        for message in all_warning_messages
                    )

                    if final_result is not None:
                        try:
                            for column in design_spec.fixed_column_names:
                                fixed_maps[column][location_index, time_index] = float(
                                    final_result.fe_params[column]
                                )
                            feature_random_variance = float(
                                np.squeeze(final_result.cov_re.to_numpy())
                            )
                            feature_residual_variance = float(final_result.scale)
                            random_variance[location_index, time_index] = (
                                feature_random_variance
                            )
                            residual_variance[location_index, time_index] = (
                                feature_residual_variance
                            )
                            denominator = (
                                feature_random_variance + feature_residual_variance
                            )
                            if denominator > 0:
                                icc = feature_random_variance / denominator

                            covariance = np.asarray(final_result.cov_re, dtype=float)
                            covariance_usable = bool(
                                np.isfinite(covariance).all()
                                and np.isfinite(feature_residual_variance)
                                and feature_random_variance >= 0
                                and feature_residual_variance > 0
                                and np.isfinite(icc)
                            )
                            covariance_singular = covariance_singular or bool(
                                np.linalg.matrix_rank(covariance) < covariance.shape[0]
                            )

                            hessian, hessian_singular = mixed_model.hessian(
                                final_result.params_object
                            )
                            information = -np.asarray(hessian, dtype=float)
                            hessian_finite = bool(np.isfinite(information).all())
                            if hessian_finite:
                                eigenvalues = np.linalg.eigvalsh(information)
                                hessian_min_eigenvalue = float(np.min(eigenvalues))
                                hessian_max_eigenvalue = float(np.max(eigenvalues))
                                hessian_positive_definite = bool(
                                    hessian_min_eigenvalue > 0
                                )
                                if hessian_max_eigenvalue != 0:
                                    hessian_eigenvalue_ratio = float(
                                        hessian_min_eigenvalue
                                        / hessian_max_eigenvalue
                                    )
                            group_random_effects = {
                                label: float(
                                    series.iloc[0]
                                    if hasattr(series, "iloc")
                                    else np.ravel(series)[0]
                                )
                                for label, series in final_result.random_effects.items()
                            }
                            fitted_random = np.asarray(
                                [
                                    group_random_effects[label]
                                    for label in feature_data[group_variable]
                                ],
                                dtype=output_dtype,
                            )
                            if fitted_random_effects is not None:
                                fitted_random_effects[
                                    :, location_index, time_index
                                ] = fitted_random
                            if marginal_eeg is not None:
                                marginal_eeg[:, location_index, time_index] = (
                                    feature_vector.astype(output_dtype, copy=False)
                                    - fitted_random
                                )
                            fitted_fixed = np.asarray(
                                [
                                    fixed_maps[column][location_index, time_index]
                                    for column in design_spec.fixed_column_names
                                ]
                            )
                            finite_results = bool(
                                np.isfinite(fitted_fixed).all()
                                and np.isfinite(fitted_random).all()
                                and np.isfinite(feature_random_variance)
                                and np.isfinite(feature_residual_variance)
                            )
                        except Exception as exc:  # pragma: no cover - fail-closed path
                            result_error = f"{type(exc).__name__}: {exc}"

                    hard_failure_reasons: list[str] = []
                    if selected_optimizer is None:
                        hard_failure_reasons.append("all_optimizers_nonconverged")
                    if not finite_results:
                        hard_failure_reasons.append("non_finite_results")
                    if not covariance_usable:
                        hard_failure_reasons.append("unusable_covariance")
                    converged = not hard_failure_reasons
                    boundary_warning = raw_boundary_warning_count > 0
                    message_parts = all_warning_messages.copy()
                    if result_error:
                        message_parts.append(result_error)
                    diagnostics_rows.append(
                        {
                            "location": location_index,
                            "channel": location_index,
                            "time": time_index,
                            "converged": converged,
                            "boundary_warning": boundary_warning,
                            "raw_boundary_warning_count": raw_boundary_warning_count,
                            "raw_boundary_warning_label": (
                                "unit_dependent_absolute_covariance_threshold"
                            ),
                            "selected_optimizer": selected_optimizer,
                            "optimizer_attempts": attempts,
                            "random_intercept_variance_microvolts_squared": (
                                feature_random_variance
                            ),
                            "residual_variance_microvolts_squared": (
                                feature_residual_variance
                            ),
                            "scale_invariant_icc": icc,
                            "covariance_singular": covariance_singular,
                            "covariance_usable": covariance_usable,
                            "hessian_finite": hessian_finite,
                            "hessian_positive_definite": (
                                hessian_positive_definite
                            ),
                            "hessian_singular": bool(hessian_singular),
                            "hessian_min_eigenvalue": hessian_min_eigenvalue,
                            "hessian_max_eigenvalue": hessian_max_eigenvalue,
                            "hessian_eigenvalue_ratio": hessian_eigenvalue_ratio,
                            "finite_results": finite_results,
                            "hard_failure_reasons": hard_failure_reasons,
                            "message": " | ".join(message_parts),
                        }
                    )
                    if active_progress is not None and task_id is not None:
                        active_progress.advance(task_id)

        return LMMBackendResult(
            fixed_effects_maps=fixed_maps,
            fitted_random_effects=fitted_random_effects,
            marginal_eeg=marginal_eeg,
            random_effect_variance_map=random_variance,
            residual_variance_map=residual_variance,
            feature_diagnostics=pd.DataFrame(diagnostics_rows),
        )


@contextmanager
def controlled_lmeeeg_backend(
    controls: NumericalFitControls,
) -> Iterator[None]:
    """Route the public lmeEEG API through the controlled local backend."""
    from unittest.mock import patch
    import lmeeeg.api.fit as fit_api

    with patch.object(
        fit_api,
        "StatsModelsLMMBackend",
        new=lambda: ControlledStatsModelsLMMBackend(controls),
    ):
        yield


def summarize_feature_diagnostics(table: pd.DataFrame) -> dict[str, Any]:
    """Return JSON-safe aggregate diagnostics without scientific coefficients."""
    if table.empty:
        raise RevisionConfigError("Mixed-model feature diagnostics are empty.")
    icc = pd.to_numeric(table["scale_invariant_icc"], errors="coerce").to_numpy()
    finite_icc = icc[np.isfinite(icc)]
    quantile_probabilities = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
    quantiles = (
        np.quantile(finite_icc, quantile_probabilities)
        if len(finite_icc)
        else np.full(len(quantile_probabilities), np.nan)
    )
    selected = table["selected_optimizer"].fillna("none").astype(str)
    attempted: dict[str, int] = {}
    converged_attempts: dict[str, int] = {}
    for attempts in table["optimizer_attempts"]:
        for attempt in attempts:
            optimizer = str(attempt["optimizer"])
            attempted[optimizer] = attempted.get(optimizer, 0) + 1
            if attempt["converged"]:
                converged_attempts[optimizer] = converged_attempts.get(optimizer, 0) + 1
    failed_rows = table.loc[~table["converged"].astype(bool)]
    records = feature_diagnostics_records(table)
    diagnostics_sha256 = hashlib.sha256(
        json.dumps(
            records, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
    ).hexdigest()
    return {
        "features": int(len(table)),
        "converged_features": int(table["converged"].sum()),
        "failed_features": int(len(failed_rows)),
        "complete_feature_diagnostics_sha256": diagnostics_sha256,
        "selected_optimizer_counts": {
            key: int(value) for key, value in selected.value_counts().sort_index().items()
        },
        "optimizer_attempt_counts": dict(sorted(attempted.items())),
        "optimizer_converged_attempt_counts": dict(sorted(converged_attempts.items())),
        "raw_library_boundary_warning_count": int(
            table["raw_boundary_warning_count"].sum()
        ),
        "raw_library_boundary_warning_features": int(
            table["boundary_warning"].sum()
        ),
        "raw_library_boundary_warning_label": (
            "unit_dependent_absolute_covariance_threshold"
        ),
        "covariance_singular_features": int(table["covariance_singular"].sum()),
        "unusable_covariance_features": int((~table["covariance_usable"]).sum()),
        "non_finite_result_features": int((~table["finite_results"]).sum()),
        "hessian_non_finite_features": int((~table["hessian_finite"]).sum()),
        "hessian_non_positive_definite_features": int(
            (~table["hessian_positive_definite"]).sum()
        ),
        "icc": {
            "finite_count": int(len(finite_icc)),
            "non_finite_count": int(len(icc) - len(finite_icc)),
            "mean": float(np.mean(finite_icc)) if len(finite_icc) else None,
            "quantiles": {
                f"q{int(probability * 100):02d}": float(value)
                for probability, value in zip(
                    quantile_probabilities, quantiles, strict=True
                )
            },
        },
        "failed_feature_details": [
            {
                "location": int(row.location),
                "time": int(row.time),
                "hard_failure_reasons": list(row.hard_failure_reasons),
                "message": str(row.message),
                "optimizer_attempts": row.optimizer_attempts,
            }
            for row in failed_rows.itertuples()
        ],
    }


def feature_diagnostics_records(table: pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize complete per-feature numerical diagnostics for provenance."""
    return [_json_safe(record) for record in table.to_dict(orient="records")]
