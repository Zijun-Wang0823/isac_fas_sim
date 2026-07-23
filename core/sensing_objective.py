from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

import numpy as np

from core.types import ScheduleAction, SystemConfig


WEIGHTED_SUM_ILLUMINATION = "weighted_sum_illumination"
NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION = (
    "normalized_object_min_mean_illumination"
)
FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION = (
    "fixed_reference_fair_absolute_illumination"
)
WEIGHTED_SUM_SENSING_OBJECTIVE_SCHEMA_VERSION = "weighted_sum_illumination_v1"
NORMALIZED_SENSING_OBJECTIVE_SCHEMA_VERSION = "normalized_object_min_mean_v1"
# Backward-compatible alias for callers that explicitly mean the normalized mode.
SENSING_OBJECTIVE_SCHEMA_VERSION = NORMALIZED_SENSING_OBJECTIVE_SCHEMA_VERSION
LEGACY_FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION = (
    "fixed_reference_fair_absolute_capped_secondary_v2"
)
FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION = (
    "fixed_reference_absolute_capped_secondary_nonfatal_relative_fairness_"
    "lambda_0p05_actual_hbf_v3"
)


def resolve_sensing_objective_schema_version(config_or_mode: Any) -> str:
    """Resolve the provenance schema from the configured sensing objective mode."""

    mode = str(
        getattr(config_or_mode, "sensing_objective_mode", config_or_mode)
    )
    schemas = {
        WEIGHTED_SUM_ILLUMINATION: WEIGHTED_SUM_SENSING_OBJECTIVE_SCHEMA_VERSION,
        NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION: (
            NORMALIZED_SENSING_OBJECTIVE_SCHEMA_VERSION
        ),
        FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION: (
            FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION
        ),
    }
    try:
        return schemas[mode]
    except KeyError as exc:
        raise ValueError(f"unsupported sensing objective mode: {mode}") from exc


@dataclass(frozen=True)
class FixedSensingReference:
    geometry: str
    analog_mode: str
    reference_hash: str
    efficiency_by_object_rb: np.ndarray
    reference_by_object: np.ndarray
    schedule_hash: str
    valid: bool
    status: str

    def audit(self) -> dict[str, Any]:
        return {
            "sensing_fixed_reference_geometry": self.geometry,
            "sensing_fixed_reference_analog_mode": self.analog_mode,
            "sensing_fixed_reference_hash": self.reference_hash,
            "sensing_fixed_reference_efficiency_by_object_rb": [
                [_finite_or_none(value) for value in row]
                for row in self.efficiency_by_object_rb
            ],
            "sensing_fixed_reference_by_object": [
                _finite_or_none(value) for value in self.reference_by_object
            ],
            "sensing_fixed_reference_schedule_hash": self.schedule_hash,
            "sensing_fixed_reference_base_valid": self.valid,
            "sensing_fixed_reference_status": self.status,
        }


@dataclass(frozen=True)
class SensingObjectiveContext:
    mode: str
    schema_version: str
    min_weight: float
    mean_weight: float
    absolute_secondary_cap: float
    reference_epsilon: float
    required_object_indices: tuple[int, ...]
    assigned_rb_count_by_object: np.ndarray
    assignment_mask: np.ndarray
    sensing_weights: np.ndarray
    reference_by_object: np.ndarray
    reference_efficiency_by_object_rb: np.ndarray
    current_reference_by_object: np.ndarray
    current_reference_efficiency_by_object_rb: np.ndarray
    fixed_reference_by_object: np.ndarray
    fixed_reference_efficiency_by_object_rb: np.ndarray
    fixed_reference_geometry: str
    fixed_reference_analog_mode: str
    fixed_reference_hash: str
    fixed_reference_valid: bool
    relative_fairness_ratio: float
    relative_fairness_penalty_weight: float
    absolute_floor_enabled: bool
    absolute_floor: float | None
    absolute_floor_lock_tolerance: float
    absolute_floor_penalty_weight: float
    required_object_coverage_valid: bool
    reference_valid: bool
    status: str

    @property
    def valid(self) -> bool:
        return bool(
            self.required_object_coverage_valid and self.reference_valid
        )

    @property
    def uses_fixed_reference(self) -> bool:
        return self.mode == FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION

    @property
    def absolute_floor_active(self) -> bool:
        return bool(
            self.uses_fixed_reference
            and self.absolute_floor_enabled
            and self.absolute_floor is not None
        )

    def audit(self) -> dict[str, Any]:
        required = set(self.required_object_indices)
        references = [
            (
                None
                if index in required
                and (
                    not np.isfinite(value)
                    or value <= self.reference_epsilon
                )
                else _finite_or_none(value)
            )
            for index, value in enumerate(self.reference_by_object)
        ]
        efficiencies = [
            [_finite_or_none(value) for value in row]
            for row in self.reference_efficiency_by_object_rb
        ]
        return {
            "sensing_objective_mode": self.mode,
            "sensing_objective_schema_version": self.schema_version,
            "sensing_min_weight": self.min_weight,
            "sensing_mean_weight": self.mean_weight,
            "sensing_absolute_secondary_cap": self.absolute_secondary_cap,
            "sensing_reference_epsilon": self.reference_epsilon,
            "required_sensing_object_indices": list(
                self.required_object_indices
            ),
            "assigned_sensing_rb_count_by_object": (
                self.assigned_rb_count_by_object.astype(int).tolist()
            ),
            "sensing_assignment_mask_applied": True,
            "sensing_reference_by_object": references,
            "sensing_reference_efficiency_by_object_rb": efficiencies,
            "sensing_current_placement_reference_by_object": [
                _finite_or_none(value)
                for value in self.current_reference_by_object
            ],
            "sensing_current_placement_reference_efficiency_by_object_rb": [
                [_finite_or_none(value) for value in row]
                for row in self.current_reference_efficiency_by_object_rb
            ],
            "sensing_fixed_reference_geometry": self.fixed_reference_geometry,
            "sensing_fixed_reference_analog_mode": self.fixed_reference_analog_mode,
            "sensing_fixed_reference_hash": self.fixed_reference_hash,
            "sensing_fixed_reference_by_object": [
                _finite_or_none(value) for value in self.fixed_reference_by_object
            ],
            "sensing_fixed_reference_efficiency_by_object_rb": [
                [_finite_or_none(value) for value in row]
                for row in self.fixed_reference_efficiency_by_object_rb
            ],
            "sensing_fixed_reference_valid": self.fixed_reference_valid,
            "sensing_relative_fairness_ratio": self.relative_fairness_ratio,
            "sensing_relative_fairness_penalty_weight": (
                self.relative_fairness_penalty_weight
            ),
            "sensing_absolute_floor_enabled": self.absolute_floor_enabled,
            "sensing_absolute_floor_active": self.absolute_floor_active,
            "sensing_absolute_floor": self.absolute_floor,
            "sensing_absolute_floor_lock_tolerance": (
                self.absolute_floor_lock_tolerance
            ),
            "sensing_absolute_floor_penalty_weight": (
                self.absolute_floor_penalty_weight
            ),
            "sensing_reference_valid": self.reference_valid,
            "sensing_required_object_coverage_valid": (
                self.required_object_coverage_valid
            ),
            "sensing_objective_context_status": self.status,
            "legacy_weighted_sum_sensing_calibration_compatible": bool(
                self.mode == WEIGHTED_SUM_ILLUMINATION
            ),
            "legacy_weighted_sum_sensing_calibration_status": (
                "compatible"
                if self.mode == WEIGHTED_SUM_ILLUMINATION
                else "incompatible_objective_semantics"
            ),
        }


def build_sensing_objective_context(
    analog_by_rb: np.ndarray,
    sensing_channels: np.ndarray,
    schedule: ScheduleAction,
    sensing_weights: np.ndarray,
    total_power: float,
    config: SystemConfig,
    *,
    fixed_reference: FixedSensingReference | None = None,
) -> SensingObjectiveContext:
    analog = np.asarray(analog_by_rb, dtype=complex)
    sensing = np.asarray(sensing_channels, dtype=complex)
    weights = np.asarray(sensing_weights, dtype=float)
    expected_analog = (
        config.num_rb,
        sensing.shape[-1],
        config.num_rf_chains,
    )
    if analog.shape != expected_analog:
        raise ValueError(f"analog_by_rb must have shape {expected_analog}")
    if sensing.shape != (
        config.num_objects,
        config.num_rb,
        sensing.shape[-1],
    ):
        raise ValueError("sensing_channels must have shape [U,B,N]")
    if weights.shape != (config.num_objects, config.num_rb):
        raise ValueError("sensing_weights must have shape [U,B]")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("sensing_weights must be finite and nonnegative")
    schedule.validate(config)
    power = float(total_power)
    if not np.isfinite(power) or power < 0.0:
        raise ValueError("total_power must be finite and nonnegative")

    assigned_counts = np.sum(schedule.M_s, axis=0, dtype=np.int64)
    required = (
        tuple(range(config.num_objects))
        if config.sensing_require_all_objects
        else tuple(int(u) for u in np.flatnonzero(assigned_counts))
    )
    coverage_valid = bool(
        required and all(assigned_counts[u] >= 1 for u in required)
    )

    current_fixed_base = build_fixed_sensing_reference(
        analog,
        sensing,
        config,
        geometry="current_placement",
        analog_mode="current_fixed_analog",
    )
    current_rho = current_fixed_base.efficiency_by_object_rb
    current_references = _references_for_schedule(
        current_rho, schedule, weights, power, required
    )
    if fixed_reference is None:
        fixed_rho = np.full_like(current_rho, np.nan)
        fixed_references = np.full(config.num_objects, np.nan, dtype=float)
        fixed_geometry = config.sensing_fixed_reference_geometry
        fixed_analog_mode = config.sensing_fixed_reference_analog_mode
        fixed_hash = "not_provided"
        fixed_valid = False
    else:
        fixed_rho = np.asarray(
            fixed_reference.efficiency_by_object_rb, dtype=float
        )
        if fixed_rho.shape != (config.num_objects, config.num_rb):
            raise ValueError(
                "fixed sensing reference must have shape [num_objects, num_rb]"
            )
        stored_fixed_references = np.asarray(
            fixed_reference.reference_by_object, dtype=float
        )
        if stored_fixed_references.shape != (config.num_objects,):
            raise ValueError(
                "fixed sensing reference values must have shape [num_objects]"
            )
        fixed_references = (
            stored_fixed_references.copy()
            if np.all(np.isfinite(stored_fixed_references))
            else _references_for_schedule(
                fixed_rho, schedule, weights, power, required
            )
        )
        fixed_geometry = fixed_reference.geometry
        fixed_analog_mode = fixed_reference.analog_mode
        fixed_hash = fixed_reference.reference_hash
        fixed_valid = bool(
            fixed_reference.valid
            and all(
                np.isfinite(fixed_references[u])
                and fixed_references[u] > config.sensing_fixed_reference_epsilon
                for u in required
            )
        )

    uses_fixed = bool(
        config.sensing_objective_mode
        == FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION
    )
    references = fixed_references if uses_fixed else current_references
    rho = fixed_rho if uses_fixed else current_rho
    epsilon = (
        config.sensing_fixed_reference_epsilon
        if uses_fixed
        else config.sensing_reference_epsilon
    )

    reference_valid = bool(
        required
        and all(
            np.isfinite(references[u])
            and references[u] > epsilon
            for u in required
        )
    )
    status = (
        "ok"
        if coverage_valid and reference_valid
        else "missing_required_sensing_object_coverage"
        if not coverage_valid
        else "invalid_required_sensing_reference"
    )
    return SensingObjectiveContext(
        mode=config.sensing_objective_mode,
        schema_version=resolve_sensing_objective_schema_version(config),
        min_weight=(
            config.sensing_absolute_min_weight
            if uses_fixed
            else config.sensing_min_weight
        ),
        mean_weight=(
            config.sensing_absolute_mean_weight
            if uses_fixed
            else config.sensing_mean_weight
        ),
        absolute_secondary_cap=config.sensing_absolute_secondary_cap,
        reference_epsilon=epsilon,
        required_object_indices=required,
        assigned_rb_count_by_object=assigned_counts,
        assignment_mask=np.asarray(schedule.M_s, dtype=bool).T.copy(),
        sensing_weights=weights.copy(),
        reference_by_object=references,
        reference_efficiency_by_object_rb=rho,
        current_reference_by_object=current_references,
        current_reference_efficiency_by_object_rb=current_rho,
        fixed_reference_by_object=fixed_references,
        fixed_reference_efficiency_by_object_rb=fixed_rho,
        fixed_reference_geometry=fixed_geometry,
        fixed_reference_analog_mode=fixed_analog_mode,
        fixed_reference_hash=fixed_hash,
        fixed_reference_valid=fixed_valid,
        relative_fairness_ratio=config.sensing_relative_fairness_ratio,
        relative_fairness_penalty_weight=(
            config.sensing_relative_fairness_penalty_weight
        ),
        absolute_floor_enabled=config.sensing_absolute_floor_enabled,
        absolute_floor=config.sensing_absolute_floor,
        absolute_floor_lock_tolerance=(
            config.sensing_absolute_floor_lock_tolerance
        ),
        absolute_floor_penalty_weight=(
            config.sensing_absolute_floor_penalty_weight
        ),
        required_object_coverage_valid=coverage_valid,
        reference_valid=reference_valid,
        status=status,
    )


def build_fixed_sensing_reference(
    analog_by_rb: np.ndarray,
    sensing_channels: np.ndarray,
    config: SystemConfig,
    *,
    geometry: str | None = None,
    analog_mode: str | None = None,
    state_hash: str = "",
    schedule: ScheduleAction | None = None,
    sensing_weights: np.ndarray | None = None,
    total_power: float | None = None,
) -> FixedSensingReference:
    analog = np.asarray(analog_by_rb, dtype=complex)
    sensing = np.asarray(sensing_channels, dtype=complex)
    if analog.shape != (
        config.num_rb,
        sensing.shape[-1],
        config.num_rf_chains,
    ):
        raise ValueError("fixed-reference analog has an invalid shape")
    if sensing.shape != (
        config.num_objects,
        config.num_rb,
        sensing.shape[-1],
    ):
        raise ValueError("fixed-reference sensing channels have an invalid shape")
    rho = np.full((config.num_objects, config.num_rb), np.nan, dtype=float)
    for b in range(config.num_rb):
        F = analog[b]
        gram = _hermitian(F.conjugate().T @ F)
        for u in range(config.num_objects):
            a_eff = F.conjugate().T @ sensing[u, b]
            A_eff = _hermitian(np.outer(a_eff, a_eff.conjugate()))
            value = generalized_maximum_hermitian_eigenvalue(A_eff, gram)
            if value is not None:
                rho[u, b] = value
    resolved_geometry = str(
        config.sensing_fixed_reference_geometry if geometry is None else geometry
    )
    resolved_analog = str(
        config.sensing_fixed_reference_analog_mode
        if analog_mode is None
        else analog_mode
    )
    if schedule is None:
        reference_by_object = np.full(config.num_objects, np.nan, dtype=float)
        schedule_hash = "not_provided"
    else:
        schedule.validate(config)
        resolved_weights = (
            np.ones((config.num_objects, config.num_rb), dtype=float)
            if sensing_weights is None
            else np.asarray(sensing_weights, dtype=float)
        )
        if resolved_weights.shape != (config.num_objects, config.num_rb):
            raise ValueError(
                "fixed-reference sensing_weights must have shape [U,B]"
            )
        resolved_power = (
            float(config.p_max) if total_power is None else float(total_power)
        )
        required = (
            tuple(range(config.num_objects))
            if config.sensing_require_all_objects
            else tuple(int(u) for u in np.flatnonzero(np.any(schedule.M_s, axis=0)))
        )
        reference_by_object = _references_for_schedule(
            rho,
            schedule,
            resolved_weights,
            resolved_power,
            required,
        )
        schedule_hash = hashlib.sha256(
            (
                _array_hash(schedule.M_c.astype(np.int8))
                + _array_hash(schedule.M_s.astype(np.int8))
            ).encode("ascii")
        ).hexdigest()
    valid = bool(
        np.all(np.isfinite(rho))
        and np.all(rho >= 0.0)
        and (
            schedule is None
            or np.all(np.isfinite(reference_by_object))
        )
    )
    status = "ok" if valid else "invalid_fixed_reference_efficiency"
    digest = _fixed_reference_hash(
        geometry=resolved_geometry,
        analog_mode=resolved_analog,
        state_hash=str(state_hash),
        analog=analog,
        sensing=sensing,
        efficiency=rho,
        reference_by_object=reference_by_object,
        schedule_hash=schedule_hash,
    )
    return FixedSensingReference(
        geometry=resolved_geometry,
        analog_mode=resolved_analog,
        reference_hash=digest,
        efficiency_by_object_rb=rho,
        reference_by_object=reference_by_object,
        schedule_hash=schedule_hash,
        valid=valid,
        status=status,
    )


def _references_for_schedule(
    efficiency: np.ndarray,
    schedule: ScheduleAction,
    weights: np.ndarray,
    power: float,
    required: tuple[int, ...],
) -> np.ndarray:
    references = np.full(efficiency.shape[0], np.nan, dtype=float)
    for u in required:
        assigned = np.flatnonzero(schedule.M_s[:, u])
        candidates = weights[u, assigned] * efficiency[u, assigned]
        if candidates.size and np.all(np.isfinite(candidates)):
            references[u] = power * float(np.max(candidates))
    return references


def generalized_maximum_hermitian_eigenvalue(
    numerator: np.ndarray,
    gram: np.ndarray,
) -> float | None:
    A = _hermitian(np.asarray(numerator, dtype=complex))
    G = _hermitian(np.asarray(gram, dtype=complex))
    if A.shape != G.shape or A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("generalized eigenvalue matrices must be square and aligned")
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(G)):
        return None
    values, vectors = np.linalg.eigh(G)
    scale = max(float(np.max(np.abs(values), initial=0.0)), 1.0)
    tolerance = np.finfo(float).eps * max(G.shape[0], 1) * scale
    keep = values > tolerance
    if not np.any(keep):
        return None
    whitening = vectors[:, keep] / np.sqrt(values[keep])[None, :]
    whitened = _hermitian(whitening.conjugate().T @ A @ whitening)
    maximum = float(np.max(np.linalg.eigvalsh(whitened), initial=0.0))
    if not np.isfinite(maximum):
        return None
    return max(maximum, 0.0)


def sensing_metrics_from_pair_illumination(
    pair_illumination: np.ndarray,
    context: SensingObjectiveContext,
) -> dict[str, Any]:
    pair_values = np.asarray(pair_illumination, dtype=float)
    if pair_values.shape != context.sensing_weights.shape:
        raise ValueError("pair_illumination must have shape [U,B]")
    if not np.all(np.isfinite(pair_values)):
        raise ValueError("pair_illumination must be finite")
    weighted_pairs = (
        context.sensing_weights * pair_values * context.assignment_mask
    )
    illumination = np.sum(weighted_pairs, axis=1)
    weighted_sum = float(np.sum(illumination))
    q_rel = _quality_by_reference(
        illumination,
        context.current_reference_by_object,
        context.required_object_indices,
        context.reference_epsilon,
    )
    q_abs = _quality_by_reference(
        illumination,
        context.fixed_reference_by_object,
        context.required_object_indices,
        context.reference_epsilon,
    )
    selected_quality = q_abs if context.uses_fixed_reference else q_rel
    required_values = np.asarray(
        [selected_quality[u] for u in context.required_object_indices],
        dtype=float,
    )
    normalized_valid = bool(
        context.valid
        and required_values.size
        and np.all(np.isfinite(required_values))
    )
    minimum = float(np.min(required_values)) if normalized_valid else None
    mean = float(np.mean(required_values)) if normalized_valid else None

    rel_required = np.asarray(
        [q_rel[u] for u in context.required_object_indices], dtype=float
    )
    rel_valid = bool(
        rel_required.size and np.all(np.isfinite(rel_required))
    )
    rel_mean = float(np.mean(rel_required)) if rel_valid else None
    relative_fairness_ratio = (
        float(np.min(rel_required) / max(rel_mean, context.reference_epsilon))
        if rel_valid and rel_mean is not None
        else None
    )
    relative_fairness_satisfied = (
        [
            bool(
                q_rel[u]
                + context.reference_epsilon
                >= context.relative_fairness_ratio * float(rel_mean)
            )
            for u in context.required_object_indices
        ]
        if rel_valid and rel_mean is not None
        else None
    )
    fairness_required = np.full(illumination.shape, np.nan, dtype=float)
    fairness_margin = np.full(illumination.shape, np.nan, dtype=float)
    fairness_shortfall = np.full(illumination.shape, np.nan, dtype=float)
    fairness_normalized_shortfall = np.full(
        illumination.shape, np.nan, dtype=float
    )
    if rel_valid and rel_mean is not None:
        required_value = context.relative_fairness_ratio * rel_mean
        normalizer = max(required_value, 1.0e-12)
        for u in context.required_object_indices:
            fairness_required[u] = required_value
            fairness_margin[u] = q_rel[u] - required_value
            fairness_shortfall[u] = max(required_value - q_rel[u], 0.0)
            fairness_normalized_shortfall[u] = (
                fairness_shortfall[u] / normalizer
            )
        required_margins = np.asarray(
            [fairness_margin[u] for u in context.required_object_indices],
            dtype=float,
        )
        required_shortfalls = np.asarray(
            [
                fairness_normalized_shortfall[u]
                for u in context.required_object_indices
            ],
            dtype=float,
        )
        minimum_fairness_margin = float(np.min(required_margins))
        failed = np.flatnonzero(required_margins < 0.0)
        first_failed_fairness_object = (
            int(context.required_object_indices[int(failed[0])])
            if failed.size
            else None
        )
        fairness_deficit = min(
            float(np.max(required_shortfalls, initial=0.0)), 1.0
        )
        relative_fairness_satisfied_all = bool(not failed.size)
    else:
        minimum_fairness_margin = None
        first_failed_fairness_object = None
        fairness_deficit = None
        relative_fairness_satisfied_all = False

    abs_required = np.asarray(
        [q_abs[u] for u in context.required_object_indices], dtype=float
    )
    abs_valid = bool(
        context.fixed_reference_valid
        and abs_required.size
        and np.all(np.isfinite(abs_required))
    )
    abs_min = float(np.min(abs_required)) if abs_valid else None
    abs_mean = float(np.mean(abs_required)) if abs_valid else None
    abs_capped_required = (
        np.minimum(abs_required, context.absolute_secondary_cap)
        if abs_valid
        else np.asarray([], dtype=float)
    )
    abs_capped = np.full(illumination.shape, np.nan, dtype=float)
    for index, u in enumerate(context.required_object_indices):
        if index < abs_capped_required.size:
            abs_capped[u] = abs_capped_required[index]
    abs_capped_mean = (
        float(np.mean(abs_capped_required)) if abs_valid else None
    )
    if context.absolute_floor_active and abs_valid:
        floor_slack_required = np.maximum(
            float(context.absolute_floor) - abs_required, 0.0
        )
        floor_slack = np.full(illumination.shape, np.nan, dtype=float)
        for index, u in enumerate(context.required_object_indices):
            floor_slack[u] = floor_slack_required[index]
        floor_satisfied = [
            bool(value <= context.absolute_floor_lock_tolerance)
            for value in floor_slack_required
        ]
        floor_total = float(np.sum(floor_slack_required))
    else:
        floor_slack = np.full(illumination.shape, np.nan, dtype=float)
        floor_satisfied = None
        floor_total = 0.0 if not context.absolute_floor_active else None

    normalized_utility = (
        context.min_weight * minimum + context.mean_weight * mean
        if normalized_valid
        else None
    )
    absolute_utility = (
        context.min_weight * abs_min
        + context.mean_weight * abs_capped_mean
        - context.absolute_floor_penalty_weight * float(floor_total)
        if abs_valid
        and abs_capped_mean is not None
        and floor_total is not None
        else None
    )
    selected_utility = weighted_sum
    if context.mode == NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION:
        selected_utility = normalized_utility
    elif context.uses_fixed_reference:
        selected_utility = absolute_utility
    base_sensing_utility = selected_utility
    fairness_penalty = (
        context.relative_fairness_penalty_weight * fairness_deficit
        if context.uses_fixed_reference and fairness_deficit is not None
        else 0.0
        if not context.uses_fixed_reference
        else None
    )
    penalized_sensing_utility = (
        float(base_sensing_utility) - float(fairness_penalty)
        if base_sensing_utility is not None and fairness_penalty is not None
        else None
    )
    if context.uses_fixed_reference:
        selected_utility = penalized_sensing_utility
    worst = (
        int(
            context.required_object_indices[int(np.argmin(required_values))]
        )
        if normalized_valid
        else None
    )
    return {
        "sensing_illumination_by_object": illumination.tolist(),
        "sensing_normalized_by_object": [
            _finite_or_none(value) for value in selected_quality
        ],
        "sensing_normalized_min": minimum,
        "sensing_normalized_mean": mean,
        "sensing_utility": (
            None if selected_utility is None else float(selected_utility)
        ),
        "sensing_normalized_min_mean_utility": (
            None if normalized_utility is None else float(normalized_utility)
        ),
        "q_abs_by_object": [_finite_or_none(value) for value in q_abs],
        "q_abs_min": abs_min,
        "q_abs_mean": abs_mean,
        "q_abs_capped_by_object": [
            _finite_or_none(value) for value in abs_capped
        ],
        "q_abs_capped_mean": abs_capped_mean,
        "q_abs_secondary_cap": context.absolute_secondary_cap,
        "q_rel_by_object": [_finite_or_none(value) for value in q_rel],
        "q_rel_mean": rel_mean,
        "relative_fairness_target": context.relative_fairness_ratio,
        "relative_fairness_required_by_object": [
            _finite_or_none(value) for value in fairness_required
        ],
        "relative_fairness_margin_by_object": [
            _finite_or_none(value) for value in fairness_margin
        ],
        "minimum_relative_fairness_margin": minimum_fairness_margin,
        "first_failed_relative_fairness_object": (
            first_failed_fairness_object
        ),
        "relative_fairness_satisfied": relative_fairness_satisfied_all,
        "relative_fairness_ratio": relative_fairness_ratio,
        "relative_fairness_satisfied_by_object": relative_fairness_satisfied,
        "fairness_deficit": fairness_deficit,
        "lambda_fair": context.relative_fairness_penalty_weight,
        "fairness_penalty": fairness_penalty,
        "base_sensing_utility_before_fairness_penalty": (
            None
            if base_sensing_utility is None
            else float(base_sensing_utility)
        ),
        "penalized_sensing_utility_after_fairness_penalty": (
            penalized_sensing_utility
        ),
        "relative_fairness_is_fatal": False,
        "relative_fairness_diagnostics_finite": rel_valid,
        "absolute_floor_slack_by_object": [
            _finite_or_none(value) for value in floor_slack
        ],
        "absolute_floor_total_slack": floor_total,
        "absolute_floor_satisfied_by_object": floor_satisfied,
        "sensing_absolute_min_mean_floor_utility": absolute_utility,
        "weighted_sum_illumination": weighted_sum,
        "weighted_sum_illumination_semantics": "sum_only_baseline",
        "worst_sensing_object": worst,
        "sensing_metric_valid": bool(selected_utility is not None),
    }


def _quality_by_reference(
    illumination: np.ndarray,
    reference: np.ndarray,
    required: tuple[int, ...],
    epsilon: float,
) -> np.ndarray:
    quality = np.full(illumination.shape, np.nan, dtype=float)
    for u in required:
        denominator = float(reference[u])
        if np.isfinite(denominator) and denominator > epsilon:
            quality[u] = float(illumination[u]) / (denominator + epsilon)
    return quality


def _fixed_reference_hash(
    *,
    geometry: str,
    analog_mode: str,
    state_hash: str,
    analog: np.ndarray,
    sensing: np.ndarray,
    efficiency: np.ndarray,
    reference_by_object: np.ndarray,
    schedule_hash: str,
) -> str:
    payload = {
        "schema": "fixed_sensing_reference_v1",
        "geometry": geometry,
        "analog_mode": analog_mode,
        "state_hash": state_hash,
        "analog_sha256": _array_hash(analog),
        "sensing_sha256": _array_hash(sensing),
        "efficiency_sha256": _array_hash(efficiency),
        "reference_by_object_sha256": _array_hash(reference_by_object),
        "schedule_hash": schedule_hash,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _hermitian(value: np.ndarray) -> np.ndarray:
    return 0.5 * (value + value.conjugate().T)


def _finite_or_none(value: Any) -> float | None:
    number = float(value)
    return number if np.isfinite(number) else None
