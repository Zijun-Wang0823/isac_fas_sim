from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
import traceback
from typing import Any

import cvxpy as cp
import numpy as np

from core.rate_domain import evaluate_rate_domain, evaluate_sinr_rate_domain
from core.solver_advisory import solve_problem_with_advisory_capture
from core.sensing_objective import (
    FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    FixedSensingReference,
    NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
    SensingObjectiveContext,
    build_sensing_objective_context,
    sensing_metrics_from_pair_illumination,
)
from core.types import FDFactorResult, ScheduleAction, SystemConfig
from solvers.fd_sdp import _gamma_matrix, _sensing_weights
from solvers.hbf_communication_preservation import (
    ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION,
    FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE,
    GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    HBFCommunicationPreservationConfig,
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION,
    SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    SCALED_SCALAR_PHASE1_SENSING_EPIGRAPH,
    stage2_numerical_schema_for_config,
)
from solvers.stage2_scaled_identity import (
    ScaledIdentityStage2Problem,
    V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
    V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
    V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
    stage2_numerical_contract_metadata,
)


STAGE1_CERTIFIED_NUMERICAL_ZERO_STATUS = (
    "certified_numerical_zero_slack_from_m3"
)
HISTORICAL_STAGE1_CERTIFIED_ZERO_STATUS = "certified_zero_slack_from_m3"
SUCCESSFUL_STAGE1_STATUSES = frozenset(
    {
        STAGE1_CERTIFIED_NUMERICAL_ZERO_STATUS,
        HISTORICAL_STAGE1_CERTIFIED_ZERO_STATUS,
        "optimal",
        "optimal_inaccurate_postchecked",
    }
)

# Exact-replay diagnostics may temporarily reconstruct a historical prefix.
# Production execution always leaves this as None.
STAGE2_NUMERICAL_PROFILE_OVERRIDE: str | None = None


def is_successful_stage1_status(status: Any) -> bool:
    """Accept canonical Stage-1 success and the persisted historical alias."""

    return str(status) in SUCCESSFUL_STAGE1_STATUSES


def _candidate_recovery_plan(
    preservation: HBFCommunicationPreservationConfig,
    *,
    fallback_available: bool,
) -> tuple[str, ...]:
    plan = ["primary"]
    if preservation.m4_primary_candidate_postcheck_retry:
        plan.append("cold_primary_candidate_retry")
    if (
        preservation.m4_postcheck_failed_candidate_use_fallback
        and fallback_available
    ):
        plan.append("fallback_after_candidate_postcheck_failure")
    return tuple(plan)


def _stage2_candidate_requires_recovery(candidate: dict[str, Any]) -> bool:
    """Return whether an evaluated candidate may enter an existing retry path."""

    return not bool(candidate.get("passed", False))


def _raw_candidate_hard_postcheck_failures(
    checks: dict[str, bool],
) -> tuple[dict[str, bool], list[str]]:
    hard_checks = {
        name: bool(valid)
        for name, valid in checks.items()
        if name != "relative_fairness"
    }
    return hard_checks, [
        name for name, valid in hard_checks.items() if not valid
    ]


def _solver_only_attempt_record(
    *,
    name: str,
    solver: str,
    warm_start: bool,
    status: str,
    runtime: float,
    exception: str,
    details: dict[str, Any],
) -> dict[str, Any]:
    return {
        "attempt_name": name,
        "solver": solver,
        "warm_start": bool(warm_start),
        "solver_status": status,
        "status": status,
        "runtime_s": float(runtime),
        "runtime": float(runtime),
        "iterations": details.get(
            "stage2_solver_iterations", details.get("num_iters")
        ),
        "objective_value": None,
        "objective": None,
        "candidate_checked": False,
        "candidate_passed_all_postchecks": False,
        "candidate_acceptance_status": "solver_failed_before_candidate",
        "candidate_failure_reason": "",
        "candidate_postchecks": {"transformed": None, "original": None},
        "tiny_psd_repair_attempted": False,
        "tiny_psd_projection_applied": False,
        "tiny_psd_projected_blocks": [],
        "psd_diagnostics_before_repair": [],
        "psd_diagnostics_after_repair": [],
        "psd_diagnostics_original_candidate": [],
        "first_psd_violation_before_repair": None,
        "tiny_psd_repair_full_transformed_postcheck_passed": False,
        "tiny_psd_repair_full_original_postcheck_passed": False,
        "failure_reason": exception or status,
        "solver_exception": exception,
    }


@dataclass
class FullCovarianceDigitalResult:
    digital_by_rb: np.ndarray
    reconstruction: np.ndarray
    column_slices: dict[str, slice]
    stream_map: list[dict[str, Any]]
    C_BB: np.ndarray
    S_BB: np.ndarray
    xi: np.ndarray
    objective_value: float
    status: str
    audit: dict[str, Any]


@dataclass(frozen=True)
class GramWhiteningTransform:
    whitening: np.ndarray
    power_metric: np.ndarray
    parameterization: str
    positive_eigenvectors: np.ndarray
    positive_eigenvalues: np.ndarray
    rank: int
    minimum_positive_eigenvalue: float
    maximum_eigenvalue: float
    positive_subspace_condition_number: float
    residual: float
    eigenvalue_threshold: float

    @property
    def basis(self) -> np.ndarray:
        return self.whitening


def deterministic_sensing_object_scales(
    coefficient_spectral_norm_by_object_rb: Any,
    fixed_reference_by_object: Any,
    current_reference_by_object: Any,
    power_budget: float,
    reference_epsilon: float,
) -> np.ndarray:
    """Scale object illumination without dividing matrices by tiny references."""

    coefficient_norms = np.asarray(
        coefficient_spectral_norm_by_object_rb, dtype=float
    )
    fixed = np.asarray(fixed_reference_by_object, dtype=float)
    current = np.asarray(current_reference_by_object, dtype=float)
    if coefficient_norms.ndim != 2:
        raise ValueError("coefficient norms must have shape [object, RB]")
    if fixed.shape != (coefficient_norms.shape[0],) or current.shape != fixed.shape:
        raise ValueError("sensing references must be per-object vectors")
    if not np.all(np.isfinite(coefficient_norms)) or np.any(coefficient_norms < 0.0):
        raise ValueError("coefficient norms must be finite and nonnegative")
    if not np.all(np.isfinite(fixed)) or not np.all(np.isfinite(current)):
        raise ValueError("sensing references must be finite")
    power = float(power_budget)
    epsilon = float(reference_epsilon)
    if not np.isfinite(power) or power <= 0.0:
        raise ValueError("power_budget must be finite and positive")
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("reference_epsilon must be finite and positive")
    coefficient_scale = power * np.max(coefficient_norms, axis=1, initial=0.0)
    scales = np.maximum.reduce(
        (coefficient_scale, fixed + epsilon, current + epsilon)
    )
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
        raise ValueError("derived sensing object scales must be finite and positive")
    return scales


def _build_scaled_sensing_epigraph(
    *,
    sensing_by_object: list[cp.Expression | float],
    coefficient_spectral_norm_by_object_rb: np.ndarray,
    sensing_context: SensingObjectiveContext,
    power_budget: float,
) -> dict[str, Any]:
    required = tuple(int(u) for u in sensing_context.required_object_indices)
    scales_all = deterministic_sensing_object_scales(
        coefficient_spectral_norm_by_object_rb,
        sensing_context.fixed_reference_by_object,
        sensing_context.current_reference_by_object,
        power_budget,
        sensing_context.reference_epsilon,
    )
    count = len(required)
    illumination = cp.Variable(count, nonneg=True, name="sensing_illumination_g")
    scaled_illumination = cp.Variable(
        count, nonneg=True, name="sensing_scaled_illumination_g_hat"
    )
    relative_quality = cp.Variable(
        count, nonneg=True, name="sensing_relative_quality_r"
    )
    tau = cp.Variable(nonneg=True, name="sensing_quality_minimum")
    capped = cp.Variable(
        count, nonneg=True, name="sensing_absolute_capped_secondary"
    )
    equality_constraints: list[cp.Constraint] = []
    absolute_constraints: list[cp.Constraint] = []
    q_abs_expressions: list[cp.Expression] = []
    for index, u in enumerate(required):
        scale = float(scales_all[u])
        fixed_reference = float(
            sensing_context.fixed_reference_by_object[u]
            + sensing_context.reference_epsilon
        )
        current_reference = float(
            sensing_context.current_reference_by_object[u]
            + sensing_context.reference_epsilon
        )
        equality_constraints.extend(
            (
                scaled_illumination[index] == sensing_by_object[u] / scale,
                illumination[index] == scale * scaled_illumination[index],
                relative_quality[index]
                == (scale / current_reference) * scaled_illumination[index],
            )
        )
        absolute_constraints.extend(
            (
                scaled_illumination[index]
                >= (fixed_reference / scale) * tau,
                scaled_illumination[index]
                >= (fixed_reference / scale) * capped[index],
                capped[index] <= sensing_context.absolute_secondary_cap,
            )
        )
        q_abs_expressions.append(
            (scale / fixed_reference) * scaled_illumination[index]
        )
    relative_mean = cp.sum(relative_quality) / count
    fairness_constraints = [
        relative_quality[index]
        >= sensing_context.relative_fairness_ratio * relative_mean
        for index in range(count)
    ]
    objective = (
        sensing_context.min_weight * tau
        + sensing_context.mean_weight * cp.sum(capped) / count
    )
    return {
        "required_objects": required,
        "object_scales": scales_all,
        "illumination": illumination,
        "scaled_illumination": scaled_illumination,
        "relative_quality": relative_quality,
        "tau": tau,
        "capped": capped,
        "q_abs_expressions": q_abs_expressions,
        "equality_constraints": equality_constraints,
        "absolute_constraints": absolute_constraints,
        "fairness_constraints": fairness_constraints,
        "full_constraints": [
            *equality_constraints,
            *absolute_constraints,
            *fairness_constraints,
        ],
        "objective": objective,
        "audit": {
            "m4_sensing_epigraph_mode": SCALED_SCALAR_PHASE1_SENSING_EPIGRAPH,
            "sensing_object_scale_by_object": scales_all,
            "sensing_coefficient_spectral_norm_by_object_rb": (
                coefficient_spectral_norm_by_object_rb
            ),
            "sensing_matrix_division_by_fixed_reference": False,
            "sensing_matrix_division_by_current_reference": False,
            "sensing_absolute_epigraph_scalar_scaled": True,
            "sensing_scaled_equality_count": 3 * count,
        },
    }


def solve_fixed_analog_full_covariance_sensing_first(
    analog_by_rb: np.ndarray,
    communication_channels: np.ndarray,
    sensing_channels: np.ndarray,
    schedule: ScheduleAction,
    config: SystemConfig,
    target_power: float,
    preservation: HBFCommunicationPreservationConfig,
    *,
    gamma_min: Any | None = None,
    sensing_weights: Any | None = None,
    fd_factors: FDFactorResult | None = None,
    m3_certificate_digital_by_rb: np.ndarray | None = None,
    m3_certificate_column_slices: dict[str, slice] | None = None,
    m3_certificate_analog_hash: str = "",
    rate_target_bps: Any | None = None,
    fd_upper_sensing_utility: float | None = None,
    fd_upper_comparable: bool = False,
    fd_upper_noncomparable_reason: str = "not_provided",
    fixed_sensing_reference: FixedSensingReference | None = None,
) -> FullCovarianceDigitalResult:
    """Optimize full digital covariances in a fixed frequency-dependent RF subspace."""

    if preservation.algorithm_mode != FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE:
        raise ValueError("full-covariance solver requires the explicit M4 mode")
    if preservation.lambda_compact_deviation != 0.0:
        raise NotImplementedError(
            "M5 compact-deviation regularization is not enabled in the M4 solver"
        )
    analog = np.asarray(analog_by_rb, dtype=complex)
    comm = np.asarray(communication_channels, dtype=complex)
    sensing = np.asarray(sensing_channels, dtype=complex)
    if comm.ndim != 3 or comm.shape[:2] != (config.num_users, config.num_rb):
        raise ValueError("communication_channels has the wrong shape")
    num_available_elements = int(comm.shape[2])
    expected_analog = (
        config.num_rb,
        num_available_elements,
        config.num_rf_chains,
    )
    if analog.shape != expected_analog:
        raise ValueError(
            f"F_RF_by_rb must have shape {expected_analog}, got {analog.shape}"
        )
    if sensing.shape != (
        config.num_objects,
        config.num_rb,
        num_available_elements,
    ):
        raise ValueError("sensing_channels has the wrong shape")
    schedule.validate(config)
    power_budget = float(target_power)
    if not np.isfinite(power_budget) or power_budget < 0.0:
        raise ValueError("target_power must be finite and nonnegative")
    if power_budget > float(config.p_max) * (1.0 + config.hbf_power_match_tolerance):
        raise ValueError("target_power exceeds the physical transmit-power budget")

    gamma = _gamma_matrix(
        config.scientific_gamma_min if gamma_min is None else gamma_min, config
    )
    gamma_design = (
        gamma * (1.0 + preservation.full_covariance_gamma_guard_relative)
        + preservation.full_covariance_gamma_guard_absolute
    )
    weights = _sensing_weights(sensing_weights, config)
    rate_target = np.asarray(
        config.scientific_rate_min if rate_target_bps is None else rate_target_bps,
        dtype=float,
    )
    if rate_target.shape != (config.num_users,) or not np.all(np.isfinite(rate_target)):
        raise ValueError("rate_target_bps must be a finite per-user vector")
    effective_comm = np.einsum("bnr,kbn->kbr", analog.conjugate(), comm)
    effective_sensing = np.einsum("bnr,ubn->ubr", analog.conjugate(), sensing)
    gram = np.einsum("bnr,bns->brs", analog.conjugate(), analog)
    analog_audit = _analog_audit(analog, gram)
    analog_audit["num_available_elements"] = num_available_elements
    analog_audit.update(
        _scale_diagnostics(
            effective_comm,
            effective_sensing,
            gram,
            schedule,
            weights,
        )
    )
    sensing_context = build_sensing_objective_context(
        analog,
        sensing,
        schedule,
        weights,
        power_budget,
        config,
        fixed_reference=fixed_sensing_reference,
    )
    analog_audit.update(sensing_context.audit())
    if (
        config.sensing_objective_mode
        in {
            NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
            FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
        }
        and not sensing_context.valid
    ):
        return _failed_result(
            config,
            status="fixed_analog_full_covariance_invalid_sensing_reference",
            audit={
                **analog_audit,
                "failure_reason": sensing_context.status,
            },
        )
    if not analog_audit["finite"]:
        return _failed_result(
            config,
            status="fixed_analog_full_covariance_solver_failed",
            audit={
                **analog_audit,
                "failure_reason": "nonfinite_fixed_analog_network",
            },
        )
    certificate = _build_m3_certificate(
        digital_by_rb=m3_certificate_digital_by_rb,
        column_slices=m3_certificate_column_slices,
        analog_by_rb=analog,
        gram_by_rb=gram,
        effective_comm=effective_comm,
        effective_sensing=effective_sensing,
        schedule=schedule,
        config=config,
        gamma=gamma,
        weights=weights,
        sensing_context=sensing_context,
        power_budget=power_budget,
        m3_analog_hash=str(m3_certificate_analog_hash),
        m4_analog_hash=str(analog_audit["fixed_analog_tensor_sha256"]),
        physical_scale_floor=(
            preservation.full_covariance_physical_slack_scale_floor
        ),
        normalized_tolerance=(
            preservation.full_covariance_post_constraint_normalized_tolerance
        ),
    )
    pair_scale_w = np.asarray(certificate["pair_scale_w"], dtype=float)
    gamma_constraint_scale_w = np.maximum.reduce(
        [
            np.abs(np.asarray(certificate["audit"]["rhs_m3_w"], dtype=float)),
            gamma_design
            * np.asarray(config.noise_power_comm, dtype=float)[:, None],
            np.full_like(pair_scale_w, preservation.full_covariance_physical_slack_scale_floor),
        ]
    )
    m3_design_metrics = evaluate_full_covariance_performance(
        certificate["C_BB"],
        certificate["S_BB"],
        effective_comm,
        effective_sensing,
        schedule,
        config,
        gamma_design,
        weights,
        sensing_context=sensing_context,
    )
    m3_design_normalized_slack = np.maximum(
        -np.asarray(m3_design_metrics["constraint_margin_w"], dtype=float)
        / pair_scale_w,
        0.0,
    )
    stage1_certificate_audit = _m3_stage1_zero_slack_certificate(
        certificate=certificate,
        m3_design_metrics=m3_design_metrics,
        gram_by_rb=gram,
        schedule=schedule,
        config=config,
        power_budget=power_budget,
        zero_slack_tolerance=(
            preservation.full_covariance_stage1_certificate_zero_slack_tolerance
        ),
        total_zero_slack_tolerance=(
            preservation.full_covariance_stage1_certificate_total_zero_slack_tolerance
        ),
        negative_eigenvalue_absolute_tolerance=(
            preservation.full_covariance_negative_eigenvalue_absolute_tolerance
        ),
        negative_eigenvalue_relative_tolerance=(
            preservation.full_covariance_negative_eigenvalue_relative_tolerance
        ),
    )
    communication_variable_scale_w, sensing_variable_scale_w, variable_scale_audit = (
        _covariance_variable_scales(
            certificate=certificate,
            effective_comm=effective_comm,
            gram_by_rb=gram,
            schedule=schedule,
            config=config,
            gamma_constraint_scale_w=gamma_constraint_scale_w,
            power_budget=power_budget,
            scale_floor=preservation.full_covariance_variable_scale_floor_w,
        )
    )

    C_vars: list[dict[int, cp.Variable]] = []
    S_vars: list[cp.Variable] = []
    zeta = cp.Variable((config.num_users, config.num_rb), nonneg=True)
    constraints: list[cp.Constraint] = []
    power_terms: list[cp.Expression] = []
    sensing_terms_by_object: list[list[cp.Expression]] = [
        [] for _ in range(config.num_objects)
    ]
    normalized_design_margin_by_pair: dict[tuple[int, int], cp.Expression] = {}
    hard_design_margin_by_pair: dict[tuple[int, int], cp.Expression] = {}
    r_count = config.num_rf_chains

    for b in range(config.num_rb):
        S_b = cp.Variable((r_count, r_count), hermitian=True)
        S_vars.append(S_b)
        constraints.append(S_b >> 0)
        S_physical = sensing_variable_scale_w[b] * S_b
        C_by_user: dict[int, cp.Variable] = {}
        C_physical_by_user: dict[int, cp.Expression] = {}
        R_BB_b: cp.Expression = S_physical
        for k in np.flatnonzero(schedule.M_c[b]):
            C_kb = cp.Variable((r_count, r_count), hermitian=True)
            C_by_user[int(k)] = C_kb
            constraints.append(C_kb >> 0)
            C_physical = communication_variable_scale_w[int(k), b] * C_kb
            C_physical_by_user[int(k)] = C_physical
            R_BB_b = R_BB_b + C_physical
        C_vars.append(C_by_user)
        power_terms.append(cp.real(cp.trace(gram[b] @ R_BB_b)))

        for k in range(config.num_users):
            if not schedule.M_c[b, k]:
                constraints.append(zeta[k, b] == 0.0)
                continue
            h_eff = effective_comm[k, b]
            H_eff = np.outer(h_eff, h_eff.conjugate())
            desired = cp.real(cp.trace(H_eff @ C_physical_by_user[k]))
            inter_terms = [
                cp.real(cp.trace(H_eff @ C_other))
                for other, C_other in C_physical_by_user.items()
                if other != k
            ]
            communication_interference = sum(inter_terms) if inter_terms else 0.0
            sensing_interference = cp.real(cp.trace(H_eff @ S_physical))
            gamma_rhs = gamma_design[k, b] * (
                communication_interference
                + sensing_interference
                + float(config.noise_power_comm[k])
            )
            physical_design_margin = desired - gamma_rhs
            normalized_design_margin = physical_design_margin / pair_scale_w[k, b]
            normalized_design_margin_by_pair[(int(k), b)] = (
                normalized_design_margin
            )
            hard_design_margin_by_pair[(int(k), b)] = (
                physical_design_margin / gamma_constraint_scale_w[k, b]
            )
            constraints.append(normalized_design_margin + zeta[k, b] >= 0.0)

        for u in np.flatnonzero(schedule.M_s[b]):
            a_eff = effective_sensing[int(u), b]
            A_eff = np.outer(a_eff, a_eff.conjugate())
            sensing_terms_by_object[int(u)].append(
                weights[int(u), b] * cp.real(cp.trace(A_eff @ R_BB_b))
            )

    constraints.append(sum(power_terms) <= power_budget)
    warm_start_values_accepted = False
    if certificate["available"]:
        try:
            for b in range(config.num_rb):
                S_vars[b].value = (
                    certificate["S_BB"][b] / sensing_variable_scale_w[b]
                )
                for k, variable in C_vars[b].items():
                    variable.value = (
                        certificate["C_BB"][k, b]
                        / communication_variable_scale_w[k, b]
                    )
            zeta.value = m3_design_normalized_slack
            warm_start_values_accepted = True
        except (TypeError, ValueError):
            warm_start_values_accepted = False
    sensing_by_object: list[cp.Expression | float] = [
        sum(terms) if terms else 0.0 for terms in sensing_terms_by_object
    ]
    weighted_sum_sensing_objective = sum(sensing_by_object)
    scheduled_pair_count = int(np.count_nonzero(schedule.M_c))
    solver_options = _solver_options(preservation)
    stage1_problem = cp.Problem(cp.Minimize(cp.sum(zeta)), constraints)
    stage1_common_audit = {
        **certificate["audit"],
        **stage1_certificate_audit,
        **variable_scale_audit,
        "solver_options": solver_options,
        "pair_scale_w": pair_scale_w,
        "stage2_gamma_constraint_scale_w": gamma_constraint_scale_w,
        **_named_scheduled_scale_statistics(
            gamma_constraint_scale_w, schedule, "stage2_gamma_constraint_scale"
        ),
        "warm_start_values_accepted": warm_start_values_accepted,
        "known_feasible_point_available": bool(certificate["valid"]),
        "m3_design_warm_start_normalized_slack": m3_design_normalized_slack,
        "m3_design_warm_start_max_normalized_slack": float(
            np.max(m3_design_normalized_slack.T[schedule.M_c], initial=0.0)
        ),
    }
    if stage1_certificate_audit["stage1_certificate_bypass"]:
        stage1_status = STAGE1_CERTIFIED_NUMERICAL_ZERO_STATUS
        zeta.value = np.zeros((config.num_users, config.num_rb), dtype=float)
        stage1_audit = {
            **stage1_common_audit,
            "stage1_solver_status": stage1_status,
            "stage1_status": stage1_status,
            "stage1_final_status": stage1_status,
            "stage1_selected_solver": "none",
            "primary_stage1_solver": "none",
            "primary_stage1_status": "not_run_certificate_bypass",
            "primary_stage1_exception_type": None,
            "primary_stage1_exception_message": None,
            "primary_stage1_traceback": None,
            "primary_stage1_solver_options": {},
            "primary_stage1_solve_time": 0.0,
            "primary_stage1_num_iters": None,
            "primary_stage1_solver_stats": None,
            "primary_stage1_extra_stats": None,
            "stage1_fallback_solver": str(
                preservation.full_covariance_fallback_solver
            ),
            "stage1_fallback_used": False,
            "stage1_fallback_status": "not_used",
            "stage1_fallback_exception_type": None,
            "stage1_fallback_exception_message": None,
            "stage1_fallback_traceback": None,
            "stage1_fallback_solver_options": {},
            "stage1_fallback_solve_time": 0.0,
            "stage1_fallback_num_iters": None,
            "stage1_fallback_solver_stats": None,
            "stage1_fallback_extra_stats": None,
            "stage1_primary_postcheck": None,
            "stage1_fallback_postcheck": None,
            "stage1_objective": 0.0,
            "stage1_objective_value": 0.0,
            "stage1_solve_time_seconds": 0.0,
            "stage1_solver_reported_solve_time_seconds": None,
            "stage1_solver_iterations": None,
        }
    else:
        primary_stage1_solver = str(preservation.repair_solver)
        stage1_fallback_solver = str(
            preservation.full_covariance_fallback_solver
        )
        primary_stage1_options = dict(solver_options)
        fallback_options: dict[str, Any] = {}
        primary_attempt: dict[str, Any] = {}
        fallback_attempt = {
            "stage1_fallback_solver": stage1_fallback_solver,
            "stage1_fallback_status": "not_used",
            "stage1_fallback_exception_type": None,
            "stage1_fallback_exception_message": None,
            "stage1_fallback_traceback": None,
            "stage1_fallback_solver_options": {},
            "stage1_fallback_solve_time": 0.0,
            "stage1_fallback_num_iters": None,
            "stage1_fallback_solver_stats": None,
            "stage1_fallback_extra_stats": None,
        }
        primary_postcheck: dict[str, Any] | None = None
        fallback_postcheck: dict[str, Any] | None = None
        stage1_selected_solver = primary_stage1_solver
        stage1_selected_solve_time = 0.0
        stage1_raw_status = "not_run"
        stage1_status = "not_run"
        stage1_failure_reason = ""
        stage1_solution_accepted = False
        stage1_fallback_used = False
        stage1_started_at = time.perf_counter()
        try:
            if primary_stage1_solver not in cp.installed_solvers():
                raise RuntimeError(
                    f"solver {primary_stage1_solver!r} is not installed"
                )
            solve_problem_with_advisory_capture(
                stage1_problem,
                solver=primary_stage1_solver,
                warm_start=bool(
                    certificate["valid"] and warm_start_values_accepted
                ),
                phase="m4_stage1",
                attempt_identifier="primary_stage1",
                solve_kwargs=primary_stage1_options,
            )
        except BaseException as exc:
            _reraise_control_flow_exception(exc)
            stage1_selected_solve_time = time.perf_counter() - stage1_started_at
            stage1_raw_status = "exception"
            stage1_failure_reason = f"{type(exc).__name__}: {exc}"
            primary_attempt = _stage1_attempt_audit(
                stage1_problem,
                field_prefix="primary_stage1",
                solver=primary_stage1_solver,
                status=stage1_raw_status,
                solver_options=primary_stage1_options,
                solve_time=stage1_selected_solve_time,
                exc=exc,
            )
        else:
            stage1_selected_solve_time = time.perf_counter() - stage1_started_at
            stage1_raw_status = str(stage1_problem.status).strip().lower()
            primary_attempt = _stage1_attempt_audit(
                stage1_problem,
                field_prefix="primary_stage1",
                solver=primary_stage1_solver,
                status=stage1_raw_status,
                solver_options=primary_stage1_options,
                solve_time=stage1_selected_solve_time,
            )
            if stage1_raw_status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                primary_postcheck = _stage1_solution_postcheck(
                    problem=stage1_problem,
                    C_vars=C_vars,
                    S_vars=S_vars,
                    zeta=zeta,
                    communication_variable_scale_w=(
                        communication_variable_scale_w
                    ),
                    sensing_variable_scale_w=sensing_variable_scale_w,
                    effective_comm=effective_comm,
                    effective_sensing=effective_sensing,
                    gram_by_rb=gram,
                    schedule=schedule,
                    config=config,
                    gamma_design=gamma_design,
                    sensing_weights=weights,
                    sensing_context=sensing_context,
                    pair_scale_w=pair_scale_w,
                    power_budget=power_budget,
                    preservation=preservation,
                )
                stage1_solution_accepted = bool(
                    primary_postcheck["stage1_postcheck_valid"]
                )
                if stage1_solution_accepted:
                    stage1_status = (
                        "optimal"
                        if stage1_raw_status == cp.OPTIMAL
                        else "optimal_inaccurate_postchecked"
                    )
                else:
                    stage1_failure_reason = (
                        "primary_stage1_postcheck_failed:"
                        + str(primary_postcheck["stage1_postcheck_failure_reason"])
                    )
            else:
                stage1_failure_reason = (
                    f"primary_stage1_unusable_status:{stage1_raw_status}"
                )

        fallback_allowed = bool(
            not stage1_solution_accepted
            and preservation.full_covariance_fallback_on_numerical_error
            and stage1_fallback_solver
            and stage1_fallback_solver != primary_stage1_solver
            and stage1_fallback_solver in cp.installed_solvers()
        )
        if fallback_allowed:
            stage1_fallback_used = True
            stage1_selected_solver = stage1_fallback_solver
            fallback_options = _solver_options(
                preservation, stage1_fallback_solver
            )
            fallback_started_at = time.perf_counter()
            try:
                solve_problem_with_advisory_capture(
                    stage1_problem,
                    solver=stage1_fallback_solver,
                    warm_start=bool(
                        certificate["valid"] and warm_start_values_accepted
                    ),
                    phase="m4_stage1",
                    attempt_identifier="fallback_stage1",
                    solve_kwargs=fallback_options,
                )
            except BaseException as fallback_exc:
                _reraise_control_flow_exception(fallback_exc)
                stage1_selected_solve_time = (
                    time.perf_counter() - fallback_started_at
                )
                stage1_raw_status = "exception"
                stage1_failure_reason = (
                    f"stage1_fallback_{type(fallback_exc).__name__}: "
                    f"{fallback_exc}"
                )
                fallback_attempt = _stage1_attempt_audit(
                    stage1_problem,
                    field_prefix="stage1_fallback",
                    solver=stage1_fallback_solver,
                    status=stage1_raw_status,
                    solver_options=fallback_options,
                    solve_time=stage1_selected_solve_time,
                    exc=fallback_exc,
                )
            else:
                stage1_selected_solve_time = (
                    time.perf_counter() - fallback_started_at
                )
                stage1_raw_status = str(stage1_problem.status).strip().lower()
                fallback_attempt = _stage1_attempt_audit(
                    stage1_problem,
                    field_prefix="stage1_fallback",
                    solver=stage1_fallback_solver,
                    status=stage1_raw_status,
                    solver_options=fallback_options,
                    solve_time=stage1_selected_solve_time,
                )
                if stage1_raw_status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                    fallback_postcheck = _stage1_solution_postcheck(
                        problem=stage1_problem,
                        C_vars=C_vars,
                        S_vars=S_vars,
                        zeta=zeta,
                        communication_variable_scale_w=(
                            communication_variable_scale_w
                        ),
                        sensing_variable_scale_w=sensing_variable_scale_w,
                        effective_comm=effective_comm,
                        effective_sensing=effective_sensing,
                        gram_by_rb=gram,
                        schedule=schedule,
                        config=config,
                        gamma_design=gamma_design,
                        sensing_weights=weights,
                        sensing_context=sensing_context,
                        pair_scale_w=pair_scale_w,
                        power_budget=power_budget,
                        preservation=preservation,
                    )
                    stage1_solution_accepted = bool(
                        fallback_postcheck["stage1_postcheck_valid"]
                    )
                    if stage1_solution_accepted:
                        stage1_status = (
                            "optimal"
                            if stage1_raw_status == cp.OPTIMAL
                            else "optimal_inaccurate_postchecked"
                        )
                    else:
                        stage1_failure_reason = (
                            "stage1_fallback_postcheck_failed:"
                            + str(
                                fallback_postcheck[
                                    "stage1_postcheck_failure_reason"
                                ]
                            )
                        )
                else:
                    stage1_failure_reason = (
                        f"stage1_fallback_unusable_status:{stage1_raw_status}"
                    )

        selected_attempt = (
            fallback_attempt if stage1_fallback_used else primary_attempt
        )
        selected_stats = selected_attempt.get(
            (
                "stage1_fallback_solver_stats"
                if stage1_fallback_used
                else "primary_stage1_solver_stats"
            )
        )
        selected_postcheck = (
            fallback_postcheck if stage1_fallback_used else primary_postcheck
        )
        if not stage1_solution_accepted:
            stage1_status = "failed"
        stage1_audit = {
            **stage1_common_audit,
            **primary_attempt,
            **fallback_attempt,
            "stage1_status": stage1_status,
            "stage1_final_status": stage1_status,
            "stage1_solver_status": stage1_status,
            "stage1_selected_solver": stage1_selected_solver,
            "stage1_fallback_used": stage1_fallback_used,
            "stage1_fallback_allowed": fallback_allowed,
            "stage1_primary_postcheck": primary_postcheck,
            "stage1_fallback_postcheck": fallback_postcheck,
            "stage1_selected_postcheck": selected_postcheck,
            "stage1_objective": (
                np.nan
                if stage1_problem.value is None
                else float(stage1_problem.value)
            ),
            "stage1_objective_value": (
                np.nan
                if stage1_problem.value is None
                else float(stage1_problem.value)
            ),
            "stage1_solve_time_seconds": float(stage1_selected_solve_time),
            "stage1_solver_reported_solve_time_seconds": (
                None if selected_stats is None else selected_stats.get("solve_time")
            ),
            "stage1_solver_iterations": (
                None if selected_stats is None else selected_stats.get("num_iters")
            ),
        }
        if not stage1_solution_accepted:
            return _failed_result(
                config,
                status=(
                    "fixed_analog_full_covariance_numerical_failure"
                    if certificate["valid"]
                    else "fixed_analog_full_covariance_solver_failed"
                ),
                audit={
                    **analog_audit,
                    **stage1_audit,
                    "failure_reason": stage1_failure_reason,
                    "stage2_solver_status": "not_run",
                    "selected_stage2_solver": "not_run",
                    "fallback_used": False,
                },
            )
    stage1_zeta = np.maximum(np.asarray(zeta.value, dtype=float), 0.0)
    stage1_xi_w = pair_scale_w * stage1_zeta
    scheduled_stage1_zeta = stage1_zeta.T[schedule.M_c]
    scheduled_stage1_xi_w = stage1_xi_w.T[schedule.M_c]
    minimum_total_normalized_slack = float(np.sum(scheduled_stage1_zeta))
    minimum_total_physical_slack_w = float(np.sum(scheduled_stage1_xi_w))
    maximum_normalized_slack = float(
        np.max(scheduled_stage1_zeta, initial=0.0)
    )
    maximum_physical_slack_w = float(
        np.max(scheduled_stage1_xi_w, initial=0.0)
    )
    stage1_audit.update(
        {
            "minimum_total_normalized_slack": minimum_total_normalized_slack,
            "minimum_total_physical_slack_w": minimum_total_physical_slack_w,
            "maximum_normalized_slack": maximum_normalized_slack,
            "maximum_physical_slack_w": maximum_physical_slack_w,
            "normalized_slack_acceptance_tolerance": (
                preservation.full_covariance_normalized_slack_acceptance_tolerance
            ),
        }
    )
    if (
        maximum_normalized_slack
        > preservation.full_covariance_normalized_slack_acceptance_tolerance
    ):
        return _failed_result(
            config,
            status=(
                "fixed_analog_full_covariance_numerical_failure"
                if certificate["valid"]
                else "fixed_analog_full_covariance_infeasible"
            ),
            audit={
                **analog_audit,
                **stage1_audit,
                "failure_reason": "minimum_pair_slack_exceeds_acceptance_tolerance",
                "fallback_used": False,
            },
            xi=stage1_xi_w,
        )

    total_lock_tolerance = (
        preservation.full_covariance_total_slack_lock_tolerance
    )
    pairwise_lock_tolerance = (
        preservation.full_covariance_pairwise_slack_lock_tolerance
    )
    pairwise_acceptance_floor = (
        preservation.full_covariance_pairwise_acceptance_floor
    )
    total_slack_lock = minimum_total_normalized_slack + total_lock_tolerance
    requested_stage2_parameterization = preservation.m4_stage2_parameterization
    stage2_numerical_schema = stage2_numerical_schema_for_config(preservation)
    scaled_identity_stage2 = stage2_numerical_schema in {
        V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
        V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
        V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
        V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
    }
    v11_actual_hbf_authority = (
        preservation.m4_covariance_realization_mode
        == ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION
    )
    rate_constraint_coverage = _stage2_rate_constraint_coverage(
        schedule=schedule,
        gamma_design=gamma_design,
        rate_target_bps=rate_target,
        config=config,
    )
    zero_slack_elimination_conditions = {
        "stage1_is_certified_numerical_zero_slack_from_m3": bool(
            stage1_status == STAGE1_CERTIFIED_NUMERICAL_ZERO_STATUS
        ),
        "stage1_maximum_slack_within_elimination_tolerance": bool(
            maximum_normalized_slack
            <= preservation.m4_zero_slack_elimination_tolerance
        ),
        "all_communication_constraints_explicitly_represented": bool(
            rate_constraint_coverage[
                "all_active_user_rate_constraints_represented"
            ]
        ),
    }
    stage2_zero_slack_elimination_used = bool(
        requested_stage2_parameterization
        in {
            GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        }
        and all(zero_slack_elimination_conditions.values())
    )
    stage2_parameterization_used = (
        requested_stage2_parameterization
        if stage2_zero_slack_elimination_used
        else LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION
    )
    stage2_parameterization_audit: dict[str, Any] = {
        "m4_stage2_parameterization_requested": requested_stage2_parameterization,
        "m4_stage2_parameterization_used": stage2_parameterization_used,
        "stage2_zero_slack_elimination_used": stage2_zero_slack_elimination_used,
        "stage2_zero_slack_elimination_tolerance": (
            preservation.m4_zero_slack_elimination_tolerance
        ),
        "stage1_maximum_slack_before_elimination": maximum_normalized_slack,
        "stage2_slack_variable_count": (
            0
            if stage2_zero_slack_elimination_used
            else int(config.num_users * config.num_rb)
        ),
        "stage2_zero_slack_elimination_conditions": (
            zero_slack_elimination_conditions
        ),
        "stage2_zero_slack_elimination_status": (
            "used"
            if stage2_zero_slack_elimination_used
            else "stage2_zero_slack_elimination_not_applicable"
        ),
        **rate_constraint_coverage,
        **(
            stage2_numerical_contract_metadata(stage2_numerical_schema)
            if scaled_identity_stage2
            else {}
        ),
    }
    whitened_stage2: dict[str, Any] | None = None
    gram_whitening_transforms: list[GramWhiteningTransform] = []
    if stage2_zero_slack_elimination_used:
        try:
            transform_factory = {
                GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION: (
                    _gram_whitening_transform
                ),
                GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION: (
                    _gram_orthonormal_transform
                ),
                IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION: (
                    _gram_identity_transform
                ),
                SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION: (
                    _gram_identity_transform
                ),
            }[requested_stage2_parameterization]
            gram_whitening_transforms = [
                transform_factory(
                    gram[b],
                    relative_eigenvalue_floor=(
                        preservation.m4_gram_eigenvalue_floor_relative
                    ),
                )
                for b in range(config.num_rb)
            ]
        except ValueError as exc:
            return _failed_result(
                config,
                status="stage2_gram_whitening_failed",
                audit={
                    **analog_audit,
                    **stage1_audit,
                    **stage2_parameterization_audit,
                    "failure_reason": str(exc),
                    "stage2_status": "stage2_gram_whitening_failed",
                },
            )
        gram_construction_audit = _gram_whitening_construction_audit(
            gram_whitening_transforms,
            residual_tolerance=(
                preservation.m4_gram_whitening_residual_tolerance
            ),
            condition_warning=preservation.m4_gram_condition_warning,
        )
        stage2_parameterization_audit.update(gram_construction_audit)
        if not gram_construction_audit["gram_whitening_valid_every_rb"]:
            return _failed_result(
                config,
                status="stage2_gram_whitening_failed",
                audit={
                    **analog_audit,
                    **stage1_audit,
                    **stage2_parameterization_audit,
                    "failure_reason": "gram_whitening_residual_exceeds_tolerance",
                    "stage2_status": "stage2_gram_whitening_failed",
                },
            )
        whitened_stage2 = _build_gram_whitened_stage2(
            transforms=gram_whitening_transforms,
            effective_comm=effective_comm,
            effective_sensing=effective_sensing,
            schedule=schedule,
            config=config,
            gamma_design=gamma_design,
            gamma_constraint_scale_w=gamma_constraint_scale_w,
            weights=weights,
            power_budget=power_budget,
            certificate=certificate,
        )
        locked_constraints = whitened_stage2["constraints"]
        sensing_by_object = whitened_stage2["sensing_by_object"]
        stage2_hard_design_gamma_constraints_enabled = True
        pairwise_locks_enabled = False
        stage2_parameterization_audit.update(
            whitened_stage2["construction_audit"]
        )
    else:
        locked_constraints = list(constraints)
        locked_constraints.append(cp.sum(zeta) <= total_slack_lock)
        stage2_hard_design_gamma_constraints_enabled = bool(certificate["valid"])
        if stage2_hard_design_gamma_constraints_enabled:
            locked_constraints.extend(
                margin >= 0.0 for margin in hard_design_margin_by_pair.values()
            )
        pairwise_locks_enabled = bool(
            preservation.full_covariance_use_pairwise_slack_locks
        )
    pairwise_slack_locks = np.full_like(stage1_zeta, np.inf)
    if pairwise_locks_enabled and not stage2_zero_slack_elimination_used:
        for b in range(config.num_rb):
            for k in np.flatnonzero(schedule.M_c[b]):
                pairwise_slack_locks[int(k), b] = max(
                    stage1_zeta[int(k), b] + pairwise_lock_tolerance,
                    pairwise_acceptance_floor,
                )
                locked_constraints.append(
                    zeta[int(k), b] <= pairwise_slack_locks[int(k), b]
                )
    weighted_sum_sensing_objective = sum(sensing_by_object)
    stage2_tau: cp.Variable | None = None
    stage2_capped_quality: cp.Variable | None = None
    normalized_object_expressions: list[cp.Expression] = []
    relative_object_expressions: list[cp.Expression] = []
    stage2_floor_slack: cp.Variable | None = None
    stage2_floor_constraints: list[cp.Constraint] = []
    stage2_floor_expressions: list[cp.Expression] = []
    relative_fairness_constraint_count = 0
    stage2_hard_constraints_before_sensing = list(locked_constraints)
    scaled_sensing_epigraph: dict[str, Any] | None = None
    if (
        sensing_context.uses_fixed_reference
        and preservation.m4_sensing_epigraph_mode
        == SCALED_SCALAR_PHASE1_SENSING_EPIGRAPH
    ):
        if whitened_stage2 is None:
            return _failed_result(
                config,
                status="scaled_sensing_epigraph_requires_gram_whitening",
                audit={
                    **analog_audit,
                    **stage1_audit,
                    **stage2_parameterization_audit,
                    "failure_reason": (
                        "scaled sensing epigraph requires Gram-whitened Stage 2"
                    ),
                },
            )
        scaled_sensing_epigraph = _build_scaled_sensing_epigraph(
            sensing_by_object=sensing_by_object,
            coefficient_spectral_norm_by_object_rb=whitened_stage2[
                "sensing_coefficient_spectral_norm_by_object_rb"
            ],
            sensing_context=sensing_context,
            power_budget=power_budget,
        )
        locked_constraints.extend(scaled_sensing_epigraph["full_constraints"])
        stage2_tau = scaled_sensing_epigraph["tau"]
        stage2_capped_quality = scaled_sensing_epigraph["capped"]
        normalized_object_expressions = list(
            scaled_sensing_epigraph["q_abs_expressions"]
        )
        relative_object_expressions = [
            scaled_sensing_epigraph["relative_quality"][index]
            for index in range(len(sensing_context.required_object_indices))
        ]
        relative_fairness_constraint_count = len(
            scaled_sensing_epigraph["fairness_constraints"]
        )
        sensing_objective = scaled_sensing_epigraph["objective"]
        if sensing_context.absolute_floor_active:
            stage2_floor_slack = cp.Variable(
                len(normalized_object_expressions),
                nonneg=True,
                name="sensing_absolute_floor_slack",
            )
            for index, expression in enumerate(normalized_object_expressions):
                floor_constraint = (
                    expression + stage2_floor_slack[index]
                    >= float(sensing_context.absolute_floor)
                )
                stage2_floor_constraints.append(floor_constraint)
                stage2_floor_expressions.append(expression)
                locked_constraints.append(floor_constraint)
    elif config.sensing_objective_mode in {
        NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
        FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    }:
        stage2_tau = cp.Variable(name="sensing_quality_minimum")
        for u in sensing_context.required_object_indices:
            normalized = sensing_by_object[u] / (
                sensing_context.reference_by_object[u]
                + sensing_context.reference_epsilon
            )
            normalized_object_expressions.append(normalized)
            locked_constraints.append(normalized >= stage2_tau)
        normalized_mean = cp.sum(cp.hstack(normalized_object_expressions)) / len(
            normalized_object_expressions
        )
        if sensing_context.uses_fixed_reference:
            stage2_capped_quality = cp.Variable(
                len(normalized_object_expressions),
                nonneg=True,
                name="sensing_absolute_capped_secondary",
            )
            for index, expression in enumerate(
                normalized_object_expressions
            ):
                locked_constraints.extend(
                    (
                        stage2_capped_quality[index] <= expression,
                        stage2_capped_quality[index]
                        <= sensing_context.absolute_secondary_cap,
                    )
                )
            capped_mean = cp.sum(stage2_capped_quality) / len(
                normalized_object_expressions
            )
            sensing_objective = (
                sensing_context.min_weight * stage2_tau
                + sensing_context.mean_weight * capped_mean
            )
            for u in sensing_context.required_object_indices:
                relative_object_expressions.append(
                    sensing_by_object[u]
                    / (
                        sensing_context.current_reference_by_object[u]
                        + sensing_context.reference_epsilon
                    )
                )
            relative_mean = cp.sum(
                cp.hstack(relative_object_expressions)
            ) / len(relative_object_expressions)
            for expression in relative_object_expressions:
                locked_constraints.append(
                    expression
                    >= sensing_context.relative_fairness_ratio * relative_mean
                )
                relative_fairness_constraint_count += 1
            if sensing_context.absolute_floor_active:
                stage2_floor_slack = cp.Variable(
                    len(normalized_object_expressions),
                    nonneg=True,
                    name="sensing_absolute_floor_slack",
                )
                for index, expression in enumerate(
                    normalized_object_expressions
                ):
                    floor_constraint = (
                        expression + stage2_floor_slack[index]
                        >= float(sensing_context.absolute_floor)
                    )
                    stage2_floor_constraints.append(floor_constraint)
                    stage2_floor_expressions.append(expression)
                    locked_constraints.append(floor_constraint)
        else:
            sensing_objective = (
                sensing_context.min_weight * stage2_tau
                + sensing_context.mean_weight * normalized_mean
            )
    else:
        sensing_objective = weighted_sum_sensing_objective
    sensing_stage2_formulation_audit = {
        **stage2_parameterization_audit,
        **(
            {}
            if scaled_sensing_epigraph is None
            else scaled_sensing_epigraph["audit"]
        ),
        "m4_sensing_epigraph_mode": preservation.m4_sensing_epigraph_mode,
        "sensing_stage2_scalar_epigraph_variable_count": int(
            stage2_tau is not None
        ),
        "sensing_stage2_object_constraint_count": len(
            normalized_object_expressions
        ),
        "sensing_stage2_capped_secondary_variable_count": int(
            0
            if stage2_capped_quality is None
            else stage2_capped_quality.size
        ),
        "sensing_stage2_absolute_secondary_cap": (
            sensing_context.absolute_secondary_cap
            if sensing_context.uses_fixed_reference
            else None
        ),
        "sensing_stage2_minimum_term_uncapped": bool(
            sensing_context.uses_fixed_reference
        ),
        "sensing_stage2_secondary_mean_capped": bool(
            sensing_context.uses_fixed_reference
        ),
        "sensing_stage2_psd_cone_dimensions_changed": False,
        "sensing_stage2_sdp_solve_count": 1,
        "sensing_relative_fairness_constraint_count": (
            relative_fairness_constraint_count
        ),
        "sensing_relative_fairness_constraints_affine": bool(
            not sensing_context.uses_fixed_reference
            or relative_fairness_constraint_count
            == len(sensing_context.required_object_indices)
        ),
        "sensing_absolute_floor_constraint_count": int(
            0 if stage2_floor_slack is None else stage2_floor_slack.size
        ),
        "weighted_sum_illumination_retained_as_baseline": True,
    }
    stage2a_audit: dict[str, Any] = {
        "stage2a_status": "not_run_floor_disabled",
        "stage2a_runtime": 0.0,
        "stage2a_solver": "not_run",
        "stage2a_fallback_used": False,
        "sensing_absolute_floor_slack_by_object": None,
        "sensing_absolute_floor_total_slack": 0.0,
    }
    if stage2_floor_slack is not None:
        stage2a_problem = cp.Problem(
            cp.Minimize(cp.sum(stage2_floor_slack)),
            list(locked_constraints),
        )
        stage2a_solver = str(preservation.repair_solver)
        stage2a_options = _solver_options(preservation, stage2a_solver)
        stage2a_started = time.perf_counter()
        stage2a_fallback_used = False
        try:
            solve_problem_with_advisory_capture(
                stage2a_problem,
                solver=stage2a_solver,
                warm_start=False,
                phase="stage2a",
                attempt_identifier="stage2a_primary",
                solve_kwargs=stage2a_options,
            )
        except BaseException as exc:
            _reraise_control_flow_exception(exc)
            stage2a_status = "exception"
        else:
            stage2a_status = str(stage2a_problem.status).strip().lower()
        if stage2a_status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            fallback = str(preservation.full_covariance_fallback_solver)
            if (
                preservation.full_covariance_fallback_on_numerical_error
                and fallback
                and fallback != stage2a_solver
                and fallback in cp.installed_solvers()
            ):
                stage2a_fallback_used = True
                stage2a_solver = fallback
                stage2a_options = _solver_options(preservation, fallback)
                try:
                    solve_problem_with_advisory_capture(
                        stage2a_problem,
                        solver=fallback,
                        warm_start=False,
                        phase="stage2a",
                        attempt_identifier="stage2a_fallback",
                        solve_kwargs=stage2a_options,
                    )
                except BaseException as exc:
                    _reraise_control_flow_exception(exc)
                    stage2a_status = "fallback_exception"
                else:
                    stage2a_status = str(stage2a_problem.status).strip().lower()
        stage2a_runtime = time.perf_counter() - stage2a_started
        if (
            stage2a_status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
            or stage2_floor_slack.value is None
            or stage2a_problem.value is None
        ):
            return _failed_result(
                config,
                status="stage2a_sensing_floor_feasibility_failed",
                audit={
                    **analog_audit,
                    **stage1_audit,
                    **sensing_stage2_formulation_audit,
                    "stage2a_status": stage2a_status,
                    "stage2a_runtime": float(stage2a_runtime),
                    "stage2a_solver": stage2a_solver,
                    "stage2a_fallback_used": stage2a_fallback_used,
                    "failure_reason": "sensing_floor_stage2a_unusable",
                },
            )
        stage2a_slack = np.maximum(
            np.asarray(stage2_floor_slack.value, dtype=float), 0.0
        )
        stage2a_optimum = max(float(stage2a_problem.value), 0.0)
        stage2a_certified_zero = bool(
            stage2a_optimum
            <= sensing_context.absolute_floor_lock_tolerance
        )
        if stage2a_certified_zero:
            locked_constraints = [
                constraint
                for constraint in locked_constraints
                if all(
                    constraint is not floor_constraint
                    for floor_constraint in stage2_floor_constraints
                )
            ]
            locked_constraints.extend(
                expression >= float(sensing_context.absolute_floor)
                for expression in stage2_floor_expressions
            )
        else:
            locked_constraints.append(
                cp.sum(stage2_floor_slack)
                <= stage2a_optimum
                + sensing_context.absolute_floor_lock_tolerance
            )
        stage2a_audit = {
            "stage2a_status": stage2a_status,
            "stage2a_runtime": float(stage2a_runtime),
            "stage2a_solver": stage2a_solver,
            "stage2a_fallback_used": stage2a_fallback_used,
            "sensing_absolute_floor_slack_by_object": stage2a_slack,
            "sensing_absolute_floor_total_slack": stage2a_optimum,
            "sensing_absolute_floor_lock_bound": (
                stage2a_optimum
                + sensing_context.absolute_floor_lock_tolerance
            ),
            "stage2a_certified_zero_floor_slack": stage2a_certified_zero,
            "stage2b_zero_slack_floor_reduced_to_hard_constraints": (
                stage2a_certified_zero
            ),
        }
        sensing_stage2_formulation_audit["sensing_stage2_sdp_solve_count"] = 2
    phase1_audit: dict[str, Any] = {
        "phase1_enabled": False,
        "phase1a_status": "not_run_historical_sensing_epigraph",
        "phase1b_status": "not_run_historical_sensing_epigraph",
        "phase1_attempts": [],
    }
    if scaled_sensing_epigraph is not None:
        if whitened_stage2 is None:
            raise AssertionError("scaled Phase I requires Gram-whitened variables")
        required_objects = tuple(
            int(u) for u in sensing_context.required_object_indices
        )
        count = len(required_objects)
        phase1_tolerance = float(preservation.m4_phase1_slack_tolerance)
        phase1_tau_target = float(
            sensing_context.absolute_floor
            if sensing_context.absolute_floor_active
            else 0.0
        )
        phase1_tau_target_source = (
            "configured_absolute_floor"
            if sensing_context.absolute_floor_active
            else "canonical_no_absolute_floor"
        )
        phase1_relative_slack = cp.Variable(
            count, nonneg=True, name="phase1a_relative_fairness_slack"
        )
        phase1_absolute_slack = cp.Variable(
            count, nonneg=True, name="phase1a_absolute_epigraph_slack"
        )
        phase1_relative = scaled_sensing_epigraph["relative_quality"]
        phase1_illumination = scaled_sensing_epigraph["illumination"]
        phase1_relative_mean = cp.sum(phase1_relative) / count
        phase1a_constraints = [
            *stage2_hard_constraints_before_sensing,
            *scaled_sensing_epigraph["equality_constraints"],
        ]
        for index, u in enumerate(required_objects):
            fixed_reference = float(
                sensing_context.fixed_reference_by_object[u]
                + sensing_context.reference_epsilon
            )
            object_scale = float(scaled_sensing_epigraph["object_scales"][u])
            phase1a_constraints.extend(
                (
                    scaled_sensing_epigraph["scaled_illumination"][index]
                    + (fixed_reference / object_scale)
                    * phase1_absolute_slack[index]
                    >= (fixed_reference / object_scale) * phase1_tau_target,
                    phase1_relative[index] + phase1_relative_slack[index]
                    >= sensing_context.relative_fairness_ratio
                    * phase1_relative_mean,
                )
            )
        phase1a_problem = cp.Problem(
            cp.Minimize(
                cp.sum(phase1_relative_slack)
                + cp.sum(phase1_absolute_slack)
            ),
            phase1a_constraints,
        )

        def evaluate_phase1a_candidate() -> dict[str, Any]:
            extracted = _extract_whitened_covariance_values(
                whitened_stage2=whitened_stage2,
                transforms=gram_whitening_transforms,
                config=config,
            )
            if not extracted["available"]:
                return {
                    "trustworthy": False,
                    "first_failed_invariant": extracted["failure_reason"],
                }
            try:
                relative_slack, relative_repaired = _phase1_nonnegative_values(
                    phase1_relative_slack.value,
                    tolerance=phase1_tolerance,
                    name="relative_fairness_slack_by_object",
                )
                absolute_slack, absolute_repaired = _phase1_nonnegative_values(
                    phase1_absolute_slack.value,
                    tolerance=phase1_tolerance,
                    name="absolute_min_epigraph_slack_by_object",
                )
            except (TypeError, ValueError) as exc:
                return {
                    "trustworthy": False,
                    "first_failed_invariant": str(exc),
                }
            transformed = _gram_whitened_candidate_audit(
                transforms=gram_whitening_transforms,
                C_X=extracted["C_X"],
                S_X=extracted["S_X"],
                C_BB=extracted["C_BB"],
                S_BB=extracted["S_BB"],
                gram_by_rb=gram,
                effective_comm=effective_comm,
                effective_sensing=effective_sensing,
                schedule=schedule,
                config=config,
                gamma=gamma,
                gamma_design=gamma_design,
                gamma_constraint_scale_w=gamma_constraint_scale_w,
                rate_target_bps=rate_target,
                weights=weights,
                power_budget=power_budget,
                preservation=preservation,
            )
            original = _original_candidate_pre_rate_checks(
                C_BB=extracted["C_BB"],
                S_BB=extracted["S_BB"],
                schedule=schedule,
                preservation=preservation,
            )
            hard_valid = bool(
                transformed["whitened_stage2_candidate_passed_all_postchecks"]
                and original["original_candidate_pre_rate_checks_passed"]
            )
            equality_residuals = []
            normalized_equality_residuals = []
            for index, u in enumerate(required_objects):
                physical_value = float(
                    np.real(sensing_by_object[u].value)
                )
                residual = abs(
                    float(phase1_illumination.value[index]) - physical_value
                )
                equality_residuals.append(residual)
                normalized_equality_residuals.append(
                    residual
                    / max(
                        float(scaled_sensing_epigraph["object_scales"][u]),
                        abs(physical_value),
                        sensing_context.reference_epsilon,
                    )
                )
            maximum_slack = float(
                max(
                    np.max(relative_slack, initial=0.0),
                    np.max(absolute_slack, initial=0.0),
                )
            )
            first_failure = ""
            if not hard_valid:
                first_failure = (
                    transformed["whitened_stage2_candidate_failure_reason"]
                    or "original_coordinate_pre_rate_checks"
                )
            elif max(normalized_equality_residuals, default=0.0) > (
                preservation.full_covariance_post_constraint_normalized_tolerance
            ):
                hard_valid = False
                first_failure = "illumination_equality_residual"
            elif maximum_slack > phase1_tolerance:
                first_failure = "material_sensing_phase1_slack"
            return {
                "trustworthy": hard_valid,
                "first_failed_invariant": first_failure,
                "relative_fairness_slack_by_object": relative_slack,
                "absolute_min_epigraph_slack_by_object": absolute_slack,
                "maximum_sensing_slack": maximum_slack,
                "zero_sensing_slack": maximum_slack <= phase1_tolerance,
                "tiny_negative_slack_repaired": bool(
                    relative_repaired or absolute_repaired
                ),
                "illumination_equality_residual_by_object": equality_residuals,
                "illumination_normalized_equality_residual_by_object": (
                    normalized_equality_residuals
                ),
                "maximum_illumination_equality_residual": max(
                    equality_residuals, default=0.0
                ),
                "maximum_illumination_normalized_equality_residual": max(
                    normalized_equality_residuals, default=0.0
                ),
                "hard_postchecks": transformed[
                    "whitened_stage2_candidate_postcheck_checks"
                ],
                "original_coordinate_pre_rate_checks": original[
                    "original_candidate_pre_rate_checks"
                ],
                "minimum_owned_block_eigenvalue": transformed[
                    "whitened_stage2_candidate_minimum_eigenvalue"
                ],
                "physical_power_w": transformed[
                    "whitened_stage2_candidate_total_power_w"
                ],
            }

        phase1a_candidate, phase1a_attempts = _solve_phase1_with_recovery(
            phase1a_problem,
            preservation,
            phase="phase1a",
            evaluate_candidate=evaluate_phase1a_candidate,
        )
        if phase1a_candidate is None:
            return _failed_result(
                config,
                status="phase1a_numerical_failure",
                audit={
                    **analog_audit,
                    **stage1_audit,
                    **sensing_stage2_formulation_audit,
                    "phase1_enabled": True,
                    "phase1a_status": "numerical_failure",
                    "phase1_attempts": phase1a_attempts,
                    "failure_reason": "phase1a_no_trustworthy_candidate",
                },
            )
        phase1a_anchor = _snapshot_problem_variables(phase1a_problem)
        if not phase1a_candidate["zero_sensing_slack"]:
            return _failed_result(
                config,
                status="phase1a_sensing_infeasible",
                audit={
                    **analog_audit,
                    **stage1_audit,
                    **sensing_stage2_formulation_audit,
                    "phase1_enabled": True,
                    "phase1a_status": "material_sensing_slack",
                    "phase1a_candidate": phase1a_candidate,
                    "phase1_attempts": phase1a_attempts,
                    "failure_reason": "phase1a_material_sensing_slack",
                },
            )

        phase1b_relative_slack = cp.Variable(
            count, nonneg=True, name="phase1b_relative_fairness_slack"
        )
        phase1b_absolute_slack = cp.Variable(
            count, nonneg=True, name="phase1b_absolute_epigraph_slack"
        )
        phase1b_communication_slack = cp.Variable(
            len(whitened_stage2["communication_margin_expressions"]),
            nonneg=True,
            name="phase1b_communication_margin_slack",
        )
        phase1b_power_slack = cp.Variable(
            nonneg=True, name="phase1b_power_slack"
        )
        active_users = np.flatnonzero(np.any(schedule.M_c, axis=0))
        phase1b_rate_slack = cp.Variable(
            len(active_users), nonneg=True, name="phase1b_rate_slack"
        )
        phase1b_max_violation = cp.Variable(
            nonneg=True, name="phase1b_max_normalized_violation"
        )
        guaranteed = evaluate_sinr_rate_domain(
            np.asarray(gamma_design, dtype=float).T,
            np.asarray(schedule.M_c, dtype=bool),
            float(config.rb_bandwidth),
        ).rate_per_user_bps
        rate_deficit = np.maximum(
            np.asarray(rate_target, dtype=float)[active_users]
            - guaranteed[active_users],
            0.0,
        ) / np.maximum(np.asarray(rate_target, dtype=float)[active_users], 1.0)
        phase1b_constraints = [
            *whitened_stage2["psd_constraints"],
            *scaled_sensing_epigraph["equality_constraints"],
            whitened_stage2["power_expression"]
            <= power_budget * (1.0 + phase1b_power_slack),
            phase1b_rate_slack >= rate_deficit,
        ]
        for index, margin in enumerate(
            whitened_stage2["communication_margin_expressions"].values()
        ):
            phase1b_constraints.append(
                margin + phase1b_communication_slack[index] >= 0.0
            )
        for index, u in enumerate(required_objects):
            fixed_reference = float(
                sensing_context.fixed_reference_by_object[u]
                + sensing_context.reference_epsilon
            )
            object_scale = float(scaled_sensing_epigraph["object_scales"][u])
            phase1b_constraints.extend(
                (
                    scaled_sensing_epigraph["scaled_illumination"][index]
                    + (fixed_reference / object_scale)
                    * phase1b_absolute_slack[index]
                    >= (fixed_reference / object_scale) * phase1_tau_target,
                    phase1_relative[index] + phase1b_relative_slack[index]
                    >= sensing_context.relative_fairness_ratio
                    * phase1_relative_mean,
                )
            )
        diagnostic_slacks = [
            phase1b_relative_slack,
            phase1b_absolute_slack,
            phase1b_communication_slack,
            phase1b_rate_slack,
            cp.hstack([phase1b_power_slack]),
        ]
        for slack in diagnostic_slacks:
            phase1b_constraints.append(phase1b_max_violation >= slack)
        phase1b_problem = cp.Problem(
            cp.Minimize(phase1b_max_violation), phase1b_constraints
        )

        def evaluate_phase1b_candidate() -> dict[str, Any]:
            values = {
                "relative_fairness_slack_by_object": phase1b_relative_slack.value,
                "absolute_min_epigraph_slack_by_object": phase1b_absolute_slack.value,
                "communication_margin_slack_by_pair": (
                    phase1b_communication_slack.value
                ),
                "rate_slack_by_user": phase1b_rate_slack.value,
                "power_slack": np.asarray([phase1b_power_slack.value]),
            }
            repaired: dict[str, np.ndarray] = {}
            tiny_repair = False
            try:
                for name, value in values.items():
                    repaired[name], changed = _phase1_nonnegative_values(
                        value,
                        tolerance=phase1_tolerance,
                        name=name,
                    )
                    tiny_repair = tiny_repair or changed
            except (TypeError, ValueError) as exc:
                return {
                    "trustworthy": False,
                    "first_failed_invariant": str(exc),
                }
            maximum = float(
                max(np.max(value, initial=0.0) for value in repaired.values())
            )
            return {
                "trustworthy": True,
                "first_failed_invariant": "",
                **repaired,
                "maximum_normalized_violation": maximum,
                "tiny_negative_slack_repaired": tiny_repair,
                "accepted_as_m4_solution": False,
            }

        phase1b_candidate, phase1b_attempts = _solve_phase1_with_recovery(
            phase1b_problem,
            preservation,
            phase="phase1b",
            evaluate_candidate=evaluate_phase1b_candidate,
        )
        _restore_problem_variables(phase1a_problem, phase1a_anchor)
        if phase1b_candidate is None:
            return _failed_result(
                config,
                status="phase1b_numerical_failure",
                audit={
                    **analog_audit,
                    **stage1_audit,
                    **sensing_stage2_formulation_audit,
                    "phase1_enabled": True,
                    "phase1a_status": "zero_slack_feasible",
                    "phase1a_tau_target": phase1_tau_target,
                    "phase1a_tau_target_source": phase1_tau_target_source,
                    "phase1a_candidate": phase1a_candidate,
                    "phase1a_anchor_warm_start_propagated": True,
                    "phase1b_status": "diagnostic_numerical_failure",
                    "phase1b_accepted_as_m4_solution": False,
                    "phase1_attempts": [*phase1a_attempts, *phase1b_attempts],
                    "failure_reason": "phase1b_no_trustworthy_candidate",
                },
            )
        phase1_audit = {
            "phase1_enabled": True,
            "phase1a_status": "zero_slack_feasible",
            "phase1a_tau_target": phase1_tau_target,
            "phase1a_tau_target_source": phase1_tau_target_source,
            "phase1a_slack_tolerance": phase1_tolerance,
            "phase1a_candidate": phase1a_candidate,
            "phase1a_anchor_warm_start_propagated": True,
            "phase1b_status": "diagnostic_complete",
            "phase1b_candidate": phase1b_candidate,
            "phase1b_accepted_as_m4_solution": False,
            "phase1_attempts": [*phase1a_attempts, *phase1b_attempts],
        }
        sensing_stage2_formulation_audit["sensing_stage2_sdp_solve_count"] += len(
            phase1a_attempts
        ) + len(phase1b_attempts)

    problem = cp.Problem(cp.Maximize(sensing_objective), locked_constraints)
    primary_stage2_solver = preservation.repair_solver
    selected_stage2_solver = primary_stage2_solver
    stage2_solver_options = dict(solver_options)
    profile_override = STAGE2_NUMERICAL_PROFILE_OVERRIDE
    legacy_stage2_profile = profile_override == "legacy_v1"
    stage2_primary_warm_start = profile_override in {None, "legacy_v1"}
    stage2_numerical_profile = "configured_warm_start_v1"
    if scaled_identity_stage2:
        stage2_primary_warm_start = False
        stage2_numerical_profile = stage2_numerical_schema
    elif legacy_stage2_profile:
        stage2_numerical_profile = "legacy_warm_start_equilibrated_v1"
    elif profile_override is not None and primary_stage2_solver == "CLARABEL":
        stage2_solver_options["equilibrate_enable"] = False
        if profile_override == "cold_equilibrated_qdldl_v1":
            stage2_solver_options["equilibrate_enable"] = True
            stage2_numerical_profile = profile_override
        elif profile_override == "cold_equilibrated_faer_v1":
            stage2_solver_options.update(
                equilibrate_enable=True,
                direct_solve_method="faer",
            )
            stage2_numerical_profile = profile_override
        elif profile_override == "cold_equilibrated_faer_no_chordal_v1":
            stage2_solver_options.update(
                equilibrate_enable=True,
                direct_solve_method="faer",
                chordal_decomposition_enable=False,
            )
            stage2_numerical_profile = profile_override
        elif profile_override == "cold_no_equilibration_faer_no_chordal_v1":
            stage2_solver_options.update(
                direct_solve_method="faer",
                chordal_decomposition_enable=False,
            )
            stage2_numerical_profile = profile_override
    fallback_solver = preservation.full_covariance_fallback_solver
    fallback_used = False
    fallback_reason = ""
    primary_stage2_status = "not_run"
    fallback_status = "not_used"
    primary_exception_audit: dict[str, Any] = {}
    pre_candidate_solver_attempts: list[dict[str, Any]] = []
    selected_attempt_name = "primary"
    selected_attempt_warm_start = stage2_primary_warm_start
    cold_retry_after_primary_exception = False
    cold_primary_stage2_status = "not_run"
    stage2_started_at = time.perf_counter()
    scaled_stage2_problem = (
        ScaledIdentityStage2Problem(
            problem,
            numerical_schema=stage2_numerical_schema,
        )
        if scaled_identity_stage2
        else None
    )
    try:
        solve_problem_with_advisory_capture(
            problem if scaled_stage2_problem is None else scaled_stage2_problem,
            solver=primary_stage2_solver,
            warm_start=stage2_primary_warm_start,
            phase="stage2",
            attempt_identifier="primary",
            solve_kwargs=stage2_solver_options,
        )
    except BaseException as exc:
        _reraise_control_flow_exception(exc)
        primary_solve_time = time.perf_counter() - stage2_started_at
        primary_stage2_status = "exception"
        primary_details = _solver_exception_audit(
            problem,
            exc,
            primary_solve_time,
            selected_solver=primary_stage2_solver,
            solver_options=stage2_solver_options,
            prefix="stage2_",
        )
        primary_exception_audit = {
            f"primary_{key}": value for key, value in primary_details.items()
        }
        pre_candidate_solver_attempts.append(
            _solver_only_attempt_record(
                name="primary",
                solver=primary_stage2_solver,
                warm_start=stage2_primary_warm_start,
                status="exception",
                runtime=primary_solve_time,
                exception=f"{type(exc).__name__}: {exc}",
                details=primary_details,
            )
        )
        fallback_allowed = bool(
            preservation.full_covariance_fallback_on_numerical_error
            and fallback_solver
            and fallback_solver != primary_stage2_solver
            and fallback_solver in cp.installed_solvers()
        )
        cold_retry_allowed = bool(
            fallback_allowed
            and isinstance(exc, cp.error.SolverError)
            and preservation.m4_primary_candidate_postcheck_retry
            and preservation.m4_primary_candidate_retry_cold_start
        )
        cold_retry_status = "not_run"
        cold_retry_exception = ""
        if cold_retry_allowed:
            for variable in problem.variables():
                variable.value = None
            cold_retry_started_at = time.perf_counter()
            try:
                solve_problem_with_advisory_capture(
                    problem,
                    solver=primary_stage2_solver,
                    warm_start=False,
                    phase="stage2",
                    attempt_identifier="cold_primary_after_primary_exception",
                    solve_kwargs=stage2_solver_options,
                )
            except BaseException as cold_exc:
                _reraise_control_flow_exception(cold_exc)
                cold_retry_runtime = time.perf_counter() - cold_retry_started_at
                cold_retry_status = "exception"
                cold_retry_exception = f"{type(cold_exc).__name__}: {cold_exc}"
                cold_details = _solver_exception_audit(
                    problem,
                    cold_exc,
                    cold_retry_runtime,
                    selected_solver=primary_stage2_solver,
                    solver_options=stage2_solver_options,
                    prefix="stage2_",
                )
                pre_candidate_solver_attempts.append(
                    _solver_only_attempt_record(
                        name="cold_primary_after_primary_exception",
                        solver=primary_stage2_solver,
                        warm_start=False,
                        status=cold_retry_status,
                        runtime=cold_retry_runtime,
                        exception=cold_retry_exception,
                        details=cold_details,
                    )
                )
            else:
                cold_retry_runtime = time.perf_counter() - cold_retry_started_at
                cold_retry_status = str(problem.status).strip().lower()
                if cold_retry_status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                    cold_retry_after_primary_exception = True
                    cold_primary_stage2_status = cold_retry_status
                    selected_attempt_name = "cold_primary_after_primary_exception"
                    selected_attempt_warm_start = False
                    selected_stage2_solver = primary_stage2_solver
                    solve_time = cold_retry_runtime
                else:
                    pre_candidate_solver_attempts.append(
                        _solver_only_attempt_record(
                            name="cold_primary_after_primary_exception",
                            solver=primary_stage2_solver,
                            warm_start=False,
                            status=cold_retry_status,
                            runtime=cold_retry_runtime,
                            exception="",
                            details=_solver_audit(
                                problem, cold_retry_runtime, prefix="stage2_"
                            ),
                        )
                    )

        if not cold_retry_after_primary_exception and not fallback_allowed:
            return _failed_result(
                config,
                status=(
                    "fixed_analog_full_covariance_numerical_failure"
                    if certificate["valid"]
                    else "fixed_analog_full_covariance_solver_failed"
                ),
                audit={
                    **analog_audit,
                    **stage1_audit,
                    **sensing_stage2_formulation_audit,
                    "stage2_solver_status": "exception",
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "stage1_zeta": stage1_zeta,
                    "stage1_objective_value": minimum_total_normalized_slack,
                    "stage2_total_slack_lock": total_slack_lock,
                    "stage2_pairwise_slack_locks": pairwise_slack_locks,
                    "stage2_total_slack_lock_tolerance": total_lock_tolerance,
                    "stage2_pairwise_slack_lock_tolerance": pairwise_lock_tolerance,
                    "stage2_pairwise_acceptance_floor": pairwise_acceptance_floor,
                    "stage2_pairwise_slack_locks_enabled": pairwise_locks_enabled,
                    "stage2_hard_design_gamma_constraints_enabled": (
                        stage2_hard_design_gamma_constraints_enabled
                    ),
                    **primary_details,
                    "primary_stage2_solver": primary_stage2_solver,
                    "primary_stage2_status": primary_stage2_status,
                    "selected_stage2_solver": selected_stage2_solver,
                    "fallback_solver": fallback_solver,
                    "fallback_used": False,
                    "fallback_status": fallback_status,
                    "fallback_allowed": fallback_allowed,
                    "stage2_solver_attempts_before_candidate": (
                        pre_candidate_solver_attempts
                    ),
                    "stage2_solver_options": stage2_solver_options,
                    "stage2_primary_warm_start": stage2_primary_warm_start,
                    "stage2_numerical_profile": stage2_numerical_profile,
                    "stage2_solve_time": float(primary_solve_time),
                    "stage2_num_iters": primary_details.get("num_iters"),
                    **(
                        {}
                        if scaled_stage2_problem is None
                        else scaled_stage2_problem.audit
                    ),
                },
            )
        if not cold_retry_after_primary_exception:
            fallback_used = True
            fallback_reason = (
                f"{type(exc).__name__}: {exc}; "
                f"cold_retry={cold_retry_status}:{cold_retry_exception}"
            )
            selected_stage2_solver = fallback_solver
            selected_attempt_name = "fallback_after_primary_exception"
            selected_attempt_warm_start = False
            stage2_solver_options = _solver_options(preservation, fallback_solver)
            fallback_started_at = time.perf_counter()
            try:
                solve_problem_with_advisory_capture(
                    problem,
                    solver=fallback_solver,
                    warm_start=False,
                    phase="stage2",
                    attempt_identifier="fallback_after_primary_exception",
                    solve_kwargs=stage2_solver_options,
                )
            except BaseException as fallback_exc:
                _reraise_control_flow_exception(fallback_exc)
                fallback_solve_time = time.perf_counter() - fallback_started_at
                fallback_status = "exception"
                fallback_details = _solver_exception_audit(
                    problem,
                    fallback_exc,
                    fallback_solve_time,
                    selected_solver=fallback_solver,
                    solver_options=stage2_solver_options,
                    prefix="stage2_",
                )
                pre_candidate_solver_attempts.append(
                    _solver_only_attempt_record(
                        name="fallback_after_primary_exception",
                        solver=fallback_solver,
                        warm_start=False,
                        status=fallback_status,
                        runtime=fallback_solve_time,
                        exception=f"{type(fallback_exc).__name__}: {fallback_exc}",
                        details=fallback_details,
                    )
                )
                return _failed_result(
                    config,
                    status=(
                        "fixed_analog_full_covariance_numerical_failure"
                        if certificate["valid"]
                        else "fixed_analog_full_covariance_solver_failed"
                    ),
                    audit={
                        **analog_audit,
                        **stage1_audit,
                        **sensing_stage2_formulation_audit,
                        **primary_exception_audit,
                        "stage2_solver_status": "fallback_exception",
                        "failure_reason": (
                            f"{type(fallback_exc).__name__}: {fallback_exc}"
                        ),
                        **fallback_details,
                        "primary_stage2_solver": primary_stage2_solver,
                        "primary_stage2_status": primary_stage2_status,
                        "selected_stage2_solver": selected_stage2_solver,
                        "fallback_solver": fallback_solver,
                        "fallback_used": True,
                        "fallback_status": fallback_status,
                        "fallback_reason": fallback_reason,
                        "stage2_solver_options": stage2_solver_options,
                        "stage2_primary_warm_start": stage2_primary_warm_start,
                        "stage2_numerical_profile": stage2_numerical_profile,
                        "stage2_solve_time": float(fallback_solve_time),
                        "stage2_num_iters": fallback_details.get("num_iters"),
                        "stage2_solver_attempts_before_candidate": (
                            pre_candidate_solver_attempts
                        ),
                    },
                )
            solve_time = time.perf_counter() - fallback_started_at
    else:
        solve_time = time.perf_counter() - stage2_started_at
    raw_status = str(problem.status).strip().lower()
    if fallback_used:
        fallback_status = raw_status
    else:
        primary_stage2_status = raw_status
    if stage2_zero_slack_elimination_used:
        if fallback_used and raw_status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            explicit_stage2_status = "stage2_gram_whitened_fallback_optimal"
        elif raw_status == cp.OPTIMAL:
            explicit_stage2_status = "stage2_gram_whitened_primary_optimal"
        elif raw_status == cp.OPTIMAL_INACCURATE:
            explicit_stage2_status = (
                "stage2_gram_whitened_primary_optimal_inaccurate"
            )
        else:
            explicit_stage2_status = str(raw_status)
    else:
        explicit_stage2_status = str(raw_status)
    solver_audit = _solver_audit(problem, solve_time, prefix="stage2_")
    stage2_audit = {
        **solver_audit,
        **sensing_stage2_formulation_audit,
        **stage2a_audit,
        **phase1_audit,
        **primary_exception_audit,
        "primary_stage2_solver": primary_stage2_solver,
        "primary_stage2_status": primary_stage2_status,
        "selected_stage2_solver": selected_stage2_solver,
        "fallback_solver": fallback_solver,
        "stage2_solver_options": stage2_solver_options,
        "stage2_primary_warm_start": stage2_primary_warm_start,
        "stage2_numerical_profile": stage2_numerical_profile,
        "stage2_solve_time": float(solve_time),
        "stage2_num_iters": solver_audit["stage2_solver_iterations"],
        "fallback_used": fallback_used,
        "fallback_status": fallback_status,
        "fallback_reason": fallback_reason,
        "stage2_status": explicit_stage2_status,
        "stage2b_status": explicit_stage2_status,
        "stage2b_runtime": float(solve_time),
        "stage2_solver_attempts_before_candidate": pre_candidate_solver_attempts,
        "cold_retry_after_primary_exception": cold_retry_after_primary_exception,
        "cold_primary_stage2_status": cold_primary_stage2_status,
        "fallback_explicitly_configured": bool(
            preservation.full_covariance_fallback_on_numerical_error
            and preservation.full_covariance_fallback_solver
        ),
        **(
            {}
            if scaled_stage2_problem is None
            else scaled_stage2_problem.audit
        ),
    }
    if raw_status in {cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE}:
        return _failed_result(
            config,
            status=(
                "fixed_analog_full_covariance_numerical_failure"
                if certificate["valid"]
                else "fixed_analog_full_covariance_infeasible"
            ),
            audit={
                **analog_audit,
                **stage1_audit,
                **stage2_audit,
                "fallback_used": fallback_used,
            },
        )
    if raw_status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        return _failed_result(
            config,
            status="fixed_analog_full_covariance_solver_failed",
            audit={
                **analog_audit,
                **stage1_audit,
                **stage2_audit,
                "fallback_used": fallback_used,
            },
        )
    lexicographic_audit = {
        **stage1_audit,
        **stage2_audit,
        "locked_total_slack_bound": total_slack_lock,
        "pairwise_slack_lock_tolerance": pairwise_lock_tolerance,
        "stage2_total_slack_lock_tolerance": total_lock_tolerance,
        "stage2_pairwise_acceptance_floor": pairwise_acceptance_floor,
        "stage2_pairwise_slack_locks_enabled": pairwise_locks_enabled,
        "stage2_hard_design_gamma_constraints_enabled": (
            stage2_hard_design_gamma_constraints_enabled
        ),
        "stage1_zeta": stage1_zeta,
        "stage2_zeta": (
            None if zeta.value is None else np.asarray(zeta.value, dtype=float)
        ),
        "stage2_total_slack_lock": total_slack_lock,
        "stage2_pairwise_slack_locks": pairwise_slack_locks,
        "lexicographic_slack_lock_used": True,
    }

    def extract_stage2_candidate() -> dict[str, Any]:
        C_value = np.zeros(
            (config.num_users, config.num_rb, r_count, r_count), dtype=complex
        )
        S_value = np.zeros((config.num_rb, r_count, r_count), dtype=complex)
        whitened_C_values: list[dict[int, np.ndarray]] = []
        whitened_S_values: list[np.ndarray] = []
        candidate_audit: dict[str, Any] = {}

        if stage2_zero_slack_elimination_used:
            if whitened_stage2 is None:
                raise AssertionError("missing Gram-whitened Stage-2 construction")
            for b in range(config.num_rb):
                transform = gram_whitening_transforms[b]
                W_b = transform.whitening
                C_values_by_user: dict[int, np.ndarray] = {}
                for k, variable in whitened_stage2["C_vars"][b].items():
                    if variable.value is None:
                        return {
                            "passed": False,
                            "failure_reason": (
                                "missing_whitened_communication_covariance_value"
                            ),
                            "audit": candidate_audit,
                            "C_BB": C_value,
                            "S_BB": S_value,
                            "xi": np.zeros_like(pair_scale_w),
                        }
                    X_kb_raw = np.asarray(variable.value, dtype=complex)
                    X_kb = (
                        X_kb_raw
                        if v11_actual_hbf_authority
                        else _hermitian(X_kb_raw)
                    )
                    C_values_by_user[int(k)] = X_kb
                    mapped = W_b @ X_kb @ W_b.conjugate().T
                    C_value[int(k), b] = (
                        mapped
                        if v11_actual_hbf_authority
                        else _hermitian(mapped)
                    )
                sensing_variable = whitened_stage2["S_vars"][b]
                if sensing_variable.value is None:
                    return {
                        "passed": False,
                        "failure_reason": "missing_whitened_sensing_covariance_value",
                        "audit": candidate_audit,
                        "C_BB": C_value,
                        "S_BB": S_value,
                        "xi": np.zeros_like(pair_scale_w),
                    }
                X_s_raw = np.asarray(sensing_variable.value, dtype=complex)
                X_s = (
                    X_s_raw
                    if v11_actual_hbf_authority
                    else _hermitian(X_s_raw)
                )
                mapped_sensing = W_b @ X_s @ W_b.conjugate().T
                S_value[b] = (
                    mapped_sensing
                    if v11_actual_hbf_authority
                    else _hermitian(mapped_sensing)
                )
                whitened_C_values.append(C_values_by_user)
                whitened_S_values.append(X_s)
            zeta_candidate = np.zeros(
                (config.num_users, config.num_rb), dtype=float
            )
        else:
            for b in range(config.num_rb):
                for k, variable in C_vars[b].items():
                    if variable.value is None:
                        return {
                            "passed": False,
                            "failure_reason": "missing_communication_covariance_value",
                            "audit": candidate_audit,
                            "C_BB": C_value,
                            "S_BB": S_value,
                            "xi": np.zeros_like(pair_scale_w),
                        }
                    C_value[k, b] = _hermitian(
                        communication_variable_scale_w[k, b] * variable.value
                    )
                if S_vars[b].value is None:
                    return {
                        "passed": False,
                        "failure_reason": "missing_sensing_covariance_value",
                        "audit": candidate_audit,
                        "C_BB": C_value,
                        "S_BB": S_value,
                        "xi": np.zeros_like(pair_scale_w),
                    }
                S_value[b] = _hermitian(
                    sensing_variable_scale_w[b] * S_vars[b].value
                )
            zeta_candidate = (
                np.zeros((config.num_users, config.num_rb), dtype=float)
                if zeta.value is None
                else np.maximum(np.asarray(zeta.value, dtype=float), 0.0)
            )

        scheduled_zeta = zeta_candidate.T[schedule.M_c]
        scheduled_locks = pairwise_slack_locks.T[schedule.M_c]
        candidate_audit.update(
            {
                "stage2_zeta": zeta_candidate,
                "stage2_total_slack_lock_violation": max(
                    float(np.sum(scheduled_zeta)) - total_slack_lock,
                    0.0,
                ),
                "stage2_pairwise_slack_lock_violations": (
                    np.maximum(scheduled_zeta - scheduled_locks, 0.0)
                    if pairwise_locks_enabled
                    else np.zeros_like(scheduled_zeta)
                ),
                "stage2_maximum_pairwise_slack_lock_violation": float(
                    np.max(
                        np.maximum(scheduled_zeta - scheduled_locks, 0.0),
                        initial=0.0,
                    )
                    if pairwise_locks_enabled
                    else 0.0
                ),
            }
        )
        xi_candidate = pair_scale_w * zeta_candidate

        if stage2_zero_slack_elimination_used:
            transformed_audit = _gram_whitened_candidate_audit(
                transforms=gram_whitening_transforms,
                C_X=whitened_C_values,
                S_X=whitened_S_values,
                C_BB=C_value,
                S_BB=S_value,
                gram_by_rb=gram,
                effective_comm=effective_comm,
                effective_sensing=effective_sensing,
                schedule=schedule,
                config=config,
                gamma=gamma,
                gamma_design=gamma_design,
                gamma_constraint_scale_w=gamma_constraint_scale_w,
                rate_target_bps=rate_target,
                weights=weights,
                power_budget=power_budget,
                preservation=preservation,
            )
            candidate_audit.update(transformed_audit)
            candidate_audit.update(
                {
                    "tiny_psd_repair_attempted": False,
                    "tiny_psd_repair_all_violating_owned_blocks_eligible": False,
                    "tiny_psd_projection_applied": False,
                    "tiny_psd_projected_blocks": [],
                    "psd_diagnostics_before_repair": transformed_audit.get(
                        "whitened_stage2_candidate_psd_diagnostics_by_block",
                        [],
                    ),
                    "psd_diagnostics_after_repair": [],
                    "tiny_psd_repair_full_transformed_postcheck_passed": False,
                    "tiny_psd_repair_full_original_postcheck_passed": False,
                    "psd_postcheck_repair_seconds": 0.0,
                }
            )
            transformed_failures = list(
                transformed_audit.get(
                    "whitened_stage2_candidate_postcheck_failures", []
                )
            )
            if (
                not transformed_audit[
                    "whitened_stage2_candidate_passed_all_postchecks"
                ]
                and _only_psd_postcheck_failure(transformed_failures)
                and preservation.m4_tiny_psd_repair_enabled
            ):
                repaired_C, repaired_S, repair_audit = (
                    _repair_tiny_psd_owned_covariances(
                        communication_by_rb=whitened_C_values,
                        sensing_by_rb=whitened_S_values,
                        preservation=preservation,
                    )
                )
                candidate_audit.update(repair_audit)
                if repair_audit["tiny_psd_projection_applied"]:
                    whitened_C_values = repaired_C
                    whitened_S_values = repaired_S
                    C_value.fill(0.0)
                    S_value.fill(0.0)
                    for b, transform in enumerate(
                        gram_whitening_transforms
                    ):
                        W_b = transform.whitening
                        for k, X_kb in whitened_C_values[b].items():
                            C_value[int(k), b] = _hermitian(
                                W_b @ X_kb @ W_b.conjugate().T
                            )
                        S_value[b] = _hermitian(
                            W_b
                            @ whitened_S_values[b]
                            @ W_b.conjugate().T
                        )
                    transformed_audit = _gram_whitened_candidate_audit(
                        transforms=gram_whitening_transforms,
                        C_X=whitened_C_values,
                        S_X=whitened_S_values,
                        C_BB=C_value,
                        S_BB=S_value,
                        gram_by_rb=gram,
                        effective_comm=effective_comm,
                        effective_sensing=effective_sensing,
                        schedule=schedule,
                        config=config,
                        gamma=gamma,
                        gamma_design=gamma_design,
                        gamma_constraint_scale_w=gamma_constraint_scale_w,
                        rate_target_bps=rate_target,
                        weights=weights,
                        power_budget=power_budget,
                        preservation=preservation,
                    )
                    candidate_audit.update(transformed_audit)
                    candidate_audit[
                        "tiny_psd_repair_full_transformed_postcheck_passed"
                    ] = bool(
                        transformed_audit[
                            "whitened_stage2_candidate_passed_all_postchecks"
                        ]
                    )
            if not transformed_audit[
                "whitened_stage2_candidate_passed_all_postchecks"
            ] and not v11_actual_hbf_authority:
                return {
                    "passed": False,
                    "failure_reason": transformed_audit[
                        "whitened_stage2_candidate_failure_reason"
                    ],
                    "audit": candidate_audit,
                    "C_BB": C_value,
                    "S_BB": S_value,
                    "xi": xi_candidate,
                }

        if v11_actual_hbf_authority:
            transformed_checks = transformed_audit[
                "whitened_stage2_candidate_postcheck_checks"
            ]
            required_mapping_checks = {
                name: bool(transformed_checks[name])
                for name in (
                    "finite",
                    "gram_whitening_residual",
                    "gram_whitening_power_identity",
                    "communication_trace_equivalence",
                    "sensing_trace_equivalence",
                    "sensing_finite",
                )
            }
            required_mapping_checks["finite_stage2_slack"] = bool(
                np.all(np.isfinite(zeta_candidate))
            )
            candidate_audit.update(
                {
                    "v11_provisional_mapping_checks": required_mapping_checks,
                    "v11_provisional_mapping_checks_passed": all(
                        required_mapping_checks.values()
                    ),
                    "v11_raw_psd_advisory_only": True,
                    "v11_raw_power_gamma_rate_advisory_only": True,
                }
            )
            if not all(required_mapping_checks.values()):
                return {
                    "passed": False,
                    "failure_reason": "v11_provisional_inverse_mapping_invalid",
                    "audit": candidate_audit,
                    "C_BB": C_value,
                    "S_BB": S_value,
                    "xi": xi_candidate,
                }

            provisional_C_value = np.asarray(C_value, dtype=complex).copy()
            provisional_S_value = np.asarray(S_value, dtype=complex).copy()
            provisional_original = _original_candidate_pre_rate_checks(
                C_BB=provisional_C_value,
                S_BB=provisional_S_value,
                schedule=schedule,
                preservation=preservation,
            )
            provisional_power = exact_rf_covariance_power(
                provisional_C_value, provisional_S_value, gram
            )
            provisional_power_audit = _power_validity_audit(
                raw_covariance_power_w=provisional_power,
                factorized_hbf_power_w=np.nan,
                power_budget_w=power_budget,
                preservation=preservation,
            )
            provisional_metrics = evaluate_full_covariance_performance(
                provisional_C_value,
                provisional_S_value,
                effective_comm,
                effective_sensing,
                schedule,
                config,
                gamma,
                weights,
                sensing_context=sensing_context,
            )
            provisional_design_metrics = evaluate_full_covariance_performance(
                provisional_C_value,
                provisional_S_value,
                effective_comm,
                effective_sensing,
                schedule,
                config,
                gamma_design,
                weights,
                sensing_context=sensing_context,
            )
            provisional_postcheck = _raw_stage2_candidate_postcheck(
                C_BB=provisional_C_value,
                S_BB=provisional_S_value,
                raw_metrics=provisional_metrics,
                design_metrics=provisional_design_metrics,
                schedule=schedule,
                config=config,
                gamma=gamma,
                gamma_design=gamma_design,
                rate_target_bps=rate_target,
                zeta_value=zeta_candidate,
                pair_scale_w=pair_scale_w,
                total_slack_lock=total_slack_lock,
                pairwise_slack_locks=pairwise_slack_locks,
                pairwise_locks_enabled=pairwise_locks_enabled,
                raw_power_audit=provisional_power_audit,
                preservation=preservation,
                gram_by_rb=gram,
                effective_sensing=effective_sensing,
                sensing_weights=weights,
            )
            candidate_audit.update(provisional_postcheck)
            candidate_audit.update(
                {
                    "provisional_original_candidate_pre_rate_checks": (
                        provisional_original
                    ),
                    "provisional_covariance_power_w": float(provisional_power),
                    "provisional_covariance_power_audit": provisional_power_audit,
                    "provisional_covariance_metrics": provisional_metrics,
                    "provisional_covariance_design_metrics": (
                        provisional_design_metrics
                    ),
                    "provisional_covariance_postcheck": provisional_postcheck,
                }
            )

            provisional_communication = [
                {
                    int(k): provisional_C_value[int(k), b]
                    for k in np.flatnonzero(schedule.M_c[b])
                }
                for b in range(config.num_rb)
            ]
            provisional_sensing = [
                provisional_S_value[b] for b in range(config.num_rb)
            ]
            realized_communication, realized_sensing, realization_audit = (
                _realize_owned_covariances_psd(
                    communication_by_rb=provisional_communication,
                    sensing_by_rb=provisional_sensing,
                    preservation=preservation,
                )
            )
            C_value.fill(0.0)
            S_value.fill(0.0)
            for b in range(config.num_rb):
                for k, matrix in realized_communication[b].items():
                    C_value[int(k), b] = matrix
                S_value[b] = realized_sensing[b]
            candidate_audit.update(realization_audit)

            realized_original = _original_candidate_pre_rate_checks(
                C_BB=C_value,
                S_BB=S_value,
                schedule=schedule,
                preservation=preservation,
            )
            realized_structural_checks = {
                "all_blocks_finite": bool(
                    realization_audit["all_realized_covariances_finite"]
                ),
                "all_blocks_hermitian": bool(
                    realization_audit["all_realized_covariances_hermitian"]
                ),
                "all_blocks_psd": bool(
                    realization_audit["all_realized_covariances_psd"]
                ),
                "original_basis_structural_checks": bool(
                    realized_original["original_candidate_pre_rate_checks_passed"]
                ),
                "factorization_input_finite": bool(
                    np.all(np.isfinite(C_value))
                    and np.all(np.isfinite(S_value))
                ),
                "total_realized_covariance_finite": bool(
                    all(
                        np.all(
                            np.isfinite(
                                S_value[b] + np.sum(C_value[:, b], axis=0)
                            )
                        )
                        for b in range(config.num_rb)
                    )
                ),
            }
            candidate_audit.update(
                {
                    "realized_original_candidate_pre_rate_checks": (
                        realized_original
                    ),
                    "v11_realized_covariance_structural_checks": (
                        realized_structural_checks
                    ),
                    "v11_realized_covariance_structural_checks_passed": all(
                        realized_structural_checks.values()
                    ),
                }
            )
            if not all(realized_structural_checks.values()):
                return {
                    "passed": False,
                    "failure_reason": "v11_realized_covariance_invalid",
                    "audit": candidate_audit,
                    "C_BB": C_value,
                    "S_BB": S_value,
                    "xi": xi_candidate,
                }

            realized_power = exact_rf_covariance_power(C_value, S_value, gram)
            realized_power_audit = _power_validity_audit(
                raw_covariance_power_w=realized_power,
                factorized_hbf_power_w=np.nan,
                power_budget_w=power_budget,
                preservation=preservation,
            )
            realized_metrics = evaluate_full_covariance_performance(
                C_value,
                S_value,
                effective_comm,
                effective_sensing,
                schedule,
                config,
                gamma,
                weights,
                sensing_context=sensing_context,
            )
            realized_design_metrics = evaluate_full_covariance_performance(
                C_value,
                S_value,
                effective_comm,
                effective_sensing,
                schedule,
                config,
                gamma_design,
                weights,
                sensing_context=sensing_context,
            )
            realized_postcheck = _raw_stage2_candidate_postcheck(
                C_BB=C_value,
                S_BB=S_value,
                raw_metrics=realized_metrics,
                design_metrics=realized_design_metrics,
                schedule=schedule,
                config=config,
                gamma=gamma,
                gamma_design=gamma_design,
                rate_target_bps=rate_target,
                zeta_value=zeta_candidate,
                pair_scale_w=pair_scale_w,
                total_slack_lock=total_slack_lock,
                pairwise_slack_locks=pairwise_slack_locks,
                pairwise_locks_enabled=pairwise_locks_enabled,
                raw_power_audit=realized_power_audit,
                preservation=preservation,
                gram_by_rb=gram,
                effective_sensing=effective_sensing,
                sensing_weights=weights,
            )
            candidate_audit.update(
                {
                    "realized_covariance_power_w": float(realized_power),
                    "realized_covariance_power_audit": realized_power_audit,
                    "realized_covariance_metrics": realized_metrics,
                    "realized_covariance_design_metrics": realized_design_metrics,
                    "realized_covariance_postcheck": realized_postcheck,
                    "realized_covariance_metrics_advisory_until_factorization": True,
                }
            )
            return {
                "passed": True,
                "failure_reason": "",
                "audit": candidate_audit,
                "C_BB": C_value,
                "S_BB": S_value,
                "xi": xi_candidate,
                "zeta": zeta_candidate,
                "solved_power": realized_power,
                "raw_power_audit": realized_power_audit,
                "raw_metrics": realized_metrics,
                "design_metrics": realized_design_metrics,
                "raw_postcheck": provisional_postcheck,
                "provisional_C_BB": provisional_C_value,
                "provisional_S_BB": provisional_S_value,
                "provisional_power": provisional_power,
                "provisional_metrics": provisional_metrics,
                "provisional_design_metrics": provisional_design_metrics,
            }

        original_pre_rate = _original_candidate_pre_rate_checks(
            C_BB=C_value,
            S_BB=S_value,
            schedule=schedule,
            preservation=preservation,
        )
        candidate_audit.update(original_pre_rate)
        if not original_pre_rate["original_candidate_pre_rate_checks_passed"]:
            return {
                "passed": False,
                "failure_reason": original_pre_rate[
                    "original_candidate_pre_rate_failure_reason"
                ],
                "audit": candidate_audit,
                "C_BB": C_value,
                "S_BB": S_value,
                "xi": xi_candidate,
            }

        solved_power_candidate = exact_rf_covariance_power(
            C_value, S_value, gram
        )
        raw_power_candidate = _power_validity_audit(
            raw_covariance_power_w=solved_power_candidate,
            factorized_hbf_power_w=np.nan,
            power_budget_w=power_budget,
            preservation=preservation,
        )
        candidate_audit.update(raw_power_candidate)
        if not raw_power_candidate["raw_covariance_power_valid"]:
            return {
                "passed": False,
                "failure_reason": "raw_covariance_physical_power_budget_failed",
                "audit": candidate_audit,
                "C_BB": C_value,
                "S_BB": S_value,
                "xi": xi_candidate,
                "solved_power": solved_power_candidate,
                "raw_power_audit": raw_power_candidate,
            }

        raw_metrics_candidate = evaluate_full_covariance_performance(
            C_value,
            S_value,
            effective_comm,
            effective_sensing,
            schedule,
            config,
            gamma,
            weights,
            sensing_context=sensing_context,
        )
        design_metrics_candidate = evaluate_full_covariance_performance(
            C_value,
            S_value,
            effective_comm,
            effective_sensing,
            schedule,
            config,
            gamma_design,
            weights,
            sensing_context=sensing_context,
        )
        postcheck = _raw_stage2_candidate_postcheck(
            C_BB=C_value,
            S_BB=S_value,
            raw_metrics=raw_metrics_candidate,
            design_metrics=design_metrics_candidate,
            schedule=schedule,
            config=config,
            gamma=gamma,
            gamma_design=gamma_design,
            rate_target_bps=rate_target,
            zeta_value=zeta_candidate,
            pair_scale_w=pair_scale_w,
            total_slack_lock=total_slack_lock,
            pairwise_slack_locks=pairwise_slack_locks,
            pairwise_locks_enabled=pairwise_locks_enabled,
            raw_power_audit=raw_power_candidate,
            preservation=preservation,
            gram_by_rb=gram,
            effective_sensing=effective_sensing,
            sensing_weights=weights,
        )
        postcheck[
            "raw_stage2_candidate_gate_bypassed_for_exact_legacy_prefix"
        ] = bool(legacy_stage2_profile)
        candidate_audit.update(postcheck)
        if candidate_audit.get("tiny_psd_projection_applied", False):
            candidate_audit[
                "tiny_psd_repair_full_original_postcheck_passed"
            ] = bool(postcheck["raw_stage2_candidate_passed_all_postchecks"])
        passed = bool(
            postcheck["raw_stage2_candidate_passed_all_postchecks"]
            or legacy_stage2_profile
        )
        return {
            "passed": passed,
            "failure_reason": (
                ""
                if passed
                else postcheck["raw_stage2_candidate_failure_reason"]
            ),
            "audit": candidate_audit,
            "C_BB": C_value,
            "S_BB": S_value,
            "xi": xi_candidate,
            "zeta": zeta_candidate,
            "solved_power": solved_power_candidate,
            "raw_power_audit": raw_power_candidate,
            "raw_metrics": raw_metrics_candidate,
            "design_metrics": design_metrics_candidate,
            "raw_postcheck": postcheck,
        }

    def candidate_attempt_record(
        *,
        name: str,
        solver: str,
        warm_start: bool,
        status: str,
        runtime: float,
        candidate: dict[str, Any] | None,
        exception: str = "",
    ) -> dict[str, Any]:
        solver_stats = problem.solver_stats
        objective_value = (
            None if problem.value is None else float(problem.value)
        )
        candidate_audit = {} if candidate is None else candidate.get("audit", {})
        candidate_postchecks = {
            "transformed": candidate_audit.get(
                "whitened_stage2_candidate_postcheck_checks"
            ),
            "original": candidate_audit.get(
                "raw_stage2_candidate_postcheck_checks"
            ),
        }
        failure_reason = (
            "" if candidate is None else str(candidate.get("failure_reason", ""))
        )
        projection_applied = bool(
            candidate_audit.get("tiny_psd_projection_applied", False)
        )
        passed = bool(candidate is not None and candidate.get("passed", False))
        attempt_prefix = (
            "cold_retry"
            if name == "cold_primary_candidate_retry"
            else "fallback"
            if "fallback" in name
            else "primary"
        )
        failure_tokens = {
            token for token in failure_reason.split(",") if token
        }
        if passed and projection_applied:
            acceptance_status = f"{attempt_prefix}_candidate_tiny_psd_repaired"
        elif passed:
            acceptance_status = f"{attempt_prefix}_candidate_passed"
        elif failure_tokens and failure_tokens != {"psd_within_tolerance"}:
            acceptance_status = "candidate_failed_non_psd_postchecks"
        else:
            acceptance_status = f"{attempt_prefix}_candidate_material_psd_failure"
        return {
            "attempt_name": name,
            "solver": solver,
            "warm_start": bool(warm_start),
            "solver_status": status,
            "status": status,
            "runtime_s": float(runtime),
            "runtime": float(runtime),
            "iterations": getattr(solver_stats, "num_iters", None),
            "objective_value": objective_value,
            "objective": objective_value,
            "candidate_checked": candidate is not None,
            "candidate_passed_all_postchecks": passed,
            "candidate_acceptance_status": acceptance_status,
            "candidate_failure_reason": failure_reason,
            "candidate_postchecks": candidate_postchecks,
            "tiny_psd_repair_attempted": bool(
                candidate_audit.get("tiny_psd_repair_attempted", False)
            ),
            "tiny_psd_projection_applied": projection_applied,
            "tiny_psd_projected_blocks": candidate_audit.get(
                "tiny_psd_projected_blocks", []
            ),
            "psd_diagnostics_before_repair": candidate_audit.get(
                "psd_diagnostics_before_repair", []
            ),
            "psd_diagnostics_after_repair": candidate_audit.get(
                "psd_diagnostics_after_repair", []
            ),
            "psd_diagnostics_original_candidate": candidate_audit.get(
                "raw_stage2_candidate_psd_diagnostics_by_block", []
            ),
            "first_psd_violation_before_repair": next(
                (
                    row
                    for row in candidate_audit.get(
                        "psd_diagnostics_before_repair", []
                    )
                    if not row.get("psd_within_acceptance_tolerance", False)
                ),
                None,
            ),
            "tiny_psd_repair_full_transformed_postcheck_passed": (
                candidate_audit.get(
                    "tiny_psd_repair_full_transformed_postcheck_passed",
                    False,
                )
            ),
            "tiny_psd_repair_full_original_postcheck_passed": (
                candidate_audit.get(
                    "tiny_psd_repair_full_original_postcheck_passed",
                    False,
                )
            ),
            "failure_reason": failure_reason or exception,
            "solver_exception": exception,
        }

    candidate_recovery_plan = _candidate_recovery_plan(
        preservation,
        fallback_available=bool(
            fallback_solver
            and fallback_solver != primary_stage2_solver
            and fallback_solver in cp.installed_solvers()
        ),
    )
    candidate_attempts: list[dict[str, Any]] = list(pre_candidate_solver_attempts)
    candidate = extract_stage2_candidate()
    candidate_attempts.append(
        candidate_attempt_record(
            name=selected_attempt_name,
            solver=selected_stage2_solver,
            warm_start=selected_attempt_warm_start,
            status=raw_status,
            runtime=solve_time,
            candidate=candidate,
        )
    )

    if (
        _stage2_candidate_requires_recovery(candidate)
        and not fallback_used
        and not cold_retry_after_primary_exception
        and "cold_primary_candidate_retry" in candidate_recovery_plan
    ):
        if preservation.m4_primary_candidate_retry_cold_start:
            for variable in problem.variables():
                variable.value = None
        retry_started_at = time.perf_counter()
        retry_exception = ""
        try:
            solve_problem_with_advisory_capture(
                problem,
                solver=primary_stage2_solver,
                warm_start=False,
                phase="stage2",
                attempt_identifier="cold_primary_candidate_retry",
                solve_kwargs=stage2_solver_options,
            )
        except BaseException as exc:
            _reraise_control_flow_exception(exc)
            retry_status = "exception"
            retry_exception = f"{type(exc).__name__}: {exc}"
            retry_candidate = None
        else:
            retry_status = str(problem.status).strip().lower()
            retry_candidate = (
                extract_stage2_candidate()
                if retry_status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
                else None
            )
        retry_runtime = time.perf_counter() - retry_started_at
        candidate_attempts.append(
            candidate_attempt_record(
                name="cold_primary_candidate_retry",
                solver=primary_stage2_solver,
                warm_start=False,
                status=retry_status,
                runtime=retry_runtime,
                candidate=retry_candidate,
                exception=retry_exception,
            )
        )
        if retry_candidate is not None:
            candidate = retry_candidate
            raw_status = retry_status
            solve_time = retry_runtime
            selected_stage2_solver = primary_stage2_solver
            primary_stage2_status = retry_status

    candidate_fallback_allowed = bool(
        _stage2_candidate_requires_recovery(candidate)
        and not fallback_used
        and "fallback_after_candidate_postcheck_failure"
        in candidate_recovery_plan
        and fallback_solver
        and fallback_solver != primary_stage2_solver
        and fallback_solver in cp.installed_solvers()
    )
    if candidate_fallback_allowed:
        for variable in problem.variables():
            variable.value = None
        fallback_options = _solver_options(preservation, fallback_solver)
        fallback_started_at = time.perf_counter()
        fallback_exception = ""
        try:
            solve_problem_with_advisory_capture(
                problem,
                solver=fallback_solver,
                warm_start=False,
                phase="stage2",
                attempt_identifier="fallback_after_candidate_postcheck_failure",
                solve_kwargs=fallback_options,
            )
        except BaseException as exc:
            _reraise_control_flow_exception(exc)
            candidate_fallback_status = "exception"
            fallback_exception = f"{type(exc).__name__}: {exc}"
            fallback_candidate = None
        else:
            candidate_fallback_status = str(problem.status).strip().lower()
            fallback_candidate = (
                extract_stage2_candidate()
                if candidate_fallback_status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
                else None
            )
        fallback_runtime = time.perf_counter() - fallback_started_at
        candidate_attempts.append(
            candidate_attempt_record(
                name="fallback_after_candidate_postcheck_failure",
                solver=fallback_solver,
                warm_start=False,
                status=candidate_fallback_status,
                runtime=fallback_runtime,
                candidate=fallback_candidate,
                exception=fallback_exception,
            )
        )
        fallback_used = True
        fallback_status = candidate_fallback_status
        fallback_reason = str(candidate.get("failure_reason", ""))
        selected_stage2_solver = fallback_solver
        stage2_solver_options = fallback_options
        raw_status = candidate_fallback_status
        solve_time = fallback_runtime
        if fallback_candidate is not None:
            candidate = fallback_candidate

    stage2_audit.update(
        {
            "selected_stage2_solver": selected_stage2_solver,
            "primary_stage2_status": primary_stage2_status,
            "fallback_used": fallback_used,
            "fallback_status": fallback_status,
            "fallback_reason": fallback_reason,
            "stage2_solver_options": stage2_solver_options,
            "stage2_solve_time": float(solve_time),
            "stage2_status": raw_status,
            "stage2b_status": raw_status,
            "stage2b_runtime": float(solve_time),
            "stage2_candidate_attempts": candidate_attempts,
            "stage2_candidate_attempt_count": len(candidate_attempts),
            "stage2_candidate_recovery_used": len(candidate_attempts) > 1,
            "stage2_candidate_recovery_plan": list(candidate_recovery_plan),
        }
    )
    lexicographic_audit.update(stage2_audit)
    lexicographic_audit.update(candidate.get("audit", {}))

    C_BB = np.asarray(candidate["C_BB"], dtype=complex)
    S_BB = np.asarray(candidate["S_BB"], dtype=complex)
    xi_value = np.asarray(candidate["xi"], dtype=float)
    if not candidate["passed"]:
        failed_status = (
            "stage2_gram_whitened_fallback_candidate_failed_postchecks"
            if stage2_zero_slack_elimination_used and fallback_used
            else "stage2_gram_whitened_primary_candidate_failed_postchecks"
            if stage2_zero_slack_elimination_used
            else "stage2_fallback_candidate_failed_raw_postchecks"
            if fallback_used
            else "stage2_primary_candidate_failed_raw_postchecks"
        )
        return _failed_result(
            config,
            status=failed_status,
            audit={
                **analog_audit,
                **lexicographic_audit,
                "failure_reason": candidate["failure_reason"],
                "fallback_used": fallback_used,
                "fallback_returned": bool(
                    fallback_used
                    and raw_status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
                ),
                "fallback_passed_raw_postchecks": False,
                "full_covariance_stage2_status": raw_status,
                "stage2_status": failed_status,
            },
            C_BB=C_BB,
            S_BB=S_BB,
            xi=xi_value,
        )

    zeta_value = np.asarray(candidate["zeta"], dtype=float)
    solved_power = float(candidate["solved_power"])
    raw_power_audit = dict(candidate["raw_power_audit"])
    raw_candidate_metrics = dict(candidate["raw_metrics"])
    raw_design_candidate_metrics = dict(candidate["design_metrics"])
    raw_candidate_postcheck = dict(candidate["raw_postcheck"])
    provisional_candidate_metrics = dict(
        candidate.get("provisional_metrics", raw_candidate_metrics)
    )
    provisional_candidate_power = float(
        candidate.get("provisional_power", solved_power)
    )
    reconciliation_factor = 1.0

    factorization_started = time.perf_counter()
    try:
        digital, reconstruction, slices, stream_map, factor_audit = (
            factorize_full_covariances(
                analog,
                C_BB,
                S_BB,
                schedule,
                absolute_tolerance=(
                    preservation.full_covariance_positive_eigenvalue_absolute_tolerance
                ),
                relative_tolerance=(
                    preservation.full_covariance_positive_eigenvalue_relative_tolerance
                ),
                negative_absolute_tolerance=(
                    preservation.full_covariance_negative_eigenvalue_absolute_tolerance
                ),
                negative_relative_tolerance=(
                    preservation.full_covariance_negative_eigenvalue_relative_tolerance
                ),
            )
        )
    except Exception as exc:
        return _failed_result(
            config,
            status="factorization_failed",
            audit={
                **analog_audit,
                **lexicographic_audit,
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "fallback_used": fallback_used,
            },
            C_BB=C_BB,
            S_BB=S_BB,
            xi=xi_value,
        )
    hbf_factorization_seconds = time.perf_counter() - factorization_started

    covariance_metrics = raw_candidate_metrics
    design_covariance_metrics = raw_design_candidate_metrics
    actual_metric_started = time.perf_counter()
    factor_metrics = evaluate_factor_performance(
        reconstruction,
        slices,
        comm,
        sensing,
        schedule,
        config,
        gamma,
        weights,
        sensing_context=sensing_context,
    )
    actual_hbf_metric_seconds = time.perf_counter() - actual_metric_started
    decomposition_audit = _power_illumination_decomposition(
        C_BB=C_BB,
        S_BB=S_BB,
        gram_by_rb=gram,
        effective_sensing=effective_sensing,
        reconstruction=reconstruction,
        slices=slices,
        sensing_channels=sensing,
        schedule=schedule,
        weights=weights,
        raw_metrics=raw_candidate_metrics,
        hbf_metrics=factor_metrics,
        config=config,
    )
    sensing_metric_audit = _sensing_metric_audit(
        covariance_metrics,
        factor_metrics,
        sensing_context,
    )
    actual_rate_bps = np.asarray(factor_metrics["rate_per_user_bps"], dtype=float)
    active_users = np.any(schedule.M_c, axis=0)
    rate_target_satisfaction = np.ones(config.num_users, dtype=bool)
    rate_target_satisfaction[active_users] = (
        actual_rate_bps[active_users] + config.epsilon
        >= rate_target[active_users]
    )
    active_rate_target_fraction = float(
        np.mean(rate_target_satisfaction[active_users])
        if np.any(active_users)
        else 1.0
    )
    final_power = float(factor_metrics["total_power_w"])
    power_audit = _power_validity_audit(
        raw_covariance_power_w=solved_power,
        factorized_hbf_power_w=final_power,
        power_budget_w=power_budget,
        preservation=preservation,
    )
    power_error = float(power_audit["covariance_factor_power_absolute_difference_w"])
    covariance_sensing_value = covariance_metrics.get("sensing_utility")
    factor_sensing_value = factor_metrics.get("sensing_utility")
    covariance_sensing = (
        float(covariance_sensing_value)
        if covariance_sensing_value is not None
        else float("nan")
    )
    factor_sensing = (
        float(factor_sensing_value)
        if factor_sensing_value is not None
        else float("nan")
    )
    provisional_sensing_value = provisional_candidate_metrics.get(
        "sensing_utility"
    )
    provisional_sensing = (
        float(provisional_sensing_value)
        if provisional_sensing_value is not None
        else float("nan")
    )
    sensing_quality_audit = _actual_hbf_sensing_quality_gate(
        provisional_sensing,
        factor_sensing,
    )
    sensing_error = (
        abs(factor_sensing - covariance_sensing)
        / max(abs(covariance_sensing), config.epsilon)
        if np.isfinite(covariance_sensing) and np.isfinite(factor_sensing)
        else float("inf")
    )
    scheduled = schedule.M_c
    covariance_desired = np.asarray(covariance_metrics["desired_w"], dtype=float)
    factor_desired = np.asarray(factor_metrics["desired_w"], dtype=float)
    covariance_interference = np.asarray(
        covariance_metrics["communication_interference_w"], dtype=float
    ) + np.asarray(covariance_metrics["sensing_interference_w"], dtype=float)
    factor_interference = np.asarray(
        factor_metrics["communication_interference_w"], dtype=float
    ) + np.asarray(factor_metrics["sensing_interference_w"], dtype=float)
    desired_absolute_error = np.abs(factor_desired - covariance_desired)
    interference_absolute_error = np.abs(
        factor_interference - covariance_interference
    )
    desired_relative_error = desired_absolute_error / np.maximum(
        np.abs(covariance_desired), pair_scale_w.T
    )
    interference_relative_error = interference_absolute_error / np.maximum(
        np.abs(covariance_interference), pair_scale_w.T
    )
    maximum_functional_desired_error = float(
        np.max(desired_relative_error[scheduled], initial=0.0)
    )
    maximum_functional_interference_error = float(
        np.max(interference_relative_error[scheduled], initial=0.0)
    )
    covariance_gamma_margin_w = np.asarray(
        covariance_metrics["constraint_margin_w"], dtype=float
    )
    factor_gamma_margin_w = (
        factor_desired.T
        - gamma
        * (
            factor_interference.T
            + np.asarray(config.noise_power_comm, dtype=float)[:, None]
        )
    )
    gamma_margin_relative_error = np.abs(
        factor_gamma_margin_w - covariance_gamma_margin_w
    ) / pair_scale_w
    maximum_functional_gamma_margin_error = float(
        np.max(gamma_margin_relative_error.T[scheduled], initial=0.0)
    )
    gamma_comparison_epsilon = np.finfo(float).eps * np.maximum(gamma, 1.0)
    raw_covariance_gamma_valid = np.ones_like(gamma, dtype=bool)
    factorized_hbf_gamma_valid = np.ones_like(gamma, dtype=bool)
    raw_covariance_gamma_valid.T[scheduled] = (
        np.asarray(covariance_metrics["sinr"], dtype=float)[scheduled]
        + gamma_comparison_epsilon.T[scheduled]
        >= gamma.T[scheduled]
    )
    factorized_hbf_gamma_valid.T[scheduled] = (
        np.asarray(factor_metrics["sinr"], dtype=float)[scheduled]
        + gamma_comparison_epsilon.T[scheduled]
        >= gamma.T[scheduled]
    )
    raw_covariance_gamma_fraction = float(
        np.mean(raw_covariance_gamma_valid.T[scheduled])
        if np.any(scheduled)
        else 1.0
    )
    factorized_hbf_gamma_fraction = float(
        np.mean(factorized_hbf_gamma_valid.T[scheduled])
        if np.any(scheduled)
        else 1.0
    )
    provisional_gamma_valid = np.ones_like(gamma, dtype=bool)
    provisional_gamma_valid.T[scheduled] = (
        np.asarray(provisional_candidate_metrics["sinr"], dtype=float)[scheduled]
        + gamma_comparison_epsilon.T[scheduled]
        >= gamma.T[scheduled]
    )
    provisional_gamma_fraction = float(
        np.mean(provisional_gamma_valid.T[scheduled])
        if np.any(scheduled)
        else 1.0
    )
    normalized_constraint_margin = (
        design_covariance_metrics["constraint_margin_w"] / pair_scale_w
        + zeta_value
    )
    scheduled_constraint_margin = normalized_constraint_margin.T[schedule.M_c]
    post_constraint_ok = bool(
        np.all(np.isfinite(scheduled_constraint_margin))
        and np.min(scheduled_constraint_margin, initial=0.0)
        >= -preservation.full_covariance_post_constraint_normalized_tolerance
    )
    normalized_gamma_margin = covariance_gamma_margin_w / pair_scale_w
    post_gamma_ok = bool(factorized_hbf_gamma_fraction == 1.0)
    factorization_ok = bool(
        factor_audit["global_covariance_reconstruction_relative_error"]
        <= preservation.full_covariance_global_reconstruction_tolerance
        and maximum_functional_desired_error
        <= preservation.full_covariance_functional_reconstruction_tolerance
        and maximum_functional_interference_error
        <= preservation.full_covariance_functional_reconstruction_tolerance
        and maximum_functional_gamma_margin_error
        <= preservation.full_covariance_functional_reconstruction_tolerance
        and sensing_error
        <= preservation.full_covariance_functional_reconstruction_tolerance
    )
    power_ok = bool(power_audit["all_final_power_checks_valid"])
    maximum_slack_valid = bool(
        np.max(zeta_value.T[schedule.M_c], initial=0.0)
        <= preservation.full_covariance_normalized_slack_acceptance_tolerance
    )
    psd_projection_valid = bool(
        factor_audit["global_psd_projection_relative_error"]
        <= preservation.full_covariance_functional_reconstruction_tolerance
    )
    finite_metrics = bool(
        np.all(np.isfinite(factor_metrics["sinr"]))
        and np.all(np.isfinite(actual_rate_bps))
        and np.isfinite(factor_sensing)
        and np.isfinite(final_power)
        and np.all(np.isfinite(xi_value))
        and factor_metrics.get(
            "relative_fairness_diagnostics_finite", False
        )
    )
    actual_hbf_rate_domain_valid = bool(
        factor_metrics.get("rate_domain_finite", False)
        and factor_metrics.get("rate_domain_positive_denominator", False)
        and factor_metrics.get("rate_domain_log2_argument_valid", False)
        and factor_metrics.get("rate_finite", False)
        and factor_metrics.get("rate_domain_valid", False)
        and np.all(np.isfinite(actual_rate_bps))
    )
    actual_hbf_q_metrics_finite = bool(
        all(
            value is None or np.isfinite(float(value))
            for field in ("q_abs_by_object", "q_rel_by_object")
            for value in factor_metrics.get(field, [])
        )
    )
    actual_hbf_sensing_valid = bool(
        factor_metrics.get("sensing_metric_valid", False)
        and np.isfinite(factor_sensing)
        and actual_hbf_q_metrics_finite
    )
    solver_status_valid = raw_status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
    if scaled_identity_stage2:
        v11_solver_contract_checks = {
            "cvxpy_status": solver_status_valid,
            "clarabel_status": str(
                stage2_audit.get("stage2_raw_solver_status", "")
            ).lower()
            in {"solved", "almostsolved"},
            "one_solver_invocation": int(
                stage2_audit.get("stage2_solver_invocations", 0)
            )
            == 1,
            "finite_primal_residual": np.isfinite(
                float(stage2_audit.get("stage2_raw_solver_primal_residual", np.nan))
            ),
            "finite_dual_residual": np.isfinite(
                float(stage2_audit.get("stage2_raw_solver_dual_residual", np.nan))
            ),
            "finite_primal_objective": np.isfinite(
                float(stage2_audit.get("stage2_raw_solver_objective_primal", np.nan))
            ),
            "finite_dual_objective": np.isfinite(
                float(stage2_audit.get("stage2_raw_solver_objective_dual", np.nan))
            ),
            "finite_mapped_objective": np.isfinite(
                float(stage2_audit.get("stage2_objective_mapping_original", np.nan))
            ),
            "no_retry_or_fallback": bool(
                not fallback_used and len(candidate_attempts) == 1
            ),
            "no_scs": bool(primary_stage2_solver == "CLARABEL"),
        }
    else:
        v11_solver_contract_checks = {
            "cvxpy_status": solver_status_valid,
            "one_solver_invocation": len(candidate_attempts) == 1,
            "one_candidate": bool(
                candidate_attempts
                and candidate_attempts[0].get("candidate_checked", False)
            ),
            "no_retry_or_fallback": bool(not fallback_used),
            "no_scs": bool(primary_stage2_solver == "CLARABEL"),
        }
    v11_solver_contract_valid = bool(all(v11_solver_contract_checks.values()))
    m3_certificate_consistent = bool(
        not certificate["available"] or certificate["valid"]
    )
    certificate_sensing = float(
        certificate["audit"]["m3_certificate_sensing_utility"]
    )
    dominance_tolerance = max(
        1.0e-8,
        1.0e-7
        * max(
            abs(covariance_sensing),
            abs(certificate_sensing) if np.isfinite(certificate_sensing) else 0.0,
            1.0,
        ),
    )
    m3_sensing_lower_bound_valid = bool(
        not certificate["valid"]
        or covariance_sensing + dominance_tolerance >= certificate_sensing
    )
    post_m3_sensing_lower_bound_valid = bool(
        not certificate["valid"]
        or factor_sensing + dominance_tolerance >= certificate_sensing
    )
    fd_upper_value = (
        np.nan if fd_upper_sensing_utility is None else float(fd_upper_sensing_utility)
    )
    fd_upper_tolerance = max(
        1.0e-8,
        1.0e-7 * max(abs(factor_sensing), abs(fd_upper_value) if np.isfinite(fd_upper_value) else 0.0, 1.0),
    )
    fd_upper_valid = bool(
        not fd_upper_comparable
        or (
            np.isfinite(fd_upper_value)
            and covariance_sensing <= fd_upper_value + fd_upper_tolerance
            and factor_sensing <= fd_upper_value + fd_upper_tolerance
        )
    )
    actual_hbf_fd_upper_valid = bool(
        not fd_upper_comparable
        or (
            np.isfinite(fd_upper_value)
            and factor_sensing <= fd_upper_value + fd_upper_tolerance
        )
    )
    if v11_actual_hbf_authority:
        if not v11_solver_contract_valid:
            status = "fixed_analog_full_covariance_numerical_failure"
        elif not factor_metrics.get(
            "relative_fairness_diagnostics_finite", False
        ) or not actual_hbf_q_metrics_finite:
            status = "post_factorization_relative_sensing_nonfinite"
        elif (
            not m3_certificate_consistent
            or not post_m3_sensing_lower_bound_valid
            or not actual_hbf_fd_upper_valid
        ):
            status = "fixed_analog_full_covariance_numerical_failure"
        elif not psd_projection_valid or not factorization_ok:
            status = "factorization_failed"
        elif not power_audit["power_accounting_finite"]:
            status = "post_factorization_power_accounting_nonfinite"
        elif not power_audit["physical_power_budget_valid"]:
            status = "post_factorization_physical_power_budget_failed"
        elif not power_audit["covariance_factor_power_consistency_valid"]:
            status = "post_factorization_covariance_power_consistency_failed"
        elif not post_gamma_ok:
            status = "post_factorization_gamma_failed"
        elif active_rate_target_fraction != 1.0:
            status = "post_factorization_active_rate_failed"
        elif not actual_hbf_rate_domain_valid:
            status = "post_factorization_rate_domain_failed"
        elif not actual_hbf_sensing_valid:
            status = "post_factorization_sensing_invalid"
        elif not sensing_quality_audit["actual_hbf_sensing_quality_valid"]:
            status = "post_factorization_sensing_quality_failed"
        elif not finite_metrics:
            status = "post_factorization_metrics_nonfinite"
        else:
            status = (
                "full_covariance_optimal"
                if raw_status == cp.OPTIMAL
                else "full_covariance_optimal_inaccurate"
            )
    elif not factor_metrics.get(
        "relative_fairness_diagnostics_finite", False
    ):
        status = "post_factorization_relative_sensing_nonfinite"
    elif (
        not m3_certificate_consistent
        or not m3_sensing_lower_bound_valid
        or not post_m3_sensing_lower_bound_valid
        or not fd_upper_valid
    ):
        status = "fixed_analog_full_covariance_numerical_failure"
    elif not psd_projection_valid or not factorization_ok:
        status = "factorization_failed"
    elif not power_audit["power_accounting_finite"]:
        status = "post_factorization_power_accounting_nonfinite"
    elif not power_audit["physical_power_budget_valid"]:
        status = "post_factorization_physical_power_budget_failed"
    elif not power_audit["covariance_factor_power_consistency_valid"]:
        status = "post_factorization_covariance_power_consistency_failed"
    elif (
        not post_constraint_ok
        or not post_gamma_ok
        or not maximum_slack_valid
        or not finite_metrics
    ):
        status = "post_factorization_gamma_failed"
    else:
        status = (
            "full_covariance_optimal"
            if raw_status == cp.OPTIMAL
            else "full_covariance_optimal_inaccurate"
        )

    audit = {
        **analog_audit,
        **lexicographic_audit,
        **factor_audit,
        **sensing_metric_audit,
        **decomposition_audit,
        **sensing_quality_audit,
        "algorithm_mode": FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE,
        "objective_semantics": "lexicographic_minimum_slack_then_sensing_first",
        "full_covariance_slack_penalty": None,
        "lambda_compact_deviation": preservation.lambda_compact_deviation,
        "compact_fd_used_as_regularizer": False,
        "compact_fd_available_for_analog_oracle": fd_factors is not None,
        "exact_power_constraint_uses_analog_gram": True,
        "solved_exact_power_w": solved_power,
        "provisional_covariance_C_BB": np.asarray(
            candidate.get("provisional_C_BB", C_BB), dtype=complex
        ),
        "provisional_covariance_S_BB": np.asarray(
            candidate.get("provisional_S_BB", S_BB), dtype=complex
        ),
        "realized_covariance_C_BB": C_BB,
        "realized_covariance_S_BB": S_BB,
        "provisional_covariance_power_w": provisional_candidate_power,
        "realized_covariance_power_w": solved_power,
        "realized_covariance_power_correction_w": (
            solved_power - provisional_candidate_power
        ),
        "reconciliation_factor": reconciliation_factor,
        "reconciliation_applied": False,
        **power_audit,
        "post_factorization_exact_power_w": final_power,
        "post_factorization_power_error_w": power_error,
        "power_budget_w": power_budget,
        "post_factorization_power_valid_deprecated": power_ok,
        "post_factorization_power_valid": power_ok,
        "post_factorization_constraint_valid": post_constraint_ok,
        "post_factorization_gamma_valid": post_gamma_ok,
        "gamma_required": gamma,
        "gamma_design": gamma_design,
        "gamma_guard_relative": preservation.full_covariance_gamma_guard_relative,
        "gamma_guard_absolute": preservation.full_covariance_gamma_guard_absolute,
        "raw_covariance_gamma_margin_w": covariance_gamma_margin_w,
        "raw_covariance_gamma_valid": raw_covariance_gamma_valid,
        "raw_covariance_gamma_fraction": raw_covariance_gamma_fraction,
        "provisional_covariance_gamma_valid": provisional_gamma_valid,
        "provisional_covariance_gamma_fraction": provisional_gamma_fraction,
        "provisional_covariance_sinr": provisional_candidate_metrics["sinr"],
        "provisional_covariance_rate_per_user_bps": (
            provisional_candidate_metrics["rate_per_user_bps"]
        ),
        "realized_covariance_sinr": covariance_metrics["sinr"],
        "realized_covariance_rate_per_user_bps": covariance_metrics[
            "rate_per_user_bps"
        ],
        "raw_covariance_sinr": (
            provisional_candidate_metrics["sinr"]
            if v11_actual_hbf_authority
            else covariance_metrics["sinr"]
        ),
        "raw_covariance_rate_per_user_bps": (
            provisional_candidate_metrics["rate_per_user_bps"]
            if v11_actual_hbf_authority
            else covariance_metrics["rate_per_user_bps"]
        ),
        "factorized_hbf_gamma_margin_w": factor_gamma_margin_w,
        "factorized_hbf_gamma_valid": factorized_hbf_gamma_valid,
        "factorized_hbf_gamma_fraction": factorized_hbf_gamma_fraction,
        "gamma_evaluation_status": "evaluated",
        "gamma_constraint_satisfaction": np.asarray(
            factorized_hbf_gamma_valid.T,
            dtype=bool,
        ),
        "scheduled_gamma_constraint_satisfaction_fraction": float(
            factorized_hbf_gamma_fraction
        ),
        "active_user_rate_target_satisfaction": rate_target_satisfaction,
        "active_user_rate_target_fraction": active_rate_target_fraction,
        "actual_hbf_rate_domain_valid": actual_hbf_rate_domain_valid,
        "actual_hbf_q_metrics_finite": actual_hbf_q_metrics_finite,
        "actual_hbf_sensing_valid": actual_hbf_sensing_valid,
        "rate_evaluation_status": "evaluated",
        "actual_rate_bps": actual_rate_bps,
        "target_rate_bps": rate_target,
        "rate_target_margin_bps": actual_rate_bps - rate_target,
        "normalized_constraint_margin": normalized_constraint_margin,
        "normalized_gamma_margin": normalized_gamma_margin,
        "post_factorization_covariance_reconstruction_valid": factorization_ok,
        "factorization_valid": factorization_ok,
        "factorization_evaluation_status": "evaluated",
        "psd_projection_valid": psd_projection_valid,
        "solver_status_valid": solver_status_valid,
        "v11_solver_contract_checks": v11_solver_contract_checks,
        "v11_solver_contract_valid": v11_solver_contract_valid,
        "m3_certificate_consistent": m3_certificate_consistent,
        "m3_sensing_lower_bound_valid": m3_sensing_lower_bound_valid,
        "m3_post_factorization_sensing_lower_bound_valid": (
            post_m3_sensing_lower_bound_valid
        ),
        "m3_sensing_dominance_tolerance": dominance_tolerance,
        "fd_upper_comparable": bool(fd_upper_comparable),
        "fd_upper_noncomparable_reason": (
            "" if fd_upper_comparable else str(fd_upper_noncomparable_reason)
        ),
        "fd_upper_sensing_utility": fd_upper_value,
        "fd_upper_sensing_valid": fd_upper_valid,
        "actual_hbf_fd_upper_sensing_valid": actual_hbf_fd_upper_valid,
        "fd_upper_sensing_tolerance": fd_upper_tolerance,
        "maximum_slack_valid": maximum_slack_valid,
        "finite_metrics": finite_metrics,
        "post_factorization_sensing_relative_error": sensing_error,
        "functional_desired_power_absolute_error_w": desired_absolute_error,
        "functional_desired_power_relative_error": desired_relative_error,
        "functional_interference_absolute_error_w": interference_absolute_error,
        "functional_interference_relative_error": interference_relative_error,
        "functional_gamma_margin_relative_error": gamma_margin_relative_error,
        "maximum_functional_desired_power_relative_error": (
            maximum_functional_desired_error
        ),
        "maximum_functional_interference_relative_error": (
            maximum_functional_interference_error
        ),
        "maximum_functional_gamma_margin_relative_error": (
            maximum_functional_gamma_margin_error
        ),
        "functional_sensing_utility_relative_error": sensing_error,
        "functional_exact_power_absolute_error_w": power_error,
        "covariance_sensing_utility": covariance_metrics[
            "weighted_sum_illumination"
        ],
        "realized_covariance_sensing_utility": covariance_metrics[
            "sensing_utility"
        ],
        "raw_covariance_sensing_utility": (
            provisional_candidate_metrics["sensing_utility"]
            if v11_actual_hbf_authority
            else covariance_metrics["weighted_sum_illumination"]
        ),
        "post_factorization_sensing_utility": factor_metrics[
            "weighted_sum_illumination"
        ],
        "factorized_hbf_sensing_utility": factor_metrics[
            "weighted_sum_illumination"
        ],
        "historical_sensing_utility_field_semantics": "sum_only_baseline",
        "sensing_evaluation_status": "evaluated",
        "communication_interference_w": factor_metrics[
            "communication_interference_w"
        ],
        "sinr": factor_metrics["sinr"],
        "constraint_margin_w": covariance_metrics["constraint_margin_w"],
        "xi": xi_value,
        "normalized_slack": zeta_value,
        "physical_slack_w": xi_value,
        "pair_scale_w": pair_scale_w,
        "maximum_normalized_slack": float(
            np.max(zeta_value.T[schedule.M_c], initial=0.0)
        ),
        "maximum_physical_slack_w": float(
            np.max(xi_value.T[schedule.M_c], initial=0.0)
        ),
        "total_normalized_slack": float(np.sum(zeta_value)),
        "total_physical_slack_w": float(np.sum(xi_value)),
        "fallback_used": fallback_used,
        "fallback_returned": bool(
            fallback_used and raw_status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
        ),
        "fallback_passed_raw_postchecks": bool(
            not fallback_used
            or raw_candidate_postcheck[
                "raw_stage2_candidate_passed_all_postchecks"
            ]
        ),
        "raw_metric_not_used_as_reward": True,
        "actual_hbf_metric_available": True,
        "stage2_covariance_authority": (
            "provisional"
            if v11_actual_hbf_authority
            else "legacy_raw_candidate_gate"
        ),
        "factorization_covariance_authority": (
            "realized_psd_covariance"
            if v11_actual_hbf_authority
            else "accepted_stage2_covariance"
        ),
        "final_metric_authority": "actual_hbf",
        "reward_authority": "actual_hbf_only",
        "actual_hbf_reward_authority_confirmed": bool(
            status
            in {"full_covariance_optimal", "full_covariance_optimal_inaccurate"}
        ),
        "hard_postchecks_all_passed": bool(
            (
                v11_actual_hbf_authority
                or raw_candidate_postcheck.get(
                    "hard_postchecks_all_passed", False
                )
            )
            and status in {
                "full_covariance_optimal",
                "full_covariance_optimal_inaccurate",
            }
        ),
        "actual_hbf_authoritative_acceptance_valid": bool(
            status
            in {"full_covariance_optimal", "full_covariance_optimal_inaccurate"}
        ),
        "raw_covariance_psd_advisory_only": bool(v11_actual_hbf_authority),
        "final_status": status,
        "full_covariance_stage1_status": stage1_status,
        "full_covariance_stage2_status": raw_status,
        "full_covariance_final_status": status,
        "post_factorization_status": (
            "ok" if factorization_ok else "failed"
        ),
        "actual_hbf_status": (
            "ok"
            if status
            in {"full_covariance_optimal", "full_covariance_optimal_inaccurate"}
            else "failed"
        ),
        "post_gamma_status": "ok" if post_gamma_ok else "failed",
        "post_rate_target_status": (
            "ok" if active_rate_target_fraction == 1.0 else "failed"
        ),
        "post_power_status": "ok" if power_ok else "failed",
        "power_evaluation_status": "evaluated",
        "physical_P_max": float(config.p_max),
        "FD_actual_used_power": power_budget,
        "compact_target_power": power_budget,
        "M4_power_budget": power_budget,
        "M4_power_budget_w": power_budget,
        "M4_covariance_power_before_factorization_w": solved_power,
        "M4_provisional_covariance_power_w": provisional_candidate_power,
        "M4_factor_power_after_factorization_w": final_power,
        "M4_reconciliation_factor": reconciliation_factor,
        "M4_final_power_w": final_power,
        "power_budget_source": "compact_fd_realized_target_power",
        "hbf_factorization_seconds": float(hbf_factorization_seconds),
        "actual_hbf_metric_seconds": float(actual_hbf_metric_seconds),
        "rate_domain_checks_seconds": float(
            covariance_metrics.get("rate_domain_checks_seconds", 0.0)
            + factor_metrics.get("rate_domain_checks_seconds", 0.0)
        ),
        "psd_postcheck_repair_seconds": float(
            candidate.get("audit", {}).get("psd_postcheck_repair_seconds", 0.0)
        ),
    }
    return FullCovarianceDigitalResult(
        digital_by_rb=digital,
        reconstruction=reconstruction,
        column_slices=slices,
        stream_map=stream_map,
        C_BB=C_BB,
        S_BB=S_BB,
        xi=xi_value,
        objective_value=(float(problem.value) if problem.value is not None else np.nan),
        status=status,
        audit=audit,
    )


def _gram_whitening_transform(
    gram: np.ndarray,
    *,
    relative_eigenvalue_floor: float,
) -> GramWhiteningTransform:
    matrix = _hermitian(np.asarray(gram, dtype=complex))
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Gram matrix must be square")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Gram matrix contains nonfinite values")
    relative_floor = float(relative_eigenvalue_floor)
    if not np.isfinite(relative_floor) or not 0.0 < relative_floor < 1.0:
        raise ValueError("relative Gram eigenvalue floor must be in (0, 1)")
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvectors = _deterministic_column_phase_normalization(eigenvectors)
    maximum = float(np.max(eigenvalues, initial=0.0))
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("Gram matrix has no positive eigenspace")
    threshold = maximum * relative_floor
    retained = eigenvalues > threshold
    if not np.any(retained):
        raise ValueError("Gram eigenvalue floor removed the entire positive eigenspace")
    positive_values = np.asarray(eigenvalues[retained], dtype=float)
    positive_vectors = np.asarray(eigenvectors[:, retained], dtype=complex)
    whitening = positive_vectors / np.sqrt(positive_values)[None, :]
    identity = np.eye(positive_values.size, dtype=complex)
    residual = float(
        np.linalg.norm(
            whitening.conjugate().T @ matrix @ whitening - identity,
            "fro",
        )
    )
    minimum_positive = float(np.min(positive_values))
    return GramWhiteningTransform(
        whitening=whitening,
        power_metric=identity,
        parameterization=GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        positive_eigenvectors=positive_vectors,
        positive_eigenvalues=positive_values,
        rank=int(positive_values.size),
        minimum_positive_eigenvalue=minimum_positive,
        maximum_eigenvalue=maximum,
        positive_subspace_condition_number=float(maximum / minimum_positive),
        residual=residual,
        eigenvalue_threshold=float(threshold),
    )


def _deterministic_column_phase_normalization(
    vectors: np.ndarray,
) -> np.ndarray:
    normalized = np.asarray(vectors, dtype=complex).copy()
    if normalized.ndim != 2:
        raise ValueError("basis vectors must be a matrix")
    for column_index in range(normalized.shape[1]):
        column = normalized[:, column_index]
        pivot_index = int(np.argmax(np.abs(column)))
        pivot = column[pivot_index]
        magnitude = float(np.abs(pivot))
        if not np.isfinite(magnitude) or magnitude <= 0.0:
            raise ValueError("basis vector has no finite nonzero pivot")
        normalized[:, column_index] *= np.conjugate(pivot / magnitude)
        normalized[pivot_index, column_index] = complex(magnitude, 0.0)
    return normalized


def _gram_orthonormal_transform(
    gram: np.ndarray,
    *,
    relative_eigenvalue_floor: float,
) -> GramWhiteningTransform:
    whitened = _gram_whitening_transform(
        gram,
        relative_eigenvalue_floor=relative_eigenvalue_floor,
    )
    basis = whitened.positive_eigenvectors
    power_metric = np.diag(whitened.positive_eigenvalues).astype(complex)
    matrix = _hermitian(np.asarray(gram, dtype=complex))
    residual = float(
        np.linalg.norm(
            basis.conjugate().T @ matrix @ basis - power_metric,
            "fro",
        )
    )
    return GramWhiteningTransform(
        whitening=basis,
        power_metric=power_metric,
        parameterization=GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        positive_eigenvectors=whitened.positive_eigenvectors,
        positive_eigenvalues=whitened.positive_eigenvalues,
        rank=whitened.rank,
        minimum_positive_eigenvalue=whitened.minimum_positive_eigenvalue,
        maximum_eigenvalue=whitened.maximum_eigenvalue,
        positive_subspace_condition_number=(
            whitened.positive_subspace_condition_number
        ),
        residual=residual,
        eigenvalue_threshold=whitened.eigenvalue_threshold,
    )


def _gram_identity_transform(
    gram: np.ndarray,
    *,
    relative_eigenvalue_floor: float,
) -> GramWhiteningTransform:
    matrix = _hermitian(np.asarray(gram, dtype=complex))
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Gram matrix must be square")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Gram matrix contains nonfinite values")
    relative_floor = float(relative_eigenvalue_floor)
    if not np.isfinite(relative_floor) or not 0.0 < relative_floor < 1.0:
        raise ValueError("relative Gram eigenvalue floor must be in (0, 1)")
    eigenvalues = np.linalg.eigvalsh(matrix)
    maximum = float(np.max(eigenvalues, initial=0.0))
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("Gram matrix has no positive eigenspace")
    threshold = maximum * relative_floor
    retained = eigenvalues > threshold
    if int(np.count_nonzero(retained)) != matrix.shape[0]:
        raise ValueError(
            "identity_zero_slack_not_applicable:"
            "Gram positive eigenspace is not the complete RF covariance space"
        )
    minimum_positive = float(np.min(eigenvalues))
    identity = np.eye(matrix.shape[0], dtype=complex)
    residual = float(
        np.linalg.norm(
            identity.conjugate().T @ matrix @ identity - matrix,
            "fro",
        )
    )
    return GramWhiteningTransform(
        whitening=identity,
        power_metric=matrix,
        parameterization=IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        positive_eigenvectors=identity,
        positive_eigenvalues=np.asarray(eigenvalues, dtype=float),
        rank=int(matrix.shape[0]),
        minimum_positive_eigenvalue=minimum_positive,
        maximum_eigenvalue=maximum,
        positive_subspace_condition_number=float(
            maximum / minimum_positive
        ),
        residual=residual,
        eigenvalue_threshold=float(threshold),
    )


def _rf_covariance_to_reduced(
    covariance: np.ndarray,
    transform: GramWhiteningTransform,
) -> np.ndarray:
    if (
        transform.parameterization
        == GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
    ):
        left_inverse = (
            np.sqrt(transform.positive_eigenvalues)[:, None]
            * transform.positive_eigenvectors.conjugate().T
        )
        return _hermitian(
            left_inverse
            @ np.asarray(covariance, dtype=complex)
            @ left_inverse.conjugate().T
        )
    basis = transform.basis
    basis_gram = _hermitian(basis.conjugate().T @ basis)
    left_inverse = np.linalg.solve(basis_gram, basis.conjugate().T)
    return _hermitian(
        left_inverse
        @ np.asarray(covariance, dtype=complex)
        @ left_inverse.conjugate().T
    )


def _rf_covariance_to_whitened(
    covariance: np.ndarray,
    transform: GramWhiteningTransform,
) -> np.ndarray:
    return _rf_covariance_to_reduced(covariance, transform)


def _gram_whitening_construction_audit(
    transforms: list[GramWhiteningTransform],
    *,
    residual_tolerance: float,
    condition_warning: float,
) -> dict[str, Any]:
    residuals = [float(transform.residual) for transform in transforms]
    conditions = [
        float(transform.positive_subspace_condition_number)
        for transform in transforms
    ]
    tolerance = float(residual_tolerance)
    basis_orthogonality_residuals = [
        float(
            np.linalg.norm(
                transform.basis.conjugate().T @ transform.basis
                - np.eye(transform.rank, dtype=complex),
                "fro",
            )
        )
        for transform in transforms
    ]
    cluster_sizes = [
        _eigenvalue_cluster_sizes(transform.positive_eigenvalues)
        for transform in transforms
    ]
    return {
        "gram_coordinate_parameterization": [
            transform.parameterization for transform in transforms
        ],
        "gram_basis_hash_by_rb": [
            _array_hash(transform.basis) for transform in transforms
        ],
        "gram_power_metric_hash_by_rb": [
            _array_hash(transform.power_metric) for transform in transforms
        ],
        "gram_retained_eigenvalues_by_rb": [
            np.asarray(transform.positive_eigenvalues, dtype=float).tolist()
            for transform in transforms
        ],
        "gram_retained_eigenvalue_cluster_sizes_by_rb": cluster_sizes,
        "gram_largest_eigenvalue_cluster_by_rb": [
            max(sizes, default=0) for sizes in cluster_sizes
        ],
        "gram_rank": [int(transform.rank) for transform in transforms],
        "gram_discarded_mode_count_by_rb": [
            int(transform.basis.shape[0] - transform.rank)
            for transform in transforms
        ],
        "gram_basis_frobenius_norm_by_rb": [
            float(np.linalg.norm(transform.basis, "fro"))
            for transform in transforms
        ],
        "gram_basis_spectral_norm_by_rb": [
            float(np.linalg.norm(transform.basis, 2))
            for transform in transforms
        ],
        "gram_basis_orthogonality_residual_by_rb": (
            basis_orthogonality_residuals
        ),
        "gram_min_positive_eigenvalue": [
            float(transform.minimum_positive_eigenvalue)
            for transform in transforms
        ],
        "gram_max_eigenvalue": [
            float(transform.maximum_eigenvalue) for transform in transforms
        ],
        "gram_condition_number_positive_subspace": conditions,
        "gram_eigenvalue_threshold": [
            float(transform.eigenvalue_threshold) for transform in transforms
        ],
        "gram_whitening_residual": residuals,
        "gram_coordinate_metric_residual": residuals,
        "gram_whitening_residual_tolerance": tolerance,
        "gram_whitening_valid_by_rb": [
            bool(np.isfinite(value) and value <= tolerance) for value in residuals
        ],
        "gram_whitening_valid_every_rb": bool(
            residuals
            and all(np.isfinite(value) and value <= tolerance for value in residuals)
        ),
        "gram_condition_warning_threshold": float(condition_warning),
        "gram_condition_warning_by_rb": [
            bool(value > float(condition_warning)) for value in conditions
        ],
        "gram_arbitrary_diagonal_loading_used": False,
        "gram_full_inverse_used": False,
        "gram_positive_eigenspace_only": True,
        "gram_inverse_square_root_used_by_rb": [
            transform.parameterization
            == GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
            for transform in transforms
        ],
        "gram_orthonormal_basis_used_by_rb": [
            transform.parameterization
            == GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION
            for transform in transforms
        ],
        "gram_identity_basis_used_by_rb": [
            transform.parameterization
            in {
                IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
                SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            }
            for transform in transforms
        ],
        "gram_deterministic_eigenvector_phase_normalization_by_rb": [
            transform.parameterization
            in {
                GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
                GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            }
            for transform in transforms
        ],
    }


def _eigenvalue_cluster_sizes(
    values: np.ndarray,
    *,
    relative_tolerance: float = 1.0e-12,
) -> list[int]:
    eigenvalues = np.sort(np.asarray(values, dtype=float))
    if eigenvalues.size == 0:
        return []
    scale = max(float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny)
    absolute_tolerance = float(relative_tolerance) * scale
    clusters: list[int] = []
    cluster_size = 1
    for previous, current in zip(eigenvalues[:-1], eigenvalues[1:]):
        if abs(float(current - previous)) <= absolute_tolerance:
            cluster_size += 1
        else:
            clusters.append(cluster_size)
            cluster_size = 1
    clusters.append(cluster_size)
    return clusters


def _stage2_rate_constraint_coverage(
    *,
    schedule: ScheduleAction,
    gamma_design: np.ndarray,
    rate_target_bps: np.ndarray,
    config: SystemConfig,
) -> dict[str, Any]:
    scheduled = np.asarray(schedule.M_c, dtype=bool)
    guaranteed_rate_domain = evaluate_sinr_rate_domain(
        np.asarray(gamma_design, dtype=float).T,
        scheduled,
        float(config.rb_bandwidth),
    )
    if not guaranteed_rate_domain.valid:
        raise ValueError(
            "gamma_design is outside the finite positive rate domain: "
            f"{guaranteed_rate_domain.first_failure}"
        )
    guaranteed_user_rate = guaranteed_rate_domain.rate_per_user_bps
    active_users = np.any(scheduled, axis=0)
    target = np.asarray(rate_target_bps, dtype=float)
    represented = np.ones(config.num_users, dtype=bool)
    represented[active_users] = (
        guaranteed_user_rate[active_users] + float(config.epsilon)
        >= target[active_users]
    )
    return {
        "stage2_active_user_rate_constraint_representation": (
            "implied_by_explicit_scheduled_pair_gamma_constraints"
        ),
        "stage2_guaranteed_rate_from_explicit_gamma_bps": guaranteed_user_rate,
        "stage2_active_user_rate_constraint_represented_by_user": represented,
        "all_active_user_rate_constraints_represented": bool(
            np.all(represented[active_users])
        ),
    }


def _build_gram_whitened_stage2(
    *,
    transforms: list[GramWhiteningTransform],
    effective_comm: np.ndarray,
    effective_sensing: np.ndarray,
    schedule: ScheduleAction,
    config: SystemConfig,
    gamma_design: np.ndarray,
    gamma_constraint_scale_w: np.ndarray,
    weights: np.ndarray,
    power_budget: float,
    certificate: dict[str, Any],
) -> dict[str, Any]:
    constraints: list[cp.Constraint] = []
    psd_constraints: list[cp.Constraint] = []
    communication_constraints: list[cp.Constraint] = []
    communication_margin_expressions: dict[tuple[int, int], cp.Expression] = {}
    C_vars: list[dict[int, cp.Variable]] = []
    S_vars: list[cp.Variable] = []
    power_terms: list[cp.Expression] = []
    sensing_terms_by_object: list[list[cp.Expression]] = [
        [] for _ in range(config.num_objects)
    ]
    sensing_coefficient_spectral_norm_by_object_rb = np.zeros(
        (config.num_objects, config.num_rb), dtype=float
    )
    warm_start_values_accepted = False
    for b, transform in enumerate(transforms):
        rank = transform.rank
        W_b = transform.whitening
        S_b = cp.Variable((rank, rank), hermitian=True, name=f"X_S_{b}")
        S_vars.append(S_b)
        psd_constraint = S_b >> 0
        psd_constraints.append(psd_constraint)
        constraints.append(psd_constraint)
        C_by_user: dict[int, cp.Variable] = {}
        R_X_b: cp.Expression = S_b
        for k in np.flatnonzero(schedule.M_c[b]):
            C_kb = cp.Variable(
                (rank, rank), hermitian=True, name=f"X_C_{int(k)}_{b}"
            )
            C_by_user[int(k)] = C_kb
            psd_constraint = C_kb >> 0
            psd_constraints.append(psd_constraint)
            constraints.append(psd_constraint)
            R_X_b = R_X_b + C_kb
        C_vars.append(C_by_user)
        if (
            transform.parameterization
            == GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ):
            power_terms.append(cp.real(cp.trace(R_X_b)))
        else:
            power_terms.append(
                cp.real(cp.trace(transform.power_metric @ R_X_b))
            )

        for k in np.flatnonzero(schedule.M_c[b]):
            h_eff = effective_comm[int(k), b]
            H_eff = np.outer(h_eff, h_eff.conjugate())
            H_tilde = _hermitian(W_b.conjugate().T @ H_eff @ W_b)
            desired = cp.real(cp.trace(H_tilde @ C_by_user[int(k)]))
            inter_terms = [
                cp.real(cp.trace(H_tilde @ C_other))
                for other, C_other in C_by_user.items()
                if other != int(k)
            ]
            communication_interference = sum(inter_terms) if inter_terms else 0.0
            sensing_interference = cp.real(cp.trace(H_tilde @ S_b))
            physical_margin = desired - gamma_design[int(k), b] * (
                communication_interference
                + sensing_interference
                + float(config.noise_power_comm[int(k)])
            )
            normalized_margin = (
                physical_margin / gamma_constraint_scale_w[int(k), b]
            )
            communication_margin_expressions[(int(k), b)] = normalized_margin
            communication_constraint = normalized_margin >= 0.0
            communication_constraints.append(communication_constraint)
            constraints.append(communication_constraint)

        for u in np.flatnonzero(schedule.M_s[b]):
            a_eff = effective_sensing[int(u), b]
            A_eff = np.outer(a_eff, a_eff.conjugate())
            A_tilde = _hermitian(W_b.conjugate().T @ A_eff @ W_b)
            sensing_coefficient_spectral_norm_by_object_rb[int(u), b] = float(
                weights[int(u), b] * np.linalg.norm(A_tilde, ord=2)
            )
            sensing_terms_by_object[int(u)].append(
                weights[int(u), b] * cp.real(cp.trace(A_tilde @ R_X_b))
            )
    power_expression = sum(power_terms)
    power_constraint = power_expression <= float(power_budget)
    constraints.append(power_constraint)
    if certificate["available"]:
        try:
            for b, transform in enumerate(transforms):
                S_vars[b].value = _rf_covariance_to_whitened(
                    certificate["S_BB"][b], transform
                )
                for k, variable in C_vars[b].items():
                    variable.value = _rf_covariance_to_whitened(
                        certificate["C_BB"][int(k), b], transform
                    )
            warm_start_values_accepted = True
        except (TypeError, ValueError):
            warm_start_values_accepted = False
    return {
        "constraints": constraints,
        "psd_constraints": psd_constraints,
        "communication_constraints": communication_constraints,
        "communication_margin_expressions": communication_margin_expressions,
        "power_expression": power_expression,
        "power_constraint": power_constraint,
        "C_vars": C_vars,
        "S_vars": S_vars,
        "sensing_by_object": [
            sum(terms) if terms else 0.0 for terms in sensing_terms_by_object
        ],
        "sensing_coefficient_spectral_norm_by_object_rb": (
            sensing_coefficient_spectral_norm_by_object_rb
        ),
        "construction_audit": {
            "stage2_whitened_psd_cone_dimensions": [
                int(transform.rank) for transform in transforms
            ],
            "stage2_whitened_communication_covariance_variable_count": int(
                np.count_nonzero(schedule.M_c)
            ),
            "stage2_whitened_sensing_covariance_variable_count": int(
                config.num_rb
            ),
            "stage2_whitened_warm_start_values_accepted": (
                warm_start_values_accepted
            ),
            "stage2_schedule_zero_constraints_structural": True,
            "stage2_covariance_variable_scaling": (
                "physical_whitened_power_coordinates"
                if all(
                    transform.parameterization
                    == GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
                    for transform in transforms
                )
                else (
                    "orthonormal_positive_gram_subspace_coordinates"
                    if all(
                        transform.parameterization
                        == GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION
                        for transform in transforms
                    )
                    else "identity_rf_covariance_coordinates"
                )
            ),
            "stage2_power_metric_by_rb": [
                transform.power_metric for transform in transforms
            ],
        },
    }


def _extract_whitened_covariance_values(
    *,
    whitened_stage2: dict[str, Any],
    transforms: list[GramWhiteningTransform],
    config: SystemConfig,
) -> dict[str, Any]:
    r_count = config.num_rf_chains
    C_BB = np.zeros(
        (config.num_users, config.num_rb, r_count, r_count), dtype=complex
    )
    S_BB = np.zeros((config.num_rb, r_count, r_count), dtype=complex)
    C_X: list[dict[int, np.ndarray]] = []
    S_X: list[np.ndarray] = []
    for b, transform in enumerate(transforms):
        W_b = transform.whitening
        by_user: dict[int, np.ndarray] = {}
        for k, variable in whitened_stage2["C_vars"][b].items():
            if variable.value is None:
                return {
                    "available": False,
                    "failure_reason": "missing_phase1_communication_covariance",
                }
            value = _hermitian(np.asarray(variable.value, dtype=complex))
            by_user[int(k)] = value
            C_BB[int(k), b] = _hermitian(
                W_b @ value @ W_b.conjugate().T
            )
        sensing_variable = whitened_stage2["S_vars"][b]
        if sensing_variable.value is None:
            return {
                "available": False,
                "failure_reason": "missing_phase1_sensing_covariance",
            }
        sensing_value = _hermitian(
            np.asarray(sensing_variable.value, dtype=complex)
        )
        S_BB[b] = _hermitian(
            W_b @ sensing_value @ W_b.conjugate().T
        )
        C_X.append(by_user)
        S_X.append(sensing_value)
    return {
        "available": True,
        "failure_reason": "",
        "C_X": C_X,
        "S_X": S_X,
        "C_BB": C_BB,
        "S_BB": S_BB,
    }


def _snapshot_problem_variables(problem: cp.Problem) -> dict[int, np.ndarray | None]:
    return {
        int(variable.id): (
            None
            if variable.value is None
            else np.asarray(variable.value).copy()
        )
        for variable in problem.variables()
    }


def _restore_problem_variables(
    problem: cp.Problem, snapshot: dict[int, np.ndarray | None]
) -> None:
    for variable in problem.variables():
        value = snapshot.get(int(variable.id))
        variable.value = None if value is None else value.copy()


def _phase1_nonnegative_values(
    value: Any,
    *,
    tolerance: float,
    name: str,
) -> tuple[np.ndarray, bool]:
    array = np.asarray(value, dtype=float)
    finite = bool(np.all(np.isfinite(array)))
    materially_negative = bool(finite and np.any(array < -float(tolerance)))
    repaired = np.where(
        np.logical_and(array < 0.0, array >= -float(tolerance)), 0.0, array
    )
    if not finite or materially_negative:
        raise ValueError(f"{name} contains an invalid Phase-I slack value")
    return repaired, bool(np.any(array < 0.0))


def _solve_phase1_with_recovery(
    problem: cp.Problem,
    preservation: HBFCommunicationPreservationConfig,
    *,
    phase: str,
    evaluate_candidate: Any,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    primary = str(preservation.repair_solver)
    fallback = str(preservation.full_covariance_fallback_solver)
    sequence: list[tuple[str, str, bool]] = [
        (f"{phase}_warm_primary", primary, True),
        (f"{phase}_cold_primary", primary, False),
    ]
    if (
        preservation.full_covariance_fallback_on_numerical_error
        and fallback
        and fallback != primary
        and fallback in cp.installed_solvers()
    ):
        sequence.append((f"{phase}_cold_fallback", fallback, False))
    attempts: list[dict[str, Any]] = []
    for attempt_name, solver, warm_start in sequence:
        if not warm_start:
            for variable in problem.variables():
                variable.value = None
        started = time.perf_counter()
        exception = ""
        try:
            solve_problem_with_advisory_capture(
                problem,
                solver=solver,
                warm_start=warm_start,
                phase=phase,
                attempt_identifier=attempt_name,
                solve_kwargs=_solver_options(preservation, solver),
            )
        except BaseException as exc:
            _reraise_control_flow_exception(exc)
            status = "exception"
            exception = f"{type(exc).__name__}: {exc}"
            candidate = None
        else:
            status = str(problem.status).strip().lower()
            candidate = (
                evaluate_candidate()
                if status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
                else None
            )
        runtime = time.perf_counter() - started
        details = (
            _solver_audit(problem, runtime, prefix="phase1_")
            if not exception
            else {}
        )
        attempts.append(
            {
                "phase": phase,
                "attempt_name": attempt_name,
                "solver": solver,
                "warm_start": warm_start,
                "status": status,
                "exception": exception,
                "runtime_s": float(runtime),
                "iterations": details.get("phase1_solver_iterations"),
                "objective": (
                    None if problem.value is None else float(problem.value)
                ),
                "candidate_available": candidate is not None,
                "candidate_trustworthy": bool(
                    candidate is not None and candidate.get("trustworthy", False)
                ),
                "first_failed_invariant": (
                    "solver_status"
                    if candidate is None
                    else candidate.get("first_failed_invariant", "")
                ),
                "candidate": candidate,
            }
        )
        if candidate is not None and candidate.get("trustworthy", False):
            return candidate, attempts
    return None, attempts


def _gram_whitened_candidate_audit(
    *,
    transforms: list[GramWhiteningTransform],
    C_X: list[dict[int, np.ndarray]],
    S_X: list[np.ndarray],
    C_BB: np.ndarray,
    S_BB: np.ndarray,
    gram_by_rb: np.ndarray,
    effective_comm: np.ndarray,
    effective_sensing: np.ndarray,
    schedule: ScheduleAction,
    config: SystemConfig,
    gamma: np.ndarray,
    gamma_design: np.ndarray,
    gamma_constraint_scale_w: np.ndarray,
    rate_target_bps: np.ndarray,
    weights: np.ndarray,
    power_budget: float,
    preservation: HBFCommunicationPreservationConfig,
) -> dict[str, Any]:
    per_rb_x_power: list[float] = []
    per_rb_rf_power: list[float] = []
    power_identity_residuals: list[float] = []
    minimum_x_eigenvalues: list[float] = []
    x_psd_tolerances: list[float] = []
    maximum_hermitian_residual = 0.0
    desired = np.zeros((config.num_users, config.num_rb), dtype=float)
    interference = np.zeros_like(desired)
    desired_complex = np.zeros((config.num_rb, config.num_users), dtype=complex)
    communication_interference_complex = np.zeros_like(desired_complex)
    sensing_interference_complex = np.zeros_like(desired_complex)
    sinr = np.full((config.num_rb, config.num_users), np.nan, dtype=float)
    design_margin_normalized = np.zeros_like(desired)
    pair_illumination = np.zeros((config.num_objects, config.num_rb), dtype=float)
    communication_trace_residuals: list[float] = []
    sensing_trace_residuals: list[float] = []
    psd_diagnostics = _covariance_psd_diagnostics(
        communication_by_rb=C_X,
        sensing_by_rb=S_X,
        preservation=preservation,
    )

    for b, transform in enumerate(transforms):
        W_b = transform.whitening
        R_X = _hermitian(S_X[b] + sum(C_X[b].values(), start=np.zeros_like(S_X[b])))
        R_BB = _hermitian(S_BB[b] + np.sum(C_BB[:, b], axis=0))
        if (
            transform.parameterization
            == GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ):
            x_power = float(np.real(np.trace(R_X)))
        else:
            x_power = float(
                np.real(np.trace(transform.power_metric @ R_X))
            )
        rf_power = float(np.real(np.trace(gram_by_rb[b] @ R_BB)))
        per_rb_x_power.append(x_power)
        per_rb_rf_power.append(rf_power)
        power_identity_residuals.append(abs(rf_power - x_power))
        for matrix in [S_X[b], *C_X[b].values()]:
            hermitian = _hermitian(matrix)
            maximum_hermitian_residual = max(
                maximum_hermitian_residual,
                float(np.linalg.norm(matrix - matrix.conjugate().T, "fro")),
            )
            eigenvalues = np.linalg.eigvalsh(hermitian)
            scale = max(float(np.max(eigenvalues, initial=0.0)), 0.0)
            tolerance = max(
                preservation.full_covariance_negative_eigenvalue_absolute_tolerance,
                preservation.full_covariance_negative_eigenvalue_relative_tolerance
                * scale,
                np.finfo(float).eps * matrix.shape[0] * max(scale, 1.0),
            )
            minimum_x_eigenvalues.append(
                float(np.min(eigenvalues, initial=0.0))
            )
            x_psd_tolerances.append(float(tolerance))

        for k in np.flatnonzero(schedule.M_c[b]):
            h_eff = effective_comm[int(k), b]
            H_eff = np.outer(h_eff, h_eff.conjugate())
            H_tilde = _hermitian(W_b.conjugate().T @ H_eff @ W_b)
            desired_value = float(
                np.real(np.trace(H_tilde @ C_X[b][int(k)]))
            )
            desired_trace = np.trace(H_tilde @ C_X[b][int(k)])
            communication_trace = sum(
                (
                    np.trace(H_tilde @ C_other)
                    for other, C_other in C_X[b].items()
                    if other != int(k)
                ),
                start=0.0j,
            )
            sensing_trace = np.trace(H_tilde @ S_X[b])
            interference_value = float(
                np.real(communication_trace + sensing_trace)
            )
            desired[int(k), b] = desired_value
            interference[int(k), b] = interference_value
            desired_complex[b, int(k)] = desired_trace
            communication_interference_complex[b, int(k)] = communication_trace
            sensing_interference_complex[b, int(k)] = sensing_trace
            denominator = interference_value + float(config.noise_power_comm[int(k)])
            design_margin_normalized[int(k), b] = (
                desired_value - gamma_design[int(k), b] * denominator
            ) / gamma_constraint_scale_w[int(k), b]
            original_desired = np.vdot(
                h_eff, C_BB[int(k), b] @ h_eff
            )
            original_interference = np.vdot(h_eff, S_BB[b] @ h_eff) + sum(
                (
                    np.vdot(h_eff, C_BB[other, b] @ h_eff)
                    for other in C_X[b]
                    if other != int(k)
                ),
                start=0.0j,
            )
            communication_trace_residuals.extend(
                [
                    abs(desired_value - original_desired),
                    abs(interference_value - original_interference),
                ]
            )

        for u in np.flatnonzero(schedule.M_s[b]):
            a_eff = effective_sensing[int(u), b]
            A_eff = np.outer(a_eff, a_eff.conjugate())
            A_tilde = _hermitian(W_b.conjugate().T @ A_eff @ W_b)
            transformed_value = float(np.real(np.trace(A_tilde @ R_X)))
            original_value = np.vdot(a_eff, R_BB @ a_eff)
            pair_illumination[int(u), b] = transformed_value
            sensing_trace_residuals.append(abs(transformed_value - original_value))

    total_x_power = float(np.sum(per_rb_x_power))
    power_tolerance = (
        preservation.full_covariance_physical_budget_abs_tolerance_w
        + preservation.full_covariance_physical_budget_rel_tolerance
        * max(float(power_budget), preservation.full_covariance_power_scale_floor_w)
    )
    identity_tolerances = [
        preservation.m4_gram_power_identity_tolerance * max(abs(value), 1.0)
        for value in per_rb_x_power
    ]
    trace_scale = max(
        1.0,
        max((abs(value) for value in per_rb_x_power), default=0.0),
    )
    trace_tolerance = preservation.m4_gram_power_identity_tolerance * trace_scale
    scheduled = np.asarray(schedule.M_c, dtype=bool)
    active_users = np.any(scheduled, axis=0)
    structural_checks = {
        "finite": bool(
            np.all(np.isfinite(C_BB))
            and np.all(np.isfinite(S_BB))
            and np.all(np.isfinite(per_rb_x_power))
            and np.all(np.isfinite(desired))
            and np.all(np.isfinite(interference))
            and np.all(np.isfinite(pair_illumination))
        ),
        "hermitian": bool(
            maximum_hermitian_residual
            <= preservation.full_covariance_negative_eigenvalue_absolute_tolerance
        ),
        "psd_within_tolerance": bool(
            all(
                minimum >= -tolerance
                for minimum, tolerance in zip(
                    minimum_x_eigenvalues, x_psd_tolerances
                )
            )
        ),
        "gram_whitening_residual": bool(
            all(
                transform.residual
                <= preservation.m4_gram_whitening_residual_tolerance
                for transform in transforms
            )
        ),
        "gram_whitening_power_identity": bool(
            all(
                residual <= tolerance
                for residual, tolerance in zip(
                    power_identity_residuals, identity_tolerances
                )
            )
        ),
        "physical_power": bool(total_x_power <= float(power_budget) + power_tolerance),
        "communication_trace_equivalence": bool(
            max(communication_trace_residuals, default=0.0) <= trace_tolerance
        ),
        "sensing_trace_equivalence": bool(
            max(sensing_trace_residuals, default=0.0) <= trace_tolerance
        ),
    }
    rate_domain = None
    gamma_valid = np.ones_like(gamma, dtype=bool)
    rate_valid = np.ones(config.num_users, dtype=bool)
    rates = np.full(config.num_users, np.nan, dtype=float)
    if all(structural_checks.values()):
        rate_domain = evaluate_rate_domain(
            desired_complex,
            communication_interference_complex,
            sensing_interference_complex,
            np.asarray(config.noise_power_comm, dtype=float),
            scheduled,
            float(config.rb_bandwidth),
        )
        sinr = rate_domain.sinr
        rates = rate_domain.rate_per_user_bps
        gamma_epsilon = np.finfo(float).eps * np.maximum(gamma, 1.0)
        gamma_valid.T[scheduled] = (
            sinr[scheduled] + gamma_epsilon.T[scheduled] >= gamma.T[scheduled]
        )
        rate_valid[active_users] = (
            rates[active_users] + float(config.epsilon)
            >= np.asarray(rate_target_bps, dtype=float)[active_users]
        )
    checks = {
        **structural_checks,
        "rate_domain_finite": bool(
            rate_domain is None or rate_domain.rate_domain_finite
        ),
        "rate_domain_positive_denominator": bool(
            rate_domain is None or rate_domain.rate_domain_positive_denominator
        ),
        "rate_domain_log2_argument_valid": bool(
            rate_domain is None or rate_domain.rate_domain_log2_argument_valid
        ),
        "rate_finite": bool(rate_domain is None or rate_domain.rate_finite),
        "hard_design_gamma": bool(
            rate_domain is None
            or np.min(design_margin_normalized.T[scheduled], initial=0.0)
            >= -preservation.full_covariance_post_constraint_normalized_tolerance
        ),
        "scheduled_pair_gamma": bool(
            rate_domain is None or (
                rate_domain.valid and np.all(gamma_valid.T[scheduled])
            )
        ),
        "active_user_rate_targets": bool(
            rate_domain is None or (
                rate_domain.valid and np.all(rate_valid[active_users])
            )
        ),
        "sensing_finite": bool(
            np.all(np.isfinite(pair_illumination))
            and np.all(np.isfinite(np.asarray(weights, dtype=float)))
        ),
    }
    failures = [name for name, valid in checks.items() if not valid]
    return {
        "whitened_stage2_candidate_postcheck_checks": checks,
        "whitened_stage2_candidate_postcheck_failures": failures,
        "whitened_stage2_candidate_failure_reason": ",".join(failures),
        "whitened_stage2_candidate_passed_all_postchecks": not failures,
        "whitened_stage2_candidate_minimum_eigenvalue": min(
            minimum_x_eigenvalues, default=0.0
        ),
        "whitened_stage2_candidate_psd_diagnostics_by_block": (
            psd_diagnostics
        ),
        "whitened_stage2_candidate_first_psd_violation": next(
            (
                row
                for row in psd_diagnostics
                if not row["psd_within_acceptance_tolerance"]
            ),
            None,
        ),
        "whitened_stage2_candidate_minimum_design_margin": float(
            np.min(design_margin_normalized.T[scheduled], initial=0.0)
        ),
        "whitened_stage2_candidate_gamma_fraction": float(
            np.mean(gamma_valid.T[scheduled]) if np.any(scheduled) else 1.0
        ),
        "whitened_stage2_candidate_active_user_rate_fraction": float(
            np.mean(rate_valid[active_users]) if np.any(active_users) else 1.0
        ),
        "whitened_stage2_candidate_rate_per_user_bps": rates,
        "whitened_stage2_rate_domain_evaluation_status": (
            "evaluated"
            if rate_domain is not None
            else "not_evaluated_due_to_structural_candidate_failure"
        ),
        "whitened_stage2_rate_domain_audit": (
            None if rate_domain is None else rate_domain.audit()
        ),
        "whitened_stage2_candidate_total_power_w": total_x_power,
        "gram_whitening_power_identity_residual": power_identity_residuals,
        "gram_whitening_power_identity_tolerance": identity_tolerances,
        "gram_whitening_power_identity_valid_by_rb": [
            bool(residual <= tolerance)
            for residual, tolerance in zip(
                power_identity_residuals, identity_tolerances
            )
        ],
        "gram_whitening_power_identity_valid_every_rb": bool(
            checks["gram_whitening_power_identity"]
        ),
        "gram_whitening_communication_trace_residual": max(
            communication_trace_residuals, default=0.0
        ),
        "gram_whitening_sensing_trace_residual": max(
            sensing_trace_residuals, default=0.0
        ),
        "gram_whitening_trace_equivalence_tolerance": trace_tolerance,
        "gram_whitened_power_by_rb_w": per_rb_x_power,
        "gram_reduced_metric_power_by_rb_w": per_rb_x_power,
        "reconstructed_rf_power_by_rb_w": per_rb_rf_power,
    }


def factorize_full_covariances(
    analog_by_rb: np.ndarray,
    C_BB: np.ndarray,
    S_BB: np.ndarray,
    schedule: ScheduleAction,
    *,
    absolute_tolerance: float,
    relative_tolerance: float,
    negative_absolute_tolerance: float | None = None,
    negative_relative_tolerance: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, slice], list[dict[str, Any]], dict[str, Any]]:
    analog = np.asarray(analog_by_rb, dtype=complex)
    C = np.asarray(C_BB, dtype=complex)
    S = np.asarray(S_BB, dtype=complex)
    k_count, b_count, r_count, _ = C.shape
    factors: dict[tuple[str, int], np.ndarray] = {}
    diagnostics: list[dict[str, Any]] = []
    widths = {f"user_{k}": 0 for k in range(k_count)}
    widths["sensing"] = 0
    negative_abs = (
        float(absolute_tolerance)
        if negative_absolute_tolerance is None
        else float(negative_absolute_tolerance)
    )
    negative_rel = (
        float(relative_tolerance)
        if negative_relative_tolerance is None
        else float(negative_relative_tolerance)
    )
    for b in range(b_count):
        for k in range(k_count):
            label = f"user_{k}"
            factor, row = _psd_factor_all_modes(
                C[k, b],
                absolute_tolerance,
                relative_tolerance,
                negative_abs,
                negative_rel,
            )
            factors[(label, b)] = factor
            widths[label] = max(widths[label], factor.shape[1])
            diagnostics.append(
                {"rb": b, "kind": "communication", "index": k, **row}
            )
        factor, row = _psd_factor_all_modes(
            S[b],
            absolute_tolerance,
            relative_tolerance,
            negative_abs,
            negative_rel,
        )
        factors[("sensing", b)] = factor
        widths["sensing"] = max(widths["sensing"], factor.shape[1])
        diagnostics.append({"rb": b, "kind": "sensing", "index": -1, **row})

    slices: dict[str, slice] = {}
    cursor = 0
    for label in [*(f"user_{k}" for k in range(k_count)), "sensing"]:
        slices[label] = slice(cursor, cursor + widths[label])
        cursor += widths[label]
    digital = np.zeros((b_count, r_count, cursor), dtype=complex)
    stream_map: list[dict[str, Any]] = []
    for b in range(b_count):
        for k in range(k_count):
            label = f"user_{k}"
            factor = factors[(label, b)]
            target = slices[label]
            digital[b, :, target.start : target.start + factor.shape[1]] = factor
            stream_map.append(
                {
                    "rb": b,
                    "stream_type": "communication",
                    "user_or_object_id": k,
                    "scheduled": bool(schedule.M_c[b, k]),
                    "factor_column_range": [target.start, target.stop],
                    "retained_rank": factor.shape[1],
                }
            )
        factor = factors[("sensing", b)]
        target = slices["sensing"]
        digital[b, :, target.start : target.start + factor.shape[1]] = factor
        objects = np.flatnonzero(schedule.M_s[b])
        stream_map.append(
            {
                "rb": b,
                "stream_type": "sensing",
                "user_or_object_id": int(objects[0]) if objects.size else -1,
                "scheduled": bool(objects.size),
                "factor_column_range": [target.start, target.stop],
                "retained_rank": factor.shape[1],
            }
        )
    reconstruction = np.einsum("bnr,brs->bns", analog, digital)
    maximum_error = max(
        (float(row["factorization_relative_error"]) for row in diagnostics),
        default=0.0,
    )
    global_psd_projection_absolute_error = float(
        np.sqrt(
            sum(float(row["psd_projection_absolute_error"]) ** 2 for row in diagnostics)
        )
    )
    global_raw_norm = float(
        np.sqrt(sum(float(row["raw_frobenius_norm"]) ** 2 for row in diagnostics))
    )
    global_factorization_absolute_error = float(
        np.sqrt(
            sum(float(row["factorization_absolute_error"]) ** 2 for row in diagnostics)
        )
    )
    global_psd_norm = float(
        np.sqrt(sum(float(row["psd_frobenius_norm"]) ** 2 for row in diagnostics))
    )
    audit = {
        "factorization_threshold_semantics": "machine_scale_positive_modes_after_separate_negative_psd_cleanup",
        "factorization_absolute_eigenvalue_tolerance": absolute_tolerance,
        "factorization_relative_eigenvalue_tolerance": relative_tolerance,
        "negative_eigenvalue_absolute_cleanup_tolerance": negative_abs,
        "negative_eigenvalue_relative_cleanup_tolerance": negative_rel,
        "factorization_rows": diagnostics,
        "maximum_relative_covariance_reconstruction_error": maximum_error,
        "global_psd_projection_absolute_error": global_psd_projection_absolute_error,
        "global_psd_projection_relative_error": (
            global_psd_projection_absolute_error
            / max(global_raw_norm, np.finfo(float).eps)
        ),
        "global_covariance_reconstruction_absolute_error": (
            global_factorization_absolute_error
        ),
        "global_covariance_reconstruction_relative_error": (
            global_factorization_absolute_error
            / max(global_psd_norm, np.finfo(float).eps)
        ),
        "all_negative_eigenvalues_within_cleanup_tolerance": all(
            bool(row["negative_eigenvalues_within_cleanup_tolerance"])
            for row in diagnostics
        ),
        "communication_covariance_rank": [
            [
                int(next(
                    row["original_rank"]
                    for row in diagnostics
                    if row["rb"] == b
                    and row["kind"] == "communication"
                    and row["index"] == k
                ))
                for b in range(b_count)
            ]
            for k in range(k_count)
        ],
        "sensing_covariance_rank": [
            int(next(
                row["original_rank"]
                for row in diagnostics
                if row["rb"] == b and row["kind"] == "sensing"
            ))
            for b in range(b_count)
        ],
    }
    return digital, reconstruction, slices, stream_map, audit


def _build_m3_certificate(
    *,
    digital_by_rb: np.ndarray | None,
    column_slices: dict[str, slice] | None,
    analog_by_rb: np.ndarray,
    gram_by_rb: np.ndarray,
    effective_comm: np.ndarray,
    effective_sensing: np.ndarray,
    schedule: ScheduleAction,
    config: SystemConfig,
    gamma: np.ndarray,
    weights: np.ndarray,
    sensing_context: SensingObjectiveContext,
    power_budget: float,
    m3_analog_hash: str,
    m4_analog_hash: str,
    physical_scale_floor: float,
    normalized_tolerance: float,
) -> dict[str, Any]:
    shape_c = (
        config.num_users,
        config.num_rb,
        config.num_rf_chains,
        config.num_rf_chains,
    )
    shape_s = (config.num_rb, config.num_rf_chains, config.num_rf_chains)
    noise_scale = gamma * np.asarray(config.noise_power_comm, dtype=float)[:, None]
    fallback_pair_scale = np.maximum(noise_scale, float(physical_scale_floor))
    unavailable = {
        "available": False,
        "valid": False,
        "pair_scale_w": fallback_pair_scale,
        "C_BB": np.zeros(shape_c, dtype=complex),
        "S_BB": np.zeros(shape_s, dtype=complex),
        "normalized_slack": np.zeros(
            (config.num_users, config.num_rb), dtype=float
        ),
        "audit": {
            "m3_certificate_available": False,
            "m3_certificate_valid": False,
            "m3_certificate_power_w": np.nan,
            "m3_certificate_max_gamma_deficit": np.nan,
            "m3_certificate_sensing_utility": np.nan,
            "m3_analog_hash": str(m3_analog_hash),
            "m4_analog_hash": str(m4_analog_hash),
            "analog_hash_match": False,
            "known_feasible_point_available": False,
            "desired_m3_w": np.zeros_like(fallback_pair_scale),
            "rhs_m3_w": np.zeros_like(fallback_pair_scale),
            "pair_scale_w": fallback_pair_scale,
            "pair_scale_source": "gamma_noise_floor_no_m3_certificate",
            **_pair_scale_statistics(fallback_pair_scale, schedule),
        },
    }
    if digital_by_rb is None or column_slices is None:
        return unavailable
    digital = np.asarray(digital_by_rb, dtype=complex)
    if digital.shape[:2] != (config.num_rb, config.num_rf_chains):
        raise ValueError("M3 certificate digital factor has incompatible dimensions")
    expected = {f"user_{k}" for k in range(config.num_users)} | {"sensing"}
    if set(column_slices) != expected:
        raise ValueError("M3 certificate slices do not identify every covariance")
    C_BB = np.zeros(shape_c, dtype=complex)
    S_BB = np.zeros(shape_s, dtype=complex)
    for b in range(config.num_rb):
        for k in range(config.num_users):
            factor = digital[b, :, column_slices[f"user_{k}"]]
            C_BB[k, b] = factor @ factor.conjugate().T
        factor = digital[b, :, column_slices["sensing"]]
        S_BB[b] = factor @ factor.conjugate().T
    metrics = evaluate_full_covariance_performance(
        C_BB,
        S_BB,
        effective_comm,
        effective_sensing,
        schedule,
        config,
        gamma,
        weights,
        sensing_context=sensing_context,
    )
    desired_m3_w = np.asarray(metrics["desired_w"], dtype=float).T
    rhs_m3_w = desired_m3_w - np.asarray(
        metrics["constraint_margin_w"], dtype=float
    )
    pair_scale_w = np.maximum.reduce(
        [
            np.abs(desired_m3_w),
            np.abs(rhs_m3_w),
            noise_scale,
            np.full_like(noise_scale, float(physical_scale_floor)),
        ]
    )
    normalized_deficit = np.maximum(
        -np.asarray(metrics["constraint_margin_w"], dtype=float) / pair_scale_w,
        0.0,
    )
    maximum_deficit = float(
        np.max(normalized_deficit.T[schedule.M_c], initial=0.0)
    )
    power = exact_rf_covariance_power(C_BB, S_BB, gram_by_rb)
    analog_match = bool(m3_analog_hash and m3_analog_hash == m4_analog_hash)
    finite = bool(
        np.isfinite(power)
        and np.isfinite(metrics["sensing_utility"])
        and np.all(np.isfinite(normalized_deficit))
    )
    valid = bool(
        finite
        and analog_match
        and power <= power_budget * (1.0 + config.hbf_power_match_tolerance)
        + config.epsilon
        and maximum_deficit <= normalized_tolerance
    )
    return {
        "available": True,
        "valid": valid,
        "pair_scale_w": pair_scale_w,
        "C_BB": C_BB,
        "S_BB": S_BB,
        "normalized_slack": normalized_deficit,
        "audit": {
            "m3_certificate_available": True,
            "m3_certificate_valid": valid,
            "m3_certificate_power_w": power,
            "m3_certificate_max_gamma_deficit": maximum_deficit,
            "m3_certificate_max_normalized_deficit": maximum_deficit,
            "m3_certificate_sensing_utility": float(metrics["sensing_utility"]),
            "m3_certificate_psd_valid": True,
            "m3_certificate_finite": finite,
            "m3_analog_hash": str(m3_analog_hash),
            "m4_analog_hash": str(m4_analog_hash),
            "analog_hash_match": analog_match,
            "known_feasible_point_available": valid,
            "desired_m3_w": desired_m3_w,
            "rhs_m3_w": rhs_m3_w,
            "pair_scale_w": pair_scale_w,
            "pair_scale_source": "max_abs_m3_desired_rhs_gamma_noise_floor",
            **_pair_scale_statistics(pair_scale_w, schedule),
        },
    }


def _m3_stage1_zero_slack_certificate(
    *,
    certificate: dict[str, Any],
    m3_design_metrics: dict[str, Any],
    gram_by_rb: np.ndarray,
    schedule: ScheduleAction,
    config: SystemConfig,
    power_budget: float,
    zero_slack_tolerance: float,
    total_zero_slack_tolerance: float,
    negative_eigenvalue_absolute_tolerance: float,
    negative_eigenvalue_relative_tolerance: float,
) -> dict[str, Any]:
    C_BB = np.asarray(certificate["C_BB"], dtype=complex)
    S_BB = np.asarray(certificate["S_BB"], dtype=complex)
    pair_scale_w = np.asarray(certificate["pair_scale_w"], dtype=float)
    physical_gamma_margin_m3_w = np.asarray(
        m3_design_metrics["constraint_margin_w"], dtype=float
    )
    normalized_gamma_margin_m3 = physical_gamma_margin_m3_w / pair_scale_w
    normalized_deficit_m3 = -normalized_gamma_margin_m3
    required_zeta_m3 = np.maximum(normalized_deficit_m3, 0.0)
    required_gamma_power_deficit_w = np.maximum(
        -physical_gamma_margin_m3_w, 0.0
    )
    scheduled_normalized_margin = normalized_gamma_margin_m3.T[schedule.M_c]
    scheduled_normalized_deficit = normalized_deficit_m3.T[schedule.M_c]
    scheduled_required = required_zeta_m3.T[schedule.M_c]
    scheduled_required_power_deficit_w = required_gamma_power_deficit_w.T[
        schedule.M_c
    ]
    maximum_required = float(np.max(scheduled_required, initial=0.0))
    total_required = float(np.sum(scheduled_required))
    minimum_normalized_margin = (
        float(np.min(scheduled_normalized_margin))
        if scheduled_normalized_margin.size
        else 0.0
    )
    maximum_normalized_deficit = (
        float(np.max(scheduled_normalized_deficit))
        if scheduled_normalized_deficit.size
        else 0.0
    )
    maximum_required_power_deficit_w = float(
        np.max(scheduled_required_power_deficit_w, initial=0.0)
    )
    total_required_power_deficit_w = float(
        np.sum(scheduled_required_power_deficit_w)
    )
    certificate_exact_zero = bool(
        np.all(scheduled_normalized_deficit <= 0.0)
    )
    certificate_numerical_zero = bool(
        maximum_required <= float(zero_slack_tolerance)
        and total_required <= float(total_zero_slack_tolerance)
    )

    covariance_matrices = [
        *(
            _hermitian(C_BB[k, b])
            for k in range(config.num_users)
            for b in range(config.num_rb)
        ),
        *(_hermitian(S_BB[b]) for b in range(config.num_rb)),
    ]
    covariance_entries_finite = bool(
        all(np.all(np.isfinite(matrix)) for matrix in covariance_matrices)
    )
    eigenvalues = (
        [np.linalg.eigvalsh(matrix) for matrix in covariance_matrices]
        if covariance_entries_finite
        else []
    )
    minimum_eigenvalue = (
        min(
            (float(np.min(values, initial=0.0)) for values in eigenvalues),
            default=0.0,
        )
        if covariance_entries_finite
        else np.nan
    )
    maximum_eigenvalue_magnitude = (
        max(
            (float(np.max(np.abs(values), initial=0.0)) for values in eigenvalues),
            default=0.0,
        )
        if covariance_entries_finite
        else np.nan
    )
    psd_tolerance = float(
        negative_eigenvalue_absolute_tolerance
        + negative_eigenvalue_relative_tolerance
        * maximum_eigenvalue_magnitude
    )
    covariance_psd_valid = bool(
        covariance_entries_finite
        and np.isfinite(psd_tolerance)
        and minimum_eigenvalue >= -psd_tolerance
    )

    unscheduled = C_BB[np.logical_not(schedule.M_c.T)]
    maximum_unscheduled_covariance_norm = max(
        (float(np.linalg.norm(value, "fro")) for value in unscheduled),
        default=0.0,
    )
    unscheduled_zero_tolerance = float(
        max(
            config.epsilon,
            100.0 * np.finfo(float).eps * max(float(power_budget), 1.0),
        )
    )
    unscheduled_zero_valid = bool(
        maximum_unscheduled_covariance_norm <= unscheduled_zero_tolerance
    )

    exact_power_w = exact_rf_covariance_power(C_BB, S_BB, gram_by_rb)
    physical_power_valid = bool(
        np.isfinite(exact_power_w)
        and exact_power_w
        <= power_budget * (1.0 + config.hbf_power_match_tolerance)
        + config.epsilon
    )
    all_values_finite = bool(
        np.all(np.isfinite(C_BB))
        and np.all(np.isfinite(S_BB))
        and np.all(np.isfinite(pair_scale_w))
        and np.all(pair_scale_w > 0.0)
        and np.all(np.isfinite(normalized_deficit_m3))
        and np.all(np.isfinite(normalized_gamma_margin_m3))
        and np.all(np.isfinite(required_zeta_m3))
        and np.all(np.isfinite(required_gamma_power_deficit_w))
        and np.isfinite(exact_power_w)
        and np.isfinite(float(m3_design_metrics["sensing_utility"]))
    )
    checks = {
        "m3_certificate_available": bool(certificate["available"]),
        "m3_analog_hash_match": bool(
            certificate["audit"].get("analog_hash_match", False)
        ),
        "m3_covariance_psd_valid": covariance_psd_valid,
        "m3_physical_power_valid": physical_power_valid,
        "m3_all_values_finite": all_values_finite,
        "m3_unscheduled_zero_valid": unscheduled_zero_valid,
        "maximum_required_zeta_valid": bool(
            maximum_required <= float(zero_slack_tolerance)
        ),
        "total_required_zeta_valid": bool(
            total_required <= float(total_zero_slack_tolerance)
        ),
    }
    bypass = bool(all(checks.values()))
    failed_checks = [name for name, valid in checks.items() if not valid]
    reason = (
        "m3_numerical_zero_stage1_slack_feasible_lower_bound_zero"
        if bypass
        else "certificate_checks_failed:" + ",".join(failed_checks)
    )
    return {
        "stage1_certificate_bypass": bypass,
        "certificate_bypass_reason": reason,
        "certificate_semantics": "numerical_zero_within_configured_tolerance",
        "certificate_exact_zero": certificate_exact_zero,
        "certificate_numerical_zero": certificate_numerical_zero,
        "certificate_uses_gamma_design": True,
        "normalized_gamma_margin_m3": normalized_gamma_margin_m3,
        "normalized_deficit_m3": normalized_deficit_m3,
        "required_zeta_m3": required_zeta_m3,
        "required_gamma_power_deficit_w": required_gamma_power_deficit_w,
        "maximum_required_zeta_m3": maximum_required,
        "total_required_zeta_m3": total_required,
        "minimum_normalized_m3_gamma_margin": minimum_normalized_margin,
        "maximum_normalized_m3_gamma_deficit": maximum_normalized_deficit,
        "maximum_required_gamma_power_deficit_w": (
            maximum_required_power_deficit_w
        ),
        "total_required_gamma_power_deficit_w": total_required_power_deficit_w,
        "certificate_zero_slack_tolerance": float(zero_slack_tolerance),
        "certificate_total_zero_slack_tolerance": float(
            total_zero_slack_tolerance
        ),
        "m3_stage1_certificate_checks": checks,
        "m3_covariance_minimum_eigenvalue": minimum_eigenvalue,
        "m3_covariance_psd_tolerance": psd_tolerance,
        "m3_exact_physical_power_w": float(exact_power_w),
        "m3_unscheduled_covariance_maximum_norm": (
            maximum_unscheduled_covariance_norm
        ),
        "m3_unscheduled_zero_tolerance": unscheduled_zero_tolerance,
    }


def _covariance_variable_scales(
    *,
    certificate: dict[str, Any],
    effective_comm: np.ndarray,
    gram_by_rb: np.ndarray,
    schedule: ScheduleAction,
    config: SystemConfig,
    gamma_constraint_scale_w: np.ndarray,
    power_budget: float,
    scale_floor: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Scale dimensionless PSD variables without changing physical covariances."""

    floor = float(scale_floor)
    communication_scale = np.full(
        (config.num_users, config.num_rb), floor, dtype=float
    )
    sensing_scale = np.full(config.num_rb, floor, dtype=float)
    S_m3 = np.asarray(certificate["S_BB"], dtype=complex)
    per_rb_power = power_budget / max(config.num_rb, 1)
    for b in range(config.num_rb):
        gram_norm = max(float(np.linalg.norm(gram_by_rb[b], 2)), config.epsilon)
        sensing_scale[b] = max(
            float(np.linalg.norm(S_m3[b], "fro")),
            per_rb_power / gram_norm,
            floor,
        )
        for k in np.flatnonzero(schedule.M_c[b]):
            h_eff = effective_comm[int(k), b]
            h_norm_squared = max(float(np.vdot(h_eff, h_eff).real), config.epsilon)
            required_signal_scale = (
                gamma_constraint_scale_w[int(k), b] / h_norm_squared
            )
            communication_scale[int(k), b] = max(
                required_signal_scale,
                floor,
            )
    scheduled_communication_scales = communication_scale.T[schedule.M_c]
    return communication_scale, sensing_scale, {
        "covariance_variable_scale_mode": "m3_rhs_channel_v1",
        "covariance_variable_scale_floor_w": floor,
        "communication_variable_scale_w": communication_scale,
        "sensing_variable_scale_w": sensing_scale,
        "communication_variable_scale_min_w": float(
            np.min(scheduled_communication_scales, initial=np.inf)
        ),
        "communication_variable_scale_median_w": float(
            np.median(scheduled_communication_scales)
            if scheduled_communication_scales.size
            else np.nan
        ),
        "communication_variable_scale_max_w": float(
            np.max(scheduled_communication_scales, initial=0.0)
        ),
        "sensing_variable_scale_min_w": float(np.min(sensing_scale)),
        "sensing_variable_scale_median_w": float(np.median(sensing_scale)),
        "sensing_variable_scale_max_w": float(np.max(sensing_scale)),
    }


def _pair_scale_statistics(
    pair_scale_w: np.ndarray, schedule: ScheduleAction
) -> dict[str, float]:
    scheduled = np.asarray(pair_scale_w, dtype=float).T[schedule.M_c]
    return {
        "pair_scale_min_w": float(np.min(scheduled, initial=np.inf)),
        "pair_scale_max_w": float(np.max(scheduled, initial=0.0)),
        "pair_scale_median_w": (
            float(np.median(scheduled)) if scheduled.size else 0.0
        ),
    }


def _named_scheduled_scale_statistics(
    scale_w: np.ndarray, schedule: ScheduleAction, prefix: str
) -> dict[str, float]:
    scheduled = np.asarray(scale_w, dtype=float).T[schedule.M_c]
    return {
        f"{prefix}_min_w": float(np.min(scheduled, initial=np.inf)),
        f"{prefix}_max_w": float(np.max(scheduled, initial=0.0)),
        f"{prefix}_median_w": (
            float(np.median(scheduled)) if scheduled.size else 0.0
        ),
    }


def _psd_block_diagnostic(
    matrix: np.ndarray,
    *,
    covariance_owner: str,
    rb_index: int,
    user_index_or_sensing_label: int | str,
    preservation: HBFCommunicationPreservationConfig,
    independently_owned: bool,
) -> dict[str, Any]:
    value = np.asarray(matrix, dtype=complex)
    dimension = int(value.shape[0]) if value.ndim == 2 else 0
    finite = bool(
        value.ndim == 2
        and value.shape[0] == value.shape[1]
        and np.all(np.isfinite(value))
    )
    hermitian = _hermitian(value) if finite else value
    if finite:
        eigenvalues = np.asarray(np.linalg.eigvalsh(hermitian), dtype=float)
        minimum = float(np.min(eigenvalues, initial=0.0))
        maximum = float(np.max(eigenvalues, initial=0.0))
        spectral_norm = float(np.max(np.abs(eigenvalues), initial=0.0))
        trace = float(np.real(np.trace(hermitian)))
        negative = eigenvalues[eigenvalues < 0.0]
        negative_count = int(negative.size)
        negative_mass = float(np.sum(-negative))
        hermitian_residual = float(
            np.linalg.norm(value - value.conjugate().T, "fro")
        )
    else:
        minimum = float("nan")
        maximum = float("nan")
        spectral_norm = float("nan")
        trace = float("nan")
        negative_count = 0
        negative_mass = float("nan")
        hermitian_residual = float("inf")
    relative_minimum = (
        minimum / max(1.0, maximum)
        if np.isfinite(minimum) and np.isfinite(maximum)
        else float("nan")
    )
    acceptance_absolute = float(
        preservation.full_covariance_negative_eigenvalue_absolute_tolerance
    )
    acceptance_relative = float(
        preservation.full_covariance_negative_eigenvalue_relative_tolerance
    )
    machine_tolerance = (
        np.finfo(float).eps * max(dimension, 1) * max(maximum, 1.0)
        if np.isfinite(maximum)
        else float("inf")
    )
    acceptance_tolerance = max(
        acceptance_absolute,
        acceptance_relative * max(maximum, 0.0)
        if np.isfinite(maximum)
        else float("inf"),
        machine_tolerance,
    )
    within_acceptance = bool(
        finite and minimum >= -acceptance_tolerance
    )
    repair_abs = float(preservation.m4_tiny_psd_repair_abs_limit)
    repair_rel = float(preservation.m4_tiny_psd_repair_rel_limit)
    repair_needed = bool(finite and not within_acceptance and minimum < 0.0)
    repair_eligible = bool(
        independently_owned
        and repair_needed
        and -minimum <= repair_abs
        and -relative_minimum <= repair_rel
    )
    return {
        "covariance_owner": str(covariance_owner),
        "rb_index": int(rb_index),
        "user_index_or_sensing_label": user_index_or_sensing_label,
        "matrix_dimension": dimension,
        "hermitian_residual": hermitian_residual,
        "minimum_eigenvalue": minimum,
        "maximum_eigenvalue": maximum,
        "spectral_norm": spectral_norm,
        "trace": trace,
        "negative_eigenvalue_count": negative_count,
        "negative_eigenvalue_mass": negative_mass,
        "relative_minimum_eigenvalue": relative_minimum,
        "psd_acceptance_tolerance_absolute": acceptance_absolute,
        "psd_acceptance_tolerance_relative": acceptance_relative,
        "psd_acceptance_tolerance_effective": acceptance_tolerance,
        "psd_repair_eligibility_limit_absolute": repair_abs,
        "psd_repair_eligibility_limit_relative": repair_rel,
        "psd_within_acceptance_tolerance": within_acceptance,
        "psd_repair_needed": repair_needed,
        "psd_repair_eligible": repair_eligible,
        "independently_owned_covariance": bool(independently_owned),
    }


def _covariance_psd_diagnostics(
    *,
    communication_by_rb: list[dict[int, np.ndarray]],
    sensing_by_rb: list[np.ndarray],
    preservation: HBFCommunicationPreservationConfig,
) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    for b, sensing in enumerate(sensing_by_rb):
        total = np.asarray(sensing, dtype=complex).copy()
        for k, communication in communication_by_rb[b].items():
            diagnostics.append(
                _psd_block_diagnostic(
                    communication,
                    covariance_owner="communication",
                    rb_index=b,
                    user_index_or_sensing_label=int(k),
                    preservation=preservation,
                    independently_owned=True,
                )
            )
            total = total + np.asarray(communication, dtype=complex)
        diagnostics.append(
            _psd_block_diagnostic(
                sensing,
                covariance_owner="dedicated_sensing",
                rb_index=b,
                user_index_or_sensing_label="sensing",
                preservation=preservation,
                independently_owned=True,
            )
        )
        diagnostics.append(
            _psd_block_diagnostic(
                total,
                covariance_owner="total",
                rb_index=b,
                user_index_or_sensing_label="total",
                preservation=preservation,
                independently_owned=False,
            )
        )
    return diagnostics


def _original_covariance_psd_diagnostics(
    C_BB: np.ndarray,
    S_BB: np.ndarray,
    schedule: ScheduleAction,
    preservation: HBFCommunicationPreservationConfig,
) -> list[dict[str, Any]]:
    communication = [
        {
            int(k): np.asarray(C_BB[int(k), b], dtype=complex)
            for k in np.flatnonzero(schedule.M_c[b])
        }
        for b in range(schedule.M_c.shape[0])
    ]
    sensing = [
        np.asarray(S_BB[b], dtype=complex)
        for b in range(schedule.M_c.shape[0])
    ]
    return _covariance_psd_diagnostics(
        communication_by_rb=communication,
        sensing_by_rb=sensing,
        preservation=preservation,
    )


def _project_psd_matrix(matrix: np.ndarray) -> np.ndarray:
    hermitian = _hermitian(np.asarray(matrix, dtype=complex))
    values, vectors = np.linalg.eigh(hermitian)
    clipped = np.maximum(np.asarray(values, dtype=float), 0.0)
    return _hermitian(
        (vectors * clipped[None, :]) @ vectors.conjugate().T
    )


def _actual_hbf_sensing_quality_gate(
    provisional_sensing: float,
    actual_hbf_sensing: float,
) -> dict[str, Any]:
    provisional = float(provisional_sensing)
    actual = float(actual_hbf_sensing)
    tolerance = (
        max(0.01, 0.05 * abs(provisional))
        if np.isfinite(provisional)
        else float("nan")
    )
    minimum = provisional - tolerance
    passed = bool(
        np.isfinite(provisional)
        and np.isfinite(actual)
        and np.isfinite(tolerance)
        and actual >= minimum
    )
    return {
        "provisional_covariance_sensing_utility": provisional,
        "actual_hbf_sensing_utility": actual,
        "actual_hbf_sensing_quality_tolerance": tolerance,
        "actual_hbf_sensing_quality_minimum": minimum,
        "actual_hbf_sensing_quality_margin": actual - minimum,
        "actual_hbf_sensing_quality_valid": passed,
    }


def _realize_owned_covariances_psd(
    *,
    communication_by_rb: list[dict[int, np.ndarray]],
    sensing_by_rb: list[np.ndarray],
    preservation: HBFCommunicationPreservationConfig,
) -> tuple[list[dict[int, np.ndarray]], list[np.ndarray], dict[str, Any]]:
    """Apply the mandatory v11 Hermitian nearest-PSD realization once."""

    started = time.perf_counter()
    realized_communication: list[dict[int, np.ndarray]] = []
    realized_sensing: list[np.ndarray] = []
    blocks: list[dict[str, Any]] = []
    raw_squared_norm = 0.0
    correction_squared_norm = 0.0
    total_trace_correction = 0.0

    def realize(
        matrix: np.ndarray,
        *,
        owner: str,
        rb_index: int,
        label: int | str,
    ) -> np.ndarray:
        nonlocal raw_squared_norm, correction_squared_norm, total_trace_correction
        raw = np.asarray(matrix, dtype=complex)
        hermitian = _hermitian(raw)
        eigenvalues, vectors = np.linalg.eigh(hermitian)
        negative = eigenvalues[eigenvalues < 0.0]
        if negative.size:
            realized = _hermitian(
                (vectors * np.maximum(eigenvalues, 0.0)[None, :])
                @ vectors.conjugate().T
            )
        else:
            realized = hermitian.copy()
        correction = realized - hermitian
        raw_norm = float(np.linalg.norm(hermitian, "fro"))
        correction_norm = float(np.linalg.norm(correction, "fro"))
        raw_squared_norm += raw_norm * raw_norm
        correction_squared_norm += correction_norm * correction_norm
        trace_correction = float(
            np.real(np.trace(realized) - np.trace(hermitian))
        )
        total_trace_correction += trace_correction
        blocks.append(
            {
                "covariance_owner": owner,
                "rb_index": int(rb_index),
                "user_index_or_sensing_label": label,
                "matrix_dimension": int(raw.shape[0]),
                "raw_covariance_hash": _array_hash(raw),
                "hermitian_covariance_hash": _array_hash(hermitian),
                "realized_covariance_hash": _array_hash(realized),
                "raw_hermitian_residual": float(
                    np.linalg.norm(raw - raw.conjugate().T, "fro")
                ),
                "raw_minimum_eigenvalue": float(eigenvalues[0]),
                "raw_negative_eigenvalue_count": int(negative.size),
                "raw_negative_spectral_mass": float(np.sum(-negative)),
                "raw_block_spectral_norm": float(
                    np.max(np.abs(eigenvalues), initial=0.0)
                ),
                "raw_block_trace": float(np.real(np.trace(hermitian))),
                "block_frobenius_correction": correction_norm,
                "block_relative_correction": correction_norm
                / max(raw_norm, 1.0e-12),
                "trace_correction": trace_correction,
                "projection_applied": bool(negative.size),
            }
        )
        return realized

    for b, communication in enumerate(communication_by_rb):
        realized_row: dict[int, np.ndarray] = {}
        for k, matrix in communication.items():
            realized_row[int(k)] = realize(
                matrix,
                owner="communication",
                rb_index=b,
                label=int(k),
            )
        realized_communication.append(realized_row)
        realized_sensing.append(
            realize(
                sensing_by_rb[b],
                owner="dedicated_sensing",
                rb_index=b,
                label="sensing",
            )
        )

    aggregate_correction = float(np.sqrt(correction_squared_norm))
    aggregate_raw_norm = float(np.sqrt(raw_squared_norm))
    system_relative = aggregate_correction / max(aggregate_raw_norm, 1.0e-12)
    for row in blocks:
        row["system_relative_correction"] = system_relative
    after = _covariance_psd_diagnostics(
        communication_by_rb=realized_communication,
        sensing_by_rb=realized_sensing,
        preservation=preservation,
    )
    owned_after = [row for row in after if row["independently_owned_covariance"]]
    return realized_communication, realized_sensing, {
        "covariance_realization_mapping": ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION,
        "covariance_realization_mandatory": True,
        "raw_covariance_psd_authority": "diagnostic_only",
        "realized_covariance_factorization_authority": True,
        "realization_diagnostics_by_block": blocks,
        "realization_block_count": len(blocks),
        "projection_applied": any(row["projection_applied"] for row in blocks),
        "projection_applied_block_count": sum(
            bool(row["projection_applied"]) for row in blocks
        ),
        "aggregate_frobenius_correction": aggregate_correction,
        "aggregate_raw_frobenius_norm": aggregate_raw_norm,
        "aggregate_relative_frobenius_correction": system_relative,
        "total_trace_correction": total_trace_correction,
        "realized_covariance_psd_diagnostics_by_block": after,
        "all_realized_covariances_finite": all(
            np.isfinite(row["minimum_eigenvalue"]) for row in owned_after
        ),
        "all_realized_covariances_hermitian": all(
            row["hermitian_residual"]
            <= preservation.full_covariance_negative_eigenvalue_absolute_tolerance
            for row in owned_after
        ),
        "all_realized_covariances_psd": all(
            row["psd_within_acceptance_tolerance"] for row in owned_after
        ),
        "covariance_realization_seconds": float(time.perf_counter() - started),
    }


def _repair_tiny_psd_owned_covariances(
    *,
    communication_by_rb: list[dict[int, np.ndarray]],
    sensing_by_rb: list[np.ndarray],
    preservation: HBFCommunicationPreservationConfig,
) -> tuple[list[dict[int, np.ndarray]], list[np.ndarray], dict[str, Any]]:
    repair_started = time.perf_counter()
    before = _covariance_psd_diagnostics(
        communication_by_rb=communication_by_rb,
        sensing_by_rb=sensing_by_rb,
        preservation=preservation,
    )
    violating_owned = [
        row
        for row in before
        if row["independently_owned_covariance"]
        and not row["psd_within_acceptance_tolerance"]
    ]
    all_eligible = bool(
        violating_owned
        and all(row["psd_repair_eligible"] for row in violating_owned)
    )
    repaired_communication = [
        {int(k): np.asarray(value, dtype=complex).copy() for k, value in row.items()}
        for row in communication_by_rb
    ]
    repaired_sensing = [
        np.asarray(value, dtype=complex).copy() for value in sensing_by_rb
    ]
    projected_labels: list[dict[str, Any]] = []
    if preservation.m4_tiny_psd_repair_enabled and all_eligible:
        violating_keys = {
            (
                row["covariance_owner"],
                int(row["rb_index"]),
                row["user_index_or_sensing_label"],
            )
            for row in violating_owned
        }
        for b, row in enumerate(repaired_communication):
            for k, value in tuple(row.items()):
                key = ("communication", b, int(k))
                if key in violating_keys:
                    row[int(k)] = _project_psd_matrix(value)
                    projected_labels.append(
                        {"covariance_owner": "communication", "rb_index": b, "user_index_or_sensing_label": int(k)}
                    )
        for b, value in enumerate(repaired_sensing):
            key = ("dedicated_sensing", b, "sensing")
            if key in violating_keys:
                repaired_sensing[b] = _project_psd_matrix(value)
                projected_labels.append(
                    {"covariance_owner": "dedicated_sensing", "rb_index": b, "user_index_or_sensing_label": "sensing"}
                )
    applied = bool(projected_labels)
    after = (
        _covariance_psd_diagnostics(
            communication_by_rb=repaired_communication,
            sensing_by_rb=repaired_sensing,
            preservation=preservation,
        )
        if applied
        else []
    )
    return repaired_communication, repaired_sensing, {
        "tiny_psd_repair_enabled": bool(
            preservation.m4_tiny_psd_repair_enabled
        ),
        "tiny_psd_repair_attempted": bool(violating_owned),
        "tiny_psd_repair_all_violating_owned_blocks_eligible": all_eligible,
        "tiny_psd_projection_applied": applied,
        "tiny_psd_projected_blocks": projected_labels,
        "psd_diagnostics_before_repair": before,
        "psd_diagnostics_after_repair": after,
        "psd_postcheck_repair_seconds": float(
            time.perf_counter() - repair_started
        ),
    }


def _only_psd_postcheck_failure(failures: list[str] | tuple[str, ...]) -> bool:
    return list(failures) == ["psd_within_tolerance"]


def _original_candidate_pre_rate_checks(
    *,
    C_BB: np.ndarray,
    S_BB: np.ndarray,
    schedule: ScheduleAction,
    preservation: HBFCommunicationPreservationConfig,
) -> dict[str, Any]:
    finite = bool(np.all(np.isfinite(C_BB)) and np.all(np.isfinite(S_BB)))
    if not finite:
        checks = {"finite": False, "hermitian": True, "psd_within_tolerance": True}
        return {
            "original_candidate_pre_rate_checks": checks,
            "original_candidate_pre_rate_checks_passed": False,
            "original_candidate_pre_rate_failures": ["finite"],
            "original_candidate_pre_rate_failure_reason": "finite",
            "original_candidate_pre_rate_psd_diagnostics_by_block": [],
            "original_candidate_rate_evaluation_status": (
                "not_evaluated_due_to_nonfinite_candidate"
            ),
        }
    diagnostics = _original_covariance_psd_diagnostics(
        C_BB, S_BB, schedule, preservation
    )
    owned = [row for row in diagnostics if row["independently_owned_covariance"]]
    checks = {
        "finite": True,
        "hermitian": bool(
            max((row["hermitian_residual"] for row in owned), default=0.0)
            <= preservation.full_covariance_negative_eigenvalue_absolute_tolerance
        ),
        "psd_within_tolerance": bool(
            all(row["psd_within_acceptance_tolerance"] for row in owned)
        ),
    }
    failures = [name for name, valid in checks.items() if not valid]
    return {
        "original_candidate_pre_rate_checks": checks,
        "original_candidate_pre_rate_checks_passed": not failures,
        "original_candidate_pre_rate_failures": failures,
        "original_candidate_pre_rate_failure_reason": ",".join(failures),
        "original_candidate_pre_rate_psd_diagnostics_by_block": diagnostics,
        "original_candidate_rate_evaluation_status": (
            "ready" if not failures else "not_evaluated_due_to_structural_candidate_failure"
        ),
    }


def _raw_stage2_candidate_postcheck(
    *,
    C_BB: np.ndarray,
    S_BB: np.ndarray,
    raw_metrics: dict[str, Any],
    design_metrics: dict[str, Any],
    schedule: ScheduleAction,
    config: SystemConfig,
    gamma: np.ndarray,
    gamma_design: np.ndarray,
    rate_target_bps: np.ndarray,
    zeta_value: np.ndarray,
    pair_scale_w: np.ndarray,
    total_slack_lock: float,
    pairwise_slack_locks: np.ndarray,
    pairwise_locks_enabled: bool,
    raw_power_audit: dict[str, Any],
    preservation: HBFCommunicationPreservationConfig,
    gram_by_rb: np.ndarray | None = None,
    effective_sensing: np.ndarray | None = None,
    sensing_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    psd_diagnostics = _original_covariance_psd_diagnostics(
        C_BB, S_BB, schedule, preservation
    )
    owned_psd = [
        row for row in psd_diagnostics if row["independently_owned_covariance"]
    ]
    minimum_eigenvalues = [row["minimum_eigenvalue"] for row in owned_psd]
    psd_tolerances = [
        row["psd_acceptance_tolerance_effective"] for row in owned_psd
    ]
    hermitian_residuals = [row["hermitian_residual"] for row in owned_psd]
    scheduled = schedule.M_c
    gamma_epsilon = np.finfo(float).eps * np.maximum(gamma, 1.0)
    raw_sinr = np.asarray(raw_metrics["sinr"], dtype=float)
    actual_gamma_valid = np.ones_like(gamma, dtype=bool)
    actual_gamma_valid.T[scheduled] = (
        raw_sinr[scheduled] + gamma_epsilon.T[scheduled]
        >= gamma.T[scheduled]
    )
    design_margin = (
        np.asarray(design_metrics["constraint_margin_w"], dtype=float)
        / pair_scale_w
        + zeta_value
    )
    active_users = np.any(scheduled, axis=0)
    raw_rates = np.asarray(raw_metrics["rate_per_user_bps"], dtype=float)
    rate_valid = np.ones(config.num_users, dtype=bool)
    rate_valid[active_users] = (
        raw_rates[active_users] + config.epsilon
        >= np.asarray(rate_target_bps, dtype=float)[active_users]
    )
    scheduled_zeta = zeta_value.T[scheduled]
    total_lock_violation = max(float(np.sum(scheduled_zeta)) - total_slack_lock, 0.0)
    pairwise_violation = (
        float(
            np.max(
                np.maximum(
                    scheduled_zeta - pairwise_slack_locks.T[scheduled], 0.0
                ),
                initial=0.0,
            )
        )
        if pairwise_locks_enabled
        else 0.0
    )
    normalized_sensing = np.asarray(
        raw_metrics["sensing_normalized_by_object"], dtype=float
    )
    unscheduled_norm = float(
        max(
            (
                np.linalg.norm(C_BB[k, b], "fro")
                for b in range(config.num_rb)
                for k in range(config.num_users)
                if not schedule.M_c[b, k]
            ),
            default=0.0,
        )
    )
    schedule_zero_tolerance = float(
        preservation.full_covariance_negative_eigenvalue_absolute_tolerance
    )
    relative_fairness = raw_metrics.get(
        "relative_fairness_satisfied_by_object"
    )
    relative_fairness_valid = bool(
        not raw_metrics.get("q_rel_by_object")
        or relative_fairness is None
        or all(bool(value) for value in relative_fairness)
    )
    relative_sensing_finite = bool(
        raw_metrics.get("relative_fairness_diagnostics_finite", False)
    )
    raw_sensing_utility = raw_metrics.get("sensing_utility")
    raw_sensing_utility_finite = bool(
        raw_sensing_utility is not None
        and np.isfinite(float(raw_sensing_utility))
    )
    raw_power_ownership_valid = True
    raw_illumination_ownership_valid = True
    raw_power_ownership_error = 0.0
    raw_illumination_ownership_error = 0.0
    if gram_by_rb is not None:
        comm_power = float(
            sum(
                np.real(np.trace(gram_by_rb[b] @ C_BB[k, b]))
                for b in range(config.num_rb)
                for k in range(config.num_users)
            )
        )
        sensing_power = float(
            sum(
                np.real(np.trace(gram_by_rb[b] @ S_BB[b]))
                for b in range(config.num_rb)
            )
        )
        raw_power_ownership_error = abs(
            comm_power + sensing_power
            - float(raw_power_audit["raw_covariance_power_w"])
        )
        raw_power_ownership_valid = bool(
            raw_power_ownership_error
            <= preservation.full_covariance_power_consistency_abs_tolerance_w
            + preservation.full_covariance_power_consistency_rel_tolerance
            * max(abs(comm_power + sensing_power), 1.0)
        )
    if effective_sensing is not None and sensing_weights is not None:
        decomposed = np.zeros(config.num_objects, dtype=float)
        for b in range(config.num_rb):
            total = _hermitian(S_BB[b] + np.sum(C_BB[:, b], axis=0))
            for u in np.flatnonzero(schedule.M_s[b]):
                decomposed[int(u)] += float(sensing_weights[int(u), b]) * _quadratic(
                    effective_sensing[int(u), b], total
                )
        metric_illumination = np.asarray(
            raw_metrics["sensing_illumination_by_object"], dtype=float
        )
        raw_illumination_ownership_error = float(
            np.max(np.abs(decomposed - metric_illumination), initial=0.0)
        )
        raw_illumination_ownership_valid = bool(
            raw_illumination_ownership_error
            <= 1.0e-8 * max(
                float(np.max(np.abs(metric_illumination), initial=0.0)),
                1.0,
            )
        )
    checks = {
        "finite": bool(
            np.all(np.isfinite(C_BB))
            and np.all(np.isfinite(S_BB))
            and np.all(np.isfinite(raw_sinr))
            and np.all(np.isfinite(raw_rates))
            and np.all(np.isfinite(normalized_sensing))
            and raw_sensing_utility_finite
        ),
        "hermitian": bool(
            max(hermitian_residuals, default=0.0)
            <= preservation.full_covariance_negative_eigenvalue_absolute_tolerance
        ),
        "psd_within_tolerance": bool(
            all(
                np.isfinite(minimum) and minimum >= -tolerance
                for minimum, tolerance in zip(minimum_eigenvalues, psd_tolerances)
            )
        ),
        "physical_power": bool(raw_power_audit["raw_covariance_power_valid"]),
        "rate_domain_finite": bool(raw_metrics.get("rate_domain_finite", False)),
        "rate_domain_positive_denominator": bool(
            raw_metrics.get("rate_domain_positive_denominator", False)
        ),
        "rate_domain_log2_argument_valid": bool(
            raw_metrics.get("rate_domain_log2_argument_valid", False)
        ),
        "rate_finite": bool(raw_metrics.get("rate_finite", False)),
        "schedule_zero_constraints": bool(
            unscheduled_norm <= schedule_zero_tolerance
        ),
        "stage1_total_slack_lock": bool(
            total_lock_violation
            <= preservation.full_covariance_normalized_slack_lock_tolerance
        ),
        "stage1_pairwise_slack_locks": bool(
            pairwise_violation
            <= preservation.full_covariance_normalized_slack_lock_tolerance
        ),
        "stage1_locked_communication_slack": bool(
            np.min(design_margin.T[scheduled], initial=0.0)
            >= -preservation.full_covariance_post_constraint_normalized_tolerance
        ),
        "scheduled_pair_gamma": bool(
            np.all(actual_gamma_valid.T[scheduled])
        ),
        "active_user_rate_targets": bool(np.all(rate_valid[active_users])),
        "normalized_sensing_finite": bool(
            raw_metrics.get("sensing_metric_valid", False)
            and np.all(np.isfinite(normalized_sensing))
        ),
        "relative_sensing_finite": relative_sensing_finite,
        "relative_fairness": relative_fairness_valid,
        "communication_sensing_power_ownership": raw_power_ownership_valid,
        "communication_sensing_illumination_ownership": (
            raw_illumination_ownership_valid
        ),
    }
    hard_checks, failures = _raw_candidate_hard_postcheck_failures(checks)
    return {
        "raw_stage2_candidate_postcheck_checks": checks,
        "raw_stage2_candidate_hard_postcheck_checks": hard_checks,
        "raw_stage2_candidate_postcheck_failures": failures,
        "raw_stage2_candidate_failure_reason": (
            "" if not failures else ",".join(failures)
        ),
        "raw_stage2_candidate_passed_all_postchecks": not failures,
        "hard_postchecks_all_passed": not failures,
        "relative_fairness_is_fatal": False,
        "relative_fairness_satisfied": relative_fairness_valid,
        "relative_fairness_soft_miss": bool(
            relative_sensing_finite and not relative_fairness_valid
        ),
        "raw_stage2_candidate_minimum_eigenvalue": min(
            minimum_eigenvalues, default=0.0
        ),
        "raw_stage2_candidate_psd_tolerance_at_worst_block": psd_tolerances[
            int(np.argmin(minimum_eigenvalues))
        ] if minimum_eigenvalues else 0.0,
        "raw_stage2_candidate_minimum_eigenvalues_by_block": minimum_eigenvalues,
        "raw_stage2_candidate_psd_tolerances_by_block": psd_tolerances,
        "raw_stage2_candidate_hermitian_residuals_by_block": hermitian_residuals,
        "raw_stage2_candidate_psd_diagnostics_by_block": psd_diagnostics,
        "raw_stage2_candidate_first_psd_violation": next(
            (
                row
                for row in psd_diagnostics
                if not row["psd_within_acceptance_tolerance"]
            ),
            None,
        ),
        "raw_stage2_candidate_schedule_zero_maximum_norm": unscheduled_norm,
        "raw_stage2_candidate_power_ownership_reconciliation_error_w": (
            raw_power_ownership_error
        ),
        "raw_stage2_candidate_illumination_ownership_reconciliation_error": (
            raw_illumination_ownership_error
        ),
        "raw_stage2_candidate_total_slack_lock_violation": total_lock_violation,
        "raw_stage2_candidate_pairwise_slack_lock_violation": pairwise_violation,
        "raw_stage2_candidate_minimum_design_margin": float(
            np.min(design_margin.T[scheduled], initial=0.0)
        ),
        "raw_stage2_candidate_gamma_fraction": float(
            np.mean(actual_gamma_valid.T[scheduled]) if np.any(scheduled) else 1.0
        ),
        "raw_stage2_candidate_active_user_rate_fraction": float(
            np.mean(rate_valid[active_users]) if np.any(active_users) else 1.0
        ),
        "raw_stage2_candidate_rate_per_user_bps": raw_rates,
        "raw_stage2_candidate_normalized_sensing_by_object": normalized_sensing,
        "gamma_design_used_for_locked_constraints": gamma_design,
    }


def _power_validity_audit(
    *,
    raw_covariance_power_w: float,
    factorized_hbf_power_w: float,
    power_budget_w: float,
    preservation: HBFCommunicationPreservationConfig,
) -> dict[str, Any]:
    raw_power = float(raw_covariance_power_w)
    factor_power = float(factorized_hbf_power_w)
    budget = float(power_budget_w)
    scale_floor = float(preservation.full_covariance_power_scale_floor_w)
    physical_tolerance = (
        float(preservation.full_covariance_physical_budget_abs_tolerance_w)
        + float(preservation.full_covariance_physical_budget_rel_tolerance)
        * max(abs(budget), scale_floor)
    )
    raw_finite = bool(np.isfinite(raw_power))
    factor_finite = bool(np.isfinite(factor_power))
    raw_valid = bool(raw_finite and raw_power <= budget + physical_tolerance)
    factor_valid = bool(
        factor_finite and factor_power <= budget + physical_tolerance
    )
    difference = (
        abs(factor_power - raw_power) if raw_finite and factor_finite else np.nan
    )
    consistency_scale = max(
        abs(raw_power) if raw_finite else 0.0,
        abs(factor_power) if factor_finite else 0.0,
        scale_floor,
    )
    consistency_tolerance = (
        float(preservation.full_covariance_power_consistency_abs_tolerance_w)
        + float(preservation.full_covariance_power_consistency_rel_tolerance)
        * consistency_scale
    )
    consistency_valid = bool(
        np.isfinite(difference) and difference <= consistency_tolerance
    )
    accounting_finite = bool(raw_finite and factor_finite)
    return {
        "raw_covariance_power_w": raw_power,
        "factorized_hbf_power_w": factor_power,
        "raw_covariance_power_valid": raw_valid,
        "physical_power_budget_valid": factor_valid,
        "covariance_factor_power_consistency_valid": consistency_valid,
        "power_accounting_finite": accounting_finite,
        "all_final_power_checks_valid": bool(
            raw_valid and factor_valid and consistency_valid and accounting_finite
        ),
        "physical_power_budget_tolerance_w": physical_tolerance,
        "raw_covariance_physical_budget_margin_w": budget - raw_power,
        "factorized_hbf_physical_budget_margin_w": budget - factor_power,
        "covariance_factor_power_absolute_difference_w": difference,
        "covariance_factor_power_relative_difference": (
            difference / consistency_scale if np.isfinite(difference) else np.nan
        ),
        "power_consistency_tolerance_w": consistency_tolerance,
        "power_consistency_scale_w": consistency_scale,
    }


def exact_rf_covariance_power(
    C_BB: np.ndarray, S_BB: np.ndarray, gram_by_rb: np.ndarray
) -> float:
    total = 0.0
    for b in range(S_BB.shape[0]):
        R_BB = np.asarray(S_BB[b], dtype=complex) + np.sum(C_BB[:, b], axis=0)
        total += float(np.real(np.trace(gram_by_rb[b] @ R_BB)))
    return max(total, 0.0)


def evaluate_full_covariance_performance(
    C_BB: np.ndarray,
    S_BB: np.ndarray,
    effective_comm: np.ndarray,
    effective_sensing: np.ndarray,
    schedule: ScheduleAction,
    config: SystemConfig,
    gamma: np.ndarray,
    weights: np.ndarray,
    *,
    sensing_context: SensingObjectiveContext | None = None,
) -> dict[str, Any]:
    desired_complex = np.zeros((config.num_rb, config.num_users), dtype=complex)
    comm_interference_complex = np.zeros_like(desired_complex)
    sensing_interference_complex = np.zeros_like(desired_complex)
    margin = np.zeros((config.num_users, config.num_rb), dtype=float)
    pair_illumination = np.zeros(
        (config.num_objects, config.num_rb), dtype=float
    )
    for b in range(config.num_rb):
        R_BB = S_BB[b] + np.sum(C_BB[:, b], axis=0)
        for k in np.flatnonzero(schedule.M_c[b]):
            h = effective_comm[int(k), b]
            desired_complex[b, k] = np.vdot(h, C_BB[int(k), b] @ h)
            comm_interference_complex[b, k] = sum(
                (
                    np.vdot(h, C_BB[j, b] @ h)
                    for j in range(config.num_users)
                    if j != int(k)
                ),
                start=0.0j,
            )
            sensing_interference_complex[b, k] = np.vdot(h, S_BB[b] @ h)
            denominator = (
                float(np.real(comm_interference_complex[b, k]))
                + float(np.real(sensing_interference_complex[b, k]))
                + config.noise_power_comm[int(k)]
            )
            margin[int(k), b] = (
                float(np.real(desired_complex[b, k]))
                - gamma[int(k), b] * denominator
            )
        for u in np.flatnonzero(schedule.M_s[b]):
            pair_illumination[int(u), b] = _quadratic(
                effective_sensing[int(u), b], R_BB
            )
    sensing_metrics = _resolved_sensing_metrics(
        pair_illumination, weights, sensing_context
    )
    rate_domain = evaluate_rate_domain(
        desired_complex,
        comm_interference_complex,
        sensing_interference_complex,
        np.asarray(config.noise_power_comm, dtype=float),
        np.asarray(schedule.M_c, dtype=bool),
        float(config.rb_bandwidth),
    )
    return {
        "desired_w": rate_domain.useful_signal,
        "communication_interference_w": (
            rate_domain.communication_interference
        ),
        "sensing_interference_w": rate_domain.sensing_interference,
        "sinr": rate_domain.sinr,
        "rate_per_user_bps": rate_domain.rate_per_user_bps,
        **rate_domain.audit(),
        "constraint_margin_w": margin,
        **sensing_metrics,
    }


def _power_illumination_decomposition(
    *,
    C_BB: np.ndarray,
    S_BB: np.ndarray,
    gram_by_rb: np.ndarray,
    effective_sensing: np.ndarray,
    reconstruction: np.ndarray,
    slices: dict[str, slice],
    sensing_channels: np.ndarray,
    schedule: ScheduleAction,
    weights: np.ndarray,
    raw_metrics: dict[str, Any],
    hbf_metrics: dict[str, Any],
    config: SystemConfig,
) -> dict[str, Any]:
    raw_comm_power = np.zeros(config.num_rb, dtype=float)
    raw_sensing_power = np.zeros(config.num_rb, dtype=float)
    hbf_comm_power = np.zeros(config.num_rb, dtype=float)
    hbf_sensing_power = np.zeros(config.num_rb, dtype=float)
    raw_comm_pair = np.zeros(
        (config.num_objects, config.num_rb), dtype=float
    )
    raw_sensing_pair = np.zeros_like(raw_comm_pair)
    hbf_comm_pair = np.zeros_like(raw_comm_pair)
    hbf_sensing_pair = np.zeros_like(raw_comm_pair)

    for b in range(config.num_rb):
        G_b = gram_by_rb[b]
        raw_comm_power[b] = float(
            sum(
                np.real(np.trace(G_b @ C_BB[k, b]))
                for k in range(config.num_users)
            )
        )
        raw_sensing_power[b] = float(
            np.real(np.trace(G_b @ S_BB[b]))
        )
        user_factors = [
            reconstruction[b, :, slices[f"user_{k}"]]
            for k in range(config.num_users)
        ]
        sensing_factor = reconstruction[b, :, slices["sensing"]]
        hbf_comm_power[b] = float(
            sum(np.sum(np.abs(factor) ** 2) for factor in user_factors)
        )
        hbf_sensing_power[b] = float(
            np.sum(np.abs(sensing_factor) ** 2)
        )
        for u in np.flatnonzero(schedule.M_s[b]):
            u_index = int(u)
            a_eff = effective_sensing[u_index, b]
            raw_comm_pair[u_index, b] = float(
                sum(
                    np.real(
                        a_eff.conjugate().T
                        @ C_BB[k, b]
                        @ a_eff
                    )
                    for k in range(config.num_users)
                )
            )
            raw_sensing_pair[u_index, b] = float(
                np.real(
                    a_eff.conjugate().T @ S_BB[b] @ a_eff
                )
            )
            channel = sensing_channels[u_index, b]
            hbf_comm_pair[u_index, b] = float(
                sum(_factor_gain(channel, factor) for factor in user_factors)
            )
            hbf_sensing_pair[u_index, b] = float(
                _factor_gain(channel, sensing_factor)
            )

    raw_comm_illumination = np.sum(weights * raw_comm_pair, axis=1)
    raw_sensing_illumination = np.sum(weights * raw_sensing_pair, axis=1)
    hbf_comm_illumination = np.sum(weights * hbf_comm_pair, axis=1)
    hbf_sensing_illumination = np.sum(weights * hbf_sensing_pair, axis=1)
    raw_total_by_object = (
        raw_comm_illumination + raw_sensing_illumination
    )
    hbf_total_by_object = (
        hbf_comm_illumination + hbf_sensing_illumination
    )
    raw_metric_by_object = np.asarray(
        raw_metrics["sensing_illumination_by_object"], dtype=float
    )
    hbf_metric_by_object = np.asarray(
        hbf_metrics["sensing_illumination_by_object"], dtype=float
    )
    raw_power_total = float(
        np.sum(raw_comm_power) + np.sum(raw_sensing_power)
    )
    hbf_power_total = float(
        np.sum(hbf_comm_power) + np.sum(hbf_sensing_power)
    )
    raw_power_reference = exact_rf_covariance_power(
        C_BB, S_BB, gram_by_rb
    )
    hbf_power_reference = float(hbf_metrics["total_power_w"])
    raw_comm_fraction = float(
        np.sum(raw_comm_power) / max(raw_power_total, config.epsilon)
    )
    raw_sensing_fraction = float(
        np.sum(raw_sensing_power) / max(raw_power_total, config.epsilon)
    )
    hbf_comm_fraction = float(
        np.sum(hbf_comm_power) / max(hbf_power_total, config.epsilon)
    )
    hbf_sensing_fraction = float(
        np.sum(hbf_sensing_power) / max(hbf_power_total, config.epsilon)
    )
    raw_comm_illumination_fraction = raw_comm_illumination / np.maximum(
        raw_total_by_object, config.epsilon
    )
    raw_sensing_illumination_fraction = raw_sensing_illumination / np.maximum(
        raw_total_by_object, config.epsilon
    )
    hbf_comm_illumination_fraction = hbf_comm_illumination / np.maximum(
        hbf_total_by_object, config.epsilon
    )
    hbf_sensing_illumination_fraction = hbf_sensing_illumination / np.maximum(
        hbf_total_by_object, config.epsilon
    )
    tolerance = max(
        config.epsilon,
        config.hbf_power_match_tolerance
        * max(raw_power_reference, hbf_power_reference, 1.0),
    )
    illumination_tolerance = max(
        config.epsilon,
        1.0e-8
        * max(
            float(np.max(np.abs(raw_metric_by_object), initial=0.0)),
            float(np.max(np.abs(hbf_metric_by_object), initial=0.0)),
            1.0,
        ),
    )
    return {
        "power_decomposition_by_rb": {
            "raw_communication_w": raw_comm_power.tolist(),
            "raw_dedicated_sensing_w": raw_sensing_power.tolist(),
            "hbf_communication_w": hbf_comm_power.tolist(),
            "hbf_dedicated_sensing_w": hbf_sensing_power.tolist(),
        },
        "power_decomposition_totals": {
            "raw_communication_w": float(np.sum(raw_comm_power)),
            "raw_dedicated_sensing_w": float(np.sum(raw_sensing_power)),
            "raw_total_w": raw_power_total,
            "hbf_communication_w": float(np.sum(hbf_comm_power)),
            "hbf_dedicated_sensing_w": float(np.sum(hbf_sensing_power)),
            "hbf_total_w": hbf_power_total,
        },
        "raw_communication_physical_power_by_rb": raw_comm_power.tolist(),
        "raw_dedicated_sensing_physical_power_by_rb": (
            raw_sensing_power.tolist()
        ),
        "raw_communication_physical_power_total": float(
            np.sum(raw_comm_power)
        ),
        "raw_dedicated_sensing_physical_power_total": float(
            np.sum(raw_sensing_power)
        ),
        "raw_communication_power_fraction": raw_comm_fraction,
        "raw_dedicated_sensing_power_fraction": raw_sensing_fraction,
        "hbf_communication_physical_power_by_rb": hbf_comm_power.tolist(),
        "hbf_dedicated_sensing_physical_power_by_rb": (
            hbf_sensing_power.tolist()
        ),
        "hbf_communication_physical_power_total": float(
            np.sum(hbf_comm_power)
        ),
        "hbf_dedicated_sensing_physical_power_total": float(
            np.sum(hbf_sensing_power)
        ),
        "hbf_communication_power_fraction": hbf_comm_fraction,
        "hbf_dedicated_sensing_power_fraction": hbf_sensing_fraction,
        "power_decomposition_reconciliation_tolerance_w": tolerance,
        "raw_power_decomposition_reconciled": bool(
            abs(raw_power_total - raw_power_reference) <= tolerance
        ),
        "hbf_power_decomposition_reconciled": bool(
            abs(hbf_power_total - hbf_power_reference) <= tolerance
        ),
        "illumination_decomposition_by_object": {
            "raw_communication": raw_comm_illumination.tolist(),
            "raw_dedicated_sensing": raw_sensing_illumination.tolist(),
            "raw_total": raw_total_by_object.tolist(),
            "hbf_communication": hbf_comm_illumination.tolist(),
            "hbf_dedicated_sensing": hbf_sensing_illumination.tolist(),
            "hbf_total": hbf_total_by_object.tolist(),
        },
        "illumination_decomposition_pair_by_object_rb": {
            "raw_communication": raw_comm_pair.tolist(),
            "raw_dedicated_sensing": raw_sensing_pair.tolist(),
            "hbf_communication": hbf_comm_pair.tolist(),
            "hbf_dedicated_sensing": hbf_sensing_pair.tolist(),
        },
        "raw_sensing_illumination_from_communication_by_object": (
            raw_comm_illumination.tolist()
        ),
        "raw_sensing_illumination_from_dedicated_by_object": (
            raw_sensing_illumination.tolist()
        ),
        "raw_communication_illumination_fraction_by_object": (
            raw_comm_illumination_fraction.tolist()
        ),
        "raw_dedicated_illumination_fraction_by_object": (
            raw_sensing_illumination_fraction.tolist()
        ),
        "hbf_sensing_illumination_from_communication_by_object": (
            hbf_comm_illumination.tolist()
        ),
        "hbf_sensing_illumination_from_dedicated_by_object": (
            hbf_sensing_illumination.tolist()
        ),
        "hbf_communication_illumination_fraction_by_object": (
            hbf_comm_illumination_fraction.tolist()
        ),
        "hbf_dedicated_illumination_fraction_by_object": (
            hbf_sensing_illumination_fraction.tolist()
        ),
        "illumination_decomposition_reconciliation_tolerance": (
            illumination_tolerance
        ),
        "raw_illumination_decomposition_reconciled": bool(
            np.allclose(
                raw_total_by_object,
                raw_metric_by_object,
                rtol=0.0,
                atol=illumination_tolerance,
            )
        ),
        "hbf_illumination_decomposition_reconciled": bool(
            np.allclose(
                hbf_total_by_object,
                hbf_metric_by_object,
                rtol=0.0,
                atol=illumination_tolerance,
            )
        ),
    }


def evaluate_factor_performance(
    reconstruction: np.ndarray,
    slices: dict[str, slice],
    communication_channels: np.ndarray,
    sensing_channels: np.ndarray,
    schedule: ScheduleAction,
    config: SystemConfig,
    gamma: np.ndarray,
    weights: np.ndarray,
    *,
    sensing_context: SensingObjectiveContext | None = None,
) -> dict[str, Any]:
    desired = np.zeros((config.num_rb, config.num_users), dtype=float)
    comm_interference = np.zeros_like(desired)
    sensing_interference = np.zeros_like(desired)
    sinr = np.zeros_like(desired)
    pair_illumination = np.zeros(
        (config.num_objects, config.num_rb), dtype=float
    )
    per_rb_power = np.sum(np.abs(reconstruction) ** 2, axis=(1, 2))
    for b in range(config.num_rb):
        user_factors = {
            k: reconstruction[b, :, slices[f"user_{k}"]]
            for k in range(config.num_users)
        }
        sensing_factor = reconstruction[b, :, slices["sensing"]]
        for k in np.flatnonzero(schedule.M_c[b]):
            h = communication_channels[int(k), b]
            desired[b, k] = _factor_gain(h, user_factors[int(k)])
            comm_interference[b, k] = sum(
                _factor_gain(h, factor)
                for j, factor in user_factors.items()
                if j != int(k)
            )
            sensing_interference[b, k] = _factor_gain(h, sensing_factor)
        total_factors = [*user_factors.values(), sensing_factor]
        for u in np.flatnonzero(schedule.M_s[b]):
            pair_illumination[int(u), b] = sum(
                _factor_gain(sensing_channels[int(u), b], factor)
                for factor in total_factors
            )
    sensing_metrics = _resolved_sensing_metrics(
        pair_illumination, weights, sensing_context
    )
    rate_domain = evaluate_rate_domain(
        desired,
        comm_interference,
        sensing_interference,
        np.asarray(config.noise_power_comm, dtype=float),
        np.asarray(schedule.M_c, dtype=bool),
        float(config.rb_bandwidth),
    )
    return {
        "desired_w": rate_domain.useful_signal,
        "communication_interference_w": (
            rate_domain.communication_interference
        ),
        "sensing_interference_w": rate_domain.sensing_interference,
        "sinr": rate_domain.sinr,
        "rate_per_user_bps": rate_domain.rate_per_user_bps,
        **rate_domain.audit(),
        **sensing_metrics,
        "per_rb_power_w": per_rb_power,
        "total_power_w": float(np.sum(per_rb_power)),
    }


def _resolved_sensing_metrics(
    pair_illumination: np.ndarray,
    weights: np.ndarray,
    context: SensingObjectiveContext | None,
) -> dict[str, Any]:
    if context is not None:
        return sensing_metrics_from_pair_illumination(pair_illumination, context)
    illumination = np.sum(
        np.asarray(weights, dtype=float)
        * np.asarray(pair_illumination, dtype=float),
        axis=1,
    )
    weighted_sum = float(np.sum(illumination))
    return {
        "sensing_illumination_by_object": illumination.tolist(),
        "sensing_normalized_by_object": [None] * illumination.size,
        "sensing_normalized_min": None,
        "sensing_normalized_mean": None,
        "sensing_normalized_min_mean_utility": None,
        "q_abs_by_object": [None] * illumination.size,
        "q_abs_min": None,
        "q_abs_mean": None,
        "q_abs_capped_by_object": [None] * illumination.size,
        "q_abs_capped_mean": None,
        "q_abs_secondary_cap": None,
        "q_rel_by_object": [None] * illumination.size,
        "q_rel_mean": None,
        "relative_fairness_ratio": None,
        "relative_fairness_target": None,
        "relative_fairness_required_by_object": [None] * illumination.size,
        "relative_fairness_margin_by_object": [None] * illumination.size,
        "minimum_relative_fairness_margin": None,
        "first_failed_relative_fairness_object": None,
        "relative_fairness_satisfied": None,
        "relative_fairness_satisfied_by_object": None,
        "fairness_deficit": None,
        "lambda_fair": None,
        "fairness_penalty": None,
        "base_sensing_utility_before_fairness_penalty": weighted_sum,
        "penalized_sensing_utility_after_fairness_penalty": weighted_sum,
        "relative_fairness_is_fatal": False,
        "relative_fairness_diagnostics_finite": False,
        "absolute_floor_slack_by_object": [None] * illumination.size,
        "absolute_floor_total_slack": None,
        "absolute_floor_satisfied_by_object": None,
        "sensing_absolute_min_mean_floor_utility": None,
        "sensing_utility": weighted_sum,
        "weighted_sum_illumination": weighted_sum,
        "weighted_sum_illumination_semantics": "sum_only_baseline",
        "worst_sensing_object": None,
        "sensing_metric_valid": True,
    }


def _sensing_metric_audit(
    raw_metrics: dict[str, Any],
    hbf_metrics: dict[str, Any],
    context: SensingObjectiveContext,
) -> dict[str, Any]:
    return {
        "sensing_illumination_raw_by_object": raw_metrics[
            "sensing_illumination_by_object"
        ],
        "sensing_illumination_hbf_by_object": hbf_metrics[
            "sensing_illumination_by_object"
        ],
        "sensing_reference_by_object": [
            float(value) if np.isfinite(value) else None
            for value in context.reference_by_object
        ],
        "sensing_normalized_raw_by_object": raw_metrics[
            "sensing_normalized_by_object"
        ],
        "sensing_normalized_hbf_by_object": hbf_metrics[
            "sensing_normalized_by_object"
        ],
        "sensing_normalized_raw_min": raw_metrics[
            "sensing_normalized_min"
        ],
        "sensing_normalized_raw_mean": raw_metrics[
            "sensing_normalized_mean"
        ],
        "sensing_normalized_hbf_min": hbf_metrics[
            "sensing_normalized_min"
        ],
        "sensing_normalized_hbf_mean": hbf_metrics[
            "sensing_normalized_mean"
        ],
        "sensing_utility_raw": raw_metrics["sensing_utility"],
        "sensing_utility_hbf": hbf_metrics["sensing_utility"],
        "q_abs_raw_by_object": raw_metrics["q_abs_by_object"],
        "q_abs_raw_min": raw_metrics["q_abs_min"],
        "q_abs_raw_mean": raw_metrics["q_abs_mean"],
        "q_abs_capped_raw_by_object": raw_metrics[
            "q_abs_capped_by_object"
        ],
        "q_abs_capped_raw_mean": raw_metrics["q_abs_capped_mean"],
        "q_rel_raw_by_object": raw_metrics["q_rel_by_object"],
        "relative_fairness_ratio_raw": raw_metrics[
            "relative_fairness_ratio"
        ],
        "relative_fairness_required_raw_by_object": raw_metrics[
            "relative_fairness_required_by_object"
        ],
        "relative_fairness_margin_raw_by_object": raw_metrics[
            "relative_fairness_margin_by_object"
        ],
        "minimum_relative_fairness_margin_raw": raw_metrics[
            "minimum_relative_fairness_margin"
        ],
        "first_failed_relative_fairness_object_raw": raw_metrics[
            "first_failed_relative_fairness_object"
        ],
        "relative_fairness_satisfied_raw": raw_metrics[
            "relative_fairness_satisfied"
        ],
        "fairness_deficit_raw": raw_metrics["fairness_deficit"],
        "fairness_penalty_raw": raw_metrics["fairness_penalty"],
        "absolute_floor_slack_raw_by_object": raw_metrics[
            "absolute_floor_slack_by_object"
        ],
        "absolute_floor_total_slack_raw": raw_metrics[
            "absolute_floor_total_slack"
        ],
        "q_abs_hbf_by_object": hbf_metrics["q_abs_by_object"],
        "q_abs_hbf_min": hbf_metrics["q_abs_min"],
        "q_abs_hbf_mean": hbf_metrics["q_abs_mean"],
        "q_abs_capped_hbf_by_object": hbf_metrics[
            "q_abs_capped_by_object"
        ],
        "q_abs_capped_hbf_mean": hbf_metrics["q_abs_capped_mean"],
        "q_abs_secondary_cap": hbf_metrics["q_abs_secondary_cap"],
        "q_rel_hbf_by_object": hbf_metrics["q_rel_by_object"],
        "relative_fairness_ratio_hbf": hbf_metrics[
            "relative_fairness_ratio"
        ],
        "relative_fairness_satisfied_hbf_by_object": hbf_metrics[
            "relative_fairness_satisfied_by_object"
        ],
        "relative_fairness_target": hbf_metrics[
            "relative_fairness_target"
        ],
        "q_rel_by_object": hbf_metrics["q_rel_by_object"],
        "q_rel_mean": hbf_metrics["q_rel_mean"],
        "relative_fairness_required_by_object": hbf_metrics[
            "relative_fairness_required_by_object"
        ],
        "relative_fairness_margin_by_object": hbf_metrics[
            "relative_fairness_margin_by_object"
        ],
        "minimum_relative_fairness_margin": hbf_metrics[
            "minimum_relative_fairness_margin"
        ],
        "first_failed_relative_fairness_object": hbf_metrics[
            "first_failed_relative_fairness_object"
        ],
        "relative_fairness_satisfied": hbf_metrics[
            "relative_fairness_satisfied"
        ],
        "fairness_deficit": hbf_metrics["fairness_deficit"],
        "lambda_fair": hbf_metrics["lambda_fair"],
        "fairness_penalty": hbf_metrics["fairness_penalty"],
        "base_sensing_utility_before_fairness_penalty": hbf_metrics[
            "base_sensing_utility_before_fairness_penalty"
        ],
        "penalized_sensing_utility_after_fairness_penalty": hbf_metrics[
            "penalized_sensing_utility_after_fairness_penalty"
        ],
        "relative_fairness_is_fatal": False,
        "absolute_floor_slack_hbf_by_object": hbf_metrics[
            "absolute_floor_slack_by_object"
        ],
        "absolute_floor_total_slack_hbf": hbf_metrics[
            "absolute_floor_total_slack"
        ],
        "absolute_floor_satisfied_hbf_by_object": hbf_metrics[
            "absolute_floor_satisfied_by_object"
        ],
        "sensing_weighted_sum_raw_baseline": raw_metrics[
            "weighted_sum_illumination"
        ],
        "sensing_weighted_sum_hbf_baseline": hbf_metrics[
            "weighted_sum_illumination"
        ],
        "sensing_weighted_sum_baseline_semantics": "sum_only_baseline",
        "worst_sensing_object_raw": raw_metrics["worst_sensing_object"],
        "worst_sensing_object_hbf": hbf_metrics["worst_sensing_object"],
        "sensing_metric_raw_valid": raw_metrics["sensing_metric_valid"],
        "sensing_metric_hbf_valid": hbf_metrics["sensing_metric_valid"],
        "sensing_reward_authority": "realized_factorized_hbf",
        "raw_metric_not_used_as_reward": True,
        "actual_hbf_metric_available": True,
    }


def _psd_factor_all_modes(
    covariance: np.ndarray,
    positive_absolute_tolerance: float,
    positive_relative_tolerance: float,
    negative_absolute_tolerance: float,
    negative_relative_tolerance: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    matrix = _hermitian(covariance)
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values)[::-1]
    values = np.real(values[order])
    vectors = vectors[:, order]
    scale = max(float(values[0]) if values.size else 0.0, 0.0)
    machine_tolerance = (
        np.finfo(float).eps * matrix.shape[0] * max(scale, 1.0)
    )
    negative_tolerance = max(
        float(negative_absolute_tolerance),
        float(negative_relative_tolerance) * scale,
        machine_tolerance,
    )
    positive_tolerance = max(
        float(positive_absolute_tolerance),
        float(positive_relative_tolerance) * scale,
        machine_tolerance,
    )
    clipped = np.maximum(values, 0.0)
    psd_matrix = (vectors * clipped[None, :]) @ vectors.conjugate().T
    keep = clipped > positive_tolerance
    factor = vectors[:, keep] * np.sqrt(clipped[keep])[None, :]
    reconstructed = factor @ factor.conjugate().T
    original_power = max(float(np.real(np.trace(matrix))), 0.0)
    retained_power = float(np.sum(clipped[keep]))
    raw_norm = float(np.linalg.norm(matrix, "fro"))
    psd_norm = float(np.linalg.norm(psd_matrix, "fro"))
    psd_projection_absolute_error = float(np.linalg.norm(matrix - psd_matrix, "fro"))
    factorization_absolute_error = float(
        np.linalg.norm(psd_matrix - reconstructed, "fro")
    )
    psd_projection_relative_error = (
        psd_projection_absolute_error
        / max(raw_norm, float(positive_absolute_tolerance), np.finfo(float).eps)
    )
    factorization_relative_error = (
        factorization_absolute_error
        / max(psd_norm, float(positive_absolute_tolerance), np.finfo(float).eps)
    )
    return factor, {
        "original_rank": int(np.count_nonzero(clipped > positive_tolerance)),
        "retained_rank": int(factor.shape[1]),
        "original_digital_trace": original_power,
        "retained_digital_trace": retained_power,
        "retained_power_fraction": (
            retained_power / max(original_power, positive_absolute_tolerance)
            if original_power > positive_absolute_tolerance
            else 1.0
        ),
        "discarded_power": max(original_power - retained_power, 0.0),
        "minimum_eigenvalue": float(values[-1]) if values.size else 0.0,
        "eigenvalues_descending": values.tolist(),
        "eigenvalues_after_psd_clipping_descending": clipped.tolist(),
        "eigenvalue_threshold": positive_tolerance,
        "positive_eigenvalue_threshold": positive_tolerance,
        "negative_eigenvalue_cleanup_threshold": negative_tolerance,
        "negative_eigenvalues_within_cleanup_tolerance": bool(
            not values.size or float(values[-1]) >= -negative_tolerance
        ),
        "raw_frobenius_norm": raw_norm,
        "psd_frobenius_norm": psd_norm,
        "psd_projection_absolute_error": psd_projection_absolute_error,
        "psd_projection_relative_error": psd_projection_relative_error,
        "factorization_absolute_error": factorization_absolute_error,
        "factorization_relative_error": factorization_relative_error,
        "relative_covariance_reconstruction_error": factorization_relative_error,
    }


def _analog_audit(analog: np.ndarray, gram: np.ndarray) -> dict[str, Any]:
    ranks = [int(np.linalg.matrix_rank(matrix, tol=1.0e-10)) for matrix in analog]
    conditions = [
        float(np.linalg.cond(matrix)) if rank == matrix.shape[1] else float("inf")
        for matrix, rank in zip(analog, ranks)
    ]
    return {
        "fixed_analog_rank_by_rb": ranks,
        "fixed_analog_condition_number_by_rb": conditions,
        "fixed_analog_gram_by_rb": gram,
        "finite": bool(np.all(np.isfinite(analog))),
        "frequency_dependent_F_RF_by_rb_used": True,
        "fixed_analog_tensor_sha256": _array_hash(analog),
        "fixed_analog_gram_sha256": _array_hash(gram),
    }


def _scale_diagnostics(
    effective_comm: np.ndarray,
    effective_sensing: np.ndarray,
    gram: np.ndarray,
    schedule: ScheduleAction,
    weights: np.ndarray,
) -> dict[str, Any]:
    comm_norms = np.linalg.norm(effective_comm, axis=2).T[schedule.M_c]
    sensing_norms = np.asarray(
        [
            np.linalg.norm(effective_sensing[int(u), b])
            for b in range(schedule.M_s.shape[0])
            for u in np.flatnonzero(schedule.M_s[b])
        ],
        dtype=float,
    )
    sensing_scales = np.asarray(
        [
            weights[int(u), b] * np.linalg.norm(effective_sensing[int(u), b]) ** 2
            for b in range(schedule.M_s.shape[0])
            for u in np.flatnonzero(schedule.M_s[b])
        ],
        dtype=float,
    )
    gram_eigenvalues = np.asarray(
        [np.linalg.eigvalsh(_hermitian(value)) for value in gram], dtype=float
    )
    return {
        "effective_communication_norm_min": _finite_stat(comm_norms, "min"),
        "effective_communication_norm_max": _finite_stat(comm_norms, "max"),
        "effective_communication_norm_median": _finite_stat(comm_norms, "median"),
        "effective_sensing_norm_min": _finite_stat(sensing_norms, "min"),
        "effective_sensing_norm_max": _finite_stat(sensing_norms, "max"),
        "effective_sensing_norm_median": _finite_stat(sensing_norms, "median"),
        "sensing_objective_scale_min": _finite_stat(sensing_scales, "min"),
        "sensing_objective_scale_max": _finite_stat(sensing_scales, "max"),
        "sensing_objective_scale_median": _finite_stat(sensing_scales, "median"),
        "analog_gram_eigenvalue_min": float(np.min(gram_eigenvalues)),
        "analog_gram_eigenvalue_max": float(np.max(gram_eigenvalues)),
    }


def _finite_stat(values: np.ndarray, operation: str) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return 0.0
    if operation == "min":
        return float(np.min(finite))
    if operation == "max":
        return float(np.max(finite))
    if operation == "median":
        return float(np.median(finite))
    raise ValueError(f"unknown finite statistic {operation!r}")


def _stage1_solution_postcheck(
    *,
    problem: cp.Problem,
    C_vars: list[dict[int, cp.Variable]],
    S_vars: list[cp.Variable],
    zeta: cp.Variable,
    communication_variable_scale_w: np.ndarray,
    sensing_variable_scale_w: np.ndarray,
    effective_comm: np.ndarray,
    effective_sensing: np.ndarray,
    gram_by_rb: np.ndarray,
    schedule: ScheduleAction,
    config: SystemConfig,
    gamma_design: np.ndarray,
    sensing_weights: np.ndarray,
    sensing_context: SensingObjectiveContext,
    pair_scale_w: np.ndarray,
    power_budget: float,
    preservation: HBFCommunicationPreservationConfig,
) -> dict[str, Any]:
    missing_values = [
        variable.name()
        for variables in C_vars
        for variable in variables.values()
        if variable.value is None
    ]
    missing_values.extend(
        variable.name() for variable in S_vars if variable.value is None
    )
    if zeta.value is None:
        missing_values.append(zeta.name())
    if missing_values:
        return {
            "stage1_postcheck_valid": False,
            "stage1_postcheck_failure_reason": "missing_variable_values",
            "stage1_postcheck_missing_variables": missing_values,
        }

    r_count = config.num_rf_chains
    C_BB = np.zeros(
        (config.num_users, config.num_rb, r_count, r_count), dtype=complex
    )
    S_BB = np.zeros((config.num_rb, r_count, r_count), dtype=complex)
    for b in range(config.num_rb):
        for k, variable in C_vars[b].items():
            C_BB[k, b] = _hermitian(
                communication_variable_scale_w[k, b] * variable.value
            )
        S_BB[b] = _hermitian(
            sensing_variable_scale_w[b] * S_vars[b].value
        )
    raw_zeta = np.asarray(zeta.value, dtype=float)
    all_values_finite = bool(
        np.all(np.isfinite(C_BB))
        and np.all(np.isfinite(S_BB))
        and np.all(np.isfinite(raw_zeta))
    )

    covariance_matrices = [
        *(C_BB[k, b] for k in range(config.num_users) for b in range(config.num_rb)),
        *(S_BB[b] for b in range(config.num_rb)),
    ]
    eigenvalues = (
        [np.linalg.eigvalsh(matrix) for matrix in covariance_matrices]
        if all_values_finite
        else []
    )
    minimum_eigenvalue = (
        min(
            (float(np.min(values, initial=0.0)) for values in eigenvalues),
            default=0.0,
        )
        if all_values_finite
        else np.nan
    )
    maximum_eigenvalue_magnitude = (
        max(
            (float(np.max(np.abs(values), initial=0.0)) for values in eigenvalues),
            default=0.0,
        )
        if all_values_finite
        else np.nan
    )
    psd_tolerance = float(
        preservation.full_covariance_absolute_eigenvalue_tolerance
        + preservation.full_covariance_relative_eigenvalue_tolerance
        * maximum_eigenvalue_magnitude
    )
    psd_valid = bool(
        all_values_finite
        and np.isfinite(psd_tolerance)
        and minimum_eigenvalue >= -psd_tolerance
    )

    normalized_constraint_minimum = np.nan
    normalized_constraints_valid = False
    if all_values_finite:
        metrics = evaluate_full_covariance_performance(
            C_BB,
            S_BB,
            effective_comm,
            effective_sensing,
            schedule,
            config,
            gamma_design,
            sensing_weights,
            sensing_context=sensing_context,
        )
        normalized_constraints = (
            np.asarray(metrics["constraint_margin_w"], dtype=float) / pair_scale_w
            + raw_zeta
        )
        scheduled_constraints = normalized_constraints.T[schedule.M_c]
        normalized_constraint_minimum = float(
            np.min(scheduled_constraints, initial=0.0)
        )
        normalized_constraints_valid = bool(
            np.all(np.isfinite(scheduled_constraints))
            and normalized_constraint_minimum
            >= -preservation.full_covariance_post_constraint_normalized_tolerance
        )

    nonnegative_tolerance = float(
        preservation.full_covariance_post_constraint_normalized_tolerance
    )
    zeta_nonnegative_valid = bool(
        all_values_finite and np.min(raw_zeta, initial=0.0) >= -nonnegative_tolerance
    )
    unscheduled_zeta = raw_zeta.T[np.logical_not(schedule.M_c)]
    maximum_unscheduled_zeta = float(
        np.max(np.abs(unscheduled_zeta), initial=0.0)
    )
    unscheduled_zeta_valid = bool(
        np.isfinite(maximum_unscheduled_zeta)
        and maximum_unscheduled_zeta <= nonnegative_tolerance
    )

    exact_power_w = exact_rf_covariance_power(C_BB, S_BB, gram_by_rb)
    exact_power_valid = bool(
        np.isfinite(exact_power_w)
        and exact_power_w
        <= power_budget * (1.0 + config.hbf_power_match_tolerance)
        + config.epsilon
    )
    objective_value = (
        np.nan if problem.value is None else float(problem.value)
    )
    reconstructed_objective = float(np.sum(raw_zeta))
    objective_tolerance = float(
        max(
            preservation.full_covariance_post_constraint_normalized_tolerance
            * max(int(np.count_nonzero(schedule.M_c)), 1),
            10.0
            * preservation.full_covariance_solver_tolerance
            * max(abs(reconstructed_objective), 1.0),
        )
    )
    objective_difference = abs(objective_value - reconstructed_objective)
    objective_consistency_valid = bool(
        np.isfinite(objective_value)
        and np.isfinite(reconstructed_objective)
        and objective_difference <= objective_tolerance
    )
    checks = {
        "finite_values": all_values_finite,
        "psd": psd_valid,
        "normalized_constraints": normalized_constraints_valid,
        "zeta_nonnegative": zeta_nonnegative_valid,
        "unscheduled_zeta_zero": unscheduled_zeta_valid,
        "exact_power": exact_power_valid,
        "objective_consistency": objective_consistency_valid,
    }
    valid = bool(all(checks.values()))
    failed_checks = [name for name, passed in checks.items() if not passed]
    return {
        "stage1_postcheck_valid": valid,
        "stage1_postcheck_failure_reason": (
            "" if valid else "failed_checks:" + ",".join(failed_checks)
        ),
        "stage1_postcheck_checks": checks,
        "stage1_postcheck_all_values_finite": all_values_finite,
        "stage1_postcheck_minimum_covariance_eigenvalue": minimum_eigenvalue,
        "stage1_postcheck_psd_tolerance": psd_tolerance,
        "stage1_postcheck_minimum_normalized_constraint": (
            normalized_constraint_minimum
        ),
        "stage1_postcheck_maximum_unscheduled_zeta": maximum_unscheduled_zeta,
        "stage1_postcheck_exact_power_w": float(exact_power_w),
        "stage1_postcheck_power_budget_w": float(power_budget),
        "stage1_postcheck_problem_objective": objective_value,
        "stage1_postcheck_reconstructed_objective": reconstructed_objective,
        "stage1_postcheck_objective_absolute_difference": objective_difference,
        "stage1_postcheck_objective_tolerance": objective_tolerance,
    }


def _stage1_attempt_audit(
    problem: cp.Problem,
    *,
    field_prefix: str,
    solver: str,
    status: str,
    solver_options: dict[str, Any],
    solve_time: float,
    exc: BaseException | None = None,
) -> dict[str, Any]:
    stats = getattr(problem, "solver_stats", None)
    extra_stats = None if stats is None else getattr(stats, "extra_stats", None)
    solver_stats = {
        "solver_name": None if stats is None else getattr(stats, "solver_name", None),
        "solve_time": None if stats is None else getattr(stats, "solve_time", None),
        "setup_time": None if stats is None else getattr(stats, "setup_time", None),
        "num_iters": None if stats is None else getattr(stats, "num_iters", None),
        "extra_stats": _diagnostic_value(extra_stats),
    }
    return {
        f"{field_prefix}_solver": str(solver),
        f"{field_prefix}_status": str(status),
        f"{field_prefix}_exception_type": (
            None if exc is None else type(exc).__name__
        ),
        f"{field_prefix}_exception_message": None if exc is None else str(exc),
        f"{field_prefix}_traceback": None if exc is None else traceback.format_exc(),
        f"{field_prefix}_solver_options": dict(solver_options),
        f"{field_prefix}_solve_time": float(solve_time),
        f"{field_prefix}_num_iters": solver_stats["num_iters"],
        f"{field_prefix}_solver_stats": solver_stats,
        f"{field_prefix}_extra_stats": solver_stats["extra_stats"],
    }


def _solver_audit(
    problem: cp.Problem, solve_time: float, *, prefix: str = ""
) -> dict[str, Any]:
    stats = problem.solver_stats
    extra_stats = getattr(stats, "extra_stats", None)
    solver_stats = {
        "solver_name": getattr(stats, "solver_name", None),
        "solve_time": getattr(stats, "solve_time", None),
        "setup_time": getattr(stats, "setup_time", None),
        "num_iters": getattr(stats, "num_iters", None),
        "extra_stats": _diagnostic_value(extra_stats),
    }
    return {
        f"{prefix}solver_status": str(problem.status),
        f"{prefix}solver_name": str(stats.solver_name),
        f"{prefix}objective_value": (
            float(problem.value) if problem.value is not None else np.nan
        ),
        f"{prefix}solve_time_seconds": float(solve_time),
        f"{prefix}solver_reported_solve_time_seconds": (
            None if stats.solve_time is None else float(stats.solve_time)
        ),
        f"{prefix}solver_iterations": (
            None if stats.num_iters is None else int(stats.num_iters)
        ),
        f"{prefix}solver_stats": solver_stats,
        f"{prefix}extra_stats": solver_stats["extra_stats"],
    }


def _solver_exception_audit(
    problem: cp.Problem,
    exc: BaseException,
    solve_time: float,
    *,
    selected_solver: str,
    solver_options: dict[str, Any],
    prefix: str,
) -> dict[str, Any]:
    stats = getattr(problem, "solver_stats", None)
    extra_stats = None if stats is None else getattr(stats, "extra_stats", None)
    solver_stats = {
        "solver_name": None if stats is None else getattr(stats, "solver_name", None),
        "solve_time": None if stats is None else getattr(stats, "solve_time", None),
        "setup_time": None if stats is None else getattr(stats, "setup_time", None),
        "num_iters": None if stats is None else getattr(stats, "num_iters", None),
        "extra_stats": _diagnostic_value(extra_stats),
    }
    metrics = problem.size_metrics
    psd_cone_dimensions = [
        int(constraint.shape[0])
        for constraint in problem.constraints
        if constraint.__class__.__name__ == "PSD" and len(constraint.shape) == 2
    ]
    return {
        "exception_type": type(exc).__name__,
        "exception_module": type(exc).__module__,
        "exception_qualified_type": (
            f"{type(exc).__module__}.{type(exc).__qualname__}"
        ),
        "exception_mro": [
            f"{item.__module__}.{item.__qualname__}"
            for item in type(exc).mro()
        ],
        "exception_repr": repr(exc),
        "exception_message": str(exc),
        "exception_cause_type": (
            None
            if exc.__cause__ is None
            else (
                f"{type(exc.__cause__).__module__}."
                f"{type(exc.__cause__).__qualname__}"
            )
        ),
        "exception_cause_message": (
            None if exc.__cause__ is None else str(exc.__cause__)
        ),
        "exception_context_type": (
            None
            if exc.__context__ is None
            else (
                f"{type(exc.__context__).__module__}."
                f"{type(exc.__context__).__qualname__}"
            )
        ),
        "exception_context_message": (
            None if exc.__context__ is None else str(exc.__context__)
        ),
        "traceback": traceback.format_exc(),
        "cvxpy_problem_status": (
            None if problem.status is None else str(problem.status)
        ),
        "selected_solver": str(selected_solver),
        "solver_options": dict(solver_options),
        f"{prefix}solve_time_seconds": float(solve_time),
        "solver_stats": solver_stats,
        "num_iters": solver_stats["num_iters"],
        "extra_stats": solver_stats["extra_stats"],
        "variable_dimensions": [
            {
                "name": str(variable.name()),
                "shape": [int(value) for value in variable.shape],
                "size": int(variable.size),
            }
            for variable in problem.variables()
        ],
        "psd_cone_dimensions": psd_cone_dimensions,
        "psd_cone_count": len(psd_cone_dimensions),
        "scalar_variable_count": int(metrics.num_scalar_variables),
        "scalar_equality_count": int(metrics.num_scalar_eq_constr),
        "scalar_inequality_count": int(metrics.num_scalar_leq_constr),
    }


def _reraise_control_flow_exception(exc: BaseException) -> None:
    if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
        raise exc


def _diagnostic_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _diagnostic_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_diagnostic_value(item) for item in value]
    return repr(value)


def _solver_options(
    preservation: HBFCommunicationPreservationConfig,
    solver: str | None = None,
) -> dict[str, Any]:
    selected_solver = preservation.repair_solver if solver is None else str(solver).upper()
    if selected_solver == "SCS":
        return {
            "eps": float(preservation.full_covariance_scs_epsilon),
            "max_iters": int(preservation.full_covariance_scs_max_iterations),
            "normalize": bool(preservation.full_covariance_scs_normalize),
            "verbose": bool(preservation.full_covariance_solver_verbose),
        }
    if selected_solver != "CLARABEL":
        raise ValueError(
            "M4 supports only explicitly selected CLARABEL or SCS solvers"
        )
    tolerance = float(preservation.full_covariance_solver_tolerance)
    return {
        "max_iter": int(preservation.maximum_repair_iterations),
        "tol_gap_abs": tolerance,
        "tol_gap_rel": tolerance,
        "tol_feas": tolerance,
        "equilibrate_enable": bool(
            preservation.full_covariance_solver_equilibrate_enable
        ),
        "verbose": bool(preservation.full_covariance_solver_verbose),
    }


def _failed_result(
    config: SystemConfig,
    *,
    status: str,
    audit: dict[str, Any],
    C_BB: np.ndarray | None = None,
    S_BB: np.ndarray | None = None,
    xi: np.ndarray | None = None,
) -> FullCovarianceDigitalResult:
    r_count = config.num_rf_chains
    C = (
        np.zeros((config.num_users, config.num_rb, r_count, r_count), dtype=complex)
        if C_BB is None
        else np.asarray(C_BB, dtype=complex)
    )
    S = (
        np.zeros((config.num_rb, r_count, r_count), dtype=complex)
        if S_BB is None
        else np.asarray(S_BB, dtype=complex)
    )
    slack = (
        np.zeros((config.num_users, config.num_rb), dtype=float)
        if xi is None
        else np.asarray(xi, dtype=float)
    )
    slices = {f"user_{k}": slice(0, 0) for k in range(config.num_users)}
    slices["sensing"] = slice(0, 0)
    detailed_audit = dict(audit)
    detailed_audit.setdefault(
        "full_covariance_stage1_status",
        str(detailed_audit.get("stage1_solver_status", "not_run")),
    )
    detailed_audit.setdefault(
        "full_covariance_stage2_status",
        str(detailed_audit.get("stage2_solver_status", "not_run")),
    )
    detailed_audit.setdefault("stage2_solver_status", "not_run")
    detailed_audit.setdefault("stage2_status", "not_run")
    detailed_audit.setdefault("selected_stage2_solver", "not_run")
    detailed_audit.setdefault("primary_stage2_solver", "not_run")
    detailed_audit.setdefault("primary_stage2_status", "not_run")
    detailed_audit.setdefault("fallback_solver", "not_run")
    detailed_audit.setdefault("fallback_status", "not_run")
    detailed_audit.setdefault("full_covariance_final_status", status)
    detailed_audit.setdefault("post_factorization_status", "not_run")
    detailed_audit.setdefault("post_gamma_status", "not_run")
    detailed_audit.setdefault("post_rate_target_status", "not_run")
    detailed_audit.setdefault("post_power_status", "not_run")
    detailed_audit.setdefault("gamma_evaluation_status", "not_run")
    detailed_audit.setdefault("rate_evaluation_status", "not_run")
    detailed_audit.setdefault("power_evaluation_status", "not_run")
    detailed_audit.setdefault("sensing_evaluation_status", "not_run")
    detailed_audit.setdefault("factorization_evaluation_status", "not_run")
    detailed_audit.setdefault("raw_covariance_gamma_fraction", None)
    detailed_audit.setdefault("factorized_hbf_gamma_fraction", None)
    detailed_audit.setdefault("active_user_rate_target_fraction", None)
    detailed_audit.setdefault("raw_covariance_power_valid", None)
    detailed_audit.setdefault("physical_power_budget_valid", None)
    detailed_audit.setdefault("covariance_factor_power_consistency_valid", None)
    detailed_audit.setdefault("power_accounting_finite", None)
    detailed_audit.setdefault("all_final_power_checks_valid", None)
    detailed_audit.setdefault("raw_covariance_sensing_utility", None)
    detailed_audit.setdefault("factorized_hbf_sensing_utility", None)
    detailed_audit.setdefault("covariance_sensing_utility", None)
    detailed_audit.setdefault("post_factorization_sensing_utility", None)
    detailed_audit.setdefault("sensing_utility_hbf", None)
    detailed_audit.setdefault("sensing_normalized_hbf_by_object", None)
    detailed_audit.setdefault("sensing_normalized_hbf_min", None)
    detailed_audit.setdefault("sensing_normalized_hbf_mean", None)
    detailed_audit.setdefault("q_abs_hbf_by_object", None)
    detailed_audit.setdefault("q_abs_hbf_min", None)
    detailed_audit.setdefault("q_abs_hbf_mean", None)
    detailed_audit.setdefault("q_abs_capped_hbf_by_object", None)
    detailed_audit.setdefault("q_abs_capped_hbf_mean", None)
    detailed_audit.setdefault("q_rel_hbf_by_object", None)
    detailed_audit.setdefault("relative_fairness_ratio_hbf", None)
    detailed_audit.setdefault("relative_fairness_target", None)
    detailed_audit.setdefault("q_rel_by_object", None)
    detailed_audit.setdefault("q_rel_mean", None)
    detailed_audit.setdefault(
        "relative_fairness_required_by_object", None
    )
    detailed_audit.setdefault("relative_fairness_margin_by_object", None)
    detailed_audit.setdefault("minimum_relative_fairness_margin", None)
    detailed_audit.setdefault(
        "first_failed_relative_fairness_object", None
    )
    detailed_audit.setdefault("relative_fairness_satisfied", None)
    detailed_audit.setdefault("fairness_deficit", None)
    detailed_audit.setdefault("lambda_fair", None)
    detailed_audit.setdefault("fairness_penalty", None)
    detailed_audit.setdefault(
        "base_sensing_utility_before_fairness_penalty", None
    )
    detailed_audit.setdefault(
        "penalized_sensing_utility_after_fairness_penalty", None
    )
    detailed_audit.setdefault("relative_fairness_is_fatal", False)
    detailed_audit.setdefault("hard_postchecks_all_passed", False)
    detailed_audit.setdefault("absolute_floor_slack_hbf_by_object", None)
    detailed_audit.setdefault("absolute_floor_total_slack_hbf", None)
    detailed_audit.setdefault("raw_metric_not_used_as_reward", True)
    detailed_audit.setdefault("actual_hbf_metric_available", False)
    detailed_audit.setdefault("actual_hbf_reward_authority_confirmed", False)
    detailed_audit.setdefault(
        "sensing_reward_authority", "not_available_before_factorization"
    )
    detailed_audit.setdefault("factorization_valid", None)
    detailed_audit.setdefault("finite_metrics", None)
    detailed_audit.setdefault("fallback_used", False)
    return FullCovarianceDigitalResult(
        digital_by_rb=np.zeros((config.num_rb, r_count, 0), dtype=complex),
        reconstruction=np.zeros(
            (
                config.num_rb,
                int(audit.get("num_available_elements", config.num_active_ports)),
                0,
            ),
            dtype=complex,
        ),
        column_slices=slices,
        stream_map=[],
        C_BB=C,
        S_BB=S,
        xi=slack,
        objective_value=np.nan,
        status=status,
        audit={**detailed_audit, "final_status": status},
    )


def _hermitian(value: Any) -> np.ndarray:
    matrix = np.asarray(value, dtype=complex)
    return 0.5 * (matrix + matrix.conjugate().T)


def _quadratic(vector: np.ndarray, covariance: np.ndarray) -> float:
    return max(
        float(np.real(np.vdot(vector, np.asarray(covariance) @ vector))), 0.0
    )


def _factor_gain(vector: np.ndarray, factor: np.ndarray) -> float:
    response = np.asarray(vector, dtype=complex).conjugate() @ np.asarray(
        factor, dtype=complex
    )
    return float(np.sum(np.abs(response) ** 2))


def _array_hash(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()
