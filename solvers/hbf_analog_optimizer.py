from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable

import numpy as np

from core.types import ChannelBatch, FDResult, ScheduleAction
from solvers.hbf_analog_refinement import (
    A1_MODE,
    A2_MODE,
    AnalogDesignConfig,
    a1_projection_objective,
    a2_objective_components,
    build_a1_covariance_targets,
    compute_analog_subspace_metrics,
    softmin_weights,
)
from solvers.hbf_communication_preservation import HBFCommunicationPreservationConfig
from solvers.hbf_grouped_ttd import _alternating_solve, _initializations
from solvers.hbf_hardware import (
    AvailableArrayView,
    HBFAnalogParameters,
    HBFHardwareConfig,
)


@dataclass
class AnalogFitResult:
    mode: str
    parameters: HBFAnalogParameters
    F_RF_by_rb: np.ndarray
    objective_components: dict[str, Any]
    audit: dict[str, Any]


def fit_analog_candidate(
    fd_result: FDResult,
    channel: ChannelBatch,
    schedule: ScheduleAction,
    rb_frequencies: Iterable[float],
    carrier_frequency: float,
    hardware_config: HBFHardwareConfig,
    available_array_view: AvailableArrayView,
    design_config: AnalogDesignConfig,
    *,
    sensing_weights: np.ndarray,
    warm_start: HBFAnalogParameters | None = None,
) -> AnalogFitResult:
    if design_config.mode == A1_MODE:
        return fit_a1_analog(
            fd_result,
            channel,
            schedule,
            rb_frequencies,
            carrier_frequency,
            hardware_config,
            available_array_view,
            design_config,
            sensing_weights=sensing_weights,
            warm_start=warm_start,
        )
    if design_config.mode == A2_MODE:
        return fit_a2_analog(
            fd_result,
            channel,
            schedule,
            rb_frequencies,
            carrier_frequency,
            hardware_config,
            available_array_view,
            design_config,
            sensing_weights=sensing_weights,
            warm_start=warm_start,
        )
    raise ValueError("fit_analog_candidate supports only A1 and A2")


def fit_a1_analog(
    fd_result: FDResult,
    channel: ChannelBatch,
    schedule: ScheduleAction,
    rb_frequencies: Iterable[float],
    carrier_frequency: float,
    hardware_config: HBFHardwareConfig,
    available_array_view: AvailableArrayView,
    design_config: AnalogDesignConfig,
    *,
    sensing_weights: np.ndarray,
    warm_start: HBFAnalogParameters | None = None,
) -> AnalogFitResult:
    if design_config.mode != A1_MODE:
        raise ValueError("fit_a1_analog requires A1 mode")
    target, comm_factors, sense_factors, target_audit = build_a1_covariance_targets(
        fd_result, design_config
    )
    candidates = _fit_weighted_target_candidates(
        target,
        rb_frequencies,
        carrier_frequency,
        hardware_config,
        available_array_view,
        design_config,
        warm_start=warm_start,
    )
    evaluated = []
    for candidate in candidates:
        components = a1_projection_objective(
            candidate.analog_by_rb,
            comm_factors,
            sense_factors,
            design_config,
        )
        evaluated.append((components["a1_total"], candidate, components))
    _, best, components = min(
        evaluated, key=lambda value: (value[0], value[1].initialization)
    )
    return AnalogFitResult(
        mode=A1_MODE,
        parameters=best.parameters.copy(),
        F_RF_by_rb=best.analog_by_rb.copy(),
        objective_components=components,
        audit={
            "target_audit": target_audit,
            "candidate_count": len(candidates),
            "candidate_initializations": [
                candidate.initialization for candidate in candidates
            ],
            "candidate_a1_objectives": [float(value[0]) for value in evaluated],
            "selected_initialization": best.initialization,
            "shared_phase_delay_assignment_across_rbs": True,
            "frequency_dependent_F_RF_by_rb": True,
        },
    )


def fit_a2_analog(
    fd_result: FDResult,
    channel: ChannelBatch,
    schedule: ScheduleAction,
    rb_frequencies: Iterable[float],
    carrier_frequency: float,
    hardware_config: HBFHardwareConfig,
    available_array_view: AvailableArrayView,
    design_config: AnalogDesignConfig,
    *,
    sensing_weights: np.ndarray,
    warm_start: HBFAnalogParameters | None = None,
) -> AnalogFitResult:
    if design_config.mode != A2_MODE:
        raise ValueError("fit_a2_analog requires A2 mode")
    a1_config = replace(design_config, mode=A1_MODE)
    a1_result = fit_a1_analog(
        fd_result,
        channel,
        schedule,
        rb_frequencies,
        carrier_frequency,
        hardware_config,
        available_array_view,
        a1_config,
        sensing_weights=sensing_weights,
        warm_start=warm_start,
    )
    _, comm_factors, sense_factors, target_audit = build_a1_covariance_targets(
        fd_result, design_config
    )
    current_parameters = a1_result.parameters.copy()
    current_analog = a1_result.F_RF_by_rb.copy()
    current_components, current_metrics = _a2_components_for_analog(
        current_analog,
        fd_result,
        channel,
        schedule,
        sensing_weights,
        comm_factors,
        sense_factors,
        design_config,
    )
    decisions: list[dict[str, Any]] = []
    total_candidates = 1
    for robust_iteration in range(design_config.robust_reweight_iterations):
        target = _build_a2_reweighted_target(
            fd_result,
            channel,
            schedule,
            sensing_weights,
            design_config,
            current_metrics["rho_sense"],
        )
        candidates = _fit_weighted_target_candidates(
            target,
            rb_frequencies,
            carrier_frequency,
            hardware_config,
            available_array_view,
            design_config,
            warm_start=current_parameters,
        )
        total_candidates += len(candidates)
        evaluated = []
        for candidate in candidates:
            components, metrics = _a2_components_for_analog(
                candidate.analog_by_rb,
                fd_result,
                channel,
                schedule,
                sensing_weights,
                comm_factors,
                sense_factors,
                design_config,
            )
            evaluated.append((components["a2_total"], candidate, components, metrics))
        best_value, best, best_components, best_metrics = min(
            evaluated, key=lambda value: (value[0], value[1].initialization)
        )
        accepted = bool(
            best_value
            <= current_components["a2_total"]
            + 1.0e-12 * max(abs(current_components["a2_total"]), 1.0)
        )
        decisions.append(
            {
                "robust_iteration": int(robust_iteration),
                "objective_before": float(current_components["a2_total"]),
                "candidate_objectives": [float(value[0]) for value in evaluated],
                "selected_initialization": best.initialization,
                "selected_objective": float(best_value),
                "accepted": accepted,
            }
        )
        if accepted:
            current_parameters = best.parameters.copy()
            current_analog = best.analog_by_rb.copy()
            current_components = best_components
            current_metrics = best_metrics
    return AnalogFitResult(
        mode=A2_MODE,
        parameters=current_parameters,
        F_RF_by_rb=current_analog,
        objective_components=current_components,
        audit={
            "target_audit": target_audit,
            "a1_initial_objective": float(a1_result.objective_components["a1_total"]),
            "robust_reweight_iterations": design_config.robust_reweight_iterations,
            "robust_reweight_decisions": decisions,
            "candidate_count": total_candidates,
            "shared_phase_delay_assignment_across_rbs": True,
            "frequency_dependent_F_RF_by_rb": True,
            "analog_subspace_metrics": {
                "aggregate": current_metrics["aggregate"],
                "per_rb": current_metrics["per_rb"],
                "lambda_sense_subspace": current_metrics[
                    "lambda_sense_subspace"
                ],
            },
        },
    )


def _a2_components_for_analog(
    analog: np.ndarray,
    fd_result: FDResult,
    channel: ChannelBatch,
    schedule: ScheduleAction,
    sensing_weights: np.ndarray,
    comm_factors: list[np.ndarray],
    sense_factors: list[np.ndarray],
    design_config: AnalogDesignConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    metrics = compute_analog_subspace_metrics(
        analog,
        channel,
        fd_result,
        schedule,
        sensing_weights=sensing_weights,
        pseudoinverse_rcond=design_config.pseudoinverse_rcond,
        epsilon=design_config.epsilon,
    )
    a1_components = a1_projection_objective(
        analog, comm_factors, sense_factors, design_config
    )
    components = a2_objective_components(
        a1_components,
        metrics["rho_comm"],
        metrics["rho_sense"],
        schedule,
        sensing_weights,
        design_config,
    )
    return components, metrics


def _build_a2_reweighted_target(
    fd_result: FDResult,
    channel: ChannelBatch,
    schedule: ScheduleAction,
    sensing_weights: np.ndarray,
    config: AnalogDesignConfig,
    current_rho_sense: np.ndarray,
) -> np.ndarray:
    base, _, _, _ = build_a1_covariance_targets(fd_result, config)
    b_count, n_count = base.shape[:2]
    k_count = schedule.M_c.shape[1]
    u_count = schedule.M_s.shape[1]
    target = np.zeros(
        (b_count, n_count, base.shape[2] + k_count + u_count), dtype=complex
    )
    target[:, :, : base.shape[2]] = base
    comm_count = max(int(np.count_nonzero(schedule.M_c)), 1)
    sense_weight_values = np.asarray(sensing_weights, dtype=float).T[schedule.M_s]
    sense_weight_total = max(float(np.sum(sense_weight_values)), config.epsilon)
    robust_values = np.asarray(current_rho_sense, dtype=float)[schedule.M_s]
    robust_weights = softmin_weights(robust_values, config.beta)
    robust_by_pair = np.zeros_like(schedule.M_s, dtype=float)
    robust_by_pair[schedule.M_s] = robust_weights
    for b in range(b_count):
        for k in np.flatnonzero(schedule.M_c[b]):
            vector = channel.h[int(k), b]
            norm = max(float(np.linalg.norm(vector)), np.sqrt(config.epsilon))
            coefficient = np.sqrt(config.lambda_projection_comm / comm_count)
            target[b, :, base.shape[2] + int(k)] = coefficient * vector / norm
        for u in np.flatnonzero(schedule.M_s[b]):
            vector = channel.a[int(u), b]
            norm = max(float(np.linalg.norm(vector)), np.sqrt(config.epsilon))
            base_weight = (
                float(sensing_weights[int(u), b]) / sense_weight_total
            )
            coefficient_squared = (
                config.lambda_projection_sense * base_weight
                + config.lambda_softmin * robust_by_pair[b, int(u)]
            )
            target[b, :, base.shape[2] + k_count + int(u)] = (
                np.sqrt(max(coefficient_squared, 0.0)) * vector / norm
            )
    return target


def _fit_weighted_target_candidates(
    target: np.ndarray,
    rb_frequencies: Iterable[float],
    carrier_frequency: float,
    hardware_config: HBFHardwareConfig,
    available_array_view: AvailableArrayView,
    design_config: AnalogDesignConfig,
    *,
    warm_start: HBFAnalogParameters | None,
):
    frequencies = np.asarray(tuple(rb_frequencies), dtype=float)
    hardware = replace(
        hardware_config, max_iterations=design_config.analog_iteration_count
    )
    column_weights = np.ones((target.shape[0], target.shape[2]), dtype=float)
    initial_states = _initializations(
        target,
        frequencies,
        float(carrier_frequency),
        hardware,
        available_array_view,
        warm_start=warm_start,
        random_seed=design_config.random_seed,
        column_weights=column_weights,
    )
    preservation = HBFCommunicationPreservationConfig()
    return [
        _alternating_solve(
            target,
            frequencies,
            float(carrier_frequency),
            hardware,
            available_array_view,
            state,
            name,
            preservation,
            None,
            None,
            column_weights,
        )
        for name, state in initial_states
    ]
