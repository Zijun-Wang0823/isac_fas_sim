from __future__ import annotations

from typing import Any

import numpy as np

from .metrics import evaluate_fast_metrics, sensing_reward_value
from .queue_ledger import offered_service_bits
from .ports import compute_matching_movement, compute_switching_cost, index_to_coordinate, repair_or_raise_invalid_ports
from .types import (
    DurationValidityMetrics,
    FastMetrics,
    SwitchingAvailability,
    SwitchingElementTrajectory,
    SwitchingPhaseMetrics,
    SystemConfig,
    TopRewardBreakdown,
    WallClockCycleMetrics,
)


def switching_interval_durations(
    switching_time: float, config: SystemConfig
) -> tuple[float, ...]:
    tau = max(float(switching_time), 0.0)
    fast_interval = float(config.pilot_time + config.data_time)
    if tau <= config.epsilon:
        return ()
    complete = int(np.floor(tau / fast_interval))
    residual = tau - complete * fast_interval
    values = [fast_interval] * complete
    if residual > config.epsilon:
        values.append(residual)
    return tuple(values)


def compute_switching_availability(
    previous_indices: Any,
    current_indices: Any,
    config: SystemConfig,
) -> SwitchingAvailability:
    previous = repair_or_raise_invalid_ports(previous_indices, config)
    current = repair_or_raise_invalid_ports(current_indices, config)
    movement = compute_matching_movement(previous, current, config)
    switching = compute_switching_cost(previous, current, config)
    previous_coords = index_to_coordinate(previous, config)
    post_coords = index_to_coordinate(current, config)

    survivor_mask = np.zeros(config.num_active_ports, dtype=bool)
    moving_mask = np.zeros(config.num_active_ports, dtype=bool)
    trajectories: list[SwitchingElementTrajectory] = []
    for fa_idx, assignment in enumerate(movement["assignments"]):
        for old_slot, new_slot in assignment:
            old_slot = int(old_slot)
            new_slot = int(new_slot)
            old_index = int(previous[fa_idx, old_slot])
            new_index = int(current[fa_idx, new_slot])
            old_flat = fa_idx * config.num_active_ports_per_fa + old_slot
            new_flat = fa_idx * config.num_active_ports_per_fa + new_slot
            distance = abs(old_index - new_index) * float(switching["candidate_spacing"])
            if old_index == new_index:
                survivor_mask[old_flat] = True
            else:
                moving_mask[old_flat] = True
            speed = float(config.movement_speed[fa_idx])
            trajectories.append(
                SwitchingElementTrajectory(
                    fa_index=fa_idx,
                    previous_slot=old_slot,
                    current_slot=new_slot,
                    previous_index=old_index,
                    current_index=new_index,
                    previous_flat_index=old_flat,
                    current_flat_index=new_flat,
                    movement_distance=float(distance),
                    completion_time=float(distance / speed),
                )
            )
    return SwitchingAvailability(
        survivor_mask=survivor_mask,
        moving_mask=moving_mask,
        survivor_coordinates=previous_coords[survivor_mask],
        post_coordinates=post_coords,
        trajectories=trajectories,
        switching_time=float(switching["tau_sw"]),
        switching_energy=float(switching["e_sw"]),
    )


def survivor_phase_config(config: SystemConfig, num_survivors: int) -> SystemConfig:
    raise RuntimeError(
        "fake-FA survivor configuration is prohibited; use an AvailableArrayView "
        "with the immutable physical SystemConfig"
    )


def zero_switching_phase_metrics(config: SystemConfig, service_duration: float) -> SwitchingPhaseMetrics:
    return SwitchingPhaseMetrics(
        rate_per_user=np.zeros(config.num_users, dtype=float),
        sensing_score=0.0,
        fd_slack=0.0,
        schedule=None,
        fd_status="not_solved_no_service",
        service_duration=float(service_duration),
        data_duty_factor=0.0,
        fd_backend=config.fd_backend,
        fd_dimension=0,
        fd_solve_time=0.0,
        fd_objective=0.0,
        fd_power_used=0.0,
        fd_fallback_reason="",
        metric_backend="FD",
        active_users=np.zeros(config.num_users, dtype=bool),
    )


def switching_phase_metrics_from_fd(
    *,
    channel,
    schedule,
    fd_result,
    config: SystemConfig,
    service_duration: float,
    data_duty_factor: float,
) -> SwitchingPhaseMetrics:
    metric = evaluate_fast_metrics(channel, fd_result, schedule, config)
    audit = fd_result.audit or {}
    return SwitchingPhaseMetrics(
        rate_per_user=metric.rate_per_user,
        sensing_score=metric.sensing_score,
        fd_slack=float(np.sum(np.maximum(fd_result.xi, 0.0))),
        schedule=schedule,
        fd_status=fd_result.status,
        service_duration=float(service_duration),
        data_duty_factor=float(data_duty_factor),
        fd_backend=str(audit.get("fd_backend_used", config.fd_backend)),
        fd_dimension=int(audit.get("reduced_dim_max", config.num_active_ports)),
        fd_solve_time=float(audit.get("fd_solve_time", 0.0)),
        fd_objective=float(fd_result.objective_value),
        fd_power_used=float(metric.total_power),
        fd_fallback_reason=str(audit.get("fd_fallback_reason", "")),
        metric_backend="FD",
        active_users=np.any(schedule.M_c, axis=0),
    )


def compute_wallclock_cycle_metrics(
    *,
    switching_phase: SwitchingPhaseMetrics,
    post_metrics: list[FastMetrics],
    post_qos_residuals: list[float],
    duration: int,
    tau_sw: float,
    queue_start: np.ndarray,
    rate_min: np.ndarray,
    config: SystemConfig,
) -> WallClockCycleMetrics:
    duration = int(duration)
    cycle_duration = float(tau_sw) + duration * (config.pilot_time + config.data_time)
    switching_service = offered_service_bits(
        switching_phase.rate_per_user,
        switching_phase.data_duty_factor * switching_phase.service_duration,
    )
    post_service = np.zeros(config.num_users, dtype=float)
    post_sensing = 0.0
    for metric in post_metrics:
        post_service += offered_service_bits(metric.rate_per_user, config.data_time)
        post_sensing += config.data_time * metric.sensing_score
    service_total = switching_service + post_service
    wallclock_rates = service_total / max(cycle_duration, config.reward_eps)
    switching_sensing = (
        switching_phase.data_duty_factor
        * switching_phase.service_duration
        * switching_phase.sensing_score
    )
    wallclock_sensing = (switching_sensing + post_sensing) / max(
        cycle_duration, config.reward_eps
    )
    arrivals = config.traffic_arrival_lambda * config.packet_size_bits * cycle_duration
    served = np.minimum(np.asarray(queue_start, dtype=float) + arrivals, service_total)
    ending_queues = np.maximum(np.asarray(queue_start, dtype=float) + arrivals - service_total, 0.0)
    rate_target = np.asarray(rate_min, dtype=float)
    active_users = switching_phase.active_users.copy()
    for metric in post_metrics:
        active_users |= metric.active_users
    rate_violations = np.where(
        active_users, np.maximum(rate_target - wallclock_rates, 0.0), 0.0
    )
    switching_slack_weight = switching_phase.data_duty_factor * switching_phase.service_duration
    post_slack_weight = duration * config.data_time
    slack_denom = switching_slack_weight + post_slack_weight + config.reward_eps
    switching_residual = (
        switching_phase.hbf_qos_residual
        if switching_phase.metric_backend == "HBF"
        else switching_phase.fd_slack
    )
    slack_wallclock = (
        switching_slack_weight * switching_residual
        + sum(config.data_time * float(slack) for slack in post_qos_residuals)
    ) / slack_denom
    return WallClockCycleMetrics(
        cycle_duration=cycle_duration,
        switching_service=switching_service,
        post_service=post_service,
        service_total=service_total,
        wallclock_rates=wallclock_rates,
        switching_sensing=float(switching_sensing),
        post_sensing=float(post_sensing),
        wallclock_sensing=float(wallclock_sensing),
        arrivals=arrivals,
        served=served,
        ending_queues=ending_queues,
        rate_violations=rate_violations,
        slack_wallclock=float(slack_wallclock),
        active_users=active_users,
    )


def compute_top_reward_from_wallclock_metrics(
    wallclock: WallClockCycleMetrics,
    *,
    switching_energy: float,
    config: SystemConfig,
    qos_epsilon_bps: float | None = None,
) -> tuple[float, dict[str, float]]:
    eps = config.reward_eps
    sensing_term = config.top_reward_sensing_weight * sensing_reward_value(
        wallclock.wallclock_sensing,
        reference=config.top_sensing_ref,
        eps=eps,
        config=config,
    )
    qos_epsilon = eps if qos_epsilon_bps is None else float(qos_epsilon_bps)
    rate_penalty = config.top_reward_rate_weight * float(
        np.sum(
            wallclock.rate_violations
            / (
                wallclock.wallclock_rates
                + wallclock.rate_violations
                + qos_epsilon
            )
        )
    )
    queue_penalty = (
        config.top_reward_queue_weight
        * float(np.sum(wallclock.ending_queues))
        / (config.num_users * config.reward_queue_ref + eps)
    )
    slack_penalty = (
        config.top_reward_slack_weight
        * wallclock.slack_wallclock
        / (config.top_slack_ref + eps)
    )
    energy_penalty = (
        config.reward_move_energy_weight
        * float(switching_energy)
        / (config.reward_move_energy_ref + eps)
    )
    reward = sensing_term - rate_penalty - queue_penalty - slack_penalty - energy_penalty
    breakdown = TopRewardBreakdown(
        sensing_term=sensing_term,
        rate_penalty=rate_penalty,
        queue_penalty=queue_penalty,
        slack_penalty=slack_penalty,
        energy_penalty=energy_penalty,
        reward=reward,
    ).as_dict()
    breakdown.update(
        {
            "wallclock_sensing": wallclock.wallclock_sensing,
            "wallclock_rate_mean": float(np.mean(wallclock.wallclock_rates)),
            "queue_end_sum": float(np.sum(wallclock.ending_queues)),
            "slack_wallclock": wallclock.slack_wallclock,
            "cycle_duration": wallclock.cycle_duration,
        }
    )
    return float(reward), breakdown


def duration_validity_metrics(
    *,
    duration: int,
    tau_sw: float,
    user_positions: np.ndarray,
    object_positions: np.ndarray,
    user_velocities: np.ndarray,
    object_velocities: np.ndarray,
    comm_channel_correlation: float,
    sensing_channel_correlation: float,
    config: SystemConfig,
) -> DurationValidityMetrics:
    cycle_duration = float(tau_sw) + int(duration) * (config.pilot_time + config.data_time)
    user_disp = (
        np.linalg.norm(np.asarray(user_velocities, dtype=float), axis=1) * cycle_duration
        if np.asarray(user_velocities).size
        else np.zeros(config.num_users)
    )
    obj_disp = (
        np.linalg.norm(np.asarray(object_velocities, dtype=float), axis=1) * cycle_duration
        if np.asarray(object_velocities).size
        else np.zeros(config.num_objects)
    )
    max_user = float(np.max(user_disp, initial=0.0))
    max_target = float(np.max(obj_disp, initial=0.0))
    max_disp = max(max_user, max_target)
    ranges = []
    if np.asarray(user_positions).size:
        ranges.append(np.min(np.linalg.norm(user_positions, axis=1)))
    if np.asarray(object_positions).size:
        ranges.append(np.min(np.linalg.norm(object_positions, axis=1)))
    min_range = float(min(ranges)) if ranges else 1.0
    disp_range_fraction = max_disp / max(min_range, config.epsilon)
    reasons = []
    arrays = (
        user_positions,
        object_positions,
        user_velocities,
        object_velocities,
    )
    if not np.isfinite(cycle_duration) or cycle_duration < 0.0:
        reasons.append("numerical_state_invalid")
    if any(not np.all(np.isfinite(np.asarray(value, dtype=float))) for value in arrays):
        reasons.append("numerical_state_invalid")
    return DurationValidityMetrics(
        duration_value=duration,
        cycle_duration=cycle_duration,
        max_user_displacement=max_user,
        max_target_displacement=max_target,
        displacement_wavelengths=max_disp / config.wavelength,
        displacement_range_fraction=disp_range_fraction,
        comm_channel_correlation=float(comm_channel_correlation),
        sensing_channel_correlation=float(sensing_channel_correlation),
        is_valid=not reasons,
        invalidity_reason=",".join(reasons),
    )
