from __future__ import annotations

from typing import Iterable

import numpy as np

from .sensing_objective import (
    FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
)
from .timing import compute_cycle_time
from .types import (
    ChannelBatch,
    CycleResult,
    FDResult,
    FastMetrics,
    ScheduleAction,
    SystemConfig,
)


def rx_covariance(fd_result: FDResult, rb_index: int) -> np.ndarray:
    if is_reduced_fd_result(fd_result):
        raise ValueError("rx_covariance cannot materialize a reduced FD result directly")
    if fd_result.C is None or fd_result.S is None:
        raise ValueError("FDResult does not contain dense covariance matrices")
    return np.sum(fd_result.C[:, rb_index], axis=0) + fd_result.S[rb_index]


def is_reduced_fd_result(fd_result: FDResult) -> bool:
    return (
        fd_result.reduced_bases is not None
        and fd_result.C_tilde is not None
        and fd_result.S_tilde is not None
    )


def scheduled_user_indicator(schedule: ScheduleAction) -> np.ndarray:
    """Return one entry per user indicating at least one assigned RB."""

    return np.any(np.asarray(schedule.M_c, dtype=bool), axis=0)


def active_user_qos_metrics(
    rate_per_user: np.ndarray,
    rate_min: np.ndarray,
    active_users: np.ndarray,
    *,
    eps: float = 1.0e-12,
) -> dict[str, float]:
    """Compute scheduled-user QoS separately from all-user service coverage."""

    rates = np.asarray(rate_per_user, dtype=float)
    targets = np.asarray(rate_min, dtype=float)
    active = np.asarray(active_users, dtype=bool)
    if rates.ndim != 1 or targets.shape != rates.shape or active.shape != rates.shape:
        raise ValueError("rate, target, and active-user vectors must have matching shapes")
    if not np.all(np.isfinite(rates)) or not np.all(np.isfinite(targets)):
        raise ValueError("rate and target vectors must be finite")
    if np.any(targets < 0.0) or not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("targets must be nonnegative and eps must be positive")
    count = int(np.count_nonzero(active))
    gap = np.where(active, np.maximum(targets - rates, 0.0), 0.0)
    normalized_violation = float(
        np.sum(gap / (targets + float(eps)))
    )
    if count:
        active_rates = rates[active]
        satisfaction = float(np.mean(active_rates >= targets[active]))
        rate_mean_active = float(np.mean(active_rates))
        rate_median_active = float(np.median(active_rates))
    else:
        satisfaction = float("nan")
        rate_mean_active = float("nan")
        rate_median_active = float("nan")
    return {
        "qos_violation": normalized_violation,
        "active_qos_satisfaction": satisfaction,
        "service_coverage": float(count / max(rates.size, 1)),
        "scheduled_user_count": float(count),
        "rate_mean_active": rate_mean_active,
        "rate_median_active": rate_median_active,
        "all_user_rate_coverage": float(np.mean(rates >= targets)),
    }


def _dense_vector_quadratic(vector: np.ndarray, covariance: np.ndarray) -> float:
    vec = np.asarray(vector, dtype=complex)
    cov = np.asarray(covariance, dtype=complex)
    return float(np.real(np.vdot(vec, cov @ vec)))


def _reduced_vector_quadratic(
    vector: np.ndarray, basis: np.ndarray, reduced_covariance: np.ndarray
) -> float:
    projected = np.asarray(basis, dtype=complex).conjugate().T @ np.asarray(
        vector, dtype=complex
    )
    cov = np.asarray(reduced_covariance, dtype=complex)
    return float(np.real(np.vdot(projected, cov @ projected)))


def _dense_comm_covariance(fd_result: FDResult, user_index: int, rb_index: int) -> np.ndarray:
    if fd_result.C is None:
        raise ValueError("FDResult does not contain dense communication covariance")
    return fd_result.C[user_index, rb_index]


def _dense_sensing_covariance(fd_result: FDResult, rb_index: int) -> np.ndarray:
    if fd_result.S is None:
        raise ValueError("FDResult does not contain dense sensing covariance")
    return fd_result.S[rb_index]


def _reduced_comm_covariance(
    fd_result: FDResult, user_index: int, rb_index: int
) -> np.ndarray:
    return np.asarray(fd_result.C_tilde[rb_index][user_index], dtype=complex)


def _reduced_sensing_covariance(fd_result: FDResult, rb_index: int) -> np.ndarray:
    return np.asarray(fd_result.S_tilde[rb_index], dtype=complex)


def compute_active_sinr(
    channel: ChannelBatch,
    fd_result: FDResult,
    schedule: ScheduleAction,
    config: SystemConfig,
) -> np.ndarray:
    channel.validate(config, num_available_elements=channel.h.shape[-1])
    schedule.validate(config)
    sinr = np.zeros((config.num_rb, config.num_users), dtype=float)
    reduced = is_reduced_fd_result(fd_result)
    for b in range(config.num_rb):
        basis = fd_result.reduced_bases[b] if reduced else None
        for k in range(config.num_users):
            if not schedule.M_c[b, k]:
                continue
            h_kb = channel.h[k, b]
            if reduced:
                desired = _reduced_vector_quadratic(
                    h_kb, basis, _reduced_comm_covariance(fd_result, k, b)
                )
                inter_user = sum(
                    _reduced_vector_quadratic(
                        h_kb,
                        basis,
                        _reduced_comm_covariance(fd_result, other, b),
                    )
                    for other in range(config.num_users)
                    if other != k
                )
                sensing_interference = _reduced_vector_quadratic(
                    h_kb, basis, _reduced_sensing_covariance(fd_result, b)
                )
            else:
                desired = _dense_vector_quadratic(
                    h_kb, _dense_comm_covariance(fd_result, k, b)
                )
                inter_user = sum(
                    _dense_vector_quadratic(
                        h_kb, _dense_comm_covariance(fd_result, other, b)
                    )
                    for other in range(config.num_users)
                    if other != k
                )
                sensing_interference = _dense_vector_quadratic(
                    h_kb, _dense_sensing_covariance(fd_result, b)
                )
            denominator = inter_user + sensing_interference + config.noise_power_comm[k]
            sinr[b, k] = max(float(desired), 0.0) / max(float(denominator), config.epsilon)
    return sinr


def compute_active_sensing_score(
    channel: ChannelBatch,
    fd_result: FDResult,
    schedule: ScheduleAction,
    config: SystemConfig,
    sensing_weights: np.ndarray | None = None,
) -> float:
    channel.validate(config, num_available_elements=channel.h.shape[-1])
    schedule.validate(config)
    if sensing_weights is None:
        weights = np.ones((config.num_objects, config.num_rb), dtype=float)
    else:
        weights = np.asarray(sensing_weights, dtype=float)
        if weights.shape == (config.num_rb, config.num_objects):
            weights = weights.T
        if weights.shape != (config.num_objects, config.num_rb):
            raise ValueError("sensing_weights must have shape [U, B] or [B, U]")

    score = 0.0
    reduced = is_reduced_fd_result(fd_result)
    for b in range(config.num_rb):
        if reduced:
            basis = fd_result.reduced_bases[b]
            R_x_b = _reduced_sensing_covariance(fd_result, b).copy()
            for k in range(config.num_users):
                R_x_b = R_x_b + _reduced_comm_covariance(fd_result, k, b)
        else:
            R_x_b = rx_covariance(fd_result, b)
        for u in range(config.num_objects):
            if schedule.M_s[b, u]:
                if reduced:
                    score += weights[u, b] * _reduced_vector_quadratic(
                        channel.a[u, b], basis, R_x_b
                    )
                else:
                    score += weights[u, b] * _dense_vector_quadratic(
                        channel.a[u, b], R_x_b
                    )
    return float(score)


def evaluate_fast_metrics(
    channel: ChannelBatch,
    fd_result: FDResult,
    schedule: ScheduleAction,
    config: SystemConfig,
    sensing_weights: np.ndarray | None = None,
) -> FastMetrics:
    sinr = compute_active_sinr(channel, fd_result, schedule, config)
    rate_per_user = np.sum(
        config.rb_bandwidth * np.log2(1.0 + sinr) * schedule.M_c,
        axis=0,
    )
    sensing_score = compute_active_sensing_score(
        channel, fd_result, schedule, config, sensing_weights=sensing_weights
    )
    if is_reduced_fd_result(fd_result):
        total_power = float(
            sum(
                np.real(
                    np.trace(_reduced_sensing_covariance(fd_result, b))
                    + sum(
                        np.trace(_reduced_comm_covariance(fd_result, k, b))
                        for k in range(config.num_users)
                    )
                )
                for b in range(config.num_rb)
            )
        )
    else:
        total_power = float(
            sum(
                np.real(np.trace(rx_covariance(fd_result, b)))
                for b in range(config.num_rb)
            )
        )
    return FastMetrics(
        sinr=sinr,
        rate_per_user=rate_per_user,
        sensing_score=sensing_score,
        total_power=total_power,
        backend="FD",
        qos_residual=np.maximum(np.asarray(fd_result.xi, dtype=float).T, 0.0),
        active_users=scheduled_user_indicator(schedule),
    )


def aggregate_cycle_metrics(
    fast_metrics: Iterable[FastMetrics],
    *,
    duration: int,
    tau_sw: float,
    e_sw: float,
    config: SystemConfig,
    circuit_power: float = 0.0,
    reward: float | None = None,
) -> CycleResult:
    metrics = list(fast_metrics)
    if len(metrics) != int(duration):
        raise ValueError("number of fast metrics must equal duration")
    cycle_time = compute_cycle_time(duration, tau_sw, config)
    rate_avg = (
        sum(config.data_time * metric.rate_per_user for metric in metrics) / cycle_time
    )
    sensing_avg = float(
        sum(config.data_time * metric.sensing_score for metric in metrics) / cycle_time
    )
    valid_sensing_values = [
        float(metric.sensing_score)
        for metric in metrics
        if metric.sensing_score_valid and np.isfinite(metric.sensing_score)
    ]
    all_sensing_valid = bool(
        len(valid_sensing_values) == len(metrics) and len(metrics) > 0
    )
    mean_valid_sensing = (
        float(np.mean(valid_sensing_values)) if valid_sensing_values else None
    )
    transmit_energy = float(
        sum(config.data_time * metric.total_power for metric in metrics)
    )
    energy_total = transmit_energy + float(e_sw) + cycle_time * float(circuit_power)
    return CycleResult(
        reward=sensing_avg if reward is None else float(reward),
        duration=duration,
        tau_sw=tau_sw,
        e_sw=e_sw,
        cycle_time=cycle_time,
        rate_avg=rate_avg,
        sensing_avg=sensing_avg,
        energy_total=energy_total,
        fast_metrics=metrics,
        mean_valid_fast_interval_sensing_utility=mean_valid_sensing,
        top_action_sensing_utility=(sensing_avg if all_sensing_valid else None),
        top_action_sensing_utility_valid=all_sensing_valid,
        top_action_valid=all_sensing_valid,
        active_users=np.any(
            np.stack([metric.active_users for metric in metrics], axis=0), axis=0
        ),
    )


def sensing_reward_value(
    sensing_utility: float,
    *,
    reference: float,
    eps: float,
    config: SystemConfig,
) -> float:
    value = float(sensing_utility)
    if config.sensing_objective_mode in {
        NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
        FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    }:
        return value
    return value / (float(reference) + float(eps))


def compute_top_reward(
    cycle: CycleResult,
    *,
    rate_min: np.ndarray,
    queue_lengths: np.ndarray,
    config: SystemConfig,
    qos_epsilon_bps: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute the Layer-1 reward from wall-clock ISAC utility and movement cost."""
    rate_target = np.asarray(rate_min, dtype=float)
    queue_end = np.asarray(queue_lengths, dtype=float)
    if rate_target.shape != (config.num_users,):
        raise ValueError("rate_min must have shape [num_users]")
    if queue_end.shape != (config.num_users,):
        raise ValueError("queue_lengths must have shape [num_users]")
    if not np.all(np.isfinite(rate_target)):
        raise ValueError("rate_min must contain finite values")
    if not np.all(np.isfinite(queue_end)):
        raise ValueError("queue_lengths must contain finite values")

    eps = config.reward_eps
    sensing_term = config.reward_sensing_weight * sensing_reward_value(
        cycle.sensing_avg,
        reference=config.reward_sensing_ref,
        eps=eps,
        config=config,
    )
    qos = active_user_qos_metrics(
        cycle.rate_avg,
        rate_target,
        cycle.active_users,
        eps=eps if qos_epsilon_bps is None else float(qos_epsilon_bps),
    )
    rate_violation_penalty = config.reward_rate_weight * qos["qos_violation"]
    queue_penalty = (
        config.reward_queue_weight
        * float(np.sum(queue_end))
        / (config.num_users * config.reward_queue_ref + eps)
    )
    movement_time_penalty = (
        config.reward_move_time_weight
        * float(cycle.tau_sw)
        / (float(cycle.cycle_time) + eps)
    )
    movement_energy_penalty = (
        config.reward_move_energy_weight
        * float(cycle.e_sw)
        / (config.reward_move_energy_ref + eps)
    )
    isac_utility = sensing_term - rate_violation_penalty - queue_penalty
    movement_cost = movement_time_penalty + movement_energy_penalty
    reward = isac_utility - movement_cost
    breakdown = {
        "sensing_term": sensing_term,
        "rate_violation_penalty": rate_violation_penalty,
        "queue_penalty": queue_penalty,
        "movement_time_penalty": movement_time_penalty,
        "movement_energy_penalty": movement_energy_penalty,
        "isac_utility": isac_utility,
        "movement_cost": movement_cost,
        "reward": reward,
        "cycle_time": float(cycle.cycle_time),
        "tau_sw": float(cycle.tau_sw),
        "e_sw": float(cycle.e_sw),
        "active_qos_satisfaction": qos["active_qos_satisfaction"],
        "service_coverage": qos["service_coverage"],
        "scheduled_user_count": qos["scheduled_user_count"],
        "sensing_objective_is_normalized": float(
            config.sensing_objective_mode
            == NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION
        ),
    }
    return float(reward), breakdown


def compute_fast_reward(
    fast_metric: FastMetrics,
    *,
    rate_min: np.ndarray,
    queue_lengths: np.ndarray,
    fd_result: FDResult | None,
    schedule: ScheduleAction,
    config: SystemConfig,
    qos_epsilon_bps: float | None = None,
) -> tuple[float, dict[str, float | str]]:
    """Compute the Layer-2 reward from active-slot metrics only.

    This helper intentionally has no movement, switching, duration, or wall-clock
    arguments. Layer-1 movement costs belong only in ``compute_top_reward``.
    """
    rate_target = np.asarray(rate_min, dtype=float)
    queue_end = np.asarray(queue_lengths, dtype=float)
    if rate_target.shape != (config.num_users,):
        raise ValueError("rate_min must have shape [num_users]")
    if queue_end.shape != (config.num_users,):
        raise ValueError("queue_lengths must have shape [num_users]")
    if fast_metric.rate_per_user.shape != (config.num_users,):
        raise ValueError("fast_metric.rate_per_user must have shape [num_users]")
    schedule.validate(config)
    eps = config.fast_reward_eps
    sensing_term = config.fast_reward_sensing_weight * sensing_reward_value(
        fast_metric.sensing_score,
        reference=config.fast_reward_sensing_ref,
        eps=eps,
        config=config,
    )
    active_users = scheduled_user_indicator(schedule)
    qos = active_user_qos_metrics(
        fast_metric.rate_per_user,
        rate_target,
        active_users,
        eps=eps if qos_epsilon_bps is None else float(qos_epsilon_bps),
    )
    fast_rate_penalty = config.fast_reward_rate_weight * qos["qos_violation"]
    fast_queue_penalty = (
        config.fast_reward_queue_weight
        * float(np.sum(queue_end))
        / (config.num_users * config.reward_queue_ref + eps)
    )
    if fast_metric.backend == "HBF":
        if fd_result is not None:
            raise ValueError("backend metric cross-wiring: HBF reward cannot consume FDResult")
        residual = np.asarray(fast_metric.qos_residual, dtype=float).T
        qos_backend = "HBF"
    else:
        if fd_result is None:
            raise ValueError("backend metric cross-wiring: FD reward requires FDResult")
        xi = np.asarray(fd_result.xi, dtype=float)
        if xi.shape != (config.num_users, config.num_rb):
            raise ValueError("fd_result.xi must have shape [num_users, num_rb]")
        residual = xi
        qos_backend = "FD"
    if residual.shape != (config.num_users, config.num_rb):
        if residual.shape == (config.num_rb, config.num_users):
            residual = residual.T
        else:
            raise ValueError("backend QoS residual must have shape [num_users, num_rb]")
    scheduled_residual = residual.T[schedule.M_c]
    scheduled_count = max(int(np.sum(schedule.M_c)), 1)
    normalized_slack = (
        float(np.sum(np.maximum(scheduled_residual, 0.0)))
        / scheduled_count
        / (config.fast_reward_slack_ref + eps)
    )
    fast_slack_penalty = config.fast_reward_slack_weight * normalized_slack
    reward = sensing_term - fast_rate_penalty - fast_queue_penalty - fast_slack_penalty
    breakdown = {
        "fast_sensing_term": sensing_term,
        "fast_rate_penalty": fast_rate_penalty,
        "fast_queue_penalty": fast_queue_penalty,
        "fast_slack_penalty": fast_slack_penalty,
        "normalized_fd_sinr_slack": normalized_slack,
        "normalized_backend_qos_residual": normalized_slack,
        "qos_residual_backend": qos_backend,
        "sensing_objective_is_normalized": float(
            config.sensing_objective_mode
            == NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION
        ),
        "active_qos_satisfaction": qos["active_qos_satisfaction"],
        "service_coverage": qos["service_coverage"],
        "scheduled_user_count": qos["scheduled_user_count"],
        "fast_reward": reward,
    }
    return float(reward), breakdown


def compute_service_capacity_metrics(
    actual_hbf_rate_bps: np.ndarray,
    target_rate_bps: np.ndarray,
    departure_bits: np.ndarray,
    available_queue_bits: np.ndarray,
    data_time_seconds: float,
    *,
    epsilon: float = 1.0e-12,
    epsilon_time: float = 1.0e-12,
) -> dict[str, np.ndarray | float]:
    """Measure useful and excess HBF service without changing queue dynamics."""

    rate = np.asarray(actual_hbf_rate_bps, dtype=float)
    target = np.asarray(target_rate_bps, dtype=float)
    departures = np.asarray(departure_bits, dtype=float)
    available = np.asarray(available_queue_bits, dtype=float)
    if not (rate.shape == target.shape == departures.shape == available.shape):
        raise ValueError("service-capacity inputs must have identical per-user shapes")
    if not all(np.all(np.isfinite(value)) for value in (rate, target, departures, available)):
        raise ValueError("service-capacity inputs must be finite")
    if np.any(rate < 0.0) or np.any(target < 0.0):
        raise ValueError("rates and targets must be nonnegative")
    if np.any(departures < 0.0) or np.any(available < 0.0):
        raise ValueError("departures and available queue bits must be nonnegative")
    data_time = float(data_time_seconds)
    if not np.isfinite(data_time) or data_time < 0.0:
        raise ValueError("data_time_seconds must be finite and nonnegative")
    eps = max(float(epsilon), np.finfo(float).tiny)
    eps_time = max(float(epsilon_time), np.finfo(float).tiny)
    offered = data_time * rate
    overshoot = rate / (target + eps)
    useful = departures / (offered + eps)
    queue_limited_rate = available / max(data_time, eps_time)
    wasted = np.maximum(rate - queue_limited_rate, 0.0)
    result: dict[str, np.ndarray | float] = {
        "rate_overshoot_ratio": overshoot,
        "offered_service_bits": offered,
        "useful_service_ratio": useful,
        "wasted_service_capacity_bps": wasted,
        "aggregate_offered_service_bits": float(np.sum(offered)),
        "aggregate_departure_bits": float(np.sum(departures)),
        "aggregate_wasted_service_capacity_bps": float(np.sum(wasted)),
    }
    if not all(
        np.all(np.isfinite(value))
        for value in result.values()
    ):
        raise FloatingPointError("service-capacity metrics must remain finite")
    return result
