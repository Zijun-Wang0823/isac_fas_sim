from __future__ import annotations

from typing import Iterable

import numpy as np

from .timing import compute_cycle_time
from .types import ChannelBatch, CycleResult, FDResult, FastMetrics, ScheduleAction, SystemConfig


def rx_covariance(fd_result: FDResult, rb_index: int) -> np.ndarray:
    return np.sum(fd_result.C[:, rb_index], axis=0) + fd_result.S[rb_index]


def compute_active_sinr(
    channel: ChannelBatch,
    fd_result: FDResult,
    schedule: ScheduleAction,
    config: SystemConfig,
) -> np.ndarray:
    channel.validate(config)
    schedule.validate(config)
    sinr = np.zeros((config.num_rb, config.num_users), dtype=float)
    for b in range(config.num_rb):
        for k in range(config.num_users):
            if not schedule.M_c[b, k]:
                continue
            H_kb = channel.H[k, b]
            desired = np.real(np.trace(H_kb @ fd_result.C[k, b]))
            inter_user = sum(
                np.real(np.trace(H_kb @ fd_result.C[other, b]))
                for other in range(config.num_users)
                if other != k
            )
            sensing_interference = np.real(np.trace(H_kb @ fd_result.S[b]))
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
    channel.validate(config)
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
    for b in range(config.num_rb):
        R_x_b = rx_covariance(fd_result, b)
        for u in range(config.num_objects):
            if schedule.M_s[b, u]:
                score += weights[u, b] * np.real(np.trace(channel.A[u, b] @ R_x_b))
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
    total_power = float(
        sum(np.real(np.trace(rx_covariance(fd_result, b))) for b in range(config.num_rb))
    )
    return FastMetrics(
        sinr=sinr,
        rate_per_user=rate_per_user,
        sensing_score=sensing_score,
        total_power=total_power,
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
    )
