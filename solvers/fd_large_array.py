from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linprog

from core.types import ChannelBatch, FDResult, ScheduleAction, SystemConfig
from solvers.fd_sdp import _gamma_matrix, _sensing_weights


@dataclass(frozen=True)
class _BeamTerm:
    rb_index: int
    label_index: int
    beam: np.ndarray

    @property
    def covariance_direction(self) -> np.ndarray:
        return np.outer(self.beam, self.beam.conjugate())


def solve_fd_large_array(
    channel: ChannelBatch,
    schedule: ScheduleAction,
    config: SystemConfig,
    *,
    gamma_min: Any = 0.0,
    sensing_weights: Any | None = None,
    slack_penalty: float = 1.0e3,
) -> FDResult:
    """Optimize scalar powers on fixed large-array covariance directions.

    This keeps the FD interface covariance-level: the evaluator still consumes
    full complex H/A matrices and PSD C/S covariances. The covariance directions
    are chosen from matched-filter communication and sensing beams, then power
    allocation is solved as a linear program with SINR slack variables.
    """

    n_a = int(channel.h.shape[-1])
    channel.validate(config, num_available_elements=n_a)
    schedule.validate(config)
    gamma = _gamma_matrix(gamma_min, config)
    weights = _sensing_weights(sensing_weights, config)
    if slack_penalty <= 0.0 or not np.isfinite(slack_penalty):
        raise ValueError("slack_penalty must be positive and finite")

    C = np.zeros(
        (config.num_users, config.num_rb, n_a, n_a), dtype=complex
    )
    S = np.zeros((config.num_rb, n_a, n_a), dtype=complex)
    xi = np.zeros((config.num_users, config.num_rb), dtype=float)

    comm_terms = _communication_beam_terms(channel, schedule, config)
    sensing_terms = _sensing_beam_terms(channel, schedule, config, weights)
    if not comm_terms and not sensing_terms:
        return FDResult(
            C=C,
            S=S,
            xi=xi,
            objective_value=0.0,
            status="large_array_power_optimized",
        )

    solution, _, status = _optimize_beam_powers(
        channel,
        schedule,
        config,
        weights,
        gamma,
        comm_terms,
        sensing_terms,
        slack_penalty=float(slack_penalty),
    )
    n_comm = len(comm_terms)
    n_sensing = len(sensing_terms)
    comm_powers = solution[:n_comm]
    sensing_powers = solution[n_comm : n_comm + n_sensing]
    slack_values = solution[n_comm + n_sensing :]

    for power, term in zip(comm_powers, comm_terms):
        C[term.label_index, term.rb_index] = power * term.covariance_direction
    for power, term in zip(sensing_powers, sensing_terms):
        S[term.rb_index] = power * term.covariance_direction
    for slack, term in zip(slack_values, comm_terms):
        xi[term.label_index, term.rb_index] = max(float(slack), 0.0)

    xi = _recompute_slack(channel, C, S, schedule, config, gamma)
    objective_value = _fd_objective_value(
        channel, C, S, xi, schedule, weights, config, float(slack_penalty)
    )

    return FDResult(
        C=C,
        S=S,
        xi=xi,
        objective_value=float(objective_value),
        status=status,
    )


def _communication_beam_terms(
    channel: ChannelBatch, schedule: ScheduleAction, config: SystemConfig
) -> list[_BeamTerm]:
    terms = []
    for b in range(config.num_rb):
        for k in np.flatnonzero(schedule.M_c[b]):
            terms.append(
                _BeamTerm(
                    rb_index=int(b),
                    label_index=int(k),
                    beam=_unit_vector(channel.h[k, b]),
                )
            )
    return terms


def _sensing_beam_terms(
    channel: ChannelBatch,
    schedule: ScheduleAction,
    config: SystemConfig,
    weights: np.ndarray,
) -> list[_BeamTerm]:
    terms = []
    for b in range(config.num_rb):
        selected_objects = np.flatnonzero(schedule.M_s[b])
        if not selected_objects.size:
            continue
        sensing_beam = np.zeros(channel.h.shape[-1], dtype=complex)
        for u in selected_objects:
            sensing_beam += weights[u, b] * _unit_vector(channel.a[u, b])
        terms.append(
            _BeamTerm(
                rb_index=int(b),
                label_index=-1,
                beam=_unit_vector(sensing_beam),
            )
        )
    return terms


def _optimize_beam_powers(
    channel: ChannelBatch,
    schedule: ScheduleAction,
    config: SystemConfig,
    weights: np.ndarray,
    gamma: np.ndarray,
    comm_terms: list[_BeamTerm],
    sensing_terms: list[_BeamTerm],
    *,
    slack_penalty: float,
) -> tuple[np.ndarray, float, str]:
    n_comm = len(comm_terms)
    n_sensing = len(sensing_terms)
    n_slack = n_comm
    n_vars = n_comm + n_sensing + n_slack
    objective = np.zeros(n_vars, dtype=float)

    power_terms = [*comm_terms, *sensing_terms]
    for var_idx, term in enumerate(power_terms):
        objective[var_idx] = -_sensing_objective_coefficient(
            channel, schedule, weights, term
        )
    objective[n_comm + n_sensing :] = slack_penalty

    total_power_row = np.zeros(n_vars, dtype=float)
    total_power_row[: n_comm + n_sensing] = 1.0
    A_ub = [total_power_row]
    b_ub = [config.p_max]

    sensing_by_rb = {term.rb_index: idx for idx, term in enumerate(sensing_terms)}
    for slack_idx, term in enumerate(comm_terms):
        row = np.zeros(n_vars, dtype=float)
        h_kb = channel.h[term.label_index, term.rb_index]
        desired = _vector_quadratic(h_kb, term.covariance_direction)
        row[slack_idx] -= desired
        for other_idx, other in enumerate(comm_terms):
            if other.rb_index != term.rb_index or other.label_index == term.label_index:
                continue
            row[other_idx] += gamma[term.label_index, term.rb_index] * _vector_quadratic(
                h_kb, other.covariance_direction
            )
        if term.rb_index in sensing_by_rb:
            sensing_idx = sensing_by_rb[term.rb_index]
            sensing_term = sensing_terms[sensing_idx]
            row[n_comm + sensing_idx] += gamma[
                term.label_index, term.rb_index
            ] * _vector_quadratic(h_kb, sensing_term.covariance_direction)
        row[n_comm + n_sensing + slack_idx] = -1.0
        A_ub.append(row)
        b_ub.append(
            -gamma[term.label_index, term.rb_index]
            * float(config.noise_power_comm[term.label_index])
        )

    result = linprog(
        objective,
        A_ub=np.asarray(A_ub, dtype=float),
        b_ub=np.asarray(b_ub, dtype=float),
        bounds=[(0.0, None)] * n_vars,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"large-array power allocation failed: {result.message}")

    return (
        np.maximum(np.asarray(result.x, dtype=float), 0.0),
        float(-result.fun),
        "large_array_power_optimized",
    )


def _sensing_objective_coefficient(
    channel: ChannelBatch,
    schedule: ScheduleAction,
    weights: np.ndarray,
    term: _BeamTerm,
) -> float:
    coefficient = 0.0
    covariance = term.covariance_direction
    for u in np.flatnonzero(schedule.M_s[term.rb_index]):
        coefficient += weights[u, term.rb_index] * _vector_quadratic(
            channel.a[u, term.rb_index], covariance
        )
    return float(coefficient)


def _recompute_slack(
    channel: ChannelBatch,
    C: np.ndarray,
    S: np.ndarray,
    schedule: ScheduleAction,
    config: SystemConfig,
    gamma: np.ndarray,
) -> np.ndarray:
    xi = np.zeros((config.num_users, config.num_rb), dtype=float)
    for b in range(config.num_rb):
        for k in np.flatnonzero(schedule.M_c[b]):
            desired = _vector_quadratic(channel.h[k, b], C[k, b])
            inter_user = sum(
                _vector_quadratic(channel.h[k, b], C[other, b])
                for other in range(config.num_users)
                if other != k
            )
            sensing_interference = _vector_quadratic(channel.h[k, b], S[b])
            required = gamma[k, b] * (
                inter_user + sensing_interference + config.noise_power_comm[k]
            )
            xi[k, b] = max(float(required - desired), 0.0)
    return xi


def _fd_objective_value(
    channel: ChannelBatch,
    C: np.ndarray,
    S: np.ndarray,
    xi: np.ndarray,
    schedule: ScheduleAction,
    weights: np.ndarray,
    config: SystemConfig,
    slack_penalty: float,
) -> float:
    objective = 0.0
    for b in range(config.num_rb):
        total_covariance = np.sum(C[:, b], axis=0) + S[b]
        for u in np.flatnonzero(schedule.M_s[b]):
            objective += weights[u, b] * _vector_quadratic(
                channel.a[u, b], total_covariance
            )
    return float(objective - slack_penalty * np.sum(xi))


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=complex)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.isfinite(norm):
        return np.zeros_like(arr)
    return arr / norm


def _real_quadratic(left: np.ndarray, covariance: np.ndarray) -> float:
    return float(np.real(np.trace(np.asarray(left, dtype=complex) @ covariance)))


def _vector_quadratic(vector: np.ndarray, covariance: np.ndarray) -> float:
    value = np.asarray(vector, dtype=complex)
    cov = np.asarray(covariance, dtype=complex)
    return float(np.real(np.vdot(value, cov @ value)))
