from __future__ import annotations

from typing import Any

import cvxpy as cp
import numpy as np

from core.solver_advisory import solve_problem_with_advisory_capture
from core.types import ChannelBatch, FDResult, ScheduleAction, SystemConfig


def _real_trace(matrix: np.ndarray, variable: cp.Expression) -> cp.Expression:
    return cp.real(cp.trace(matrix @ variable))


def _gamma_matrix(gamma_min: Any, config: SystemConfig) -> np.ndarray:
    gamma = np.asarray(gamma_min, dtype=float)
    if gamma.ndim == 0:
        gamma = np.full((config.num_users, config.num_rb), float(gamma))
    elif gamma.shape == (config.num_rb, config.num_users):
        gamma = gamma.T
    if gamma.shape != (config.num_users, config.num_rb):
        raise ValueError(
            f"gamma_min must be scalar or shape ({config.num_users}, {config.num_rb})"
        )
    if np.any(gamma < 0) or not np.all(np.isfinite(gamma)):
        raise ValueError("gamma_min must be finite and nonnegative")
    return gamma


def _sensing_weights(weights: Any | None, config: SystemConfig) -> np.ndarray:
    if weights is None:
        return np.ones((config.num_objects, config.num_rb), dtype=float)
    arr = np.asarray(weights, dtype=float)
    if arr.shape == (config.num_rb, config.num_objects):
        arr = arr.T
    if arr.shape != (config.num_objects, config.num_rb):
        raise ValueError(
            "sensing_weights must have shape "
            f"({config.num_objects}, {config.num_rb})"
        )
    if np.any(arr < 0) or not np.all(np.isfinite(arr)):
        raise ValueError("sensing_weights must be finite and nonnegative")
    return arr


def communication_sinr_terms(
    H_kb: np.ndarray,
    C_all_b: np.ndarray,
    S_b: np.ndarray,
    noise_power: float,
    user_index: int,
) -> dict[str, float]:
    H = np.asarray(H_kb, dtype=complex)
    C = np.asarray(C_all_b, dtype=complex)
    S = np.asarray(S_b, dtype=complex)
    desired = float(np.real(np.trace(H @ C[user_index])))
    inter_user = float(
        np.real(
            sum(
                np.trace(H @ C[other])
                for other in range(C.shape[0])
                if other != user_index
            )
        )
    )
    sensing = float(np.real(np.trace(H @ S)))
    denominator = inter_user + sensing + float(noise_power)
    return {
        "desired": desired,
        "inter_user": inter_user,
        "sensing": sensing,
        "denominator": denominator,
    }


def sensing_illumination_value(
    A_ub: np.ndarray,
    C_all_b: np.ndarray,
    S_b: np.ndarray,
) -> float:
    total_covariance = np.sum(np.asarray(C_all_b, dtype=complex), axis=0) + np.asarray(
        S_b, dtype=complex
    )
    return float(np.real(np.trace(np.asarray(A_ub, dtype=complex) @ total_covariance)))


def solve_fd_sdp(
    channel: ChannelBatch,
    schedule: ScheduleAction,
    config: SystemConfig,
    *,
    gamma_min: Any = 0.0,
    sensing_weights: Any | None = None,
    slack_penalty: float = 1.0e3,
    solver: str | None = "SCS",
    solver_kwargs: dict[str, Any] | None = None,
) -> FDResult:
    n_a = int(channel.h.shape[-1])
    channel.validate(config, num_available_elements=n_a)
    schedule.validate(config)
    gamma = _gamma_matrix(gamma_min, config)
    weights = _sensing_weights(sensing_weights, config)
    if slack_penalty <= 0:
        raise ValueError("slack_penalty must be positive")

    C = [
        [cp.Variable((n_a, n_a), hermitian=True) for _ in range(config.num_rb)]
        for _ in range(config.num_users)
    ]
    S = [cp.Variable((n_a, n_a), hermitian=True) for _ in range(config.num_rb)]
    xi = cp.Variable((config.num_users, config.num_rb), nonneg=True)

    constraints: list[cp.Constraint] = []
    total_power_terms: list[cp.Expression] = []
    sensing_terms: list[cp.Expression] = []

    for b in range(config.num_rb):
        constraints.append(S[b] >> 0)
        R_x_b = S[b]
        for k in range(config.num_users):
            constraints.append(C[k][b] >> 0)
            if not schedule.M_c[b, k]:
                constraints.append(C[k][b] == np.zeros((n_a, n_a), dtype=complex))
                constraints.append(xi[k, b] == 0.0)
            R_x_b = R_x_b + C[k][b]

        total_power_terms.append(_real_trace(np.eye(n_a, dtype=complex), R_x_b))

        for k in range(config.num_users):
            if not schedule.M_c[b, k]:
                continue
            H_kb = channel.H[k, b]
            desired = _real_trace(H_kb, C[k][b])
            inter_user_terms = [
                _real_trace(H_kb, C[other][b])
                for other in range(config.num_users)
                if other != k
            ]
            inter_user = sum(inter_user_terms) if inter_user_terms else 0.0
            sensing_interference = _real_trace(H_kb, S[b])
            noise = float(config.noise_power_comm[k])
            constraints.append(
                desired
                >= gamma[k, b] * (inter_user + sensing_interference + noise)
                - xi[k, b]
            )

        for u in range(config.num_objects):
            if schedule.M_s[b, u]:
                sensing_terms.append(weights[u, b] * _real_trace(channel.A[u, b], R_x_b))

    constraints.append(sum(total_power_terms) <= config.p_max)

    sensing_objective = sum(sensing_terms) if sensing_terms else 0.0
    objective = cp.Maximize(sensing_objective - float(slack_penalty) * cp.sum(xi))
    problem = cp.Problem(objective, constraints)

    kwargs = {"eps": 1.0e-5, "max_iters": 10_000}
    if solver_kwargs:
        kwargs.update(solver_kwargs)
    if solver is not None and solver in cp.installed_solvers():
        solve_problem_with_advisory_capture(
            problem,
            solver=solver,
            warm_start=None,
            phase="fd_sdp",
            attempt_identifier="fd_sdp_primary",
            solve_kwargs=kwargs,
        )
    else:
        solve_problem_with_advisory_capture(
            problem,
            solver=None,
            warm_start=None,
            phase="fd_sdp",
            attempt_identifier="fd_sdp_default_solver",
            solve_kwargs=kwargs,
        )

    C_value = np.zeros(
        (config.num_users, config.num_rb, n_a, n_a), dtype=complex
    )
    S_value = np.zeros((config.num_rb, n_a, n_a), dtype=complex)
    for k in range(config.num_users):
        for b in range(config.num_rb):
            if C[k][b].value is not None:
                C_value[k, b] = _hermitian_part(C[k][b].value)
    for b in range(config.num_rb):
        if S[b].value is not None:
            S_value[b] = _hermitian_part(S[b].value)
    xi_value = np.zeros((config.num_users, config.num_rb), dtype=float)
    if xi.value is not None:
        xi_value = np.maximum(np.asarray(xi.value, dtype=float), 0.0)

    return FDResult(
        C=C_value,
        S=S_value,
        xi=xi_value,
        objective_value=float(problem.value) if problem.value is not None else np.nan,
        status=str(problem.status),
    )


def _hermitian_part(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=complex)
    return 0.5 * (arr + arr.conjugate().T)
