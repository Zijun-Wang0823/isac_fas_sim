from __future__ import annotations

import numpy as np

from core.types import FDResult, SystemConfig


FD_POWER_CONVENTION = (
    "total_power_over_all_rbs: sum_b trace(S_b + sum_k C_k,b) <= p_max"
)


def fd_power_per_rb(fd_result: FDResult, config: SystemConfig) -> np.ndarray:
    """Return FD transmit power per RB under the repository convention."""

    power = np.zeros(config.num_rb, dtype=float)
    if fd_result.reduced_bases is not None and fd_result.C_tilde is not None:
        for b in range(config.num_rb):
            total = np.asarray(fd_result.S_tilde[b], dtype=complex).copy()
            for k in range(config.num_users):
                total = total + np.asarray(fd_result.C_tilde[b][k], dtype=complex)
            power[b] = float(np.real(np.trace(total)))
        return np.maximum(power, 0.0)

    if fd_result.C is None or fd_result.S is None:
        raise ValueError("FDResult must contain dense or reduced covariance data")
    for b in range(config.num_rb):
        total = np.asarray(fd_result.S[b], dtype=complex).copy()
        for k in range(config.num_users):
            total = total + np.asarray(fd_result.C[k, b], dtype=complex)
        power[b] = float(np.real(np.trace(total)))
    return np.maximum(power, 0.0)


def fd_total_power(fd_result: FDResult, config: SystemConfig) -> float:
    return float(np.sum(fd_power_per_rb(fd_result, config)))


def factor_total_power(factors: np.ndarray) -> float:
    arr = np.asarray(factors, dtype=complex)
    if arr.ndim == 2:
        return float(np.linalg.norm(arr, "fro") ** 2)
    if arr.ndim != 3:
        raise ValueError("factors must have shape [N, streams] or [B, N, streams]")
    return float(sum(np.linalg.norm(arr[b], "fro") ** 2 for b in range(arr.shape[0])))


def target_power_for_hbf(fd_result: FDResult, config: SystemConfig) -> float:
    """FD-used target power, capped by the configured transmit budget."""
    if str(fd_result.status).strip().lower() not in set(config.accepted_fd_statuses):
        raise ValueError(
            f"cannot create a scientific HBF target from failed FD status {fd_result.status!r}"
        )
    if not np.isfinite(fd_result.objective_value):
        raise ValueError("cannot create a scientific HBF target from nonfinite FD objective")
    return float(min(fd_total_power(fd_result, config), float(config.p_max)))


def power_match_error(target_power: float, actual_power: float, eps: float) -> float:
    return float(abs(float(actual_power) - float(target_power)) / max(float(target_power), eps))


def power_match_pass(
    target_power: float,
    actual_power: float,
    *,
    tolerance: float,
    eps: float,
) -> bool:
    if float(target_power) <= eps:
        return float(actual_power) <= max(tolerance, eps)
    return power_match_error(target_power, actual_power, eps) <= float(tolerance)
