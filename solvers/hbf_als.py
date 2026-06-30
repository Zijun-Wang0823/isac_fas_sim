from __future__ import annotations

import numpy as np

from core.types import FDFactorResult, FDResult, HBFResult, SystemConfig


def default_fixed_analog_matrix(config: SystemConfig) -> np.ndarray:
    rows = np.arange(config.num_active_ports)[:, None]
    cols = np.arange(config.num_rf_chains)[None, :]
    return np.exp(1j * 2.0 * np.pi * rows * cols / config.num_active_ports) / np.sqrt(
        config.num_active_ports
    )


def approximate_hbf(
    fd_factors: FDFactorResult,
    config: SystemConfig,
    *,
    F_RF: np.ndarray | None = None,
    normalize_power: bool = True,
) -> HBFResult:
    W_fd = np.asarray(fd_factors.W_fd, dtype=complex)
    if W_fd.ndim != 3 or W_fd.shape[0] != config.num_rb:
        raise ValueError("fd_factors.W_fd must have shape [B, N_a, streams]")
    if W_fd.shape[1] != config.num_active_ports:
        raise ValueError("fd_factors.W_fd active-port dimension mismatch")

    analog = (
        default_fixed_analog_matrix(config)
        if F_RF is None
        else np.asarray(F_RF, dtype=complex)
    )
    if analog.shape != (config.num_active_ports, config.num_rf_chains):
        raise ValueError("F_RF must have shape [N_a, N_RF]")

    num_streams = W_fd.shape[2]
    F_BB = np.zeros((config.num_rb, config.num_rf_chains, num_streams), dtype=complex)
    W_hbf = np.zeros_like(W_fd)
    left_inverse = np.linalg.pinv(analog.conjugate().T @ analog) @ analog.conjugate().T
    for b in range(config.num_rb):
        F_BB[b] = left_inverse @ W_fd[b]
        W_hbf[b] = analog @ F_BB[b]

    if normalize_power:
        power = _factor_power(W_hbf)
        if power > config.p_max:
            scale = np.sqrt(config.p_max / power)
            F_BB *= scale
            W_hbf *= scale

    numerator = np.linalg.norm(W_fd - W_hbf)
    denominator = max(np.linalg.norm(W_fd), config.epsilon)
    return HBFResult(
        F_RF=analog,
        F_BB=F_BB,
        W_hbf=W_hbf,
        column_slices=dict(fd_factors.column_slices),
        approximation_error=float(numerator / denominator),
    )


def hbf_to_fd_result(hbf_result: HBFResult, config: SystemConfig) -> FDResult:
    C = np.zeros(
        (
            config.num_users,
            config.num_rb,
            config.num_active_ports,
            config.num_active_ports,
        ),
        dtype=complex,
    )
    S = np.zeros(
        (config.num_rb, config.num_active_ports, config.num_active_ports),
        dtype=complex,
    )
    for b in range(config.num_rb):
        for k in range(config.num_users):
            W_kb = hbf_result.W_hbf[b, :, hbf_result.column_slices[f"user_{k}"]]
            C[k, b] = W_kb @ W_kb.conjugate().T
        W_sb = hbf_result.W_hbf[b, :, hbf_result.column_slices["sensing"]]
        S[b] = W_sb @ W_sb.conjugate().T
    return FDResult(
        C=C,
        S=S,
        xi=np.zeros((config.num_users, config.num_rb), dtype=float),
        objective_value=-hbf_result.approximation_error,
        status="hbf_approx",
    )


def _factor_power(factors: np.ndarray) -> float:
    return float(sum(np.linalg.norm(factors[b], "fro") ** 2 for b in range(factors.shape[0])))
