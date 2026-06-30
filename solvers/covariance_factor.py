from __future__ import annotations

import numpy as np

from core.types import FDFactorResult, FDResult, SystemConfig


def user_slice(user_index: int, config: SystemConfig) -> slice:
    n_a = config.num_active_ports
    start = user_index * n_a
    return slice(start, start + n_a)


def sensing_slice(config: SystemConfig) -> slice:
    n_a = config.num_active_ports
    start = config.num_users * n_a
    return slice(start, start + n_a)


def factorize_fd_covariances(
    fd_result: FDResult, config: SystemConfig, *, eig_tol: float = 0.0
) -> FDFactorResult:
    n_a = config.num_active_ports
    num_columns = (config.num_users + 1) * n_a
    W_fd = np.zeros((config.num_rb, n_a, num_columns), dtype=complex)
    column_slices = {
        **{f"user_{k}": user_slice(k, config) for k in range(config.num_users)},
        "sensing": sensing_slice(config),
    }

    for b in range(config.num_rb):
        for k in range(config.num_users):
            W_fd[b, :, column_slices[f"user_{k}"]] = _psd_factor(
                fd_result.C[k, b], eig_tol=eig_tol
            )
        W_fd[b, :, column_slices["sensing"]] = _psd_factor(
            fd_result.S[b], eig_tol=eig_tol
        )

    return FDFactorResult(W_fd=W_fd, column_slices=column_slices)


def reconstruct_covariance(factor: np.ndarray) -> np.ndarray:
    W = np.asarray(factor, dtype=complex)
    return W @ W.conjugate().T


def _psd_factor(matrix: np.ndarray, *, eig_tol: float) -> np.ndarray:
    hermitian = 0.5 * (np.asarray(matrix, dtype=complex) + matrix.conjugate().T)
    eigvals, eigvecs = np.linalg.eigh(hermitian)
    eigvals = np.where(eigvals > eig_tol, eigvals, 0.0)
    return eigvecs @ np.diag(np.sqrt(eigvals))
