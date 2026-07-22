from __future__ import annotations

import numpy as np

from core.metrics import is_reduced_fd_result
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

    return FDFactorResult(
        W_fd=W_fd,
        column_slices=column_slices,
        stream_map=_build_stream_map(W_fd, column_slices, config),
    )


def factorize_fd_covariances_compact(
    fd_result: FDResult,
    config: SystemConfig,
    *,
    energy_threshold: float | None = None,
    eig_tol: float = 1.0e-12,
) -> FDFactorResult:
    """Build a compact common-column FD target for dense or reduced results."""

    threshold = (
        config.fd_codeword_energy_threshold
        if energy_threshold is None
        else float(energy_threshold)
    )
    if threshold <= 0.0 or threshold > 1.0:
        raise ValueError("energy_threshold must be in (0, 1]")
    reduced = is_reduced_fd_result(fd_result)
    if reduced:
        n_a = int(fd_result.reduced_bases[0].shape[0])
    elif fd_result.C is not None:
        n_a = int(fd_result.C.shape[-1])
    else:
        raise ValueError("FDResult contains neither reduced nor dense covariance data")

    factors_by_label: dict[str, list[np.ndarray]] = {
        **{f"user_{k}": [] for k in range(config.num_users)},
        "sensing": [],
    }
    for b in range(config.num_rb):
        basis = fd_result.reduced_bases[b] if reduced else None
        for k in range(config.num_users):
            covariance = (
                np.asarray(fd_result.C_tilde[b][k], dtype=complex)
                if reduced
                else np.asarray(fd_result.C[k, b], dtype=complex)
            )
            factor = _retained_psd_factor(
                covariance, threshold=threshold, eig_tol=eig_tol
            )
            factors_by_label[f"user_{k}"].append(
                basis @ factor if reduced else factor
            )
        sensing_covariance = (
            np.asarray(fd_result.S_tilde[b], dtype=complex)
            if reduced
            else np.asarray(fd_result.S[b], dtype=complex)
        )
        sensing_factor = _retained_psd_factor(
            sensing_covariance, threshold=threshold, eig_tol=eig_tol
        )
        factors_by_label["sensing"].append(
            basis @ sensing_factor if reduced else sensing_factor
        )

    slices: dict[str, slice] = {}
    start = 0
    for label, per_rb in factors_by_label.items():
        width = max((factor.shape[1] for factor in per_rb), default=0)
        slices[label] = slice(start, start + width)
        start += width
    W_fd = np.zeros((config.num_rb, n_a, start), dtype=complex)
    for label, per_rb in factors_by_label.items():
        target_slice = slices[label]
        for b, factor in enumerate(per_rb):
            W_fd[b, :, target_slice.start : target_slice.start + factor.shape[1]] = factor
    return FDFactorResult(
        W_fd=W_fd,
        column_slices=slices,
        stream_map=_build_stream_map(W_fd, slices, config),
    )


def _build_stream_map(
    factors: np.ndarray,
    column_slices: dict[str, slice],
    config: SystemConfig,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for b in range(config.num_rb):
        for k in range(config.num_users):
            target_slice = column_slices[f"user_{k}"]
            matrix = factors[b, :, target_slice]
            rows.append(
                _stream_entry(
                    b, "communication", k, f"C[{k},{b}]", target_slice, matrix
                )
            )
        target_slice = column_slices["sensing"]
        rows.append(
            _stream_entry(
                b,
                "sensing",
                -1,
                f"S[{b}]",
                target_slice,
                factors[b, :, target_slice],
            )
        )
    return rows


def _stream_entry(
    rb: int,
    stream_type: str,
    index: int,
    source: str,
    target_slice: slice,
    factor: np.ndarray,
) -> dict[str, object]:
    matrix = np.asarray(factor, dtype=complex)
    return {
        "rb": int(rb),
        "stream_type": stream_type,
        "user_or_object_id": int(index),
        "source_covariance": source,
        "retained_rank": int(np.linalg.matrix_rank(matrix, tol=1.0e-10)),
        "column_start": int(target_slice.start),
        "column_end": int(target_slice.stop),
        "target_power": float(np.linalg.norm(matrix, "fro") ** 2),
    }


def reconstruct_covariance(factor: np.ndarray) -> np.ndarray:
    W = np.asarray(factor, dtype=complex)
    return W @ W.conjugate().T


def _psd_factor(matrix: np.ndarray, *, eig_tol: float) -> np.ndarray:
    hermitian = 0.5 * (np.asarray(matrix, dtype=complex) + matrix.conjugate().T)
    eigvals, eigvecs = np.linalg.eigh(hermitian)
    eigvals = np.where(eigvals > eig_tol, eigvals, 0.0)
    return eigvecs @ np.diag(np.sqrt(eigvals))


def _retained_psd_factor(
    matrix: np.ndarray, *, threshold: float, eig_tol: float
) -> np.ndarray:
    hermitian = 0.5 * (
        np.asarray(matrix, dtype=complex)
        + np.asarray(matrix, dtype=complex).conjugate().T
    )
    eigvals, eigvecs = np.linalg.eigh(hermitian)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    positive = eigvals > eig_tol
    eigvals = eigvals[positive]
    eigvecs = eigvecs[:, positive]
    if eigvals.size == 0:
        return np.zeros((hermitian.shape[0], 0), dtype=complex)
    cumulative = np.cumsum(eigvals) / max(float(np.sum(eigvals)), eig_tol)
    rank = int(np.searchsorted(cumulative, threshold, side="left") + 1)
    rank = min(max(rank, 1), eigvals.size)
    return eigvecs[:, :rank] * np.sqrt(eigvals[:rank])[None, :]
