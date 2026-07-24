from __future__ import annotations

from collections import defaultdict
import hashlib
from typing import Any

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from solvers.hbf_full_covariance import (
    _gram_orthonormal_transform,
    _gram_whitening_transform,
    _hermitian,
)


def _sha256_arrays(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def _cone_row_labels(dims: Any, row_count: int) -> list[str]:
    labels: list[str] = []

    def extend(label: str, count: int) -> None:
        labels.extend([label] * int(count))

    extend("zero", int(dims.zero))
    extend("nonnegative", int(dims.nonneg))
    extend("exponential", 3 * int(dims.exp))
    for index, size in enumerate(dims.soc):
        extend(f"soc_{index}", int(size))
    for index, size in enumerate(dims.psd):
        extend(f"psd_{index}", int(size) * (int(size) + 1) // 2)
    for index, _ in enumerate(dims.p3d):
        extend(f"power3d_{index}", 3)
    if len(labels) != row_count:
        raise ValueError(
            f"cone rows do not match canonical A: {len(labels)} != {row_count}"
        )
    return labels


def _row_payload(
    matrix: sp.csr_matrix,
    rhs: np.ndarray,
    row: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    start, stop = matrix.indptr[row : row + 2]
    return (
        matrix.indices[start:stop],
        matrix.data[start:stop],
        float(rhs[row]),
    )


def sparse_row_redundancy_summary(
    matrix: sp.spmatrix,
    rhs: np.ndarray,
    cone_labels: list[str],
    *,
    near_cosine_threshold: float = 1.0 - 1.0e-10,
    near_pair_limit: int = 100_000,
) -> dict[str, Any]:
    csr = sp.csr_matrix(matrix)
    values = np.asarray(rhs, dtype=float)
    if values.shape != (csr.shape[0],):
        raise ValueError("rhs must have one value per canonical row")
    if len(cone_labels) != csr.shape[0]:
        raise ValueError("cone_labels must have one value per canonical row")

    exact_groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    support_groups: dict[tuple[str, bytes], list[int]] = defaultdict(list)
    zero_rows: list[int] = []
    for row in range(csr.shape[0]):
        indices, data, right = _row_payload(csr, values, row)
        if data.size == 0:
            if right == 0.0:
                zero_rows.append(row)
            continue
        exact_key = (
            cone_labels[row],
            indices.tobytes(),
            data.tobytes(),
            np.float64(right).tobytes(),
        )
        exact_groups[exact_key].append(row)
        support_groups[(cone_labels[row], indices.tobytes())].append(row)

    exact_duplicate_groups = [
        rows for rows in exact_groups.values() if len(rows) > 1
    ]
    exact_duplicate_excess = sum(
        len(rows) - 1 for rows in exact_duplicate_groups
    )
    scalar_pairs: list[tuple[int, int, float]] = []
    near_pairs: list[tuple[int, int, float]] = []
    comparisons = 0
    for rows in support_groups.values():
        if len(rows) < 2:
            continue
        for left_offset, left in enumerate(rows[:-1]):
            left_indices, left_data, left_rhs = _row_payload(csr, values, left)
            left_vector = np.append(left_data, left_rhs)
            left_norm = float(np.linalg.norm(left_vector))
            for right in rows[left_offset + 1 :]:
                if comparisons >= near_pair_limit:
                    break
                comparisons += 1
                right_indices, right_data, right_rhs = _row_payload(
                    csr, values, right
                )
                if not np.array_equal(left_indices, right_indices):
                    continue
                right_vector = np.append(right_data, right_rhs)
                right_norm = float(np.linalg.norm(right_vector))
                if left_norm == 0.0 or right_norm == 0.0:
                    continue
                pivot = int(np.flatnonzero(left_vector)[0])
                if right_vector[pivot] != 0.0:
                    scale = float(right_vector[pivot] / left_vector[pivot])
                    if (
                        scale > 0.0
                        and np.array_equal(right_vector, scale * left_vector)
                    ):
                        scalar_pairs.append((left, right, scale))
                cosine = float(
                    np.real(np.vdot(left_vector, right_vector))
                    / (left_norm * right_norm)
                )
                if cosine >= near_cosine_threshold:
                    near_pairs.append((left, right, cosine))
            if comparisons >= near_pair_limit:
                break
        if comparisons >= near_pair_limit:
            break

    zero_by_cone: dict[str, int] = defaultdict(int)
    for row in zero_rows:
        zero_by_cone[cone_labels[row]] += 1
    return {
        "zero_row_count": len(zero_rows),
        "zero_rows_by_cone": dict(sorted(zero_by_cone.items())),
        "exact_duplicate_group_count": len(exact_duplicate_groups),
        "exact_duplicate_excess_row_count": exact_duplicate_excess,
        "exact_positive_scalar_multiple_pair_count": len(scalar_pairs),
        "near_duplicate_pair_count": len(near_pairs),
        "near_duplicate_cosine_threshold": float(near_cosine_threshold),
        "near_duplicate_comparison_count": comparisons,
        "near_duplicate_pair_limit_reached": comparisons >= near_pair_limit,
        "exact_duplicate_examples": exact_duplicate_groups[:10],
        "exact_scalar_multiple_examples": scalar_pairs[:10],
        "near_duplicate_examples": near_pairs[:10],
    }


def canonical_problem_summary(
    problem: cp.Problem,
    *,
    solver: str = "CLARABEL",
    estimate_singular_values: bool = False,
) -> dict[str, Any]:
    data, _, _ = problem.get_problem_data(solver)
    matrix = sp.csr_matrix(data["A"])
    rhs = np.asarray(data["b"], dtype=float)
    objective = np.asarray(data["c"], dtype=float)
    dimensions = data["dims"]
    row_norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    column_norms = np.sqrt(
        np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel()
    )
    nonzero = np.abs(matrix.data[matrix.data != 0.0])
    nonzero_rows = row_norms[row_norms > 0.0]
    nonzero_columns = column_norms[column_norms > 0.0]
    labels = _cone_row_labels(dimensions, matrix.shape[0])
    redundancy = sparse_row_redundancy_summary(matrix, rhs, labels)

    largest_singular = None
    smallest_retained_singular = None
    condition_estimate = None
    singular_status = "not_requested"
    if estimate_singular_values:
        try:
            largest_singular = float(
                svds(
                    matrix,
                    k=1,
                    which="LM",
                    return_singular_vectors=False,
                    random_state=0,
                )[0]
            )
            smallest_retained_singular = float(
                svds(
                    matrix,
                    k=1,
                    which="SM",
                    tol=1.0e-5,
                    maxiter=2000,
                    return_singular_vectors=False,
                    random_state=0,
                )[0]
            )
            condition_estimate = (
                float(largest_singular / smallest_retained_singular)
                if smallest_retained_singular > 0.0
                else float("inf")
            )
            singular_status = "estimated"
        except Exception as exc:
            singular_status = f"{type(exc).__name__}: {exc}"

    return {
        "solver": str(solver),
        "matrix_shape": list(matrix.shape),
        "matrix_nnz": int(matrix.nnz),
        "variable_count": int(matrix.shape[1]),
        "equality_count": int(dimensions.zero),
        "inequality_count": int(dimensions.nonneg),
        "soc_sizes": [int(value) for value in dimensions.soc],
        "psd_cone_sizes": [int(value) for value in dimensions.psd],
        "exponential_cone_count": int(dimensions.exp),
        "finite": bool(
            np.all(np.isfinite(matrix.data))
            and np.all(np.isfinite(rhs))
            and np.all(np.isfinite(objective))
        ),
        "minimum_nonzero_absolute_coefficient": float(np.min(nonzero)),
        "maximum_absolute_coefficient": float(np.max(nonzero)),
        "coefficient_dynamic_range": float(np.max(nonzero) / np.min(nonzero)),
        "row_norm_minimum_nonzero": float(np.min(nonzero_rows)),
        "row_norm_median_nonzero": float(np.median(nonzero_rows)),
        "row_norm_maximum": float(np.max(row_norms)),
        "row_norm_ratio": float(np.max(row_norms) / np.min(nonzero_rows)),
        "column_norm_minimum_nonzero": float(np.min(nonzero_columns)),
        "column_norm_median_nonzero": float(np.median(nonzero_columns)),
        "column_norm_maximum": float(np.max(column_norms)),
        "column_norm_ratio": float(
            np.max(column_norms) / np.min(nonzero_columns)
        ),
        "zero_column_count": int(np.count_nonzero(column_norms == 0.0)),
        "largest_singular_value": largest_singular,
        "smallest_retained_singular_value": smallest_retained_singular,
        "condition_estimate": condition_estimate,
        "singular_value_estimate_status": singular_status,
        "canonical_data_hash": _sha256_arrays(
            matrix.indptr,
            matrix.indices,
            matrix.data,
            rhs,
            objective,
        ),
        **redundancy,
    }


def canonical_problem_identity(
    problem: cp.Problem,
    *,
    solver: str = "CLARABEL",
) -> dict[str, Any]:
    """Return deterministic identity fields from CVXPY's official problem data."""
    data, _, _ = problem.get_problem_data(solver)
    matrix = sp.csr_matrix(data["A"])
    rhs = np.asarray(data["b"], dtype=float)
    objective = np.asarray(data["c"], dtype=float)
    dimensions = data["dims"]
    return {
        "solver": str(solver),
        "matrix_shape": list(matrix.shape),
        "matrix_nnz": int(matrix.nnz),
        "variable_count": int(matrix.shape[1]),
        "equality_count": int(dimensions.zero),
        "inequality_count": int(dimensions.nonneg),
        "soc_sizes": [int(value) for value in dimensions.soc],
        "psd_cone_sizes": [int(value) for value in dimensions.psd],
        "exponential_cone_count": int(dimensions.exp),
        "finite": bool(
            np.all(np.isfinite(matrix.data))
            and np.all(np.isfinite(rhs))
            and np.all(np.isfinite(objective))
        ),
        "canonical_data_hash": _sha256_arrays(
            matrix.indptr,
            matrix.indices,
            matrix.data,
            rhs,
            objective,
        ),
    }


def phase1_anchor_summary(problem: cp.Problem) -> dict[str, Any]:
    variable_norms: list[float] = []
    minimum_covariance_eigenvalues: list[float] = []
    finite = True
    for variable in problem.variables():
        if variable.value is None:
            finite = False
            continue
        value = np.asarray(variable.value)
        finite = finite and bool(np.all(np.isfinite(value)))
        variable_norms.append(float(np.linalg.norm(value)))
        if value.ndim == 2 and value.shape[0] == value.shape[1]:
            minimum_covariance_eigenvalues.append(
                float(np.min(np.linalg.eigvalsh(_hermitian(value))))
            )

    inequality_margins: list[float] = []
    equality_residuals: list[float] = []
    psd_margins: list[float] = []
    for constraint in problem.constraints:
        value = constraint.expr.value
        if value is None:
            finite = False
            continue
        array = np.asarray(value)
        if isinstance(constraint, cp.constraints.zero.Equality):
            equality_residuals.extend(np.abs(array).ravel().tolist())
        elif isinstance(constraint, cp.constraints.psd.PSD):
            psd_margins.append(
                float(np.min(np.linalg.eigvalsh(_hermitian(array))))
            )
        elif isinstance(constraint, cp.constraints.nonpos.Inequality):
            inequality_margins.extend((-array).ravel().tolist())

    boundary_values = np.abs(
        np.asarray([*inequality_margins, *psd_margins], dtype=float)
    )
    thresholds = (1.0e-12, 1.0e-10, 1.0e-8, 1.0e-6)
    minimum_margin = float(
        min([*inequality_margins, *psd_margins], default=float("nan"))
    )
    classification = (
        "independently_invalid"
        if not finite
        or any(value < -1.0e-8 for value in inequality_margins)
        or any(value < -1.0e-8 for value in psd_margins)
        else "boundary_degenerate"
        if boundary_values.size and np.min(boundary_values) < 1.0e-8
        else "strict_enough_interior_for_numerical_use"
    )
    return {
        "finite": finite,
        "variable_count": len(problem.variables()),
        "variable_norm_minimum": min(variable_norms, default=None),
        "variable_norm_median": (
            float(np.median(variable_norms)) if variable_norms else None
        ),
        "variable_norm_maximum": max(variable_norms, default=None),
        "minimum_reduced_covariance_eigenvalue": min(
            minimum_covariance_eigenvalues, default=None
        ),
        "minimum_inequality_or_psd_margin": minimum_margin,
        "maximum_equality_residual": max(equality_residuals, default=0.0),
        "boundary_count_by_threshold": {
            f"{threshold:.0e}": int(np.count_nonzero(boundary_values < threshold))
            for threshold in thresholds
        },
        "classification": classification,
    }


def _matrix_statistics(matrix: np.ndarray) -> dict[str, float]:
    value = _hermitian(np.asarray(matrix, dtype=complex))
    absolute = np.abs(value)
    nonzero = absolute[absolute > 0.0]
    return {
        "spectral_norm": float(np.linalg.norm(value, ord=2)),
        "frobenius_norm": float(np.linalg.norm(value, ord="fro")),
        "maximum_absolute_coefficient": float(np.max(absolute, initial=0.0)),
        "minimum_nonzero_absolute_coefficient": (
            float(np.min(nonzero)) if nonzero.size else 0.0
        ),
        "coefficient_dynamic_range": (
            float(np.max(nonzero) / np.min(nonzero))
            if nonzero.size
            else 0.0
        ),
        "hermitian_residual": float(
            np.linalg.norm(value - value.conjugate().T, ord="fro")
        ),
        "rank_estimate": int(np.linalg.matrix_rank(value)),
    }


def gram_basis_diagnostics(
    analog_by_rb: np.ndarray,
    communication_channels: np.ndarray,
    sensing_channels: np.ndarray,
    *,
    relative_eigenvalue_floor: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    analog = np.asarray(analog_by_rb, dtype=complex)
    communication = np.asarray(communication_channels, dtype=complex)
    sensing = np.asarray(sensing_channels, dtype=complex)
    effective_comm = np.einsum(
        "bnr,kbn->kbr", analog.conjugate(), communication
    )
    effective_sensing = np.einsum(
        "bnr,ubn->ubr", analog.conjugate(), sensing
    )
    gram_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    for rb, analog_rb in enumerate(analog):
        gram = _hermitian(analog_rb.conjugate().T @ analog_rb)
        whitened = _gram_whitening_transform(
            gram, relative_eigenvalue_floor=relative_eigenvalue_floor
        )
        orthonormal = _gram_orthonormal_transform(
            gram, relative_eigenvalue_floor=relative_eigenvalue_floor
        )
        inverse_sqrt = 1.0 / np.sqrt(whitened.positive_eigenvalues)
        q_whitened, _ = np.linalg.qr(whitened.basis)
        gram_rows.append(
            {
                "rb": rb,
                "retained_eigenvalues": whitened.positive_eigenvalues.tolist(),
                "minimum_retained_eigenvalue": (
                    whitened.minimum_positive_eigenvalue
                ),
                "maximum_retained_eigenvalue": whitened.maximum_eigenvalue,
                "positive_condition_number": (
                    whitened.positive_subspace_condition_number
                ),
                "truncation_threshold": whitened.eigenvalue_threshold,
                "discarded_mode_count": int(
                    gram.shape[0] - whitened.rank
                ),
                "orthonormal_basis_spectral_norm": float(
                    np.linalg.norm(orthonormal.basis, ord=2)
                ),
                "orthonormality_residual": float(
                    np.linalg.norm(
                        orthonormal.basis.conjugate().T
                        @ orthonormal.basis
                        - np.eye(orthonormal.rank),
                        ord="fro",
                    )
                ),
                "whitened_basis_spectral_norm": float(
                    np.linalg.norm(whitened.basis, ord=2)
                ),
                "whitened_basis_frobenius_norm": float(
                    np.linalg.norm(whitened.basis, ord="fro")
                ),
                "inverse_sqrt_eigenvalue_maximum": float(np.max(inverse_sqrt)),
                "inverse_sqrt_eigenvalue_median": float(
                    np.median(inverse_sqrt)
                ),
                "whitening_identity_residual": whitened.residual,
                "subspace_projector_residual": float(
                    np.linalg.norm(
                        q_whitened @ q_whitened.conjugate().T
                        - orthonormal.basis
                        @ orthonormal.basis.conjugate().T,
                        ord="fro",
                    )
                ),
            }
        )
        coefficients = [
            *(
                ("communication", index, vector)
                for index, vector in enumerate(effective_comm[:, rb])
            ),
            *(
                ("sensing", index, vector)
                for index, vector in enumerate(effective_sensing[:, rb])
            ),
        ]
        for kind, index, vector in coefficients:
            physical = np.outer(vector, vector.conjugate())
            current = (
                whitened.basis.conjugate().T
                @ physical
                @ whitened.basis
            )
            orthogonal = (
                orthonormal.basis.conjugate().T
                @ physical
                @ orthonormal.basis
            )
            current_stats = _matrix_statistics(current)
            orthogonal_stats = _matrix_statistics(orthogonal)
            norm_ratio = current_stats["spectral_norm"] / max(
                orthogonal_stats["spectral_norm"], np.finfo(float).tiny
            )
            dynamic_ratio = current_stats["coefficient_dynamic_range"] / max(
                orthogonal_stats["coefficient_dynamic_range"],
                np.finfo(float).tiny,
            )
            coefficient_rows.append(
                {
                    "rb": rb,
                    "coefficient_kind": kind,
                    "coefficient_index": index,
                    **{
                        f"whitened_{key}": value
                        for key, value in current_stats.items()
                    },
                    **{
                        f"orthonormal_{key}": value
                        for key, value in orthogonal_stats.items()
                    },
                    "whitened_to_orthonormal_spectral_norm_ratio": norm_ratio,
                    "whitened_to_orthonormal_dynamic_range_ratio": dynamic_ratio,
                    "amplification_over_1e4": bool(
                        max(norm_ratio, dynamic_ratio) > 1.0e4
                    ),
                    "amplification_over_1e6": bool(
                        max(norm_ratio, dynamic_ratio) > 1.0e6
                    ),
                    "amplification_over_1e8": bool(
                        max(norm_ratio, dynamic_ratio) > 1.0e8
                    ),
                    "amplification_over_1e10": bool(
                        max(norm_ratio, dynamic_ratio) > 1.0e10
                    ),
                }
            )
    return gram_rows, coefficient_rows
