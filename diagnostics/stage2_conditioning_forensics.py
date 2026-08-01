from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import platform
import sys
from typing import Any

import clarabel
import cvxpy as cp
import numpy as np
import scipy
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr, svds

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


def semantic_sparse_matrix_hash(matrix: sp.spmatrix) -> str:
    """Hash sparse numeric content independently of its serialization layout."""

    canonical = sp.coo_matrix(matrix, copy=True)
    canonical.sum_duplicates()
    canonical.eliminate_zeros()
    if canonical.nnz:
        order = np.lexsort((canonical.col, canonical.row))
        row = np.asarray(canonical.row[order], dtype=np.int64)
        column = np.asarray(canonical.col[order], dtype=np.int64)
        data = np.asarray(canonical.data[order])
    else:
        row = np.zeros(0, dtype=np.int64)
        column = np.zeros(0, dtype=np.int64)
        data = np.zeros(0, dtype=canonical.dtype)
    return _sha256_arrays(
        np.asarray(canonical.shape, dtype=np.int64),
        row,
        column,
        data,
    )


def _nonzero_range(values: np.ndarray) -> dict[str, float | None]:
    absolute = np.abs(np.asarray(values, dtype=float).ravel())
    nonzero = absolute[absolute > 0.0]
    return {
        "minimum_nonzero": (
            None if nonzero.size == 0 else float(np.min(nonzero))
        ),
        "median_nonzero": (
            None if nonzero.size == 0 else float(np.median(nonzero))
        ),
        "maximum": float(np.max(absolute, initial=0.0)),
        "dynamic_range": (
            None
            if nonzero.size == 0
            else float(np.max(nonzero) / np.min(nonzero))
        ),
    }


def _sparse_axis_norms(
    matrix: sp.spmatrix, *, axis: int
) -> dict[str, Any]:
    value = sp.csr_matrix(matrix)
    absolute = abs(value)
    one = np.asarray(absolute.sum(axis=axis)).ravel()
    two = np.sqrt(np.asarray(value.multiply(value).sum(axis=axis)).ravel())
    infinity_raw = absolute.max(axis=axis)
    infinity = (
        infinity_raw.toarray().ravel()
        if sp.issparse(infinity_raw)
        else np.asarray(infinity_raw).ravel()
    )
    return {
        "one": _nonzero_range(one),
        "two": _nonzero_range(two),
        "infinity": _nonzero_range(infinity),
        "zero_count": int(np.count_nonzero(two == 0.0)),
        "nonzero_count": int(np.count_nonzero(two > 0.0)),
    }


def _vector_norm_summary(values: np.ndarray) -> dict[str, Any]:
    value = np.asarray(values, dtype=float).ravel()
    return {
        **_nonzero_range(value),
        "norm_1": float(np.linalg.norm(value, ord=1)),
        "norm_2": float(np.linalg.norm(value, ord=2)),
        "norm_infinity": float(np.linalg.norm(value, ord=np.inf)),
        "zero_count": int(np.count_nonzero(value == 0.0)),
        "finite": bool(np.all(np.isfinite(value))),
    }


def deterministic_static_diagonal_equilibration(
    matrix: sp.spmatrix,
    rhs: np.ndarray,
    objective: np.ndarray,
    cone_labels: list[str],
    *,
    norm_floor: float = 1.0e-12,
    scale_minimum: float = 1.0e-6,
    scale_maximum: float = 1.0e6,
) -> dict[str, Any]:
    """Build fixed cone-preserving row and variable scalings.

    The original variable is ``x = D z``. Column scales are inverse square
    roots of the joint ``[A; c]`` 2-norm. Row scales are inverse square roots
    of the joint ``[A D, b]`` 2-norm, with one common value per cone label so
    nonpolyhedral cone geometry is preserved.
    """

    value = sp.csr_matrix(matrix)
    b = np.asarray(rhs, dtype=float).ravel()
    c = np.asarray(objective, dtype=float).ravel()
    if value.shape != (b.size, c.size):
        raise ValueError("canonical A, b, and c shapes are inconsistent")
    if len(cone_labels) != b.size:
        raise ValueError("cone label count does not match canonical rows")
    column_norm = np.sqrt(
        np.asarray(value.multiply(value).sum(axis=0)).ravel() + c * c
    )
    column_scale = np.clip(
        1.0 / np.sqrt(np.maximum(column_norm, norm_floor)),
        scale_minimum,
        scale_maximum,
    )
    column_scaled = value @ sp.diags(column_scale, format="csr")
    row_norm = np.sqrt(
        np.asarray(column_scaled.multiply(column_scaled).sum(axis=1)).ravel()
        + b * b
    )
    row_scale = np.ones(b.size, dtype=float)
    labels = np.asarray(cone_labels, dtype=object)
    for label in dict.fromkeys(cone_labels):
        selected = labels == label
        positive = row_norm[selected]
        positive = positive[positive > 0.0]
        representative = (
            norm_floor if positive.size == 0 else float(np.median(positive))
        )
        row_scale[selected] = np.clip(
            1.0 / np.sqrt(max(representative, norm_floor)),
            scale_minimum,
            scale_maximum,
        )
    scaled_matrix = (
        sp.diags(row_scale, format="csr")
        @ column_scaled
    ).tocsr()
    scaled_rhs = row_scale * b
    scaled_objective = column_scale * c
    return {
        "matrix": scaled_matrix,
        "rhs": scaled_rhs,
        "objective": scaled_objective,
        "row_scale": row_scale,
        "column_scale": column_scale,
        "rule": (
            "column=clip(1/sqrt(max(||[A_:j,c_j]||2,1e-12)),1e-6,1e6);"
            " row=clip(1/sqrt(max(median_positive(||[(A D)_i,b_i]||2)"
            " within cone label),1e-12)),1e-6,1e6)"
        ),
        "row_scale_hash": _sha256_arrays(row_scale),
        "column_scale_hash": _sha256_arrays(column_scale),
        "row_scale_range": _nonzero_range(row_scale),
        "column_scale_range": _nonzero_range(column_scale),
        "scaled_A_semantic_hash": semantic_sparse_matrix_hash(scaled_matrix),
        "scaled_b_hash": _sha256_arrays(scaled_rhs),
        "scaled_c_hash": _sha256_arrays(scaled_objective),
    }


def cone_block_scaling_audit(
    cone_labels: list[str], row_scale: np.ndarray
) -> dict[str, Any]:
    """Verify that every complete labeled cone block has one positive scale."""

    labels = np.asarray(cone_labels, dtype=object)
    scale = np.asarray(row_scale, dtype=float).ravel()
    if labels.size != scale.size:
        raise ValueError("cone labels and row scales have different lengths")
    rows: list[dict[str, Any]] = []
    for label in dict.fromkeys(cone_labels):
        selected = scale[labels == label]
        unique = np.unique(selected)
        rows.append(
            {
                "label": label,
                "row_count": int(selected.size),
                "scale": None if unique.size != 1 else float(unique[0]),
                "finite": bool(np.all(np.isfinite(selected))),
                "strictly_positive": bool(np.all(selected > 0.0)),
                "uniform_within_block": bool(unique.size == 1),
            }
        )
    checks = {
        "row_count_exact": int(labels.size) == int(scale.size),
        "all_finite": bool(np.all(np.isfinite(scale))),
        "all_strictly_positive": bool(np.all(scale > 0.0)),
        "uniform_within_every_block": all(
            row["uniform_within_block"] for row in rows
        ),
    }
    return {
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "blocks": rows,
    }


def algebraic_equivalence_audit(
    matrix: sp.spmatrix,
    rhs: np.ndarray,
    objective: np.ndarray,
    cone_labels: list[str],
    scaled_variable: np.ndarray,
    scaled_slack: np.ndarray,
    *,
    absolute_tolerance: float = 1.0e-10,
    relative_tolerance: float = 1.0e-10,
) -> dict[str, Any]:
    """Check the bidirectional D2 variable, slack, and objective mapping."""

    A = sp.csr_matrix(matrix)
    b = np.asarray(rhs, dtype=float).ravel()
    c = np.asarray(objective, dtype=float).ravel()
    z = np.asarray(scaled_variable, dtype=float).ravel()
    s_scaled = np.asarray(scaled_slack, dtype=float).ravel()
    scaling = deterministic_static_diagonal_equilibration(
        A, b, c, cone_labels
    )
    d = np.asarray(scaling["column_scale"], dtype=float)
    e = np.asarray(scaling["row_scale"], dtype=float)
    if z.size != d.size or s_scaled.size != e.size:
        raise ValueError("synthetic witness has the wrong dimensions")
    x = d * z
    s = s_scaled / e
    original_equation = np.asarray(A @ x).ravel() + s
    scaled_equation = (
        np.asarray(scaling["matrix"] @ z).ravel() + s_scaled
    )
    mapped_original = e * original_equation
    original_objective = float(c @ x)
    scaled_objective = float(np.asarray(scaling["objective"]) @ z)

    def residual(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
        delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
        absolute = float(np.max(np.abs(delta), initial=0.0))
        denominator = max(
            float(np.max(np.abs(right), initial=0.0)), 1.0e-300
        )
        return {"absolute": absolute, "relative": absolute / denominator}

    forward = residual(scaled_equation, e * b)
    bidirectional = residual(scaled_equation, mapped_original)
    inverse_variable = residual(x / d, z)
    inverse_slack = residual(e * s, s_scaled)
    objective_residual = abs(original_objective - scaled_objective)
    objective_relative = objective_residual / max(
        abs(original_objective), abs(scaled_objective), 1.0e-300
    )
    block_audit = cone_block_scaling_audit(cone_labels, e)
    checks = {
        "column_scale_finite_positive": bool(
            np.all(np.isfinite(d)) and np.all(d > 0.0)
        ),
        "row_scale_finite_positive": bool(
            np.all(np.isfinite(e)) and np.all(e > 0.0)
        ),
        "D_invertible": bool(np.all(d > 0.0)),
        "E_invertible": bool(np.all(e > 0.0)),
        "cone_blocks_preserved": block_audit["all_checks_pass"],
        "forward_equation_exact": (
            forward["absolute"] <= absolute_tolerance
            or forward["relative"] <= relative_tolerance
        ),
        "bidirectional_equation_exact": (
            bidirectional["absolute"] <= absolute_tolerance
            or bidirectional["relative"] <= relative_tolerance
        ),
        "variable_inverse_exact": (
            inverse_variable["absolute"] <= absolute_tolerance
            or inverse_variable["relative"] <= relative_tolerance
        ),
        "slack_inverse_exact": (
            inverse_slack["absolute"] <= absolute_tolerance
            or inverse_slack["relative"] <= relative_tolerance
        ),
        "objective_mapping_exact": (
            objective_residual <= absolute_tolerance
            or objective_relative <= relative_tolerance
        ),
    }
    return {
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "forward_equation_residual": forward,
        "bidirectional_equation_residual": bidirectional,
        "variable_inverse_residual": inverse_variable,
        "slack_inverse_residual": inverse_slack,
        "objective_absolute_residual": objective_residual,
        "objective_relative_residual": objective_relative,
        "original_objective": original_objective,
        "scaled_objective": scaled_objective,
        "cone_block_audit": block_audit,
        "scaling_hashes": {
            "column": scaling["column_scale_hash"],
            "row": scaling["row_scale_hash"],
            "A": scaling["scaled_A_semantic_hash"],
            "b": scaling["scaled_b_hash"],
            "c": scaling["scaled_c_hash"],
        },
    }


def _runtime_versions() -> dict[str, Any]:
    try:
        captured = StringIO()
        with redirect_stdout(captured):
            returned = clarabel.buildinfo()
        clarabel_build = captured.getvalue().strip() or str(returned)
    except Exception as exc:
        clarabel_build = f"{type(exc).__name__}: {exc}"
    numpy_config = getattr(np.__config__, "CONFIG", {})
    return {
        "python": sys.version,
        "python_platform": platform.platform(),
        "cvxpy": cp.__version__,
        "clarabel": getattr(clarabel, "__version__", "unknown"),
        "clarabel_build": clarabel_build,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "blas_lapack": numpy_config,
    }


def _cone_row_labels(dims: Any, row_count: int) -> list[str]:
    labels: list[str] = []

    def extend(label: str, count: int) -> None:
        labels.extend([label] * int(count))

    extend("zero", int(dims.zero))
    extend("nonnegative", int(dims.nonneg))
    for index in range(int(dims.exp)):
        extend(f"exponential_{index}", 3)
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


def comprehensive_canonical_problem_summary(
    problem: cp.Problem,
    *,
    solver: str = "CLARABEL",
    estimate_singular_values: bool = True,
) -> dict[str, Any]:
    """Return sparse-safe Stage-2 canonical identity and scaling diagnostics."""

    data, _, _ = problem.get_problem_data(solver)
    matrix = sp.csr_matrix(data["A"])
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    rhs = np.asarray(data["b"], dtype=float)
    objective = np.asarray(data["c"], dtype=float)
    dimensions = data["dims"]
    labels = _cone_row_labels(dimensions, matrix.shape[0])
    row_redundancy = sparse_row_redundancy_summary(
        matrix, rhs, labels
    )
    column_redundancy = sparse_row_redundancy_summary(
        matrix.T.tocsr(),
        objective,
        ["variable"] * matrix.shape[1],
    )
    column_redundancy = {
        key.replace("row", "column"): value
        for key, value in column_redundancy.items()
    }
    absolute_nonzero = np.abs(matrix.data[matrix.data != 0.0])
    coefficient_range = _nonzero_range(absolute_nonzero)

    singular: dict[str, Any] = {
        "largest_singular_value": None,
        "smallest_singular_value": None,
        "svds_condition_estimate": None,
        "svds_status": "not_requested",
        "lsmr_norm_A_estimate": None,
        "lsmr_condition_estimate": None,
        "lsmr_status": "not_requested",
    }
    if estimate_singular_values:
        try:
            largest = float(
                svds(
                    matrix,
                    k=1,
                    which="LM",
                    return_singular_vectors=False,
                    random_state=0,
                )[0]
            )
            smallest = float(
                svds(
                    matrix,
                    k=1,
                    which="SM",
                    tol=1.0e-5,
                    maxiter=3000,
                    return_singular_vectors=False,
                    random_state=0,
                )[0]
            )
            singular.update(
                {
                    "largest_singular_value": largest,
                    "smallest_singular_value": smallest,
                    "svds_condition_estimate": (
                        float(largest / smallest)
                        if smallest > 0.0
                        else float("inf")
                    ),
                    "svds_status": "estimated",
                }
            )
        except Exception as exc:
            singular["svds_status"] = f"{type(exc).__name__}: {exc}"
        try:
            probe = np.sin(np.arange(matrix.shape[0], dtype=float) + 1.0)
            result = lsmr(
                matrix,
                probe,
                atol=1.0e-8,
                btol=1.0e-8,
                conlim=1.0e16,
                maxiter=min(max(matrix.shape), 3000),
            )
            singular.update(
                {
                    "lsmr_norm_A_estimate": float(result[5]),
                    "lsmr_condition_estimate": float(result[6]),
                    "lsmr_iterations": int(result[2]),
                    "lsmr_termination_code": int(result[1]),
                    "lsmr_status": "estimated",
                }
            )
        except Exception as exc:
            singular["lsmr_status"] = f"{type(exc).__name__}: {exc}"

    scaling = deterministic_static_diagonal_equilibration(
        matrix, rhs, objective, labels
    )
    scaling_summary = {
        key: value
        for key, value in scaling.items()
        if key not in {
            "matrix",
            "rhs",
            "objective",
            "row_scale",
            "column_scale",
        }
    }
    expression_variable_count = len(problem.variables())
    expression_scalar_variable_count = sum(
        int(variable.size) for variable in problem.variables()
    )
    expression_constraint_count = len(problem.constraints)
    expression_scalar_constraint_count = sum(
        int(constraint.size) for constraint in problem.constraints
    )
    return {
        "solver": str(solver),
        "expression_variable_count": expression_variable_count,
        "expression_scalar_variable_count": expression_scalar_variable_count,
        "expression_constraint_count": expression_constraint_count,
        "expression_scalar_constraint_count": expression_scalar_constraint_count,
        "objective_name": problem.objective.NAME,
        "objective_is_dcp": bool(problem.is_dcp()),
        "matrix_shape": list(matrix.shape),
        "matrix_nnz": int(matrix.nnz),
        "canonical_variable_count": int(matrix.shape[1]),
        "canonical_constraint_row_count": int(matrix.shape[0]),
        "equality_count": int(dimensions.zero),
        "inequality_count": int(dimensions.nonneg),
        "soc_sizes": [int(value) for value in dimensions.soc],
        "psd_cone_sizes": [int(value) for value in dimensions.psd],
        "exponential_cone_count": int(dimensions.exp),
        "power3d_cone_parameters": [
            float(value) for value in dimensions.p3d
        ],
        "finite": bool(
            np.all(np.isfinite(matrix.data))
            and np.all(np.isfinite(rhs))
            and np.all(np.isfinite(objective))
        ),
        "A_semantic_hash": semantic_sparse_matrix_hash(matrix),
        "A_pattern_semantic_hash": semantic_sparse_matrix_hash(
            sp.csr_matrix(
                (
                    np.ones(matrix.nnz, dtype=np.int8),
                    matrix.indices,
                    matrix.indptr,
                ),
                shape=matrix.shape,
            )
        ),
        "b_hash": _sha256_arrays(rhs),
        "c_hash": _sha256_arrays(objective),
        "canonical_data_hash": _sha256_arrays(
            np.asarray(matrix.shape, dtype=np.int64),
            matrix.indptr,
            matrix.indices,
            matrix.data,
            rhs,
            objective,
        ),
        "coefficient_magnitude": coefficient_range,
        "row_norms": _sparse_axis_norms(matrix, axis=1),
        "column_norms": _sparse_axis_norms(matrix, axis=0),
        "b": _vector_norm_summary(rhs),
        "c": _vector_norm_summary(objective),
        "row_redundancy": row_redundancy,
        "column_redundancy": column_redundancy,
        "condition_estimates": singular,
        "static_diagonal_equilibration": scaling_summary,
        "kkt_dimensions": None,
        "kkt_dimensions_status": "not_exposed_by_cvxpy_canonical_data",
        "solver_linear_algebra_backend": (
            "Clarabel build information recorded in versions"
        ),
        "versions": _runtime_versions(),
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
