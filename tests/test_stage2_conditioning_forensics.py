import cvxpy as cp
import numpy as np
import scipy.sparse as sp

from diagnostics.stage2_conditioning_forensics import (
    canonical_problem_identity,
    canonical_problem_summary,
    gram_basis_diagnostics,
    phase1_anchor_summary,
    sparse_row_redundancy_summary,
)


def test_sparse_row_audit_distinguishes_zero_duplicate_and_scalar_rows():
    matrix = sp.csr_matrix(
        np.array(
            [
                [0.0, 0.0],
                [1.0, 2.0],
                [1.0, 2.0],
                [2.0, 4.0],
                [1.0, -2.0],
            ]
        )
    )
    rhs = np.array([0.0, 3.0, 3.0, 6.0, 3.0])
    summary = sparse_row_redundancy_summary(
        matrix, rhs, ["nonnegative"] * matrix.shape[0]
    )
    assert summary["zero_row_count"] == 1
    assert summary["exact_duplicate_excess_row_count"] == 1
    assert summary["exact_positive_scalar_multiple_pair_count"] >= 2
    assert summary["near_duplicate_pair_count"] >= 2


def test_canonical_summary_uses_official_problem_data():
    vector = cp.Variable(2)
    problem = cp.Problem(
        cp.Minimize(cp.sum(vector)),
        [vector >= 0.0, vector[0] + 2.0 * vector[1] == 1.0],
    )
    summary = canonical_problem_summary(problem)
    assert summary["finite"] is True
    assert summary["variable_count"] == 2
    assert summary["equality_count"] == 1
    assert summary["inequality_count"] == 2
    assert summary["zero_column_count"] == 0
    assert len(summary["canonical_data_hash"]) == 64


def test_canonical_identity_is_stable_and_uses_official_problem_data():
    vector = cp.Variable(2)
    problem = cp.Problem(
        cp.Minimize(cp.sum(vector)),
        [vector >= 0.0, vector[0] + 2.0 * vector[1] == 1.0],
    )
    first = canonical_problem_identity(problem)
    second = canonical_problem_identity(problem)
    assert first == second
    assert first["finite"] is True
    assert first["matrix_shape"][1] == 2
    assert first["matrix_nnz"] > 0
    assert len(first["canonical_data_hash"]) == 64


def test_phase1_anchor_reports_boundary_degeneracy():
    value = cp.Variable(2, nonneg=True)
    problem = cp.Problem(cp.Minimize(cp.sum(value)), [cp.sum(value) >= 0.0])
    problem.solve(solver="CLARABEL")
    summary = phase1_anchor_summary(problem)
    assert summary["finite"] is True
    assert summary["classification"] == "boundary_degenerate"
    assert summary["boundary_count_by_threshold"]["1e-08"] > 0


def test_gram_diagnostics_detect_no_amplification_for_unit_gram():
    analog = np.eye(2, dtype=complex)[None, :, :]
    communication = np.array([[[1.0, 0.0]]], dtype=complex)
    sensing = np.array([[[0.0, 1.0]]], dtype=complex)
    gram_rows, coefficient_rows = gram_basis_diagnostics(
        analog,
        communication,
        sensing,
        relative_eigenvalue_floor=1.0e-10,
    )
    assert gram_rows[0]["positive_condition_number"] == 1.0
    assert gram_rows[0]["inverse_sqrt_eigenvalue_maximum"] == 1.0
    assert all(
        row["amplification_over_1e4"] is False
        for row in coefficient_rows
    )
