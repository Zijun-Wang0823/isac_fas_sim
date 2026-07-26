from __future__ import annotations

import time
from typing import Any

import cvxpy as cp
import numpy as np

from core.solver_advisory import solve_problem_with_advisory_capture
from core.types import ChannelBatch, FDResult, ScheduleAction, SystemConfig
from solvers.fd_sdp import _gamma_matrix, _sensing_weights


def build_reduced_bases(
    channel: ChannelBatch,
    schedule: ScheduleAction,
    config: SystemConfig,
    *,
    max_dimension: int | None = None,
) -> list[np.ndarray]:
    """Build one frequency-dependent reduced basis per RB from scheduled vectors."""

    n_a = int(channel.h.shape[-1])
    channel.validate(config, num_available_elements=n_a)
    schedule.validate(config)
    d_max = config.reduced_fd_max_dimension if max_dimension is None else int(max_dimension)
    if d_max <= 0:
        raise ValueError("max_dimension must be positive")
    bases: list[np.ndarray] = []
    for b in range(config.num_rb):
        vectors: list[np.ndarray] = []
        for k in np.flatnonzero(schedule.M_c[b]):
            vectors.append(channel.h[int(k), b])
        for u in np.flatnonzero(schedule.M_s[b]):
            vectors.append(channel.a[int(u), b])
        if not vectors:
            basis = np.zeros((n_a, 1), dtype=complex)
            basis[0, 0] = 1.0
            bases.append(basis)
            continue
        matrix = np.column_stack([_unit_vector(vec) for vec in vectors])
        matrix = matrix[:, np.linalg.norm(matrix, axis=0) > 0.0]
        if matrix.size == 0:
            basis = np.zeros((n_a, 1), dtype=complex)
            basis[0, 0] = 1.0
            bases.append(basis)
            continue
        if matrix.shape[1] > d_max:
            u, singular_values, _ = np.linalg.svd(matrix, full_matrices=False)
            rank = max(1, int(np.sum(singular_values > 1.0e-10)))
            bases.append(u[:, : min(rank, d_max)])
        else:
            q, r = np.linalg.qr(matrix, mode="reduced")
            rank = max(1, int(np.sum(np.abs(np.diag(r)) > 1.0e-10)))
            bases.append(q[:, : min(rank, d_max)])
    return bases


def solve_fd_reduced_sdp(
    channel: ChannelBatch,
    schedule: ScheduleAction,
    config: SystemConfig,
    *,
    gamma_min: Any = 0.0,
    sensing_weights: Any | None = None,
    slack_penalty: float = 1.0e3,
    solver: str | None = None,
    warm_start: bool | None = None,
    materialize_dense: bool | None = None,
    solver_options: dict[str, Any] | None = None,
) -> FDResult:
    """Solve the FD covariance problem in a per-RB reduced subspace.

    The optimized covariances are stored as ``U_b C_tilde U_b^H`` and
    ``U_b S_tilde U_b^H``. Dense reconstruction is produced only for small
    instances or when explicitly requested.
    """

    profile_started = time.perf_counter()
    validation_started = time.perf_counter()
    n_a = int(channel.h.shape[-1])
    channel.validate(config, num_available_elements=n_a)
    schedule.validate(config)
    if slack_penalty <= 0.0 or not np.isfinite(slack_penalty):
        raise ValueError("slack_penalty must be positive and finite")
    input_validation_seconds = time.perf_counter() - validation_started

    preparation_started = time.perf_counter()
    gamma = _gamma_matrix(gamma_min, config)
    weights = _sensing_weights(sensing_weights, config)
    solver_name = config.reduced_fd_solver if solver is None else str(solver)
    use_warm_start = config.reduced_fd_warm_start if warm_start is None else bool(warm_start)
    solve_kwargs = {} if solver_options is None else dict(solver_options)
    tensor_matrix_preparation_seconds = (
        time.perf_counter() - preparation_started
    )

    decomposition_started = time.perf_counter()
    bases = build_reduced_bases(
        channel,
        schedule,
        config,
        max_dimension=config.reduced_fd_max_dimension,
    )
    decomposition_seconds = time.perf_counter() - decomposition_started

    construction_started = time.perf_counter()
    C_vars: list[dict[int, cp.Variable]] = []
    S_vars: list[cp.Variable] = []
    xi = cp.Variable((config.num_users, config.num_rb), nonneg=True)
    constraints: list[cp.Constraint] = []
    total_power_terms: list[cp.Expression] = []
    sensing_terms: list[cp.Expression] = []

    for b, basis in enumerate(bases):
        d_b = basis.shape[1]
        S_b = cp.Variable((d_b, d_b), hermitian=True)
        S_vars.append(S_b)
        constraints.append(S_b >> 0)
        C_by_user: dict[int, cp.Variable] = {}
        R_x_b: cp.Expression = S_b
        for k in np.flatnonzero(schedule.M_c[b]):
            C_kb = cp.Variable((d_b, d_b), hermitian=True)
            C_by_user[int(k)] = C_kb
            constraints.append(C_kb >> 0)
            R_x_b = R_x_b + C_kb
        C_vars.append(C_by_user)
        total_power_terms.append(cp.real(cp.trace(R_x_b)))

        for k in range(config.num_users):
            if not schedule.M_c[b, k]:
                constraints.append(xi[k, b] == 0.0)
                continue
            h_tilde = basis.conjugate().T @ channel.h[k, b]
            H_tilde = np.outer(h_tilde, h_tilde.conjugate())
            desired = cp.real(cp.trace(H_tilde @ C_by_user[k]))
            inter_terms = [
                cp.real(cp.trace(H_tilde @ C_other))
                for other, C_other in C_by_user.items()
                if other != k
            ]
            inter_user = sum(inter_terms) if inter_terms else 0.0
            sensing_interference = cp.real(cp.trace(H_tilde @ S_b))
            constraints.append(
                desired
                >= gamma[k, b]
                * (
                    inter_user
                    + sensing_interference
                    + float(config.noise_power_comm[k])
                )
                - xi[k, b]
            )

        for u in np.flatnonzero(schedule.M_s[b]):
            a_tilde = basis.conjugate().T @ channel.a[int(u), b]
            A_tilde = np.outer(a_tilde, a_tilde.conjugate())
            sensing_terms.append(weights[int(u), b] * cp.real(cp.trace(A_tilde @ R_x_b)))

    constraints.append(sum(total_power_terms) <= float(config.p_max))
    sensing_objective = sum(sensing_terms) if sensing_terms else 0.0
    objective = cp.Maximize(sensing_objective - float(slack_penalty) * cp.sum(xi))
    problem = cp.Problem(objective, constraints)
    expression_problem_construction_seconds = (
        time.perf_counter() - construction_started
    )

    started_at = time.perf_counter()
    fallback_reason = ""
    try:
        if solver_name in cp.installed_solvers():
            solve_problem_with_advisory_capture(
                problem,
                solver=solver_name,
                warm_start=use_warm_start,
                phase="reduced_fd",
                attempt_identifier="reduced_fd_primary",
                solve_kwargs=solve_kwargs,
            )
        else:
            fallback_reason = f"solver_not_installed:{solver_name}"
            if not config.reduced_fd_allow_power_lp_fallback:
                raise RuntimeError(f"solver {solver_name!r} is not installed")
            solve_problem_with_advisory_capture(
                problem,
                solver=None,
                warm_start=use_warm_start,
                phase="reduced_fd",
                attempt_identifier="reduced_fd_default_solver",
                solve_kwargs=solve_kwargs,
            )
    except Exception as exc:
        if not config.reduced_fd_allow_power_lp_fallback:
            audit = _audit(
                config,
                bases,
                solver_name,
                status=f"error:{type(exc).__name__}",
                solve_time=time.perf_counter() - started_at,
                objective=np.nan,
                total_slack=np.nan,
                warm_start=use_warm_start,
                fallback_reason=str(exc),
            )
            audit["runtime_microprofile"] = _runtime_microprofile(
                profile_started=profile_started,
                input_validation_seconds=input_validation_seconds,
                tensor_matrix_preparation_seconds=(
                    tensor_matrix_preparation_seconds
                ),
                expression_problem_construction_seconds=(
                    expression_problem_construction_seconds
                ),
                canonicalization_get_problem_data_seconds=0.0,
                decomposition_factorization_seconds=decomposition_seconds,
                per_rb_solve_search_seconds=time.perf_counter() - started_at,
                result_extraction_seconds=0.0,
                covariance_assembly_seconds=0.0,
                validation_audit_seconds=0.0,
            )
            return _zero_reduced_result(channel, config, bases, audit)
        fallback_reason = str(exc)
        solve_problem_with_advisory_capture(
            problem,
            solver=None,
            warm_start=use_warm_start,
            phase="reduced_fd",
            attempt_identifier="reduced_fd_exception_fallback",
            solve_kwargs=solve_kwargs,
        )
    solve_time = time.perf_counter() - started_at

    extraction_started = time.perf_counter()
    C_tilde: list[list[np.ndarray]] = []
    S_tilde: list[np.ndarray] = []
    for b, basis in enumerate(bases):
        d_b = basis.shape[1]
        per_user = [
            np.zeros((d_b, d_b), dtype=complex) for _ in range(config.num_users)
        ]
        for k, var in C_vars[b].items():
            if var.value is not None:
                per_user[k] = _hermitian_part(var.value)
        C_tilde.append(per_user)
        if S_vars[b].value is None:
            S_tilde.append(np.zeros((d_b, d_b), dtype=complex))
        else:
            S_tilde.append(_hermitian_part(S_vars[b].value))

    xi_value = np.zeros((config.num_users, config.num_rb), dtype=float)
    if xi.value is not None:
        xi_value = np.maximum(np.asarray(xi.value, dtype=float), 0.0)
    total_slack = float(np.sum(xi_value))
    objective_value = float(problem.value) if problem.value is not None else np.nan
    result_extraction_seconds = time.perf_counter() - extraction_started

    validation_started = time.perf_counter()
    audit = _audit(
        config,
        bases,
        solver_name,
        status=str(problem.status),
        solve_time=solve_time,
        objective=objective_value,
        total_slack=total_slack,
        warm_start=use_warm_start,
        fallback_reason=fallback_reason,
    )
    audit["solver_options"] = dict(solve_kwargs)
    validation_audit_seconds = time.perf_counter() - validation_started

    covariance_assembly_started = time.perf_counter()
    if materialize_dense is None:
        materialize_dense = n_a <= config.dense_gram_max_active_ports
    if materialize_dense:
        C_dense, S_dense = reconstruct_reduced_covariances(
            bases, C_tilde, S_tilde, config
        )
    else:
        C_dense = None
        S_dense = None
    covariance_assembly_seconds = (
        time.perf_counter() - covariance_assembly_started
    )
    audit["runtime_microprofile"] = _runtime_microprofile(
        profile_started=profile_started,
        input_validation_seconds=input_validation_seconds,
        tensor_matrix_preparation_seconds=tensor_matrix_preparation_seconds,
        expression_problem_construction_seconds=(
            expression_problem_construction_seconds
        ),
        canonicalization_get_problem_data_seconds=0.0,
        decomposition_factorization_seconds=decomposition_seconds,
        per_rb_solve_search_seconds=solve_time,
        result_extraction_seconds=result_extraction_seconds,
        covariance_assembly_seconds=covariance_assembly_seconds,
        validation_audit_seconds=validation_audit_seconds,
    )
    return FDResult(
        C=C_dense,
        S=S_dense,
        xi=xi_value,
        objective_value=objective_value,
        status=str(problem.status),
        audit=audit,
        reduced_bases=bases,
        C_tilde=C_tilde,
        S_tilde=S_tilde,
    )


def _runtime_microprofile(
    *,
    profile_started: float,
    input_validation_seconds: float,
    tensor_matrix_preparation_seconds: float,
    expression_problem_construction_seconds: float,
    canonicalization_get_problem_data_seconds: float,
    decomposition_factorization_seconds: float,
    per_rb_solve_search_seconds: float,
    result_extraction_seconds: float,
    covariance_assembly_seconds: float,
    validation_audit_seconds: float,
) -> dict[str, Any]:
    total = float(time.perf_counter() - profile_started)
    detailed_children = {
        "input_validation_seconds": float(input_validation_seconds),
        "tensor_matrix_preparation_seconds": float(
            tensor_matrix_preparation_seconds
        ),
        "cvxpy_expression_problem_construction_seconds": float(
            expression_problem_construction_seconds
        ),
        "canonicalization_get_problem_data_seconds": float(
            canonicalization_get_problem_data_seconds
        ),
        "decomposition_factorization_seconds": float(
            decomposition_factorization_seconds
        ),
        "per_rb_solve_search_seconds": float(per_rb_solve_search_seconds),
        "result_extraction_seconds": float(result_extraction_seconds),
        "covariance_assembly_seconds": float(covariance_assembly_seconds),
        "validation_audit_seconds": float(validation_audit_seconds),
    }
    detailed_child_total = float(sum(detailed_children.values()))
    orchestration = max(total - detailed_child_total, 0.0)
    detailed_children["python_orchestration_allocation_seconds"] = orchestration
    detailed_children["unattributed_seconds"] = max(
        total - detailed_child_total - orchestration,
        0.0,
    )

    legacy_children = {
        "matrix_tensor_assembly_seconds": float(
            tensor_matrix_preparation_seconds
            + expression_problem_construction_seconds
        ),
        "decomposition_factorization_seconds": float(
            decomposition_factorization_seconds
        ),
        "per_rb_solve_search_seconds": float(per_rb_solve_search_seconds),
        "candidate_scoring_seconds": 0.0,
        "reconstruction_postcheck_seconds": float(
            result_extraction_seconds
            + covariance_assembly_seconds
            + validation_audit_seconds
        ),
    }
    return {
        **legacy_children,
        "candidate_scoring_status": "NOT_PRESENT",
        "python_orchestration_allocation_seconds": orchestration,
        "total_seconds": total,
        "child_sum_seconds": total - detailed_children["unattributed_seconds"],
        "unattributed_seconds": detailed_children["unattributed_seconds"],
        "exclusive_detail": detailed_children,
        "canonicalization_get_problem_data_status": (
            "NOT_SEPARATELY_EXPOSED; INCLUDED_IN_SOLVE_SEARCH"
        ),
    }


def reconstruct_reduced_covariances(
    bases: list[np.ndarray],
    C_tilde: list[list[np.ndarray]],
    S_tilde: list[np.ndarray],
    config: SystemConfig,
) -> tuple[np.ndarray, np.ndarray]:
    n_a = int(bases[0].shape[0]) if bases else config.num_active_ports
    C = np.zeros(
        (
            config.num_users,
            config.num_rb,
            n_a,
            n_a,
        ),
        dtype=complex,
    )
    S = np.zeros(
        (config.num_rb, n_a, n_a),
        dtype=complex,
    )
    for b, basis in enumerate(bases):
        S[b] = basis @ np.asarray(S_tilde[b], dtype=complex) @ basis.conjugate().T
        for k in range(config.num_users):
            C[k, b] = (
                basis
                @ np.asarray(C_tilde[b][k], dtype=complex)
                @ basis.conjugate().T
            )
    return C, S


def reduced_total_power(fd_result: FDResult, config: SystemConfig) -> float:
    if fd_result.C_tilde is None or fd_result.S_tilde is None:
        raise ValueError("fd_result is not reduced")
    total = 0.0
    for b in range(config.num_rb):
        total += float(np.real(np.trace(fd_result.S_tilde[b])))
        for k in range(config.num_users):
            total += float(np.real(np.trace(fd_result.C_tilde[b][k])))
    return total


def _audit(
    config: SystemConfig,
    bases: list[np.ndarray],
    solver_name: str,
    *,
    status: str,
    solve_time: float,
    objective: float,
    total_slack: float,
    warm_start: bool,
    fallback_reason: str,
) -> dict[str, Any]:
    return {
        "fd_backend_requested": "large_array_reduced_sdp",
        "fd_backend_used": "large_array_reduced_sdp",
        "fd_reduced_dimension": [int(basis.shape[1]) for basis in bases],
        "fd_solver": str(solver_name),
        "fd_solver_status": str(status),
        "fd_solve_time": float(solve_time),
        "fd_total_slack": float(total_slack),
        "fd_objective": float(objective),
        "fd_warm_start_used": bool(warm_start),
        "fd_fallback_reason": str(fallback_reason),
        "fd_allow_power_lp_fallback": bool(config.reduced_fd_allow_power_lp_fallback),
    }


def _zero_reduced_result(
    channel: ChannelBatch,
    config: SystemConfig,
    bases: list[np.ndarray],
    audit: dict[str, Any],
) -> FDResult:
    C_tilde = [
        [
            np.zeros((basis.shape[1], basis.shape[1]), dtype=complex)
            for _ in range(config.num_users)
        ]
        for basis in bases
    ]
    S_tilde = [
        np.zeros((basis.shape[1], basis.shape[1]), dtype=complex) for basis in bases
    ]
    return FDResult(
        C=None,
        S=None,
        xi=np.zeros((config.num_users, config.num_rb), dtype=float),
        objective_value=np.nan,
        status=str(audit["fd_solver_status"]),
        audit=audit,
        reduced_bases=bases,
        C_tilde=C_tilde,
        S_tilde=S_tilde,
    )


def _unit_vector(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=complex)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.isfinite(norm):
        return np.zeros_like(arr)
    return arr / norm


def _hermitian_part(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=complex)
    return 0.5 * (arr + arr.conjugate().T)
