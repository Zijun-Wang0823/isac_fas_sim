from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import traceback
import tracemalloc
from types import SimpleNamespace
from typing import Any
import warnings

import cvxpy as cp
from cvxpy.reductions.solvers.conic_solvers.clarabel_conif import CLARABEL
import numpy as np
import scipy.sparse as sp

from diagnostics.stage2_basis_replay_worker import _hard_checks, _minimum_scheduled
from diagnostics.stage2_basis_stability import (
    load_case,
    value_hash,
    write_json,
)
from diagnostics.stage2_conditioning_forensics import (
    _cone_row_labels,
    comprehensive_canonical_problem_summary,
    deterministic_static_diagonal_equilibration,
)
from solvers import hbf_full_covariance
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers.hbf_communication_preservation import (
    GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
)


ARMS = ("P1", "P2", "P3", "D1", "D2", "D3", "D4")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one predeclared frozen step-47 Stage-2 forensic arm"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _selected_case(manifest: dict[str, Any], case_id: str) -> dict[str, Any]:
    selected = [row for row in manifest["cases"] if row["case_id"] == case_id]
    if len(selected) != 1:
        raise KeyError(f"manifest does not contain exactly one case {case_id!r}")
    return selected[0]


def _configured_arm(case: dict[str, Any], arm: str) -> Any:
    base = case["hbf_preservation_config"]
    if arm == "D1":
        return replace(
            base,
            m4_stage2_parameterization=(
                GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION
            ),
            full_covariance_fallback_on_numerical_error=False,
            m4_postcheck_failed_candidate_use_fallback=False,
        )
    if arm == "D3":
        return replace(
            base,
            repair_solver="SCS",
            full_covariance_fallback_on_numerical_error=False,
            m4_postcheck_failed_candidate_use_fallback=False,
            full_covariance_scs_epsilon=1.0e-6,
            full_covariance_scs_max_iterations=20_000,
            full_covariance_scs_normalize=True,
        )
    if arm == "D4":
        return base
    return replace(
        base,
        m4_stage2_parameterization=IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        full_covariance_fallback_on_numerical_error=False,
        m4_postcheck_failed_candidate_use_fallback=False,
    )


def _raw_solver_details(solution: Any) -> dict[str, Any]:
    return {
        "status": str(solution.status),
        "iterations": getattr(solution, "iterations", None),
        "objective_primal": getattr(solution, "obj_val", None),
        "objective_dual": getattr(solution, "obj_val_dual", None),
        "primal_residual": getattr(solution, "r_prim", None),
        "dual_residual": getattr(solution, "r_dual", None),
        "absolute_gap": (
            None
            if getattr(solution, "obj_val", None) is None
            or getattr(solution, "obj_val_dual", None) is None
            else abs(
                float(solution.obj_val) - float(solution.obj_val_dual)
            )
        ),
        "solve_time_seconds": getattr(solution, "solve_time", None),
    }


def _direct_clarabel_solve(
    problem: cp.Problem,
    *,
    solve_kwargs: dict[str, Any],
    scale: bool,
) -> tuple[Any, dict[str, Any]]:
    data, chain, inverse_data = problem.get_problem_data("CLARABEL")
    solve_data = dict(data)
    scaling_details: dict[str, Any] | None = None
    if scale:
        matrix = sp.csr_matrix(data["A"])
        rhs = np.asarray(data["b"], dtype=float)
        objective = np.asarray(data["c"], dtype=float)
        labels = _cone_row_labels(data["dims"], matrix.shape[0])
        scaling = deterministic_static_diagonal_equilibration(
            matrix, rhs, objective, labels
        )
        solve_data["A"] = scaling["matrix"].tocsc()
        solve_data["b"] = scaling["rhs"]
        solve_data["c"] = scaling["objective"]
        scaling_details = {
            key: value
            for key, value in scaling.items()
            if key not in {"matrix", "rhs", "objective"}
        }

    started = time.perf_counter()
    raw = CLARABEL().solve_via_data(
        solve_data,
        warm_start=False,
        verbose=bool(solve_kwargs.get("verbose", False)),
        solver_opts={
            key: value
            for key, value in solve_kwargs.items()
            if key != "verbose"
        },
    )
    elapsed = time.perf_counter() - started
    if scale:
        if scaling_details is None:
            raise AssertionError("scaled solve is missing scaling details")
        row_scale = np.asarray(scaling_details["row_scale"], dtype=float)
        column_scale = np.asarray(
            scaling_details["column_scale"], dtype=float
        )
        mapped = SimpleNamespace(
            status=raw.status,
            x=(column_scale * np.asarray(raw.x, dtype=float)).tolist(),
            z=(row_scale * np.asarray(raw.z, dtype=float)).tolist(),
            s=(np.asarray(raw.s, dtype=float) / row_scale).tolist(),
            obj_val=raw.obj_val,
            obj_val_dual=raw.obj_val_dual,
            r_dual=raw.r_dual,
            r_prim=raw.r_prim,
            solve_time=raw.solve_time,
            iterations=raw.iterations,
        )
        problem.unpack_results(mapped, chain, inverse_data)
    else:
        problem.unpack_results(raw, chain, inverse_data)
    details = {
        "direct_canonical_solve": True,
        "diagonal_equilibration": bool(scale),
        "elapsed_seconds": float(elapsed),
        "raw_solver": _raw_solver_details(raw),
        "scaling": scaling_details,
    }
    return problem.value, details


def _compact_attempts(audit: dict[str, Any]) -> list[dict[str, Any]]:
    keep = (
        "attempt_name",
        "solver",
        "warm_start",
        "solver_status",
        "runtime_s",
        "iterations",
        "objective_value",
        "candidate_checked",
        "candidate_passed_all_postchecks",
        "candidate_acceptance_status",
        "candidate_failure_reason",
        "tiny_psd_repair_attempted",
        "tiny_psd_projection_applied",
        "failure_reason",
        "solver_exception",
    )
    return [
        {name: row.get(name) for name in keep}
        for row in audit.get("stage2_candidate_attempts", [])
    ]


def _save_covariance(
    output: Path, result: Any, audit: dict[str, Any]
) -> tuple[str | None, str | None]:
    C_BB = audit.get("full_covariance_C_BB")
    S_BB = audit.get("full_covariance_S_BB")
    if C_BB is None or S_BB is None:
        return None, None
    covariance_path = output.with_suffix(".covariance.npz")
    C = np.asarray(C_BB, dtype=complex)
    S = np.asarray(S_BB, dtype=complex)
    np.savez_compressed(covariance_path, C_BB=C, S_BB=S)
    return covariance_path.name, value_hash(C, S, result.F_RF_by_rb)


def _result_payload(
    *,
    realized: Any,
    case: dict[str, Any],
    configured: Any,
    arm: str,
    output: Path,
    canonical_attempts: list[dict[str, Any]],
    runtime_seconds: float,
    peak_memory_bytes: int,
    caught: list[warnings.WarningMessage],
) -> dict[str, Any]:
    result = realized.hbf_result
    audit = dict(result.audit or {})
    covariance_file, covariance_hash = _save_covariance(
        output, result, audit
    )
    checks = _hard_checks(result, audit)
    candidate_attempts = _compact_attempts(audit)
    return {
        "solver_completed": True,
        "hbf_status": result.status,
        "full_covariance_final_status": audit.get(
            "full_covariance_final_status"
        ),
        "full_covariance_stage2_status": audit.get(
            "full_covariance_stage2_status"
        ),
        "stage2_parameterization": audit.get(
            "m4_stage2_parameterization_used"
        ),
        "stage2_solver": audit.get("selected_stage2_solver"),
        "primary_stage2_solver": audit.get("primary_stage2_solver"),
        "primary_stage2_status": audit.get("primary_stage2_status"),
        "stage2_solver_options": audit.get("stage2_solver_options"),
        "stage2_primary_warm_start": audit.get("stage2_primary_warm_start"),
        "stage2_solve_time_seconds": audit.get("stage2_solve_time"),
        "total_runtime_seconds": float(runtime_seconds),
        "peak_python_memory_bytes": int(peak_memory_bytes),
        "fallback_used": bool(audit.get("fallback_used", False)),
        "fallback_status": audit.get("fallback_status"),
        "failure_reason": audit.get("failure_reason"),
        "solver_exception": audit.get("solver_exception"),
        "stage2_candidate_attempts": candidate_attempts,
        "canonical_attempts": canonical_attempts,
        "canonical_hashes": [
            row["summary"]["canonical_data_hash"]
            for row in canonical_attempts
        ],
        "covariance_file": covariance_file,
        "physical_covariance_hash": covariance_hash,
        "minimum_covariance_eigenvalue": audit.get(
            "raw_stage2_candidate_minimum_eigenvalue"
        ),
        "covariance_psd_tolerance": audit.get(
            "raw_stage2_candidate_psd_tolerance_at_worst_block"
        ),
        "raw_covariance_power_w": audit.get("raw_covariance_power_w"),
        "factorized_hbf_power_w": audit.get("factorized_hbf_power_w"),
        "power_by_rb_w": audit.get("reconstructed_rf_power_by_rb_w"),
        "minimum_scheduled_gamma_margin_w": _minimum_scheduled(
            audit.get("factorized_hbf_gamma_margin_w"),
            case["schedule"].M_c,
        ),
        "factorized_hbf_gamma_fraction": audit.get(
            "factorized_hbf_gamma_fraction"
        ),
        "active_user_rate_target_fraction": audit.get(
            "active_user_rate_target_fraction"
        ),
        "rate_per_user_bps": audit.get("actual_rate_bps"),
        "rate_target_margin_bps": audit.get("rate_target_margin_bps"),
        "sensing_utility": audit.get("sensing_utility_hbf"),
        "sensing_by_object": audit.get("q_abs_hbf_by_object"),
        "factorization_valid": audit.get("factorization_valid"),
        "hard_checks": checks,
        "all_hard_checks_pass": bool(checks and all(checks.values())),
        "warning_count": len(caught),
        "warnings": [
            {
                "category": item.category.__name__,
                "message": str(item.message),
                "filename": str(item.filename),
                "line": int(item.lineno),
            }
            for item in caught
        ],
        "svd_1_reproduced": bool(
            any(
                "svd(1)" in str(row.get("exception_stack_trace", "")).lower()
                or "svd(1)" in str(row.get("exception", "")).lower()
                for row in canonical_attempts
            )
            or "svd(1)" in str(audit.get("failure_reason", "")).lower()
        ),
        "arm": arm,
        "diagnostic_only": True,
        "training_acceptance_forbidden": True,
        "configured_basis": configured.m4_stage2_parameterization,
    }


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entry = _selected_case(manifest, args.case_id)
    case = load_case(entry)
    configured = _configured_arm(case, args.arm)
    canonical_attempts: list[dict[str, Any]] = []
    original_solve = hbf_full_covariance.solve_problem_with_advisory_capture

    def instrumented_solve(
        problem: cp.Problem,
        *,
        solver: str,
        warm_start: bool,
        phase: str,
        attempt_identifier: str,
        solve_kwargs: dict[str, Any],
    ) -> Any:
        if phase != "stage2":
            if args.arm == "D3" and phase in {"phase1a", "phase1b"}:
                return original_solve(
                    problem,
                    solver="CLARABEL",
                    warm_start=warm_start,
                    phase=phase,
                    attempt_identifier=attempt_identifier,
                    solve_kwargs=hbf_full_covariance._solver_options(
                        case["hbf_preservation_config"], "CLARABEL"
                    ),
                )
            return original_solve(
                problem,
                solver=solver,
                warm_start=warm_start,
                phase=phase,
                attempt_identifier=attempt_identifier,
                solve_kwargs=solve_kwargs,
            )
        summary = comprehensive_canonical_problem_summary(
            problem,
            solver=solver,
            estimate_singular_values=(
                args.arm == "P1" and attempt_identifier == "primary"
            ),
        )
        attempt: dict[str, Any] = {
            "phase": phase,
            "attempt_identifier": attempt_identifier,
            "solver": solver,
            "requested_warm_start": bool(warm_start),
            "solver_options": dict(solve_kwargs),
            "summary": summary,
            "warm_start_variable_hash": value_hash(
                [
                    None
                    if variable.value is None
                    else np.asarray(variable.value)
                    for variable in problem.variables()
                ]
            ),
            "warm_start_populated_variable_count": sum(
                variable.value is not None for variable in problem.variables()
            ),
        }
        canonical_attempts.append(attempt)
        try:
            if args.arm == "P2" and attempt_identifier == "primary":
                attempt["effective_warm_start"] = False
                return original_solve(
                    problem,
                    solver=solver,
                    warm_start=False,
                    phase=phase,
                    attempt_identifier=attempt_identifier,
                    solve_kwargs=solve_kwargs,
                )
            if args.arm in {"P3", "D2"} and attempt_identifier == "primary":
                attempt["effective_warm_start"] = False
                result, direct = _direct_clarabel_solve(
                    problem,
                    solve_kwargs=solve_kwargs,
                    scale=args.arm == "D2",
                )
                attempt["direct_solver"] = direct
                return result
            attempt["effective_warm_start"] = bool(warm_start)
            return original_solve(
                problem,
                solver=solver,
                warm_start=warm_start,
                phase=phase,
                attempt_identifier=attempt_identifier,
                solve_kwargs=solve_kwargs,
            )
        except BaseException as exc:
            attempt["exception"] = f"{type(exc).__name__}: {exc}"
            attempt["exception_stack_trace"] = traceback.format_exc()
            raise

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    hbf_full_covariance.solve_problem_with_advisory_capture = instrumented_solve
    started = time.perf_counter()
    tracemalloc.start()
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            realized = realized_hbf_gap_and_metrics(
                case["channel"],
                case["fd_result"],
                case["schedule"],
                case["config"],
                available_array_view=case["available_array_view"],
                hbf_preservation_config=configured,
                qos_target_bps=case["qos_target_bps"],
                gamma_min=case["gamma_min"],
                sensing_weights=case["sensing_weights"],
                fixed_analog_parameters=case["fixed_analog_parameters"],
                fixed_sensing_reference=case["fixed_sensing_reference"],
            )
        runtime = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        result = _result_payload(
            realized=realized,
            case=case,
            configured=configured,
            arm=args.arm,
            output=output,
            canonical_attempts=canonical_attempts,
            runtime_seconds=runtime,
            peak_memory_bytes=peak,
            caught=caught,
        )
    except BaseException as exc:
        runtime = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        result = {
            "solver_completed": False,
            "hbf_status": "worker_exception",
            "total_runtime_seconds": float(runtime),
            "peak_python_memory_bytes": int(peak),
            "failure_reason": f"{type(exc).__name__}: {exc}",
            "solver_exception": f"{type(exc).__name__}: {exc}",
            "exception_stack_trace": traceback.format_exc(),
            "canonical_attempts": canonical_attempts,
            "canonical_hashes": [
                row["summary"]["canonical_data_hash"]
                for row in canonical_attempts
            ],
            "all_hard_checks_pass": False,
            "svd_1_reproduced": "svd(1)" in str(exc).lower(),
            "arm": args.arm,
            "diagnostic_only": True,
            "training_acceptance_forbidden": True,
        }
    finally:
        tracemalloc.stop()
        hbf_full_covariance.solve_problem_with_advisory_capture = original_solve

    payload = {
        "schema_version": "stage2_step47_forensic_arm_v1",
        "case_id": args.case_id,
        "role": entry["role"],
        "source_path": entry["source_path"],
        "source_file_sha256": entry["source_file_sha256"],
        "solver_input_hash": entry["solver_input_hash"],
        "arm": args.arm,
        "fresh_process_pid": os.getpid(),
        "policy_updates": 0,
        "critic_updates": 0,
        "gae_calls": 0,
        "optimizer_steps": 0,
        "transitions_collected": 0,
        "transitions_consumed": 0,
        "checkpoint_012_created": False,
        "result": result,
    }
    write_json(output, payload)
    return payload


def main() -> None:
    args = parse_args()
    payload = run_worker(args)
    result = payload["result"]
    print(
        json.dumps(
            {
                "arm": args.arm,
                "hbf_status": result.get("hbf_status"),
                "svd_1_reproduced": result.get("svd_1_reproduced"),
                "hard_pass": result.get("all_hard_checks_pass"),
                "runtime_seconds": result.get("total_runtime_seconds"),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
