from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import time
import traceback
from types import SimpleNamespace
from typing import Any
import warnings

import clarabel
import cvxpy as cp
from cvxpy.reductions.solvers.conic_solvers.clarabel_conif import CLARABEL
import numpy as np
import scipy.sparse as sp

from core.types import ContinuousPlacementTopAction
from diagnostics.run_stage2_step47_svd_forensic import audit_checkpoint011
from diagnostics.stage2_basis_replay_worker import _hard_checks, _minimum_scheduled
from diagnostics.stage2_basis_stability import load_case, value_hash
from diagnostics.stage2_conditioning_forensics import (
    _cone_row_labels,
    canonical_problem_identity,
    comprehensive_canonical_problem_summary,
    cone_block_scaling_audit,
    deterministic_static_diagonal_equilibration,
)
from diagnostics.stage2_d2_corpus import (
    ROOT,
    case_index,
    read_pickle,
    semantic_json_hash,
    unit_index,
    write_json,
)
from solvers import hbf_full_covariance
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers.hbf_communication_preservation import (
    GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
)
import envs.protocol_env as protocol_env_module


MODES = ("HASH_ONLY", "D2", "SCALE_ONLY", "D1")


class AuditRetryForbidden(RuntimeError):
    pass


class TargetCaseComplete(RuntimeError):
    """Stop a transition replay after the audited Stage-2 call returns."""


class TargetScalingComplete(RuntimeError):
    """Stop after canonicalization and scaling without invoking a solver."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one isolated static-D2 corpus replay unit"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--unit-id", required=True)
    parser.add_argument("--target-case")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--repetition", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--solution-dir", type=Path)
    return parser.parse_args()


def _configured(base: Any, mode: str) -> Any:
    parameterization = (
        GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION
        if mode == "D1"
        else IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )
    return replace(
        base,
        m4_stage2_parameterization=parameterization,
        full_covariance_fallback_on_numerical_error=False,
        m4_postcheck_failed_candidate_use_fallback=False,
    )


def _raw_solver_details(raw: Any) -> dict[str, Any]:
    primal = getattr(raw, "obj_val", None)
    dual = getattr(raw, "obj_val_dual", None)
    return {
        "status": str(getattr(raw, "status", "NOT_EXPOSED")),
        "iterations": getattr(raw, "iterations", "NOT_EXPOSED"),
        "objective_primal": primal,
        "objective_dual": dual,
        "primal_residual": getattr(raw, "r_prim", "NOT_EXPOSED"),
        "dual_residual": getattr(raw, "r_dual", "NOT_EXPOSED"),
        "absolute_gap": (
            "NOT_EXPOSED"
            if primal is None or dual is None
            else abs(float(primal) - float(dual))
        ),
        "solve_time_seconds": getattr(raw, "solve_time", "NOT_EXPOSED"),
    }


def _compact_scaling(
    scaling: dict[str, Any], labels: list[str]
) -> dict[str, Any]:
    row = np.asarray(scaling["row_scale"], dtype=float)
    column = np.asarray(scaling["column_scale"], dtype=float)
    block = cone_block_scaling_audit(labels, row)
    return {
        "rule": scaling["rule"],
        "row_scale_hash": scaling["row_scale_hash"],
        "column_scale_hash": scaling["column_scale_hash"],
        "scaled_A_semantic_hash": scaling["scaled_A_semantic_hash"],
        "scaled_b_hash": scaling["scaled_b_hash"],
        "scaled_c_hash": scaling["scaled_c_hash"],
        "row_scale_range": scaling["row_scale_range"],
        "column_scale_range": scaling["column_scale_range"],
        "row_scale_lower_clip_count": int(np.count_nonzero(row == 1.0e-6)),
        "row_scale_upper_clip_count": int(np.count_nonzero(row == 1.0e6)),
        "column_scale_lower_clip_count": int(
            np.count_nonzero(column == 1.0e-6)
        ),
        "column_scale_upper_clip_count": int(
            np.count_nonzero(column == 1.0e6)
        ),
        "row_scale_median": float(np.median(row)),
        "column_scale_median": float(np.median(column)),
        "cone_block_audit": block,
    }


def _solution_cache_path(output: Path, case_id: str) -> Path:
    return output.parent / f"{output.stem}.{case_id}.canonical_solution.npz"


def _solve_or_inject(
    problem: cp.Problem,
    *,
    solve_kwargs: dict[str, Any],
    mode: str,
    output: Path,
    cache_prefix: str,
    case_id: str,
    solution_dir: Path | None,
) -> tuple[Any, dict[str, Any]]:
    data, chain, inverse_data = problem.get_problem_data("CLARABEL")
    matrix = sp.csr_matrix(data["A"])
    rhs = np.asarray(data["b"], dtype=float)
    objective = np.asarray(data["c"], dtype=float)
    labels = _cone_row_labels(data["dims"], matrix.shape[0])
    scaling = deterministic_static_diagonal_equilibration(
        matrix, rhs, objective, labels
    )
    compact = _compact_scaling(scaling, labels)
    if mode == "HASH_ONLY":
        return None, {
            "solver_invocations": 0,
            "cached_solution_injected": False,
            "scaling": compact,
            "hash_only": True,
        }
    if mode == "SCALE_ONLY":
        if solution_dir is None:
            raise ValueError("SCALE_ONLY requires --solution-dir")
        cache = solution_dir / f"{cache_prefix}.{case_id}.canonical_solution.npz"
        if not cache.is_file():
            raise FileNotFoundError(f"D2 canonical solution cache is absent: {cache}")
        with np.load(cache, allow_pickle=False) as stored:
            raw_status = str(stored["status"].item())
            status = getattr(clarabel.SolverStatus, raw_status)
            mapped = SimpleNamespace(
                status=status,
                x=np.asarray(stored["x"], dtype=float).tolist(),
                z=np.asarray(stored["z"], dtype=float).tolist(),
                s=np.asarray(stored["s"], dtype=float).tolist(),
                obj_val=float(stored["obj_val"].item()),
                obj_val_dual=float(stored["obj_val_dual"].item()),
                r_dual=float(stored["r_dual"].item()),
                r_prim=float(stored["r_prim"].item()),
                solve_time=0.0,
                iterations=int(stored["iterations"].item()),
            )
        problem.unpack_results(mapped, chain, inverse_data)
        return problem.value, {
            "solver_invocations": 0,
            "cached_solution_injected": True,
            "cache_path": str(cache.resolve()),
            "scaling": compact,
            "raw_solver": {
                "status": raw_status,
                "iterations": mapped.iterations,
                "objective_primal": mapped.obj_val,
                "objective_dual": mapped.obj_val_dual,
                "primal_residual": mapped.r_prim,
                "dual_residual": mapped.r_dual,
                "absolute_gap": abs(mapped.obj_val - mapped.obj_val_dual),
                "solve_time_seconds": 0.0,
            },
        }

    solve_data = dict(data)
    solve_data["A"] = scaling["matrix"].tocsc()
    solve_data["b"] = scaling["rhs"]
    solve_data["c"] = scaling["objective"]
    started = time.perf_counter()
    raw = CLARABEL().solve_via_data(
        solve_data,
        warm_start=False,
        verbose=bool(solve_kwargs.get("verbose", False)),
        solver_opts={
            key: value for key, value in solve_kwargs.items() if key != "verbose"
        },
    )
    elapsed = time.perf_counter() - started
    if raw.x is None or raw.z is None or raw.s is None:
        raise RuntimeError(f"D2 returned no canonical solution: {raw.status}")
    row_scale = np.asarray(scaling["row_scale"], dtype=float)
    column_scale = np.asarray(scaling["column_scale"], dtype=float)
    scaled_x = np.asarray(raw.x, dtype=float)
    mapped_x = column_scale * scaled_x
    mapped_z = row_scale * np.asarray(raw.z, dtype=float)
    mapped_s = np.asarray(raw.s, dtype=float) / row_scale
    mapped = SimpleNamespace(
        status=raw.status,
        x=mapped_x.tolist(),
        z=mapped_z.tolist(),
        s=mapped_s.tolist(),
        obj_val=raw.obj_val,
        obj_val_dual=raw.obj_val_dual,
        r_dual=raw.r_dual,
        r_prim=raw.r_prim,
        solve_time=raw.solve_time,
        iterations=raw.iterations,
    )
    problem.unpack_results(mapped, chain, inverse_data)
    original_objective = float(objective @ mapped_x)
    scaled_objective = float(np.asarray(scaling["objective"]) @ scaled_x)
    mapped_variable_hashes = {
        f"variable_{variable.id}_{variable.name()}": value_hash(
            np.asarray(variable.value)
        )
        for variable in problem.variables()
        if variable.value is not None
    }
    cache = output.parent / f"{cache_prefix}.{case_id}.canonical_solution.npz"
    np.savez_compressed(
        cache,
        status=np.asarray(str(raw.status)),
        x=mapped_x,
        z=mapped_z,
        s=mapped_s,
        obj_val=np.asarray(float(raw.obj_val)),
        obj_val_dual=np.asarray(float(raw.obj_val_dual)),
        r_dual=np.asarray(float(raw.r_dual)),
        r_prim=np.asarray(float(raw.r_prim)),
        iterations=np.asarray(int(raw.iterations)),
        row_scale=row_scale,
        column_scale=column_scale,
    )
    return problem.value, {
        "solver_invocations": 1,
        "cached_solution_injected": False,
        "cache_path": str(cache.resolve()),
        "elapsed_seconds": float(elapsed),
        "scaling": compact,
        "raw_solver": _raw_solver_details(raw),
        "objective_mapping": {
            "original_c_dot_x": original_objective,
            "scaled_Dc_dot_z": scaled_objective,
            "absolute_residual": abs(original_objective - scaled_objective),
            "relative_residual": abs(original_objective - scaled_objective)
            / max(abs(original_objective), abs(scaled_objective), 1.0e-300),
        },
        "mapped_variable_hashes": mapped_variable_hashes,
        "mapped_variables_aggregate_hash": value_hash(mapped_variable_hashes),
    }


def _minimum_owned(values: Any) -> float | None:
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    return None if finite.size == 0 else float(np.min(finite))


def _metric_payload(realized: Any, schedule: Any) -> dict[str, Any]:
    result = realized.hbf_result
    audit = dict(result.audit or {})
    checks = _hard_checks(result, audit)
    candidate_attempts = list(audit.get("stage2_candidate_attempts", []))
    primary = candidate_attempts[0] if candidate_attempts else {}
    warning_messages = [
        str(row.get("message", row)) for row in audit.get("solver_warnings", [])
    ]
    invalid_log2 = sum("log2" in item.lower() for item in warning_messages)
    return {
        "hbf_status": result.status,
        "full_covariance_final_status": audit.get("full_covariance_final_status"),
        "stage2_status": audit.get("full_covariance_stage2_status"),
        "stage2_objective": audit.get(
            "stage2_objective_value", primary.get("objective_value")
        ),
        "sensing_utility": audit.get("sensing_utility_hbf"),
        "sensing_by_object": audit.get("q_abs_hbf_by_object"),
        "q_rel_by_object": audit.get("q_rel_hbf_by_object"),
        "fairness": audit.get("sensing_relative_fairness_satisfied_hbf"),
        "raw_covariance_minimum_eigenvalue": audit.get(
            "raw_stage2_candidate_minimum_eigenvalue"
        ),
        "raw_covariance_minimum_eigenvalues_by_owned_block": audit.get(
            "raw_stage2_candidate_minimum_eigenvalues_by_block"
        ),
        "raw_covariance_psd_tolerances_by_owned_block": audit.get(
            "raw_stage2_candidate_psd_tolerances_by_block"
        ),
        "raw_covariance_power_w": audit.get("raw_covariance_power_w"),
        "total_power_w": audit.get("factorized_hbf_power_w"),
        "power_by_rb_w": audit.get("reconstructed_rf_power_by_rb_w"),
        "per_rb_power_margin_w": "NOT_APPLICABLE_GLOBAL_POWER_BUDGET",
        "total_power_margin_w": (
            None
            if audit.get("factorized_hbf_power_w") is None
            else 1.0 - float(audit["factorized_hbf_power_w"])
        ),
        "gamma_fraction": audit.get("factorized_hbf_gamma_fraction"),
        "raw_covariance_gamma_fraction": audit.get(
            "raw_stage2_candidate_gamma_fraction"
        ),
        "minimum_gamma_margin_w": _minimum_scheduled(
            audit.get("factorized_hbf_gamma_margin_w"), schedule.M_c
        ),
        "active_rate_fraction": audit.get("active_user_rate_target_fraction"),
        "raw_covariance_active_rate_fraction": audit.get(
            "raw_stage2_candidate_active_user_rate_fraction"
        ),
        "rate_per_user_bps": audit.get("actual_rate_bps"),
        "rate_target_margin_bps": audit.get("rate_target_margin_bps"),
        "minimum_active_rate_margin_bps": _minimum_owned(
            audit.get("rate_target_margin_bps")
        ),
        "factorization_valid": audit.get("factorization_valid"),
        "covariance_reconstruction_error": audit.get(
            "global_covariance_factor_reconstruction_error"
        ),
        "actual_hbf_reward_authority": audit.get(
            "actual_hbf_reward_authority_confirmed"
        ),
        "actual_hbf_power_w": audit.get("factorized_hbf_power_w"),
        "actual_hbf_gamma_fraction": audit.get(
            "factorized_hbf_gamma_fraction"
        ),
        "actual_hbf_active_rate_fraction": audit.get(
            "active_user_rate_target_fraction"
        ),
        "actual_hbf_sensing_utility": audit.get("sensing_utility_hbf"),
        "finite": audit.get("finite"),
        "hard_checks": checks,
        "all_hard_checks_pass": bool(checks and all(checks.values())),
        "fallback_used": bool(audit.get("fallback_used", False)),
        "stage2_candidate_attempt_count": len(candidate_attempts),
        "invalid_log2_warning_count": int(invalid_log2),
        "failure_reason": audit.get("failure_reason"),
    }


def _execute_direct(
    entry: dict[str, Any], configured: Any
) -> tuple[Any, Any]:
    case = load_case(entry["direct_locator"])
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
    return realized, case["schedule"]


def _execute_transition(
    entry: dict[str, Any],
    configured: Any,
    capture: list[dict[str, Any]],
    target_case_id: str,
) -> None:
    payload = read_pickle(ROOT / entry["source_path"])
    _, loaded = audit_checkpoint011()
    env = loaded[-1][2]
    env.restore_continuation_state(
        copy.deepcopy(payload["pre_action_continuation_state"])
    )
    env.hbf_preservation_config = configured
    stored_state_hash = value_hash(payload["pre_action_continuation_state"])
    restored_state_hash = value_hash(env.get_continuation_state())
    if restored_state_hash != stored_state_hash:
        raise RuntimeError(
            "transition continuation state does not reconstruct semantically"
        )
    np.random.set_state(payload["numpy_rng_state"])
    random.setstate(payload["python_rng_state"])
    transition = payload["transition"]
    action = ContinuousPlacementTopAction(
        stay=bool(transition["stay_action"]),
        target_positions_normalized=np.asarray(
            transition["executed_target_normalized"], dtype=float
        ),
        duration=int(transition["selected_duration"]),
    )
    action.validate(env.config)
    original_gap = protocol_env_module.realized_hbf_gap_and_metrics

    def wrapped_gap(*args: Any, **kwargs: Any) -> Any:
        before = len(capture)
        realized = original_gap(*args, **kwargs)
        for row in capture[before:]:
            row["realized"] = realized
            row["schedule"] = args[2]
        if any(
            row.get("case_id") == target_case_id
            for row in capture[before:]
        ):
            raise TargetCaseComplete(target_case_id)
        return realized

    protocol_env_module.realized_hbf_gap_and_metrics = wrapped_gap
    try:
        env.step_top(action)
    finally:
        protocol_env_module.realized_hbf_gap_and_metrics = original_gap


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    units = unit_index(manifest)
    cases = case_index(manifest)
    if args.unit_id not in units:
        raise KeyError(f"unknown corpus unit: {args.unit_id}")
    unit = units[args.unit_id]
    expected = [cases[case_id] for case_id in unit["case_ids"]]
    target_case_id = args.target_case or expected[0]["case_id"]
    expected_ids = [row["case_id"] for row in expected]
    if target_case_id not in expected_ids:
        raise KeyError(
            f"target case {target_case_id!r} is not in replay unit "
            f"{args.unit_id}: {expected_ids}"
        )
    target_index = expected_ids.index(target_case_id)
    target_entry = expected[target_index]
    if args.mode == "D1" and unit["kind"] != "direct":
        raise ValueError("D1 reference execution is restricted to direct cases")
    base_case = (
        load_case(expected[0]["direct_locator"])
        if unit["kind"] == "direct"
        else audit_checkpoint011()[1][-1][2]
    )
    base_config = (
        base_case["hbf_preservation_config"]
        if isinstance(base_case, dict)
        else base_case.hbf_preservation_config
    )
    configured = _configured(base_config, args.mode)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    captured: list[dict[str, Any]] = []
    stage2_call_count = 0
    reconstruction_identity_invocations = 0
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
        nonlocal stage2_call_count, reconstruction_identity_invocations
        if phase != "stage2":
            return original_solve(
                problem,
                solver=solver,
                warm_start=warm_start,
                phase=phase,
                attempt_identifier=attempt_identifier,
                solve_kwargs=solve_kwargs,
            )
        if attempt_identifier != "primary":
            raise AuditRetryForbidden(
                f"D2 audit forbids Stage-2 retry {attempt_identifier!r}"
            )
        call_index = stage2_call_count
        stage2_call_count += 1
        if call_index >= len(expected):
            raise RuntimeError("replay produced an unmanifested Stage-2 case")
        entry = expected[call_index]
        legacy = canonical_problem_identity(problem, solver=solver)
        comprehensive = comprehensive_canonical_problem_summary(
            problem, solver=solver, estimate_singular_values=False
        )
        row: dict[str, Any] = {
            "case_id": entry["case_id"],
            "legacy_canonical": legacy,
            "comprehensive_canonical": comprehensive,
            "requested_warm_start": bool(warm_start),
            "solver": solver,
            "solver_options": dict(solve_kwargs),
            "attempt_identifier": attempt_identifier,
            "canonical_hash_verified": True,
        }
        if args.mode != "D1":
            expected_hash = entry["canonical_identity_hash"]
            actual_hash = (
                comprehensive["canonical_data_hash"]
                if entry["canonical_hash_semantics"]
                == "comprehensive_semantic_v1"
                else legacy["canonical_data_hash"]
            )
            if actual_hash != expected_hash:
                row["canonical_hash_verified"] = False
                row["expected_canonical_hash"] = expected_hash
                row["actual_canonical_hash"] = actual_hash
                mismatch = (
                    f"canonical hash mismatch for {entry['case_id']}: "
                    f"{actual_hash} != {expected_hash}"
                )
                row["exception"] = f"RuntimeError: {mismatch}"
                if call_index == target_index:
                    captured.append(row)
                raise RuntimeError(
                    mismatch
                )
        if call_index < target_index:
            reconstruction_identity_invocations += 1
            return original_solve(
                problem,
                solver=solver,
                warm_start=warm_start,
                phase=phase,
                attempt_identifier=attempt_identifier,
                solve_kwargs=solve_kwargs,
            )
        if call_index > target_index:
            raise RuntimeError(
                f"replay passed target case {target_case_id!r}"
            )
        captured.append(row)
        try:
            if args.mode == "D1":
                row["direct"] = {
                    "solver_invocations": 1,
                    "cached_solution_injected": False,
                    "scaling": None,
                }
                return original_solve(
                    problem,
                    solver=solver,
                    warm_start=warm_start,
                    phase=phase,
                    attempt_identifier=attempt_identifier,
                    solve_kwargs=solve_kwargs,
                )
            result, details = _solve_or_inject(
                problem,
                solve_kwargs=solve_kwargs,
                mode=args.mode,
                output=output,
                cache_prefix=args.unit_id,
                case_id=entry["case_id"],
                solution_dir=args.solution_dir.resolve()
                if args.solution_dir is not None
                else None,
            )
            row["direct"] = details
            if args.mode == "HASH_ONLY":
                raise TargetScalingComplete(entry["case_id"])
            return result
        except TargetScalingComplete:
            raise
        except BaseException as exc:
            row["exception"] = f"{type(exc).__name__}: {exc}"
            row["exception_stack_trace"] = traceback.format_exc()
            raise

    started = time.perf_counter()
    hbf_full_covariance.solve_problem_with_advisory_capture = instrumented_solve
    caught: list[warnings.WarningMessage] = []
    worker_exception: str | None = None
    worker_traceback: str | None = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if unit["kind"] == "direct":
                realized, schedule = _execute_direct(target_entry, configured)
                captured[0]["realized"] = realized
                captured[0]["schedule"] = schedule
            else:
                _execute_transition(
                    expected[0], configured, captured, target_case_id
                )
    except (TargetCaseComplete, TargetScalingComplete):
        pass
    except BaseException as exc:
        worker_exception = f"{type(exc).__name__}: {exc}"
        worker_traceback = traceback.format_exc()
    finally:
        hbf_full_covariance.solve_problem_with_advisory_capture = original_solve
    runtime = time.perf_counter() - started

    results: list[dict[str, Any]] = []
    for entry in [target_entry]:
        recorded = captured[0] if captured else {}
        realized = recorded.pop("realized", None)
        schedule = recorded.pop("schedule", None)
        metric = (
            {
                "all_hard_checks_pass": args.mode == "HASH_ONLY",
                "failure_reason": (
                    None
                    if args.mode == "HASH_ONLY"
                    else worker_exception or "case_not_reached"
                ),
            }
            if args.mode == "HASH_ONLY"
            or realized is None
            or schedule is None
            else _metric_payload(realized, schedule)
        )
        direct = recorded.get("direct", {})
        scaling = direct.get("scaling")
        checks = {
            "case_reached": bool(recorded),
            "canonical_hash_verified": bool(
                recorded.get("canonical_hash_verified", False)
            ),
            "single_solver_invocation": (
                direct.get("solver_invocations")
                == (
                    0
                    if args.mode in {"HASH_ONLY", "SCALE_ONLY"}
                    else 1
                )
            ),
            "no_retry_or_fallback": (
                metric.get("stage2_candidate_attempt_count", 0) <= 1
                and metric.get("fallback_used") is not True
            ),
            "scaling_cone_contract": (
                True
                if args.mode == "D1"
                else bool(
                    scaling
                    and scaling["cone_block_audit"]["all_checks_pass"]
                )
            ),
            "physical_hard_checks": bool(
                metric.get("all_hard_checks_pass", False)
            ),
        }
        results.append(
            {
                "case_id": entry["case_id"],
                "mode": args.mode,
                "repetition": int(args.repetition),
                "checks": checks,
                "all_checks_pass": all(checks.values()),
                "canonical": {
                    key: value
                    for key, value in recorded.items()
                    if key
                    not in {
                        "direct",
                        "exception_stack_trace",
                    }
                },
                "direct": direct,
                "metrics": metric,
                "exception": recorded.get("exception") or worker_exception,
                "exception_stack_trace": recorded.get(
                    "exception_stack_trace", worker_traceback
                ),
            }
        )
    payload = {
        "schema_version": "stage2_d2_audit_worker_v2",
        "manifest_hash": manifest["manifest_hash"],
        "unit_id": args.unit_id,
        "target_case_id": target_case_id,
        "unit_kind": unit["kind"],
        "mode": args.mode,
        "repetition": int(args.repetition),
        "fresh_process_pid": os.getpid(),
        "runtime_seconds": float(runtime),
        "worker_exception": worker_exception,
        "stage2_calls_through_target": int(stage2_call_count),
        "reconstruction_identity_invocations": int(
            reconstruction_identity_invocations
        ),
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
        "results": results,
        "policy_updates": 0,
        "critic_updates": 0,
        "gae_calls": 0,
        "optimizer_steps": 0,
        "transitions_collected": 0,
        "transitions_consumed": 0,
        "checkpoint_012_created": False,
        "diagnostic_only": True,
        "production_logic_modified": False,
    }
    payload["result_hash"] = semantic_json_hash(payload)
    write_json(output, payload)
    return payload


def main() -> None:
    args = parse_args()
    payload = run_worker(args)
    print(
        json.dumps(
            {
                "unit_id": payload["unit_id"],
                "mode": payload["mode"],
                "case_count": len(payload["results"]),
                "pass_count": sum(
                    row["all_checks_pass"] for row in payload["results"]
                ),
                "runtime_seconds": payload["runtime_seconds"],
                "worker_exception": payload["worker_exception"],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
