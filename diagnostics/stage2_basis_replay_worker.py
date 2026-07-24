from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np

from core.metrics import compute_fast_reward
from diagnostics.stage2_basis_stability import (
    load_case,
    value_hash,
    write_json,
)
from diagnostics.stage2_conditioning_forensics import canonical_problem_identity
from solvers import hbf_full_covariance
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers.hbf_communication_preservation import (
    full_covariance_sensing_first_hbf_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay one frozen Stage-2 case in an isolated process"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--repetition", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--store-analog", action="store_true")
    return parser.parse_args()


def _selected_case(manifest: dict[str, Any], case_id: str) -> dict[str, Any]:
    matches = [row for row in manifest["cases"] if row["case_id"] == case_id]
    if len(matches) != 1:
        raise KeyError(f"manifest does not contain exactly one case {case_id!r}")
    return matches[0]


def _warning_rows(caught: list[warnings.WarningMessage]) -> list[dict[str, str]]:
    return [
        {
            "category": item.category.__name__,
            "message": str(item.message),
            "filename": str(item.filename),
            "line": str(item.lineno),
        }
        for item in caught
    ]


def _minimum_scheduled(
    value: Any,
    scheduled: np.ndarray,
) -> float | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    mask = np.asarray(scheduled, dtype=bool)
    if array.shape == mask.T.shape:
        mask = mask.T
    if array.shape != mask.shape or not np.any(mask):
        return None
    selected = array[mask]
    return float(np.min(selected)) if np.all(np.isfinite(selected)) else None


def _hard_checks(result: Any, audit: dict[str, Any]) -> dict[str, bool]:
    sensing_utility = audit.get("sensing_utility_hbf")
    checks = {
        "hbf_status_ok": str(result.status) == "ok",
        "raw_covariance_postchecks_pass": (
            audit.get("raw_stage2_candidate_passed_all_postchecks") is True
        ),
        "raw_covariance_power_valid": (
            audit.get("raw_covariance_power_valid") is True
        ),
        "physical_power_budget_valid": (
            audit.get("physical_power_budget_valid") is True
        ),
        "post_factorization_power_valid": (
            audit.get("post_factorization_power_valid") is True
        ),
        "covariance_factor_power_consistency_valid": (
            audit.get("covariance_factor_power_consistency_valid") is True
        ),
        "gamma_fraction_is_one": (
            audit.get("factorized_hbf_gamma_fraction") == 1.0
        ),
        "rate_fraction_is_one": (
            audit.get("active_user_rate_target_fraction") == 1.0
        ),
        "rate_domain_valid": audit.get("rate_domain_valid") is True,
        "factorization_valid": audit.get("factorization_valid") is True,
        "post_factorization_constraint_valid": (
            audit.get("post_factorization_constraint_valid") is True
        ),
        "actual_hbf_authority": (
            audit.get("actual_hbf_reward_authority_confirmed") is True
            and audit.get("sensing_reward_authority")
            == "realized_factorized_hbf"
        ),
        "finite_sensing_utility": bool(
            sensing_utility is not None
            and np.isfinite(float(sensing_utility))
        ),
    }
    return checks


def _basis_audit(audit: dict[str, Any]) -> dict[str, Any]:
    names = (
        "gram_coordinate_parameterization",
        "gram_basis_hash_by_rb",
        "gram_power_metric_hash_by_rb",
        "gram_retained_eigenvalues_by_rb",
        "gram_retained_eigenvalue_cluster_sizes_by_rb",
        "gram_largest_eigenvalue_cluster_by_rb",
        "gram_rank",
        "gram_discarded_mode_count_by_rb",
        "gram_basis_frobenius_norm_by_rb",
        "gram_basis_spectral_norm_by_rb",
        "gram_basis_orthogonality_residual_by_rb",
        "gram_min_positive_eigenvalue",
        "gram_max_eigenvalue",
        "gram_condition_number_positive_subspace",
        "gram_eigenvalue_threshold",
        "gram_coordinate_metric_residual",
        "gram_whitening_valid_by_rb",
        "gram_whitening_valid_every_rb",
        "gram_inverse_square_root_used_by_rb",
        "gram_orthonormal_basis_used_by_rb",
        "gram_identity_basis_used_by_rb",
        "gram_deterministic_eigenvector_phase_normalization_by_rb",
    )
    return {name: audit.get(name) for name in names}


def _result_payload(
    realized: Any,
    case: dict[str, Any],
    *,
    configured: Any,
    caught: list[warnings.WarningMessage],
    canonical_attempts: list[dict[str, Any]],
    runtime_seconds: float,
    covariance_path: Path,
    store_analog: bool,
) -> dict[str, Any]:
    result = realized.hbf_result
    audit = dict(result.audit or {})
    hard_checks = _hard_checks(result, audit)
    reward = None
    reward_breakdown = None
    reward_exception = None
    if case["queue_lengths"] is not None:
        try:
            reward, reward_breakdown = compute_fast_reward(
                realized.hbf_metric,
                rate_min=case["qos_target_bps"],
                queue_lengths=case["queue_lengths"],
                fd_result=None,
                schedule=case["schedule"],
                config=case["config"],
                qos_epsilon_bps=case["qos_epsilon_bps"],
            )
        except Exception as exc:
            reward_exception = f"{type(exc).__name__}: {exc}"

    C_BB = audit.get("full_covariance_C_BB")
    S_BB = audit.get("full_covariance_S_BB")
    covariance_saved = bool(C_BB is not None and S_BB is not None)
    covariance_factor_hash = None
    analog_hash = value_hash(result.F_RF_by_rb)
    if covariance_saved:
        C_array = np.asarray(C_BB, dtype=complex)
        S_array = np.asarray(S_BB, dtype=complex)
        covariance_factor_hash = value_hash(
            result.F_RF_by_rb,
            C_array,
            S_array,
        )
        arrays = {
            "C_BB": C_array,
            "S_BB": S_array,
            "F_RF_by_rb": (
                np.asarray(result.F_RF_by_rb, dtype=complex)
                if store_analog
                else np.zeros((0, 0, 0), dtype=complex)
            ),
        }
        covariance_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(covariance_path, **arrays)

    warnings_rows = _warning_rows(caught)
    candidate_attempts = audit.get("stage2_candidate_attempts") or []
    minimum_eigenvalue = audit.get("raw_stage2_candidate_minimum_eigenvalue")
    psd_tolerance = audit.get(
        "raw_stage2_candidate_psd_tolerance_at_worst_block"
    )
    invalid_covariance_accepted = bool(
        str(result.status) == "ok"
        and (
            not hard_checks["raw_covariance_postchecks_pass"]
            or (
                minimum_eigenvalue is not None
                and psd_tolerance is not None
                and float(minimum_eigenvalue) < -float(psd_tolerance)
            )
        )
    )
    return {
        "solver_completed": True,
        "hbf_status": result.status,
        "full_covariance_final_status": audit.get(
            "full_covariance_final_status"
        ),
        "full_covariance_stage1_status": audit.get(
            "full_covariance_stage1_status"
        ),
        "full_covariance_stage2_status": audit.get(
            "full_covariance_stage2_status"
        ),
        "stage2_parameterization_requested": configured.m4_stage2_parameterization,
        "stage2_parameterization_used": audit.get(
            "m4_stage2_parameterization_used"
        ),
        "stage2_numerical_profile": audit.get("stage2_numerical_profile"),
        "stage2_solver_options": audit.get("stage2_solver_options"),
        "stage2_sdp_solve_count": audit.get("sensing_stage2_sdp_solve_count"),
        "stage2_candidate_attempt_count": audit.get(
            "stage2_candidate_attempt_count"
        ),
        "stage2_candidate_attempts": candidate_attempts,
        "stage2_solve_time_seconds": audit.get("stage2_solve_time"),
        "total_runtime_seconds": float(runtime_seconds),
        "fallback_used": bool(audit.get("fallback_used", False)),
        "selected_stage2_solver": audit.get("selected_stage2_solver"),
        "primary_stage2_status": audit.get("primary_stage2_status"),
        "solver_exception": audit.get("solver_exception"),
        "failure_reason": audit.get("failure_reason"),
        "canonical_attempts": canonical_attempts,
        "canonical_hashes": [
            row.get("canonical_data_hash") for row in canonical_attempts
        ],
        "basis": _basis_audit(audit),
        "basis_hash": value_hash(
            audit.get("gram_basis_hash_by_rb"),
            audit.get("gram_power_metric_hash_by_rb"),
        ),
        "analog_hash": analog_hash,
        "physical_covariance_hash": covariance_factor_hash,
        "physical_covariance_hash_semantics": (
            "exact fixed-analog factor representation hash over "
            "F_RF, C_BB, and S_BB"
        ),
        "covariance_npz": covariance_path.name if covariance_saved else None,
        "covariance_saved": covariance_saved,
        "minimum_covariance_eigenvalue": minimum_eigenvalue,
        "covariance_psd_tolerance": psd_tolerance,
        "invalid_covariance_accepted": invalid_covariance_accepted,
        "hard_checks": hard_checks,
        "all_hard_checks_pass": bool(all(hard_checks.values())),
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
        "factorization_valid": audit.get("factorization_valid"),
        "actual_hbf_reward_authority_confirmed": audit.get(
            "actual_hbf_reward_authority_confirmed"
        ),
        "sensing_utility": audit.get("sensing_utility_hbf"),
        "q_abs_by_object": audit.get("sensing_q_abs_hbf_by_object"),
        "q_abs_min": audit.get("sensing_q_abs_hbf_min"),
        "q_rel_by_object": audit.get("sensing_q_rel_hbf_by_object"),
        "reward": reward,
        "reward_breakdown": reward_breakdown,
        "reward_exception": reward_exception,
        "source_fast_reward": case["source_fast_reward"],
        "warning_count": len(warnings_rows),
        "warnings": warnings_rows,
        "invalid_log2_warning_count": sum(
            "log2" in row["message"].lower() for row in warnings_rows
        ),
        "clarabel_svd_warning_or_exception": bool(
            any(
                "svd" in row["message"].lower()
                and "clarabel" in (
                    str(audit.get("selected_stage2_solver", "")).lower()
                    + str(audit.get("primary_stage2_solver", "")).lower()
                )
                for row in warnings_rows
            )
            or "svd" in str(audit.get("failure_reason", "")).lower()
            or "svd" in str(audit.get("solver_exception", "")).lower()
        ),
    }


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entry = _selected_case(manifest, args.case_id)
    case = load_case(entry)
    production_default_requested = args.mode == "production_default"
    resolved_mode = (
        full_covariance_sensing_first_hbf_config().m4_stage2_parameterization
        if production_default_requested
        else args.mode
    )
    configured = replace(
        case["hbf_preservation_config"],
        m4_stage2_parameterization=resolved_mode,
    )
    canonical_attempts: list[dict[str, Any]] = []
    original_solve = hbf_full_covariance.solve_problem_with_advisory_capture

    def instrumented_solve(
        problem: Any,
        *,
        solver: str,
        warm_start: bool,
        phase: str,
        attempt_identifier: str,
        solve_kwargs: dict[str, Any],
    ) -> Any:
        if phase == "stage2":
            identity = canonical_problem_identity(problem, solver=solver)
            canonical_attempts.append(
                {
                    **identity,
                    "phase": phase,
                    "attempt_identifier": attempt_identifier,
                    "warm_start": bool(warm_start),
                    "solver_options": dict(solve_kwargs),
                    "warm_start_variable_hash": value_hash(
                        [
                            None
                            if variable.value is None
                            else np.asarray(variable.value)
                            for variable in problem.variables()
                        ]
                    ),
                }
            )
        return original_solve(
            problem,
            solver=solver,
            warm_start=warm_start,
            phase=phase,
            attempt_identifier=attempt_identifier,
            solve_kwargs=solve_kwargs,
        )

    output = args.output.resolve()
    covariance_path = output.with_suffix(".covariance.npz")
    hbf_full_covariance.solve_problem_with_advisory_capture = instrumented_solve
    started = time.perf_counter()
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
        runtime_seconds = time.perf_counter() - started
        result = _result_payload(
            realized,
            case,
            configured=configured,
            caught=caught,
            canonical_attempts=canonical_attempts,
            runtime_seconds=runtime_seconds,
            covariance_path=covariance_path,
            store_analog=bool(args.store_analog),
        )
    except BaseException as exc:
        runtime_seconds = time.perf_counter() - started
        result = {
            "solver_completed": False,
            "hbf_status": "worker_exception",
            "stage2_parameterization_requested": resolved_mode,
            "stage2_parameterization_used": None,
            "stage2_candidate_attempt_count": None,
            "stage2_candidate_attempts": [],
            "stage2_solve_time_seconds": None,
            "total_runtime_seconds": float(runtime_seconds),
            "fallback_used": False,
            "solver_exception": f"{type(exc).__name__}: {exc}",
            "failure_reason": f"{type(exc).__name__}: {exc}",
            "canonical_attempts": canonical_attempts,
            "canonical_hashes": [
                row.get("canonical_data_hash") for row in canonical_attempts
            ],
            "basis": {},
            "basis_hash": None,
            "analog_hash": None,
            "physical_covariance_hash": None,
            "covariance_npz": None,
            "covariance_saved": False,
            "invalid_covariance_accepted": False,
            "hard_checks": {},
            "all_hard_checks_pass": False,
            "reward": None,
            "source_fast_reward": case["source_fast_reward"],
            "warning_count": len(caught),
            "warnings": _warning_rows(caught),
            "clarabel_svd_warning_or_exception": (
                "svd" in str(exc).lower()
                and "clarabel" in str(configured.repair_solver).lower()
            ),
        }
    finally:
        hbf_full_covariance.solve_problem_with_advisory_capture = original_solve

    payload = {
        "schema_version": "stage2_basis_isolated_replay_v1",
        "case_id": args.case_id,
        "role": entry["role"],
        "source_path": entry["source_path"],
        "solver_input_hash": entry["solver_input_hash"],
        "mode": resolved_mode,
        "production_default_requested": production_default_requested,
        "repetition": int(args.repetition),
        "fresh_process_pid": __import__("os").getpid(),
        "policy_updates": 0,
        "optimizer_steps": 0,
        "checkpoint_005_created": False,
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
                "case_id": payload["case_id"],
                "mode": payload["mode"],
                "repetition": payload["repetition"],
                "hbf_status": result.get("hbf_status"),
                "hard_pass": result.get("all_hard_checks_pass"),
                "runtime_seconds": result.get("total_runtime_seconds"),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
