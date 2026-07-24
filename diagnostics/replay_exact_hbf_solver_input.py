from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import pickle
import time

import numpy as np

from diagnostics.replay_failed_hbf_intervals import (
    capture_process_stderr,
    factorization_diagnostics,
    file_sha256,
    first_failed_invariant,
    raw_covariance_diagnostics,
    solver_trace_from_audit,
    write_json,
)
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers import hbf_full_covariance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay an exact frozen HBF solver input")
    parser.add_argument("--solver-input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage2-profile")
    parser.add_argument(
        "--stage2-parameterization",
        choices=(
            "legacy_rf_covariance",
            "gram_whitened_zero_slack",
            "gram_orthonormal_zero_slack",
            "identity_zero_slack",
        ),
    )
    parser.add_argument("--disable-fallback", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    replay_solver_input(
        args.solver_input.resolve(),
        args.output_dir.resolve(),
        stage2_profile=args.stage2_profile,
        stage2_parameterization=args.stage2_parameterization,
        disable_fallback=args.disable_fallback,
    )


def replay_solver_input(
    solver_input_path: Path,
    output_dir: Path,
    *,
    stage2_profile: str | None = None,
    stage2_parameterization: str | None = None,
    disable_fallback: bool = False,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite repaired replay: {output_dir}")
    output_dir.mkdir(parents=True)
    source_manifest_path = solver_input_path.parent / "solver_input_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest["exact_solver_input_sha256"] != file_sha256(solver_input_path):
        raise RuntimeError("exact solver-input SHA-256 differs from its manifest")
    payload = pickle.loads(solver_input_path.read_bytes())
    if (
        payload["requested_interval_identity"]
        != source_manifest["requested_interval_identity"]
    ):
        raise RuntimeError("solver-input identity differs from its manifest")
    preservation = payload["hbf_preservation_config"]
    if stage2_parameterization is not None:
        preservation = replace(
            preservation,
            m4_stage2_parameterization=stage2_parameterization,
        )
    if disable_fallback:
        preservation = replace(
            preservation,
            full_covariance_fallback_on_numerical_error=False,
        )
    started = time.perf_counter()
    stderr_path = output_dir / "solver_stderr.txt"
    previous_profile = hbf_full_covariance.STAGE2_NUMERICAL_PROFILE_OVERRIDE
    hbf_full_covariance.STAGE2_NUMERICAL_PROFILE_OVERRIDE = stage2_profile
    try:
        with capture_process_stderr(stderr_path):
            realized = realized_hbf_gap_and_metrics(
                payload["channel"],
                payload["fd_result"],
                payload["schedule"],
                payload["config"],
                available_array_view=payload["available_array_view"],
                hbf_preservation_config=preservation,
                qos_target_bps=payload["qos_target_bps"],
                gamma_min=payload["gamma_min"],
                sensing_weights=payload["sensing_weights"],
            )
    finally:
        hbf_full_covariance.STAGE2_NUMERICAL_PROFILE_OVERRIDE = previous_profile
    hbf_result = realized.hbf_result
    audit = dict(hbf_result.audit or {})
    config = payload["config"]
    np.savez_compressed(
        output_dir / "raw_covariance_diagnostics.npz",
        **raw_covariance_diagnostics(audit, config),
    )
    if audit.get("factorization_rows"):
        factor_arrays = factorization_diagnostics(hbf_result, audit, config)
    else:
        factor_arrays = {
            "F_RF_by_rb": np.asarray(hbf_result.F_RF_by_rb),
            "F_BB": np.asarray(hbf_result.F_BB),
            "W_hbf": np.asarray(hbf_result.W_hbf),
            "factorization_not_reached": np.asarray(True),
            "raw_candidate_postcheck_failures": np.asarray(
                audit.get("raw_stage2_candidate_postcheck_failures", []),
                dtype="U64",
            ),
        }
    np.savez_compressed(
        output_dir / "factorization_diagnostics.npz", **factor_arrays
    )
    solver_trace = solver_trace_from_audit(audit, stderr_path)
    solver_trace.update(
        {
            "fallback_returned": bool(audit.get("fallback_returned", False)),
            "fallback_passed_raw_postchecks": audit.get(
                "fallback_passed_raw_postchecks"
            ),
            "raw_candidate_postcheck_checks": audit.get(
                "raw_stage2_candidate_postcheck_checks"
            ),
            "raw_candidate_postcheck_failures": audit.get(
                "raw_stage2_candidate_postcheck_failures"
            ),
            "stage2_numerical_profile": audit.get("stage2_numerical_profile"),
            "stage2_primary_warm_start": audit.get("stage2_primary_warm_start"),
        }
    )
    write_json(output_dir / "solver_trace.json", solver_trace)
    sensing_utility = audit.get("sensing_utility_hbf")
    sensing_utility_value = (
        float(sensing_utility) if sensing_utility is not None else float("nan")
    )
    reward_authority = bool(
        audit.get("actual_hbf_reward_authority_confirmed") is True
        and audit.get("sensing_reward_authority") == "realized_factorized_hbf"
        and np.isfinite(sensing_utility_value)
        and np.isclose(
            float(realized.hbf_metric.sensing_score),
            sensing_utility_value,
            rtol=0.0,
            atol=1.0e-10,
        )
    )
    checks = {
        "stage1_certified_zero_slack": audit.get(
            "full_covariance_stage1_status"
        ) == "certified_numerical_zero_slack_from_m3",
        "zero_slack_elimination_used": audit.get(
            "stage2_zero_slack_elimination_used"
        ) is True,
        "gram_whitening_valid_every_rb": audit.get(
            "gram_whitening_valid_every_rb"
        ) is True,
        "gram_whitening_power_identity_valid_every_rb": audit.get(
            "gram_whitening_power_identity_valid_every_rb"
        ) is True,
        "raw_covariance_postchecks_pass": audit.get(
            "raw_stage2_candidate_passed_all_postchecks"
        ) is True,
        "gamma_fraction_is_one": audit.get("factorized_hbf_gamma_fraction") == 1.0,
        "active_user_rate_fraction_is_one": audit.get(
            "active_user_rate_target_fraction"
        ) == 1.0,
        "raw_covariance_power_valid": audit.get("raw_covariance_power_valid") is True,
        "factorized_hbf_power_valid": audit.get(
            "post_factorization_power_valid"
        ) is True,
        "factorization_valid": audit.get("factorization_valid") is True,
        "finite_normalized_sensing": bool(
            np.all(
                np.isfinite(
                    np.asarray(
                        audit.get("sensing_normalized_hbf_by_object", []),
                        dtype=float,
                    )
                )
            )
            and np.isfinite(sensing_utility_value)
        ),
        "actual_hbf_reward_authority_confirmed": reward_authority,
        "hbf_result_status_ok": str(hbf_result.status) == "ok",
    }
    result = {
        "schema_version": "exact_hbf_solver_input_replay_result_v1",
        "requested_interval_identity": payload["requested_interval_identity"],
        "source_hashes_asserted_before_hbf": payload["hashes_asserted_before_hbf"],
        "source_interval": payload["source_interval"],
        "hbf_result_status": hbf_result.status,
        "full_covariance_final_status": audit.get("full_covariance_final_status"),
        "full_covariance_stage1_status": audit.get("full_covariance_stage1_status"),
        "full_covariance_stage2_status": audit.get("full_covariance_stage2_status"),
        "fallback_used": audit.get("fallback_used"),
        "factorized_hbf_gamma_fraction": audit.get("factorized_hbf_gamma_fraction"),
        "active_user_rate_target_fraction": audit.get(
            "active_user_rate_target_fraction"
        ),
        "raw_covariance_power_valid": audit.get("raw_covariance_power_valid"),
        "post_factorization_power_valid": audit.get(
            "post_factorization_power_valid"
        ),
        "factorization_valid": audit.get("factorization_valid"),
        "raw_covariance_power_w": audit.get("raw_covariance_power_w"),
        "factorized_hbf_power_w": audit.get("factorized_hbf_power_w"),
        "sensing_utility_hbf": sensing_utility,
        "sensing_normalized_hbf_by_object": audit.get(
            "sensing_normalized_hbf_by_object"
        ),
        "raw_metric_not_used_as_reward": audit.get(
            "raw_metric_not_used_as_reward"
        ),
        "actual_hbf_metric_available": audit.get("actual_hbf_metric_available"),
        "actual_hbf_reward_authority_confirmed": reward_authority,
        "m4_stage2_parameterization_requested": audit.get(
            "m4_stage2_parameterization_requested"
        ),
        "m4_stage2_parameterization_used": audit.get(
            "m4_stage2_parameterization_used"
        ),
        "stage2_zero_slack_elimination_used": audit.get(
            "stage2_zero_slack_elimination_used"
        ),
        "stage2_zero_slack_elimination_tolerance": audit.get(
            "stage2_zero_slack_elimination_tolerance"
        ),
        "stage1_maximum_slack_before_elimination": audit.get(
            "stage1_maximum_slack_before_elimination"
        ),
        "stage2_slack_variable_count": audit.get("stage2_slack_variable_count"),
        "stage2_status": audit.get("stage2_status"),
        "gram_rank": audit.get("gram_rank"),
        "gram_min_positive_eigenvalue": audit.get(
            "gram_min_positive_eigenvalue"
        ),
        "gram_max_eigenvalue": audit.get("gram_max_eigenvalue"),
        "gram_condition_number_positive_subspace": audit.get(
            "gram_condition_number_positive_subspace"
        ),
        "gram_whitening_residual": audit.get("gram_whitening_residual"),
        "gram_whitening_power_identity_residual": audit.get(
            "gram_whitening_power_identity_residual"
        ),
        "gram_whitening_valid_every_rb": audit.get(
            "gram_whitening_valid_every_rb"
        ),
        "gram_whitening_power_identity_valid_every_rb": audit.get(
            "gram_whitening_power_identity_valid_every_rb"
        ),
        "checks": checks,
        "all_repaired_checks_pass": all(checks.values()),
        "first_failed_invariant": first_failed_invariant(audit),
        "solver_trace_summary": solver_trace,
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(output_dir / "replay_result.json", result)
    manifest = {
        "schema_version": "exact_hbf_solver_input_replay_manifest_v1",
        "requested_interval_identity": payload["requested_interval_identity"],
        "source_solver_input": str(solver_input_path),
        "source_solver_input_sha256": file_sha256(solver_input_path),
        "source_solver_input_manifest": str(source_manifest_path),
        "hashes_asserted_before_hbf": payload["hashes_asserted_before_hbf"],
        "policy_updates": 0,
        "requested_stage2_profile": stage2_profile,
        "requested_stage2_parameterization": stage2_parameterization,
        "fallback_disabled_for_profile_probe": disable_fallback,
        "runtime_seconds": result["runtime_seconds"],
    }
    write_json(output_dir / "replay_manifest.json", manifest)
    print(json.dumps(result, indent=2, sort_keys=True, default=str), flush=True)
    return result


if __name__ == "__main__":
    main()
