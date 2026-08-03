from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from diagnostics import stage2_v11_update12 as base
from diagnostics.stage2_v13_evaluation import RUN_DIR, load_v13_target
from diagnostics.stage2_v13_migration import MIGRATION_DIR
from solvers.hbf_communication_preservation import scaled_identity_v13_hbf_config
from solvers.stage2_scaled_identity import (
    V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH,
    V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
    V13_FALLBACK_CLASSIFIER,
    V13_STAGE2_NUMERICAL_CONTRACT_HASH,
)


SOURCE_COMMIT = "035e4a130e956959506769843554ed2cc2481de6"
APPROVED_REASON_SIGNATURES = {
    "APPROVED_PRE_CANDIDATE_SVD_PANIC": "clarabel_panic_svd_1_v1",
    "APPROVED_PRE_CANDIDATE_CLARABEL_INSUFFICIENT_PROGRESS": (
        "clarabel_insufficient_progress_unpack_v1"
    ),
}


def _all_finite(values: Any) -> bool:
    try:
        return bool(np.all(np.isfinite(np.asarray(values, dtype=float))))
    except (TypeError, ValueError):
        return False


def _configure_v13() -> None:
    mode = scaled_identity_v13_hbf_config()
    base.shared.HBF_MODE = mode
    base.collector.HBF_MODE = mode


def _fallback_contract_valid(row: dict[str, Any]) -> bool:
    fallback_count = int(row.get("stage2_fallback_solver_invocation_count", -1))
    if fallback_count == 0:
        return bool(
            row.get("stage2_fallback_invoked") is False
            and row.get("stage2_candidate_source") == "D2"
            and row.get("stage2_candidate_count_before_fallback") == 1
            and row.get("stage2_root_failure_signature_id") is None
        )
    eligibility = row.get("stage2_fallback_eligibility") or {}
    checks = eligibility.get("checks") or {}
    reason = row.get("stage2_fallback_reason")
    signature = row.get("stage2_root_failure_signature_id")
    canonical_hashes = dict(row.get("stage2_d2_canonical_hashes") or {})
    return bool(
        fallback_count == 1
        and row.get("stage2_fallback_invoked") is True
        and APPROVED_REASON_SIGNATURES.get(str(reason)) == signature
        and row.get("stage2_candidate_source") == "D1"
        and row.get("stage2_candidate_count_before_fallback") == 0
        and eligibility.get("eligible") is True
        and eligibility.get("reason") == reason
        and eligibility.get("signature_id") == signature
        and checks
        and all(checks.values())
        and canonical_hashes
        and all(bool(value) for value in canonical_hashes.values())
        and str(row.get("stage2_d1_fallback_status", "")).lower()
        in {"optimal", "optimal_inaccurate", "solved", "almostsolved"}
        and row.get("stage2_physical_problem_hash_before_d2")
        == row.get("stage2_physical_problem_hash_before_d1")
        and row.get("stage2_canonical_mathematical_problem_hash_before_d2")
        == row.get("stage2_canonical_mathematical_problem_hash_before_d1")
    )


def _v13_transition_gate(exported: dict[str, Any], env: Any) -> dict[str, Any]:
    intervals = list(exported.get("hbf_interval_audit", []))
    continuation = env.get_continuation_state()
    fields = continuation["fields"]
    queues = np.asarray(fields["queue_lengths"], dtype=float)
    drops = np.asarray(fields["last_dropped_bits"], dtype=float)
    fallback_counts = [
        int(row.get("stage2_fallback_solver_invocation_count", -1))
        for row in intervals
    ]
    checks = {
        "exactly_two_intervals": len(intervals) == base.EXECUTED_DURATION,
        "schema_exact": bool(intervals)
        and all(
            row.get("stage2_numerical_schema")
            == V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA
            for row in intervals
        ),
        "contract_hash_exact": bool(intervals)
        and all(
            row.get("stage2_numerical_contract_hash")
            == V13_STAGE2_NUMERICAL_CONTRACT_HASH
            for row in intervals
        ),
        "classifier_and_allowlist_exact": bool(intervals)
        and all(
            row.get("stage2_fallback_classifier") == V13_FALLBACK_CLASSIFIER
            and row.get("stage2_failure_allowlist_hash")
            == V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH
            for row in intervals
        ),
        "mapping_exact": bool(intervals)
        and all(
            row.get("covariance_realization_mapping")
            == "actual_hbf_authoritative_psd_projection_v1"
            for row in intervals
        ),
        "one_d2_each": bool(intervals)
        and all(
            int(row.get("stage2_primary_solver_invocation_count", -1)) == 1
            for row in intervals
        ),
        "d1_at_most_once": bool(intervals)
        and all(count in {0, 1} for count in fallback_counts),
        "fallback_contract_exact": bool(intervals)
        and all(_fallback_contract_valid(row) for row in intervals),
        "clarabel_limit_exact": bool(intervals)
        and all(
            int(row.get("stage2_total_clarabel_invocation_count", -1))
            == 1 + count
            <= 2
            for row, count in zip(intervals, fallback_counts)
        ),
        "zero_scs_retry_and_reward_selection": bool(intervals)
        and all(
            int(row.get("stage2_total_scs_invocation_count", -1)) == 0
            and int(row.get("stage2_retry_count", -1)) == 0
            and row.get("stage2_reward_based_candidate_selection") is False
            for row in intervals
        ),
        "realized_covariances_valid": bool(intervals)
        and all(
            row.get("all_realized_covariances_finite") is True
            and row.get("all_realized_covariances_hermitian") is True
            and row.get("all_realized_covariances_psd") is True
            for row in intervals
        ),
        "factorization_and_reconstruction_valid": bool(intervals)
        and all(
            row.get("factorization_valid") is True
            and row.get("covariance_reconstruction_valid") is True
            for row in intervals
        ),
        "actual_hbf_power_valid": bool(intervals)
        and all(
            row.get("physical_power_budget_valid") is True
            and row.get("post_factorization_power_valid") is True
            for row in intervals
        ),
        "actual_hbf_gamma_and_rate_one": bool(intervals)
        and all(
            np.isclose(float(row.get("factorized_hbf_gamma_fraction", np.nan)), 1.0)
            and np.isclose(
                float(row.get("active_user_rate_target_fraction", np.nan)), 1.0
            )
            for row in intervals
        ),
        "actual_hbf_domains_and_q_valid": bool(intervals)
        and all(
            row.get("actual_rate_domain_valid") is True
            and row.get("actual_hbf_q_metrics_finite") is True
            and _all_finite(row.get("actual_user_rates_bps"))
            for row in intervals
        ),
        "actual_hbf_sensing_and_authority_valid": bool(intervals)
        and all(
            row.get("actual_hbf_sensing_quality_valid") is True
            and row.get("actual_hbf_authoritative_acceptance_valid") is True
            and row.get("v11_solver_contract_valid") is True
            and row.get("hbf_reward_authority_confirmed") is True
            for row in intervals
        ),
        "invalid_log2_zero": int(exported.get("invalid_log2_warning_count", -1))
        == 0,
        "reward_finite": np.isfinite(float(exported.get("reward", np.nan))),
        "queue_finite_and_bounded": bool(
            np.all(np.isfinite(queues))
            and np.all(queues >= 0.0)
            and np.all(queues <= float(env.config.queue_max_bits))
        ),
        "dropped_bits_zero": bool(np.all(drops == 0.0)),
        "switching_finite": bool(
            np.isfinite(float(fields["last_tau_sw"]))
            and np.isfinite(float(fields["last_e_sw"]))
        ),
    }
    return {
        "schema_version": "stage2_v13_update14_transition_authority_gate_v1",
        "checks": checks,
        "fallback_interval_count": sum(fallback_counts),
        "all_checks_pass": all(checks.values()),
    }


def _configure_base() -> None:
    runtime = load_v13_target(MIGRATION_DIR)[6]._hbf_runtime_metadata()
    base.UPDATE = 14
    base.GLOBAL_STEPS = (52, 53, 54, 55)
    base.DEFAULT_RUN_DIR = RUN_DIR
    base.MIGRATION_DIR = MIGRATION_DIR
    base.TARGET_HBF_HASH = runtime["effective_hbf_algorithm_hash"]
    base.TARGET_HBF_SCHEMA = runtime["hbf_algorithm_hash_schema"]
    base.V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA = (
        V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA
    )
    base.V11_STAGE2_NUMERICAL_CONTRACT_HASH = V13_STAGE2_NUMERICAL_CONTRACT_HASH
    base._load_target = load_v13_target
    base._configure_v11 = _configure_v13
    base._v11_transition_gate = _v13_transition_gate
    base.TRANSITION_CONTEXT_SCHEMA = "stage2_v13_update14_transition_context_v1"
    base.RESULT_SCHEMA = "stage2_v13_update14_result_v1"
    base.CHECKPOINT_PROVENANCE_SCHEMA = (
        "stage2_v13_update14_checkpoint_provenance_v1"
    )
    base.CHECKPOINT_EXPECTED_SCHEMA = "stage2_v13_checkpoint014_expected_identity_v1"
    base.CHECKPOINT_RELOAD_SCHEMA = "stage2_v13_checkpoint014_reload_v1"
    base.ROLLOUT_SOURCE = "fresh_v13_update14_rollout"
    base.AUTHORITY_CHECK_NAME = "v13_clarabel_allowlist_actual_hbf_authority"
    base.AUTHORITY_GATE_KEY = "v13_allowlist_actual_hbf_authority_gate"
    base.SOURCE_CHECKPOINT_CHECK_NAME = "source_checkpoint_migrated_013_v13"
    base.ALL_AUTHORITY_GATES_CHECK_NAME = "all_v13_authority_gates_pass"
    base.INITIAL_FAILURE_CLASSIFICATION = "FAIL_UPDATE14_NUMERICAL_OR_FINAL_EFFECT"
    base.ON_POLICY_FAILURE_CLASSIFICATION = "FAIL_UPDATE14_ON_POLICY_INTEGRITY"
    base.PERSISTENCE_FAILURE_CLASSIFICATION = "FAIL_UPDATE14_PERSISTENCE"
    base.PROVENANCE_FAILURE_CLASSIFICATION = "FAIL_V13_PROVENANCE"
    base.CHECKPOINT_RELOAD_FAILURE_CLASSIFICATION = "FAIL_CHECKPOINT014_RELOAD"
    base.PASS_CLASSIFICATION = "PASS_UPDATE14_V13"
    base.RELOAD_MODULE = "diagnostics.stage2_v13_update14"
    base.ROOT_SOURCE_COMMIT = SOURCE_COMMIT
    base.ADDITIONAL_CHECKPOINT_PROVENANCE = {
        "stage2_fallback_classifier": V13_FALLBACK_CLASSIFIER,
        "stage2_failure_allowlist_hash": (
            V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH
        ),
        "checkpoint013_v13_reevaluation_passed": True,
        "v13_pretraining_baseline_passed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("run", "reload"), default="run")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    _configure_base()
    if args.mode == "reload":
        if args.checkpoint is None or args.output is None:
            parser.error("reload mode requires --checkpoint and --output")
        result = base._reload_checkpoint(
            args.checkpoint.resolve(), args.output.resolve()
        )
    else:
        result = base.run_update(args.run_dir.resolve())
    print(
        json.dumps(
            {
                "classification": result.get("classification"),
                "all_checks_pass": result["all_checks_pass"],
            }
        )
    )
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
