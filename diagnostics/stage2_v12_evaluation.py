from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from diagnostics import policy_projection_diagnostic_007_010 as diagnostic
from diagnostics import stage2_v11_evaluation as v11
from diagnostics.stage2_v12_migration import MIGRATION_DIR, RUN_DIR, _load_target
from solvers.hbf_communication_preservation import (
    scaled_identity_v12_hbf_config,
)
from solvers.stage2_scaled_identity import (
    V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    V12_STAGE2_NUMERICAL_CONTRACT_HASH,
)
from train.continuous_stage1_common import semantic_value_sha256


def _target_runtime() -> dict[str, Any]:
    return _load_target(MIGRATION_DIR)[6]._hbf_runtime_metadata()


def _configure_v12_evaluation() -> None:
    runtime = _target_runtime()
    diagnostic.shared.HBF_MODE = scaled_identity_v12_hbf_config()
    diagnostic.EXPECTED_M4_HASH = runtime["effective_hbf_algorithm_hash"]
    diagnostic.EXPECTED_M4_SCHEMA = runtime["hbf_algorithm_hash_schema"]


def _v12_physical_checks(row: dict[str, Any]) -> dict[str, bool]:
    intervals = list(row["interval_safety"])
    fallback_counts = [
        int(item.get("stage2_fallback_solver_invocation_count", -1))
        for item in intervals
    ]
    return {
        "exactly_two_data_intervals": len(intervals) == 2,
        "v12_schema_every_interval": bool(intervals)
        and all(
            item.get("stage2_numerical_schema")
            == V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA
            for item in intervals
        ),
        "v12_contract_every_interval": bool(intervals)
        and all(
            item.get("stage2_numerical_contract_hash")
            == V12_STAGE2_NUMERICAL_CONTRACT_HASH
            for item in intervals
        ),
        "one_d2_every_interval": bool(intervals)
        and all(
            int(item.get("stage2_primary_solver_invocation_count", -1)) == 1
            for item in intervals
        ),
        "d1_at_most_once": bool(intervals)
        and all(count in {0, 1} for count in fallback_counts),
        "only_approved_d1": bool(intervals)
        and all(
            count == 0
            or item.get("stage2_fallback_reason")
            == "APPROVED_PRE_CANDIDATE_SVD_PANIC"
            for count, item in zip(fallback_counts, intervals)
        ),
        "candidate_source_consistent": bool(intervals)
        and all(
            item.get("stage2_candidate_source") == ("D1" if count else "D2")
            for count, item in zip(fallback_counts, intervals)
        ),
        "clarabel_limit": bool(intervals)
        and all(
            int(item.get("stage2_total_clarabel_invocation_count", -1))
            == 1 + count
            <= 2
            for count, item in zip(fallback_counts, intervals)
        ),
        "zero_scs": bool(intervals)
        and all(
            int(item.get("stage2_total_scs_invocation_count", -1)) == 0
            for item in intervals
        ),
        "no_reward_selection": bool(intervals)
        and all(
            item.get("stage2_reward_based_candidate_selection") is False
            for item in intervals
        ),
        "realization_valid": bool(intervals)
        and all(
            item.get("all_realized_covariances_finite") is True
            and item.get("all_realized_covariances_hermitian") is True
            and item.get("all_realized_covariances_psd") is True
            for item in intervals
        ),
        "actual_hbf_authority": bool(intervals)
        and all(
            item.get("v11_solver_contract_valid") is True
            and item.get("actual_hbf_sensing_quality_valid") is True
            and item.get("actual_hbf_authoritative_acceptance_valid") is True
            and item.get("actual_rate_domain_valid") is True
            and item.get("actual_hbf_q_metrics_finite") is True
            and item.get("covariance_reconstruction_valid") is True
            and np.all(
                np.isfinite(np.asarray(item.get("actual_user_rates_bps"), dtype=float))
            )
            and item.get("physical_power_budget_valid") is True
            and item.get("factorization_valid") is True
            for item in intervals
        ),
        "reward_finite": np.isfinite(float(row["reward"])),
        "queue_finite": bool(
            np.all(np.isfinite(np.asarray(row["final_queue_bits"], dtype=float)))
        ),
        "zero_dropped_bits": bool(
            np.all(np.asarray(row["queue_drops_bits"], dtype=float) == 0.0)
        ),
        "no_queue_overflow": bool(
            np.all(
                np.asarray(row["final_queue_bits"], dtype=float)
                <= float(row["queue_capacity_bits_per_user"])
            )
        ),
        "switching_finite": bool(
            np.isfinite(float(row["switching_time_seconds"]))
            and np.isfinite(float(row["switching_energy_joules"]))
        ),
    }


def evaluate_checkpoint(
    checkpoint: Path,
    *,
    update: int,
    run_dir: Path,
    label: str,
) -> dict[str, Any]:
    v11._load_target = _load_target
    v11._configure_v11_evaluation = _configure_v12_evaluation
    v11._v11_physical_checks = _v12_physical_checks
    summary = v11.evaluate_checkpoint(
        checkpoint,
        update=update,
        run_dir=run_dir,
        label=label,
    )
    for row in summary["physical_rows"]:
        row["v12_checks"] = row.pop("v11_checks")
        row["v12_all_checks_pass"] = row.pop("v11_all_checks_pass")
    summary["schema_version"] = "stage2_v12_checkpoint_evaluation_v1"
    summary["all_checks_pass"] = bool(
        summary["checkpoint_unchanged"]
        and summary["policy32_count"] == 32
        and summary["frozen_count"] == 4
        and summary["heldout8_count"] == 8
        and all(row["v12_all_checks_pass"] for row in summary["physical_rows"])
    )
    summary["evaluation_hash"] = semantic_value_sha256(
        {
            "checkpoint": summary["checkpoint_file_hashes"],
            "policy32": summary["policy32"],
            "physical": summary["physical_rows"],
        }
    )
    output = run_dir / f"{label}_evaluation_summary.json"
    output.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def compare_evaluations(
    baseline: dict[str, Any], current: dict[str, Any], *, run_dir: Path
) -> dict[str, Any]:
    old_policy = {int(row["state_id"]): row for row in baseline["policy32"]}
    new_policy = {int(row["state_id"]): row for row in current["policy32"]}
    policy_rows = []
    for state_id in sorted(old_policy):
        old_row = _decode_policy_arrays(old_policy[state_id])
        new_row = _decode_policy_arrays(new_policy[state_id])
        policy_rows.append(
            {
                "state_id": state_id,
                "observation_hash": old_policy[state_id]["observation_hash"],
                **v11._active_head_kl(old_row, new_row),
            }
        )
    old_physical = {
        int(row["state_id"]): row for row in baseline["heldout8_rows"]
    }
    new_physical = {
        int(row["state_id"]): row for row in current["heldout8_rows"]
    }
    reward_rows = []
    for state_id in sorted(old_physical):
        before = float(old_physical[state_id]["reward"])
        after = float(new_physical[state_id]["reward"])
        reward_rows.append(
            {
                "state_id": state_id,
                "checkpoint011_v12_actual_hbf_reward": before,
                "checkpoint012_actual_hbf_reward": after,
                "actual_hbf_reward_delta": after - before,
                "checkpoint011_action_hash": old_physical[state_id]["action_hash"],
                "checkpoint012_action_hash": new_physical[state_id]["action_hash"],
            }
        )
    kl = np.asarray(
        [row["combined_active_head_kl"] for row in policy_rows], dtype=float
    )
    deltas = np.asarray(
        [row["actual_hbf_reward_delta"] for row in reward_rows], dtype=float
    )
    all_physical = list(current["physical_rows"])
    checks = {
        "policy_panel_exact_32": len(policy_rows) == 32,
        "endpoint_mean_kl_le_0p02": float(np.mean(kl)) <= 0.02,
        "endpoint_max_kl_le_0p18": float(np.max(kl)) <= 0.18,
        "heldout_panel_exact_8": len(reward_rows) == 8,
        "reward_delta_mean_ge_minus_0p01": float(np.mean(deltas)) >= -0.01,
        "reward_delta_min_ge_minus_0p05": float(np.min(deltas)) >= -0.05,
        "reward_delta_linear_p10_ge_minus_0p03": float(
            np.quantile(deltas, 0.10, method="linear")
        )
        >= -0.03,
        "all_final_actual_hbf_cases_valid": all(
            row["v12_all_checks_pass"] is True for row in all_physical
        ),
        "zero_dropped_bits": all(
            np.all(np.asarray(row["queue_drops_bits"], dtype=float) == 0.0)
            for row in all_physical
        ),
        "no_queue_overflow": all(
            np.all(
                np.asarray(row["final_queue_bits"], dtype=float)
                <= float(row["queue_capacity_bits_per_user"])
            )
            for row in all_physical
        ),
        "zero_unapproved_fallback": all(
            all(
                int(item.get("stage2_fallback_solver_invocation_count", -1)) == 0
                or item.get("stage2_fallback_reason")
                == "APPROVED_PRE_CANDIDATE_SVD_PANIC"
                for item in row["interval_safety"]
            )
            for row in all_physical
        ),
        "zero_scs": all(
            all(
                int(item.get("stage2_total_scs_invocation_count", -1)) == 0
                for item in row["interval_safety"]
            )
            for row in all_physical
        ),
        "all_rewards_finite": all(
            np.isfinite(float(row["reward"])) for row in all_physical
        ),
        "both_checkpoints_unchanged": baseline["checkpoint_unchanged"] is True
        and current["checkpoint_unchanged"] is True,
    }
    comparison = {
        "schema_version": "stage2_v12_checkpoint012_paired_evaluation_v1",
        "baseline_checkpoint": baseline["checkpoint"],
        "current_checkpoint": current["checkpoint"],
        "policy_rows": policy_rows,
        "reward_rows": reward_rows,
        "endpoint_mean_kl": float(np.mean(kl)),
        "endpoint_max_kl": float(np.max(kl)),
        "actual_hbf_reward_delta_mean": float(np.mean(deltas)),
        "actual_hbf_reward_delta_min": float(np.min(deltas)),
        "actual_hbf_reward_delta_linear_p10": float(
            np.quantile(deltas, 0.10, method="linear")
        ),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    comparison["comparison_hash"] = semantic_value_sha256(comparison)
    (run_dir / "checkpoint012_paired_comparison.json").write_text(
        json.dumps(comparison, indent=2, default=str), encoding="utf-8"
    )
    return comparison


def _decode_policy_arrays(row: dict[str, Any]) -> dict[str, Any]:
    decoded = dict(row)
    for key in ("raw_mean", "position_std"):
        value = decoded[key]
        if isinstance(value, str):
            decoded[key] = np.fromstring(
                value.replace("[", " ").replace("]", " "), sep=" "
            )
    mean = np.asarray(decoded["raw_mean"], dtype=float)
    std = np.asarray(decoded["position_std"], dtype=float)
    if mean.ndim == 1 and std.size and mean.size % std.size == 0:
        decoded["raw_mean"] = mean.reshape(-1, std.size)
    return decoded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=MIGRATION_DIR)
    parser.add_argument("--update", type=int, default=11)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--label", default="pretraining_v12")
    parser.add_argument("--baseline-summary", type=Path)
    parser.add_argument("--current-summary", type=Path)
    args = parser.parse_args()
    summary = (
        json.loads(args.current_summary.resolve().read_text(encoding="utf-8"))
        if args.current_summary is not None
        else evaluate_checkpoint(
            args.checkpoint.resolve(),
            update=args.update,
            run_dir=args.run_dir.resolve(),
            label=args.label,
        )
    )
    comparison = None
    if args.baseline_summary is not None:
        baseline = json.loads(
            args.baseline_summary.resolve().read_text(encoding="utf-8")
        )
        comparison = compare_evaluations(
            baseline, summary, run_dir=args.run_dir.resolve()
        )
    passed = summary["all_checks_pass"] and (
        comparison is None or comparison["all_checks_pass"]
    )
    print(json.dumps({"evaluation_passed": passed}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
