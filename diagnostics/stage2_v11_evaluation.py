from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from diagnostics import identity_stage2_medium_pilot_011_020 as medium
from diagnostics import policy_projection_diagnostic_007_010 as diagnostic
from diagnostics.identity_stage2_update5 import (
    checkpoint_fingerprint,
    fingerprints_match,
)
from diagnostics.identity_stage2_update6 import prepare_frozen_panel
from diagnostics.stage2_v11_actual_hbf_authority import DEFAULT_RUN_DIR, _write_json
from diagnostics.stage2_v11_migration import (
    MIGRATION_DIR,
    TARGET_HBF_HASH,
    TARGET_HBF_SCHEMA,
    _load_target,
)
from solvers.hbf_communication_preservation import scaled_identity_v11_hbf_config
from solvers.stage2_scaled_identity import (
    V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
    V11_STAGE2_NUMERICAL_CONTRACT_HASH,
)
from train.continuous_stage1_common import (
    migrate_environment_snapshot_hbf_identity,
    semantic_value_sha256,
)


FROZEN_IDS = (2, 1, 0, 3)
HELDOUT_PHYSICAL_IDS = tuple(range(1000, 1008))


def _configure_v11_evaluation() -> None:
    diagnostic.shared.HBF_MODE = scaled_identity_v11_hbf_config()
    diagnostic.EXPECTED_M4_HASH = TARGET_HBF_HASH
    diagnostic.EXPECTED_M4_SCHEMA = TARGET_HBF_SCHEMA


def _bundle(checkpoint: Path, update: int) -> dict[str, Any]:
    (
        config,
        encoder,
        _contract,
        paths,
        policy,
        critic,
        env,
        policy_rng,
        rollout,
        metadata,
        state,
    ) = _load_target(checkpoint)
    return {
        "update": update,
        "checkpoint": checkpoint,
        "config": config,
        "encoder": encoder,
        "paths": paths,
        "policy": policy,
        "critic": critic,
        "env": env,
        "policy_rng": policy_rng,
        "rollout": rollout,
        "metadata": metadata,
        "state": state,
    }


def _policy_row(bundle: dict[str, Any], observation: dict[str, Any]) -> dict[str, Any]:
    snapshot = medium.policy_snapshot(bundle, observation)
    return {
        "checkpoint": int(bundle["update"]),
        "state_id": int(observation["state_id"]),
        "observation_hash": observation["observation_hash"],
        "raw_mean": snapshot["raw_mean"],
        "position_std": snapshot["position_std"],
        "position_log_std": snapshot["position_log_std"],
        "stay_logit": snapshot["stay_logit"],
        "stay_probability": snapshot["stay_probability"],
        "deterministic_stay": snapshot["deterministic_stay"],
        "target_normalized": snapshot["target_normalized"],
        "action_hash": snapshot["action_hash"],
        "placement_hash": snapshot["placement_hash"],
    }


def _v11_physical_checks(row: dict[str, Any]) -> dict[str, bool]:
    intervals = row["interval_safety"]
    return {
        "exactly_two_data_intervals": len(intervals) == 2,
        "v11_schema_every_interval": all(
            item.get("stage2_numerical_schema")
            == V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA
            for item in intervals
        ),
        "v11_contract_every_interval": all(
            item.get("stage2_numerical_contract_hash")
            == V11_STAGE2_NUMERICAL_CONTRACT_HASH
            for item in intervals
        ),
        "one_stage2_solve_every_interval": all(
            int(item.get("stage2_solver_invocations", -1)) == 1
            for item in intervals
        ),
        "zero_retry": all(
            int(item.get("stage2_retry_count", -1)) == 0 for item in intervals
        ),
        "zero_fallback": all(
            int(item.get("stage2_fallback_count", -1)) == 0
            and item.get("stage2_fallback_used") is False
            for item in intervals
        ),
        "zero_scs": all(
            int(item.get("stage2_scs_call_count", -1)) == 0
            for item in intervals
        ),
        "realization_valid": all(
            item.get("all_realized_covariances_finite") is True
            and item.get("all_realized_covariances_hermitian") is True
            and item.get("all_realized_covariances_psd") is True
            for item in intervals
        ),
        "actual_hbf_authority": all(
            item.get("v11_solver_contract_valid") is True
            and item.get("actual_hbf_sensing_quality_valid") is True
            and item.get("actual_hbf_authoritative_acceptance_valid") is True
            and item.get("actual_rate_domain_valid") is True
            and item.get("actual_hbf_q_metrics_finite") is True
            and item.get("covariance_reconstruction_valid") is True
            and np.all(
                np.isfinite(
                    np.asarray(item.get("actual_user_rates_bps"), dtype=float)
                )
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
    before = checkpoint_fingerprint(checkpoint)
    bundle = _bundle(checkpoint, update)

    # Reconstruct the immutable held-out panel under its original v8 identity,
    # then translate only the HBF identity fields in each snapshot.
    manifest, heldout_records, observations = medium.restore_heldout_states(
        bundle["config"], bundle["encoder"]
    )
    _configure_v11_evaluation()
    for record in heldout_records.values():
        migrated, migration = migrate_environment_snapshot_hbf_identity(
            record["snapshot"], bundle["env"], bundle["config"]
        )
        record["snapshot"] = migrated
        record["snapshot_migration"] = migration

    frozen, frozen_manifest = prepare_frozen_panel(
        bundle["config"], bundle["env"]
    )
    policy_rows = [_policy_row(bundle, observation) for observation in observations]
    if len(policy_rows) != 32:
        raise RuntimeError("fixed policy panel is not exactly 32 states")
    _write_json(run_dir / f"{label}_policy32.json", policy_rows)

    requests = [
        *(('frozen', state_id, frozen[state_id]) for state_id in FROZEN_IDS),
        *(('heldout', state_id, heldout_records[state_id]) for state_id in HELDOUT_PHYSICAL_IDS),
    ]
    progress_path = run_dir / f"{label}_physical_progress.json"
    physical_rows = (
        json.loads(progress_path.read_text(encoding="utf-8"))
        if progress_path.is_file()
        else []
    )
    completed = {
        (str(row["panel"]), int(row["state_id"])) for row in physical_rows
    }
    for panel, state_id, record in requests:
        if (panel, state_id) in completed:
            continue
        row = diagnostic._physical_row(
            bundle,
            record,
            state_id=state_id,
            stage_name=f"{label}_{panel}",
            source_tree_hash="v11_actual_hbf_authority",
        )
        row["panel"] = panel
        row["v11_checks"] = _v11_physical_checks(row)
        row["v11_all_checks_pass"] = all(row["v11_checks"].values())
        physical_rows.append(row)
        _write_json(progress_path, physical_rows)
        print(
            json.dumps(
                {
                    "label": label,
                    "panel": panel,
                    "state_id": state_id,
                    "completed": len(physical_rows),
                    "passed": row["v11_all_checks_pass"],
                }
            ),
            flush=True,
        )
        if not row["v11_all_checks_pass"]:
            raise RuntimeError(f"v11 physical evaluation failed: {panel} {state_id}")

    after = checkpoint_fingerprint(checkpoint)
    summary = {
        "schema_version": "stage2_v11_checkpoint_evaluation_v1",
        "label": label,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_file_hashes": medium.engine.checkpoint_file_hashes(bundle["paths"]),
        "checkpoint_before": before,
        "checkpoint_after": after,
        "checkpoint_unchanged": fingerprints_match(before, after),
        "heldout_manifest_hash": manifest["manifest_hash"],
        "frozen_manifest": frozen_manifest,
        "policy32": policy_rows,
        "physical_rows": physical_rows,
        "frozen_rows": [row for row in physical_rows if row["panel"] == "frozen"],
        "heldout8_rows": [row for row in physical_rows if row["panel"] == "heldout"],
        "policy32_count": len(policy_rows),
        "frozen_count": sum(row["panel"] == "frozen" for row in physical_rows),
        "heldout8_count": sum(row["panel"] == "heldout" for row in physical_rows),
        "all_checks_pass": bool(
            len(policy_rows) == 32
            and len(physical_rows) == 12
            and all(row["v11_all_checks_pass"] for row in physical_rows)
            and fingerprints_match(before, after)
        ),
    }
    summary["evaluation_hash"] = semantic_value_sha256(
        {
            "checkpoint": summary["checkpoint_file_hashes"],
            "policy32": policy_rows,
            "physical": physical_rows,
        }
    )
    _write_json(run_dir / f"{label}_evaluation_summary.json", summary)
    return summary


def _active_head_kl(old: dict[str, Any], new: dict[str, Any]) -> dict[str, float]:
    old_mean = np.asarray(old["raw_mean"], dtype=float)
    new_mean = np.asarray(new["raw_mean"], dtype=float)
    old_std = np.broadcast_to(
        np.asarray(old["position_std"], dtype=float), old_mean.shape
    )
    new_std = np.broadcast_to(
        np.asarray(new["position_std"], dtype=float), new_mean.shape
    )
    position = float(
        np.sum(
            np.log(new_std / old_std)
            + (old_std**2 + (old_mean - new_mean) ** 2)
            / (2.0 * new_std**2)
            - 0.5
        )
    )
    p = float(np.clip(old["stay_probability"], 1.0e-15, 1.0 - 1.0e-15))
    q = float(np.clip(new["stay_probability"], 1.0e-15, 1.0 - 1.0e-15))
    stay = float(
        p * np.log(p / q)
        + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))
    )
    return {
        "position_head_kl": position,
        "stay_head_kl": stay,
        "combined_active_head_kl": position + stay,
    }


def compare_evaluations(
    baseline: dict[str, Any], current: dict[str, Any], *, run_dir: Path
) -> dict[str, Any]:
    old_policy = {
        int(row["state_id"]): row for row in baseline["policy32"]
    }
    new_policy = {
        int(row["state_id"]): row for row in current["policy32"]
    }
    if old_policy.keys() != new_policy.keys() or len(old_policy) != 32:
        raise RuntimeError("paired policy panel mismatch")
    policy_rows = []
    for state_id in sorted(old_policy):
        policy_rows.append(
            {
                "state_id": state_id,
                "observation_hash": old_policy[state_id]["observation_hash"],
                **_active_head_kl(old_policy[state_id], new_policy[state_id]),
            }
        )
    old_physical = {
        int(row["state_id"]): row for row in baseline["heldout8_rows"]
    }
    new_physical = {
        int(row["state_id"]): row for row in current["heldout8_rows"]
    }
    if old_physical.keys() != new_physical.keys() or len(old_physical) != 8:
        raise RuntimeError("paired physical panel mismatch")
    reward_rows = []
    for state_id in sorted(old_physical):
        before = float(old_physical[state_id]["reward"])
        after = float(new_physical[state_id]["reward"])
        reward_rows.append(
            {
                "state_id": state_id,
                "checkpoint011_v11_actual_hbf_reward": before,
                "checkpoint012_actual_hbf_reward": after,
                "actual_hbf_reward_delta": after - before,
                "checkpoint011_action_hash": old_physical[state_id][
                    "action_hash"
                ],
                "checkpoint012_action_hash": new_physical[state_id][
                    "action_hash"
                ],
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
        ) >= -0.03,
        "all_final_actual_hbf_cases_valid": all(
            row["v11_all_checks_pass"] is True for row in all_physical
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
        "zero_svd_retry_fallback": all(
            int(row["svd_count"]) == 0
            and int(row["retry_count"]) == 0
            and int(row["fallback_count"]) == 0
            for row in all_physical
        ),
        "zero_scs": all(
            all(
                int(interval.get("stage2_scs_call_count", -1)) == 0
                for interval in row["interval_safety"]
            )
            for row in all_physical
        ),
        "all_rewards_finite": all(
            np.isfinite(float(row["reward"])) for row in all_physical
        ),
        "both_checkpoints_unchanged": (
            baseline["checkpoint_unchanged"] is True
            and current["checkpoint_unchanged"] is True
        ),
    }
    comparison = {
        "schema_version": "stage2_v11_checkpoint012_paired_evaluation_v1",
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
    _write_json(run_dir / "checkpoint012_paired_comparison.json", comparison)
    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=MIGRATION_DIR)
    parser.add_argument("--update", type=int, default=11)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--label", default="pretraining_v11")
    parser.add_argument("--baseline-summary", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate_checkpoint(
        args.checkpoint.resolve(),
        update=args.update,
        run_dir=args.run_dir.resolve(),
        label=args.label,
    )
    comparison = None
    if args.baseline_summary is not None:
        baseline = json.loads(
            args.baseline_summary.resolve().read_text(encoding="utf-8")
        )
        comparison = compare_evaluations(
            baseline, summary, run_dir=args.run_dir.resolve()
        )
    passed = bool(
        summary["all_checks_pass"]
        and (comparison is None or comparison["all_checks_pass"])
    )
    print(json.dumps({"evaluation_passed": passed}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
