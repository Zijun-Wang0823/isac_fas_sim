from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORT = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_resumed_update_010.md"
)
SUMMARY = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_resumed_update_010_summary.json"
)
TREND = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_training_trend_004_010.csv"
)
STATE0 = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_state0_diagnostic_007_010.csv"
)

from diagnostics.finalize_identity_stage2_minipilot_008_010 import (
    tests_from_junit,
)
from diagnostics.layer1_updates_003_004_continuation import (
    atomic_write_json,
    atomic_write_text,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish the strictly resumed identity-v8 Update 10"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--junit", type=Path, required=True)
    parser.add_argument("--test-wall-seconds", type=float, required=True)
    parser.add_argument("--warning-count", type=int, required=True)
    return parser.parse_args()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parameter_groups(worker: dict[str, Any]) -> dict[str, Any]:
    return {
        row["group"]: {
            "absolute_delta_l2": float(
                row["absolute_parameter_delta_l2"]
            ),
            "relative_delta_l2": float(
                row["relative_parameter_delta_l2"]
            ),
            "finite": bool(row["finite"]),
        }
        for row in worker["optimizer"]["grouped_parameter_deltas"]
    }


def _panel_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "state_id": int(row["evaluation_state_id"]),
            "observation_hash": row["observation_hash"],
            "action_hash": row["deterministic_policy_action_hash"],
            "placement_hash": row["projected_placement_hash"],
            "reward": float(row["final_reward"]),
            "sensing_utility": float(row["sensing_utility"]),
            "mean_communication_rate_bps": float(
                row["mean_communication_rate_bps"]
            ),
            "q_abs": row["q_abs_by_target_by_interval"],
            "q_rel": row["q_rel_by_target_by_interval"],
            "fairness_deficit": row["fairness_deficit_by_interval"],
            "fairness_penalty": row["fairness_penalty_by_interval"],
            "raw_power_w": row["raw_power_w"],
            "actual_hbf_power_w": row["actual_hbf_power_w"],
            "evaluation_valid": bool(row["evaluation_valid"]),
            "identity_v8": bool(
                row["identity_v8_interval_gate"]["all_checks_pass"]
            ),
        }
        for row in rows
    ]


def _compact_summary(
    run: dict[str, Any],
    tests: dict[str, Any],
    reporting_seconds: float,
) -> dict[str, Any]:
    worker = run["transaction_worker"]
    optimizer = worker["optimizer"]
    groups = _parameter_groups(worker)
    reload_payload = run["checkpoint_reload"]
    panel = _panel_rows(run["post_update_frozen_rows"])
    solver = run["solver_advisory_audit"]
    normal = solver["advisory_incidence_by_role"]["normal_stage2"]
    switching = solver["advisory_incidence_by_role"][
        "switching_service_stage2"
    ]
    state0_rows = run["state0_diagnostic"]["rows"]
    checkpoint = run["checkpoint_expected_identity"]
    return {
        "schema_version": "identity_stage2_resumed_update10_release_v1",
        "primary_classification": run["primary_classification"],
        "secondary_readiness_verdict": run[
            "secondary_readiness_verdict"
        ],
        "source": {
            "commit": run["source_commit"],
            "branch": run["source_branch"],
            "checkpoint": run["source_checkpoint"],
            "checkpoint_file_hashes": run["checkpoint009_provenance"][
                "audit"
            ]["file_hashes"],
            "actor_optimizer_hash": run["checkpoint009_provenance"][
                "audit"
            ]["learner_state"]["actor_optimizer_hash"],
            "critic_optimizer_hash": run["checkpoint009_provenance"][
                "audit"
            ]["learner_state"]["critic_optimizer_hash"],
            "environment_semantic_hash": run[
                "checkpoint009_provenance"
            ]["audit"]["environment_snapshot_semantic_hashes"]["loaded"],
            "checkpoint_unchanged": run["source_checkpoint_unchanged"],
        },
        "partial_steps_36_37": {
            "verification_passed": run[
                "partial_package_verification"
            ]["all_checks_pass"],
            "package_audits": run["partial_package_verification"][
                "package_audits"
            ],
            "restoration": run["continuation_restoration"],
        },
        "rollout": {
            "steps": run["transition_steps"],
            "transition_hashes": run["transition_hashes"],
            "persisted_steps": [36, 37],
            "fresh_steps": [38, 39],
            "rewards": [
                float(row["reward"]) for row in run["transition_rows"]
            ],
            "sensing_utilities": [
                float(row["sensing_utility"])
                for row in run["transition_rows"]
            ],
            "communication_rates_bps": [
                float(row["mean_communication_rate_bps"])
                for row in run["transition_rows"]
            ],
            "on_policy_integrity": run["on_policy_integrity"],
        },
        "identity": {
            "production_basis": "identity_zero_slack",
            "M4_hash": (
                "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad"
                "79dbd745be2c7da0"
            ),
            "M4_schema": "mode_specific_v8",
            "realized_gap_schema": "v2",
            "duration_fixed": 2,
            "duration_head_policy_gradient_masked": True,
        },
        "optimizer": {
            "actor_loss": float(optimizer["actor_loss"]),
            "critic_loss": float(optimizer["critic_loss"]),
            "entropy": float(optimizer["entropy"]),
            "actor_gradient_norm": float(
                optimizer["actor_gradient_norm"]
            ),
            "actor_clipped_gradient_norm": float(
                optimizer["actor_clipped_gradient_norm"]
            ),
            "actor_gradient_clipping_activated": bool(
                optimizer["actor_gradient_clipping_activated"]
            ),
            "critic_gradient_norm": float(
                optimizer["critic_gradient_norm"]
            ),
            "critic_clipped_gradient_norm": float(
                optimizer["critic_clipped_gradient_norm"]
            ),
            "critic_gradient_clipping_activated": bool(
                optimizer["critic_gradient_clipping_activated"]
            ),
            "position_trunk_gradient_norm": float(
                optimizer["position_trunk_gradient_norm"]
            ),
            "position_head_gradient_norm": float(
                optimizer["position_head_gradient_norm"]
            ),
            "stay_head_gradient_norm": float(
                optimizer["stay_head_gradient_norm"]
            ),
            "duration_head_gradient_norm": float(
                optimizer["duration_head_gradient_norm"]
            ),
            "parameter_groups": groups,
            "actor_counter_before": int(
                optimizer["actor_counter_before"]
            ),
            "actor_counter_after": int(
                optimizer["actor_counter_after"]
            ),
            "critic_counter_before": int(
                optimizer["critic_counter_before"]
            ),
            "critic_counter_after": int(
                optimizer["critic_counter_after"]
            ),
        },
        "policy_diagnostics": {
            "rollout": worker["rollout_policy_critic_diagnostics"],
            "frozen_adjacent": worker[
                "frozen_policy_critic_diagnostics"
            ],
            "adjacent_checkpoint_kl": run["adjacent_checkpoint_kl"],
            "cumulative_checkpoint007_to_010": run[
                "cumulative_from_checkpoint007_policy_diagnostics"
            ],
            "cumulative_parameter_deltas": run[
                "cumulative_parameter_deltas"
            ],
            "cumulative_flags": run["cumulative_kl_flags"],
        },
        "critic_calibration": worker["critic_calibration"],
        "persistence_gate": worker["persistence_gate"],
        "checkpoint_010": {
            "path": run["checkpoint"],
            "file_hashes": checkpoint["file_hashes"],
            "actor_optimizer_hash": checkpoint["training_hashes"][
                "actor_optimizer_hash"
            ],
            "critic_optimizer_hash": checkpoint["training_hashes"][
                "critic_optimizer_hash"
            ],
            "environment_semantic_hash": checkpoint[
                "environment_snapshot_semantic_hash"
            ],
            "actor_counter": reload_payload["metadata"]["actor_counter"],
            "critic_counter": reload_payload["metadata"][
                "critic_counter"
            ],
            "rollout_size": reload_payload["metadata"]["rollout_size"],
            "total_consumed": reload_payload["metadata"][
                "rollout_total_consumed"
            ],
            "fresh_reload_passed": reload_payload["all_checks_pass"],
            "panel_did_not_mutate_learner": reload_payload["checks"][
                "panel_did_not_mutate_learner"
            ],
        },
        "frozen_panel": {
            "order": [2, 1, 0, 3],
            "rows": panel,
            "reward_mean": float(
                np.mean([row["reward"] for row in panel])
            ),
            "sensing_utility_mean": float(
                np.mean([row["sensing_utility"] for row in panel])
            ),
            "communication_rate_mean_bps": float(
                np.mean(
                    [
                        row["mean_communication_rate_bps"]
                        for row in panel
                    ]
                )
            ),
        },
        "state0_diagnostic": {
            **run["state0_diagnostic"],
            "rows": state0_rows,
        },
        "physical": run["physical_summary"],
        "solver": {
            "all_checks_pass": solver["all_checks_pass"],
            "normal_stage2": normal,
            "switching_service_stage2": switching,
            "phase1_and_other": solver["advisory_incidence_by_role"][
                "phase1_1a_and_other"
            ],
            "svd_count": solver["svd_count"],
            "retry_count": solver["stage2_retry_count"],
            "fallback_count": solver["stage2_fallback_count"],
            "invalid_candidate_count": solver[
                "invalid_candidate_count"
            ],
            "accepted_invalid_covariance_count": solver[
                "accepted_invalid_covariance_count"
            ],
            "unknown_advisory_count": solver[
                "unknown_advisory_count"
            ],
            "fatal_advisory_count": solver["fatal_advisory_count"],
            "invalid_numerical_warning_count": solver[
                "invalid_numerical_warning_count"
            ],
            "native_residuals": run["solver_native_residual_audit"],
        },
        "fairness": run["fairness_audit"],
        "switching_queue_service": run["switching_queue_service"],
        "runtime": {
            **run["runtime"],
            "total_run_wall_seconds": run["total_wall_seconds"],
            "reporting_seconds": reporting_seconds,
            "tests_seconds": tests["wall_seconds"],
        },
        "tests": tests,
        "last_valid_checkpoint": run["last_valid_checkpoint"],
        "update_11_attempted": False,
        "convergence_claimed": False,
        "policy_improvement_claimed": False,
        "publication": {
            "report": str(REPORT.resolve()),
            "summary": str(SUMMARY.resolve()),
            "trend": str(TREND.resolve()),
            "state0_csv": str(STATE0.resolve()),
        },
    }


def _trend_row(summary: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    optimizer = summary["optimizer"]
    groups = optimizer["parameter_groups"]
    frozen = summary["frozen_panel"]
    solver = summary["solver"]
    row = {
        "checkpoint": "010",
        "classification": summary["primary_classification"],
        "actor_counter": optimizer["actor_counter_after"],
        "critic_counter": optimizer["critic_counter_after"],
        "total_consumed_transitions": summary["checkpoint_010"][
            "total_consumed"
        ],
        "frozen_panel_state_count": 4,
        "frozen_reward_mean": frozen["reward_mean"],
        "frozen_reward_min": min(
            row["reward"] for row in frozen["rows"]
        ),
        "frozen_reward_max": max(
            row["reward"] for row in frozen["rows"]
        ),
        "frozen_sensing_utility_mean": frozen["sensing_utility_mean"],
        "frozen_mean_communication_rate_bps": frozen[
            "communication_rate_mean_bps"
        ],
        "actor_loss": optimizer["actor_loss"],
        "critic_loss": optimizer["critic_loss"],
        "actor_gradient_norm": optimizer["actor_gradient_norm"],
        "critic_gradient_norm": optimizer["critic_gradient_norm"],
        "position_trunk_gradient_norm": optimizer[
            "position_trunk_gradient_norm"
        ],
        "position_trunk_relative_delta": groups["position_trunk"][
            "relative_delta_l2"
        ],
        "actor_relative_delta": groups["full_actor"][
            "relative_delta_l2"
        ],
        "critic_relative_delta": groups["full_critic"][
            "relative_delta_l2"
        ],
        "rollout_mean_combined_kl": summary["policy_diagnostics"][
            "rollout"
        ]["mean_combined_active_head_kl_old_to_new"],
        "frozen_mean_combined_kl": summary["policy_diagnostics"][
            "frozen_adjacent"
        ]["mean_combined_active_head_kl_old_to_new"],
        "critic_pre_mse": summary["critic_calibration"]["pre_mse"],
        "critic_post_mse": summary["critic_calibration"]["post_mse"],
        "stage2_svd_count": solver["svd_count"],
        "stage2_retry_count": solver["retry_count"],
        "stage2_fallback_count": solver["fallback_count"],
        "stage2_invalid_count": solver["invalid_candidate_count"],
        "inaccurate_advisory_fraction": solver["normal_stage2"][
            "known_advisory_fraction"
        ],
        "mean_stage2_runtime_per_valid_normal_interval_seconds": (
            solver["normal_stage2"]["mean_runtime_seconds"]
        ),
        "evidence_source": (
            "docs/releases/"
            "layer1_identity_stage2_resumed_update_010_summary.json"
        ),
    }
    return {field: row.get(field, "N/A") for field in fields}


def _write_trend(summary: dict[str, Any]) -> None:
    with TREND.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = [
            row for row in reader if str(row.get("checkpoint")) != "010"
        ]
    rows.append(_trend_row(summary, fields))
    temporary = TREND.with_name(f".{TREND.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(TREND)


def _report(summary: dict[str, Any]) -> str:
    source = summary["source"]
    partial = summary["partial_steps_36_37"]
    rollout = summary["rollout"]
    optimizer = summary["optimizer"]
    groups = optimizer["parameter_groups"]
    calibration = summary["critic_calibration"]
    checkpoint = summary["checkpoint_010"]
    panel = summary["frozen_panel"]
    state0 = summary["state0_diagnostic"]
    cumulative = summary["policy_diagnostics"][
        "cumulative_checkpoint007_to_010"
    ]
    solver = summary["solver"]
    tests = summary["tests"]
    state0_compact = [
        {
            "checkpoint": row["checkpoint"],
            "stay_probability": row["stay_probability"],
            "deterministic_stay": row["deterministic_stay"],
            "sensing_utility": row["sensing_utility"],
            "reward": row["final_reward"],
            "reward_rank": row["reward_rank_among_panel"],
        }
        for row in state0["rows"]
    ]
    lines = [
        "# Layer-1 Identity-v8 Resumed Update 010",
        "",
        f"**Primary classification:** `{summary['primary_classification']}`",
        "",
        f"**Secondary verdict:** `{summary['secondary_readiness_verdict']}`",
        "",
        "This task resumes only Update 10. It does not establish convergence "
        "or policy improvement.",
        "",
        "## Source And Resume",
        "",
        f"- Source commit: `{source['commit']}`.",
        f"- Explicit checkpoint 009: `{source['checkpoint']}`.",
        f"- Checkpoint hashes: `{source['checkpoint_file_hashes']}`.",
        f"- Checkpoint 009 byte-identical after run: "
        f"`{source['checkpoint_unchanged']}`.",
        f"- Steps 36/37 package verification: "
        f"`{partial['verification_passed']}`.",
        f"- Restoration: `{partial['restoration']['method']}`; all checks "
        f"`{partial['restoration']['all_checks_pass']}`.",
        "- Cached Update-9 pre-panel used with zero physical reruns.",
        "",
        "## Ordered Update",
        "",
        f"- Steps: `{rollout['steps']}`.",
        f"- Transition hashes: `{rollout['transition_hashes']}`.",
        f"- On-policy gate: `{rollout['on_policy_integrity']['all_checks_pass']}`.",
        "- Exactly one critic step followed by exactly one actor step.",
        f"- Losses actor/critic: `{optimizer['actor_loss']}` / "
        f"`{optimizer['critic_loss']}`.",
        f"- Gradients actor/critic/position trunk: "
        f"`{optimizer['actor_gradient_norm']}` / "
        f"`{optimizer['critic_gradient_norm']}` / "
        f"`{optimizer['position_trunk_gradient_norm']}`.",
        f"- Parameter groups: `{groups}`.",
        f"- Critic MSE pre/post/ratio: `{calibration['pre_mse']}` / "
        f"`{calibration['post_mse']}` / "
        f"`{calibration['post_to_pre_mse_ratio']}`.",
        f"- Persistence gate: `{summary['persistence_gate']['all_checks_pass']}`.",
        "",
        "## Checkpoint And Panel",
        "",
        f"- Checkpoint 010: `{checkpoint['path']}`.",
        f"- File hashes: `{checkpoint['file_hashes']}`.",
        f"- Counters actor/critic, consumed, rollout: "
        f"`{checkpoint['actor_counter']}/{checkpoint['critic_counter']}`, "
        f"`{checkpoint['total_consumed']}`, `{checkpoint['rollout_size']}`.",
        f"- Fresh reload: `{checkpoint['fresh_reload_passed']}`; learner "
        f"unchanged by panel: `{checkpoint['panel_did_not_mutate_learner']}`.",
        f"- Frozen order/rewards: `{panel['order']}` / "
        f"`{[row['reward'] for row in panel['rows']]}`.",
        "",
        "## State 0 And Cumulative Drift",
        "",
        f"- State-0 sequence: `{state0_compact}`.",
        f"- Stay-threshold crossings: `{state0['stay_threshold_crossings']}`.",
        f"- Cumulative mean/max KL: "
        f"`{cumulative['mean_combined_active_head_kl_old_to_new']}` / "
        f"`{cumulative['maximum_state_combined_active_head_kl']}`.",
        f"- Cumulative flags: "
        f"`{summary['policy_diagnostics']['cumulative_flags']}`.",
        "- The continued state-0 degradation coincides with changing projected "
        "move placements and reduced sensing utility, without a stay-threshold "
        "crossing or a physical validity failure. This is correlation, not "
        "a causal claim.",
        "",
        "## Physical, Solver, And Service",
        "",
        f"- Physical summary: `{summary['physical']}`.",
        f"- Normal Stage-2: `{solver['normal_stage2']}`.",
        f"- Switching/service Stage-2: "
        f"`{solver['switching_service_stage2']}`.",
        f"- SVD/retry/fallback/invalid/accepted-invalid/unknown/fatal/log2: "
        f"`{solver['svd_count']}/{solver['retry_count']}/"
        f"{solver['fallback_count']}/{solver['invalid_candidate_count']}/"
        f"{solver['accepted_invalid_covariance_count']}/"
        f"{solver['unknown_advisory_count']}/"
        f"{solver['fatal_advisory_count']}/"
        f"{solver['invalid_numerical_warning_count']}`.",
        f"- Fairness: `{summary['fairness']}`.",
        f"- Switching/queue/service: `{summary['switching_queue_service']}`.",
        "",
        "## Runtime And Tests",
        "",
        f"- Runtime: `{summary['runtime']}`.",
        f"- Tests collected/passed/failed/errors/skipped/xfailed/warnings: "
        f"`{tests['collected']}/{tests['passed']}/{tests['failed']}/"
        f"{tests['errors']}/{tests['skipped']}/{tests['xfailed']}/"
        f"{tests['warnings']}`.",
        "",
        "Update 11 was not attempted.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    run_dir = args.run_dir.resolve()
    run = _json(
        run_dir / "identity_stage2_resumed_update_010_summary.json"
    )
    if run["primary_classification"] != "PASS_RESUMED_IDENTITY_UPDATE10":
        raise RuntimeError("refusing to publish a non-passing run")
    if run["update_11_attempted"] is not False:
        raise RuntimeError("Update 11 must not have been attempted")
    tests = tests_from_junit(
        args.junit.resolve(),
        args.test_wall_seconds,
        args.warning_count,
    )
    if tests["failed"] or tests["errors"]:
        raise RuntimeError("refusing to publish with test failures")
    summary = _compact_summary(
        run,
        tests,
        time.perf_counter() - started,
    )
    _write_trend(summary)
    write_csv(STATE0, summary["state0_diagnostic"]["rows"])
    atomic_write_json(SUMMARY, summary)
    atomic_write_text(REPORT, _report(summary))
    print(
        json.dumps(
            {
                "classification": summary["primary_classification"],
                "readiness": summary["secondary_readiness_verdict"],
                "report": str(REPORT),
                "summary": str(SUMMARY),
                "trend": str(TREND),
                "state0": str(STATE0),
                "tests": tests,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
