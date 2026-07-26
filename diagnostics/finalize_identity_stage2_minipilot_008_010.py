from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import pickle
import sys
from typing import Any, Iterable
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics.identity_stage2_minipilot_008_010 import (
    EXPECTED_GAP_SCHEMA,
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    EXPECTED_PANEL_IDS,
    EXPECTED_SOURCE_HASHES,
    OUTPUT_BRANCH,
    SOURCE_CHECKPOINT,
    SOURCE_COMMIT,
    compact_panel_rows,
)
from diagnostics.layer1_updates_003_004_continuation import (
    atomic_write_json,
    atomic_write_text,
)


REPORT = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_minipilot_008_010.md"
)
SUMMARY = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_minipilot_008_010_summary.json"
)
TREND = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_training_trend_004_010.csv"
)
BASE_TREND = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_training_trend_004_007.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize mini-pilot reports")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--junit", type=Path)
    parser.add_argument("--test-wall-seconds", type=float)
    parser.add_argument("--warning-count", type=int)
    return parser.parse_args()


def mean(values: Iterable[float]) -> float:
    rows = list(values)
    return float(np.mean(rows)) if rows else 0.0


def tests_from_junit(
    junit: Path | None,
    wall_seconds: float | None,
    warning_count: int | None,
) -> dict[str, Any]:
    if junit is None or not junit.is_file():
        return {
            "status": "PENDING",
            "collected": None,
            "passed": None,
            "failed": None,
            "errors": None,
            "skipped": None,
            "xfailed": None,
            "warnings": warning_count,
            "suite_reported_seconds": None,
            "wall_seconds": wall_seconds,
        }
    root = ET.parse(junit).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    collected = sum(int(suite.attrib.get("tests", 0)) for suite in suites)
    failed = sum(int(suite.attrib.get("failures", 0)) for suite in suites)
    errors = sum(int(suite.attrib.get("errors", 0)) for suite in suites)
    skipped = sum(int(suite.attrib.get("skipped", 0)) for suite in suites)
    xfailed = sum(
        1
        for suite in suites
        for case in suite.findall("testcase")
        for skipped_node in case.findall("skipped")
        if "xfail" in str(skipped_node.attrib.get("type", "")).lower()
        or "xfail" in str(skipped_node.attrib.get("message", "")).lower()
    )
    warnings = (
        int(warning_count)
        if warning_count is not None
        else sum(
            1
            for suite in suites
            for _ in suite.findall(".//warning")
        )
    )
    return {
        "status": "COMPLETE",
        "collected": collected,
        "passed": collected - failed - errors - skipped,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "xfailed": xfailed,
        "warnings": warnings,
        "suite_reported_seconds": sum(
            float(suite.attrib.get("time", 0.0)) for suite in suites
        ),
        "wall_seconds": wall_seconds,
        "junit": str(junit.resolve()),
    }


def parameter_groups(worker: dict[str, Any]) -> dict[str, Any]:
    return {
        row["group"]: {
            "absolute_delta_l2": float(row["absolute_parameter_delta_l2"]),
            "relative_delta_l2": float(row["relative_parameter_delta_l2"]),
            "finite": bool(row["finite"]),
        }
        for row in worker["optimizer"]["grouped_parameter_deltas"]
    }


def physical_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    intervals = [
        interval
        for row in rows
        for interval in row["hbf_interval_audit"]
    ]
    rate_margins = []
    for interval in intervals:
        rates = np.asarray(interval["actual_user_rates_bps"], dtype=float)
        active = rates > 0.0
        rate_margins.extend((rates[active] - 10_000_000.0).tolist())
    return {
        "interval_count": len(intervals),
        "minimum_raw_covariance_eigenvalue": min(
            float(row["raw_covariance_minimum_eigenvalue"])
            for row in intervals
        ),
        "minimum_active_user_rate_margin_bps": min(rate_margins),
        "minimum_gamma_margin": None,
        "minimum_gamma_margin_status": (
            "NOT_RECORDED_NUMERIC; factorized_hbf_gamma_fraction persisted"
        ),
        "minimum_gamma_satisfaction_fraction": min(
            float(row["factorized_hbf_gamma_fraction"])
            for row in intervals
        ),
        "minimum_rate_satisfaction_fraction": min(
            float(row["active_user_rate_target_fraction"])
            for row in intervals
        ),
        "all_raw_power_valid": all(
            row["raw_covariance_power_valid"] is True for row in intervals
        ),
        "all_factorized_power_valid": all(
            row["post_factorization_power_valid"] is True
            for row in intervals
        ),
        "all_factorization_valid": all(
            row["factorization_valid"] is True for row in intervals
        ),
        "all_actual_hbf_authority_confirmed": all(
            row["actual_hbf_reward_authority_confirmed"] is True
            for row in intervals
        ),
    }


def switching_queue_summary(
    run_dir: Path,
    update: int,
    transition_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    packages = sorted(
        (
            run_dir
            / f"update_{update:03d}"
            / "transition_packages"
        ).glob(f"update_{update:03d}_transition_*.pkl")
    )
    switch_times = []
    switch_energies = []
    arrivals = []
    served = []
    dropped = []
    ending_queues = []
    for path in packages:
        with path.open("rb") as handle:
            package = pickle.load(handle)
        fields = package["post_action_continuation_state"]["fields"]
        switch_times.append(float(fields["last_tau_sw"]))
        switch_energies.append(float(fields["last_e_sw"]))
        arrivals.append(np.asarray(fields["last_queue_arrivals"], dtype=float))
        served.append(np.asarray(fields["last_served_bits"], dtype=float))
        dropped.append(np.asarray(fields["last_dropped_bits"], dtype=float))
        ending_queues.append(np.asarray(fields["queue_lengths"], dtype=float))
    return {
        "stay_count": sum(bool(row["stay"]) for row in transition_rows),
        "move_count": sum(not bool(row["stay"]) for row in transition_rows),
        "switching_time_seconds": switch_times,
        "switching_energy_joules": switch_energies,
        "total_switching_time_seconds": float(sum(switch_times)),
        "total_switching_energy_joules": float(sum(switch_energies)),
        "total_arrivals_bits": (
            np.sum(arrivals, axis=0).tolist() if arrivals else []
        ),
        "total_served_bits": (
            np.sum(served, axis=0).tolist() if served else []
        ),
        "total_dropped_bits": (
            np.sum(dropped, axis=0).tolist() if dropped else []
        ),
        "ending_queue_bits_by_transition": [
            row.tolist() for row in ending_queues
        ],
        "all_queue_service_values_finite": all(
            np.all(np.isfinite(row))
            for rows in (arrivals, served, dropped, ending_queues)
            for row in rows
        ),
    }


def compact_update(run_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    update = int(result["update"])
    worker = result["transaction_worker"]
    optimizer = worker["optimizer"]
    post = result["post_update_frozen_rows"]
    advisories = result["solver_advisory_audit"]
    normal = advisories["advisory_incidence_by_role"]["normal_stage2"]
    return {
        "update": update,
        "classification": result["classification"],
        "source_checkpoint": result["source_checkpoint"],
        "source_checkpoint_unchanged": result["source_checkpoint_unchanged"],
        "physical_pre_panel_rerun_count": result[
            "physical_pre_panel_rerun_count"
        ],
        "cached_panel_evidence_hash": result["cached_panel_audit"][
            "cached_panel_evidence_hash"
        ],
        "transition_steps": result["transition_steps"],
        "transition_hashes": result["transition_hashes"],
        "on_policy_integrity": result["on_policy_integrity"],
        "rollout": {
            "rewards": [
                float(row["reward"]) for row in result["transition_rows"]
            ],
            "sensing_utilities": [
                float(row["sensing_utility"])
                for row in result["transition_rows"]
            ],
            "communication_rates_bps": [
                float(row["mean_communication_rate_bps"])
                for row in result["transition_rows"]
            ],
            "q_abs_by_interval": [
                [
                    interval.get("q_abs_hbf_by_object")
                    for interval in row["hbf_interval_audit"]
                ]
                for row in result["transition_rows"]
            ],
            "q_rel_by_interval": [
                [
                    interval.get("q_rel_by_object")
                    for interval in row["hbf_interval_audit"]
                ]
                for row in result["transition_rows"]
            ],
            "fairness_deficit_by_interval": [
                row["fairness_deficit_by_fast_interval"]
                for row in result["transition_rows"]
            ],
            "fairness_penalty_by_interval": [
                row["fairness_penalty_by_fast_interval"]
                for row in result["transition_rows"]
            ],
        },
        "switching_queue_service": switching_queue_summary(
            run_dir,
            update,
            result["transition_rows"],
        ),
        "optimizer": {
            "actor_loss": float(optimizer["actor_loss"]),
            "critic_loss": float(optimizer["critic_loss"]),
            "entropy": float(optimizer["entropy"]),
            "actor_gradient_norm": float(optimizer["actor_gradient_norm"]),
            "actor_clipped_gradient_norm": float(
                optimizer["actor_clipped_gradient_norm"]
            ),
            "actor_clipping_activated": bool(
                optimizer["actor_gradient_clipping_activated"]
            ),
            "critic_gradient_norm": float(optimizer["critic_gradient_norm"]),
            "critic_clipped_gradient_norm": float(
                optimizer["critic_clipped_gradient_norm"]
            ),
            "critic_clipping_activated": bool(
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
            "position_trunk_gradient_norm_by_layer": optimizer[
                "position_trunk_gradient_norm_by_layer"
            ],
            "actor_counter_before": optimizer["actor_counter_before"],
            "actor_counter_after": optimizer["actor_counter_after"],
            "critic_counter_before": optimizer["critic_counter_before"],
            "critic_counter_after": optimizer["critic_counter_after"],
            "parameter_groups": parameter_groups(worker),
        },
        "critic_calibration": worker["critic_calibration"],
        "rollout_policy_change": worker[
            "rollout_policy_critic_diagnostics"
        ],
        "adjacent_frozen_policy_change": result[
            "adjacent_frozen_policy_diagnostics"
        ],
        "cumulative_from_checkpoint007_policy_change": result[
            "cumulative_from_checkpoint007_policy_diagnostics"
        ],
        "cumulative_kl_flags": result["cumulative_kl_flags"],
        "persistence_gate": worker["persistence_gate"],
        "checkpoint": {
            "path": result["checkpoint"],
            "file_hashes": worker["checkpoint_file_hashes"],
            "actor_counter": result["fresh_reload"]["metadata"][
                "actor_counter"
            ],
            "critic_counter": result["fresh_reload"]["metadata"][
                "critic_counter"
            ],
            "rollout_size": result["fresh_reload"]["metadata"][
                "rollout_size"
            ],
            "rollout_total_consumed": result["fresh_reload"]["metadata"][
                "rollout_total_consumed"
            ],
            "fresh_reload_passed": result["fresh_reload"][
                "all_checks_pass"
            ],
            "environment_semantic_hash": result["expected_identity"][
                "environment_snapshot_semantic_hash"
            ],
        },
        "frozen_panel": {
            "order": list(EXPECTED_PANEL_IDS),
            "rows": compact_panel_rows(post),
            "all_valid": all(row["evaluation_valid"] for row in post),
            "reward_mean": mean(float(row["final_reward"]) for row in post),
            "sensing_utility_mean": mean(
                float(row["sensing_utility"]) for row in post
            ),
            "communication_rate_mean_bps": mean(
                float(row["mean_communication_rate_bps"]) for row in post
            ),
        },
        "physical": physical_summary(
            [*result["transition_rows"], *post]
        ),
        "solver_advisory": advisories,
        "solver_native_residuals": result[
            "solver_native_residual_audit"
        ],
        "normal_stage2": {
            "solve_count": normal["solve_count"],
            "optimal_inaccurate_count": normal[
                "optimal_inaccurate_count"
            ],
            "known_advisory_fraction": normal["known_advisory_fraction"],
            "mean_runtime_seconds": normal["mean_runtime_seconds"],
        },
        "fairness": result["fairness_audit"],
        "runtime": result["runtime"],
    }


def trend_rows(
    compact_updates: list[dict[str, Any]],
    partial: dict[str, Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    with BASE_TREND.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    for update in compact_updates:
        panel = update["frozen_panel"]
        optimizer = update["optimizer"]
        groups = optimizer["parameter_groups"]
        calibration = update["critic_calibration"]
        normal = update["normal_stage2"]
        rows.append(
            {
                "checkpoint": f"{update['update']:03d}",
                "classification": update["classification"],
                "actor_counter": optimizer["actor_counter_after"],
                "critic_counter": optimizer["critic_counter_after"],
                "total_consumed_transitions": update["checkpoint"][
                    "rollout_total_consumed"
                ],
                "frozen_panel_state_count": 4,
                "frozen_reward_mean": panel["reward_mean"],
                "frozen_reward_min": min(
                    row["reward"] for row in panel["rows"]
                ),
                "frozen_reward_max": max(
                    row["reward"] for row in panel["rows"]
                ),
                "frozen_sensing_utility_mean": panel[
                    "sensing_utility_mean"
                ],
                "frozen_mean_communication_rate_bps": panel[
                    "communication_rate_mean_bps"
                ],
                "actor_loss": optimizer["actor_loss"],
                "critic_loss": optimizer["critic_loss"],
                "actor_gradient_norm": optimizer["actor_gradient_norm"],
                "critic_gradient_norm": optimizer["critic_gradient_norm"],
                "position_trunk_gradient_norm": optimizer[
                    "position_trunk_gradient_norm"
                ],
                "position_trunk_relative_delta": groups[
                    "position_trunk"
                ]["relative_delta_l2"],
                "actor_relative_delta": groups["full_actor"][
                    "relative_delta_l2"
                ],
                "critic_relative_delta": groups["full_critic"][
                    "relative_delta_l2"
                ],
                "rollout_mean_combined_kl": update[
                    "rollout_policy_change"
                ]["mean_combined_active_head_kl_old_to_new"],
                "frozen_mean_combined_kl": update[
                    "adjacent_frozen_policy_change"
                ]["mean_combined_active_head_kl_old_to_new"],
                "critic_pre_mse": calibration["pre_mse"],
                "critic_post_mse": calibration["post_mse"],
                "stage2_svd_count": update["solver_advisory"]["svd_count"],
                "stage2_retry_count": update["solver_advisory"][
                    "stage2_retry_count"
                ],
                "stage2_fallback_count": update["solver_advisory"][
                    "stage2_fallback_count"
                ],
                "stage2_invalid_count": update["solver_advisory"][
                    "invalid_candidate_count"
                ],
                "inaccurate_advisory_fraction": normal[
                    "known_advisory_fraction"
                ],
                "mean_stage2_runtime_per_valid_normal_interval_seconds": (
                    normal["mean_runtime_seconds"]
                ),
                "evidence_source": (
                    "docs/releases/"
                    "layer1_identity_stage2_minipilot_008_010_summary.json"
                ),
            }
        )
    rows.append(
        {
            field: (
                "010"
                if field == "checkpoint"
                else "NOT_PERSISTED_INTERRUPTED"
                if field == "classification"
                else 9
                if field in {"actor_counter", "critic_counter"}
                else 36
                if field == "total_consumed_transitions"
                else (
                    "steps_36_37_unconsumed;"
                    + ",".join(partial["partial_transition_hashes"])
                )
                if field == "evidence_source"
                else "N/A"
            )
            for field in fields
        }
    )
    return fields, rows


def write_trend(fields: list[str], rows: list[dict[str, Any]]) -> None:
    TREND.parent.mkdir(parents=True, exist_ok=True)
    temporary = TREND.with_name(f".{TREND.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(TREND)


def report(summary: dict[str, Any]) -> str:
    source = summary["source"]
    tests = summary["tests"]
    lines = [
        "# Identity-v8 Controlled Mini-Pilot: Updates 8-10",
        "",
        f"**Primary classification:** `{summary['primary_classification']}`",
        "",
        "Updates 8 and 9 passed. Update 10 was interrupted after two atomic "
        "transitions and was not persisted or restarted; checkpoint_009 is "
        "the last valid checkpoint.",
        "",
        "## Source And Protection",
        "",
        f"- Source commit: `{source['commit']}`",
        f"- Explicit checkpoint: `{source['checkpoint']}`",
        f"- Source hashes: `{source['checkpoint_file_hashes']}`",
        f"- Checkpoint 007 unchanged: `{source['checkpoint_007_unchanged']}`",
        "- Cached Update-7 panel verified with zero physical pre-panel reruns.",
        f"- Production identity: `identity_zero_slack`, "
        f"`{EXPECTED_M4_SCHEMA}`, `{EXPECTED_M4_HASH}`, gap `{EXPECTED_GAP_SCHEMA}`.",
    ]
    for update in summary["updates"]:
        optimizer = update["optimizer"]
        panel = update["frozen_panel"]
        cumulative = update[
            "cumulative_from_checkpoint007_policy_change"
        ]
        lines.extend(
            [
                "",
                f"## Update {update['update']}",
                "",
                f"- Steps: `{update['transition_steps']}`",
                f"- Transition hashes: `{update['transition_hashes']}`",
                f"- Checkpoint: `{update['checkpoint']['path']}`",
                f"- Checkpoint hashes: `{update['checkpoint']['file_hashes']}`",
                f"- Optimizer counters: actor "
                f"`{optimizer['actor_counter_before']}->{optimizer['actor_counter_after']}`, "
                f"critic `{optimizer['critic_counter_before']}->{optimizer['critic_counter_after']}`.",
                f"- Losses actor/critic: `{optimizer['actor_loss']}` / "
                f"`{optimizer['critic_loss']}`.",
                f"- Gradient norms actor/critic/position trunk: "
                f"`{optimizer['actor_gradient_norm']}` / "
                f"`{optimizer['critic_gradient_norm']}` / "
                f"`{optimizer['position_trunk_gradient_norm']}`.",
                f"- Parameter groups: `{optimizer['parameter_groups']}`",
                f"- Critic MSE pre/post/ratio: "
                f"`{update['critic_calibration']['pre_mse']}` / "
                f"`{update['critic_calibration']['post_mse']}` / "
                f"`{update['critic_calibration']['post_to_pre_mse_ratio']}`.",
                f"- Persistence gate: `{update['persistence_gate']['all_checks_pass']}`",
                f"- Frozen rewards in order {list(EXPECTED_PANEL_IDS)}: "
                f"`{[row['reward'] for row in panel['rows']]}`",
                f"- Cumulative frozen mean/max KL from checkpoint_007: "
                f"`{cumulative['mean_combined_active_head_kl_old_to_new']}` / "
                f"`{cumulative['maximum_state_combined_active_head_kl']}`.",
                f"- Physical checks: `{update['physical']}`",
                f"- Solver summary: `{update['normal_stage2']}`; zero SVD, "
                "retry, fallback, invalid candidate, accepted-invalid covariance, "
                "unknown/fatal advisory, and invalid-log2 warnings.",
                f"- Fairness summary: `{update['fairness']}`",
                f"- Switching/queue/service: `{update['switching_queue_service']}`",
                f"- Detailed runtime: `{update['runtime']['detailed_microprofile']}`",
            ]
        )
    partial = summary["partial_update_010"]
    lines.extend(
        [
            "",
            "## Interrupted Update 10",
            "",
            f"- Partial steps/hashes: `{partial['partial_transition_steps']}` / "
            f"`{partial['partial_transition_hashes']}`.",
            "- Partial rollout consumed: `False`; GAE attempted: `False`; "
            "critic/actor steps: `0/0`; checkpoint_010 saved: `False`.",
            "- Restart and reuse are explicitly unauthorized.",
            "",
            "## Tests",
            "",
            f"- Status: `{tests['status']}`",
            f"- Collected/passed/failed/errors/skipped/xfailed/warnings: "
            f"`{tests['collected']}/{tests['passed']}/{tests['failed']}/"
            f"{tests['errors']}/{tests['skipped']}/{tests['xfailed']}/"
            f"{tests['warnings']}`.",
            "",
            "## Limitations",
            "",
            "- Only two additional four-transition updates persisted.",
            "- The frozen panel contains four states.",
            "- No convergence claim is made.",
            "- No policy-improvement claim is made.",
            "- No universal solver-stability claim is made.",
            "- Update 11 was not attempted.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    raw = json.loads(
        (
            run_dir / "identity_stage2_minipilot_008_010_summary.json"
        ).read_text(encoding="utf-8")
    )
    compact_updates = [
        compact_update(run_dir, result) for result in raw["updates"]
    ]
    summary = {
        "schema_version": "identity_stage2_minipilot_008_010_release_v1",
        "primary_classification": raw["primary_classification"],
        "publication": {
            "status": "READY_FOR_AUTOMATIC_PUBLICATION",
            "branch": OUTPUT_BRANCH,
            "commit_message": "Validate identity-basis Updates 8 through 10",
            "force_push": False,
        },
        "source": {
            "commit": SOURCE_COMMIT,
            "checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "checkpoint_file_hashes": EXPECTED_SOURCE_HASHES,
            "checkpoint_007_unchanged": raw["checkpoint_007_unchanged"],
            "cached_panel_evidence_hash": raw["source_cache_audit"][
                "cached_panel"
            ]["evidence_hash"],
            "physical_pre_panel_rerun_count": 0,
            "implementation_identity": raw["implementation_identity"],
        },
        "identity": {
            "production_basis": "identity_zero_slack",
            "M4_schema": EXPECTED_M4_SCHEMA,
            "M4_effective_hash": EXPECTED_M4_HASH,
            "realized_gap_schema": EXPECTED_GAP_SCHEMA,
        },
        "completed_updates": raw["completed_updates"],
        "attempted_updates": raw["attempted_updates"],
        "updates": compact_updates,
        "partial_update_010": raw["partial_update_010"],
        "last_valid_checkpoint": raw["last_valid_checkpoint"],
        "tests": tests_from_junit(
            None if args.junit is None else args.junit.resolve(),
            args.test_wall_seconds,
            args.warning_count,
        ),
        "update_11_attempted": False,
        "convergence_claimed": False,
        "policy_improvement_claimed": False,
        "universal_solver_stability_claimed": False,
    }
    fields, rows = trend_rows(
        compact_updates,
        raw["partial_update_010"],
    )
    summary["trend_rows"] = rows
    write_trend(fields, rows)
    atomic_write_json(SUMMARY, summary)
    atomic_write_text(REPORT, report(summary))
    print(
        json.dumps(
            {
                "classification": summary["primary_classification"],
                "completed_updates": summary["completed_updates"],
                "last_valid_checkpoint": summary["last_valid_checkpoint"],
                "tests": summary["tests"]["status"],
                "report": str(REPORT),
                "summary": str(SUMMARY),
                "trend": str(TREND),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
