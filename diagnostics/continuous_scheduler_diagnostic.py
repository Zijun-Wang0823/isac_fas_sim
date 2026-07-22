from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
from typing import Any

import numpy as np

from core.types import ContinuousPlacementTopAction
from core.feasibility_qos import FeasibilityAwareQoSConfig
from core.rate_reference_calibration import (
    initialize_scheduler_from_audit,
    load_audit_calibration_split,
    validate_safe_reference_on_audit,
)
from policies.csi_aware_scheduler import (
    HeuristicCSIAwareScheduler,
    QueueAwareOrthogonalJointScheduler,
)
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    SCENARIO9_SEED,
    apply_continuous_initial_placement,
    load_continuous_stage1_config,
)
from train.stage1_common import (
    config_hash,
    heuristic_layer2_checksum,
    make_stage1_env,
    make_stage1_scenario,
)
from train.train_continuous_layer1 import result_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Matched scheduler/QoS real-pipeline diagnostic"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONTINUOUS_CONFIG)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--scenario-seed", type=int, default=SCENARIO9_SEED)
    parser.add_argument("--duration", type=int, default=8)
    parser.add_argument("--slow-steps", type=int, default=1)
    parser.add_argument("--trajectory-offset", type=int, default=0)
    parser.add_argument("--trajectory-warmup-duration", type=int, default=2)
    parser.add_argument(
        "--initial-placement-mode", default="full_aperture_uniform"
    )
    parser.add_argument(
        "--comparison",
        choices=("fixed-vs-relative", "legacy-vs-joint"),
        default="fixed-vs-relative",
    )
    parser.add_argument("--relative-fraction", type=float, default=0.8)
    parser.add_argument(
        "--calibration-mode",
        choices=("online_only", "audit_calibrated_prior"),
        default="online_only",
    )
    parser.add_argument("--safe-quantile", type=float, default=0.10)
    parser.add_argument(
        "--audit-results-csv",
        type=Path,
        default=(
            Path("runs")
            / "layer1_continuous_16rf"
            / "20260715_rate_decomposition_and_calibration"
            / "power_consistent_user_rate_feasibility_results.csv"
        ),
    )
    parser.add_argument("--feasibility-audit-summary", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if int(args.scenario_seed) != SCENARIO9_SEED:
        raise ValueError("Scenario-9 base seed must remain exactly 20202")
    config = load_continuous_stage1_config(args.config, seed=SCENARIO9_SEED)
    if int(args.duration) not in config.top_duration_choices:
        raise ValueError("diagnostic duration must be a configured top duration")
    if int(args.slow_steps) <= 0:
        raise ValueError("slow_steps must be positive")
    run_dir = args.run_dir or (
        Path("runs")
        / "layer1_continuous_16rf"
        / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_scheduler_diagnostic")
    )
    run_dir.mkdir(parents=True, exist_ok=args.run_dir is not None)
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    audit_split = (
        load_audit_calibration_split(args.audit_results_csv)
        if args.audit_results_csv is not None and args.audit_results_csv.exists()
        else None
    )
    calibration_validation = None
    if args.comparison == "fixed-vs-relative":
        audit_prior_kwargs = (
            {
                "safe_reference_cold_start_mode": (
                    "audit_prior_until_online_calibrated"
                ),
                "safe_min_samples": 3,
            }
            if args.calibration_mode == "audit_calibrated_prior"
            else {}
        )
        fixed_qos = FeasibilityAwareQoSConfig(
            enabled=False,
            calibration_mode=args.calibration_mode,
            safe_quantile=float(args.safe_quantile),
            **audit_prior_kwargs,
        )
        relative_qos = FeasibilityAwareQoSConfig(
            enabled=True,
            relative_fraction=float(args.relative_fraction),
            calibration_mode=args.calibration_mode,
            safe_quantile=float(args.safe_quantile),
            **audit_prior_kwargs,
        )
        fixed_scheduler = QueueAwareOrthogonalJointScheduler(
            config, qos_config=fixed_qos
        )
        relative_scheduler = QueueAwareOrthogonalJointScheduler(
            config, qos_config=relative_qos
        )
        if args.calibration_mode == "audit_calibrated_prior":
            if audit_split is None:
                raise ValueError(
                    "audit_calibrated_prior requires --audit-results-csv"
                )
            initialize_scheduler_from_audit(fixed_scheduler, audit_split)
            initialize_scheduler_from_audit(relative_scheduler, audit_split)
        if audit_split is not None:
            validation_rows, calibration_validation = (
                validate_safe_reference_on_audit(relative_scheduler, audit_split)
            )
            _atomic_write_json(
                run_dir / "audit_validation_records.json", validation_rows
            )
        branches = {
            "fixed_10mbps": _build_env(
                config,
                scenario,
                fixed_scheduler,
                initial_placement_mode=args.initial_placement_mode,
                trajectory_offset=args.trajectory_offset,
                warmup_duration=args.trajectory_warmup_duration,
            ),
            "relative_qos": _build_env(
                config,
                scenario,
                relative_scheduler,
                initial_placement_mode=args.initial_placement_mode,
                trajectory_offset=args.trajectory_offset,
                warmup_duration=args.trajectory_warmup_duration,
            ),
        }
    else:
        branches = {
            "legacy": _build_env(
                config,
                scenario,
                HeuristicCSIAwareScheduler(config),
                initial_placement_mode=args.initial_placement_mode,
                trajectory_offset=args.trajectory_offset,
                warmup_duration=args.trajectory_warmup_duration,
            ),
            "joint": _build_env(
                config,
                scenario,
                QueueAwareOrthogonalJointScheduler(config),
                initial_placement_mode=args.initial_placement_mode,
                trajectory_offset=args.trajectory_offset,
                warmup_duration=args.trajectory_warmup_duration,
            ),
        }
    matched_hashes = {
        name: _matched_snapshot_hash(env.get_full_snapshot())
        for name, env in branches.items()
    }
    if len(set(matched_hashes.values())) != 1:
        raise RuntimeError("diagnostic environments are not physically/RNG matched")
    matched_hash = next(iter(matched_hashes.values()))

    action = ContinuousPlacementTopAction(
        stay=True,
        target_positions_normalized=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=float
        ),
        duration=int(args.duration),
    )
    branch_rows = {}
    runtimes = {}
    for name, env in branches.items():
        started = time.perf_counter()
        rows = []
        for slow_step in range(int(args.slow_steps)):
            result = env.step_top(action)
            rows.append(
                result_row(
                    env,
                    result,
                    0,
                    slow_step,
                    slow_step,
                    action,
                    heuristic_layer2_checksum(env.scheduler, config),
                )
            )
        runtimes[name] = time.perf_counter() - started
        branch_rows[name] = _merge_branch_rows(rows)

    if args.comparison == "fixed-vs-relative":
        summary = summarize_qos_diagnostic(
            branch_rows["fixed_10mbps"],
            branch_rows["relative_qos"],
            config,
            matched_snapshot_hash=matched_hash,
            runtimes=runtimes,
            feasibility_audit_summary=args.feasibility_audit_summary,
        )
    else:
        summary = summarize_scheduler_diagnostic(
            branch_rows["legacy"],
            branch_rows["joint"],
            config,
            matched_snapshot_hash=matched_hash,
            runtimes=runtimes,
        )
    summary.update(
        {
            "scenario_seed": SCENARIO9_SEED,
            "duration_fast_intervals": int(args.duration),
            "slow_steps": int(args.slow_steps),
            "trajectory_offset": int(args.trajectory_offset),
            "initial_placement_mode": args.initial_placement_mode,
            "config_hash": config_hash(config),
            "comparison": args.comparison,
            "branch_scheduler_classes": {
                name: type(env.scheduler).__name__ for name, env in branches.items()
            },
            "branch_scheduler_config_hashes": {
                name: getattr(env.scheduler, "scheduler_config_hash", None)
                for name, env in branches.items()
            },
            "branch_qos_config_hashes": {
                name: env.qos_config.checksum() for name, env in branches.items()
            },
            "calibration_mode": args.calibration_mode,
            "safe_quantile": float(args.safe_quantile),
            "audit_split": None if audit_split is None else audit_split.metadata(),
            "audit_calibration_validation": calibration_validation,
        }
    )
    _atomic_write_json(run_dir / "scheduler_diagnostic_summary.json", summary)
    _atomic_write_json(
        run_dir / "scheduler_diagnostic_branch_rows.json", branch_rows
    )
    _atomic_write_text(
        run_dir / "scheduler_diagnostic_report.txt", _report(summary)
    )
    print(json.dumps(_jsonable(summary), indent=2, sort_keys=True), flush=True)


def summarize_scheduler_diagnostic(
    legacy: dict[str, Any],
    joint: dict[str, Any],
    config,
    *,
    matched_snapshot_hash: str,
    runtimes: dict[str, float],
) -> dict[str, Any]:
    legacy_user_counts = np.asarray(
        legacy["per_user_rb_counts_by_interval"], dtype=int
    )
    legacy_object_counts = np.asarray(
        legacy["per_object_rb_counts_by_interval"], dtype=int
    )
    joint_user_counts = np.asarray(
        joint["per_user_rb_counts_by_interval"], dtype=int
    )
    joint_object_counts = np.asarray(
        joint["per_object_rb_counts_by_interval"], dtype=int
    )
    legacy_rho = float(legacy["assigned_rho_cs_mean"])
    joint_rho = float(joint["assigned_rho_cs_mean"])
    tolerance = 1.0e-12
    coverage_tradeoff = bool(
        joint_rho > legacy_rho + tolerance
        and (
            not legacy["communication_coverage_every_interval"]
            or not legacy["sensing_coverage_every_interval"]
        )
    )
    correlation_pass = joint_rho <= legacy_rho + tolerance or coverage_tradeoff
    coverage_pass = bool(
        np.all(joint_user_counts >= 1)
        and np.all(joint_object_counts >= 1)
        and np.all(joint_user_counts <= 4)
        and np.all(joint_object_counts <= 5)
    )
    scientific_pass = bool(
        legacy["scientifically_valid"] and joint["scientifically_valid"]
    )
    queue_pass = bool(legacy["queue_conservation"] and joint["queue_conservation"])
    basic_pass = coverage_pass and scientific_pass and queue_pass and correlation_pass
    return {
        "matched_non_scheduler_state_and_rng": True,
        "matched_snapshot_hash": matched_snapshot_hash,
        "runtime_seconds": {key: float(value) for key, value in runtimes.items()},
        "total_runtime_seconds": float(sum(runtimes.values())),
        "legacy": _branch_summary(
            legacy, legacy_user_counts, legacy_object_counts
        ),
        "joint": _branch_summary(joint, joint_user_counts, joint_object_counts),
        "joint_coverage_and_caps_pass": coverage_pass,
        "fd_hbf_scientific_validity_pass": scientific_pass,
        "queue_conservation_pass": queue_pass,
        "assigned_mean_rho_legacy": legacy_rho,
        "assigned_mean_rho_joint": joint_rho,
        "assigned_mean_rho_delta_joint_minus_legacy": joint_rho - legacy_rho,
        "correlation_no_worse_or_documented_coverage_tradeoff": correlation_pass,
        "coverage_tradeoff_documented": coverage_tradeoff,
        "basic_scheduler_diagnostic_pass": basic_pass,
    }


def _merge_branch_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("at least one diagnostic row is required")
    merged = dict(rows[-1])
    interval_keys = (
        "fd_status",
        "hbf_status",
        "rb_to_user_by_interval",
        "rb_to_object_by_interval",
        "per_user_rb_counts_by_interval",
        "per_object_rb_counts_by_interval",
        "per_user_actual_hbf_rate_by_interval_bps",
        "per_user_actual_departure_by_interval_bits",
        "per_user_arrival_by_interval_bits",
        "per_user_drop_by_interval_bits",
        "per_user_queue_before_by_interval_bits",
        "per_user_queue_after_by_interval_bits",
        "allocation_count_jain_fairness_by_interval",
        "actual_hbf_rate_jain_fairness_by_interval",
        "assigned_rho_cs_by_interval",
        "per_user_R_ref_proxy_by_interval_bps",
        "per_user_R_ref_upper_by_interval_bps",
        "per_user_R_ref_safe_by_interval_bps",
        "per_user_R_ref_predecision_frozen_by_interval_bps",
        "per_user_R_target_by_interval_bps",
        "per_user_relative_qos_violation_by_interval",
        "per_user_relative_qos_satisfaction_by_interval",
        "per_user_service_to_arrival_ratio_by_interval",
        "per_user_arrival_rate_by_interval_bps",
        "per_user_reference_floor_active_by_interval",
        "per_user_predicted_feasibility_class_by_interval",
        "scheduler_threshold_relaxation_count_by_interval",
        "scheduler_active_correlation_threshold_by_interval",
        "scheduler_pairs_admitted_after_relaxation_by_interval",
        "scheduler_selected_joint_score_by_interval",
        "scheduler_selected_queue_relief_by_interval",
        "scheduler_selected_sensing_need_by_interval",
        "scheduler_selected_qos_relief_by_interval",
        "scheduler_assignment_stage_sequence_by_interval",
        "scheduler_remaining_qos_deficit_by_interval_bps",
        "scheduler_predicted_qos_deficit_closure_rate_by_interval",
        "scheduler_predicted_qos_deficit_closure_by_interval",
        "scheduler_predicted_qos_infeasibility_reasons_by_interval",
        "scheduler_hbf_realizability_factor_before_by_interval",
        "scheduler_hbf_realizability_factor_after_by_interval",
        "scheduler_calibration_ratio_clipped_by_interval",
        "assigned_rb_indices_by_interval",
        "assigned_sensing_object_indices_by_interval",
        "R_predicted_assigned_raw_by_interval_bps",
        "R_predicted_assigned_calibrated_by_interval_bps",
        "actual_over_raw_ratio_by_interval",
        "actual_over_calibrated_ratio_by_interval",
        "eta_hbf_used_by_interval",
        "safe_factor_used_by_interval",
        "calibration_sample_count_by_interval",
        "raw_rate_bin_by_interval",
        "actual_qos_deficit_by_interval_bps",
        "actual_qos_satisfaction_by_interval",
        "active_user_violation_by_interval",
        "scheduler_safe_residual_sample_counts_by_interval",
        "scheduler_calibration_update_mask_by_interval",
        "scheduler_calibration_transition_valid_by_interval",
    )
    for key in interval_keys:
        merged[key] = [item for row in rows for item in row.get(key, [])]
    for key in (
        "communication_coverage_every_interval",
        "sensing_coverage_every_interval",
        "communication_cap_every_interval",
        "sensing_cap_every_interval",
        "scientifically_valid",
        "queue_conservation",
    ):
        merged[key] = bool(all(bool(row.get(key, False)) for row in rows))
    rho = np.concatenate(
        [
            np.asarray(interval, dtype=float)
            for interval in merged["assigned_rho_cs_by_interval"]
        ]
    )
    merged["assigned_rho_cs_mean"] = float(np.mean(rho))
    merged["assigned_rho_cs_max"] = float(np.max(rho))
    merged["assigned_rho_cs_quantiles"] = np.quantile(
        rho, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
    ).tolist()
    merged["hbf_power_match_error"] = float(
        max(float(row["hbf_power_match_error"]) for row in rows)
    )
    merged["reward_reconciliation_error"] = float(
        max(rows, key=lambda row: abs(float(row["reward_reconciliation_error"])))
        ["reward_reconciliation_error"]
    )
    merged["total_reward"] = float(sum(float(row["total_reward"]) for row in rows))
    merged["diagnostic_slow_step_count"] = len(rows)
    absolute_target = 10.0e6
    targets_by_slow_decision = [
        np.asarray(row.get("frozen_predecision_reference", {}).get(
            "target_rate_bps", []
        ), dtype=float)
        for row in rows
    ]
    merged["slow_decisions_with_target_below_10mbps"] = int(
        sum(
            bool(target.size and np.any(target < absolute_target))
            for target in targets_by_slow_decision
        )
    )
    merged["per_user_slow_decisions_with_target_below_10mbps"] = (
        np.sum(
            np.stack([target < absolute_target for target in targets_by_slow_decision]),
            axis=0,
        ).astype(int).tolist()
        if targets_by_slow_decision and targets_by_slow_decision[0].size
        else []
    )
    return merged


def summarize_qos_diagnostic(
    fixed: dict[str, Any],
    relative: dict[str, Any],
    config,
    *,
    matched_snapshot_hash: str,
    runtimes: dict[str, float],
    feasibility_audit_summary: Path | None,
) -> dict[str, Any]:
    fixed_summary = _branch_summary(
        fixed,
        np.asarray(fixed["per_user_rb_counts_by_interval"], dtype=int),
        np.asarray(fixed["per_object_rb_counts_by_interval"], dtype=int),
    )
    relative_summary = _branch_summary(
        relative,
        np.asarray(relative["per_user_rb_counts_by_interval"], dtype=int),
        np.asarray(relative["per_object_rb_counts_by_interval"], dtype=int),
    )
    audit = _load_feasibility_audit(feasibility_audit_summary)
    fixed_departures = np.asarray(
        fixed_summary["cumulative_actual_departure_bits"], dtype=float
    )
    relative_departures = np.asarray(
        relative_summary["cumulative_actual_departure_bits"], dtype=float
    )
    fixed_final_queue = np.asarray(fixed_summary["final_queue_bits"], dtype=float)
    relative_final_queue = np.asarray(
        relative_summary["final_queue_bits"], dtype=float
    )
    fixed_rate = np.asarray(fixed_summary["mean_actual_hbf_rate_bps"], dtype=float)
    relative_rate = np.asarray(
        relative_summary["mean_actual_hbf_rate_bps"], dtype=float
    )
    fixed_violation = np.asarray(
        fixed_summary["mean_relative_qos_violation"], dtype=float
    )
    relative_violation = np.asarray(
        relative_summary["mean_relative_qos_violation"], dtype=float
    )
    validity = bool(
        fixed_summary["coverage_and_caps_pass"]
        and relative_summary["coverage_and_caps_pass"]
        and fixed_summary["scientifically_valid"]
        and relative_summary["scientifically_valid"]
        and fixed_summary["queue_conservation"]
        and relative_summary["queue_conservation"]
        and abs(float(fixed_summary["reward_reconciliation_error"])) <= 1.0e-10
        and abs(float(relative_summary["reward_reconciliation_error"])) <= 1.0e-10
    )
    fixed_upper = np.asarray(
        fixed_summary["per_user_R_ref_upper_by_interval_bps"], dtype=float
    )
    relative_upper = np.asarray(
        relative_summary["per_user_R_ref_upper_by_interval_bps"], dtype=float
    )
    fixed_safe = np.asarray(
        fixed_summary["per_user_R_ref_safe_by_interval_bps"], dtype=float
    )
    relative_safe = np.asarray(
        relative_summary["per_user_R_ref_safe_by_interval_bps"], dtype=float
    )
    matched_references = bool(
        np.array_equal(fixed_upper, relative_upper)
        and np.array_equal(fixed_safe, relative_safe)
    )
    schedules_differ = fixed["rb_to_user_by_interval"] != relative[
        "rb_to_user_by_interval"
    ]
    targets_differ = fixed["per_user_R_target_by_interval_bps"] != relative[
        "per_user_R_target_by_interval_bps"
    ]
    return {
        "matched_non_qos_physical_state_and_rng": True,
        "matched_snapshot_hash": matched_snapshot_hash,
        "runtime_seconds": {key: float(value) for key, value in runtimes.items()},
        "total_runtime_seconds": float(sum(runtimes.values())),
        "fixed_10mbps": fixed_summary,
        "relative_qos": relative_summary,
        "relative_minus_fixed": {
            "per_user_cumulative_departure_bits": (
                relative_departures - fixed_departures
            ).tolist(),
            "per_user_final_queue_bits": (
                relative_final_queue - fixed_final_queue
            ).tolist(),
            "per_user_mean_actual_hbf_rate_bps": (
                relative_rate - fixed_rate
            ).tolist(),
            "per_user_mean_relative_violation": (
                relative_violation - fixed_violation
            ).tolist(),
            "reward": float(relative_summary["reward"] - fixed_summary["reward"]),
        },
        "actual_feasibility_audit": audit,
        "matched_upper_and_safe_references": matched_references,
        "relative_target_activation_count": int(
            relative.get("slow_decisions_with_target_below_10mbps", 0)
        ),
        "relative_target_activation_count_by_user": relative.get(
            "per_user_slow_decisions_with_target_below_10mbps", []
        ),
        "fixed_and_relative_schedules_differ": bool(schedules_differ),
        "fixed_and_relative_targets_differ": bool(targets_differ),
        "fixed_and_relative_branches_not_identical": bool(
            schedules_differ or targets_differ
        ),
        "actual_hbf_is_queue_service_and_violation_source": True,
        "all_physical_reward_queue_checks_pass": validity,
        "queue_stability_claim_allowed": False,
        "queue_stability_note": (
            "This bounded matched trajectory reports service and queue trends; "
            "it does not establish long-run queue stability."
        ),
    }


def _branch_summary(
    row: dict[str, Any], user_counts: np.ndarray, object_counts: np.ndarray
) -> dict[str, Any]:
    rates = np.asarray(row["per_user_actual_hbf_rate_by_interval_bps"], dtype=float)
    departures = np.asarray(
        row["per_user_actual_departure_by_interval_bits"], dtype=float
    )
    arrivals = np.asarray(
        row.get("per_user_arrival_by_interval_bits", np.zeros_like(departures)),
        dtype=float,
    )
    drops = np.asarray(
        row.get("per_user_drop_by_interval_bits", np.zeros_like(departures)),
        dtype=float,
    )
    queue_before = np.asarray(row["per_user_queue_before_by_interval_bits"], dtype=float)
    queue_after = np.asarray(row["per_user_queue_after_by_interval_bits"], dtype=float)
    upper_reference = np.asarray(
        row.get("per_user_R_ref_upper_by_interval_bps", np.zeros_like(rates)),
        dtype=float,
    )
    safe_reference = np.asarray(
        row.get("per_user_R_ref_safe_by_interval_bps", np.zeros_like(rates)),
        dtype=float,
    )
    target = np.asarray(
        row.get("per_user_R_target_by_interval_bps", np.zeros_like(rates)),
        dtype=float,
    )
    violations = np.asarray(
        row.get("per_user_relative_qos_violation_by_interval", np.zeros_like(rates)),
        dtype=float,
    )
    service_arrival = np.asarray(
        row.get("per_user_service_to_arrival_ratio_by_interval", np.zeros_like(rates)),
        dtype=float,
    )
    closure = np.asarray(
        row.get("scheduler_predicted_qos_deficit_closure_rate_by_interval", []),
        dtype=float,
    )
    return {
        "per_user_rb_counts_by_interval": user_counts.tolist(),
        "per_object_rb_counts_by_interval": object_counts.tolist(),
        "cumulative_user_rb_counts": np.sum(user_counts, axis=0).tolist(),
        "cumulative_object_rb_counts": np.sum(object_counts, axis=0).tolist(),
        "per_user_actual_hbf_rate_by_interval_bps": rates.tolist(),
        "mean_actual_hbf_rate_bps": np.mean(rates, axis=0).tolist(),
        "per_user_R_ref_proxy_by_interval_bps": upper_reference.tolist(),
        "per_user_R_ref_upper_by_interval_bps": upper_reference.tolist(),
        "mean_R_ref_upper_bps": np.mean(upper_reference, axis=0).tolist(),
        "mean_R_ref_proxy_bps": np.mean(upper_reference, axis=0).tolist(),
        "per_user_R_ref_safe_by_interval_bps": safe_reference.tolist(),
        "mean_R_ref_safe_bps": np.mean(safe_reference, axis=0).tolist(),
        "per_user_R_target_by_interval_bps": target.tolist(),
        "mean_R_target_bps": np.mean(target, axis=0).tolist(),
        "per_user_relative_qos_violation_by_interval": violations.tolist(),
        "mean_relative_qos_violation": np.mean(violations, axis=0).tolist(),
        "mean_service_to_arrival_ratio": np.mean(service_arrival, axis=0).tolist(),
        "cumulative_arrival_bits": np.sum(arrivals, axis=0).tolist(),
        "cumulative_actual_departure_bits": np.sum(departures, axis=0).tolist(),
        "cumulative_drop_bits": np.sum(drops, axis=0).tolist(),
        "queue_trajectory_bits": row["per_user_queue_after_by_interval_bits"],
        "final_queue_bits": queue_after[-1].tolist(),
        "queue_slope_bits_per_interval": (
            (queue_after[-1] - queue_before[0]) / max(queue_after.shape[0], 1)
        ).tolist(),
        "communication_coverage_every_interval": row[
            "communication_coverage_every_interval"
        ],
        "sensing_coverage_every_interval": row[
            "sensing_coverage_every_interval"
        ],
        "allocation_jain_fairness_by_interval": row[
            "allocation_count_jain_fairness_by_interval"
        ],
        "actual_rate_jain_fairness_by_interval": row[
            "actual_hbf_rate_jain_fairness_by_interval"
        ],
        "predicted_qos_deficit_closure_rate_by_interval": closure.tolist(),
        "mean_predicted_qos_deficit_closure_rate": (
            float(np.mean(closure)) if closure.size else None
        ),
        "predicted_qos_infeasibility_reasons_by_interval": row.get(
            "scheduler_predicted_qos_infeasibility_reasons_by_interval", []
        ),
        "predicted_feasibility_class_by_interval": row.get(
            "per_user_predicted_feasibility_class_by_interval", []
        ),
        "hbf_realizability_factor_after_by_interval": row.get(
            "scheduler_hbf_realizability_factor_after_by_interval", []
        ),
        "eta_hbf_used_by_interval": row.get("eta_hbf_used_by_interval", []),
        "safe_factor_used_by_interval": row.get(
            "safe_factor_used_by_interval", []
        ),
        "calibration_sample_count_by_interval": row.get(
            "calibration_sample_count_by_interval", []
        ),
        "actual_over_raw_ratio_by_interval": row.get(
            "actual_over_raw_ratio_by_interval", []
        ),
        "actual_over_calibrated_ratio_by_interval": row.get(
            "actual_over_calibrated_ratio_by_interval", []
        ),
        "slow_decisions_with_target_below_10mbps": row.get(
            "slow_decisions_with_target_below_10mbps", 0
        ),
        "per_user_slow_decisions_with_target_below_10mbps": row.get(
            "per_user_slow_decisions_with_target_below_10mbps", []
        ),
        "assigned_rho_cs_mean": row["assigned_rho_cs_mean"],
        "assigned_rho_cs_max": row["assigned_rho_cs_max"],
        "assigned_rho_cs_quantiles": row["assigned_rho_cs_quantiles"],
        "threshold_relaxations": row.get(
            "scheduler_threshold_relaxation_count_by_interval", []
        ),
        "fd_status": row["fd_status"],
        "hbf_status": row["hbf_status"],
        "hbf_power_match_error": row["hbf_power_match_error"],
        "scientifically_valid": row["scientifically_valid"],
        "queue_conservation": row["queue_conservation"],
        "reward_reconciliation_error": row["reward_reconciliation_error"],
        "reward": row["total_reward"],
        "coverage_and_caps_pass": bool(
            row["communication_coverage_every_interval"]
            and row["sensing_coverage_every_interval"]
            and row.get("communication_cap_every_interval", True)
            and row.get("sensing_cap_every_interval", True)
        ),
    }


def _load_feasibility_audit(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {
            "available": False,
            "actual_audit_infeasible_users_any_snapshot": [],
            "actual_audit_infeasible_users_all_snapshots": [],
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    per_user = payload.get("per_user", {})
    any_infeasible = []
    all_infeasible = []
    for user, values in sorted(per_user.items(), key=lambda item: int(item[0])):
        counts = values.get("feasibility_class_counts", {})
        if int(counts.get("traffic_infeasible", 0)) > 0:
            any_infeasible.append(int(user))
        if bool(values.get("all_snapshots_traffic_infeasible", False)):
            all_infeasible.append(int(user))
    return {
        "available": True,
        "path": str(path),
        "actual_audit_infeasible_users_any_snapshot": any_infeasible,
        "actual_audit_infeasible_users_all_snapshots": all_infeasible,
        "per_user": per_user,
    }


def _build_env(
    config,
    scenario: dict[str, Any],
    scheduler,
    *,
    initial_placement_mode: str,
    trajectory_offset: int,
    warmup_duration: int,
):
    env = make_stage1_env(
        config,
        scenario,
        hbf_mode="fixed_direction_rank_one_communication_repair",
        scheduler=scheduler,
    )
    apply_continuous_initial_placement(env, initial_placement_mode)
    stay = ContinuousPlacementTopAction(
        True,
        np.zeros((config.num_fa, config.num_active_ports_per_fa)),
        int(warmup_duration),
    )
    for _ in range(int(trajectory_offset)):
        env.step_top(stay)
    return env


def _matched_snapshot_hash(snapshot: dict[str, Any]) -> str:
    matched = dict(snapshot)
    for key in (
        "scheduler_state",
        "qos_config",
        "frozen_qos_upper_reference_bps",
        "frozen_qos_reference_bps",
        "frozen_qos_safe_reference_bps",
        "frozen_qos_target_bps",
        "frozen_qos_reference_floor_active",
        "last_predecision_reference_audit",
    ):
        matched.pop(key, None)
    return hashlib.sha256(pickle.dumps(matched, protocol=5)).hexdigest()


def _report(summary: dict[str, Any]) -> str:
    if "fixed_10mbps" in summary:
        fixed = summary["fixed_10mbps"]
        relative = summary["relative_qos"]
        return "\n".join(
            [
                "Continuous fixed-10-Mbps versus relative-QoS matched diagnostic",
                "",
                f"Matched physical state/RNG: {summary['matched_non_qos_physical_state_and_rng']}",
                f"All checks pass: {summary['all_physical_reward_queue_checks_pass']}",
                f"Fixed mean rates (bps): {fixed['mean_actual_hbf_rate_bps']}",
                f"Relative mean rates (bps): {relative['mean_actual_hbf_rate_bps']}",
                f"Fixed targets (bps): {fixed['mean_R_target_bps']}",
                f"Relative targets (bps): {relative['mean_R_target_bps']}",
                f"Fixed cumulative departures (bits): {fixed['cumulative_actual_departure_bits']}",
                f"Relative cumulative departures (bits): {relative['cumulative_actual_departure_bits']}",
                f"Fixed final queues (bits): {fixed['final_queue_bits']}",
                f"Relative final queues (bits): {relative['final_queue_bits']}",
                f"Actual-audit infeasible users: {summary['actual_feasibility_audit']['actual_audit_infeasible_users_any_snapshot']}",
                "",
                summary["queue_stability_note"],
            ]
        ) + "\n"
    return "\n".join(
        [
            "Continuous scheduler matched diagnostic",
            "",
            f"Matched state/RNG: {summary['matched_non_scheduler_state_and_rng']}",
            f"Coverage/caps: {summary['joint_coverage_and_caps_pass']}",
            f"Scientific validity: {summary['fd_hbf_scientific_validity_pass']}",
            f"Queue conservation: {summary['queue_conservation_pass']}",
            f"Legacy mean rho: {summary['assigned_mean_rho_legacy']}",
            f"Joint mean rho: {summary['assigned_mean_rho_joint']}",
            f"Coverage tradeoff documented: {summary['coverage_tradeoff_documented']}",
            f"Basic pass: {summary['basic_scheduler_diagnostic_pass']}",
            "",
            "This short Scenario-9 diagnostic is not a generalization claim.",
        ]
    ) + "\n"


def _atomic_write_json(path: Path, value: Any) -> None:
    _atomic_write_text(path, json.dumps(_jsonable(value), indent=2, sort_keys=True))


def _atomic_write_text(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


if __name__ == "__main__":
    main()
