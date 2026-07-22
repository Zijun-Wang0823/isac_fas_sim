from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.config import load_config
from core.scientific_validity import apply_qos_to_args
from core.metrics import evaluate_fast_metrics
from core.switching_service import (
    compute_switching_availability,
    compute_top_reward_from_wallclock_metrics,
    compute_wallclock_cycle_metrics,
    duration_validity_metrics,
    switching_phase_metrics_from_fd,
    zero_switching_phase_metrics,
)
from core.types import FastMetrics, ScheduleAction, SystemConfig
from diagnostics.gate5_overhead_analysis import (
    collect_fixed_oracle_records,
    finite_array,
    plot_hist,
    plot_line,
    plot_scatter,
    write_manual_scatter_svg,
)
from diagnostics.port_sensitivity_oracle import Evaluation, Scenario
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.feature_extractors import extract_csi_summary_features
from solvers.fd_reduced_sdp import solve_fd_reduced_sdp


DEFAULT_CONFIG = Path("configs") / "nearfield_wideband_hierarchical.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate-5 partial-service duration comparison.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "gate5_partial_service_duration")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--scenarios", type=int, default=1)
    parser.add_argument("--official-actions", type=int, default=1)
    parser.add_argument("--wide-actions", type=int, default=1)
    parser.add_argument("--random-global-actions", type=int, default=1)
    parser.add_argument("--coordinate-steps", type=int, default=0)
    parser.add_argument("--beam-depth", type=int, default=0)
    parser.add_argument("--gamma-min", type=float, default=None)
    parser.add_argument("--rate-min", type=float, default=None)
    parser.add_argument("--user-speed-mps", type=float, default=1.2)
    parser.add_argument("--target-speed-mps", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    apply_qos_to_args(args, config)
    require_scientific_config(config)
    run_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    records = collect_fixed_oracle_records(
        config,
        args,
        duration=max(config.top_duration_choices),
    )
    protocol_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    switch_rows: list[dict[str, Any]] = []
    wallclock_rows: list[dict[str, Any]] = []
    reward_rows: list[dict[str, Any]] = []
    validity_rows: list[dict[str, Any]] = []
    survivor_rows: list[dict[str, Any]] = []
    fixed_adaptive_rows: list[dict[str, Any]] = []
    legacy_rows: list[dict[str, Any]] = []
    durations = tuple(config.diagnostic_duration_choices)

    for record in records:
        availability = compute_switching_availability(
            record["base_ports"],
            record["move"].candidate.port_indices,
            config,
        )
        action_base = action_summary_row(record, availability, config)
        action_rows.append(action_base)
        switch_by_mode = {
            "global_blackout": zero_switching_phase_metrics(config, availability.switching_time),
            "partial_service_survivors_fixed": compute_switch_phase(
                record,
                availability,
                config,
                args,
                scheduler_mode="fixed_reference_schedule",
            ),
            "partial_service_survivors_adaptive": compute_switch_phase(
                record,
                availability,
                config,
                args,
                scheduler_mode="current_layer2_policy",
            ),
        }
        for mode, phase in switch_by_mode.items():
            switch_rows.append(switching_phase_row(record, availability, mode, phase))
        stay_reference_by_duration = {}
        for duration in durations:
            stay_wall, stay_reward, stay_breakdown = wallclock_for_evaluation(
                record["stay"],
                zero_switching_phase_metrics(config, 0.0),
                record["scenario"],
                config,
                duration,
                tau_sw=0.0,
            )
            stay_reference_by_duration[int(duration)] = (stay_wall, stay_reward, stay_breakdown)
            validity = validity_for_record(record, availability, config, args, int(duration))
            validity_rows.append(
                {
                    **identity_keys(record),
                    "duration": int(duration),
                    **duration_validity_to_row(validity),
                }
            )
        legacy_delta = float(record["move"].top_reward_proxy - record["stay"].top_reward_proxy)
        for duration in durations:
            stay_wall, stay_reward, stay_breakdown = stay_reference_by_duration[int(duration)]
            validity_row = next(
                row
                for row in validity_rows
                if row["action_id"] == record["action_id"] and row["duration"] == int(duration)
            )
            per_protocol_results = {}
            for protocol, phase in switch_by_mode.items():
                move_wall, move_reward, move_breakdown = wallclock_for_evaluation(
                    record["move"],
                    phase,
                    record["scenario"],
                    config,
                    int(duration),
                    tau_sw=availability.switching_time,
                )
                delta = move_reward - stay_reward
                row = {
                    **identity_keys(record),
                    "duration": int(duration),
                    "protocol": protocol,
                    "is_official_duration": int(duration) in set(config.top_duration_choices),
                    "duration_valid": bool(validity_row["is_valid"]),
                    "delta_U_active": float(record["move"].active_utility - record["stay"].active_utility),
                    "delta_top_reward": delta,
                    "top_reward_stay": stay_reward,
                    "top_reward_move": move_reward,
                    "num_survivors": availability.num_survivors,
                    "num_moving": availability.num_moving,
                    "survivor_fraction": availability.survivor_fraction,
                    "switching_phase_comm_service_sum": float(np.sum(move_wall.switching_service)),
                    "switching_phase_sensing_service": move_wall.switching_sensing,
                    "post_comm_service_sum": float(np.sum(move_wall.post_service)),
                    "post_sensing_service": move_wall.post_sensing,
                    "wallclock_rate_mean": float(np.mean(move_wall.wallclock_rates)),
                    "rate_violation_sum": float(np.sum(move_wall.rate_violations)),
                    "queue_end_sum": float(np.sum(move_wall.ending_queues)),
                    "wallclock_sensing": move_wall.wallclock_sensing,
                    "energy_penalty": move_breakdown["top_energy_penalty"],
                    "switching_time": availability.switching_time,
                    "switching_energy": availability.switching_energy,
                    "comm_channel_correlation": validity_row["comm_channel_correlation"],
                    "sensing_channel_correlation": validity_row["sensing_channel_correlation"],
                }
                protocol_rows.append(row)
                wallclock_rows.append({**row, **wallclock_to_row(move_wall)})
                reward_rows.append({**row, **move_breakdown})
                per_protocol_results[protocol] = row
            protocol_rows.append(
                {
                    **identity_keys(record),
                    "duration": int(duration),
                    "protocol": "protocol_delta_partial_minus_blackout",
                    "is_official_duration": int(duration) in set(config.top_duration_choices),
                    "duration_valid": bool(validity_row["is_valid"]),
                    "delta_top_reward": per_protocol_results["partial_service_survivors_adaptive"]["delta_top_reward"]
                    - per_protocol_results["global_blackout"]["delta_top_reward"],
                    "delta_U_active": float(record["move"].active_utility - record["stay"].active_utility),
                    "num_survivors": availability.num_survivors,
                    "num_moving": availability.num_moving,
                    "survivor_fraction": availability.survivor_fraction,
                }
            )
            fixed_adaptive_rows.append(
                {
                    **identity_keys(record),
                    "duration": int(duration),
                    "delta_top_fixed": per_protocol_results["partial_service_survivors_fixed"]["delta_top_reward"],
                    "delta_top_adaptive": per_protocol_results["partial_service_survivors_adaptive"]["delta_top_reward"],
                    "adaptive_minus_fixed": per_protocol_results["partial_service_survivors_adaptive"]["delta_top_reward"]
                    - per_protocol_results["partial_service_survivors_fixed"]["delta_top_reward"],
                }
            )
            legacy_rows.append(
                {
                    **identity_keys(record),
                    "duration": int(duration),
                    "legacy_scaled_composite_delta_top": legacy_delta,
                    "corrected_wallclock_delta_top": per_protocol_results["partial_service_survivors_adaptive"]["delta_top_reward"],
                    "difference_corrected_minus_legacy": per_protocol_results["partial_service_survivors_adaptive"]["delta_top_reward"] - legacy_delta,
                }
            )
        survivor_rows.append(survivor_quality_row(record, switch_by_mode["partial_service_survivors_adaptive"], availability))

    duration_rows = summarize_by_duration(protocol_rows, config)
    moving_rows = summarize_by_moving_fraction(protocol_rows, config)
    summary = summarize_decision(protocol_rows, config)
    write_csv(run_dir / "protocol_comparison.csv", protocol_rows)
    write_csv(run_dir / "partial_service_action_metrics.csv", action_rows)
    write_csv(run_dir / "switching_phase_metrics.csv", switch_rows)
    write_csv(run_dir / "wallclock_metrics.csv", wallclock_rows)
    write_csv(run_dir / "top_reward_breakdown.csv", reward_rows)
    write_csv(run_dir / "duration_validity.csv", validity_rows)
    write_csv(run_dir / "duration_ablation.csv", duration_rows)
    write_csv(run_dir / "moving_fraction_ablation.csv", moving_rows)
    write_csv(run_dir / "survivor_quality.csv", survivor_rows)
    write_csv(run_dir / "fixed_vs_adaptive_schedule.csv", fixed_adaptive_rows)
    write_csv(run_dir / "legacy_vs_wallclock_reward.csv", legacy_rows)
    write_csv(run_dir / "gate5_partial_service_summary.csv", [summary])
    write_report(run_dir / "gate5_partial_service_report.txt", summary, protocol_rows, duration_rows, moving_rows, survivor_rows, config)
    write_plots(run_dir, protocol_rows, duration_rows, moving_rows, survivor_rows, legacy_rows, validity_rows)
    print(f"[partial-service] wrote {run_dir}")
    print("[partial-service] " + json.dumps(summary, sort_keys=True))


def require_scientific_config(config: SystemConfig) -> None:
    expected = {
        "num_fa": 128,
        "num_active_ports_per_fa": 8,
        "num_active_ports": 1024,
        "num_candidate_ports": 96,
        "num_rb": 24,
        "num_users": 10,
        "num_objects": 6,
        "num_scene_scatterers": 32,
        "comm_paths_per_link": 6,
        "sensing_paths_per_link": 6,
    }
    for key, value in expected.items():
        if getattr(config, key) != value:
            raise ValueError(f"{key} must remain {value}")
    if config.fd_backend != "large_array_reduced_sdp":
        raise ValueError("fd_backend must remain large_array_reduced_sdp")


def identity_keys(record: dict[str, Any]) -> dict[str, Any]:
    move: Evaluation = record["move"]
    return {
        "scenario_id": record["scenario_id"],
        "action_id": record["action_id"],
        "search_family": move.candidate.search_family,
        "initialization_family": move.candidate.init_family,
    }


def action_summary_row(record: dict[str, Any], availability, config: SystemConfig) -> dict[str, Any]:
    return {
        **identity_keys(record),
        "num_survivors": availability.num_survivors,
        "num_moving": availability.num_moving,
        "survivor_fraction": availability.survivor_fraction,
        "moving_fraction": availability.num_moving / config.num_active_ports,
        "switching_time": availability.switching_time,
        "switching_energy": availability.switching_energy,
        "delta_U_active": float(record["move"].active_utility - record["stay"].active_utility),
    }


def compute_switch_phase(
    record: dict[str, Any],
    availability,
    config: SystemConfig,
    args: argparse.Namespace,
    *,
    scheduler_mode: str,
):
    if availability.switching_time <= 0.0 or availability.num_survivors == 0:
        return zero_switching_phase_metrics(config, availability.switching_time)
    scenario: Scenario = record["scenario"]
    channel = generate_wideband_nearfield_channel(
        availability.survivor_coordinates,
        scenario.user_positions,
        scenario.object_positions,
        config,
        scatterer_positions_comm=scenario.scatterer_positions_comm,
        scatterer_positions_sensing=scenario.scatterer_positions_sensing,
        scatterer_gains_comm=scenario.scatterer_gains_comm,
        scatterer_gains_sensing=scenario.scatterer_gains_sensing,
        random_seed=scenario.channel_seed,
    )
    if scheduler_mode == "fixed_reference_schedule":
        schedule = record["stay"].schedule
    else:
        csi = extract_csi_summary_features(
            channel.h,
            channel.a,
            config.noise_power_comm,
            config.noise_power_sensing,
            config.reference_power,
            config.epsilon,
        )
        schedule = HeuristicCSIAwareScheduler(config).schedule(
            csi,
            q_buf=scenario.queue_lengths,
            rate_violation=np.zeros(config.num_users, dtype=float),
            sensing_history=np.zeros(config.num_objects, dtype=float),
        )
    schedule.validate(config)
    fd = solve_fd_reduced_sdp(
        channel,
        schedule,
        config,
        gamma_min=args.gamma_min,
        materialize_dense=False,
    )
    return switching_phase_metrics_from_fd(
        channel=channel,
        schedule=schedule,
        fd_result=fd,
        config=config,
        service_duration=availability.switching_time,
        data_duty_factor=config.switching_phase_data_fraction,
    )


def wallclock_for_evaluation(
    evaluation: Evaluation,
    switch_phase,
    scenario: Scenario,
    config: SystemConfig,
    duration: int,
    *,
    tau_sw: float,
):
    post_slack = float(np.sum(np.maximum(evaluation.fd_result.xi, 0.0)))
    wall = compute_wallclock_cycle_metrics(
        switching_phase=switch_phase,
        post_metrics=[evaluation.metric] * int(duration),
        post_qos_residuals=[post_slack] * int(duration),
        duration=int(duration),
        tau_sw=float(tau_sw),
        queue_start=scenario.queue_lengths,
        rate_min=scenario.rate_min,
        config=config,
    )
    reward, breakdown = compute_top_reward_from_wallclock_metrics(
        wall,
        switching_energy=evaluation.switching["e_sw"],
        config=config,
    )
    return wall, reward, breakdown


def validity_for_record(record: dict[str, Any], availability, config: SystemConfig, args: argparse.Namespace, duration: int):
    scenario: Scenario = record["scenario"]
    cycle = availability.switching_time + int(duration) * (config.pilot_time + config.data_time)
    user_vel = np.tile(np.asarray([args.user_speed_mps, 0.0, 0.0]), (config.num_users, 1))
    obj_vel = np.tile(np.asarray([args.target_speed_mps, 0.0, 0.0]), (config.num_objects, 1))
    end_users = scenario.user_positions + cycle * user_vel
    end_objects = scenario.object_positions + cycle * obj_vel
    start = record["move"].channel
    end = generate_wideband_nearfield_channel(
        availability.post_coordinates,
        end_users,
        end_objects,
        config,
        scatterer_positions_comm=scenario.scatterer_positions_comm,
        scatterer_positions_sensing=scenario.scatterer_positions_sensing,
        scatterer_gains_comm=scenario.scatterer_gains_comm,
        scatterer_gains_sensing=scenario.scatterer_gains_sensing,
        random_seed=scenario.channel_seed,
    )
    return duration_validity_metrics(
        duration=duration,
        tau_sw=availability.switching_time,
        user_positions=scenario.user_positions,
        object_positions=scenario.object_positions,
        user_velocities=user_vel,
        object_velocities=obj_vel,
        comm_channel_correlation=channel_correlation(start.h, end.h),
        sensing_channel_correlation=channel_correlation(start.a, end.a),
        config=config,
    )


def channel_correlation(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=complex).ravel()
    b = np.asarray(second, dtype=complex).ravel()
    return float(abs(np.vdot(a, b)) / max(np.linalg.norm(a) * np.linalg.norm(b), 1.0e-30))


def duration_validity_to_row(metric) -> dict[str, Any]:
    return {
        "cycle_duration": metric.cycle_duration,
        "max_user_displacement": metric.max_user_displacement,
        "max_target_displacement": metric.max_target_displacement,
        "displacement_wavelengths": metric.displacement_wavelengths,
        "displacement_range_fraction": metric.displacement_range_fraction,
        "comm_channel_correlation": metric.comm_channel_correlation,
        "sensing_channel_correlation": metric.sensing_channel_correlation,
        "is_valid": metric.is_valid,
        "invalidity_reason": metric.invalidity_reason,
    }


def switching_phase_row(record: dict[str, Any], availability, mode: str, phase) -> dict[str, Any]:
    return {
        **identity_keys(record),
        "switching_protocol": mode,
        "num_survivors": availability.num_survivors,
        "num_moving": availability.num_moving,
        "survivor_fraction": availability.survivor_fraction,
        "switching_time": availability.switching_time,
        "switching_energy": availability.switching_energy,
        "switching_fd_backend": phase.fd_backend,
        "switching_fd_status": phase.fd_status,
        "switching_fd_dimension": phase.fd_dimension,
        "switching_fd_solve_time": phase.fd_solve_time,
        "switching_fd_objective": phase.fd_objective,
        "switching_fd_slack": phase.fd_slack,
        "switching_fd_power_used": phase.fd_power_used,
        "switching_fd_fallback_reason": phase.fd_fallback_reason,
        "switch_rate_sum": float(np.sum(phase.rate_per_user)),
        "switch_sensing_score": phase.sensing_score,
    }


def wallclock_to_row(wall) -> dict[str, Any]:
    return {
        "cycle_duration": wall.cycle_duration,
        "switching_service_sum": float(np.sum(wall.switching_service)),
        "post_service_sum": float(np.sum(wall.post_service)),
        "service_total_sum": float(np.sum(wall.service_total)),
        "switching_sensing": wall.switching_sensing,
        "post_sensing": wall.post_sensing,
        "arrivals_sum": float(np.sum(wall.arrivals)),
        "served_sum": float(np.sum(wall.served)),
        "ending_queue_sum": float(np.sum(wall.ending_queues)),
        "slack_wallclock": wall.slack_wallclock,
    }


def survivor_quality_row(record: dict[str, Any], phase, availability) -> dict[str, Any]:
    stay_rate = float(np.sum(record["stay"].metric.rate_per_user))
    stay_sensing = float(record["stay"].metric.sensing_score)
    return {
        **identity_keys(record),
        "num_survivors": availability.num_survivors,
        "num_moving": availability.num_moving,
        "survivor_fraction": availability.survivor_fraction,
        "survivor_comm_rate_ratio": float(np.sum(phase.rate_per_user)) / max(stay_rate, 1.0e-30),
        "survivor_sensing_ratio": phase.sensing_score / max(stay_sensing, 1.0e-30),
        "movement_distance": float(record["move"].switching["total_distance"]),
    }


def summarize_by_duration(rows: list[dict[str, Any]], config: SystemConfig) -> list[dict[str, Any]]:
    out = []
    for protocol in sorted({row["protocol"] for row in rows if not row["protocol"].startswith("protocol_delta")}):
        for duration in config.diagnostic_duration_choices:
            group = [row for row in rows if row["protocol"] == protocol and int(row["duration"]) == int(duration)]
            if group:
                out.append(summary_row(group, {"protocol": protocol, "duration": int(duration)}))
    return out


def summarize_by_moving_fraction(rows: list[dict[str, Any]], config: SystemConfig) -> list[dict[str, Any]]:
    bins = [(1, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, config.num_active_ports)]
    out = []
    official = [row for row in rows if row["protocol"] == "partial_service_survivors_adaptive" and row["is_official_duration"]]
    for low, high in bins:
        group = [row for row in official if low <= int(row["num_moving"]) <= high]
        if group:
            out.append(summary_row(group, {"moving_elements_bin": f"{low}-{high}"}))
    return out


def summary_row(group: list[dict[str, Any]], prefix: dict[str, Any]) -> dict[str, Any]:
    deltas = np.asarray([float(row["delta_top_reward"]) for row in group], dtype=float)
    valid = np.asarray([bool(row["duration_valid"]) for row in group], dtype=bool)
    tol = 2.5e-6
    return {
        **prefix,
        "actions": len(group),
        "positive_net_fraction": float(np.mean(deltas > tol)),
        "negative_net_fraction": float(np.mean(deltas < -tol)),
        "best_delta_top_reward": float(np.max(deltas)),
        "median_delta_top_reward": float(np.median(deltas)),
        "dynamically_valid_fraction": float(np.mean(valid)),
        "mean_survivor_fraction": float(np.mean([float(row["survivor_fraction"]) for row in group])),
        "mean_switching_service": float(np.mean([float(row["switching_phase_comm_service_sum"]) for row in group])),
        "mean_wallclock_sensing": float(np.mean([float(row["wallclock_sensing"]) for row in group])),
        "mean_queue_end_sum": float(np.mean([float(row["queue_end_sum"]) for row in group])),
    }


def summarize_decision(rows: list[dict[str, Any]], config: SystemConfig) -> dict[str, Any]:
    official = [row for row in rows if row["is_official_duration"] and row["duration_valid"]]
    gb = [row for row in official if row["protocol"] == "global_blackout"]
    ps = [row for row in official if row["protocol"] == "partial_service_survivors_adaptive"]
    tol = 2.5e-6
    ps_deltas = np.asarray([float(row["delta_top_reward"]) for row in ps], dtype=float)
    gb_deltas = np.asarray([float(row["delta_top_reward"]) for row in gb], dtype=float)
    pos_ps = float(np.mean(ps_deltas > tol)) if ps_deltas.size else 0.0
    neg_ps = float(np.mean(ps_deltas < -tol)) if ps_deltas.size else 0.0
    if pos_ps > 0.0 and neg_ps > 0.0:
        outcome = "P1"
    elif pos_ps == 0.0:
        outcome = "P2"
    elif pos_ps > 0.95 and neg_ps == 0.0:
        outcome = "P3"
    else:
        outcome = "P4"
    return {
        "actions_evaluated": len({row["action_id"] for row in rows}),
        "official_duration_choices": json.dumps(list(config.top_duration_choices)),
        "diagnostic_duration_choices": json.dumps(list(config.diagnostic_duration_choices)),
        "global_blackout_positive_net_fraction": float(np.mean(gb_deltas > tol)) if gb_deltas.size else 0.0,
        "partial_service_positive_net_fraction": pos_ps,
        "partial_service_negative_net_fraction": neg_ps,
        "partial_service_best_delta_top_reward": float(np.max(ps_deltas)) if ps_deltas.size else math.nan,
        "partial_service_median_delta_top_reward": float(np.median(ps_deltas)) if ps_deltas.size else math.nan,
        "valid_official_rows": len(ps),
        "final_outcome": outcome,
        "training_resumed": False,
        "progressive_activation_positive_net_fraction": "not_implemented",
    }


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]], duration_rows: list[dict[str, Any]], moving_rows: list[dict[str, Any]], survivor_rows: list[dict[str, Any]], config: SystemConfig) -> None:
    ps = [row for row in rows if row["protocol"] == "partial_service_survivors_adaptive"]
    gb = [row for row in rows if row["protocol"] == "global_blackout"]
    best_ps = max(ps, key=lambda row: float(row["delta_top_reward"])) if ps else {}
    lines = [
        "Gate-5 partial-service duration report",
        "",
        f"Final outcome: {summary['final_outcome']}",
        f"Training resumed: {summary['training_resumed']}",
        f"Actions evaluated: {summary['actions_evaluated']}",
        f"Official durations: {summary['official_duration_choices']}",
        "",
        "Partial-service protocol:",
        "Survivors are matched active elements whose old and new candidate indices are equal under per-FA Hungarian matching. Moving elements are unavailable during tau_sw. Survivor elements serve using a survivor-array near-field channel, Layer-2 scheduling, and reduced FD.",
        "",
        f"Global blackout positive-net fraction: {summary['global_blackout_positive_net_fraction']}",
        f"Partial-service positive-net fraction: {summary['partial_service_positive_net_fraction']}",
        f"Partial-service negative-net fraction: {summary['partial_service_negative_net_fraction']}",
        f"Partial-service best delta top reward: {summary['partial_service_best_delta_top_reward']}",
        f"Best partial-service row: {json.dumps(best_ps, indent=2)}",
        "",
        "Duration summary:",
        json.dumps(duration_rows[:12], indent=2),
        "",
        "Moving fraction summary:",
        json.dumps(moving_rows, indent=2),
        "",
        "Survivor quality:",
        f"Median comm ratio={np.median(finite_array([row['survivor_comm_rate_ratio'] for row in survivor_rows])) if survivor_rows else math.nan}",
        f"Median sensing ratio={np.median(finite_array([row['survivor_sensing_ratio'] for row in survivor_rows])) if survivor_rows else math.nan}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(run_dir: Path, rows: list[dict[str, Any]], duration_rows: list[dict[str, Any]], moving_rows: list[dict[str, Any]], survivor_rows: list[dict[str, Any]], legacy_rows: list[dict[str, Any]], validity_rows: list[dict[str, Any]]) -> None:
    gb = [row for row in rows if row["protocol"] == "global_blackout"]
    ps = [row for row in rows if row["protocol"] == "partial_service_survivors_adaptive"]
    write_manual_scatter_svg(
        run_dir / "delta_top_global_blackout_vs_partial_service.svg",
        np.asarray([float(row["delta_top_reward"]) for row in gb], dtype=float),
        np.asarray([float(row["delta_top_reward"]) for row in ps], dtype=float),
        "global blackout delta top reward",
        "partial service delta top reward",
    )
    plot_hist(run_dir / "delta_top_reward_histogram_global_blackout.svg", [row["delta_top_reward"] for row in gb], "delta_top_reward_global_blackout")
    plot_hist(run_dir / "delta_top_reward_histogram_partial_service.svg", [row["delta_top_reward"] for row in ps], "delta_top_reward_partial_service")
    plot_line(run_dir / "positive_net_fraction_vs_duration.svg", [row for row in duration_rows if row["protocol"] == "partial_service_survivors_adaptive"], "duration", "positive_net_fraction")
    plot_line(run_dir / "best_delta_top_reward_vs_duration.svg", [row for row in duration_rows if row["protocol"] == "partial_service_survivors_adaptive"], "duration", "best_delta_top_reward")
    plot_line(run_dir / "dynamically_valid_fraction_vs_duration.svg", [row for row in duration_rows if row["protocol"] == "partial_service_survivors_adaptive"], "duration", "dynamically_valid_fraction")
    plot_line(run_dir / "positive_net_fraction_vs_moving_elements.svg", moving_rows, "mean_survivor_fraction", "positive_net_fraction")
    plot_scatter(run_dir / "positive_net_fraction_vs_survivor_fraction.svg", moving_rows, "mean_survivor_fraction", "positive_net_fraction")
    plot_scatter(run_dir / "survivor_comm_ratio_vs_survivor_fraction.svg", survivor_rows, "survivor_fraction", "survivor_comm_rate_ratio")
    plot_scatter(run_dir / "survivor_sensing_ratio_vs_survivor_fraction.svg", survivor_rows, "survivor_fraction", "survivor_sensing_ratio")
    plot_scatter(run_dir / "delta_top_reward_vs_switching_time.svg", ps, "switching_time", "delta_top_reward")
    plot_scatter(run_dir / "delta_top_reward_vs_moved_element_count.svg", ps, "num_moving", "delta_top_reward")
    plot_scatter(run_dir / "legacy_reward_vs_corrected_wallclock_reward.svg", legacy_rows, "legacy_scaled_composite_delta_top", "corrected_wallclock_delta_top")
    plot_scatter(run_dir / "wallclock_sensing_vs_rate_violation.svg", ps, "rate_violation_sum", "wallclock_sensing")
    plot_line(run_dir / "comm_channel_correlation_vs_duration.svg", aggregate_validity(validity_rows, "comm_channel_correlation"), "duration", "mean_value")
    plot_line(run_dir / "sensing_channel_correlation_vs_duration.svg", aggregate_validity(validity_rows, "sensing_channel_correlation"), "duration", "mean_value")


def aggregate_validity(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    out = []
    for duration in sorted({int(row["duration"]) for row in rows}):
        vals = [float(row[key]) for row in rows if int(row["duration"]) == duration]
        out.append({"duration": duration, "mean_value": float(np.mean(vals))})
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
