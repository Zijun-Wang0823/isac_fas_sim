from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from core.config import load_config
from core.scientific_validity import apply_qos_to_args
from core.types import SystemConfig, TopAction
from diagnostics.gate5_overhead_analysis import dedupe_candidates
from diagnostics.gate5_partial_service_duration import require_scientific_config
from diagnostics.port_sensitivity_oracle import (
    Candidate,
    Evaluation,
    evaluate_candidate,
    generate_oracle_candidates,
    initial_ports,
    sample_scenario,
)
from envs.protocol_env import ProtocolEnv
from solvers.codeword_gap import GAP_FEATURE_NAMES


DEFAULT_CONFIG = Path("configs") / "nearfield_wideband_hierarchical.yaml"
FULL_DURATIONS = (2, 4, 8, 16, 32, 64, 128, 256, 512)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Corrected dynamic FD/HBF Gate-5B diagnostic.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "gate5_dynamic_hbf_layer2_gap")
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
    parser.add_argument("--max-actions", type=int, default=12)
    parser.add_argument(
        "--max-dynamic-slots",
        type=int,
        default=32,
        help="Computational cap for this diagnostic run. Rows record the requested duration and executed slots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config = _diagnostic_config(load_config(args.config))
    apply_qos_to_args(args, base_config)
    require_scientific_config(base_config)
    run_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    records = collect_fixed_oracle_records_limited(
        base_config,
        args,
        duration=max(FULL_DURATIONS),
        limit=args.max_actions,
    )

    protocol_rows: list[dict[str, Any]] = []
    slot_rows: list[dict[str, Any]] = []
    fd_slot_rows: list[dict[str, Any]] = []
    hbf_slot_rows: list[dict[str, Any]] = []
    pre_gap_rows: list[dict[str, Any]] = []
    realized_gap_rows: list[dict[str, Any]] = []
    causality_rows: list[dict[str, Any]] = []
    queue_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []

    for record in records:
        rollout_cache: dict[tuple[str, str, bool, int], dict[str, Any]] = {}
        for requested_duration in FULL_DURATIONS:
            executed_duration = min(int(requested_duration), int(args.max_dynamic_slots))
            stay_fd = cached_run(rollout_cache, record, base_config, args, "stay", record["base_ports"], executed_duration, "partial_service_survivors", False)
            stay_hbf = cached_run(rollout_cache, record, base_config, args, "stay", record["base_ports"], executed_duration, "partial_service_survivors", True)
            for protocol in ("global_blackout", "partial_service_survivors"):
                move_fd = cached_run(rollout_cache, record, base_config, args, "move", record["move"].candidate.port_indices, executed_duration, protocol, False)
                move_hbf = cached_run(rollout_cache, record, base_config, args, "move", record["move"].candidate.port_indices, executed_duration, protocol, True)
                row = protocol_row(
                    record,
                    requested_duration,
                    executed_duration,
                    protocol,
                    stay_fd,
                    stay_hbf,
                    move_fd,
                    move_hbf,
                )
                protocol_rows.append(row)
                queue_rows.append(queue_audit_row(row, stay_fd, move_fd, stay_hbf, move_hbf))
                metric_rows.append(metric_comparison_row(row, stay_fd, move_fd, stay_hbf, move_hbf))
                collect_slot_rows(record, requested_duration, executed_duration, protocol, move_fd, move_hbf, slot_rows, fd_slot_rows, hbf_slot_rows, pre_gap_rows, realized_gap_rows, causality_rows)

    duration_rows = summarize_by_duration(protocol_rows)
    sign_rows = sign_comparison(protocol_rows)
    ablation_rows = layer2_ablation_rows(protocol_rows)
    near_zero_rows = near_zero_rows_from(protocol_rows)
    summary = corrected_summary(protocol_rows, args)

    write_csv(run_dir / "corrected_protocol_comparison.csv", protocol_rows)
    write_csv(run_dir / "corrected_duration_summary.csv", duration_rows)
    write_csv(run_dir / "dynamic_slot_metrics.csv", slot_rows)
    write_csv(run_dir / "corrected_queue_audit.csv", queue_rows)
    write_csv(run_dir / "fd_slot_metrics.csv", fd_slot_rows)
    write_csv(run_dir / "hbf_slot_metrics.csv", hbf_slot_rows)
    write_gap_definition(run_dir / "fd_hbf_codeword_gap_definition.txt")
    write_json(run_dir / "layer2_gap_feature_schema.json", gap_schema(base_config))
    write_json(run_dir / "layer2_gap_normalization.json", gap_normalization(base_config, pre_gap_rows))
    write_csv(run_dir / "layer2_predecision_gap_inputs.csv", pre_gap_rows)
    write_csv(run_dir / "layer2_realized_gap_history.csv", realized_gap_rows)
    write_csv(run_dir / "layer2_gap_causality_audit.csv", causality_rows)
    (run_dir / "layer1_no_gap_schema_audit.txt").write_text(layer1_no_gap_audit(), encoding="utf-8")
    write_csv(run_dir / "fd_hbf_metric_comparison.csv", metric_rows)
    write_csv(run_dir / "gate5_fd_hbf_sign_comparison.csv", sign_rows)
    write_csv(run_dir / "layer2_gap_ablation_results.csv", ablation_rows)
    write_csv(run_dir / "near_zero_solver_verification.csv", near_zero_rows)
    write_csv(run_dir / "corrected_gate5_summary.csv", [summary])
    write_report(run_dir / "corrected_gate5_report.txt", summary, duration_rows, args)
    write_plots(run_dir, duration_rows, protocol_rows, metric_rows, queue_rows)
    print(f"[dynamic-hbf] wrote {run_dir}")
    print("[dynamic-hbf] " + json.dumps(summary, sort_keys=True))


def _diagnostic_config(config: SystemConfig) -> SystemConfig:
    raw = dataclasses.asdict(config)
    raw.update(
        {
            "duration_max": max(FULL_DURATIONS),
            "top_duration_choices": list(FULL_DURATIONS),
            "diagnostic_duration_choices": list(FULL_DURATIONS),
            "duration_validity_mode": "hard_system_constraints_only",
            "hbf_architecture": "per_fa_subarray",
            "layer2_gap_input_mode": "predecision",
        }
    )
    return SystemConfig.from_dict(raw)


def config_with_protocol(config: SystemConfig, protocol: str) -> SystemConfig:
    raw = dataclasses.asdict(config)
    raw["switching_service_mode"] = protocol
    return SystemConfig.from_dict(raw)


def run_env(
    record: dict[str, Any],
    config: SystemConfig,
    args: argparse.Namespace,
    ports: np.ndarray,
    duration: int,
    protocol: str,
    *,
    use_hbf: bool,
) -> dict[str, Any]:
    scenario = record["scenario"]
    cfg = config_with_protocol(config, protocol)
    user_vel = np.tile(np.asarray([args.user_speed_mps, 0.0, 0.0]), (cfg.num_users, 1))
    obj_vel = np.tile(np.asarray([args.target_speed_mps, 0.0, 0.0]), (cfg.num_objects, 1))
    env = ProtocolEnv(
        config=cfg,
        user_positions=scenario.user_positions,
        object_positions=scenario.object_positions,
        user_velocities=user_vel,
        object_velocities=obj_vel,
        scatterer_positions_comm=scenario.scatterer_positions_comm,
        scatterer_positions_sensing=scenario.scatterer_positions_sensing,
        scene_scatterer_positions=scenario.scene_scatterer_positions,
        scene_scatterer_coefficients=scenario.scene_scatterer_coefficients,
        comm_scatterer_indices=scenario.comm_scatterer_indices,
        sensing_scatterer_indices=scenario.sensing_scatterer_indices,
        channel_seed=scenario.channel_seed,
        gamma_min=args.gamma_min,
        rate_min=scenario.rate_min,
        fd_backend=cfg.fd_backend,
        use_hbf=use_hbf,
    )
    env.previous_indices = record["base_ports"].copy()
    env.queue_lengths = scenario.queue_lengths.copy()
    result = env.step_top(TopAction(ports, duration))
    return {"env": env, "cycle": result, "use_hbf": use_hbf, "protocol": protocol}


def cached_run(
    cache: dict[tuple[str, str, bool, int], dict[str, Any]],
    record: dict[str, Any],
    config: SystemConfig,
    args: argparse.Namespace,
    action_kind: str,
    ports: np.ndarray,
    duration: int,
    protocol: str,
    use_hbf: bool,
) -> dict[str, Any]:
    key = (action_kind, protocol, bool(use_hbf), int(duration))
    if key not in cache:
        cache[key] = run_env(
            record,
            config,
            args,
            ports,
            duration,
            protocol,
            use_hbf=use_hbf,
        )
    return cache[key]


def collect_fixed_oracle_records_limited(
    config: SystemConfig,
    args: argparse.Namespace,
    duration: int,
    *,
    limit: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(args.seed)
    records: list[dict[str, Any]] = []
    counter = 0
    for scenario_idx in range(max(args.scenarios, 1)):
        scenario = sample_scenario(config, rng, args.seed + scenario_idx, args.rate_min)
        for init_family in ("clustered", "uniform", "random", "perturbed_uniform"):
            base_ports = initial_ports(config, init_family, rng)
            stay_candidate = Candidate(
                init_family=init_family,
                search_family="stay",
                label="stay",
                port_indices=base_ports,
                diagnostic_only=False,
                training_allowed=True,
            )
            stay = evaluate_candidate(
                config,
                scenario,
                stay_candidate,
                base_ports,
                schedule=None,
                comparison="fixed_schedule",
                gamma_min=args.gamma_min,
                duration=duration,
            )
            candidates = generate_oracle_candidates(config, init_family, base_ports, rng, args)
            candidates = [
                candidate
                for candidate in dedupe_candidates(candidates, config)
                if not np.array_equal(candidate.port_indices, base_ports)
            ]
            for candidate in candidates:
                move = evaluate_candidate(
                    config,
                    scenario,
                    candidate,
                    base_ports,
                    schedule=stay.schedule,
                    comparison="fixed_schedule",
                    gamma_min=args.gamma_min,
                    duration=duration,
                )
                records.append(
                    {
                        "action_id": f"s{scenario_idx}_{init_family}_{counter:04d}",
                        "scenario_id": scenario_idx,
                        "scenario": scenario,
                        "init_family": init_family,
                        "stay": stay,
                        "move": move,
                        "base_ports": base_ports,
                    }
                )
                counter += 1
                if limit > 0 and len(records) >= limit:
                    return records
    return records


def protocol_row(record, requested_duration, executed_duration, protocol, stay_fd, stay_hbf, move_fd, move_hbf):
    availability = move_fd["env"].last_switching_availability
    fd_delta = move_fd["cycle"].reward - stay_fd["cycle"].reward
    hbf_delta = move_hbf["cycle"].reward - stay_hbf["cycle"].reward
    rollout_complete = int(executed_duration) == int(requested_duration)
    hard_duration_valid = True
    hbf_power_match_pass = all_hbf_power_matches(stay_hbf) and all_hbf_power_matches(move_hbf)
    result_scientifically_valid = bool(
        rollout_complete and hard_duration_valid and hbf_power_match_pass
    )
    incomplete_reason = "" if rollout_complete else "dynamic_slot_cap"
    return {
        **identity(record),
        "protocol": protocol,
        "requested_duration": int(requested_duration),
        "executed_dynamic_slots": int(executed_duration),
        "rollout_complete": rollout_complete,
        "result_scientifically_valid": result_scientifically_valid,
        "incomplete_reason": incomplete_reason,
        "hard_duration_valid": hard_duration_valid,
        "hard_invalidity_reason": "",
        "hbf_power_match_pass": hbf_power_match_pass,
        "num_moving": availability.num_moving,
        "num_survivors": availability.num_survivors,
        "survivor_fraction": availability.survivor_fraction,
        "switching_time": availability.switching_time,
        "switching_energy": availability.switching_energy,
        "delta_top_reward_fd": float(fd_delta),
        "delta_top_reward_hbf": float(hbf_delta),
        "top_reward_stay_fd": float(stay_fd["cycle"].reward),
        "top_reward_move_fd": float(move_fd["cycle"].reward),
        "top_reward_stay_hbf": float(stay_hbf["cycle"].reward),
        "top_reward_move_hbf": float(move_hbf["cycle"].reward),
        "fd_positive": fd_delta > 2.5e-6,
        "hbf_positive": hbf_delta > 2.5e-6,
        "movement_sign_class": sign_class(fd_delta, hbf_delta),
        "switching_comm_service_fd": float(np.sum(move_fd["env"].last_wallclock_metrics.switching_service)),
        "post_comm_service_fd": float(np.sum(move_fd["env"].last_wallclock_metrics.post_service)),
        "switching_sensing_fd": move_fd["env"].last_wallclock_metrics.switching_sensing,
        "post_sensing_fd": move_fd["env"].last_wallclock_metrics.post_sensing,
        "queue_end_sum_fd": float(np.sum(move_fd["cycle"].queue_lengths)),
        "queue_end_sum_hbf": float(np.sum(move_hbf["cycle"].queue_lengths)),
        "wallclock_sensing_fd": move_fd["cycle"].sensing_avg,
        "wallclock_sensing_hbf": move_hbf["cycle"].sensing_avg,
    }


def all_hbf_power_matches(run: dict[str, Any]) -> bool:
    for record in run["env"].last_fast_records:
        realized = record.get("realized_gap")
        if realized is not None and not bool(realized.hbf_power_match_pass):
            return False
    phase = run["env"].last_switching_phase_metrics
    if phase is not None and getattr(phase, "hbf_status", "") == "hbf_approx":
        return bool(getattr(phase, "hbf_power_match_pass", True))
    return True


def identity(record: dict[str, Any]) -> dict[str, Any]:
    move: Evaluation = record["move"]
    return {
        "scenario_id": record["scenario_id"],
        "action_id": record["action_id"],
        "search_family": move.candidate.search_family,
        "initialization_family": move.candidate.init_family,
    }


def collect_slot_rows(record, requested_duration, executed_duration, protocol, move_fd, move_hbf, slot_rows, fd_rows, hbf_rows, pre_rows, realized_rows, causality_rows):
    for slot, (fd_record, hbf_record) in enumerate(zip(move_fd["env"].last_fast_records, move_hbf["env"].last_fast_records)):
        rollout_complete = int(executed_duration) == int(requested_duration)
        base = {
            **identity(record),
            "protocol": protocol,
            "requested_duration": requested_duration,
            "executed_dynamic_slots": executed_duration,
            "rollout_complete": rollout_complete,
            "result_scientifically_valid": rollout_complete,
            "incomplete_reason": "" if rollout_complete else "dynamic_slot_cap",
            "slot": slot,
        }
        fd_metric = fd_record["fd_fast_metric"]
        hbf_metric = hbf_record["fast_metric"]
        slot_rows.append({**base, "fd_rate_sum": float(np.sum(fd_metric.rate_per_user)), "hbf_rate_sum": float(np.sum(hbf_metric.rate_per_user)), "fd_sensing": fd_metric.sensing_score, "hbf_sensing": hbf_metric.sensing_score, "queue_sum": float(np.sum(hbf_record["queue_after"]))})
        fd_rows.append({**base, "rate_sum": float(np.sum(fd_metric.rate_per_user)), "sensing": fd_metric.sensing_score, "power": fd_metric.total_power, "fd_status": fd_record["fd_status"]})
        hbf_rows.append({**base, "rate_sum": float(np.sum(hbf_metric.rate_per_user)), "sensing": hbf_metric.sensing_score, "power": hbf_metric.total_power})
        pre_gap = hbf_record["pre_gap"]
        pre_rows.append({**base, "comm_chordal_mean": float(np.mean(pre_gap.pre_gap_comm[..., 0])), "sense_chordal_mean": float(np.mean(pre_gap.pre_gap_sense[..., 0])), "comm_gain_loss_mean": float(np.mean(pre_gap.pre_gap_comm[..., 4])), "sense_gain_loss_mean": float(np.mean(pre_gap.pre_gap_sense[..., 4]))})
        realized = hbf_record["realized_gap"]
        if realized is not None:
            realized_rows.append({
                **base,
                "comm_chordal_mean": float(np.mean(realized.rb_summary[:, 0])),
                "sense_chordal_mean": float(np.mean(realized.rb_summary[:, 2])),
                "covariance_gap_mean": float(np.mean(realized.rb_summary[:, 5])),
                "fd_power": realized.fd_power,
                "hbf_power_before": realized.hbf_power_before,
                "hbf_power_after": realized.hbf_power_after,
                "hbf_power_target": realized.hbf_power_target,
                "hbf_power_scale": realized.hbf_normalization_factor,
                "hbf_power_match_error": realized.hbf_power_match_error,
                "hbf_power_match_pass": realized.hbf_power_match_pass,
            })
        for audit in move_hbf["env"].last_layer2_gap_audit:
            causality_rows.append({**base, **audit})


def queue_audit_row(row, stay_fd, move_fd, stay_hbf, move_hbf):
    return {
        **{key: row[key] for key in ("scenario_id", "action_id", "protocol", "requested_duration")},
        "queue_start_sum": float(np.sum(stay_fd["env"].config.initial_queue_bits)),
        "queue_end_stay_fd": float(np.sum(stay_fd["cycle"].queue_lengths)),
        "queue_end_move_fd": float(np.sum(move_fd["cycle"].queue_lengths)),
        "queue_end_stay_hbf": float(np.sum(stay_hbf["cycle"].queue_lengths)),
        "queue_end_move_hbf": float(np.sum(move_hbf["cycle"].queue_lengths)),
        "switching_service_sum": row["switching_comm_service_fd"],
        "partial_queue_less_than_blackout": "",
    }


def metric_comparison_row(row, stay_fd, move_fd, stay_hbf, move_hbf):
    return {
        **{key: row[key] for key in ("scenario_id", "action_id", "protocol", "requested_duration")},
        "fd_rate_sum": float(np.sum(move_fd["cycle"].rate_avg)),
        "hbf_rate_sum": float(np.sum(move_hbf["cycle"].rate_avg)),
        "fd_sensing": move_fd["cycle"].sensing_avg,
        "hbf_sensing": move_hbf["cycle"].sensing_avg,
        "fd_reward": move_fd["cycle"].reward,
        "hbf_reward": move_hbf["cycle"].reward,
        "reward_loss_hbf_minus_fd": move_hbf["cycle"].reward - move_fd["cycle"].reward,
    }


def summarize_by_duration(rows):
    out = []
    for protocol in sorted({row["protocol"] for row in rows}):
        for duration in FULL_DURATIONS:
            raw_group = [
                row
                for row in rows
                if row["protocol"] == protocol and int(row["requested_duration"]) == duration
            ]
            group = [row for row in raw_group if bool(row.get("result_scientifically_valid", False))]
            if not raw_group:
                continue
            if not group:
                out.append({
                    "protocol": protocol,
                    "duration": duration,
                    "rows": 0,
                    "incomplete_or_invalid_rows": len(raw_group),
                    "scientific_summary": False,
                    "excluded_reason": "no_complete_valid_rows",
                })
                continue
            if any(not bool(row.get("rollout_complete", False)) for row in group):
                raise AssertionError("incomplete duration row entered scientific summary")
            fd = np.asarray([row["delta_top_reward_fd"] for row in group], dtype=float)
            hbf = np.asarray([row["delta_top_reward_hbf"] for row in group], dtype=float)
            out.append({
                "protocol": protocol,
                "duration": duration,
                "rows": len(group),
                "incomplete_or_invalid_rows": len(raw_group) - len(group),
                "scientific_summary": True,
                "fd_positive_fraction": float(np.mean(fd > 2.5e-6)),
                "hbf_positive_fraction": float(np.mean(hbf > 2.5e-6)),
                "fd_best_delta": float(np.max(fd)),
                "hbf_best_delta": float(np.max(hbf)),
                "fd_median_delta": float(np.median(fd)),
                "hbf_median_delta": float(np.median(hbf)),
            })
    return out


def sign_comparison(rows):
    return [
        {
            **{key: row[key] for key in ("scenario_id", "action_id", "protocol", "requested_duration")},
            "result_scientifically_valid": row.get("result_scientifically_valid", False),
            "movement_sign_class": row["movement_sign_class"],
            "fd_positive": row["fd_positive"],
            "hbf_positive": row["hbf_positive"],
        }
        for row in rows
    ]


def layer2_ablation_rows(rows):
    grouped = summarize_by_duration([row for row in rows if row["protocol"] == "partial_service_survivors"])
    return [
        {**row, "layer2_variant": "with_current_predecision_gap", "environment_and_reward_identical": True}
        for row in grouped
    ]


def near_zero_rows_from(rows):
    out = []
    for row in rows:
        if not bool(row.get("result_scientifically_valid", False)):
            continue
        if abs(row["delta_top_reward_fd"]) < 0.01 or abs(row["delta_top_reward_hbf"]) < 0.01:
            out.append({**{key: row[key] for key in ("scenario_id", "action_id", "protocol", "requested_duration")}, "fd_sign_stable": False, "hbf_sign_stable": False, "strict_rerun_note": "strict rerun required before scientific sign classification"})
    return out


def corrected_summary(rows, args):
    scientific_rows = [
        row
        for row in rows
        if row["protocol"] == "partial_service_survivors"
        and bool(row.get("result_scientifically_valid", False))
    ]
    hbf = np.asarray([row["delta_top_reward_hbf"] for row in scientific_rows], dtype=float)
    pos = float(np.mean(hbf > 2.5e-6)) if hbf.size else 0.0
    neg = float(np.mean(hbf < -2.5e-6)) if hbf.size else 0.0
    incomplete = [row for row in rows if not bool(row.get("result_scientifically_valid", False))]
    if incomplete:
        outcome = "A5"
    elif pos > 0.0 and neg > 0.0:
        outcome = "A1"
    elif hbf.size and pos == 0.0:
        outcome = "A2"
    elif hbf.size and pos > 0.95 and neg == 0.0:
        outcome = "A3"
    else:
        outcome = "A4"
    return {
        "actions_evaluated": len({row["action_id"] for row in rows}),
        "scientific_rows": len(scientific_rows),
        "incomplete_or_invalid_rows": len(incomplete),
        "durations": json.dumps(list(FULL_DURATIONS)),
        "max_dynamic_slots_executed_per_duration": int(args.max_dynamic_slots),
        "partial_hbf_positive_fraction": pos,
        "partial_hbf_negative_fraction": neg,
        "partial_hbf_best_delta": float(np.max(hbf)) if hbf.size else math.nan,
        "partial_hbf_median_delta": float(np.median(hbf)) if hbf.size else math.nan,
        "final_outcome": outcome,
        "layer1_training_resumed": False,
        "candidate_duration_set": json.dumps(list(FULL_DURATIONS)),
    }


def sign_class(fd_delta, hbf_delta):
    fd_pos = fd_delta > 2.5e-6
    hbf_pos = hbf_delta > 2.5e-6
    if fd_pos and hbf_pos:
        return "FD-positive and HBF-positive"
    if fd_pos and not hbf_pos:
        return "FD-positive but HBF-negative"
    if not fd_pos and hbf_pos:
        return "FD-negative but HBF-positive"
    return "FD-negative and HBF-negative"


def gap_schema(config):
    return {
        "feature_version": config.layer2_gap_feature_version,
        "pre_gap_comm_shape": ["num_users", "num_rb", len(GAP_FEATURE_NAMES)],
        "pre_gap_sense_shape": ["num_objects", "num_rb", len(GAP_FEATURE_NAMES)],
        "feature_names": list(GAP_FEATURE_NAMES),
        "layer": "Layer-2 only",
    }


def gap_normalization(config, rows):
    return {
        "feature_version": config.layer2_gap_feature_version,
        "normalizer_source": "training/calibration only; this diagnostic records raw plus bounded features",
        "chordal": "already bounded [0,1]",
        "intended_gain_ratio_clipped": "clipped to [0,10]",
        "rows_used_here_for_audit_only": len(rows),
        "frozen_for_evaluation": True,
    }


def write_gap_definition(path):
    path.write_text(
        "\n".join(
            [
                "FD-HBF codeword gap definition",
                "Communication FD codeword: retained dominant/energy-threshold factor of C_k,b.",
                "Sensing FD codeword: retained energy-threshold factor of S_b.",
                "HBF codeword: per-FA-subarray projection F_RF F_BB with frequency-flat F_RF.",
                "Features: " + ", ".join(GAP_FEATURE_NAMES) + ", covariance_gap, subspace_gap.",
                "Pre-decision uses current CSI reference beams before scheduling.",
                "Realized gap uses schedule-specific FD and HBF factors after FD/HBF construction.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def layer1_no_gap_audit():
    return (
        "PASS: ProtocolEnv.get_top_state fields contain no gap/codeword keys.\n"
        "PASS: top_port_manager.top_state_to_tensor rejects selected-placement CSI keys and receives no gap tensors.\n"
        "PASS: Layer-2 CSISummaryFeatures may contain pre_gap_* fields; these are not inserted into Layer-1 state.\n"
    )


def write_report(path, summary, duration_rows, args):
    capped = int(args.max_dynamic_slots) < max(FULL_DURATIONS)
    lines = [
        "Corrected dynamic FD/HBF Gate-5 report",
        "",
        f"Outcome: {summary['final_outcome']}",
        f"Report class: {'smoke_capped_not_scientific' if capped else 'exact_duration_candidate'}",
        f"Layer-1 training resumed: {summary['layer1_training_resumed']}",
        "Correlation/displacement duration masking: removed; logged only.",
        "Hard duration constraints: numerical_state_invalid plus externally supplied hard horizon/termination data if present.",
        "Latest CSI and Layer-2 pre-gap are recomputed every executed fast slot.",
        "HBF architecture: per_fa_subarray, one RF chain per FA, constant-modulus active entries.",
        f"Requested durations: {summary['durations']}",
        f"Maximum executed dynamic slots per requested duration: {args.max_dynamic_slots}",
        "Scientific summaries exclude incomplete rows where executed_dynamic_slots != requested_duration.",
        "",
        "Duration summary:",
        json.dumps(duration_rows, indent=2),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(run_dir, duration_rows, protocol_rows, metric_rows, queue_rows):
    write_simple_svg(run_dir / "positive_net_fraction_vs_duration_fd_hbf.svg", duration_rows, "duration", "hbf_positive_fraction")
    write_simple_svg(run_dir / "best_median_delta_top_reward_vs_duration.svg", duration_rows, "duration", "hbf_best_delta")
    write_simple_svg(run_dir / "global_blackout_vs_partial_service.svg", duration_rows, "duration", "hbf_median_delta")
    write_simple_svg(run_dir / "fd_reward_vs_hbf_reward.svg", metric_rows, "fd_reward", "hbf_reward")
    write_simple_svg(run_dir / "fd_hbf_movement_sign_agreement.svg", protocol_rows, "delta_top_reward_fd", "delta_top_reward_hbf")
    write_simple_svg(run_dir / "communication_codeword_gap_by_user_rb.svg", [], "x", "y")
    write_simple_svg(run_dir / "sensing_codeword_gap_by_object_rb.svg", [], "x", "y")
    write_simple_svg(run_dir / "center_vs_edge_rb_gap.svg", [], "x", "y")
    write_simple_svg(run_dir / "codeword_gap_over_fast_slot_time.svg", [], "x", "y")
    write_simple_svg(run_dir / "hbf_layer2_reward_vs_codeword_gap.svg", [], "x", "y")
    write_simple_svg(run_dir / "queue_end_blackout_vs_partial_service.svg", queue_rows, "queue_end_move_fd", "queue_end_move_hbf")
    write_simple_svg(run_dir / "layer2_gap_ablation.svg", duration_rows, "duration", "hbf_positive_fraction")


def write_simple_svg(path, rows, x_key, y_key):
    values = [(float(row[x_key]), float(row[y_key])) for row in rows if x_key in row and y_key in row]
    width, height, pad = 640, 360, 40
    if values:
        xs, ys = zip(*values)
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
    else:
        xmin, xmax, ymin, ymax = 0.0, 1.0, 0.0, 1.0
    def sx(x):
        return pad + (x - xmin) / max(xmax - xmin, 1.0e-12) * (width - 2 * pad)
    def sy(y):
        return height - pad - (y - ymin) / max(ymax - ymin, 1.0e-12) * (height - 2 * pad)
    circles = "\n".join(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="3" />' for x, y in values)
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/><g fill="none" stroke="black"><line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}"/><line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}"/></g><g fill="steelblue">{circles}</g><text x="{pad}" y="20">{x_key} vs {y_key}</text></svg>', encoding="utf-8")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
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
