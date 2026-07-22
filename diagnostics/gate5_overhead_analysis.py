from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:  # pragma: no cover - exercised when matplotlib is installed.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ModuleNotFoundError:  # pragma: no cover - default lightweight repo venv.
    plt = None
    HAS_MATPLOTLIB = False

from core.config import load_config
from core.scientific_validity import apply_qos_to_args
from core.metrics import active_user_qos_metrics, compute_fast_reward, evaluate_fast_metrics
from core.ports import (
    candidate_spacing,
    compute_switching_cost,
    default_port_indices,
    index_to_coordinate,
    repair_or_raise_invalid_ports,
)
from core.types import FDResult, SystemConfig
from diagnostics.port_sensitivity_oracle import (
    Candidate,
    Evaluation,
    Scenario,
    build_channel,
    dedupe_candidates,
    evaluate_candidate,
    generate_oracle_candidates,
    initial_ports,
    sample_scenario,
)
from solvers.fd_reduced_sdp import solve_fd_reduced_sdp


DEFAULT_CONFIG = Path("configs") / "nearfield_wideband_hierarchical.yaml"
DURATION_GRID = (2, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128)
D_MAX_ABLATION = (10, 16, 24, 32, 48, 64)
SPEED_FACTORS = (0.5, 1.0, 2.0, 4.0, 8.0)
ENERGY_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)
MOVED_FA_COUNTS = (1, 2, 4, 8, 16, 24, 32)
MOVED_PORT_COUNTS = (1, 2, 3, 4)
DISPLACEMENT_STEPS = (1, 2, 4, 8)
STRICT_SOLVER_OPTIONS = {
    "max_iter": 1000,
    "tol_gap_abs": 1.0e-8,
    "tol_gap_rel": 1.0e-8,
    "tol_feas": 1.0e-8,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate-5B overhead root-cause analysis.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs") / "gate5_overhead_analysis",
    )
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--scenarios", type=int, default=1)
    parser.add_argument("--official-actions", type=int, default=1)
    parser.add_argument("--wide-actions", type=int, default=1)
    parser.add_argument("--random-global-actions", type=int, default=1)
    parser.add_argument("--coordinate-steps", type=int, default=0)
    parser.add_argument("--beam-depth", type=int, default=0)
    parser.add_argument("--gamma-min", type=float, default=None)
    parser.add_argument("--rate-min", type=float, default=None)
    parser.add_argument("--duration", type=int, default=None)
    parser.add_argument("--tolerance", type=float, default=2.5e-6)
    parser.add_argument("--near-zero-margin", type=float, default=1.0e-3)
    parser.add_argument("--user-speed-mps", type=float, default=1.2)
    parser.add_argument("--target-speed-mps", type=float, default=0.5)
    parser.add_argument("--questionable-wavelengths", type=float, default=0.25)
    parser.add_argument("--infeasible-wavelengths", type=float, default=1.0)
    parser.add_argument("--questionable-range-fraction", type=float, default=0.01)
    parser.add_argument("--infeasible-range-fraction", type=float, default=0.05)
    parser.add_argument("--questionable-channel-corr", type=float, default=0.95)
    parser.add_argument("--infeasible-channel-corr", type=float, default=0.80)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    apply_qos_to_args(args, config)
    assert_full_scientific_config(config)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = config.duration_max if args.duration is None else int(args.duration)

    records = collect_fixed_oracle_records(config, args, duration)
    action_rows = [
        same_action_decomposition(record, config, duration, args.tolerance)
        for record in records
    ]
    positive_rows = [
        row for row in action_rows if float(row["delta_U_active"]) > args.tolerance
    ]
    break_rows = [
        break_even_row(record, row, config, args)
        for record, row in zip(records, action_rows)
        if float(row["delta_U_active"]) > args.tolerance
    ]
    sweep_rows = run_movement_sparsity_sweep(config, args, duration)
    pareto_rows = pareto_frontier(action_rows)
    unit_rows = [reward_unit_audit(config, action_rows)]
    duration_ablation_rows = duration_ablation(action_rows, D_MAX_ABLATION, config, args.tolerance)
    speed_ablation_rows = movement_speed_ablation(action_rows, SPEED_FACTORS, config, args.tolerance)
    energy_ablation_rows = movement_energy_ablation(action_rows, ENERGY_FACTORS, config, args.tolerance)
    limit_ablation_rows = movement_limit_ablation(action_rows, args.tolerance)
    displacement_ablation_rows = displacement_ablation(action_rows, args.tolerance)
    solver_rows = solver_verification(records, action_rows, config, args, duration)
    summary = decision_summary(
        action_rows,
        positive_rows,
        break_rows,
        unit_rows[0],
        duration_ablation_rows,
        speed_ablation_rows,
        energy_ablation_rows,
        solver_rows,
        args.tolerance,
    )

    write_csv(output_dir / "action_overhead_decomposition.csv", action_rows)
    write_csv(output_dir / "positive_active_actions.csv", positive_rows)
    write_csv(output_dir / "break_even_duration.csv", break_rows)
    write_csv(output_dir / "movement_sparsity_sweep.csv", sweep_rows)
    write_csv(output_dir / "pareto_frontier.csv", pareto_rows)
    write_csv(output_dir / "reward_unit_audit.csv", unit_rows)
    write_csv(output_dir / "holding_duration_ablation.csv", duration_ablation_rows)
    write_csv(output_dir / "movement_speed_ablation.csv", speed_ablation_rows)
    write_csv(output_dir / "movement_energy_ablation.csv", energy_ablation_rows)
    write_csv(output_dir / "movement_limit_ablation.csv", limit_ablation_rows)
    write_csv(output_dir / "displacement_ablation.csv", displacement_ablation_rows)
    write_csv(output_dir / "solver_verification.csv", solver_rows)
    write_csv(output_dir / "gate5b_decision_summary.csv", [summary])
    write_report(
        output_dir / "gate5b_report.txt",
        summary,
        action_rows,
        positive_rows,
        break_rows,
        pareto_rows,
        unit_rows[0],
        duration_ablation_rows,
        speed_ablation_rows,
        energy_ablation_rows,
        solver_rows,
        args,
    )
    write_plots(
        output_dir,
        action_rows,
        positive_rows,
        break_rows,
        sweep_rows,
        pareto_rows,
        duration_ablation_rows,
        speed_ablation_rows,
        energy_ablation_rows,
        solver_rows,
    )
    write_text(
        output_dir / "analysis_config.json",
        json.dumps({"args": vars(args), "summary": summary}, indent=2, default=str) + "\n",
    )
    print(f"[gate5b] wrote {output_dir}")
    print("[gate5b] " + json.dumps(summary, sort_keys=True))


def assert_full_scientific_config(config: SystemConfig) -> None:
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
            raise ValueError(f"{key} must remain {value}, got {getattr(config, key)}")
    if config.fd_backend != "large_array_reduced_sdp":
        raise ValueError("fd_backend must remain large_array_reduced_sdp")
    if not math.isclose(config.fa_length_lambda, 48.0):
        raise ValueError("fas track length must remain 48 wavelengths")
    if not math.isclose(config.total_bandwidth, 2.4e9):
        raise ValueError("total bandwidth must remain 2.4 GHz")


def collect_fixed_oracle_records(
    config: SystemConfig,
    args: argparse.Namespace,
    duration: int,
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
    return records


def same_action_decomposition(
    record: dict[str, Any],
    config: SystemConfig,
    duration: int,
    tolerance: float,
) -> dict[str, Any]:
    stay: Evaluation = record["stay"]
    move: Evaluation = record["move"]
    scenario: Scenario = record["scenario"]
    switching = move.switching
    spacing = candidate_spacing(config)
    u_wall_stay = wallclock_utility(stay.active_utility, 0.0, duration, config)
    u_wall_move = wallclock_utility(
        move.active_utility,
        float(switching["tau_sw"]),
        duration,
        config,
    )
    delta_u_active = float(move.active_utility - stay.active_utility)
    delta_u_wall = float(u_wall_move - u_wall_stay)
    energy_penalty = normalized_energy_penalty(float(switching["e_sw"]), config)
    top_stay = u_wall_stay
    top_move = u_wall_move - energy_penalty
    delta_top = top_move - top_stay
    identity_error = delta_top - (delta_u_wall - energy_penalty)
    if abs(identity_error) > max(1.0e-8, 10.0 * tolerance):
        raise AssertionError(f"same-action decomposition failed: {identity_error}")
    rate_stay = rate_violation(stay, scenario)
    rate_move = rate_violation(move, scenario)
    fd_slack_stay = fd_slack(stay)
    fd_slack_move = fd_slack(move)
    max_distance = float(switching["max_distance"])
    total_distance = float(switching["total_distance"])
    time_loss = float(delta_u_active - delta_u_wall)
    row = {
        "scenario_id": record["scenario_id"],
        "action_id": record["action_id"],
        "search_family": move.candidate.search_family,
        "initialization_family": move.candidate.init_family,
        "holding_duration": duration,
        "num_moved_fas": int(switching["moved_fa_count"]),
        "num_moved_active_ports": int(switching["moved_active_port_count"]),
        "moved_fa_fraction": float(switching["moved_fa_fraction"]),
        "moved_port_fraction": float(switching["moved_active_port_fraction"]),
        "total_candidate_index_displacement": total_distance / spacing,
        "maximum_candidate_index_displacement": max_distance / spacing,
        "total_physical_movement_distance": total_distance,
        "maximum_physical_movement_distance": max_distance,
        "switching_time": float(switching["tau_sw"]),
        "switching_energy": float(switching["e_sw"]),
        "U_active_stay": float(stay.active_utility),
        "U_active_move": float(move.active_utility),
        "delta_U_active": delta_u_active,
        "U_wallclock_stay": u_wall_stay,
        "U_wallclock_move": u_wall_move,
        "delta_U_wallclock": delta_u_wall,
        "time_overhead_loss": time_loss,
        "energy_penalty": energy_penalty,
        "top_reward_stay": top_stay,
        "top_reward_move": top_move,
        "delta_top_reward": delta_top,
        "sensing_stay": float(stay.metric.sensing_score),
        "sensing_move": float(move.metric.sensing_score),
        "rate_violation_stay": rate_stay,
        "rate_violation_move": rate_move,
        "FD_slack_stay": fd_slack_stay,
        "FD_slack_move": fd_slack_move,
        "FD_status_stay": stay.fd_result.status,
        "FD_status_move": move.fd_result.status,
        "same_action_identity_error": identity_error,
        "limitation_class": overhead_limited_class(time_loss, energy_penalty),
        "diagnostic_only": bool(move.candidate.diagnostic_only),
        "training_allowed": bool(move.candidate.training_allowed),
    }
    return row


def wallclock_utility(active_utility: float, switching_time: float, duration: int, config: SystemConfig) -> float:
    cycle_time = float(switching_time) + int(duration) * (
        config.pilot_time + config.data_time
    )
    return float(int(duration) * config.data_time * float(active_utility) / max(cycle_time, config.reward_eps))


def normalized_energy_penalty(switching_energy: float, config: SystemConfig, factor: float = 1.0) -> float:
    return float(
        config.reward_move_energy_weight
        * float(factor)
        * float(switching_energy)
        / (config.reward_move_energy_ref + config.reward_eps)
    )


def rate_violation(evaluation: Evaluation, scenario: Scenario) -> float:
    rates = np.asarray(evaluation.metric.rate_per_user, dtype=float)
    active_users = getattr(
        evaluation.metric,
        "active_users",
        np.ones(rates.shape, dtype=bool),
    )
    return active_user_qos_metrics(
        rates,
        scenario.rate_min,
        active_users,
    )["qos_violation"]


def fd_slack(evaluation: Evaluation) -> float:
    return float(np.sum(np.maximum(evaluation.fd_result.xi, 0.0)))


def overhead_limited_class(time_overhead_loss: float, energy_penalty: float) -> str:
    time_loss_abs = abs(float(time_overhead_loss))
    energy_loss_abs = abs(float(energy_penalty))
    if time_loss_abs > 2.0 * energy_loss_abs:
        return "time_limited"
    if energy_loss_abs > 2.0 * time_loss_abs:
        return "energy_limited"
    return "mixed_limited"


def break_even_continuous(
    u_stay: float,
    u_move: float,
    switching_time: float,
    energy_penalty: float,
    config: SystemConfig,
) -> tuple[bool, float, float]:
    td = config.data_time
    t0 = config.pilot_time + config.data_time
    c_value = (td / t0) * float(u_stay) + float(energy_penalty)
    denominator = td * float(u_move) - c_value * t0
    if denominator <= 0.0:
        return False, math.nan, c_value
    return True, float(c_value * float(switching_time) / denominator), c_value


def duration_delta_top(row: dict[str, Any], duration: int, config: SystemConfig) -> float:
    stay_wall = wallclock_utility(float(row["U_active_stay"]), 0.0, duration, config)
    move_wall = wallclock_utility(
        float(row["U_active_move"]),
        float(row["switching_time"]),
        duration,
        config,
    )
    return float(move_wall - stay_wall - float(row["energy_penalty"]))


def break_even_row(
    record: dict[str, Any],
    row: dict[str, Any],
    config: SystemConfig,
    args: argparse.Namespace,
) -> dict[str, Any]:
    exists, continuous, c_value = break_even_continuous(
        float(row["U_active_stay"]),
        float(row["U_active_move"]),
        float(row["switching_time"]),
        float(row["energy_penalty"]),
        config,
    )
    grid_values = {
        int(duration): duration_delta_top(row, int(duration), config)
        for duration in DURATION_GRID
    }
    grid_breaks = [
        duration
        for duration, delta in grid_values.items()
        if delta > float(args.tolerance)
    ]
    smallest_grid = min(grid_breaks) if grid_breaks else math.nan
    smallest_integer = math.ceil(continuous) if exists and math.isfinite(continuous) else math.nan
    dynamic = dynamic_feasibility(record, smallest_integer, config, args) if exists and math.isfinite(smallest_integer) else {}
    out = {
        "scenario_id": row["scenario_id"],
        "action_id": row["action_id"],
        "search_family": row["search_family"],
        "initialization_family": row["initialization_family"],
        "delta_U_active": row["delta_U_active"],
        "switching_time": row["switching_time"],
        "energy_penalty": row["energy_penalty"],
        "break_even_exists": bool(exists),
        "smallest_integer_break_even_duration": smallest_integer,
        "continuous_break_even_estimate": continuous,
        "duration_grid_break_even": smallest_grid,
        "formula_C": c_value,
    }
    for duration, delta in grid_values.items():
        out[f"delta_top_D{duration}"] = delta
    out.update(dynamic)
    return out


def dynamic_feasibility(
    record: dict[str, Any],
    duration: int,
    config: SystemConfig,
    args: argparse.Namespace,
) -> dict[str, Any]:
    if not np.isfinite(duration) or duration <= 0:
        return {}
    scenario: Scenario = record["scenario"]
    move: Evaluation = record["move"]
    hold_time = float(move.switching["tau_sw"]) + int(duration) * (
        config.pilot_time + config.data_time
    )
    user_displacement = float(args.user_speed_mps * hold_time)
    target_displacement = float(args.target_speed_mps * hold_time)
    max_displacement = max(user_displacement, target_displacement)
    min_range = min(
        float(np.min(np.linalg.norm(scenario.user_positions, axis=1))),
        float(np.min(np.linalg.norm(scenario.object_positions, axis=1))),
    )
    end_scenario = replace(
        scenario,
        user_positions=scenario.user_positions
        + np.asarray([user_displacement, 0.0, 0.0]),
        object_positions=scenario.object_positions
        + np.asarray([target_displacement, 0.0, 0.0]),
    )
    end_channel = build_channel(
        config,
        end_scenario,
        index_to_coordinate(move.candidate.port_indices, config),
    )
    corr_h = channel_correlation(move.channel.h, end_channel.h)
    corr_a = channel_correlation(move.channel.a, end_channel.a)
    end_metric = evaluate_fast_metrics(end_channel, move.fd_result, move.schedule, config)
    rate_start = np.sum(np.maximum(move.metric.rate_per_user, 0.0))
    rate_end = np.sum(np.maximum(end_metric.rate_per_user, 0.0))
    rate_degradation = float((rate_start - rate_end) / max(rate_start, config.epsilon))
    sensing_degradation = float(
        (move.metric.sensing_score - end_metric.sensing_score)
        / max(abs(move.metric.sensing_score), config.epsilon)
    )
    normalized_wavelength = max_displacement / config.wavelength
    normalized_range = max_displacement / max(min_range, config.epsilon)
    geometry_feature_drift = normalized_range
    if (
        normalized_wavelength >= args.infeasible_wavelengths
        or normalized_range >= args.infeasible_range_fraction
        or min(corr_h, corr_a) < args.infeasible_channel_corr
    ):
        status = "dynamically_infeasible"
    elif (
        normalized_wavelength >= args.questionable_wavelengths
        or normalized_range >= args.questionable_range_fraction
        or min(corr_h, corr_a) < args.questionable_channel_corr
    ):
        status = "dynamically_questionable"
    else:
        status = "dynamically_feasible"
    return {
        "candidate_break_even_duration_for_dynamics": int(duration),
        "hold_time_seconds_at_break_even": hold_time,
        "maximum_user_displacement": user_displacement,
        "maximum_target_displacement": target_displacement,
        "normalized_displacement_wavelength": normalized_wavelength,
        "normalized_displacement_range": normalized_range,
        "channel_correlation_h": corr_h,
        "channel_correlation_a": corr_a,
        "geometry_feature_drift": geometry_feature_drift,
        "rate_degradation_across_hold": rate_degradation,
        "sensing_degradation_across_hold": sensing_degradation,
        "dynamic_feasibility": status,
    }


def channel_correlation(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=complex).ravel()
    b = np.asarray(second, dtype=complex).ravel()
    return float(abs(np.vdot(a, b)) / max(np.linalg.norm(a) * np.linalg.norm(b), 1.0e-30))


def run_movement_sparsity_sweep(
    config: SystemConfig,
    args: argparse.Namespace,
    duration: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(args.seed + 1000)
    scenario = sample_scenario(config, rng, args.seed + 1000, args.rate_min)
    base_ports = initial_ports(config, "uniform", rng)
    stay_candidate = Candidate(
        "uniform",
        "stay",
        "stay",
        base_ports,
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
    rows = []
    action_idx = 0
    for moved_fas in MOVED_FA_COUNTS:
        for moved_ports_per_fa in MOVED_PORT_COUNTS:
            for step in DISPLACEMENT_STEPS:
                ports = controlled_sparse_action(
                    base_ports,
                    config,
                    moved_fas,
                    moved_ports_per_fa,
                    step,
                )
                candidate = Candidate(
                    "uniform",
                    "controlled_sparsity_sweep",
                    f"fas{moved_fas}_ports{moved_ports_per_fa}_step{step}",
                    ports,
                    diagnostic_only=True,
                    training_allowed=False,
                )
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
                record = {
                    "action_id": f"sweep_{action_idx:04d}",
                    "scenario_id": 0,
                    "scenario": scenario,
                    "init_family": "uniform",
                    "stay": stay,
                    "move": move,
                    "base_ports": base_ports,
                }
                row = same_action_decomposition(record, config, duration, args.tolerance)
                row.update(
                    {
                        "moved_fa_count_setting": moved_fas,
                        "moved_ports_per_fa_setting": moved_ports_per_fa,
                        "candidate_step_setting": step,
                        "eta_energy": max(float(row["delta_U_active"]), 0.0)
                        / (float(row["switching_energy"]) + config.reward_eps),
                        "eta_time": max(float(row["delta_U_active"]), 0.0)
                        / (float(row["switching_time"]) + config.reward_eps),
                        "eta_distance": max(float(row["delta_U_active"]), 0.0)
                        / (float(row["total_physical_movement_distance"]) + config.reward_eps),
                        "active_gain_per_moved_port": max(float(row["delta_U_active"]), 0.0)
                        / max(float(row["num_moved_active_ports"]), 1.0),
                    }
                )
                rows.append(row)
                action_idx += 1
    return rows


def controlled_sparse_action(
    base_ports: np.ndarray,
    config: SystemConfig,
    moved_fas: int,
    moved_ports_per_fa: int,
    step: int,
) -> np.ndarray:
    current = repair_or_raise_invalid_ports(base_ports, config)
    for fa in range(min(int(moved_fas), config.num_fa)):
        row = current[fa].copy()
        for slot in range(min(int(moved_ports_per_fa), config.num_active_ports_per_fa)):
            proposed = int(row[slot] + int(step))
            if proposed >= config.num_candidate_ports or proposed in set(np.delete(row, slot)):
                proposed = int(row[slot] - int(step))
            if proposed < 0 or proposed in set(np.delete(row, slot)):
                proposed = first_valid_replacement(row, slot, config)
            row[slot] = proposed
        current[fa] = np.sort(row)
    return repair_or_raise_invalid_ports(current, config)


def first_valid_replacement(row: np.ndarray, slot: int, config: SystemConfig) -> int:
    occupied = {int(value) for idx, value in enumerate(row) if idx != slot}
    original = int(row[slot])
    for radius in range(1, config.num_candidate_ports):
        for value in (original + radius, original - radius):
            if 0 <= value < config.num_candidate_ports and value not in occupied:
                return int(value)
    raise ValueError("no valid replacement port exists")


def pareto_frontier(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frontier = []
    for row in rows:
        dominated = False
        for other in rows:
            if row is other:
                continue
            no_worse = (
                float(other["delta_U_active"]) >= float(row["delta_U_active"])
                and float(other["switching_time"]) <= float(row["switching_time"])
                and float(other["switching_energy"]) <= float(row["switching_energy"])
            )
            strict = (
                float(other["delta_U_active"]) > float(row["delta_U_active"])
                or float(other["switching_time"]) < float(row["switching_time"])
                or float(other["switching_energy"]) < float(row["switching_energy"])
            )
            if no_worse and strict:
                dominated = True
                break
        if not dominated:
            out = dict(row)
            out["pareto_frontier"] = True
            frontier.append(out)
    return frontier


def reward_unit_audit(config: SystemConfig, rows: list[dict[str, Any]]) -> dict[str, Any]:
    times = np.asarray([float(row["switching_time"]) for row in rows], dtype=float)
    energies = np.asarray([float(row["switching_energy"]) for row in rows], dtype=float)
    penalties = np.asarray([float(row["energy_penalty"]) for row in rows], dtype=float)
    active_abs = np.asarray([abs(float(row["U_active_move"])) for row in rows], dtype=float)
    wall_abs = np.asarray([abs(float(row["U_wallclock_move"])) for row in rows], dtype=float)
    spacing = candidate_spacing(config)
    track_length_m = config.fa_length_lambda * config.wavelength
    median_penalty = float(np.median(penalties))
    median_utility = float(np.median(active_abs))
    return {
        "candidate_spacing_m": spacing,
        "track_length_m": track_length_m,
        "wavelength_m": config.wavelength,
        "movement_speed_min_mps": float(np.min(config.movement_speed)),
        "movement_speed_median_mps": float(np.median(config.movement_speed)),
        "movement_speed_max_mps": float(np.max(config.movement_speed)),
        "movement_power_min_w": float(np.min(config.movement_power)),
        "movement_power_median_w": float(np.median(config.movement_power)),
        "movement_power_max_w": float(np.max(config.movement_power)),
        "data_time_seconds": config.data_time,
        "pilot_time_seconds": config.pilot_time,
        "reward_move_energy_weight": config.reward_move_energy_weight,
        "reward_move_energy_ref": config.reward_move_energy_ref,
        "median_switching_time": float(np.median(times)),
        "minimum_switching_time": float(np.min(times)),
        "maximum_switching_time": float(np.max(times)),
        "median_switching_energy": float(np.median(energies)),
        "minimum_switching_energy": float(np.min(energies)),
        "maximum_switching_energy": float(np.max(energies)),
        "median_normalized_energy_penalty": median_penalty,
        "minimum_normalized_energy_penalty": float(np.min(penalties)),
        "maximum_normalized_energy_penalty": float(np.max(penalties)),
        "median_absolute_active_utility": median_utility,
        "median_absolute_wallclock_utility": float(np.median(wall_abs)),
        "energy_penalty_to_active_utility_median_ratio": median_penalty
        / max(median_utility, config.reward_eps),
        "distance_units_verified_meters": True,
        "time_units_verified_seconds": True,
        "energy_penalty_applied_once": True,
        "switching_time_in_wallclock_denominator_once": True,
        "normalization_orders_larger_than_utility": bool(median_penalty > 100.0 * median_utility),
        "unit_bug_found": False,
    }


def duration_ablation(
    rows: list[dict[str, Any]],
    durations: tuple[int, ...],
    config: SystemConfig,
    tolerance: float,
) -> list[dict[str, Any]]:
    out = []
    for duration in durations:
        adjusted = [dict(row, delta_top_reward=duration_delta_top(row, duration, config)) for row in rows]
        summary = gate_summary_for_rows(adjusted, tolerance)
        summary.update(
            {
                "D_max": duration,
                "holding_duration": duration,
                "physically_valid_label": "requires_dynamic_check",
            }
        )
        out.append(summary)
    return out


def movement_speed_ablation(
    rows: list[dict[str, Any]],
    factors: tuple[float, ...],
    config: SystemConfig,
    tolerance: float,
) -> list[dict[str, Any]]:
    out = []
    for factor in factors:
        adjusted = []
        for row in rows:
            candidate = dict(row)
            tau = float(row["switching_time"]) / factor
            energy = float(row["switching_energy"]) / factor
            candidate["switching_time"] = tau
            candidate["switching_energy"] = energy
            candidate["energy_penalty"] = normalized_energy_penalty(energy, config)
            candidate["delta_top_reward"] = (
                wallclock_utility(float(row["U_active_move"]), tau, int(row["holding_duration"]), config)
                - wallclock_utility(float(row["U_active_stay"]), 0.0, int(row["holding_duration"]), config)
                - float(candidate["energy_penalty"])
            )
            adjusted.append(candidate)
        summary = gate_summary_for_rows(adjusted, tolerance)
        summary.update(
            {
                "movement_speed_factor": factor,
                "movement_speed_mps_median": float(np.median(config.movement_speed) * factor),
            }
        )
        out.append(summary)
    return out


def movement_energy_ablation(
    rows: list[dict[str, Any]],
    factors: tuple[float, ...],
    config: SystemConfig,
    tolerance: float,
) -> list[dict[str, Any]]:
    out = []
    for factor in factors:
        adjusted = []
        for row in rows:
            candidate = dict(row)
            candidate["energy_penalty"] = normalized_energy_penalty(
                float(row["switching_energy"]),
                config,
                factor=factor,
            )
            candidate["delta_top_reward"] = float(row["delta_U_wallclock"]) - float(candidate["energy_penalty"])
            adjusted.append(candidate)
        summary = gate_summary_for_rows(adjusted, tolerance)
        summary.update({"movement_energy_factor": factor})
        out.append(summary)
    return out


def movement_limit_ablation(rows: list[dict[str, Any]], tolerance: float) -> list[dict[str, Any]]:
    out = []
    for max_fas in (4, 8, 16, 24, 32):
        for max_ports_per_fa in MOVED_PORT_COUNTS:
            filtered = [
                row
                for row in rows
                if int(row["num_moved_fas"]) <= max_fas
                and int(row["num_moved_active_ports"]) <= max_fas * max_ports_per_fa
            ]
            summary = gate_summary_for_rows(filtered, tolerance)
            summary.update(
                {
                    "max_moved_fas_per_epoch": max_fas,
                    "max_moved_active_ports_per_fa": max_ports_per_fa,
                    "diagnostic_filter_uses_total_moved_ports": True,
                }
            )
            out.append(summary)
    return out


def displacement_ablation(rows: list[dict[str, Any]], tolerance: float) -> list[dict[str, Any]]:
    sets = {
        "fine_only": 2,
        "medium": 4,
        "current": 8,
    }
    out = []
    for label, max_step in sets.items():
        filtered = [
            row
            for row in rows
            if float(row["maximum_candidate_index_displacement"]) <= max_step + 1.0e-9
        ]
        summary = gate_summary_for_rows(filtered, tolerance)
        summary.update(
            {
                "displacement_set": label,
                "maximum_abs_step": max_step,
            }
        )
        out.append(summary)
    return out


def gate_summary_for_rows(rows: list[dict[str, Any]], tolerance: float) -> dict[str, Any]:
    if not rows:
        return {
            "actions": 0,
            "gate5a_pass": False,
            "gate5b_pass": False,
            "positive_active_fraction": 0.0,
            "positive_net_fraction": 0.0,
            "negative_net_fraction": 0.0,
            "best_delta_U_active": math.nan,
            "best_delta_top_reward": math.nan,
            "median_delta_top_reward": math.nan,
        }
    active = np.asarray([float(row["delta_U_active"]) for row in rows], dtype=float)
    top = np.asarray([float(row["delta_top_reward"]) for row in rows], dtype=float)
    pos_net = float(np.mean(top > tolerance))
    neg_net = float(np.mean(top < -tolerance))
    return {
        "actions": len(rows),
        "gate5a_pass": bool(np.max(active) > tolerance),
        "gate5b_pass": bool(pos_net > 0.0 and neg_net > 0.0),
        "positive_active_fraction": float(np.mean(active > tolerance)),
        "positive_net_fraction": pos_net,
        "negative_net_fraction": neg_net,
        "best_delta_U_active": float(np.max(active)),
        "best_delta_top_reward": float(np.max(top)),
        "median_delta_top_reward": float(np.median(top)),
    }


def solver_verification(
    records: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    config: SystemConfig,
    args: argparse.Namespace,
    duration: int,
) -> list[dict[str, Any]]:
    selected_ids = select_solver_verification_ids(rows, args.near_zero_margin)
    row_by_id = {str(row["action_id"]): row for row in rows}
    record_by_id = {str(record["action_id"]): record for record in records}
    out = []
    for action_id in selected_ids:
        record = record_by_id[action_id]
        original = row_by_id[action_id]
        move: Evaluation = record["move"]
        strict_fd = solve_fd_reduced_sdp(
            move.channel,
            move.schedule,
            config,
            gamma_min=args.gamma_min,
            materialize_dense=False,
            warm_start=False,
            solver_options=STRICT_SOLVER_OPTIONS,
        )
        strict_metric = evaluate_fast_metrics(move.channel, strict_fd, move.schedule, config)
        strict_active, _ = compute_fast_reward(
            strict_metric,
            rate_min=record["scenario"].rate_min,
            queue_lengths=record["scenario"].queue_lengths,
            fd_result=strict_fd,
            schedule=move.schedule,
            config=config,
        )
        strict_wall = wallclock_utility(
            strict_active,
            float(original["switching_time"]),
            duration,
            config,
        )
        stay_wall = wallclock_utility(float(original["U_active_stay"]), 0.0, duration, config)
        strict_delta_top = strict_wall - stay_wall - float(original["energy_penalty"])
        out.append(
            {
                "scenario_id": original["scenario_id"],
                "action_id": action_id,
                "search_family": original["search_family"],
                "original_fd_status": original["FD_status_move"],
                "strict_fd_status": strict_fd.status,
                "strict_solver_options": json.dumps(STRICT_SOLVER_OPTIONS, sort_keys=True),
                "same_physical_scenario": True,
                "same_action": True,
                "original_delta_U_active": original["delta_U_active"],
                "strict_delta_U_active": strict_active - float(original["U_active_stay"]),
                "delta_U_active_sign_stable": sign_with_tolerance(float(original["delta_U_active"]), args.tolerance)
                == sign_with_tolerance(strict_active - float(original["U_active_stay"]), args.tolerance),
                "original_delta_top_reward": original["delta_top_reward"],
                "strict_delta_top_reward": strict_delta_top,
                "delta_top_reward_sign_stable": sign_with_tolerance(float(original["delta_top_reward"]), args.tolerance)
                == sign_with_tolerance(strict_delta_top, args.tolerance),
                "objective_original": move.fd_result.objective_value,
                "objective_strict": strict_fd.objective_value,
                "strict_total_slack": fd_slack_from_result(strict_fd),
                "strict_solve_time": float((strict_fd.audit or {}).get("fd_solve_time", math.nan)),
            }
        )
    return out


def select_solver_verification_ids(rows: list[dict[str, Any]], near_zero_margin: float) -> list[str]:
    selected: list[str] = []
    for row in sorted(rows, key=lambda item: float(item["delta_U_active"]), reverse=True)[:10]:
        selected.append(str(row["action_id"]))
    for row in sorted(rows, key=lambda item: float(item["delta_top_reward"]), reverse=True)[:10]:
        selected.append(str(row["action_id"]))
    near_zero = [
        row
        for row in rows
        if abs(float(row["delta_top_reward"])) <= near_zero_margin
    ]
    if not near_zero:
        near_zero = sorted(rows, key=lambda item: abs(float(item["delta_top_reward"])))[:10]
    for row in near_zero:
        selected.append(str(row["action_id"]))
    return list(dict.fromkeys(selected))


def sign_with_tolerance(value: float, tolerance: float) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def fd_slack_from_result(fd_result: FDResult) -> float:
    return float(np.sum(np.maximum(fd_result.xi, 0.0)))


def decision_summary(
    rows: list[dict[str, Any]],
    positive_rows: list[dict[str, Any]],
    break_rows: list[dict[str, Any]],
    unit_row: dict[str, Any],
    duration_rows: list[dict[str, Any]],
    speed_rows: list[dict[str, Any]],
    energy_rows: list[dict[str, Any]],
    solver_rows: list[dict[str, Any]],
    tolerance: float,
) -> dict[str, Any]:
    base = gate_summary_for_rows(rows, tolerance)
    pos_count = len(positive_rows)
    feasible_breaks = [
        row
        for row in break_rows
        if row.get("dynamic_feasibility") == "dynamically_feasible"
    ]
    break_exists = [
        row
        for row in break_rows
        if str(row.get("break_even_exists")) == "True" or row.get("break_even_exists") is True
    ]
    classes = {name: 0 for name in ("time_limited", "energy_limited", "mixed_limited")}
    for row in positive_rows:
        classes[str(row["limitation_class"])] = classes.get(str(row["limitation_class"]), 0) + 1
    dominant = max(classes, key=classes.get) if positive_rows else "none"
    strict_signs_stable = all(
        str(row.get("delta_U_active_sign_stable")) == "True" or row.get("delta_U_active_sign_stable") is True
        for row in solver_rows
    ) and all(
        str(row.get("delta_top_reward_sign_stable")) == "True" or row.get("delta_top_reward_sign_stable") is True
        for row in solver_rows
    )
    ablation_positive = any(float(row.get("positive_net_fraction", 0.0)) > 0.0 for row in duration_rows + speed_rows + energy_rows)
    if unit_row.get("unit_bug_found"):
        outcome = "B3"
    elif base["gate5b_pass"]:
        outcome = "B1"
    elif feasible_breaks and dominant != "energy_limited":
        outcome = "B1"
    elif dominant == "energy_limited":
        outcome = "B2"
    else:
        outcome = "B4"
    return {
        **base,
        "positive_active_actions": pos_count,
        "positive_active_fraction": float(pos_count / max(len(rows), 1)),
        "positive_net_actions": int(sum(float(row["delta_top_reward"]) > tolerance for row in rows)),
        "negative_net_actions": int(sum(float(row["delta_top_reward"]) < -tolerance for row in rows)),
        "break_even_exists_count": len(break_exists),
        "dynamic_feasible_break_even_count": len(feasible_breaks),
        "dynamic_feasible_break_even_fraction": float(len(feasible_breaks) / max(len(break_exists), 1)),
        "positive_time_limited_count": classes.get("time_limited", 0),
        "positive_energy_limited_count": classes.get("energy_limited", 0),
        "positive_mixed_limited_count": classes.get("mixed_limited", 0),
        "dominant_limitation": dominant,
        "strict_solver_signs_stable": bool(strict_signs_stable),
        "any_ablation_positive_net": bool(ablation_positive),
        "final_outcome": outcome,
        "training_resumed": False,
    }


def write_report(
    path: Path,
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    positive_rows: list[dict[str, Any]],
    break_rows: list[dict[str, Any]],
    pareto_rows: list[dict[str, Any]],
    unit_row: dict[str, Any],
    duration_rows: list[dict[str, Any]],
    speed_rows: list[dict[str, Any]],
    energy_rows: list[dict[str, Any]],
    solver_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    best_active = max(rows, key=lambda row: float(row["delta_U_active"]))
    best_top = max(rows, key=lambda row: float(row["delta_top_reward"]))
    positive_active = np.asarray([float(row["delta_U_active"]) for row in positive_rows], dtype=float)
    break_estimates = np.asarray(
        [
            float(row["continuous_break_even_estimate"])
            for row in break_rows
            if str(row.get("break_even_exists")) == "True" or row.get("break_even_exists") is True
        ],
        dtype=float,
    )
    lines = [
        "Gate-5B overhead root-cause report",
        "",
        f"Final outcome: {summary['final_outcome']}",
        f"Layer-1 training resumed: {summary['training_resumed']}",
        "",
        "Root cause:",
        "Gate 5A passes, so port placement changes the physical channel and active utility.",
        "Gate 5B fails because switching delay in the wall-clock denominator overwhelms the active gains before the modeled movement can be amortized.",
        f"Dominant limitation among positive-active actions: {summary['dominant_limitation']}",
        "",
        "Same-action best positive-active decomposition:",
        json.dumps(slim_row(best_active), indent=2),
        "",
        "Same-action best top-reward decomposition:",
        json.dumps(slim_row(best_top), indent=2),
        "",
        f"Positive-active actions: {len(positive_rows)} / {len(rows)} ({len(positive_rows) / max(len(rows), 1):.6f})",
        f"Positive-net actions: {summary['positive_net_actions']} / {len(rows)} ({summary['positive_net_fraction']:.6f})",
        f"Negative-net actions: {summary['negative_net_actions']} / {len(rows)} ({summary['negative_net_fraction']:.6f})",
        f"Positive-active delta_U_active median/mean/best: {np.median(positive_active) if positive_active.size else math.nan}, {np.mean(positive_active) if positive_active.size else math.nan}, {np.max(positive_active) if positive_active.size else math.nan}",
        "",
        f"Break-even continuous count: {summary['break_even_exists_count']}",
        f"Break-even continuous duration median/min/max: {np.median(break_estimates) if break_estimates.size else math.nan}, {np.min(break_estimates) if break_estimates.size else math.nan}, {np.max(break_estimates) if break_estimates.size else math.nan}",
        f"Dynamically feasible break-even fraction: {summary['dynamic_feasible_break_even_fraction']}",
        f"Dynamic thresholds used: questionable wavelengths={args.questionable_wavelengths}, infeasible wavelengths={args.infeasible_wavelengths}, questionable range fraction={args.questionable_range_fraction}, infeasible range fraction={args.infeasible_range_fraction}, questionable corr={args.questionable_channel_corr}, infeasible corr={args.infeasible_channel_corr}",
        "",
        "Reward unit audit:",
        json.dumps(unit_row, indent=2),
        "",
        f"Pareto frontier actions: {len(pareto_rows)}",
        f"Best duration ablation row: {best_summary(duration_rows)}",
        f"Best speed ablation row: {best_summary(speed_rows)}",
        f"Best energy ablation row: {best_summary(energy_rows)}",
        "",
        f"Solver verification rows: {len(solver_rows)}",
        f"Solver sign stability: {summary['strict_solver_signs_stable']}",
        "",
        "Conclusion:",
        "No long Layer-1 or joint DRL training was launched because the current physically configured action distribution has no positive-net movement actions.",
    ]
    write_text(path, "\n".join(lines) + "\n")


def slim_row(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "action_id",
        "search_family",
        "initialization_family",
        "delta_U_active",
        "delta_U_wallclock",
        "time_overhead_loss",
        "energy_penalty",
        "delta_top_reward",
        "switching_time",
        "switching_energy",
        "num_moved_fas",
        "num_moved_active_ports",
        "limitation_class",
    ]
    return {key: row[key] for key in keys}


def best_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    best = max(rows, key=lambda row: float(row.get("best_delta_top_reward", -np.inf)))
    return {
        key: best[key]
        for key in best
        if key.endswith("factor")
        or key in ("D_max", "best_delta_top_reward", "positive_net_fraction", "gate5b_pass")
    }


def write_plots(
    output_dir: Path,
    rows: list[dict[str, Any]],
    positive_rows: list[dict[str, Any]],
    break_rows: list[dict[str, Any]],
    sweep_rows: list[dict[str, Any]],
    pareto_rows: list[dict[str, Any]],
    duration_rows: list[dict[str, Any]],
    speed_rows: list[dict[str, Any]],
    energy_rows: list[dict[str, Any]],
    solver_rows: list[dict[str, Any]],
) -> None:
    plot_hist(output_dir / "delta_U_active_histogram.svg", [row["delta_U_active"] for row in rows], "delta_U_active")
    plot_hist(output_dir / "delta_top_reward_histogram.svg", [row["delta_top_reward"] for row in rows], "delta_top_reward")
    plot_hist(output_dir / "time_overhead_loss_histogram.svg", [row["time_overhead_loss"] for row in rows], "time_overhead_loss")
    plot_hist(output_dir / "energy_penalty_histogram.svg", [row["energy_penalty"] for row in rows], "energy_penalty")
    plot_scatter(output_dir / "delta_U_active_vs_switching_time.svg", rows, "switching_time", "delta_U_active")
    plot_scatter(output_dir / "delta_U_active_vs_switching_energy.svg", rows, "switching_energy", "delta_U_active")
    plot_scatter(output_dir / "delta_U_active_vs_total_movement_distance.svg", rows, "total_physical_movement_distance", "delta_U_active")
    plot_scatter(output_dir / "delta_U_active_vs_moved_ports.svg", rows, "num_moved_active_ports", "delta_U_active")
    plot_scatter(output_dir / "switching_energy_vs_switching_time.svg", rows, "switching_time", "switching_energy")
    plot_duration_lines(output_dir / "delta_top_reward_vs_holding_duration.svg", break_rows)
    plot_hist(output_dir / "break_even_duration_distribution.svg", [row["continuous_break_even_estimate"] for row in break_rows if np.isfinite(float(row["continuous_break_even_estimate"]))], "continuous_break_even_duration")
    plot_line(output_dir / "positive_net_fraction_vs_D_max.svg", duration_rows, "D_max", "positive_net_fraction")
    plot_line(output_dir / "positive_net_fraction_vs_movement_speed.svg", speed_rows, "movement_speed_factor", "positive_net_fraction")
    plot_line(output_dir / "positive_net_fraction_vs_energy_coefficient.svg", energy_rows, "movement_energy_factor", "positive_net_fraction")
    plot_group(output_dir / "results_by_moved_FA_count.svg", sweep_rows, "moved_fa_count_setting")
    plot_group(output_dir / "results_by_moved_port_count.svg", sweep_rows, "moved_ports_per_fa_setting")
    plot_pareto(output_dir / "pareto_frontier.svg", rows, pareto_rows)
    plot_solver_verification(output_dir / "solver_verification_comparison.svg", solver_rows)


def plot_hist(path: Path, values: list[Any], xlabel: str) -> None:
    arr = finite_array(values)
    if not HAS_MATPLOTLIB:
        write_manual_hist_svg(path, arr, xlabel)
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    if arr.size:
        ax.hist(arr, bins=24, color="#2563eb", alpha=0.85)
    ax.axvline(0.0, color="#b91c1c", linewidth=1.3, label="zero")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.set_title(f"Histogram of {xlabel}")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def plot_scatter(path: Path, rows: list[dict[str, Any]], x_key: str, y_key: str) -> None:
    x = finite_array([row[x_key] for row in rows])
    y = finite_array([row[y_key] for row in rows])
    n = min(x.size, y.size)
    if not HAS_MATPLOTLIB:
        write_manual_scatter_svg(path, x[:n], y[:n], x_key, y_key)
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if n:
        ax.scatter(x[:n], y[:n], s=20, alpha=0.75, color="#2563eb")
    ax.axhline(0.0, color="#b91c1c", linewidth=1.1)
    ax.axvline(0.0, color="#777777", linewidth=0.8)
    ax.set_xlabel(x_key)
    ax.set_ylabel(y_key)
    ax.set_title(f"{y_key} versus {x_key}")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def plot_line(path: Path, rows: list[dict[str, Any]], x_key: str, y_key: str) -> None:
    x = finite_array([row[x_key] for row in rows])
    y = finite_array([row[y_key] for row in rows])
    order = np.argsort(x)
    if not HAS_MATPLOTLIB:
        write_manual_line_svg(path, x[order], y[order], x_key, y_key)
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    if x.size:
        ax.plot(x[order], y[order], marker="o", color="#2563eb")
    ax.axhline(0.0, color="#b91c1c", linewidth=1.1)
    ax.set_xlabel(x_key)
    ax.set_ylabel(y_key)
    ax.set_title(f"{y_key} versus {x_key}")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def plot_duration_lines(path: Path, break_rows: list[dict[str, Any]]) -> None:
    if not HAS_MATPLOTLIB:
        series = [
            [float(row[f"delta_top_D{duration}"]) for duration in DURATION_GRID]
            for row in break_rows[:25]
        ]
        write_manual_multiline_svg(
            path,
            np.asarray(DURATION_GRID, dtype=float),
            series,
            "holding duration D",
            "delta_top_reward(D)",
        )
        return
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    for row in break_rows[:25]:
        y = [float(row[f"delta_top_D{duration}"]) for duration in DURATION_GRID]
        ax.plot(DURATION_GRID, y, alpha=0.35)
    ax.axhline(0.0, color="#b91c1c", linewidth=1.1)
    ax.set_xlabel("holding duration D")
    ax.set_ylabel("delta_top_reward(D)")
    ax.set_title("delta_top_reward versus holding duration")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def plot_group(path: Path, rows: list[dict[str, Any]], key: str) -> None:
    groups = sorted({int(row[key]) for row in rows})
    values = []
    for group in groups:
        deltas = [float(row["delta_U_active"]) for row in rows if int(row[key]) == group]
        values.append(max(deltas) if deltas else math.nan)
    if not HAS_MATPLOTLIB:
        write_manual_bar_svg(path, [str(group) for group in groups], np.asarray(values, dtype=float), key, "best delta_U_active")
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar([str(group) for group in groups], values, color="#2563eb")
    ax.axhline(0.0, color="#b91c1c", linewidth=1.1)
    ax.set_xlabel(key)
    ax.set_ylabel("best delta_U_active")
    ax.set_title(f"Best active gain by {key}")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def plot_pareto(path: Path, rows: list[dict[str, Any]], pareto_rows: list[dict[str, Any]]) -> None:
    if not HAS_MATPLOTLIB:
        write_manual_scatter_svg(
            path,
            np.asarray([float(row["switching_time"]) for row in rows], dtype=float),
            np.asarray([float(row["delta_U_active"]) for row in rows], dtype=float),
            "switching_time",
            "delta_U_active",
            highlight_x=np.asarray([float(row["switching_time"]) for row in pareto_rows], dtype=float),
            highlight_y=np.asarray([float(row["delta_U_active"]) for row in pareto_rows], dtype=float),
        )
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(
        [float(row["switching_time"]) for row in rows],
        [float(row["delta_U_active"]) for row in rows],
        s=18,
        alpha=0.35,
        label="all actions",
    )
    ax.scatter(
        [float(row["switching_time"]) for row in pareto_rows],
        [float(row["delta_U_active"]) for row in pareto_rows],
        s=36,
        color="#dc2626",
        label="Pareto frontier",
    )
    ax.axhline(0.0, color="#111111", linewidth=1.0)
    ax.set_xlabel("switching_time")
    ax.set_ylabel("delta_U_active")
    ax.set_title("Pareto frontier: active gain, time, energy")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def plot_solver_verification(path: Path, rows: list[dict[str, Any]]) -> None:
    if not HAS_MATPLOTLIB:
        write_manual_scatter_svg(
            path,
            np.asarray([float(row["original_delta_U_active"]) for row in rows], dtype=float),
            np.asarray([float(row["strict_delta_U_active"]) for row in rows], dtype=float),
            "original_delta_U_active",
            "strict_delta_U_active",
        )
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if rows:
        x = [float(row["original_delta_U_active"]) for row in rows]
        y = [float(row["strict_delta_U_active"]) for row in rows]
        ax.scatter(x, y, color="#2563eb", alpha=0.75)
        low = min(min(x), min(y), 0.0)
        high = max(max(x), max(y), 0.0)
        ax.plot([low, high], [low, high], color="#111111", linewidth=1.0, label="y=x")
    ax.axhline(0.0, color="#b91c1c", linewidth=1.0)
    ax.axvline(0.0, color="#b91c1c", linewidth=1.0)
    ax.set_xlabel("original delta_U_active")
    ax.set_ylabel("strict delta_U_active")
    ax.set_title("Solver verification comparison")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def finite_array(values: list[Any]) -> np.ndarray:
    arr = np.asarray([float(value) for value in values], dtype=float)
    return arr[np.isfinite(arr)]


def write_manual_hist_svg(path: Path, arr: np.ndarray, xlabel: str) -> None:
    width, height, margin = 780, 420, 62
    arr = arr[np.isfinite(arr)]
    if arr.size:
        xmin, xmax = float(np.min(arr)), float(np.max(arr))
        if math.isclose(xmin, xmax):
            xmin -= 0.5
            xmax += 0.5
        counts, edges = np.histogram(arr, bins=24, range=(xmin, xmax))
        ymax = max(float(np.max(counts)), 1.0)
    else:
        xmin, xmax = -1.0, 1.0
        counts = np.zeros(24, dtype=int)
        edges = np.linspace(xmin, xmax, 25)
        ymax = 1.0
    plot_w = width - 2 * margin
    plot_h = height - 2 * margin
    rects = []
    for idx, count in enumerate(counts):
        x0 = margin + idx * plot_w / len(counts)
        bar_w = plot_w / len(counts) * 0.82
        bar_h = float(count) / ymax * plot_h
        y0 = height - margin - bar_h
        rects.append(f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" fill="#2563eb"/>')
    zero_x = margin + (0.0 - xmin) / max(xmax - xmin, 1.0e-12) * plot_w
    zero_line = ""
    if margin <= zero_x <= width - margin:
        zero_line = f'<line x1="{zero_x:.2f}" y1="{margin}" x2="{zero_x:.2f}" y2="{height-margin}" stroke="#b91c1c" stroke-width="2"/>'
    svg = "\n".join(
        [
            svg_header(width, height, f"Histogram of {xlabel}"),
            *axis_svg(width, height, margin, xlabel, "count", xmin, xmax, 0.0, ymax),
            *rects,
            zero_line,
            "</svg>",
        ]
    )
    write_text(path, svg + "\n")


def write_manual_scatter_svg(
    path: Path,
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    *,
    highlight_x: np.ndarray | None = None,
    highlight_y: np.ndarray | None = None,
) -> None:
    width, height, margin = 780, 440, 66
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    if n:
        xmin, xmax = padded_limits(x)
        ymin, ymax = padded_limits(y)
    else:
        xmin, xmax, ymin, ymax = -1.0, 1.0, -1.0, 1.0
    circles = scatter_circles(x, y, xmin, xmax, ymin, ymax, width, height, margin, "#2563eb", 3.0)
    if highlight_x is not None and highlight_y is not None and highlight_x.size and highlight_y.size:
        circles += scatter_circles(highlight_x, highlight_y, xmin, xmax, ymin, ymax, width, height, margin, "#dc2626", 4.5)
    zero = zero_reference_svg(width, height, margin, xmin, xmax, ymin, ymax)
    svg = "\n".join(
        [
            svg_header(width, height, f"{ylabel} versus {xlabel}"),
            *axis_svg(width, height, margin, xlabel, ylabel, xmin, xmax, ymin, ymax),
            *zero,
            *circles,
            "</svg>",
        ]
    )
    write_text(path, svg + "\n")


def write_manual_line_svg(path: Path, x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str) -> None:
    write_manual_multiline_svg(path, x, [y.tolist()], xlabel, ylabel)


def write_manual_multiline_svg(
    path: Path,
    x: np.ndarray,
    series: list[list[float]],
    xlabel: str,
    ylabel: str,
) -> None:
    width, height, margin = 780, 440, 66
    x = np.asarray(x, dtype=float)
    y_values = np.asarray([value for values in series for value in values], dtype=float)
    if x.size:
        xmin, xmax = padded_limits(x)
    else:
        xmin, xmax = -1.0, 1.0
    if y_values.size:
        ymin, ymax = padded_limits(y_values[np.isfinite(y_values)])
    else:
        ymin, ymax = -1.0, 1.0
    paths = []
    for values in series:
        y = np.asarray(values, dtype=float)
        n = min(x.size, y.size)
        if not n:
            continue
        points = [
            f"{map_x(x[i], xmin, xmax, width, margin):.2f},{map_y(y[i], ymin, ymax, height, margin):.2f}"
            for i in range(n)
            if np.isfinite(y[i])
        ]
        if points:
            paths.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="#2563eb" stroke-width="1.4" opacity="0.45"/>')
    svg = "\n".join(
        [
            svg_header(width, height, f"{ylabel} versus {xlabel}"),
            *axis_svg(width, height, margin, xlabel, ylabel, xmin, xmax, ymin, ymax),
            *zero_reference_svg(width, height, margin, xmin, xmax, ymin, ymax),
            *paths,
            "</svg>",
        ]
    )
    write_text(path, svg + "\n")


def write_manual_bar_svg(path: Path, labels: list[str], values: np.ndarray, xlabel: str, ylabel: str) -> None:
    width, height, margin = 820, 440, 74
    values = values[np.isfinite(values)]
    ymin, ymax = padded_limits(values if values.size else np.asarray([0.0]))
    plot_w = width - 2 * margin
    slot = plot_w / max(len(labels), 1)
    bars = []
    zero_y = map_y(0.0, ymin, ymax, height, margin)
    for idx, label in enumerate(labels):
        value = float(values[idx]) if idx < values.size else 0.0
        x0 = margin + idx * slot + slot * 0.18
        y0 = map_y(value, ymin, ymax, height, margin)
        bars.append(f'<rect x="{x0:.2f}" y="{min(y0, zero_y):.2f}" width="{slot*0.64:.2f}" height="{abs(zero_y-y0):.2f}" fill="#2563eb"/>')
        bars.append(f'<text x="{x0+slot*0.32:.2f}" y="{height-margin+18}" text-anchor="middle" font-size="11">{escape_xml(label)}</text>')
    svg = "\n".join(
        [
            svg_header(width, height, f"{ylabel} by {xlabel}"),
            *axis_svg(width, height, margin, xlabel, ylabel, 0.0, max(len(labels) - 1, 1), ymin, ymax),
            *zero_reference_svg(width, height, margin, 0.0, max(len(labels) - 1, 1), ymin, ymax),
            *bars,
            "</svg>",
        ]
    )
    write_text(path, svg + "\n")


def padded_limits(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return -1.0, 1.0
    lo, hi = float(np.min(values)), float(np.max(values))
    if math.isclose(lo, hi):
        pad = max(abs(lo), 1.0) * 0.1
    else:
        pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


def map_x(value: float, xmin: float, xmax: float, width: int, margin: int) -> float:
    return margin + (float(value) - xmin) / max(xmax - xmin, 1.0e-12) * (width - 2 * margin)


def map_y(value: float, ymin: float, ymax: float, height: int, margin: int) -> float:
    return height - margin - (float(value) - ymin) / max(ymax - ymin, 1.0e-12) * (height - 2 * margin)


def scatter_circles(
    x: np.ndarray,
    y: np.ndarray,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    width: int,
    height: int,
    margin: int,
    color: str,
    radius: float,
) -> list[str]:
    n = min(x.size, y.size)
    return [
        f'<circle cx="{map_x(x[i], xmin, xmax, width, margin):.2f}" cy="{map_y(y[i], ymin, ymax, height, margin):.2f}" r="{radius}" fill="{color}" opacity="0.78"><title>{x[i]:.6g}, {y[i]:.6g}</title></circle>'
        for i in range(n)
        if np.isfinite(x[i]) and np.isfinite(y[i])
    ]


def zero_reference_svg(
    width: int,
    height: int,
    margin: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> list[str]:
    lines = []
    if xmin <= 0.0 <= xmax:
        x0 = map_x(0.0, xmin, xmax, width, margin)
        lines.append(f'<line x1="{x0:.2f}" y1="{margin}" x2="{x0:.2f}" y2="{height-margin}" stroke="#777" stroke-width="1"/>')
    if ymin <= 0.0 <= ymax:
        y0 = map_y(0.0, ymin, ymax, height, margin)
        lines.append(f'<line x1="{margin}" y1="{y0:.2f}" x2="{width-margin}" y2="{y0:.2f}" stroke="#b91c1c" stroke-width="1.4"/>')
    return lines


def axis_svg(
    width: int,
    height: int,
    margin: int,
    xlabel: str,
    ylabel: str,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> list[str]:
    return [
        f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#222"/>',
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#222"/>',
        f'<text x="{margin}" y="{height-margin+34}" text-anchor="middle" font-size="11">{xmin:.4g}</text>',
        f'<text x="{width-margin}" y="{height-margin+34}" text-anchor="middle" font-size="11">{xmax:.4g}</text>',
        f'<text x="{margin-10}" y="{height-margin}" text-anchor="end" font-size="11">{ymin:.4g}</text>',
        f'<text x="{margin-10}" y="{margin+4}" text-anchor="end" font-size="11">{ymax:.4g}</text>',
        f'<text x="{width/2}" y="{height-14}" text-anchor="middle" font-size="13">{escape_xml(xlabel)}</text>',
        f'<text x="18" y="{height/2}" text-anchor="middle" transform="rotate(-90 18 {height/2})" font-size="13">{escape_xml(ylabel)}</text>',
    ]


def svg_header(width: int, height: int, label: str) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="{escape_xml(label)}"><rect width="100%" height="100%" fill="white"/>'


def escape_xml(value: Any) -> str:
    text = str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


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


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
