from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import pickle
from typing import Any

import numpy as np

from core.types import ContinuousPlacementTopAction
from policies.continuous_top_policy import ContinuousPlacementLayer1Policy
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    CONTINUOUS_INITIAL_PLACEMENT_MODES,
    DEFAULT_CONTINUOUS_CONFIG,
    SCENARIO9_SEED,
    build_state_combinations,
    load_continuous_stage1_config,
    make_scenario9_offset_env,
    state_combinations_hash,
)
from train.stage1_common import config_hash, heuristic_layer2_checksum
from train.train_continuous_layer1 import result_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Held-out greedy continuous Layer-1 evaluator"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONTINUOUS_CONFIG)
    parser.add_argument("--actor-checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--scenario-seed", type=int, default=SCENARIO9_SEED)
    parser.add_argument("--validation-offsets", default="2")
    parser.add_argument(
        "--validation-initial-placement-modes",
        default="compact_left,compact_center,full_aperture_uniform",
    )
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--trajectory-warmup-duration", type=int, default=2)
    parser.add_argument("--stale-warmup-steps", type=int, default=0)
    parser.add_argument("--position-std", type=float, default=0.20)
    parser.add_argument("--position-radius-wavelengths", type=float, default=1.0)
    parser.add_argument("--position-log-std-min", type=float, default=-4.0)
    parser.add_argument("--position-log-std-max", type=float, default=0.5)
    parser.add_argument("--beta-position", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20202)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if int(args.scenario_seed) != SCENARIO9_SEED:
        raise ValueError("Scenario-9 base seed must remain exactly 20202")
    if int(args.steps) <= 0:
        raise ValueError("held-out evaluator steps must be positive")
    offsets = tuple(int(item.strip()) for item in args.validation_offsets.split(","))
    modes = tuple(
        item.strip()
        for item in args.validation_initial_placement_modes.split(",")
        if item.strip()
    )
    unknown = sorted(set(modes).difference(CONTINUOUS_INITIAL_PLACEMENT_MODES))
    if unknown:
        raise ValueError(f"unknown validation placement modes: {unknown}")
    combinations = build_state_combinations(offsets, modes)
    run_dir = args.run_dir or (
        Path("runs")
        / "layer1_continuous_16rf"
        / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_heldout_evaluation")
    )
    run_dir.mkdir(parents=True, exist_ok=args.run_dir is not None)
    config = load_continuous_stage1_config(args.config, seed=SCENARIO9_SEED)
    rows: list[dict[str, Any]] = []
    actor_checksum = None
    final_stds = None
    for combination_index, combination in enumerate(combinations):
        env = make_scenario9_offset_env(
            config,
            int(combination["trajectory_offset_slow_steps"]),
            hbf_mode="fixed_direction_rank_one_communication_repair",
            trajectory_warmup_duration=args.trajectory_warmup_duration,
            initial_placement_mode=str(combination["initial_placement_mode"]),
            stale_warmup_steps=args.stale_warmup_steps,
        )
        encoder = PermutationAwareTopStateEncoder(config)
        encoded = encoder.encode(env.get_top_state())
        policy = ContinuousPlacementLayer1Policy(
            config,
            encoded.features.size,
            encoded.fa_embeddings.shape[1],
            position_std=args.position_std,
            position_radius_wavelengths=args.position_radius_wavelengths,
            position_log_std_min=args.position_log_std_min,
            position_log_std_max=args.position_log_std_max,
            beta_position=args.beta_position,
            random_seed=args.seed,
        )
        policy.load(args.actor_checkpoint)
        if actor_checksum is None:
            actor_checksum = policy.checksum()
            final_stds = policy.position_std_values().tolist()
        elif actor_checksum != policy.checksum():
            raise RuntimeError("held-out actor changed between trajectories")
        snapshot = env.get_full_snapshot()
        snapshot_hash = _snapshot_hash(snapshot)
        layer2_identity = heuristic_layer2_checksum(env.scheduler, config)
        trained_rows = _run_branch(
            env,
            snapshot,
            encoder,
            policy,
            layer2_identity,
            branch="trained_greedy",
            steps=args.steps,
        )
        stay_rows = _run_branch(
            env,
            snapshot,
            encoder,
            policy,
            layer2_identity,
            branch="always_stay",
            steps=args.steps,
        )
        if (
            trained_rows[0]["branch_initial_snapshot_hash"] != snapshot_hash
            or stay_rows[0]["branch_initial_snapshot_hash"] != snapshot_hash
        ):
            raise RuntimeError("held-out branches did not start from the same snapshot")
        for step, (trained, stay) in enumerate(
            zip(trained_rows, stay_rows, strict=True)
        ):
            rows.append(
                {
                    "combination_index": combination_index,
                    "scenario_seed": SCENARIO9_SEED,
                    "trajectory_offset": int(
                        combination["trajectory_offset_slow_steps"]
                    ),
                    "initial_placement_mode": combination[
                        "initial_placement_mode"
                    ],
                    "step": step,
                    "initial_snapshot_hash": snapshot_hash,
                    "trained_reward": trained["total_reward"],
                    "stay_reward": stay["total_reward"],
                    "reward_advantage": (
                        trained["total_reward"] - stay["total_reward"]
                    ),
                    "trained_stay": trained["stay"],
                    "trained_duration": trained["duration"],
                    "stay_logit": trained["stay_logit"],
                    "stay_probability": trained["stay_probability"],
                    "greedy_stay_decision": trained[
                        "greedy_stay_decision"
                    ],
                    "stay_probability_margin": trained[
                        "stay_probability_margin"
                    ],
                    "strong_move_preference": trained[
                        "strong_move_preference"
                    ],
                    "strong_stay_preference": trained[
                        "strong_stay_preference"
                    ],
                    "duration_logits": trained["duration_logits"],
                    "duration_probabilities": trained[
                        "duration_probabilities"
                    ],
                    "greedy_duration": trained["greedy_duration"],
                    "position_residual_mean_norm": trained[
                        "position_residual_mean_norm"
                    ],
                    "position_residual_std": trained[
                        "position_residual_std"
                    ],
                    "maximum_greedy_displacement_m": trained[
                        "maximum_greedy_displacement_m"
                    ],
                    "median_greedy_displacement_m": trained[
                        "median_greedy_displacement_m"
                    ],
                    "policy_moved_FA_fraction": trained[
                        "moved_FA_fraction"
                    ],
                    "policy_moved_element_fraction": trained[
                        "moved_element_fraction"
                    ],
                    "stay_duration": stay["duration"],
                    "trained_moved_fa_fraction": trained["moved_fa_fraction"],
                    "trained_moved_element_fraction": trained[
                        "moved_element_fraction"
                    ],
                    "trained_displacement_q50_m": trained[
                        "displacement_q50_m"
                    ],
                    "trained_displacement_q90_m": trained[
                        "displacement_q90_m"
                    ],
                    "trained_sensing_utility": trained["sensing_utility"],
                    "stay_sensing_utility": stay["sensing_utility"],
                    "trained_rate_violation": trained[
                        "active_user_rate_violation"
                    ],
                    "stay_rate_violation": stay["active_user_rate_violation"],
                    "trained_queue_backlog_bits": trained[
                        "queue_backlog_bits"
                    ],
                    "stay_queue_backlog_bits": stay["queue_backlog_bits"],
                    "trained_queue_drop_bits": trained["queue_drop_bits"],
                    "stay_queue_drop_bits": stay["queue_drop_bits"],
                    "trained_switching_time_seconds": trained[
                        "switching_time_seconds"
                    ],
                    "trained_switching_energy_joules": trained[
                        "switching_energy_joules"
                    ],
                    "trained_fd_status": trained["fd_status"],
                    "stay_fd_status": stay["fd_status"],
                    "trained_hbf_status": trained["hbf_status"],
                    "stay_hbf_status": stay["hbf_status"],
                    "trained_hbf_power_match_error": trained[
                        "hbf_power_match_error"
                    ],
                    "stay_hbf_power_match_error": stay[
                        "hbf_power_match_error"
                    ],
                    "trained_scientifically_valid": trained[
                        "scientifically_valid"
                    ],
                    "stay_scientifically_valid": stay[
                        "scientifically_valid"
                    ],
                    "trained_reward_breakdown": trained[
                        "raw_reward_breakdown"
                    ],
                    "stay_reward_breakdown": stay["raw_reward_breakdown"],
                    "trained_per_user_actual_hbf_rate_by_interval_bps": trained[
                        "per_user_actual_hbf_rate_by_interval_bps"
                    ],
                    "stay_per_user_actual_hbf_rate_by_interval_bps": stay[
                        "per_user_actual_hbf_rate_by_interval_bps"
                    ],
                    "trained_per_user_departure_bits": trained[
                        "queue_departure_bits_per_user"
                    ],
                    "stay_per_user_departure_bits": stay[
                        "queue_departure_bits_per_user"
                    ],
                    "trained_per_user_queue_backlog_bits": trained[
                        "queue_backlog_bits_per_user"
                    ],
                    "stay_per_user_queue_backlog_bits": stay[
                        "queue_backlog_bits_per_user"
                    ],
                    "trained_communication_coverage": trained[
                        "communication_coverage_every_interval"
                    ],
                    "stay_communication_coverage": stay[
                        "communication_coverage_every_interval"
                    ],
                    "trained_sensing_coverage": trained[
                        "sensing_coverage_every_interval"
                    ],
                    "stay_sensing_coverage": stay[
                        "sensing_coverage_every_interval"
                    ],
                    "trained_assigned_rho_cs_quantiles": trained[
                        "assigned_rho_cs_quantiles"
                    ],
                    "stay_assigned_rho_cs_quantiles": stay[
                        "assigned_rho_cs_quantiles"
                    ],
                    "trained_scheduler_threshold_relaxations": trained.get(
                        "scheduler_threshold_relaxation_count_by_interval", []
                    ),
                    "stay_scheduler_threshold_relaxations": stay.get(
                        "scheduler_threshold_relaxation_count_by_interval", []
                    ),
                }
            )
        _write_csv(run_dir / "heldout_trajectory_results.csv", rows)
    summary = _summarize(rows)
    summary.update(
        {
            "scenario_seed": SCENARIO9_SEED,
            "state_combinations": list(combinations),
            "state_combinations_hash": state_combinations_hash(combinations),
            "actor_checkpoint": str(args.actor_checkpoint),
            "actor_checksum": actor_checksum,
            "final_position_std_values": final_stds,
            "position_radius_wavelengths": float(args.position_radius_wavelengths),
            "position_radius_meters": float(
                args.position_radius_wavelengths * config.wavelength
            ),
            "config_hash": config_hash(config),
            "steps_per_branch": int(args.steps),
            "branches_start_from_identical_state_and_rng": True,
            "branches_evolve_continuously_after_fork": True,
        }
    )
    _atomic_write_json(run_dir / "heldout_evaluation_summary.json", summary)
    _atomic_write_text(
        run_dir / "heldout_evaluation_report.txt", _report(summary)
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def _run_branch(
    env,
    initial_snapshot: dict[str, Any],
    encoder: PermutationAwareTopStateEncoder,
    policy: ContinuousPlacementLayer1Policy,
    layer2_identity: str,
    *,
    branch: str,
    steps: int,
) -> list[dict[str, Any]]:
    env.restore_full_snapshot(initial_snapshot)
    branch_initial_snapshot_hash = _snapshot_hash(env.get_full_snapshot())
    rows = []
    for step in range(int(steps)):
        encoded = encoder.encode(env.get_top_state())
        soft_outputs = policy.soft_policy_outputs(encoded)
        greedy = policy.greedy_action(encoded)
        action = (
            greedy
            if branch == "trained_greedy"
            else ContinuousPlacementTopAction(
                True,
                np.zeros(
                    (env.config.num_fa, env.config.num_active_ports_per_fa),
                    dtype=float,
                ),
                greedy.duration,
            )
        )
        result = env.step_top(action)
        row = result_row(
            env,
            result,
            0,
            step,
            step,
            action,
            layer2_identity,
        )
        row["branch_initial_snapshot_hash"] = branch_initial_snapshot_hash
        row.update(soft_outputs)
        rows.append(row)
    return rows


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["initial_placement_mode"]), []).append(row)
    by_mode = {}
    for mode, values in grouped.items():
        advantages = np.asarray([row["reward_advantage"] for row in values])
        by_mode[mode] = {
            "steps": len(values),
            "cumulative_trained_reward": float(
                np.sum([row["trained_reward"] for row in values])
            ),
            "cumulative_stay_reward": float(
                np.sum([row["stay_reward"] for row in values])
            ),
            "cumulative_stay_baseline_advantage": float(np.sum(advantages)),
            "mean_step_advantage": float(np.mean(advantages)),
            "move_frequency": float(
                np.mean([not bool(row["trained_stay"]) for row in values])
            ),
            "stay_frequency": float(
                np.mean([bool(row["trained_stay"]) for row in values])
            ),
            "mean_stay_probability": float(
                np.mean([row["stay_probability"] for row in values])
            ),
            "mean_stay_probability_margin": float(
                np.mean([row["stay_probability_margin"] for row in values])
            ),
            "strong_move_preference_fraction": float(
                np.mean([row["strong_move_preference"] for row in values])
            ),
            "strong_stay_preference_fraction": float(
                np.mean([row["strong_stay_preference"] for row in values])
            ),
            "trained_duration_distribution": _count_values(
                [int(row["trained_duration"]) for row in values]
            ),
            "stay_duration_distribution": _count_values(
                [int(row["stay_duration"]) for row in values]
            ),
            "mean_moved_fa_fraction": float(
                np.mean([row["trained_moved_fa_fraction"] for row in values])
            ),
            "mean_moved_element_fraction": float(
                np.mean(
                    [row["trained_moved_element_fraction"] for row in values]
                )
            ),
            "communication_coverage_pass": all(
                bool(row["trained_communication_coverage"]) for row in values
            ),
            "sensing_coverage_pass": all(
                bool(row["trained_sensing_coverage"]) for row in values
            ),
        }
    valid = all(
        bool(row["trained_scientifically_valid"])
        and bool(row["stay_scientifically_valid"])
        for row in rows
    )
    return {
        "trajectory_count": len(
            {(row["trajectory_offset"], row["initial_placement_mode"]) for row in rows}
        ),
        "paired_step_count": len(rows),
        "scientifically_valid": valid,
        "results_by_initial_placement_mode": by_mode,
    }


def _count_values(values: list[int]) -> dict[str, int]:
    return {
        str(value): sum(item == value for item in values)
        for value in sorted(set(values))
    }


def _report(summary: dict[str, Any]) -> str:
    lines = [
        "Held-out continuous Layer-1 evaluation",
        "",
        f"Trajectory count: {summary['trajectory_count']}",
        f"Paired step count: {summary['paired_step_count']}",
        f"Scientifically valid: {summary['scientifically_valid']}",
        "",
    ]
    for mode, values in summary["results_by_initial_placement_mode"].items():
        lines.append(f"{mode}: {json.dumps(values, sort_keys=True)}")
    lines.extend(
        [
            "",
            "This held-out Scenario-9 evaluation is not a generalization claim.",
        ]
    )
    return "\n".join(lines) + "\n"


def _snapshot_hash(snapshot: dict[str, Any]) -> str:
    return hashlib.sha256(pickle.dumps(snapshot, protocol=5)).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_write_json(path: Path, value: Any) -> None:
    _atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True))


def _atomic_write_text(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


if __name__ == "__main__":
    main()
