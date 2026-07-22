from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from core.metrics import active_user_qos_metrics
from core.ports import default_port_indices, random_port_indices
from core.types import ScheduleAction, SystemConfig, TopAction
from envs.protocol_env import ProtocolEnv
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.neural_scheduler import NeuralScheduler
from train.train_full_model import build_csi_for_ports, make_env, sample_scenario


def make_training_case(
    config: SystemConfig,
    args,
    rng: np.random.Generator,
    teacher: HeuristicCSIAwareScheduler | None = None,
) -> dict[str, Any]:
    scenario = sample_scenario(
        config,
        rng,
        scatterers_per_link=getattr(args, "scatterers_per_link", 2),
        initial_queue_load_max=getattr(args, "initial_queue_load_max", 0.20),
        user_speed_mps=getattr(args, "user_speed_mps", 0.0),
        target_speed_mps=getattr(args, "target_speed_mps", 0.0),
    )
    port_indices = random_port_indices(config, rng)
    csi = build_csi_for_ports(config, scenario, port_indices)
    q_buf = rng.uniform(0.0, config.queue_max_bits * 0.25, size=config.num_users)
    rate_violation = rng.uniform(0.0, getattr(args, "rate_min", 1.0), size=config.num_users)
    sensing_history = rng.uniform(0.0, 3.0, size=config.num_objects)
    scheduler = HeuristicCSIAwareScheduler(config) if teacher is None else teacher
    target = scheduler.schedule(csi, q_buf, rate_violation, sensing_history)
    gap_enabled = config.layer2_gap_input_mode != "disabled"
    if gap_enabled and (csi.pre_gap_comm is None or csi.pre_gap_sense is None):
        raise RuntimeError("gap-enabled Layer-2 pretraining requires predecision gap tensors")
    if gap_enabled:
        comm_valid = np.all(np.isfinite(csi.pre_gap_comm), axis=-1)
        sense_valid = np.all(np.isfinite(csi.pre_gap_sense), axis=-1)
        rb_gap_summary = np.zeros((config.num_rb, csi.pre_gap_comm.shape[-1]))
        for b in range(config.num_rb):
            values = np.concatenate(
                [csi.pre_gap_comm[:, b], csi.pre_gap_sense[:, b]], axis=0
            )
            rb_gap_summary[b] = np.mean(values, axis=0)
    else:
        comm_valid = np.zeros((config.num_users, config.num_rb), dtype=bool)
        sense_valid = np.zeros((config.num_objects, config.num_rb), dtype=bool)
        rb_gap_summary = np.zeros((config.num_rb, 0), dtype=float)
    return {
        "scenario": scenario,
        "port_indices": port_indices,
        "csi": csi,
        "pre_gap_comm": csi.pre_gap_comm,
        "pre_gap_sense": csi.pre_gap_sense,
        "rb_gap_summary": rb_gap_summary,
        "gap_valid_masks": {"comm": comm_valid, "sense": sense_valid},
        "q_buf": q_buf,
        "rate_violation": rate_violation,
        "sensing_history": sensing_history,
        "target": target,
    }


def make_validation_cases(
    config: SystemConfig,
    args,
    rng: np.random.Generator,
    count: int,
) -> list[dict[str, Any]]:
    teacher = HeuristicCSIAwareScheduler(config)
    return [make_training_case(config, args, rng, teacher) for _ in range(max(count, 0))]


def evaluate_imitation_cases(
    scheduler: NeuralScheduler,
    cases: list[dict[str, Any]],
) -> dict[str, float]:
    if not cases:
        return {
            "bc_loss": np.nan,
            "comm_bc_loss": np.nan,
            "sensing_bc_loss": np.nan,
            "comm_match_rate": np.nan,
            "sensing_match_rate": np.nan,
            "exact_schedule_match_rate": np.nan,
        }
    totals = {
        "bc_loss": 0.0,
        "comm_bc_loss": 0.0,
        "sensing_bc_loss": 0.0,
        "comm_match_rate": 0.0,
        "sensing_match_rate": 0.0,
        "exact_schedule_match_rate": 0.0,
    }
    old_stochastic = scheduler.stochastic
    scheduler.stochastic = False
    for case in cases:
        target: ScheduleAction = case["target"]
        losses = scheduler.behavior_cloning_loss(
            case["csi"],
            case["q_buf"],
            case["rate_violation"],
            case["sensing_history"],
            target,
        )
        pred = scheduler.greedy_action(
            case["csi"],
            case["q_buf"],
            case["rate_violation"],
            case["sensing_history"],
        ).action
        totals["bc_loss"] += losses["bc_loss"]
        totals["comm_bc_loss"] += losses["comm_bc_loss"]
        totals["sensing_bc_loss"] += losses["sensing_bc_loss"]
        totals["comm_match_rate"] += float(np.mean(pred.M_c == target.M_c))
        totals["sensing_match_rate"] += float(np.mean(pred.M_s == target.M_s))
        totals["exact_schedule_match_rate"] += float(
            np.array_equal(pred.M_c, target.M_c)
            and np.array_equal(pred.M_s, target.M_s)
        )
    scheduler.stochastic = old_stochastic
    return {key: float(value / len(cases)) for key, value in totals.items()}


def evaluate_scheduler_downstream(
    config: SystemConfig,
    args,
    scheduler,
    scenarios: list[dict[str, Any]],
    *,
    port_mode: str = "fixed",
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    generator = np.random.default_rng(config.random_seed) if rng is None else rng
    old_stochastic = getattr(scheduler, "stochastic", False)
    if hasattr(scheduler, "stochastic"):
        scheduler.stochastic = False
    rewards = []
    sensing = []
    rate_violations = []
    slack_values = []
    for scenario in scenarios:
        env = make_env(config, args, scheduler, scenario)
        if port_mode == "random":
            port_indices = random_port_indices(config, generator)
        else:
            port_indices = default_port_indices(config)
        result = env.step_top(TopAction(port_indices, config.duration_max))
        rewards.append(float(result.reward))
        sensing.append(float(result.sensing_avg))
        rate_violations.append(
            active_user_qos_metrics(
                result.rate_avg, np.asarray(args.rate_min), result.active_users
            )["qos_violation"]
        )
        slack_values.append(_mean_fast_slack(env))
    if hasattr(scheduler, "stochastic"):
        scheduler.stochastic = old_stochastic
    return {
        "downstream_reward": float(np.mean(rewards)) if rewards else np.nan,
        "downstream_sensing": float(np.mean(sensing)) if sensing else np.nan,
        "downstream_rate_violation": (
            float(np.mean(rate_violations)) if rate_violations else np.nan
        ),
        "downstream_sinr_slack": float(np.mean(slack_values)) if slack_values else np.nan,
    }


def evaluate_named_methods(
    config: SystemConfig,
    args,
    methods: dict[str, tuple[Any, np.ndarray | None]],
    scenarios: list[dict[str, Any]],
    output_csv: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, (scheduler, ports) in methods.items():
        old_stochastic = getattr(scheduler, "stochastic", False)
        if hasattr(scheduler, "stochastic"):
            scheduler.stochastic = False
        for scenario_idx, scenario in enumerate(scenarios):
            env = make_env(config, args, scheduler, scenario)
            port_indices = default_port_indices(config) if ports is None else ports
            result = env.step_top(TopAction(port_indices, config.duration_max))
            rows.append(
                {
                    "method": name,
                    "scenario": scenario_idx,
                    "reward": float(result.reward),
                    "sensing_avg": float(result.sensing_avg),
                    "rate_avg_mean": float(np.mean(result.rate_avg)),
                    "mean_rate_violation": active_user_qos_metrics(
                        result.rate_avg,
                        np.asarray(args.rate_min),
                        result.active_users,
                    )["qos_violation"],
                    "queue_mean": float(np.mean(result.queue_lengths)),
                    "top_reward": float(result.reward),
                    "fast_reward": float(
                        np.mean([record["fast_reward"] for record in env.last_fast_records])
                    ),
                    "movement_time": float(result.tau_sw),
                    "movement_energy": float(result.e_sw),
                    "port_changed_rate": float(env.last_switching["moved_fa_count"] > 0),
                    "mean_movement_distance": float(env.last_switching["total_distance"]),
                    "duration": int(result.duration),
                    "fd_sinr_slack": _mean_fast_slack(env),
                }
            )
        if hasattr(scheduler, "stochastic"):
            scheduler.stochastic = old_stochastic
    write_csv(output_csv, rows)
    return rows


def summarize_rows(rows: list[dict[str, Any]], group_key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row[group_key]), []).append(row)
    summary = []
    for key, group in grouped.items():
        numeric_keys = [
            item
            for item in group[0]
            if item != group_key and isinstance(group[0][item], (int, float, np.floating))
        ]
        out: dict[str, Any] = {group_key: key}
        for metric in numeric_keys:
            out[metric] = float(np.mean([float(row[metric]) for row in group]))
        summary.append(out)
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _mean_fast_slack(env: ProtocolEnv) -> float:
    values = []
    for record in env.last_fast_records:
        fd_result = record.get("fd_result")
        if fd_result is not None:
            values.append(float(np.mean(np.maximum(fd_result.xi, 0.0))))
    return float(np.mean(values)) if values else 0.0
