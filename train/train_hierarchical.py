from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from core.metrics import active_user_qos_metrics
from core.ports import default_port_indices
from core.types import TopAction
from envs.protocol_env import ProtocolEnv
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.neural_scheduler import NeuralScheduler
from policies.top_port_manager import DiscreteTopPortManager, top_state_to_tensor
from train.scheduler_training_utils import write_csv, write_json
from train.train_full_model import (
    build_training_config,
    make_env,
    run_port_sweep_diagnostics,
    sample_scenario,
)
from train.train_scheduler_imitation import add_system_args


STAGES = {
    "diagnostics",
    "train_layer1",
    "pretrain_layer2",
    "finetune_layer2",
    "joint",
    "evaluate",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run staged hierarchical ISAC-FAS training.")
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "hierarchical")
    parser.add_argument("--resume-top-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-scheduler-checkpoint", type=Path, default=None)
    parser.add_argument("--bc-scheduler-checkpoint", type=Path, default=None)
    parser.add_argument("--rl-scheduler-checkpoint", type=Path, default=None)
    parser.add_argument("--joint-top-checkpoint", type=Path, default=None)
    parser.add_argument("--joint-scheduler-checkpoint", type=Path, default=None)
    parser.add_argument("--eval-scenarios", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--top-lr", type=float, default=0.005)
    parser.add_argument("--scheduler-lr", type=float, default=0.003)
    parser.add_argument("--value-lr", type=float, default=0.006)
    parser.add_argument("--scheduler-entropy", type=float, default=0.003)
    parser.add_argument("--joint-freeze-top-steps", type=int, default=20)
    parser.add_argument("--diagnostic-scenarios", type=int, default=3)
    parser.add_argument("--diagnostic-random-actions", type=int, default=8)
    parser.add_argument("--diagnostic-local-mutations", type=int, default=8)
    add_system_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = _create_run_dir(args.output_dir / args.stage)
    start = time.perf_counter()
    if args.stage == "diagnostics":
        diagnostics_stage(args, run_dir)
    elif args.stage == "train_layer1":
        run_subprocess_stage(
            "train.train_layer1_frozen_heuristic",
            args,
            run_dir,
            [
                "--phase",
                "all",
                "--run-dir",
                str(run_dir),
                "--use-hbf",
            ],
            propagate_system_overrides=False,
        )
    elif args.stage == "pretrain_layer2":
        run_subprocess_stage(
            "train.train_scheduler_imitation",
            args,
            run_dir,
            [
                "--steps",
                str(args.steps),
                "--validation-samples",
                str(max(8, min(64, args.steps // 2))),
                "--validation-scenarios",
                "3",
                "--eval-every",
                str(max(1, args.steps // 4)),
                "--output-dir",
                str(run_dir),
            ],
        )
    elif args.stage == "finetune_layer2":
        extra = [
            "--steps",
            str(args.steps),
            "--validation-scenarios",
            "3",
            "--eval-every",
            str(max(1, args.steps // 4)),
            "--output-dir",
            str(run_dir),
        ]
        if args.resume_scheduler_checkpoint:
            extra += ["--resume-scheduler-checkpoint", str(args.resume_scheduler_checkpoint)]
        if args.resume_top_checkpoint:
            extra += ["--resume-top-checkpoint", str(args.resume_top_checkpoint)]
        run_subprocess_stage("train.train_scheduler_drl", args, run_dir, extra)
    elif args.stage == "joint":
        joint_stage(args, run_dir)
    elif args.stage == "evaluate":
        evaluate_stage(args, run_dir)
    write_json(
        run_dir / "stage_timing.json",
        {"stage": args.stage, "elapsed_seconds": time.perf_counter() - start},
    )
    print(f"[hier] stage={args.stage} done run_dir={run_dir}")


def diagnostics_stage(args: argparse.Namespace, run_dir: Path) -> None:
    config = build_training_config(args)
    scheduler = HeuristicCSIAwareScheduler(config)
    rows: list[dict[str, Any]] = []
    for idx in range(args.diagnostic_scenarios):
        rng = np.random.default_rng(args.seed + idx)
        scenario = sample_scenario(
            config,
            rng,
            scatterers_per_link=args.scatterers_per_link,
            initial_queue_load_max=args.initial_queue_load_max,
            user_speed_mps=args.user_speed_mps,
            target_speed_mps=args.target_speed_mps,
        )
        csv_path = run_port_sweep_diagnostics(
            config,
            args,
            scheduler,
            scenario,
            rng,
            run_dir / f"port_sweep_seed_{args.seed + idx}.csv",
            num_random_actions=args.diagnostic_random_actions,
            num_local_mutations=args.diagnostic_local_mutations,
        )
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                row["diagnostic_seed"] = args.seed + idx
                rows.append(row)
    write_csv(run_dir / "port_sweep_all.csv", rows)
    moving_beats_stay = any(
        float(row["port_changed"]) > 0.0 and float(row["delta_reward_vs_stay"]) > 0.0
        for row in rows
    )
    write_json(
        run_dir / "summary.json",
        {
            "diagnostic_scenarios": args.diagnostic_scenarios,
            "moving_action_beats_stay": moving_beats_stay,
            "port_sweep_all_csv": str(run_dir / "port_sweep_all.csv"),
        },
    )
    print(f"[hier:diagnostics] moving_action_beats_stay={moving_beats_stay}")


def joint_stage(args: argparse.Namespace, run_dir: Path) -> None:
    config = build_training_config(args)
    rng = np.random.default_rng(args.seed)
    teacher = HeuristicCSIAwareScheduler(config)
    top_policy = _make_top_policy(config, args)
    if args.resume_top_checkpoint is not None:
        top_policy.load(str(args.resume_top_checkpoint))
    scheduler = NeuralScheduler(
        config, hidden_dim=args.hidden_dim, random_seed=args.seed + 7, stochastic=True
    )
    if args.resume_scheduler_checkpoint is not None:
        scheduler.load(str(args.resume_scheduler_checkpoint))
    rows = []
    top_baseline = 0.0
    best_reward = -np.inf
    for step in range(1, args.steps + 1):
        scenario = sample_scenario(
            config,
            rng,
            scatterers_per_link=args.scatterers_per_link,
            initial_queue_load_max=args.initial_queue_load_max,
            user_speed_mps=args.user_speed_mps,
            target_speed_mps=args.target_speed_mps,
        )
        row, top_baseline = joint_rollout_step(
            config,
            args,
            top_policy,
            scheduler,
            teacher,
            scenario,
            rng,
            top_baseline=top_baseline,
            update_top=step > args.joint_freeze_top_steps,
            update_scheduler=True,
        )
        row["step"] = step
        rows.append(row)
        scheduler.save(str(run_dir / "latest_scheduler_joint.npz"))
        top_policy.save(str(run_dir / "latest_top_joint.npz"))
        if row["top_reward"] > best_reward:
            best_reward = row["top_reward"]
            scheduler.save(str(run_dir / "best_scheduler_joint.npz"))
            top_policy.save(str(run_dir / "best_top_joint.npz"))
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            print(
                "[hier:joint] step={} top={:.4f} fast={:.4f} D={} moved={} "
                "fast_count={}".format(
                    step,
                    row["top_reward"],
                    row["fast_reward"],
                    row["duration"],
                    row["port_changed"],
                    row["fast_reward_count"],
                )
            )
    write_csv(run_dir / "joint_metrics.csv", rows)
    write_json(
        run_dir / "summary.json",
        {
            "best_top_reward": best_reward,
            "latest_top_checkpoint": str(run_dir / "latest_top_joint.npz"),
            "latest_scheduler_checkpoint": str(run_dir / "latest_scheduler_joint.npz"),
            "best_top_checkpoint": str(run_dir / "best_top_joint.npz"),
            "best_scheduler_checkpoint": str(run_dir / "best_scheduler_joint.npz"),
            "joint_metrics_csv": str(run_dir / "joint_metrics.csv"),
        },
    )


def joint_rollout_step(
    config,
    args,
    top_policy,
    scheduler,
    teacher,
    scenario,
    rng,
    *,
    top_baseline: float,
    update_top: bool,
    update_scheduler: bool,
) -> tuple[dict[str, Any], float]:
    scheduler.stochastic = True
    env = make_env(config, args, scheduler, scenario)
    top_features = top_state_to_tensor(env.get_top_state(), config)
    top_action = top_policy.sample_action(top_policy(top_features), rng)
    cycle = env.step_top(top_action)
    fast_rewards = [float(record["fast_reward"]) for record in env.last_fast_records]
    if len(fast_rewards) != top_action.duration:
        raise RuntimeError("joint rollout must produce D_tau fast rewards")
    update_metrics = []
    if update_scheduler:
        for record in env.last_fast_records:
            update = scheduler.actor_critic_update(
                record["csi"],
                record["q_buf"],
                record["rate_violation"],
                    record["sensing_schedule_count_history"],
                record["schedule"],
                record["fast_reward"],
                learning_rate=args.scheduler_lr,
                value_learning_rate=args.value_lr,
                entropy_coef=args.scheduler_entropy,
            )
            target = teacher.schedule(
                record["csi"],
                record["q_buf"],
                record["rate_violation"],
                record["sensing_schedule_count_history"],
            )
            bc = scheduler.supervised_update(
                record["csi"],
                record["q_buf"],
                record["rate_violation"],
                record["sensing_schedule_count_history"],
                target,
                learning_rate=args.scheduler_lr,
                weight=0.02,
            )
            update_metrics.append({**update, **bc})
    top_baseline = 0.9 * float(top_baseline) + 0.1 * float(cycle.reward)
    top_advantage = float(cycle.reward) - top_baseline
    if update_top:
        top_policy.reinforce_update(
            top_features,
            top_action,
            top_advantage,
            learning_rate=args.top_lr,
            entropy_coef=config.top_entropy_weight_final,
        )
    mean_updates = _mean_dicts(update_metrics)
    row = {
        "top_reward": float(cycle.reward),
        "fast_reward": float(np.mean(fast_rewards)),
        "fast_reward_count": len(fast_rewards),
        "duration": int(top_action.duration),
        "sensing_avg": float(cycle.sensing_avg),
        "rate_avg_mean": float(np.mean(cycle.rate_avg)),
        "queue_mean": float(np.mean(cycle.queue_lengths)),
        "movement_time": float(cycle.tau_sw),
        "movement_energy": float(cycle.e_sw),
        "movement_distance": float(env.last_switching["total_distance"]),
        "port_changed": float(env.last_switching["moved_fa_count"] > 0),
        "top_updated": float(update_top),
        "top_advantage": float(top_advantage),
        **mean_updates,
    }
    return row, top_baseline


def evaluate_stage(args: argparse.Namespace, run_dir: Path) -> None:
    config = build_training_config(args)
    rng = np.random.default_rng(args.seed)
    scenarios = [
        sample_scenario(
            config,
            rng,
            scatterers_per_link=args.scatterers_per_link,
            initial_queue_load_max=args.initial_queue_load_max,
            user_speed_mps=args.user_speed_mps,
            target_speed_mps=args.target_speed_mps,
        )
        for _ in range(args.eval_scenarios)
    ]
    heuristic = HeuristicCSIAwareScheduler(config)
    methods: list[tuple[str, Any, Any | None]] = [
        ("fixed_heuristic", heuristic, None),
    ]
    top_policy = _make_top_policy(config, args)
    top_path = args.resume_top_checkpoint or args.joint_top_checkpoint
    if top_path is not None:
        top_policy.load(str(top_path))
        methods.append(("trained_layer1_heuristic", heuristic, top_policy))
    for label, ckpt in (
        ("layer1_imitation_scheduler", args.bc_scheduler_checkpoint),
        ("layer1_drl_scheduler", args.rl_scheduler_checkpoint or args.resume_scheduler_checkpoint),
        ("joint_hierarchical", args.joint_scheduler_checkpoint),
    ):
        if ckpt is None:
            continue
        scheduler = NeuralScheduler(config, hidden_dim=args.hidden_dim, stochastic=False)
        scheduler.load(str(ckpt))
        methods.append((label, scheduler, top_policy if top_path is not None else None))

    rows = []
    for method, scheduler, method_top in methods:
        old_stochastic = getattr(scheduler, "stochastic", False)
        if hasattr(scheduler, "stochastic"):
            scheduler.stochastic = False
        for scenario_idx, scenario in enumerate(scenarios):
            env = make_env(config, args, scheduler, scenario)
            if method_top is None:
                top_action = TopAction(default_port_indices(config), config.duration_max)
            else:
                features = top_state_to_tensor(env.get_top_state(), config)
                top_action = method_top.greedy_action(method_top(features))
            result = env.step_top(top_action)
            rows.append(
                {
                    "method": method,
                    "scenario": scenario_idx,
                    "reward": float(result.reward),
                    "wall_clock_sensing_avg": float(result.sensing_avg),
                    "per_user_wall_clock_rate": result.rate_avg.tolist(),
                    "mean_rate_violation": active_user_qos_metrics(
                        result.rate_avg,
                        np.asarray(args.rate_min),
                        result.active_users,
                    )["qos_violation"],
                    "queue_backlog": float(np.mean(result.queue_lengths)),
                    "fd_sinr_slack": float(
                        np.mean(
                            [
                                record["fast_reward_breakdown"][
                                    "normalized_fd_sinr_slack"
                                ]
                                for record in env.last_fast_records
                            ]
                        )
                    ),
                    "top_reward": float(result.reward),
                    "fast_reward": float(
                        np.mean([record["fast_reward"] for record in env.last_fast_records])
                    ),
                    "movement_time": float(result.tau_sw),
                    "movement_energy": float(result.e_sw),
                    "port_changed_rate": float(env.last_switching["moved_fa_count"] > 0),
                    "mean_movement_distance": float(env.last_switching["total_distance"]),
                    "duration": int(result.duration),
                }
            )
        if hasattr(scheduler, "stochastic"):
            scheduler.stochastic = old_stochastic
    write_csv(run_dir / "per_episode_metrics.csv", rows)
    summary = _summarize_methods(rows)
    write_csv(run_dir / "evaluation_summary.csv", summary)
    write_json(
        run_dir / "checkpoint_manifest.json",
        {
            "resume_top_checkpoint": args.resume_top_checkpoint,
            "bc_scheduler_checkpoint": args.bc_scheduler_checkpoint,
            "rl_scheduler_checkpoint": args.rl_scheduler_checkpoint,
            "joint_top_checkpoint": args.joint_top_checkpoint,
            "joint_scheduler_checkpoint": args.joint_scheduler_checkpoint,
        },
    )
    _write_report(run_dir / "final_report.txt", summary)


def run_subprocess_stage(
    module: str,
    args: argparse.Namespace,
    run_dir: Path,
    extra: list[str],
    *,
    propagate_system_overrides: bool = True,
) -> None:
    command = build_subprocess_command(
        module,
        args,
        extra,
        propagate_system_overrides=propagate_system_overrides,
    )
    config = build_training_config(args)
    resolved = dataclasses.asdict(config)
    config_payload = json.dumps(
        _json_ready(resolved), sort_keys=True, separators=(",", ":")
    )
    write_json(
        run_dir / "subprocess_command.json",
        {
            "command": command,
            "command_text": subprocess.list2cmdline(command),
            "resolved_system_config": resolved,
            "config_hash": hashlib.sha256(config_payload.encode("utf-8")).hexdigest(),
        },
    )
    subprocess.run(command, check=True)


def build_subprocess_command(
    module: str,
    args: argparse.Namespace,
    extra: list[str],
    *,
    propagate_system_overrides: bool = True,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        module,
        "--seed",
        str(args.seed),
        *extra,
    ]
    if args.config is not None:
        command += ["--config", str(args.config)]
    if propagate_system_overrides and getattr(args, "solver_max_iters", None) is not None:
        command += ["--solver-max-iters", str(args.solver_max_iters)]
    override_flags = (
        ("gamma_min", "--gamma-min"),
        ("rate_min", "--rate-min"),
        ("num_rb", "--num-rb"),
        ("num_users", "--num-users"),
        ("num_objects", "--num-objects"),
        ("num_fa", "--num-fa"),
        ("num_candidate_ports", "--num-candidate-ports"),
        ("active_ports_per_fa", "--active-ports-per-fa"),
        ("num_rf_chains", "--num-rf-chains"),
        ("duration_max", "--duration-max"),
        ("g_max", "--g-max"),
        ("u_max", "--u-max"),
        ("fd_backend", "--fd-backend"),
        ("traffic_arrival_lambda", "--traffic-arrival-lambda"),
        ("packet_size_bits", "--packet-size-bits"),
        ("queue_max_bits", "--queue-max-bits"),
        ("port_movement_speed", "--port-movement-speed"),
        ("port_movement_power", "--port-movement-power"),
    )
    if propagate_system_overrides:
        for arg_name, flag in override_flags:
            value = getattr(args, arg_name, None)
            if value is not None:
                command += [flag, str(value)]
    if getattr(args, "use_hbf", None) and "--use-hbf" not in command:
        command.append("--use-hbf")
    hbf_mode = getattr(args, "hbf_mode", None)
    if hbf_mode is not None and "--hbf-mode" not in command:
        command += ["--hbf-mode", str(hbf_mode)]
    return command


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _make_top_policy(config, args):
    probe = ProtocolEnv(config=config)
    features = top_state_to_tensor(probe.get_top_state(), config)
    return DiscreteTopPortManager(
        config, input_dim=features.size, hidden_dim=args.hidden_dim, random_seed=args.seed
    )


def _mean_dicts(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {
        key: float(np.mean([float(row[key]) for row in rows if key in row]))
        for key in keys
    }


def _summarize_methods(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    methods = sorted({row["method"] for row in rows})
    summary = []
    for method in methods:
        group = [row for row in rows if row["method"] == method]
        out = {"method": method}
        for key in (
            "reward",
            "wall_clock_sensing_avg",
            "mean_rate_violation",
            "queue_backlog",
            "fd_sinr_slack",
            "top_reward",
            "fast_reward",
            "movement_time",
            "movement_energy",
            "port_changed_rate",
            "mean_movement_distance",
            "duration",
        ):
            out[key] = float(np.mean([float(row[key]) for row in group]))
        summary.append(out)
    return summary


def _write_report(path: Path, summary: list[dict[str, Any]]) -> None:
    lines = ["Final matched-scenario evaluation", ""]
    for row in summary:
        lines.append(
            "{method}: reward={reward:.6f}, sensing={wall_clock_sensing_avg:.6f}, "
            "rate_violation={mean_rate_violation:.6f}, fast_reward={fast_reward:.6f}, "
            "port_changed={port_changed_rate:.3f}".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _create_run_dir(base_dir: Path) -> Path:
    run_dir = base_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


if __name__ == "__main__":
    main()
