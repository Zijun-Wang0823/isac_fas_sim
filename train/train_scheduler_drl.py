from __future__ import annotations

import argparse
import dataclasses
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from core.ports import default_port_indices
from core.types import TopAction
from envs.protocol_env import ProtocolEnv
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.neural_scheduler import NeuralScheduler
from policies.top_port_manager import DiscreteTopPortManager, top_state_to_tensor
from train.scheduler_training_utils import (
    evaluate_scheduler_downstream,
    write_csv,
    write_json,
)
from train.train_full_model import build_training_config, make_env, sample_scenario
from train.train_scheduler_imitation import add_system_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Layer-2 scheduler with actor-critic.")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--validation-scenarios", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--scheduler-lr", type=float, default=0.005)
    parser.add_argument("--value-lr", type=float, default=0.01)
    parser.add_argument("--scheduler-entropy", type=float, default=0.005)
    parser.add_argument("--bc-weight-initial", type=float, default=0.25)
    parser.add_argument("--bc-weight-final", type=float, default=0.02)
    parser.add_argument("--bc-decay", type=float, default=0.995)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--resume-scheduler-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-top-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "scheduler_drl")
    add_system_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = _create_run_dir(args.output_dir)
    rng = np.random.default_rng(args.seed)
    config = build_training_config(args)
    teacher = HeuristicCSIAwareScheduler(config)
    scheduler = NeuralScheduler(
        config,
        hidden_dim=args.hidden_dim,
        random_seed=args.seed + 23,
        stochastic=True,
    )
    if args.resume_scheduler_checkpoint is not None:
        scheduler.load(str(args.resume_scheduler_checkpoint))
    top_policy = _load_top_policy(config, args, rng) if args.resume_top_checkpoint else None
    validation_scenarios = [
        sample_scenario(
            config,
            rng,
            scatterers_per_link=args.scatterers_per_link,
            initial_queue_load_max=args.initial_queue_load_max,
            user_speed_mps=args.user_speed_mps,
            target_speed_mps=args.target_speed_mps,
        )
        for _ in range(args.validation_scenarios)
    ]
    rows: list[dict] = []
    validation_rows: list[dict] = []
    best_reward = -np.inf
    best_step = 0
    start = time.perf_counter()
    write_json(run_dir / "config_snapshot.json", {"args": vars(args), "config": dataclasses.asdict(config)})

    for step in range(1, args.steps + 1):
        scenario = sample_scenario(
            config,
            rng,
            scatterers_per_link=args.scatterers_per_link,
            initial_queue_load_max=args.initial_queue_load_max,
            user_speed_mps=args.user_speed_mps,
            target_speed_mps=args.target_speed_mps,
        )
        scheduler.stochastic = True
        env = make_env(config, args, scheduler, scenario)
        top_action = _select_top_action(env, config, top_policy)
        cycle = env.step_top(top_action)
        bc_weight = _decayed(args.bc_weight_initial, args.bc_weight_final, args.bc_decay, step)
        update_rows = []
        for record in env.last_fast_records:
            update = scheduler.actor_critic_update(
                record["csi"],
                record["q_buf"],
                record["rate_violation"],
                record["sensing_history"],
                record["schedule"],
                record["fast_reward"],
                learning_rate=args.scheduler_lr,
                value_learning_rate=args.value_lr,
                entropy_coef=args.scheduler_entropy,
            )
            bc_losses = {"bc_loss": 0.0, "comm_bc_loss": 0.0, "sensing_bc_loss": 0.0}
            if bc_weight > 0.0:
                target = teacher.schedule(
                    record["csi"],
                    record["q_buf"],
                    record["rate_violation"],
                    record["sensing_history"],
                )
                bc_losses = scheduler.supervised_update(
                    record["csi"],
                    record["q_buf"],
                    record["rate_violation"],
                    record["sensing_history"],
                    target,
                    learning_rate=args.scheduler_lr,
                    weight=bc_weight,
                )
            update_rows.append({**update, **bc_losses, "fast_reward": record["fast_reward"]})
        mean_update = _mean_dicts(update_rows)
        breakdowns = [record["fast_reward_breakdown"] for record in env.last_fast_records]
        mean_breakdown = _mean_dicts(breakdowns)
        row = {
            "step": step,
            "top_reward": float(cycle.reward),
            "fast_reward": mean_update.get("fast_reward", np.nan),
            "sensing_avg": float(cycle.sensing_avg),
            "rate_avg_mean": float(np.mean(cycle.rate_avg)),
            "queue_mean": float(np.mean(cycle.queue_lengths)),
            "fd_slack": float(
                np.mean(
                    [
                        record["fast_reward_breakdown"]["normalized_fd_sinr_slack"]
                        for record in env.last_fast_records
                    ]
                )
            ),
            "bc_weight": bc_weight,
            **mean_update,
            **mean_breakdown,
            "elapsed_seconds": time.perf_counter() - start,
        }
        rows.append(row)
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            scheduler.save(str(run_dir / "latest_scheduler_rl.npz"))
            student_eval = evaluate_scheduler_downstream(
                config, args, scheduler, validation_scenarios
            )
            teacher_eval = evaluate_scheduler_downstream(
                config, args, teacher, validation_scenarios
            )
            validation_row = {
                "step": step,
                **student_eval,
                "heuristic_reward": teacher_eval["downstream_reward"],
                "heuristic_sensing": teacher_eval["downstream_sensing"],
                "heuristic_rate_violation": teacher_eval["downstream_rate_violation"],
                "neural_minus_heuristic_reward": (
                    student_eval["downstream_reward"] - teacher_eval["downstream_reward"]
                ),
                "neural_minus_heuristic_sensing": (
                    student_eval["downstream_sensing"] - teacher_eval["downstream_sensing"]
                ),
                "neural_minus_heuristic_rate_violation": (
                    student_eval["downstream_rate_violation"]
                    - teacher_eval["downstream_rate_violation"]
                ),
                "elapsed_seconds": time.perf_counter() - start,
            }
            validation_rows.append(validation_row)
            if validation_row["downstream_reward"] > best_reward:
                best_reward = validation_row["downstream_reward"]
                best_step = step
                scheduler.save(str(run_dir / "best_scheduler_rl.npz"))
            print(
                "[drl] step={} fast={:.4f} value_loss={:.4f} ent={:.3f} "
                "val={:.4f} diff={:.4f} bc_w={:.3f}".format(
                    step,
                    row["fast_reward"],
                    row.get("value_loss", np.nan),
                    row.get("entropy", np.nan),
                    validation_row["downstream_reward"],
                    validation_row["neural_minus_heuristic_reward"],
                    bc_weight,
                )
            )

    write_csv(run_dir / "training_metrics.csv", rows)
    write_csv(run_dir / "validation_metrics.csv", validation_rows)
    write_json(
        run_dir / "summary.json",
        {
            "run_dir": str(run_dir),
            "steps": args.steps,
            "best_step": best_step,
            "best_validation_reward": best_reward,
            "latest_scheduler_checkpoint": str(run_dir / "latest_scheduler_rl.npz"),
            "best_scheduler_checkpoint": str(run_dir / "best_scheduler_rl.npz"),
            "training_metrics_csv": str(run_dir / "training_metrics.csv"),
            "validation_metrics_csv": str(run_dir / "validation_metrics.csv"),
        },
    )
    print(f"[drl] done run_dir={run_dir} best_reward={best_reward:.6f}@{best_step}")


def _load_top_policy(config, args, rng: np.random.Generator):
    probe = ProtocolEnv(config=config)
    features = top_state_to_tensor(probe.get_top_state(), config)
    policy = DiscreteTopPortManager(
        config, input_dim=features.size, hidden_dim=args.hidden_dim, random_seed=args.seed
    )
    policy.load(str(args.resume_top_checkpoint))
    return policy


def _select_top_action(env, config, top_policy):
    if top_policy is None:
        return TopAction(default_port_indices(config), config.duration_max)
    features = top_state_to_tensor(env.get_top_state(), config)
    return top_policy.greedy_action(top_policy(features))


def _decayed(initial: float, final: float, decay: float, step: int) -> float:
    return float(max(final, initial * (decay ** max(step - 1, 0))))


def _mean_dicts(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {
        key: float(np.mean([float(row[key]) for row in rows if key in row]))
        for key in keys
    }


def _create_run_dir(base_dir: Path) -> Path:
    run_dir = base_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


if __name__ == "__main__":
    main()
