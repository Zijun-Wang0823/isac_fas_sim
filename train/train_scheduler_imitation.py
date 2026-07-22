from __future__ import annotations

import argparse
import dataclasses
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.neural_scheduler import NeuralScheduler
from solvers.hbf_communication_preservation import CANONICAL_HBF_MODES
from train.scheduler_training_utils import (
    evaluate_imitation_cases,
    evaluate_scheduler_downstream,
    make_training_case,
    make_validation_cases,
    write_csv,
    write_json,
)
from train.train_full_model import build_training_config, sample_scenario


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Behavior-clone the Layer-2 scheduler.")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--validation-samples", type=int, default=64)
    parser.add_argument("--validation-scenarios", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--scheduler-lr", type=float, default=0.02)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--resume-scheduler-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "scheduler_bc")
    add_system_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = _create_run_dir(args.output_dir)
    rng = np.random.default_rng(args.seed)
    config = build_training_config(args)
    teacher = HeuristicCSIAwareScheduler(config)
    student = NeuralScheduler(
        config,
        hidden_dim=args.hidden_dim,
        random_seed=args.seed + 17,
        stochastic=True,
    )
    if args.resume_scheduler_checkpoint is not None:
        student.load(str(args.resume_scheduler_checkpoint))
    validation_cases = make_validation_cases(
        config, args, rng, count=args.validation_samples
    )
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
    train_rows: list[dict] = []
    validation_rows: list[dict] = []
    best_reward = -np.inf
    best_step = 0
    start = time.perf_counter()
    write_json(run_dir / "config_snapshot.json", {"args": vars(args), "config": dataclasses.asdict(config)})

    for step in range(1, args.steps + 1):
        case = make_training_case(config, args, rng, teacher)
        losses = student.supervised_update(
            case["csi"],
            case["q_buf"],
            case["rate_violation"],
            case["sensing_history"],
            case["target"],
            learning_rate=args.scheduler_lr,
            weight=1.0,
        )
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            train_eval = evaluate_imitation_cases(student, [case])
            val_eval = evaluate_imitation_cases(student, validation_cases)
            downstream_student = evaluate_scheduler_downstream(
                config, args, student, validation_scenarios
            )
            downstream_teacher = evaluate_scheduler_downstream(
                config, args, teacher, validation_scenarios
            )
            validation_row = {
                "step": step,
                **val_eval,
                "validation_sensing": downstream_student["downstream_sensing"],
                "validation_rate_violation": downstream_student[
                    "downstream_rate_violation"
                ],
                "validation_sinr_slack": downstream_student["downstream_sinr_slack"],
                "validation_reward": downstream_student["downstream_reward"],
                "heuristic_validation_reward": downstream_teacher["downstream_reward"],
                "neural_minus_heuristic_reward": (
                    downstream_student["downstream_reward"]
                    - downstream_teacher["downstream_reward"]
                ),
                "elapsed_seconds": time.perf_counter() - start,
            }
            validation_rows.append(validation_row)
            student.save(str(run_dir / "latest_scheduler_bc.npz"))
            if validation_row["validation_reward"] > best_reward:
                best_reward = validation_row["validation_reward"]
                best_step = step
                student.save(str(run_dir / "best_scheduler_bc.npz"))
            print(
                "[bc] step={} loss={:.4f} val_loss={:.4f} comm_match={:.3f} "
                "sense_match={:.3f} val_reward={:.4f} diff={:.4f}".format(
                    step,
                    losses["bc_loss"],
                    val_eval["bc_loss"],
                    val_eval["comm_match_rate"],
                    val_eval["sensing_match_rate"],
                    validation_row["validation_reward"],
                    validation_row["neural_minus_heuristic_reward"],
                )
            )
        train_row = {"step": step, **losses}
        if "train_eval" in locals():
            train_row.update({f"train_{key}": value for key, value in train_eval.items()})
        train_rows.append(train_row)

    write_csv(run_dir / "training_metrics.csv", train_rows)
    write_csv(run_dir / "validation_metrics.csv", validation_rows)
    write_json(
        run_dir / "summary.json",
        {
            "run_dir": str(run_dir),
            "steps": args.steps,
            "best_step": best_step,
            "best_validation_reward": best_reward,
            "latest_scheduler_checkpoint": str(run_dir / "latest_scheduler_bc.npz"),
            "best_scheduler_checkpoint": str(run_dir / "best_scheduler_bc.npz"),
            "training_metrics_csv": str(run_dir / "training_metrics.csv"),
            "validation_metrics_csv": str(run_dir / "validation_metrics.csv"),
        },
    )
    print(f"[bc] done run_dir={run_dir} best_reward={best_reward:.6f}@{best_step}")


def add_system_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--num-rb", type=int, default=None)
    parser.add_argument("--num-users", type=int, default=None)
    parser.add_argument("--num-objects", type=int, default=None)
    parser.add_argument("--num-fa", type=int, default=None)
    parser.add_argument("--num-candidate-ports", type=int, default=None)
    parser.add_argument("--active-ports-per-fa", type=int, default=None)
    parser.add_argument("--num-rf-chains", type=int, default=None)
    parser.add_argument("--duration-max", type=int, default=None)
    parser.add_argument("--g-max", type=int, default=None)
    parser.add_argument("--u-max", type=int, default=None)
    parser.add_argument("--fa-length-lambda", type=float, default=None)
    parser.add_argument("--port-movement-speed", type=float, default=None)
    parser.add_argument("--port-movement-power", type=float, default=None)
    parser.add_argument("--p-max", type=float, default=None)
    parser.add_argument("--rate-min", type=float, default=None)
    parser.add_argument("--gamma-min", type=float, default=None)
    parser.add_argument("--solver-max-iters", type=int, default=2000)
    parser.add_argument(
        "--fd-backend",
        choices=["sdp", "large_array", "large_array_reduced_sdp"],
        default=None,
    )
    parser.add_argument("--traffic-arrival-lambda", type=float, default=None)
    parser.add_argument("--packet-size-bits", type=float, default=None)
    parser.add_argument("--queue-max-bits", type=float, default=None)
    parser.add_argument("--scatterers-per-link", type=int, default=2)
    parser.add_argument("--initial-queue-load-max", type=float, default=0.20)
    parser.add_argument("--user-speed-mps", type=float, default=1.20)
    parser.add_argument("--target-speed-mps", type=float, default=0.50)
    parser.add_argument("--use-hbf", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--hbf-mode", choices=CANONICAL_HBF_MODES, default=None)
    parser.add_argument("--reward-lambda-rate", type=float, default=None)
    parser.add_argument("--reward-lambda-queue", type=float, default=None)
    parser.add_argument("--reward-lambda-switch-power", type=float, default=None)
    parser.add_argument("--reward-lambda-switch-delay", type=float, default=None)
    for name in (
        "reward-sensing-weight",
        "reward-rate-weight",
        "reward-queue-weight",
        "reward-move-time-weight",
        "reward-move-energy-weight",
        "reward-sensing-ref",
        "reward-queue-ref",
        "reward-move-energy-ref",
        "reward-eps",
        "top-explore-move-prob-initial",
        "top-explore-move-prob-final",
        "top-explore-decay",
        "top-explore-warmup-steps",
        "top-entropy-weight-initial",
        "top-entropy-weight-final",
        "top-entropy-decay",
        "fast-reward-sensing-weight",
        "fast-reward-rate-weight",
        "fast-reward-queue-weight",
        "fast-reward-slack-weight",
        "fast-reward-sensing-ref",
        "fast-reward-slack-ref",
        "fast-reward-eps",
    ):
        parser.add_argument(f"--{name}", type=float, default=None)
    parser.add_argument(
        "--top-use-stay-baseline-advantage",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--top-allow-stay-as-winner-after-warmup",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--path-gain-mode",
        choices=["deterministic", "random"],
        default=None,
    )


def _create_run_dir(base_dir: Path) -> Path:
    run_dir = base_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


if __name__ == "__main__":
    main()
