from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from train.train_full_model import (
    build_training_config,
    run_port_sweep_diagnostics,
    sample_scenario,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate stay, random non-stay, and local FAS port actions."
    )
    parser.add_argument("--num-random-actions", type=int, default=8)
    parser.add_argument("--num-local-mutations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output-csv", type=Path, default=Path("runs") / "port_sweep.csv")
    parser.add_argument("--num-rb", type=int, default=16)
    parser.add_argument("--num-users", type=int, default=8)
    parser.add_argument("--num-objects", type=int, default=4)
    parser.add_argument("--num-fa", type=int, default=128)
    parser.add_argument("--num-candidate-ports", type=int, default=16)
    parser.add_argument("--active-ports-per-fa", type=int, default=1)
    parser.add_argument("--num-rf-chains", type=int, default=16)
    parser.add_argument("--duration-max", type=int, default=8)
    parser.add_argument("--g-max", type=int, default=4)
    parser.add_argument("--u-max", type=int, default=2)
    parser.add_argument("--fa-length-lambda", type=float, default=4.0)
    parser.add_argument("--port-movement-speed", type=float, default=1.0)
    parser.add_argument("--port-movement-power", type=float, default=0.01)
    parser.add_argument("--p-max", type=float, default=10.0)
    parser.add_argument("--rate-min", type=float, default=2.0e5)
    parser.add_argument("--gamma-min", type=float, default=0.01)
    parser.add_argument("--solver-max-iters", type=int, default=2000)
    parser.add_argument("--fd-backend", choices=["sdp", "large_array"], default="large_array")
    parser.add_argument("--traffic-arrival-lambda", type=float, default=400.0)
    parser.add_argument("--packet-size-bits", type=float, default=12000.0)
    parser.add_argument("--queue-max-bits", type=float, default=1.0e7)
    parser.add_argument("--scatterers-per-link", type=int, default=2)
    parser.add_argument("--initial-queue-load-max", type=float, default=0.20)
    parser.add_argument("--user-speed-mps", type=float, default=1.20)
    parser.add_argument("--target-speed-mps", type=float, default=0.50)
    parser.add_argument(
        "--path-gain-mode",
        choices=["deterministic", "random"],
        default="deterministic",
    )
    return parser.parse_args()


def main() -> None:
    parsed = parse_args()
    training_args = _as_training_args(parsed)
    rng = np.random.default_rng(parsed.seed)
    config = build_training_config(training_args)
    scheduler = HeuristicCSIAwareScheduler(config)
    scenario = sample_scenario(
        config,
        rng,
        scatterers_per_link=parsed.scatterers_per_link,
        initial_queue_load_max=parsed.initial_queue_load_max,
        user_speed_mps=parsed.user_speed_mps,
        target_speed_mps=parsed.target_speed_mps,
    )
    output_csv = run_port_sweep_diagnostics(
        config,
        training_args,
        scheduler,
        scenario,
        rng,
        parsed.output_csv,
        num_random_actions=parsed.num_random_actions,
        num_local_mutations=parsed.num_local_mutations,
    )
    print(f"[port-sweep] wrote {output_csv}")


def _as_training_args(parsed: argparse.Namespace) -> SimpleNamespace:
    values = vars(parsed).copy()
    values.update(
        {
            "reward_lambda_rate": 1.0e-7,
            "reward_lambda_queue": 0.02,
            "reward_lambda_switch_power": 0.01,
            "reward_lambda_switch_delay": 0.01,
            "reward_sensing_weight": None,
            "reward_rate_weight": None,
            "reward_queue_weight": None,
            "reward_move_time_weight": None,
            "reward_move_energy_weight": None,
            "reward_sensing_ref": None,
            "reward_queue_ref": None,
            "reward_move_energy_ref": None,
            "reward_eps": None,
            "top_entropy": None,
            "top_explore_move_prob_initial": None,
            "top_explore_move_prob_final": None,
            "top_explore_decay": None,
            "top_explore_warmup_steps": None,
            "top_entropy_weight_initial": None,
            "top_entropy_weight_final": None,
            "top_entropy_decay": None,
            "top_use_stay_baseline_advantage": None,
            "top_allow_stay_as_winner_after_warmup": None,
            "top_nonstay_resample_attempts": 8,
            "top_local_max_mutated_fas": 2,
            "top_local_max_step": 2,
            "use_hbf": False,
        }
    )
    return SimpleNamespace(**values)


if __name__ == "__main__":
    main()
