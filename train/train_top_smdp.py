from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from core.config import load_config
from core.ports import default_port_indices, random_port_indices
from core.types import SystemConfig, TopAction
from envs.protocol_env import ProtocolEnv
from policies.top_port_manager import DiscreteTopPortManager, top_state_to_tensor


LOGGER = logging.getLogger("train_top_smdp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the discrete top port manager with a small REINFORCE loop."
    )
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--steps-per-episode", type=int, default=1)
    parser.add_argument("--candidates-per-step", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--baseline-beta", type=float, default=0.9)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--gamma-min", type=float, default=0.01)
    parser.add_argument("--solver-max-iters", type=int, default=3000)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "top_smdp")
    parser.add_argument("--use-hbf", action="store_true")
    parser.add_argument("--num-candidate-ports", type=int, default=8)
    parser.add_argument("--active-ports-per-fa", type=int, default=1)
    parser.add_argument("--num-rf-chains", type=int, default=2)
    parser.add_argument("--duration-max", type=int, default=3)
    parser.add_argument("--p-max", type=float, default=2.0)
    parser.add_argument("--rate-min", type=float, default=2.0e5)
    parser.add_argument("--traffic-arrival-lambda", type=float, default=150.0)
    parser.add_argument("--packet-size-bits", type=float, default=12000.0)
    parser.add_argument("--queue-max-bits", type=float, default=1.0e7)
    parser.add_argument("--reward-lambda-rate", type=float, default=1.0e-7)
    parser.add_argument("--reward-lambda-queue", type=float, default=0.02)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = _create_run_dir(args.output_dir)
    _configure_logging(run_dir)
    config = build_training_config(args)
    rng = np.random.default_rng(args.seed)
    env = make_env(config, args)
    features = top_state_to_tensor(env.get_top_state(), config)
    policy = DiscreteTopPortManager(
        config,
        input_dim=features.size,
        hidden_dim=args.hidden_dim,
        random_seed=args.seed,
    )

    LOGGER.info("Starting top-manager training")
    LOGGER.info("Run directory: %s", run_dir)
    LOGGER.info(
        "Parameters: episodes=%d steps_per_episode=%d lr=%.4g entropy=%.4g gamma_min=%.4g",
        args.episodes,
        args.steps_per_episode,
        args.learning_rate,
        args.entropy_coef,
        args.gamma_min,
    )
    fixed_reward = evaluate_fixed_policy(config, args)
    random_reward = evaluate_random_policy(config, args, rng)
    LOGGER.info("Baseline fixed-port reward: %.6f", fixed_reward)
    LOGGER.info("Baseline random reward: %.6f", random_reward)
    print(
        f"[train] baselines fixed={fixed_reward:.6f} random={random_reward:.6f} "
        f"episodes={args.episodes} steps={args.steps_per_episode}"
    )

    csv_path = run_dir / "metrics.csv"
    baseline = random_reward
    best_reward = -np.inf
    best_episode = 0
    rows = []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "episode",
                "step",
                "reward",
                "baseline",
                "advantage",
                "sensing_avg",
                "rate_avg_mean",
                "rate_violation_sum",
                "tau_sw",
                "e_sw",
                "cycle_time",
                "queue_mean",
                "queue_max",
                "arrivals_sum",
                "served_sum",
                "dropped_sum",
                "duration",
                "port_indices",
                "candidate_kind",
            ],
        )
        writer.writeheader()
        for episode in range(1, args.episodes + 1):
            env = make_env(config, args)
            episode_rewards = []
            for step in range(1, args.steps_per_episode + 1):
                state = env.get_top_state()
                features = top_state_to_tensor(state, config)
                action, candidate_kind = select_training_action(
                    policy, env, config, args, rng, features
                )
                result = env.step_top(action)
                reward = float(result.reward)
                baseline = args.baseline_beta * baseline + (
                    1.0 - args.baseline_beta
                ) * reward
                advantage = reward - baseline
                policy.reinforce_update(
                    features,
                    action,
                    advantage,
                    learning_rate=args.learning_rate,
                    entropy_coef=args.entropy_coef,
                )
                rate_violation = float(np.sum(np.maximum(args.rate_min - result.rate_avg, 0.0)))
                row = {
                    "episode": episode,
                    "step": step,
                    "reward": reward,
                    "baseline": baseline,
                    "advantage": advantage,
                    "sensing_avg": result.sensing_avg,
                    "rate_avg_mean": float(np.mean(result.rate_avg)),
                    "rate_violation_sum": rate_violation,
                    "tau_sw": result.tau_sw,
                    "e_sw": result.e_sw,
                    "cycle_time": result.cycle_time,
                    "queue_mean": float(np.mean(result.queue_lengths)),
                    "queue_max": float(np.max(result.queue_lengths)),
                    "arrivals_sum": float(np.sum(result.queue_arrivals)),
                    "served_sum": float(np.sum(result.served_bits)),
                    "dropped_sum": float(np.sum(result.dropped_bits)),
                    "duration": result.duration,
                    "port_indices": action.port_indices.tolist(),
                    "candidate_kind": candidate_kind,
                }
                writer.writerow(row)
                rows.append(row)
                episode_rewards.append(reward)
            episode_reward = float(np.mean(episode_rewards))
            if episode_reward > best_reward:
                best_reward = episode_reward
                best_episode = episode
                policy.save(str(run_dir / "best_policy.npz"))
            if episode % args.log_every == 0 or episode == args.episodes:
                last = rows[-1]
                print(
                    "[train] ep={:03d} reward={:.6f} best={:.6f}@{} "
                    "sense={:.6f} rate_mean={:.3f} q_mean={:.1f} tau={:.6f} e={:.6f} "
                    "D={} ports={}".format(
                        episode,
                        episode_reward,
                        best_reward,
                        best_episode,
                        last["sensing_avg"],
                        last["rate_avg_mean"],
                        last["queue_mean"],
                        last["tau_sw"],
                        last["e_sw"],
                        last["duration"],
                        last["port_indices"],
                    )
                )

    policy.save(str(run_dir / "last_policy.npz"))
    trained_reward = evaluate_greedy_policy(config, args, policy)
    summary = {
        "run_dir": str(run_dir),
        "episodes": args.episodes,
        "steps_per_episode": args.steps_per_episode,
        "seed": args.seed,
        "fixed_reward": fixed_reward,
        "random_reward": random_reward,
        "trained_greedy_reward": trained_reward,
        "best_train_reward": best_reward,
        "best_episode": best_episode,
        "metrics_csv": str(csv_path),
        "best_policy": str(run_dir / "best_policy.npz"),
        "last_policy": str(run_dir / "last_policy.npz"),
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    LOGGER.info("Training complete: %s", summary)
    print(
        f"[train] done trained_greedy={trained_reward:.6f} "
        f"best_train={best_reward:.6f} fixed={fixed_reward:.6f} random={random_reward:.6f}"
    )
    print(f"[train] saved metrics: {csv_path}")
    print(f"[train] saved policy:  {run_dir / 'best_policy.npz'}")


def build_training_config(args: argparse.Namespace) -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    num_fa = 2
    num_active_ports = num_fa * args.active_ports_per_fa
    raw.update(
        {
            "num_rb": 1,
            "num_users": 2,
            "num_objects": 1,
            "num_fa": num_fa,
            "num_candidate_ports": args.num_candidate_ports,
            "num_active_ports_per_fa": args.active_ports_per_fa,
            "num_active_ports": num_active_ports,
            "num_rf_chains": args.num_rf_chains,
            "rb_frequencies": [28.0e9],
            "duration_min": 1,
            "duration_max": args.duration_max,
            "g_max": 2,
            "u_max": 1,
            "p_max": args.p_max,
            "movement_speed": 0.08,
            "movement_power": 0.01,
            "noise_power_comm": 1.0e-3,
            "noise_power_sensing": 1.0e-3,
            "traffic_arrival_lambda": args.traffic_arrival_lambda,
            "packet_size_bits": args.packet_size_bits,
            "queue_max_bits": args.queue_max_bits,
            "initial_queue_bits": 0.0,
            "reward_lambda_rate": args.reward_lambda_rate,
            "reward_lambda_queue": args.reward_lambda_queue,
            "random_seed": args.seed,
        }
    )
    return SystemConfig.from_dict(raw)


def make_env(config: SystemConfig, args: argparse.Namespace) -> ProtocolEnv:
    return ProtocolEnv(
        config=config,
        gamma_min=args.gamma_min,
        rate_min=np.full(config.num_users, args.rate_min, dtype=float),
        solver_kwargs={"eps": 1.0e-4, "max_iters": args.solver_max_iters},
        use_hbf=args.use_hbf,
    )


def evaluate_fixed_policy(config: SystemConfig, args: argparse.Namespace) -> float:
    env = make_env(config, args)
    action = TopAction(
        port_indices=default_port_indices(config),
        duration=config.duration_max,
    )
    rewards = [env.step_top(action).reward for _ in range(args.eval_episodes)]
    return float(np.mean(rewards))


def evaluate_random_policy(
    config: SystemConfig, args: argparse.Namespace, rng: np.random.Generator
) -> float:
    rewards = []
    for _ in range(args.eval_episodes):
        env = make_env(config, args)
        for _ in range(args.steps_per_episode):
            action = TopAction(
                port_indices=random_port_indices(config, rng),
                duration=int(rng.integers(config.duration_min, config.duration_max + 1)),
            )
            rewards.append(env.step_top(action).reward)
    return float(np.mean(rewards))


def evaluate_greedy_policy(
    config: SystemConfig, args: argparse.Namespace, policy: DiscreteTopPortManager
) -> float:
    rewards = []
    for _ in range(args.eval_episodes):
        env = make_env(config, args)
        for _ in range(args.steps_per_episode):
            features = top_state_to_tensor(env.get_top_state(), config)
            action = policy.greedy_action(policy(features))
            rewards.append(env.step_top(action).reward)
    return float(np.mean(rewards))


def select_training_action(
    policy: DiscreteTopPortManager,
    env: ProtocolEnv,
    config: SystemConfig,
    args: argparse.Namespace,
    rng: np.random.Generator,
    features: np.ndarray,
) -> tuple[TopAction, str]:
    candidates: list[tuple[str, TopAction]] = []
    output = policy(features)
    candidates.append(("greedy", policy.greedy_action(output)))
    candidates.append(("stay", TopAction(env.previous_indices.copy(), config.duration_max)))
    for idx in range(max(args.candidates_per_step, 1)):
        candidates.append((f"sample_{idx}", policy.sample_action(output, rng)))

    best_reward = -np.inf
    best_action = candidates[0][1]
    best_kind = candidates[0][0]
    for kind, candidate in candidates:
        eval_env = clone_env(env, config, args)
        result = eval_env.step_top(candidate)
        if result.reward > best_reward:
            best_reward = result.reward
            best_action = candidate
            best_kind = kind
    return best_action, best_kind


def clone_env(env: ProtocolEnv, config: SystemConfig, args: argparse.Namespace) -> ProtocolEnv:
    cloned = make_env(config, args)
    cloned.previous_indices = env.previous_indices.copy()
    cloned.queue_lengths = env.queue_lengths.copy()
    cloned.rate_history = env.rate_history.copy()
    cloned.sensing_history = env.sensing_history.copy()
    cloned.violation_history = env.violation_history.copy()
    cloned.last_e_sw = float(env.last_e_sw)
    cloned.last_tau_sw = float(env.last_tau_sw)
    cloned.traffic_rng.bit_generator.state = env.traffic_rng.bit_generator.state
    return cloned


def _create_run_dir(base_dir: Path) -> Path:
    run_dir = base_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _configure_logging(run_dir: Path) -> None:
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)


if __name__ == "__main__":
    main()
