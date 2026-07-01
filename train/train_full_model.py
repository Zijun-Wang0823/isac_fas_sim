from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.config import load_config
from core.ports import default_port_indices, index_to_coordinate, random_port_indices
from core.types import ScheduleAction, SystemConfig, TopAction
from envs.protocol_env import ProtocolEnv
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.feature_extractors import extract_csi_summary_features
from policies.neural_scheduler import NeuralScheduler
from policies.top_port_manager import DiscreteTopPortManager, top_state_to_tensor


LOGGER = logging.getLogger("train_full_model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the whole decision model: discrete top manager plus learned "
            "CSI-summary scheduler. FD/HBF remain deterministic physical modules."
        )
    )
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--steps-per-episode", type=int, default=2)
    parser.add_argument("--top-candidates", type=int, default=6)
    parser.add_argument("--scheduler-pretrain-steps", type=int, default=120)
    parser.add_argument("--validation-scenarios", type=int, default=6)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--top-lr", type=float, default=0.03)
    parser.add_argument("--scheduler-lr", type=float, default=0.03)
    parser.add_argument("--top-entropy", type=float, default=0.01)
    parser.add_argument("--scheduler-entropy", type=float, default=0.01)
    parser.add_argument("--scheduler-pg-weight", type=float, default=0.1)
    parser.add_argument("--imitation-weight", type=float, default=1.0)
    parser.add_argument("--baseline-beta", type=float, default=0.9)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--gamma-min", type=float, default=0.01)
    parser.add_argument("--solver-max-iters", type=int, default=2000)
    parser.add_argument("--num-rb", type=int, default=1)
    parser.add_argument("--num-candidate-ports", type=int, default=10)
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
    parser.add_argument("--reward-lambda-switch-power", type=float, default=0.01)
    parser.add_argument("--reward-lambda-switch-delay", type=float, default=0.01)
    parser.add_argument("--use-hbf", action="store_true")
    parser.add_argument("--scatterers-per-link", type=int, default=2)
    parser.add_argument("--initial-queue-load-max", type=float, default=0.20)
    parser.add_argument("--initial-top-policy", type=Path, default=None)
    parser.add_argument("--initial-scheduler", type=Path, default=None)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "full_model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = _create_run_dir(args.output_dir)
    _configure_logging(run_dir)
    print(f"[full] run_dir={run_dir}")
    LOGGER.info("Run directory: %s", run_dir)
    LOGGER.info("Arguments: %s", vars(args))
    rng = np.random.default_rng(args.seed)
    config = build_training_config(args)
    run_start = time.perf_counter()
    heuristic_scheduler = HeuristicCSIAwareScheduler(config)
    learned_scheduler = NeuralScheduler(
        config,
        hidden_dim=args.hidden_dim,
        random_seed=args.seed + 101,
        stochastic=True,
    )
    if args.initial_scheduler is not None:
        learned_scheduler.load(str(args.initial_scheduler))
        print(f"[full] loaded scheduler: {args.initial_scheduler}")
        LOGGER.info("Loaded scheduler: %s", args.initial_scheduler)
    first_scenario = sample_scenario(
        config,
        rng,
        scatterers_per_link=args.scatterers_per_link,
        initial_queue_load_max=args.initial_queue_load_max,
    )
    probe_env = make_env(config, args, learned_scheduler, first_scenario)
    top_features = top_state_to_tensor(probe_env.get_top_state(), config)
    top_policy = DiscreteTopPortManager(
        config,
        input_dim=top_features.size,
        hidden_dim=args.hidden_dim,
        random_seed=args.seed,
    )
    if args.initial_top_policy is not None:
        top_policy.load(str(args.initial_top_policy))
        print(f"[full] loaded top policy: {args.initial_top_policy}")
        LOGGER.info("Loaded top policy: %s", args.initial_top_policy)
    validation_scenarios = [
        sample_scenario(
            config,
            rng,
            scatterers_per_link=args.scatterers_per_link,
            initial_queue_load_max=args.initial_queue_load_max,
        )
        for _ in range(args.validation_scenarios)
    ]

    print("[full] pretraining scheduler to imitate heuristic summaries...")
    pretrain_scheduler(
        config,
        args,
        learned_scheduler,
        heuristic_scheduler,
        rng,
        steps=args.scheduler_pretrain_steps,
    )
    fixed_reward = evaluate_policy(
        config,
        args,
        validation_scenarios,
        scheduler=heuristic_scheduler,
        top_policy=None,
        mode="fixed",
        rng=rng,
    )
    random_reward = evaluate_policy(
        config,
        args,
        validation_scenarios,
        scheduler=heuristic_scheduler,
        top_policy=None,
        mode="random",
        rng=rng,
    )
    initial_learned_reward = evaluate_policy(
        config,
        args,
        validation_scenarios,
        scheduler=learned_scheduler,
        top_policy=top_policy,
        mode="greedy",
        rng=rng,
    )
    print(
        "[full] baselines fixed_heuristic={:.6f} random_top={:.6f} "
        "initial_learned={:.6f}".format(
            fixed_reward, random_reward, initial_learned_reward
        )
    )

    baseline = random_reward
    best_validation = -np.inf
    best_episode = 0
    csv_path = run_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "episode",
                "step",
                "reward",
                "baseline",
                "advantage",
                "validation_reward",
                "sensing_avg",
                "rate_avg_mean",
                "tau_sw",
                "e_sw",
                "queue_mean",
                "queue_max",
                "arrivals_sum",
                "served_sum",
                "dropped_sum",
                "duration",
                "port_indices",
                "candidate_kind",
                "fd_statuses",
                "elapsed_seconds",
                "seconds_per_episode",
            ],
        )
        writer.writeheader()
        for episode in range(1, args.episodes + 1):
            scenario = sample_scenario(
                config,
                rng,
                scatterers_per_link=args.scatterers_per_link,
                initial_queue_load_max=args.initial_queue_load_max,
            )
            env = make_env(config, args, learned_scheduler, scenario)
            episode_rewards = []
            last_row: dict[str, Any] | None = None
            for step in range(1, args.steps_per_episode + 1):
                features = top_state_to_tensor(env.get_top_state(), config)
                action, kind = select_top_action(
                    top_policy,
                    env,
                    config,
                    args,
                    learned_scheduler,
                    rng,
                    features,
                    scenario,
                )
                learned_scheduler.stochastic = True
                result = env.step_top(action)
                reward = float(result.reward)
                baseline = args.baseline_beta * baseline + (
                    1.0 - args.baseline_beta
                ) * reward
                advantage = reward - baseline
                top_policy.reinforce_update(
                    features,
                    action,
                    advantage,
                    learning_rate=args.top_lr,
                    entropy_coef=args.top_entropy,
                )
                update_scheduler_from_records(
                    learned_scheduler,
                    heuristic_scheduler,
                    env.last_fast_records,
                    advantage,
                    args,
                )
                fd_statuses = [record["fd_status"] for record in env.last_fast_records]
                last_row = {
                    "episode": episode,
                    "step": step,
                    "reward": reward,
                    "baseline": baseline,
                    "advantage": advantage,
                    "validation_reward": np.nan,
                    "sensing_avg": result.sensing_avg,
                    "rate_avg_mean": float(np.mean(result.rate_avg)),
                    "tau_sw": result.tau_sw,
                    "e_sw": result.e_sw,
                    "queue_mean": float(np.mean(result.queue_lengths)),
                    "queue_max": float(np.max(result.queue_lengths)),
                    "arrivals_sum": float(np.sum(result.queue_arrivals)),
                    "served_sum": float(np.sum(result.served_bits)),
                    "dropped_sum": float(np.sum(result.dropped_bits)),
                    "duration": result.duration,
                    "port_indices": action.port_indices.tolist(),
                    "candidate_kind": kind,
                    "fd_statuses": fd_statuses,
                    "elapsed_seconds": np.nan,
                    "seconds_per_episode": np.nan,
                }
                episode_rewards.append(reward)
            validation_reward = evaluate_policy(
                config,
                args,
                validation_scenarios,
                scheduler=learned_scheduler,
                top_policy=top_policy,
                mode="greedy",
                rng=rng,
            )
            if validation_reward > best_validation:
                best_validation = validation_reward
                best_episode = episode
                top_policy.save(str(run_dir / "best_top_policy.npz"))
                learned_scheduler.save(str(run_dir / "best_scheduler.npz"))
            if last_row is not None:
                elapsed_seconds = time.perf_counter() - run_start
                seconds_per_episode = elapsed_seconds / max(episode, 1)
                last_row["elapsed_seconds"] = elapsed_seconds
                last_row["seconds_per_episode"] = seconds_per_episode
                last_row["validation_reward"] = validation_reward
                writer.writerow(last_row)
                handle.flush()
                LOGGER.info(
                    "episode=%d train=%.6f validation=%.6f best=%.6f "
                    "queue_mean=%.3f rate_mean=%.3f seconds_per_episode=%.3f "
                    "candidate=%s duration=%s ports=%s fd_statuses=%s",
                    episode,
                    float(np.mean(episode_rewards)),
                    validation_reward,
                    best_validation,
                    last_row["queue_mean"],
                    last_row["rate_avg_mean"],
                    seconds_per_episode,
                    last_row["candidate_kind"],
                    last_row["duration"],
                    last_row["port_indices"],
                    last_row["fd_statuses"],
                )
            if episode % args.log_every == 0 or episode == args.episodes:
                print(
                    "[full] ep={:03d} train={:.6f} val={:.6f} best={:.6f}@{} "
                    "sense={:.6f} rate_mean={:.3f} q_mean={:.1f} tau={:.6f} e={:.6f} "
                    "sec_ep={:.2f} D={} ports={} kind={}".format(
                        episode,
                        float(np.mean(episode_rewards)),
                        validation_reward,
                        best_validation,
                        best_episode,
                        last_row["sensing_avg"],
                        last_row["rate_avg_mean"],
                        last_row["queue_mean"],
                        last_row["tau_sw"],
                        last_row["e_sw"],
                        last_row["seconds_per_episode"],
                        last_row["duration"],
                        last_row["port_indices"],
                        last_row["candidate_kind"],
                    )
                )

    top_policy.save(str(run_dir / "last_top_policy.npz"))
    learned_scheduler.save(str(run_dir / "last_scheduler.npz"))
    summary = {
        "run_dir": str(run_dir),
        "episodes": args.episodes,
        "steps_per_episode": args.steps_per_episode,
        "seed": args.seed,
        "initial_top_policy": (
            None if args.initial_top_policy is None else str(args.initial_top_policy)
        ),
        "initial_scheduler": (
            None if args.initial_scheduler is None else str(args.initial_scheduler)
        ),
        "use_hbf": args.use_hbf,
        "rate_min": args.rate_min,
        "reward_lambda_rate": args.reward_lambda_rate,
        "reward_lambda_queue": args.reward_lambda_queue,
        "fixed_heuristic_reward": fixed_reward,
        "random_top_reward": random_reward,
        "initial_learned_reward": initial_learned_reward,
        "best_validation_reward": best_validation,
        "beats_random": bool(best_validation > random_reward),
        "heuristic_match_ratio": float(
            best_validation / fixed_reward if abs(fixed_reward) > 1.0e-12 else np.nan
        ),
        "best_episode": best_episode,
        "training_seconds": time.perf_counter() - run_start,
        "metrics_csv": str(csv_path),
        "best_top_policy": str(run_dir / "best_top_policy.npz"),
        "best_scheduler": str(run_dir / "best_scheduler.npz"),
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    LOGGER.info("Summary: %s", summary)
    print(
        "[full] done best_val={:.6f} fixed_heuristic={:.6f} random_top={:.6f} "
        "beats_random={} heuristic_ratio={:.3f}".format(
            best_validation,
            fixed_reward,
            random_reward,
            best_validation > random_reward,
            best_validation / fixed_reward if abs(fixed_reward) > 1.0e-12 else np.nan,
        )
    )
    print(f"[full] saved metrics: {csv_path}")
    print(f"[full] saved top:     {run_dir / 'best_top_policy.npz'}")
    print(f"[full] saved sched:   {run_dir / 'best_scheduler.npz'}")


def build_training_config(args: argparse.Namespace) -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    num_fa = 2
    num_active_ports = num_fa * args.active_ports_per_fa
    raw.update(
        {
            "num_rb": args.num_rb,
            "num_users": 2,
            "num_objects": 2,
            "num_fa": num_fa,
            "num_candidate_ports": args.num_candidate_ports,
            "num_active_ports_per_fa": args.active_ports_per_fa,
            "num_active_ports": num_active_ports,
            "num_rf_chains": args.num_rf_chains,
            "rb_frequencies": [28.0e9 + 1.0e6 * idx for idx in range(args.num_rb)],
            "duration_min": 1,
            "duration_max": args.duration_max,
            "g_max": 1,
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
            "reward_lambda_switch_power": args.reward_lambda_switch_power,
            "reward_lambda_switch_delay": args.reward_lambda_switch_delay,
            "random_seed": args.seed,
        }
    )
    return SystemConfig.from_dict(raw)


def sample_scenario(
    config: SystemConfig,
    rng: np.random.Generator,
    *,
    scatterers_per_link: int = 2,
    initial_queue_load_max: float = 0.20,
) -> dict[str, Any]:
    user_positions = np.zeros((config.num_users, 3), dtype=float)
    object_positions = np.zeros((config.num_objects, 3), dtype=float)
    for k in range(config.num_users):
        user_positions[k] = [
            rng.uniform(6.0, 16.0),
            rng.normal(0.0, 2.2),
            rng.uniform(0.2, 1.4),
        ]
    for u in range(config.num_objects):
        object_positions[u] = [
            rng.uniform(9.0, 22.0),
            rng.normal(0.0, 3.0),
            rng.uniform(0.2, 1.8),
        ]
    scatterer_count = max(int(scatterers_per_link), 0)
    queue_load = max(float(initial_queue_load_max), 0.0)
    return {
        "user_positions": user_positions,
        "object_positions": object_positions,
        "scatterer_positions_comm": _sample_link_scatterers(
            user_positions, scatterer_count, rng
        ),
        "scatterer_positions_sensing": _sample_link_scatterers(
            object_positions, scatterer_count, rng
        ),
        "initial_queue_bits": rng.uniform(
            0.0,
            min(queue_load, 1.0) * config.queue_max_bits,
            size=config.num_users,
        ),
        "channel_seed": int(rng.integers(0, 2**31 - 1)),
    }


def _sample_link_scatterers(
    receiver_positions: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    scatterers = np.zeros((receiver_positions.shape[0], count, 3), dtype=float)
    if count == 0:
        return scatterers
    for link_idx, receiver in enumerate(receiver_positions):
        for path_idx in range(count):
            path_fraction = rng.uniform(0.20, 0.90)
            scatterers[link_idx, path_idx] = [
                max(0.1, path_fraction * receiver[0] + rng.normal(0.0, 0.6)),
                path_fraction * receiver[1] + rng.normal(0.0, 1.4),
                max(0.05, path_fraction * receiver[2] + rng.normal(0.0, 0.35)),
            ]
    return scatterers


def make_env(
    config: SystemConfig,
    args: argparse.Namespace,
    scheduler,
    scenario: dict[str, Any],
) -> ProtocolEnv:
    env = ProtocolEnv(
        config=config,
        user_positions=scenario["user_positions"],
        object_positions=scenario["object_positions"],
        scatterer_positions_comm=scenario.get("scatterer_positions_comm"),
        scatterer_positions_sensing=scenario.get("scatterer_positions_sensing"),
        channel_seed=scenario.get("channel_seed"),
        gamma_min=args.gamma_min,
        rate_min=np.full(config.num_users, args.rate_min, dtype=float),
        solver_kwargs={"eps": 1.0e-4, "max_iters": args.solver_max_iters},
        scheduler=scheduler,
        use_hbf=args.use_hbf,
    )
    env.queue_lengths = np.asarray(
        scenario.get("initial_queue_bits", config.initial_queue_bits), dtype=float
    ).copy()
    if env.queue_lengths.shape != (config.num_users,):
        raise ValueError("scenario initial_queue_bits must have shape [num_users]")
    return env


def pretrain_scheduler(
    config: SystemConfig,
    args: argparse.Namespace,
    learned_scheduler: NeuralScheduler,
    heuristic_scheduler: HeuristicCSIAwareScheduler,
    rng: np.random.Generator,
    *,
    steps: int,
) -> None:
    for idx in range(max(steps, 0)):
        scenario = sample_scenario(
            config,
            rng,
            scatterers_per_link=args.scatterers_per_link,
            initial_queue_load_max=args.initial_queue_load_max,
        )
        port_indices = random_port_indices(config, rng)
        csi = build_csi_for_ports(config, scenario, port_indices)
        q_buf = rng.poisson(
            config.traffic_arrival_lambda * config.data_time
        ).astype(float) * config.packet_size_bits
        q_buf = q_buf + scenario["initial_queue_bits"]
        rate_violation = np.zeros(config.num_users)
        sensing_history = rng.uniform(0.0, 3.0, size=config.num_objects)
        target = heuristic_scheduler.schedule(
            csi,
            q_buf=q_buf,
            rate_violation=rate_violation,
            sensing_history=sensing_history,
        )
        learned_scheduler.supervised_update(
            csi,
            q_buf,
            rate_violation,
            sensing_history,
            target,
            learning_rate=args.scheduler_lr,
            weight=args.imitation_weight,
        )
        if (idx + 1) % max(steps // 4, 1) == 0:
            print(f"[full] scheduler pretrain {idx + 1}/{steps}")


def build_csi_for_ports(
    config: SystemConfig, scenario: dict[str, Any], port_indices: np.ndarray
):
    port_coordinates = index_to_coordinate(port_indices, config)
    channel = generate_wideband_nearfield_channel(
        port_coordinates,
        scenario["user_positions"],
        scenario["object_positions"],
        config,
        scatterer_positions_comm=scenario.get("scatterer_positions_comm"),
        scatterer_positions_sensing=scenario.get("scatterer_positions_sensing"),
        random_seed=scenario.get("channel_seed"),
    )
    return extract_csi_summary_features(
        channel.h,
        channel.a,
        config.noise_power_comm,
        config.noise_power_sensing,
        config.reference_power,
        config.epsilon,
    )


def select_top_action(
    top_policy: DiscreteTopPortManager,
    env: ProtocolEnv,
    config: SystemConfig,
    args: argparse.Namespace,
    scheduler: NeuralScheduler,
    rng: np.random.Generator,
    features: np.ndarray,
    scenario: dict[str, Any],
) -> tuple[TopAction, str]:
    output = top_policy(features)
    candidates: list[tuple[str, TopAction]] = [
        ("greedy", top_policy.greedy_action(output)),
        ("stay", TopAction(env.previous_indices.copy(), config.duration_max)),
    ]
    for idx in range(max(args.top_candidates, 1)):
        candidates.append((f"sample_{idx}", top_policy.sample_action(output, rng)))
    best_reward = -np.inf
    best_action = candidates[0][1]
    best_kind = candidates[0][0]
    old_stochastic = scheduler.stochastic
    scheduler.stochastic = False
    for kind, candidate in candidates:
        eval_env = make_env(config, args, scheduler, scenario)
        copy_env_state(env, eval_env)
        reward = eval_env.step_top(candidate).reward
        if reward > best_reward:
            best_reward = reward
            best_action = candidate
            best_kind = kind
    scheduler.stochastic = old_stochastic
    return best_action, best_kind


def copy_env_state(source: ProtocolEnv, target: ProtocolEnv) -> None:
    target.previous_indices = source.previous_indices.copy()
    target.queue_lengths = source.queue_lengths.copy()
    target.rate_history = source.rate_history.copy()
    target.sensing_history = source.sensing_history.copy()
    target.violation_history = source.violation_history.copy()
    target.last_e_sw = source.last_e_sw
    target.last_tau_sw = source.last_tau_sw
    target.traffic_rng.bit_generator.state = source.traffic_rng.bit_generator.state


def update_scheduler_from_records(
    scheduler: NeuralScheduler,
    heuristic_scheduler: HeuristicCSIAwareScheduler,
    records: list[dict[str, Any]],
    advantage: float,
    args: argparse.Namespace,
) -> None:
    for record in records:
        csi = record["csi"]
        q_buf = record["q_buf"]
        rate_violation = record["rate_violation"]
        sensing_history = record["sensing_history"]
        schedule: ScheduleAction = record["schedule"]
        target = heuristic_scheduler.schedule(
            csi,
            q_buf=q_buf,
            rate_violation=rate_violation,
            sensing_history=sensing_history,
        )
        scheduler.supervised_update(
            csi,
            q_buf,
            rate_violation,
            sensing_history,
            target,
            learning_rate=args.scheduler_lr,
            weight=args.imitation_weight,
        )
        scheduler.reinforce_update(
            csi,
            q_buf,
            rate_violation,
            sensing_history,
            schedule,
            advantage * args.scheduler_pg_weight,
            learning_rate=args.scheduler_lr,
            entropy_coef=args.scheduler_entropy,
        )


def evaluate_policy(
    config: SystemConfig,
    args: argparse.Namespace,
    scenarios: list[dict[str, Any]],
    *,
    scheduler,
    top_policy: DiscreteTopPortManager | None,
    mode: str,
    rng: np.random.Generator,
) -> float:
    old_stochastic = getattr(scheduler, "stochastic", False)
    if hasattr(scheduler, "stochastic"):
        scheduler.stochastic = False
    rewards = []
    for scenario in scenarios:
        env = make_env(config, args, scheduler, scenario)
        for _ in range(args.steps_per_episode):
            if mode == "fixed":
                action = TopAction(
                    default_port_indices(config),
                    duration=config.duration_max,
                )
            elif mode == "random":
                action = TopAction(
                    random_port_indices(config, rng),
                    duration=int(
                        rng.integers(config.duration_min, config.duration_max + 1)
                    ),
                )
            elif mode == "greedy" and top_policy is not None:
                features = top_state_to_tensor(env.get_top_state(), config)
                action = top_policy.greedy_action(top_policy(features))
            else:
                raise ValueError(f"unknown evaluation mode: {mode}")
            rewards.append(env.step_top(action).reward)
    if hasattr(scheduler, "stochastic"):
        scheduler.stochastic = old_stochastic
    return float(np.mean(rewards))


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
