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
from core.metrics import active_user_qos_metrics
from core.scientific_validity import apply_qos_to_args
from core.ports import default_port_indices, random_port_indices
from core.types import SystemConfig, TopAction
from envs.protocol_env import ProtocolEnv
from policies.top_port_manager import DiscreteTopPortManager, top_state_to_tensor
from solvers.hbf_communication_preservation import CANONICAL_HBF_MODES
from train.train_full_model import (
    build_training_config as build_full_training_config,
    mutate_port_action,
    port_indices_changed,
    random_nonstay_port_indices,
    sample_nonstay_top_action,
    top_entropy_weight_for_step,
    top_move_explore_probability_for_step,
)


LOGGER = logging.getLogger("train_top_smdp")

REWARD_BREAKDOWN_FIELDS = [
    "sensing_term",
    "rate_violation_penalty",
    "queue_penalty",
    "movement_time_penalty",
    "movement_energy_penalty",
    "isac_utility",
    "movement_cost",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the discrete top port manager with a small REINFORCE loop."
    )
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--steps-per-episode", type=int, default=1)
    parser.add_argument("--candidates-per-step", type=int, default=4)
    parser.add_argument("--random-nonstay-candidates", type=int, default=4)
    parser.add_argument("--local-candidates", type=int, default=4)
    parser.add_argument("--nonstay-resample-attempts", type=int, default=8)
    parser.add_argument("--local-max-mutated-fas", type=int, default=2)
    parser.add_argument("--local-max-step", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--top-explore-move-prob-initial", type=float, default=None)
    parser.add_argument("--top-explore-move-prob-final", type=float, default=None)
    parser.add_argument("--top-explore-decay", type=float, default=None)
    parser.add_argument("--top-explore-warmup-steps", type=int, default=None)
    parser.add_argument("--top-entropy-weight-initial", type=float, default=None)
    parser.add_argument("--top-entropy-weight-final", type=float, default=None)
    parser.add_argument("--top-entropy-decay", type=float, default=None)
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
    parser.add_argument("--baseline-beta", type=float, default=0.9)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--gamma-min", type=float, default=None)
    parser.add_argument("--solver-max-iters", type=int, default=3000)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "top_smdp")
    parser.add_argument("--use-hbf", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--hbf-mode", choices=CANONICAL_HBF_MODES, default=None)
    parser.add_argument("--num-candidate-ports", type=int, default=None)
    parser.add_argument("--active-ports-per-fa", type=int, default=None)
    parser.add_argument("--num-rf-chains", type=int, default=None)
    parser.add_argument("--duration-max", type=int, default=None)
    parser.add_argument("--p-max", type=float, default=None)
    parser.add_argument("--rate-min", type=float, default=None)
    parser.add_argument("--traffic-arrival-lambda", type=float, default=None)
    parser.add_argument("--packet-size-bits", type=float, default=None)
    parser.add_argument("--queue-max-bits", type=float, default=None)
    parser.add_argument("--port-movement-speed", type=float, default=None)
    parser.add_argument("--port-movement-power", type=float, default=None)
    parser.add_argument("--fd-backend", type=str, default=None)
    parser.add_argument("--reward-lambda-rate", type=float, default=None)
    parser.add_argument("--reward-lambda-queue", type=float, default=None)
    parser.add_argument("--reward-sensing-weight", type=float, default=None)
    parser.add_argument("--reward-rate-weight", type=float, default=None)
    parser.add_argument("--reward-queue-weight", type=float, default=None)
    parser.add_argument("--reward-move-time-weight", type=float, default=None)
    parser.add_argument("--reward-move-energy-weight", type=float, default=None)
    parser.add_argument("--reward-sensing-ref", type=float, default=None)
    parser.add_argument("--reward-queue-ref", type=float, default=None)
    parser.add_argument("--reward-move-energy-ref", type=float, default=None)
    parser.add_argument("--reward-eps", type=float, default=None)
    parser.add_argument(
        "--path-gain-mode",
        choices=["deterministic", "random"],
        default="deterministic",
    )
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
        config.top_entropy_weight_initial,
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
                "top_advantage",
                "stay_reward",
                "selected_candidate_reward",
                "best_nonstay_reward",
                "best_nonstay_advantage",
                "best_nonstay_kind",
                "candidate_count",
                "nonstay_candidate_count",
                "p_move_explore",
                "top_entropy_weight",
                "sensing_avg",
                "rate_avg_mean",
                "rate_violation_sum",
                "tau_sw",
                "e_sw",
                "cycle_time",
                *REWARD_BREAKDOWN_FIELDS,
                "port_changed",
                "port_changed_rate_recent",
                "queue_mean",
                "queue_max",
                "arrivals_sum",
                "served_sum",
                "dropped_sum",
                "duration",
                "port_indices",
                "candidate_kind",
                "action_source",
            ],
        )
        writer.writeheader()
        port_changed_history: list[float] = []
        for episode in range(1, args.episodes + 1):
            env = make_env(config, args)
            episode_rewards = []
            for step in range(1, args.steps_per_episode + 1):
                global_step = (episode - 1) * args.steps_per_episode + (step - 1)
                state = env.get_top_state()
                features = top_state_to_tensor(state, config)
                action, candidate_kind, diagnostics = select_training_action(
                    policy, env, config, args, rng, features, global_step=global_step
                )
                result = env.step_top(action)
                reward = float(result.reward)
                reward_breakdown = result.reward_breakdown or {}
                baseline = args.baseline_beta * baseline + (
                    1.0 - args.baseline_beta
                ) * reward
                advantage = reward - baseline
                top_advantage = float(diagnostics.get("top_advantage", np.nan))
                if not np.isfinite(top_advantage) or not config.top_use_stay_baseline_advantage:
                    top_advantage = advantage
                top_entropy_weight = top_entropy_weight_for_step(config, global_step)
                policy.reinforce_update(
                    features,
                    action,
                    top_advantage,
                    learning_rate=args.learning_rate,
                    entropy_coef=top_entropy_weight,
                )
                rate_violation = active_user_qos_metrics(
                    result.rate_avg, args.rate_min, result.active_users
                )["qos_violation"]
                port_changed = float((result.reward_breakdown or {}).get("port_changed", 0.0))
                port_changed_history.append(port_changed)
                row = {
                    "episode": episode,
                    "step": step,
                    "reward": reward,
                    "baseline": baseline,
                    "advantage": advantage,
                    "top_advantage": top_advantage,
                    "stay_reward": diagnostics.get("stay_reward", np.nan),
                    "selected_candidate_reward": diagnostics.get(
                        "selected_candidate_reward", np.nan
                    ),
                    "best_nonstay_reward": diagnostics.get(
                        "best_nonstay_reward", np.nan
                    ),
                    "best_nonstay_advantage": diagnostics.get(
                        "best_nonstay_advantage", np.nan
                    ),
                    "best_nonstay_kind": diagnostics.get("best_nonstay_kind", ""),
                    "candidate_count": diagnostics.get("candidate_count", 0),
                    "nonstay_candidate_count": diagnostics.get(
                        "nonstay_candidate_count", 0
                    ),
                    "p_move_explore": diagnostics.get("p_move_explore", np.nan),
                    "top_entropy_weight": top_entropy_weight,
                    "sensing_avg": result.sensing_avg,
                    "rate_avg_mean": float(np.mean(result.rate_avg)),
                    "rate_violation_sum": rate_violation,
                    "tau_sw": result.tau_sw,
                    "e_sw": result.e_sw,
                    "cycle_time": result.cycle_time,
                    **{
                        key: reward_breakdown.get(key, np.nan)
                        for key in REWARD_BREAKDOWN_FIELDS
                    },
                    "port_changed": port_changed,
                    "port_changed_rate_recent": float(
                        np.mean(port_changed_history[-100:])
                    ),
                    "queue_mean": float(np.mean(result.queue_lengths)),
                    "queue_max": float(np.max(result.queue_lengths)),
                    "arrivals_sum": float(np.sum(result.queue_arrivals)),
                    "served_sum": float(np.sum(result.served_bits)),
                    "dropped_sum": float(np.sum(result.dropped_bits)),
                    "duration": result.duration,
                    "port_indices": action.port_indices.tolist(),
                    "candidate_kind": candidate_kind,
                    "action_source": diagnostics.get("action_source", candidate_kind),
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
                    "sense={:.6f} rate_mean={:.3f} q_mean={:.1f} "
                    "changed_recent={:.2f} top_adv={:.4f} tau={:.6f} e={:.6f} "
                    "D={} ports={} source={}".format(
                        episode,
                        episode_reward,
                        best_reward,
                        best_episode,
                        last["sensing_avg"],
                        last["rate_avg_mean"],
                        last["queue_mean"],
                        last["port_changed_rate_recent"],
                        last["top_advantage"],
                        last["tau_sw"],
                        last["e_sw"],
                        last["duration"],
                        last["port_indices"],
                        last["action_source"],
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
        "reward_sensing_weight": config.reward_sensing_weight,
        "reward_rate_weight": config.reward_rate_weight,
        "reward_queue_weight": config.reward_queue_weight,
        "reward_move_time_weight": config.reward_move_time_weight,
        "reward_move_energy_weight": config.reward_move_energy_weight,
        "reward_sensing_ref": config.reward_sensing_ref,
        "reward_queue_ref": config.reward_queue_ref,
        "reward_move_energy_ref": config.reward_move_energy_ref,
        "reward_eps": config.reward_eps,
        "top_explore_move_prob_initial": config.top_explore_move_prob_initial,
        "top_explore_move_prob_final": config.top_explore_move_prob_final,
        "top_explore_decay": config.top_explore_decay,
        "top_explore_warmup_steps": config.top_explore_warmup_steps,
        "top_entropy_weight_initial": config.top_entropy_weight_initial,
        "top_entropy_weight_final": config.top_entropy_weight_final,
        "top_entropy_decay": config.top_entropy_decay,
        "top_use_stay_baseline_advantage": config.top_use_stay_baseline_advantage,
        "top_allow_stay_as_winner_after_warmup": (
            config.top_allow_stay_as_winner_after_warmup
        ),
        "path_gain_mode": config.path_gain_mode,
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
    if getattr(args, "config", None) is not None:
        return build_full_training_config(args)
    raw = dataclasses.asdict(load_config())
    num_fa = 2
    num_candidate_ports = args.num_candidate_ports or 8
    active_ports_per_fa = args.active_ports_per_fa or 1
    num_rf_chains = args.num_rf_chains or 2
    duration_max = args.duration_max or 3
    p_max = args.p_max if args.p_max is not None else 2.0
    traffic_arrival_lambda = (
        args.traffic_arrival_lambda
        if args.traffic_arrival_lambda is not None
        else 150.0
    )
    packet_size_bits = args.packet_size_bits or 12000.0
    queue_max_bits = args.queue_max_bits or 1.0e7
    num_active_ports = num_fa * active_ports_per_fa
    raw.update(
        {
            "num_rb": 1,
            "num_users": 2,
            "num_objects": 1,
            "num_fa": num_fa,
            "num_candidate_ports": num_candidate_ports,
            "num_active_ports_per_fa": active_ports_per_fa,
            "num_active_ports": num_active_ports,
            "num_rf_chains": num_rf_chains,
            "rb_frequencies": [28.0e9],
            "duration_min": 1,
            "duration_max": duration_max,
            "g_max": 2,
            "u_max": 1,
            "p_max": p_max,
            "movement_speed": args.port_movement_speed
            if args.port_movement_speed is not None
            else 0.08,
            "movement_power": args.port_movement_power
            if args.port_movement_power is not None
            else 0.01,
            "noise_power_comm": 1.0e-3,
            "noise_power_sensing": 1.0e-3,
            "traffic_arrival_lambda": traffic_arrival_lambda,
            "packet_size_bits": packet_size_bits,
            "queue_max_bits": queue_max_bits,
            "reward_queue_ref": queue_max_bits,
            "initial_queue_bits": 0.0,
            "reward_lambda_rate": args.reward_lambda_rate
            if args.reward_lambda_rate is not None
            else 1.0e-7,
            "reward_lambda_queue": args.reward_lambda_queue
            if args.reward_lambda_queue is not None
            else 0.02,
            "random_seed": args.seed,
            "path_gain_mode": getattr(args, "path_gain_mode", "deterministic"),
        }
    )
    for key in (
        "reward_sensing_weight",
        "reward_rate_weight",
        "reward_queue_weight",
        "reward_move_time_weight",
        "reward_move_energy_weight",
        "reward_sensing_ref",
        "reward_queue_ref",
        "reward_move_energy_ref",
        "reward_eps",
        "top_explore_move_prob_initial",
        "top_explore_move_prob_final",
        "top_explore_decay",
        "top_explore_warmup_steps",
        "top_entropy_weight_initial",
        "top_entropy_weight_final",
        "top_entropy_decay",
        "top_use_stay_baseline_advantage",
        "top_allow_stay_as_winner_after_warmup",
    ):
        value = getattr(args, key, None)
        if value is not None:
            raw[key] = value
    if getattr(args, "entropy_coef", None) is not None:
        raw["top_entropy_weight_initial"] = args.entropy_coef
        raw["top_entropy_weight_final"] = args.entropy_coef
    config = SystemConfig.from_dict(raw)
    apply_qos_to_args(args, config)
    return config


def make_env(config: SystemConfig, args: argparse.Namespace) -> ProtocolEnv:
    return ProtocolEnv(
        config=config,
        gamma_min=args.gamma_min,
        rate_min=np.full(config.num_users, args.rate_min, dtype=float),
        solver_kwargs={"eps": 1.0e-4, "max_iters": args.solver_max_iters},
        use_hbf=args.use_hbf,
        hbf_algorithm_mode=getattr(args, "hbf_mode", None),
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
                duration=int(rng.choice(config.top_duration_choices)),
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
    *,
    global_step: int = 0,
) -> tuple[TopAction, str, dict[str, float | str]]:
    candidates: list[tuple[str, TopAction]] = []
    output = policy(features)
    p_move_explore = top_move_explore_probability_for_step(config, global_step)
    candidates.append(("greedy", policy.greedy_action(output)))
    candidates.append(("stay", TopAction(env.previous_indices.copy(), config.duration_max)))
    for idx in range(max(args.candidates_per_step, 1)):
        candidates.append((f"sample_{idx}", policy.sample_action(output, rng)))
    force_move = bool(rng.random() < p_move_explore)
    forced_kind = ""
    if force_move:
        forced_action, forced_kind = sample_nonstay_top_action(
            policy,
            output,
            env.previous_indices,
            config,
            rng,
            max_attempts=getattr(args, "nonstay_resample_attempts", 8),
            max_mutated_fas=getattr(args, "local_max_mutated_fas", 2),
            max_step=getattr(args, "local_max_step", 2),
        )
        candidates.append((forced_kind, forced_action))
    for idx in range(max(getattr(args, "random_nonstay_candidates", 0), 0)):
        candidates.append(
            (
                f"random_nonstay_{idx}",
                TopAction(
                    random_nonstay_port_indices(
                        env.previous_indices,
                        config,
                        rng,
                        max_attempts=getattr(args, "nonstay_resample_attempts", 8),
                        max_mutated_fas=getattr(args, "local_max_mutated_fas", 2),
                        max_step=getattr(args, "local_max_step", 2),
                    ),
                    duration=int(rng.choice(config.top_duration_choices)),
                ),
            )
        )
    for idx in range(max(getattr(args, "local_candidates", 0), 0)):
        candidates.append(
            (
                f"local_{idx}",
                TopAction(
                    mutate_port_action(
                        env.previous_indices,
                        config,
                        rng,
                        max_mutated_fas=getattr(args, "local_max_mutated_fas", 2),
                        max_step=getattr(args, "local_max_step", 2),
                    ),
                    duration=int(rng.choice(config.top_duration_choices)),
                ),
            )
        )

    evaluated: list[dict] = []
    for kind, candidate in candidates:
        eval_env = clone_env(env, config, args)
        result = eval_env.step_top(candidate)
        evaluated.append(
            {
                "kind": kind,
                "action": candidate,
                "reward": float(result.reward),
                "changed": port_indices_changed(
                    env.previous_indices, candidate.port_indices
                ),
            }
        )

    best = max(evaluated, key=lambda item: item["reward"])
    stay_entries = [
        item
        for item in evaluated
        if not port_indices_changed(env.previous_indices, item["action"].port_indices)
    ]
    stay = max(stay_entries, key=lambda item: item["reward"])
    nonstay_entries = [item for item in evaluated if item["changed"]]
    best_nonstay = (
        max(nonstay_entries, key=lambda item: item["reward"])
        if nonstay_entries
        else None
    )
    forced_entry = next(
        (item for item in evaluated if forced_kind and item["kind"] == forced_kind),
        None,
    )
    warmup_active = global_step < config.top_explore_warmup_steps
    if forced_entry is not None and forced_entry["changed"]:
        selected = forced_entry
        action_source = (
            "local_mutation" if forced_kind == "local_mutation" else "random_nonstay"
        )
    elif (
        warmup_active
        and config.top_use_stay_baseline_advantage
        and best_nonstay is not None
    ):
        selected = best_nonstay
        action_source = "stay_baseline_advantage"
    elif (
        not config.top_allow_stay_as_winner_after_warmup
        and best_nonstay is not None
    ):
        selected = best_nonstay
        action_source = "stay_baseline_advantage"
    else:
        selected = best
        if selected["kind"] == "stay":
            action_source = "stay"
        elif selected["kind"].startswith("sample"):
            action_source = "sampled"
        elif selected["kind"].startswith("local"):
            action_source = "local_mutation"
        elif selected["kind"].startswith("random_nonstay"):
            action_source = "random_nonstay"
        else:
            action_source = "candidate_best"

    stay_reward = float(stay["reward"])
    best_nonstay_reward = (
        np.nan if best_nonstay is None else float(best_nonstay["reward"])
    )
    diagnostics = {
        "action_source": action_source,
        "stay_reward": stay_reward,
        "selected_candidate_reward": float(selected["reward"]),
        "top_advantage": float(selected["reward"]) - stay_reward,
        "best_nonstay_reward": best_nonstay_reward,
        "best_nonstay_advantage": best_nonstay_reward - stay_reward,
        "best_nonstay_kind": "" if best_nonstay is None else best_nonstay["kind"],
        "candidate_count": len(evaluated),
        "nonstay_candidate_count": len(nonstay_entries),
        "p_move_explore": p_move_explore,
    }
    return selected["action"], selected["kind"], diagnostics


def clone_env(env: ProtocolEnv, config: SystemConfig, args: argparse.Namespace) -> ProtocolEnv:
    cloned = make_env(config, args)
    cloned.restore_full_snapshot(env.get_full_snapshot())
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
