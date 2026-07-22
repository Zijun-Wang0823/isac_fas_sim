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
from solvers.hbf_communication_preservation import (
    CHANNEL_AWARE_HBF_MODE,
    FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE,
    FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
    LEGACY_UNWEIGHTED_HBF_MODE,
    STREAM_NORMALIZED_HBF_MODE,
)


LOGGER = logging.getLogger("train_full_model")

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
        description=(
            "Train the whole decision model: discrete top manager plus learned "
            "CSI-summary scheduler. FD/HBF remain deterministic physical modules."
        )
    )
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--steps-per-episode", type=int, default=2)
    parser.add_argument("--top-candidates", type=int, default=6)
    parser.add_argument("--top-local-candidates", type=int, default=4)
    parser.add_argument("--top-local-mutation-fraction", type=float, default=0.10)
    parser.add_argument("--top-random-nonstay-candidates", type=int, default=4)
    parser.add_argument("--top-nonstay-resample-attempts", type=int, default=8)
    parser.add_argument("--top-local-max-mutated-fas", type=int, default=2)
    parser.add_argument("--top-local-max-step", type=int, default=2)
    parser.add_argument("--scheduler-pretrain-steps", type=int, default=120)
    parser.add_argument("--validation-scenarios", type=int, default=6)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--top-lr", type=float, default=0.03)
    parser.add_argument("--scheduler-lr", type=float, default=0.03)
    parser.add_argument("--top-entropy", type=float, default=None)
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
    parser.add_argument("--scheduler-entropy", type=float, default=0.01)
    parser.add_argument("--scheduler-pg-weight", type=float, default=0.1)
    parser.add_argument("--imitation-weight", type=float, default=1.0)
    parser.add_argument("--baseline-beta", type=float, default=0.9)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--gamma-min", type=float, default=None)
    parser.add_argument("--solver-max-iters", type=int, default=2000)
    parser.add_argument(
        "--fd-backend",
        choices=["sdp", "large_array", "large_array_reduced_sdp"],
        default=None,
    )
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
    parser.add_argument("--traffic-arrival-lambda", type=float, default=None)
    parser.add_argument("--packet-size-bits", type=float, default=None)
    parser.add_argument("--queue-max-bits", type=float, default=None)
    parser.add_argument("--reward-lambda-rate", type=float, default=None)
    parser.add_argument("--reward-lambda-queue", type=float, default=None)
    parser.add_argument("--reward-lambda-switch-power", type=float, default=None)
    parser.add_argument("--reward-lambda-switch-delay", type=float, default=None)
    parser.add_argument("--reward-sensing-weight", type=float, default=None)
    parser.add_argument("--reward-rate-weight", type=float, default=None)
    parser.add_argument("--reward-queue-weight", type=float, default=None)
    parser.add_argument("--reward-move-time-weight", type=float, default=None)
    parser.add_argument("--reward-move-energy-weight", type=float, default=None)
    parser.add_argument("--reward-sensing-ref", type=float, default=None)
    parser.add_argument("--reward-queue-ref", type=float, default=None)
    parser.add_argument("--reward-move-energy-ref", type=float, default=None)
    parser.add_argument("--reward-eps", type=float, default=None)
    parser.add_argument("--use-hbf", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--hbf-mode",
        choices=(
            LEGACY_UNWEIGHTED_HBF_MODE,
            STREAM_NORMALIZED_HBF_MODE,
            CHANNEL_AWARE_HBF_MODE,
            FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
            FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE,
        ),
        default=None,
    )
    parser.add_argument("--scatterers-per-link", type=int, default=2)
    parser.add_argument(
        "--path-gain-mode",
        choices=["deterministic", "random"],
        default=None,
        help="Complex scatterer gain mode. Deterministic is the default physical model.",
    )
    parser.add_argument("--initial-queue-load-max", type=float, default=0.20)
    parser.add_argument("--user-speed-mps", type=float, default=1.20)
    parser.add_argument("--target-speed-mps", type=float, default=0.50)
    parser.add_argument("--initial-top-policy", type=Path, default=None)
    parser.add_argument("--initial-scheduler", type=Path, default=None)
    parser.add_argument(
        "--port-sweep-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--port-sweep-random-actions", type=int, default=8)
    parser.add_argument("--port-sweep-local-mutations", type=int, default=8)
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
    if config.fd_backend == "sdp" and config.num_active_ports > 16:
        raise ValueError(
            "The SDP backend is intended for small validation cases. Use "
            "--fd-backend large_array_reduced_sdp for large-array training."
        )
    LOGGER.info(
        "Training setting: fd_backend=%s rb=%d users=%d objects=%d active_ports=%d "
        "rf_chains=%d fa_length_lambda=%.3f port_speed=%.3f path_gain_mode=%s "
        "user_speed=%.3f target_speed=%.3f",
        config.fd_backend,
        config.num_rb,
        config.num_users,
        config.num_objects,
        config.num_active_ports,
        config.num_rf_chains,
        config.fa_length_lambda,
        float(np.mean(config.movement_speed)),
        config.path_gain_mode,
        args.user_speed_mps,
        args.target_speed_mps,
    )
    print(
        "[full] setting fd_backend={} rb={} users={} targets={} active_ports={} "
        "rf_chains={} fa_len={:.1f}lambda port_speed={:.2f}m/s path_gain_mode={} "
        "user_speed={:.2f}m/s target_speed={:.2f}m/s".format(
            config.fd_backend,
            config.num_rb,
            config.num_users,
            config.num_objects,
            config.num_active_ports,
            config.num_rf_chains,
            config.fa_length_lambda,
            float(np.mean(config.movement_speed)),
            config.path_gain_mode,
            args.user_speed_mps,
            args.target_speed_mps,
        )
    )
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
        user_speed_mps=args.user_speed_mps,
        target_speed_mps=args.target_speed_mps,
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
            user_speed_mps=args.user_speed_mps,
            target_speed_mps=args.target_speed_mps,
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
    port_sweep_csv: Path | None = None
    if getattr(args, "port_sweep_diagnostics", True):
        port_sweep_csv = run_port_sweep_diagnostics(
            config,
            args,
            learned_scheduler,
            first_scenario,
            rng,
            run_dir / "port_sweep.csv",
            num_random_actions=getattr(args, "port_sweep_random_actions", 8),
            num_local_mutations=getattr(args, "port_sweep_local_mutations", 8),
        )
        print(f"[full] saved port sweep diagnostics: {port_sweep_csv}")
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
    port_changed_history: list[float] = []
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
                "validation_reward",
                "sensing_avg",
                "rate_avg_mean",
                "tau_sw",
                "e_sw",
                "cycle_time",
                *REWARD_BREAKDOWN_FIELDS,
                "movement_total_distance",
                "movement_max_distance",
                "movement_moved_fa_count",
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
                "fd_statuses",
                "mobility_elapsed_time",
                "user_x_mean",
                "target_x_mean",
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
                user_speed_mps=args.user_speed_mps,
                target_speed_mps=args.target_speed_mps,
            )
            env = make_env(config, args, learned_scheduler, scenario)
            episode_rewards = []
            last_row: dict[str, Any] | None = None
            for step in range(1, args.steps_per_episode + 1):
                global_step = (episode - 1) * args.steps_per_episode + (step - 1)
                features = top_state_to_tensor(env.get_top_state(), config)
                action, kind, selection_diagnostics = select_top_action(
                    top_policy,
                    env,
                    config,
                    args,
                    learned_scheduler,
                    rng,
                    features,
                    scenario,
                    global_step=global_step,
                )
                learned_scheduler.stochastic = True
                result = env.step_top(action)
                switching = env.last_switching
                reward = float(result.reward)
                baseline = args.baseline_beta * baseline + (
                    1.0 - args.baseline_beta
                ) * reward
                advantage = reward - baseline
                top_advantage = float(
                    selection_diagnostics.get("top_advantage", np.nan)
                )
                if not np.isfinite(top_advantage) or not config.top_use_stay_baseline_advantage:
                    top_advantage = advantage
                top_entropy_weight = top_entropy_weight_for_step(config, global_step)
                top_policy.reinforce_update(
                    features,
                    action,
                    top_advantage,
                    learning_rate=args.top_lr,
                    entropy_coef=top_entropy_weight,
                )
                update_scheduler_from_records(
                    learned_scheduler,
                    heuristic_scheduler,
                    env.last_fast_records,
                    advantage,
                    args,
                )
                fd_statuses = [record["fd_status"] for record in env.last_fast_records]
                reward_breakdown = result.reward_breakdown or {}
                port_changed = float(switching["moved_fa_count"] > 0)
                port_changed_history.append(port_changed)
                recent_changed = float(np.mean(port_changed_history[-100:]))
                last_row = {
                    "episode": episode,
                    "step": step,
                    "reward": reward,
                    "baseline": baseline,
                    "advantage": advantage,
                    "top_advantage": top_advantage,
                    "stay_reward": selection_diagnostics.get("stay_reward", np.nan),
                    "selected_candidate_reward": selection_diagnostics.get(
                        "selected_candidate_reward", np.nan
                    ),
                    "best_nonstay_reward": selection_diagnostics.get(
                        "best_nonstay_reward", np.nan
                    ),
                    "best_nonstay_advantage": selection_diagnostics.get(
                        "best_nonstay_advantage", np.nan
                    ),
                    "best_nonstay_kind": selection_diagnostics.get(
                        "best_nonstay_kind", ""
                    ),
                    "candidate_count": selection_diagnostics.get(
                        "candidate_count", 0
                    ),
                    "nonstay_candidate_count": selection_diagnostics.get(
                        "nonstay_candidate_count", 0
                    ),
                    "p_move_explore": selection_diagnostics.get(
                        "p_move_explore", np.nan
                    ),
                    "top_entropy_weight": top_entropy_weight,
                    "validation_reward": np.nan,
                    "sensing_avg": result.sensing_avg,
                    "rate_avg_mean": float(np.mean(result.rate_avg)),
                    "tau_sw": result.tau_sw,
                    "e_sw": result.e_sw,
                    "cycle_time": result.cycle_time,
                    **{
                        key: reward_breakdown.get(key, np.nan)
                        for key in REWARD_BREAKDOWN_FIELDS
                    },
                    "movement_total_distance": switching["total_distance"],
                    "movement_max_distance": switching["max_distance"],
                    "movement_moved_fa_count": switching["moved_fa_count"],
                    "port_changed": port_changed,
                    "port_changed_rate_recent": recent_changed,
                    "queue_mean": float(np.mean(result.queue_lengths)),
                    "queue_max": float(np.max(result.queue_lengths)),
                    "arrivals_sum": float(np.sum(result.queue_arrivals)),
                    "served_sum": float(np.sum(result.served_bits)),
                    "dropped_sum": float(np.sum(result.dropped_bits)),
                    "duration": result.duration,
                    "port_indices": action.port_indices.tolist(),
                    "candidate_kind": kind,
                    "action_source": selection_diagnostics.get(
                        "action_source", kind
                    ),
                    "fd_statuses": fd_statuses,
                    "mobility_elapsed_time": env.mobility_elapsed_time,
                    "user_x_mean": float(np.mean(env.user_positions[:, 0])),
                    "target_x_mean": float(np.mean(env.object_positions[:, 0])),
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
                    "candidate=%s duration=%s move_dist=%.6e max_move=%.6e "
                    "moved_fa=%d changed_recent=%.3f top_adv=%.6f "
                    "tau_sw=%.6e e_sw=%.6e ports=%s "
                    "fd_statuses=%s mobility_time=%.6f",
                    episode,
                    float(np.mean(episode_rewards)),
                    validation_reward,
                    best_validation,
                    last_row["queue_mean"],
                    last_row["rate_avg_mean"],
                    seconds_per_episode,
                    last_row["candidate_kind"],
                    last_row["duration"],
                    last_row["movement_total_distance"],
                    last_row["movement_max_distance"],
                    last_row["movement_moved_fa_count"],
                    last_row["port_changed_rate_recent"],
                    last_row["top_advantage"],
                    last_row["tau_sw"],
                    last_row["e_sw"],
                    last_row["port_indices"],
                    last_row["fd_statuses"],
                    last_row["mobility_elapsed_time"],
                )
            if episode % args.log_every == 0 or episode == args.episodes:
                print(
                    "[full] ep={:03d} train={:.6f} val={:.6f} best={:.6f}@{} "
                    "sense={:.6f} rate_mean={:.3f} q_mean={:.1f} "
                    "move={:.3e} max_move={:.3e} moved_fa={} "
                    "changed_recent={:.2f} top_adv={:.4f} tau={:.6e} "
                    "e={:.6e} mob_t={:.4f} sec_ep={:.2f} "
                    "D={} ports={} kind={} source={}".format(
                        episode,
                        float(np.mean(episode_rewards)),
                        validation_reward,
                        best_validation,
                        best_episode,
                        last_row["sensing_avg"],
                        last_row["rate_avg_mean"],
                        last_row["queue_mean"],
                        last_row["movement_total_distance"],
                        last_row["movement_max_distance"],
                        last_row["movement_moved_fa_count"],
                        last_row["port_changed_rate_recent"],
                        last_row["top_advantage"],
                        last_row["tau_sw"],
                        last_row["e_sw"],
                        last_row["mobility_elapsed_time"],
                        last_row["seconds_per_episode"],
                        last_row["duration"],
                        last_row["port_indices"],
                        last_row["candidate_kind"],
                        last_row["action_source"],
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
        "hbf_mode": getattr(args, "hbf_mode", None),
        "fd_backend": config.fd_backend,
        "num_rb": config.num_rb,
        "num_users": config.num_users,
        "num_objects": config.num_objects,
        "num_active_ports": config.num_active_ports,
        "num_rf_chains": config.num_rf_chains,
        "fa_length_lambda": config.fa_length_lambda,
        "fas_switching_model": "minimum-matched discrete FAS port displacement",
        "path_gain_mode": config.path_gain_mode,
        "port_movement_speed": float(np.mean(config.movement_speed)),
        "port_movement_power": float(np.mean(config.movement_power)),
        "top_local_candidates": args.top_local_candidates,
        "top_local_mutation_fraction": args.top_local_mutation_fraction,
        "top_random_nonstay_candidates": args.top_random_nonstay_candidates,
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
        "user_speed_mps": args.user_speed_mps,
        "target_speed_mps": args.target_speed_mps,
        "rate_min": args.rate_min,
        "reward_sensing_weight": config.reward_sensing_weight,
        "reward_rate_weight": config.reward_rate_weight,
        "reward_queue_weight": config.reward_queue_weight,
        "reward_move_time_weight": config.reward_move_time_weight,
        "reward_move_energy_weight": config.reward_move_energy_weight,
        "reward_sensing_ref": config.reward_sensing_ref,
        "reward_queue_ref": config.reward_queue_ref,
        "reward_move_energy_ref": config.reward_move_energy_ref,
        "reward_eps": config.reward_eps,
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
        "port_sweep_csv": None if port_sweep_csv is None else str(port_sweep_csv),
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
    config_path = getattr(args, "config", None)
    raw = dataclasses.asdict(load_config(config_path)) if config_path else dataclasses.asdict(load_config())

    def set_if_present(arg_name: str, raw_name: str | None = None) -> None:
        value = getattr(args, arg_name, None)
        if value is not None:
            raw[raw_name or arg_name] = value

    for arg_name, raw_name in (
        ("num_rb", "num_rb"),
        ("num_users", "num_users"),
        ("num_objects", "num_objects"),
        ("num_fa", "num_fa"),
        ("num_candidate_ports", "num_candidate_ports"),
        ("active_ports_per_fa", "num_active_ports_per_fa"),
        ("num_rf_chains", "num_rf_chains"),
        ("duration_max", "duration_max"),
        ("g_max", "g_max"),
        ("u_max", "u_max"),
        ("p_max", "p_max"),
        ("fa_length_lambda", "fa_length_lambda"),
        ("port_movement_speed", "movement_speed"),
        ("port_movement_power", "movement_power"),
        ("traffic_arrival_lambda", "traffic_arrival_lambda"),
        ("packet_size_bits", "packet_size_bits"),
        ("queue_max_bits", "queue_max_bits"),
        ("reward_lambda_rate", "reward_lambda_rate"),
        ("reward_lambda_queue", "reward_lambda_queue"),
        ("reward_lambda_switch_power", "reward_lambda_switch_power"),
        ("reward_lambda_switch_delay", "reward_lambda_switch_delay"),
        ("path_gain_mode", "path_gain_mode"),
        ("fd_backend", "fd_backend"),
    ):
        set_if_present(arg_name, raw_name)
    if getattr(args, "duration_max", None) is not None:
        raw["top_duration_choices"] = None
        raw["diagnostic_duration_choices"] = None
    if getattr(args, "seed", None) is not None:
        raw["random_seed"] = args.seed
    if config_path is None:
        raw.setdefault("fd_backend", "large_array")
        if getattr(args, "fd_backend", None) is None:
            raw["fd_backend"] = "large_array"
        raw["duration_min"] = 1
        raw["noise_power_comm"] = 1.0e-3
        raw["noise_power_sensing"] = 1.0e-3
        raw["initial_queue_bits"] = 0.0
    if getattr(args, "queue_max_bits", None) is not None:
        raw["reward_queue_ref"] = args.queue_max_bits
    if (
        getattr(args, "num_rb", None) is not None
        or config_path is None
        and "rb_frequencies" not in raw
    ):
        num_rb = int(raw["num_rb"])
        raw["rb_frequencies"] = [28.0e9 + 1.0e6 * idx for idx in range(num_rb)]
    raw["num_active_ports"] = int(raw["num_fa"]) * int(raw["num_active_ports_per_fa"])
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
        "fast_reward_sensing_weight",
        "fast_reward_rate_weight",
        "fast_reward_queue_weight",
        "fast_reward_slack_weight",
        "fast_reward_sensing_ref",
        "fast_reward_slack_ref",
        "fast_reward_eps",
    ):
        value = getattr(args, key, None)
        if value is not None:
            raw[key] = value
    if getattr(args, "top_entropy", None) is not None:
        raw["top_entropy_weight_initial"] = args.top_entropy
        raw["top_entropy_weight_final"] = args.top_entropy
    config = SystemConfig.from_dict(raw)
    from core.scientific_validity import apply_qos_to_args

    apply_qos_to_args(args, config)
    return config


def sample_scenario(
    config: SystemConfig,
    rng: np.random.Generator,
    *,
    scatterers_per_link: int = 2,
    initial_queue_load_max: float = 0.20,
    user_speed_mps: float = 0.0,
    target_speed_mps: float = 0.0,
) -> dict[str, Any]:
    user_positions = np.zeros((config.num_users, 3), dtype=float)
    object_positions = np.zeros((config.num_objects, 3), dtype=float)
    for k in range(config.num_users):
        user_positions[k] = [
            rng.uniform(config.user_range_min_m, config.user_range_max_m),
            rng.uniform(config.cross_range_min_m, config.cross_range_max_m),
            rng.uniform(config.height_min_m, config.height_max_m),
        ]
    for u in range(config.num_objects):
        object_positions[u] = [
            rng.uniform(config.object_range_min_m, config.object_range_max_m),
            rng.uniform(config.cross_range_min_m, config.cross_range_max_m),
            rng.uniform(config.height_min_m, config.height_max_m),
        ]
    legacy_scatterer_count = max(int(scatterers_per_link), 0)
    scene = _sample_shared_scene(config, rng)
    if scene is None:
        scatterer_positions_comm = _sample_link_scatterers(
            user_positions, legacy_scatterer_count, rng
        )
        scatterer_positions_sensing = _sample_link_scatterers(
            object_positions, legacy_scatterer_count, rng
        )
        scatterer_gains_comm = None
        scatterer_gains_sensing = None
        comm_scatterer_indices = None
        sensing_scatterer_indices = None
        scene_positions = None
        scene_coefficients = None
    else:
        scene_positions, scene_coefficients = scene
        comm_scatterer_indices = _sample_scene_indices(
            config.num_users,
            max(config.comm_paths_per_link - 1, 0),
            config.num_scene_scatterers,
            rng,
        )
        sensing_scatterer_indices = _sample_scene_indices(
            config.num_objects,
            max(config.sensing_paths_per_link - 1, 0),
            config.num_scene_scatterers,
            rng,
        )
        scatterer_positions_comm = scene_positions[comm_scatterer_indices]
        scatterer_positions_sensing = scene_positions[sensing_scatterer_indices]
        scatterer_gains_comm = scene_coefficients[comm_scatterer_indices]
        scatterer_gains_sensing = scene_coefficients[sensing_scatterer_indices]
    queue_load = max(float(initial_queue_load_max), 0.0)
    return {
        "user_positions": user_positions,
        "object_positions": object_positions,
        "user_velocities": _sample_velocities(
            config.num_users, user_speed_mps, rng
        ),
        "object_velocities": _sample_velocities(
            config.num_objects, target_speed_mps, rng
        ),
        "scatterer_positions_comm": scatterer_positions_comm,
        "scatterer_positions_sensing": scatterer_positions_sensing,
        "scatterer_gains_comm": scatterer_gains_comm,
        "scatterer_gains_sensing": scatterer_gains_sensing,
        "scene_scatterer_positions": scene_positions,
        "scene_scatterer_coefficients": scene_coefficients,
        "comm_scatterer_indices": comm_scatterer_indices,
        "sensing_scatterer_indices": sensing_scatterer_indices,
        "initial_queue_bits": rng.uniform(
            0.0,
            min(queue_load, 1.0) * config.queue_max_bits,
            size=config.num_users,
        ),
        "channel_seed": int(rng.integers(0, 2**31 - 1)),
    }


def _sample_shared_scene(
    config: SystemConfig, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray] | None:
    if config.num_scene_scatterers <= 0:
        return None
    ranges = rng.uniform(
        min(config.user_range_min_m, config.object_range_min_m),
        max(config.user_range_max_m, config.object_range_max_m),
        size=config.num_scene_scatterers,
    )
    cross = rng.uniform(
        config.cross_range_min_m,
        config.cross_range_max_m,
        size=config.num_scene_scatterers,
    )
    heights = rng.uniform(
        config.height_min_m,
        config.height_max_m,
        size=config.num_scene_scatterers,
    )
    positions = np.column_stack([ranges, cross, heights])
    reflected_paths = max(config.comm_paths_per_link - 1, 1)
    amplitude = 0.25 / np.sqrt(reflected_paths)
    if config.path_gain_mode == "deterministic":
        phases = np.linspace(0.0, 2.0 * np.pi, config.num_scene_scatterers, endpoint=False)
    else:
        phases = rng.uniform(0.0, 2.0 * np.pi, size=config.num_scene_scatterers)
    coefficients = amplitude * np.exp(1j * phases)
    return positions, coefficients


def _sample_scene_indices(
    rows: int,
    cols: int,
    scene_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if cols <= 0 or scene_size <= 0:
        return np.zeros((rows, 0), dtype=np.int64)
    replace = cols > scene_size
    out = np.zeros((rows, cols), dtype=np.int64)
    for row in range(rows):
        out[row] = rng.choice(scene_size, size=cols, replace=replace)
    return out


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


def _sample_velocities(
    count: int, max_speed_mps: float, rng: np.random.Generator
) -> np.ndarray:
    velocities = np.zeros((count, 3), dtype=float)
    speed_limit = max(float(max_speed_mps), 0.0)
    if count == 0 or speed_limit == 0.0:
        return velocities
    directions = rng.uniform(0.0, 2.0 * np.pi, size=count)
    speeds = rng.uniform(0.25 * speed_limit, speed_limit, size=count)
    velocities[:, 0] = speeds * np.cos(directions)
    velocities[:, 1] = speeds * np.sin(directions)
    return velocities


def make_env(
    config: SystemConfig,
    args: argparse.Namespace,
    scheduler,
    scenario: dict[str, Any],
) -> ProtocolEnv:
    has_scene = scenario.get("scene_scatterer_positions") is not None
    env = ProtocolEnv(
        config=config,
        user_positions=scenario["user_positions"],
        object_positions=scenario["object_positions"],
        user_velocities=scenario.get("user_velocities"),
        object_velocities=scenario.get("object_velocities"),
        scatterer_positions_comm=None
        if has_scene
        else scenario.get("scatterer_positions_comm"),
        scatterer_positions_sensing=None
        if has_scene
        else scenario.get("scatterer_positions_sensing"),
        scene_scatterer_positions=scenario.get("scene_scatterer_positions"),
        scene_scatterer_coefficients=scenario.get("scene_scatterer_coefficients"),
        comm_scatterer_indices=scenario.get("comm_scatterer_indices"),
        sensing_scatterer_indices=scenario.get("sensing_scatterer_indices"),
        channel_seed=scenario.get("channel_seed"),
        gamma_min=args.gamma_min,
        rate_min=np.full(config.num_users, args.rate_min, dtype=float),
        solver_kwargs={"eps": 1.0e-4, "max_iters": args.solver_max_iters},
        fd_backend=getattr(args, "fd_backend", None) or config.fd_backend,
        scheduler=scheduler,
        use_hbf=args.use_hbf,
        hbf_algorithm_mode=getattr(args, "hbf_mode", None),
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
            user_speed_mps=getattr(args, "user_speed_mps", 0.0),
            target_speed_mps=getattr(args, "target_speed_mps", 0.0),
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
        scatterer_gains_comm=scenario.get("scatterer_gains_comm"),
        scatterer_gains_sensing=scenario.get("scatterer_gains_sensing"),
        random_seed=scenario.get("channel_seed"),
    )
    if config.layer2_gap_input_mode != "disabled":
        from solvers.codeword_gap import csi_with_predecision_gap

        csi, _ = csi_with_predecision_gap(channel, config)
        return csi
    return extract_csi_summary_features(
        channel.h,
        channel.a,
        config.noise_power_comm,
        config.noise_power_sensing,
        config.reference_power,
        config.epsilon,
    )


def run_port_sweep_diagnostics(
    config: SystemConfig,
    args: argparse.Namespace,
    scheduler,
    scenario: dict[str, Any],
    rng: np.random.Generator,
    output_csv: Path,
    *,
    num_random_actions: int,
    num_local_mutations: int,
) -> Path:
    base_env = make_env(config, args, scheduler, scenario)
    previous_indices = base_env.previous_indices.copy()
    actions: list[tuple[str, TopAction]] = [
        ("stay", TopAction(previous_indices.copy(), config.duration_max))
    ]
    for idx in range(max(int(num_random_actions), 0)):
        actions.append(
            (
                f"random_nonstay_{idx}",
                TopAction(
                    random_nonstay_port_indices(
                        previous_indices,
                        config,
                        rng,
                        max_attempts=getattr(args, "top_nonstay_resample_attempts", 8),
                        max_mutated_fas=getattr(args, "top_local_max_mutated_fas", 2),
                        max_step=getattr(args, "top_local_max_step", 2),
                    ),
                    config.duration_max,
                ),
            )
        )
    for idx in range(max(int(num_local_mutations), 0)):
        actions.append(
            (
                f"local_mutation_{idx}",
                TopAction(
                    mutate_port_action(
                        previous_indices,
                        config,
                        rng,
                        max_mutated_fas=getattr(args, "top_local_max_mutated_fas", 2),
                        max_step=getattr(args, "top_local_max_step", 2),
                    ),
                    config.duration_max,
                ),
            )
        )

    old_stochastic = getattr(scheduler, "stochastic", False)
    if hasattr(scheduler, "stochastic"):
        scheduler.stochastic = False
    rows: list[dict[str, Any]] = []
    for source, action in actions:
        eval_env = make_env(config, args, scheduler, scenario)
        copy_env_state(base_env, eval_env)
        result = eval_env.step_top(action)
        switching = eval_env.last_switching
        breakdown = result.reward_breakdown or {}
        rows.append(
            {
                "action_source": source,
                "reward": float(result.reward),
                "isac_utility": breakdown.get("isac_utility", np.nan),
                "movement_cost": breakdown.get("movement_cost", np.nan),
                "sensing_avg": float(result.sensing_avg),
                "rate_avg": json.dumps(result.rate_avg.tolist()),
                "rate_avg_mean": float(np.mean(result.rate_avg)),
                "queue_penalty": breakdown.get("queue_penalty", np.nan),
                "tau_sw": float(result.tau_sw),
                "e_sw": float(result.e_sw),
                "move_distance_sum": float(switching["total_distance"]),
                "port_changed": float(switching["moved_fa_count"] > 0),
                "selected_duration": int(result.duration),
                "port_indices": json.dumps(action.port_indices.tolist()),
            }
        )
    if hasattr(scheduler, "stochastic"):
        scheduler.stochastic = old_stochastic

    stay_row = rows[0]
    stay_reward = float(stay_row["reward"])
    stay_isac = float(stay_row["isac_utility"])
    for row in rows:
        row["delta_reward_vs_stay"] = float(row["reward"]) - stay_reward
        row["delta_isac_utility_vs_stay"] = float(row["isac_utility"]) - stay_isac

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "action_source",
                "reward",
                "isac_utility",
                "movement_cost",
                "sensing_avg",
                "rate_avg",
                "rate_avg_mean",
                "queue_penalty",
                "tau_sw",
                "e_sw",
                "move_distance_sum",
                "port_changed",
                "delta_reward_vs_stay",
                "delta_isac_utility_vs_stay",
                "selected_duration",
                "port_indices",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return output_csv


def select_top_action(
    top_policy: DiscreteTopPortManager,
    env: ProtocolEnv,
    config: SystemConfig,
    args: argparse.Namespace,
    scheduler: NeuralScheduler,
    rng: np.random.Generator,
    features: np.ndarray,
    scenario: dict[str, Any],
    *,
    global_step: int = 0,
) -> tuple[TopAction, str, dict[str, Any]]:
    output = top_policy(features)
    p_move_explore = top_move_explore_probability_for_step(config, global_step)
    candidates: list[tuple[str, TopAction]] = [
        ("greedy", top_policy.greedy_action(output)),
        ("stay", TopAction(env.previous_indices.copy(), config.duration_max)),
    ]
    for idx in range(max(args.top_candidates, 1)):
        candidates.append((f"sample_{idx}", top_policy.sample_action(output, rng)))
    force_move = bool(rng.random() < p_move_explore)
    forced_kind = ""
    if force_move:
        forced_action, forced_kind = sample_nonstay_top_action(
            top_policy,
            output,
            env.previous_indices,
            config,
            rng,
            max_attempts=getattr(args, "top_nonstay_resample_attempts", 8),
            max_mutated_fas=getattr(args, "top_local_max_mutated_fas", 2),
            max_step=getattr(args, "top_local_max_step", 2),
        )
        candidates.append((forced_kind, forced_action))
    for idx in range(max(getattr(args, "top_random_nonstay_candidates", 0), 0)):
        candidates.append(
            (
                f"random_nonstay_{idx}",
                TopAction(
                    random_nonstay_port_indices(
                        env.previous_indices,
                        config,
                        rng,
                        max_attempts=getattr(args, "top_nonstay_resample_attempts", 8),
                        max_mutated_fas=getattr(args, "top_local_max_mutated_fas", 2),
                        max_step=getattr(args, "top_local_max_step", 2),
                    ),
                    duration=int(rng.choice(config.top_duration_choices)),
                ),
            )
        )
    for idx in range(max(getattr(args, "top_local_candidates", 0), 0)):
        candidates.append(
            (
                f"local_{idx}",
                TopAction(
                    mutate_port_action(
                        env.previous_indices,
                        config,
                        rng,
                        max_mutated_fas=getattr(args, "top_local_max_mutated_fas", 2),
                        max_step=getattr(args, "top_local_max_step", 2),
                    ),
                    duration=int(rng.choice(config.top_duration_choices)),
                ),
            )
        )
    evaluated: list[dict[str, Any]] = []
    old_stochastic = getattr(scheduler, "stochastic", False)
    if hasattr(scheduler, "stochastic"):
        scheduler.stochastic = False
    for kind, candidate in candidates:
        eval_env = make_env(config, args, scheduler, scenario)
        copy_env_state(env, eval_env)
        reward = float(eval_env.step_top(candidate).reward)
        evaluated.append(
            {
                "kind": kind,
                "action": candidate,
                "reward": reward,
                "changed": port_indices_changed(
                    env.previous_indices, candidate.port_indices
                ),
            }
        )
    if hasattr(scheduler, "stochastic"):
        scheduler.stochastic = old_stochastic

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
        "forced_move": float(force_move),
    }
    return selected["action"], selected["kind"], diagnostics


def top_move_explore_probability_for_step(
    config: SystemConfig, global_step: int
) -> float:
    if global_step < config.top_explore_warmup_steps:
        return float(config.top_explore_move_prob_initial)
    decay_step = max(int(global_step) - config.top_explore_warmup_steps + 1, 0)
    return _decayed_floor(
        config.top_explore_move_prob_initial,
        config.top_explore_move_prob_final,
        config.top_explore_decay,
        decay_step,
    )


def top_entropy_weight_for_step(config: SystemConfig, global_step: int) -> float:
    return _decayed_floor(
        config.top_entropy_weight_initial,
        config.top_entropy_weight_final,
        config.top_entropy_decay,
        max(int(global_step), 0),
    )


def _decayed_floor(initial: float, final: float, decay: float, step: int) -> float:
    decayed = float(initial) * (float(decay) ** max(int(step), 0))
    if initial >= final:
        return float(max(final, decayed))
    return float(min(final, decayed))


def sample_nonstay_top_action(
    top_policy: DiscreteTopPortManager,
    output,
    previous_indices: np.ndarray,
    config: SystemConfig,
    rng: np.random.Generator,
    *,
    max_attempts: int = 8,
    max_mutated_fas: int = 2,
    max_step: int = 2,
) -> tuple[TopAction, str]:
    for _ in range(max(max_attempts, 0)):
        action = top_policy.sample_action(output, rng)
        if port_indices_changed(previous_indices, action.port_indices):
            return action, "random_nonstay"
    return (
        TopAction(
            mutate_port_action(
                previous_indices,
                config,
                rng,
                max_mutated_fas=max_mutated_fas,
                max_step=max_step,
            ),
            duration=int(rng.choice(config.top_duration_choices)),
        ),
        "local_mutation",
    )


def random_nonstay_port_indices(
    previous_indices: np.ndarray,
    config: SystemConfig,
    rng: np.random.Generator,
    *,
    max_attempts: int = 8,
    max_mutated_fas: int = 2,
    max_step: int = 2,
) -> np.ndarray:
    for _ in range(max(max_attempts, 0)):
        indices = random_port_indices(config, rng)
        if port_indices_changed(previous_indices, indices):
            return indices
    return mutate_port_action(
        previous_indices,
        config,
        rng,
        max_mutated_fas=max_mutated_fas,
        max_step=max_step,
    )


def mutate_port_action(
    previous_action_or_indices: TopAction | np.ndarray,
    config: SystemConfig,
    rng: np.random.Generator,
    max_mutated_fas: int = 2,
    max_step: int = 2,
) -> np.ndarray:
    if isinstance(previous_action_or_indices, TopAction):
        base = previous_action_or_indices.port_indices
    else:
        base = previous_action_or_indices
    mutated = np.asarray(base, dtype=int).copy()
    if mutated.shape != (config.num_fa, config.num_active_ports_per_fa):
        raise ValueError(
            "previous port indices must have shape "
            f"({config.num_fa}, {config.num_active_ports_per_fa})"
        )
    if config.num_candidate_ports <= 1:
        return mutated

    fas_to_mutate = min(max(int(max_mutated_fas), 1), config.num_fa)
    fa_choices = rng.choice(config.num_fa, size=fas_to_mutate, replace=False)
    step_limit = max(int(max_step), 1)
    for fa_idx in np.atleast_1d(fa_choices):
        active_choices = rng.permutation(config.num_active_ports_per_fa)
        for active_idx in active_choices:
            current = int(mutated[fa_idx, active_idx])
            used_other = {int(value) for value in mutated[fa_idx]}
            used_other.discard(current)
            steps = np.arange(-step_limit, step_limit + 1, dtype=int)
            steps = steps[steps != 0]
            rng.shuffle(steps)
            replacement: int | None = None
            for step_value in steps:
                candidate = int(np.clip(current + int(step_value), 0, config.num_candidate_ports - 1))
                if candidate != current and candidate not in used_other:
                    replacement = candidate
                    break
            if replacement is None:
                available = [
                    port
                    for port in range(config.num_candidate_ports)
                    if port != current and port not in used_other
                ]
                if available:
                    replacement = int(rng.choice(available))
            if replacement is not None:
                mutated[fa_idx, active_idx] = replacement
                break

    if port_indices_changed(base, mutated):
        return mutated
    for fa_idx in range(config.num_fa):
        for active_idx in range(config.num_active_ports_per_fa):
            current = int(mutated[fa_idx, active_idx])
            used_other = {int(value) for value in mutated[fa_idx]}
            used_other.discard(current)
            for candidate in range(config.num_candidate_ports):
                if candidate != current and candidate not in used_other:
                    mutated[fa_idx, active_idx] = candidate
                    return mutated
    return mutated


def _local_port_mutation(
    current_indices: np.ndarray,
    config: SystemConfig,
    rng: np.random.Generator,
    mutation_fraction: float,
) -> np.ndarray:
    row_count = config.num_fa * config.num_active_ports_per_fa
    mutation_count = max(1, int(round(row_count * max(float(mutation_fraction), 0.0))))
    max_mutated_fas = max(
        1,
        int(np.ceil(mutation_count / max(config.num_active_ports_per_fa, 1))),
    )
    return mutate_port_action(
        current_indices,
        config,
        rng,
        max_mutated_fas=max_mutated_fas,
        max_step=1,
    )


def port_indices_changed(previous_indices: np.ndarray, port_indices: np.ndarray) -> bool:
    return not np.array_equal(
        np.asarray(previous_indices, dtype=int), np.asarray(port_indices, dtype=int)
    )


def copy_env_state(source: ProtocolEnv, target: ProtocolEnv) -> None:
    target.restore_full_snapshot(source.get_full_snapshot())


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
        sensing_history = record["sensing_schedule_count_history"]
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
                    duration=int(rng.choice(config.top_duration_choices)),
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
