from __future__ import annotations

import argparse
import copy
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
from policies.continuous_top_policy import (
    ContinuousPlacementLayer1Policy,
    ContinuousValueCritic,
)
from policies.csi_aware_scheduler import jain_fairness
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from solvers.hbf_communication_preservation import (
    CANONICAL_HBF_MODES,
    resolve_hbf_algorithm_provenance,
)
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    CONTINUOUS_INITIAL_PLACEMENT_MODES,
    SCENARIO9_MODE,
    SCENARIO9_SEED,
    ContinuousCheckpointPaths,
    OnPolicyRolloutBuffer,
    build_state_combinations,
    load_continuous_checkpoint,
    load_continuous_stage1_config,
    make_scenario9_offset_env,
    save_continuous_checkpoint,
    state_combinations_hash,
    trajectory_offsets_hash,
    update_actor_critic,
    validate_disjoint_offsets,
)
from train.stage1_common import (
    config_hash,
    heuristic_layer2_checksum,
    rollout_scientific_audit,
    write_run_config_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuous full-placement Layer-1 Scenario-9 A2C runner"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONTINUOUS_CONFIG)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--mode", default=SCENARIO9_MODE, choices=[SCENARIO9_MODE])
    parser.add_argument("--scenario-seed", type=int, default=SCENARIO9_SEED)
    parser.add_argument(
        "--train-offsets",
        default="0,4,8,12",
        help="Comma-separated Scenario-9 warm-up offsets in slow steps",
    )
    parser.add_argument("--validation-offsets", default="2,6,10,14")
    parser.add_argument(
        "--train-initial-placement-modes",
        default="compact_left,compact_center,full_aperture_uniform",
    )
    parser.add_argument(
        "--validation-initial-placement-modes",
        default="compact_left,compact_center,full_aperture_uniform",
    )
    parser.add_argument("--initial-placement-mode", default=None)
    parser.add_argument("--stale-warmup-steps", type=int, default=0)
    parser.add_argument(
        "--trajectory-offset",
        type=int,
        default=None,
        help="Compatibility alias selecting one training warm-up offset",
    )
    parser.add_argument("--trajectory-warmup-duration", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20202)
    parser.add_argument("--hbf-mode", choices=CANONICAL_HBF_MODES, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--slow-steps-per-episode", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--critic-learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--gamma-fast", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--entropy-coef", type=float, default=1.0e-3)
    parser.add_argument("--beta-position", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--position-std", type=float, default=0.20)
    parser.add_argument("--position-radius-wavelengths", type=float, default=1.0)
    parser.add_argument("--position-log-std-min", type=float, default=-4.0)
    parser.add_argument("--position-log-std-max", type=float, default=0.5)
    parser.add_argument("--resume-actor", type=Path, default=None)
    parser.add_argument("--resume-critic", type=Path, default=None)
    parser.add_argument("--resume-metadata", type=Path, default=None)
    parser.add_argument("--resume-model", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--smoke-steps",
        type=int,
        default=0,
        help=(
            "Run a true matched stay/move comparison plus sequential continuity "
            "steps without policy updates"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.scenario_seed != SCENARIO9_SEED:
        raise ValueError("Scenario-9 base seed must remain exactly 20202")
    if args.resume_model is not None:
        raise ValueError(
            "--resume-model belongs to continuous v1 and is incompatible with the "
            "v4 actor-critic trainer; provide --resume-actor, --resume-critic, and "
            "--resume-metadata from one v4 checkpoint"
        )
    resume_values = (args.resume_actor, args.resume_critic, args.resume_metadata)
    if any(value is not None for value in resume_values) and not all(
        value is not None for value in resume_values
    ):
        raise ValueError(
            "resume requires --resume-actor, --resume-critic, and --resume-metadata"
        )
    train_offsets = _parse_offsets(args.train_offsets)
    validation_offsets = _parse_offsets(args.validation_offsets)
    train_placement_modes = _parse_placement_modes(
        args.train_initial_placement_modes
    )
    validation_placement_modes = _parse_placement_modes(
        args.validation_initial_placement_modes
    )
    if args.initial_placement_mode is not None:
        train_placement_modes = (str(args.initial_placement_mode),)
    if args.trajectory_offset is not None:
        train_offsets = (int(args.trajectory_offset),)
    train_offsets, validation_offsets = validate_disjoint_offsets(
        train_offsets, validation_offsets
    )
    train_state_combinations = build_state_combinations(
        train_offsets, train_placement_modes
    )
    validation_state_combinations = build_state_combinations(
        validation_offsets, validation_placement_modes
    )
    if int(args.episodes) <= 0 or int(args.slow_steps_per_episode) <= 0:
        raise ValueError("episodes and slow-steps-per-episode must be positive")
    if int(args.rollout_steps) <= 0 or int(args.checkpoint_every) <= 0:
        raise ValueError("rollout-steps and checkpoint-every must be positive")
    if not 0.0 <= float(args.gamma_fast) <= 1.0:
        raise ValueError("gamma-fast must be in [0, 1]")
    if not 0.0 <= float(args.gae_lambda) <= 1.0:
        raise ValueError("gae-lambda must be in [0, 1]")
    if not np.isfinite(float(args.beta_position)) or args.beta_position < 0.0:
        raise ValueError("beta-position must be finite and nonnegative")

    run_dir = _resolve_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=args.run_dir is not None)
    config = load_continuous_stage1_config(args.config, seed=SCENARIO9_SEED)
    write_run_config_artifacts(run_dir, args.config, config)
    initial_combination = train_state_combinations[0]
    env_offset = int(initial_combination["trajectory_offset_slow_steps"])
    env_placement_mode = str(initial_combination["initial_placement_mode"])
    env = make_scenario9_offset_env(
        config,
        env_offset,
        hbf_mode=args.hbf_mode,
        trajectory_warmup_duration=args.trajectory_warmup_duration,
        initial_placement_mode=env_placement_mode,
        stale_warmup_steps=args.stale_warmup_steps,
    )
    encoder = PermutationAwareTopStateEncoder(config)
    initial_encoded = encoder.encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config,
        initial_encoded.features.size,
        initial_encoded.fa_embeddings.shape[1],
        position_std=args.position_std,
        position_radius_wavelengths=args.position_radius_wavelengths,
        position_log_std_min=args.position_log_std_min,
        position_log_std_max=args.position_log_std_max,
        beta_position=args.beta_position,
        random_seed=args.seed,
    )
    critic = ContinuousValueCritic(
        initial_encoded.features.size,
        initial_encoded.fa_embeddings.shape[1],
        num_fa=config.num_fa,
        random_seed=args.seed + 1,
    )
    policy_rng = np.random.default_rng(args.seed)
    rollout_buffer = OnPolicyRolloutBuffer()
    episode_index = 0
    slow_step_index = 0
    global_step = 0
    records = _read_jsonl(run_dir / "training_transitions.jsonl")
    if args.resume_actor is not None:
        _, restored = load_continuous_checkpoint(
            args.resume_actor,
            args.resume_critic,
            args.resume_metadata,
            policy,
            critic,
            config,
            policy_rng,
            env,
            rollout_buffer,
        )
        saved_train = tuple(int(x) for x in restored["train_offsets"])
        saved_validation = tuple(int(x) for x in restored["validation_offsets"])
        if saved_train != train_offsets or saved_validation != validation_offsets:
            raise ValueError("resume trajectory offset lists do not match this run")
        if tuple(restored["train_state_combinations"]) != train_state_combinations:
            raise ValueError("resume training-state combinations do not match")
        if (
            tuple(restored["validation_state_combinations"])
            != validation_state_combinations
        ):
            raise ValueError("resume validation-state combinations do not match")
        if int(restored["trajectory_warmup_duration"]) != int(
            args.trajectory_warmup_duration
        ):
            raise ValueError("resume trajectory warm-up duration mismatch")
        episode_index = int(restored["next_episode_index"])
        slow_step_index = int(restored["next_slow_step_index"])
        global_step = int(restored["next_global_step"])
        env_offset = int(restored["trajectory_offset"])
        env_placement_mode = str(restored["initial_placement_mode"])
        if int(restored["stale_warmup_steps"]) != int(args.stale_warmup_steps):
            raise ValueError("resume stale warm-up step count mismatch")
        if restored.get("trainer_state") != _trainer_state(args):
            raise ValueError("resume trainer state does not match current arguments")
        if bool(restored["run_complete"]):
            raise ValueError("checkpoint already marks the requested run complete")
        records = [
            row
            for row in records
            if int(row.get("global_step", -1)) < global_step
        ]
        _write_jsonl(run_dir / "training_transitions.jsonl", records)

    layer2_identity = heuristic_layer2_checksum(env.scheduler, config)
    smoke_steps = max(int(args.smoke_steps), 0)
    last_checkpoint: ContinuousCheckpointPaths | None = None
    if smoke_steps:
        if args.resume_actor is not None:
            raise ValueError("smoke mode does not resume training checkpoints")
        if smoke_steps < 2:
            raise ValueError("smoke-steps must be at least 2")
        smoke_records, authoritative_steps = run_matched_smoke(
            env,
            encoder,
            policy,
            layer2_identity,
            sequential_steps=smoke_steps - 1,
        )
        for row in smoke_records:
            records.append(row)
            _append_jsonl(run_dir / "training_transitions.jsonl", row)
        global_step = authoritative_steps
        last_checkpoint = save_continuous_checkpoint(
            run_dir / "checkpoints",
            policy,
            critic,
            config,
            args.config,
            policy_rng,
            env,
            rollout_buffer,
            completed_global_step=global_step - 1,
            next_global_step=global_step,
            current_episode_index=0,
            next_episode_index=0,
            current_slow_step_index=authoritative_steps - 1,
            next_slow_step_index=authoritative_steps,
            episode_complete=False,
            run_complete=True,
            trajectory_offset=env_offset,
            trajectory_warmup_duration=args.trajectory_warmup_duration,
            initial_placement_mode=env_placement_mode,
            stale_warmup_steps=args.stale_warmup_steps,
            train_offsets=train_offsets,
            validation_offsets=validation_offsets,
            train_state_combinations=train_state_combinations,
            validation_state_combinations=validation_state_combinations,
            trainer_state=_trainer_state(args),
        )
    else:
        last_checkpoint = _run_training(
            args,
            run_dir,
            config,
            env,
            env_offset,
            env_placement_mode,
            encoder,
            policy,
            critic,
            policy_rng,
            rollout_buffer,
            train_offsets,
            validation_offsets,
            train_state_combinations,
            validation_state_combinations,
            layer2_identity,
            records,
            episode_index,
            slow_step_index,
            global_step,
        )

    _write_csv(run_dir / "training_log.csv", records)
    smoke_rows = [row for row in records if row.get("smoke_phase")]
    matched_move_rows = [
        row for row in smoke_rows if row.get("smoke_phase") == "matched_move"
    ]
    summary = {
        "mode": args.mode,
        "scenario_seed": args.scenario_seed,
        "scenario_seed_fixed_across_episodes": True,
        "trajectory_offset_semantics": "deterministic_exact_stay_warmup_slow_steps",
        "trajectory_warmup_duration": args.trajectory_warmup_duration,
        "train_offsets": list(train_offsets),
        "validation_offsets": list(validation_offsets),
        "train_offsets_hash": trajectory_offsets_hash(train_offsets),
        "validation_offsets_hash": trajectory_offsets_hash(validation_offsets),
        "train_state_combinations": list(train_state_combinations),
        "validation_state_combinations": list(validation_state_combinations),
        "train_state_combinations_hash": state_combinations_hash(
            train_state_combinations
        ),
        "validation_state_combinations_hash": state_combinations_hash(
            validation_state_combinations
        ),
        "stale_warmup_steps": args.stale_warmup_steps,
        "config_hash": config_hash(config),
        "policy_output_shape": [1, config.num_fa, config.num_active_ports_per_fa],
        "actor_critic": True,
        "policy_distributions": policy.action_schema(),
        "final_position_std_values": policy.position_std_values().tolist(),
        "critic_observation_schema": critic.observation_schema(),
        "gamma_fast": args.gamma_fast,
        "lambda_gae": args.gae_lambda,
        "beta_position": args.beta_position,
        "smdp_discount": "gamma_fast ** selected_duration",
        "advantage_estimator": "duration_aware_GAE",
        "steps_logged": len(records),
        "smoke_only": bool(smoke_steps),
        "scientifically_valid": bool(
            records and all(bool(row["scientifically_valid"]) for row in records)
        ),
        "layer2_frozen": heuristic_layer2_checksum(env.scheduler, config)
        == layer2_identity,
        "layer2_scheduler_class": type(env.scheduler).__name__,
        "scheduler_config_hash": getattr(
            env.scheduler, "scheduler_config_hash", None
        ),
        "qos_config_hash": env.qos_config.checksum(),
        "qos_config": env.qos_config.to_dict(),
        "matched_comparison_valid": bool(
            matched_move_rows
            and all(bool(row["matched_predecision_state_identical"]) for row in matched_move_rows)
        ),
        "matched_delta_reward": (
            float(matched_move_rows[-1]["matched_delta_reward"])
            if matched_move_rows
            else None
        ),
        "checkpoint_actor": str(last_checkpoint.actor),
        "checkpoint_critic": str(last_checkpoint.critic),
        "checkpoint_metadata": str(last_checkpoint.metadata),
        "checkpoint_state": str(last_checkpoint.state),
        "records": smoke_rows if smoke_steps else [],
    }
    _atomic_write_json(run_dir / "smoke_summary.json", summary)
    _atomic_write_json(run_dir / "run_summary.json", summary)
    print(json.dumps(_jsonable(summary), indent=2, sort_keys=True), flush=True)


def _run_training(
    args: argparse.Namespace,
    run_dir: Path,
    config,
    env,
    env_offset: int,
    env_placement_mode: str,
    encoder: PermutationAwareTopStateEncoder,
    policy: ContinuousPlacementLayer1Policy,
    critic: ContinuousValueCritic,
    policy_rng: np.random.Generator,
    rollout_buffer: OnPolicyRolloutBuffer,
    train_offsets: tuple[int, ...],
    validation_offsets: tuple[int, ...],
    train_state_combinations: tuple[dict[str, Any], ...],
    validation_state_combinations: tuple[dict[str, Any], ...],
    layer2_identity: str,
    records: list[dict[str, Any]],
    episode_index: int,
    slow_step_index: int,
    global_step: int,
) -> ContinuousCheckpointPaths:
    last_checkpoint: ContinuousCheckpointPaths | None = None
    for episode in range(episode_index, int(args.episodes)):
        expected_combination = train_state_combinations[
            episode % len(train_state_combinations)
        ]
        expected_offset = int(
            expected_combination["trajectory_offset_slow_steps"]
        )
        expected_mode = str(expected_combination["initial_placement_mode"])
        if episode != episode_index or (
            slow_step_index == 0
            and (
                env_offset != expected_offset
                or env_placement_mode != expected_mode
            )
        ):
            env = make_scenario9_offset_env(
                config,
                expected_offset,
                hbf_mode=args.hbf_mode,
                trajectory_warmup_duration=args.trajectory_warmup_duration,
                initial_placement_mode=expected_mode,
                stale_warmup_steps=args.stale_warmup_steps,
            )
            env_offset = expected_offset
            env_placement_mode = expected_mode
        local_start = slow_step_index if episode == episode_index else 0
        for local_step in range(local_start, int(args.slow_steps_per_episode)):
            encoded = encoder.encode(env.get_top_state())
            value_estimate = critic.value(encoded)
            soft_policy_outputs = policy.soft_policy_outputs(encoded)
            sample = policy.sample_action(encoded, policy_rng)
            result = env.step_top(sample.action)
            terminated = False
            truncated = local_step + 1 >= int(args.slow_steps_per_episode)
            next_encoded = encoder.encode(env.get_top_state())
            next_value_estimate = critic.value(next_encoded)
            transition = {
                "features": encoded.features.copy(),
                "fa_embeddings": encoded.fa_embeddings.copy(),
                "raw_position_latent": sample.raw_position_latent.copy(),
                "current_feasible_positions_normalized": (
                    encoded.current_feasible_positions_normalized.copy()
                ),
                "executed_target_normalized": (
                    sample.action.target_positions_normalized.copy()
                ),
                "stay_action": int(sample.stay_index),
                "duration_action": int(sample.action.duration),
                "duration_index": int(sample.duration_index),
                "action_log_probability": float(sample.log_probability),
                "policy_entropy": float(sample.entropy),
                "reward": float(result.reward),
                "value_estimate": float(value_estimate),
                "next_value_estimate": float(next_value_estimate),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "selected_duration": int(sample.action.duration),
                "episode_index": int(episode),
                "global_step": int(global_step),
            }
            rollout_buffer.append(transition)
            update_diagnostics = None
            if len(rollout_buffer) >= int(args.rollout_steps) or truncated:
                update_diagnostics = update_actor_critic(
                    policy,
                    critic,
                    rollout_buffer,
                    gamma_fast=args.gamma_fast,
                    actor_learning_rate=args.learning_rate,
                    critic_learning_rate=args.critic_learning_rate,
                    entropy_coef=args.entropy_coef,
                    grad_clip=args.grad_clip,
                    lambda_gae=args.gae_lambda,
                    beta_position=args.beta_position,
                )
            row = result_row(
                env,
                result,
                episode,
                local_step,
                global_step,
                sample.action,
                layer2_identity,
            )
            row.update(
                {
                    "training_update": update_diagnostics is not None,
                    "action_log_probability": float(sample.log_probability),
                    "policy_entropy": float(sample.entropy),
                    "value_estimate": float(value_estimate),
                    "next_value_estimate": float(next_value_estimate),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "smdp_discount": float(
                        args.gamma_fast ** int(sample.action.duration)
                    ),
                    "rollout_size_after_step": len(rollout_buffer),
                    "rollout_total_consumed": rollout_buffer.total_consumed,
                    "initial_placement_mode": env_placement_mode,
                    "trajectory_offset": env_offset,
                    "position_std_values": policy.position_std_values().tolist(),
                    "position_radius_wavelengths": (
                        policy.position_radius_wavelengths
                    ),
                    "position_radius_meters": (
                        policy.position_radius_wavelengths * config.wavelength
                    ),
                    **soft_policy_outputs,
                }
            )
            if update_diagnostics is not None:
                row.update(_update_diagnostics_row(update_diagnostics))
            records.append(row)
            _append_jsonl(run_dir / "training_transitions.jsonl", row)

            completed_global_step = global_step
            global_step += 1
            episode_complete = truncated
            run_complete = truncated and episode + 1 >= int(args.episodes)
            next_episode = episode + 1 if truncated else episode
            next_slow_step = 0 if truncated else local_step + 1
            if truncated and not run_complete:
                next_combination = train_state_combinations[
                    next_episode % len(train_state_combinations)
                ]
                env_offset = int(
                    next_combination["trajectory_offset_slow_steps"]
                )
                env_placement_mode = str(
                    next_combination["initial_placement_mode"]
                )
                env = make_scenario9_offset_env(
                    config,
                    env_offset,
                    hbf_mode=args.hbf_mode,
                    trajectory_warmup_duration=args.trajectory_warmup_duration,
                    initial_placement_mode=env_placement_mode,
                    stale_warmup_steps=args.stale_warmup_steps,
                )
            if global_step % int(args.checkpoint_every) == 0 or run_complete:
                last_checkpoint = save_continuous_checkpoint(
                    run_dir / "checkpoints",
                    policy,
                    critic,
                    config,
                    args.config,
                    policy_rng,
                    env,
                    rollout_buffer,
                    completed_global_step=completed_global_step,
                    next_global_step=global_step,
                    current_episode_index=episode,
                    next_episode_index=next_episode,
                    current_slow_step_index=local_step,
                    next_slow_step_index=next_slow_step,
                    episode_complete=episode_complete,
                    run_complete=run_complete,
                    trajectory_offset=env_offset,
                    trajectory_warmup_duration=args.trajectory_warmup_duration,
                    initial_placement_mode=env_placement_mode,
                    stale_warmup_steps=args.stale_warmup_steps,
                    train_offsets=train_offsets,
                    validation_offsets=validation_offsets,
                    train_state_combinations=train_state_combinations,
                    validation_state_combinations=validation_state_combinations,
                    trainer_state=_trainer_state(args),
                )
        slow_step_index = 0
    if last_checkpoint is None:
        raise RuntimeError("training produced no checkpoint")
    return last_checkpoint


def run_matched_smoke(
    env,
    encoder: PermutationAwareTopStateEncoder,
    policy: ContinuousPlacementLayer1Policy,
    layer2_identity: str,
    *,
    sequential_steps: int = 1,
) -> tuple[list[dict[str, Any]], int]:
    config = env.config
    fa_phase = 0.035 * np.sin(np.arange(config.num_fa, dtype=float)[:, None] * 0.17)
    slot_phase = 0.015 * np.cos(
        np.arange(config.num_active_ports_per_fa, dtype=float)[None, :] * 0.73
    )
    normalized = np.clip(
        np.linspace(0.08, 0.92, config.num_active_ports_per_fa)[None, :]
        + fa_phase
        + slot_phase,
        0.0,
        1.0,
    )
    duration = min(config.top_duration_choices)
    stay_action = ContinuousPlacementTopAction(
        True,
        np.zeros((config.num_fa, config.num_active_ports_per_fa), dtype=float),
        duration,
    )
    move_action = ContinuousPlacementTopAction(False, normalized, duration)
    snapshot = env.get_full_snapshot()
    snapshot_hash = _snapshot_hash(snapshot)
    traffic_hash = _value_hash(snapshot["traffic_rng_state"])
    scene_hash = _value_hash(snapshot["scene_rng_state"])

    stay_result = env.step_top(stay_action)
    stay_row = result_row(env, stay_result, 0, 0, -1, stay_action, layer2_identity)
    stay_row.update(
        {
            "training_update": False,
            "smoke_phase": "matched_stay_counterfactual",
            "matched_snapshot_hash": snapshot_hash,
            "arrival_rng_start_hash": traffic_hash,
            "scene_rng_start_hash": scene_hash,
        }
    )
    env.restore_full_snapshot(snapshot)
    restored_hash = _snapshot_hash(env.get_full_snapshot())
    move_result = env.step_top(move_action)
    move_row = result_row(env, move_result, 0, 0, 0, move_action, layer2_identity)
    move_row.update(
        {
            "training_update": False,
            "smoke_phase": "matched_move",
            "matched_snapshot_hash": snapshot_hash,
            "matched_restore_hash": restored_hash,
            "matched_predecision_state_identical": restored_hash == snapshot_hash,
            "arrival_rng_start_hash": traffic_hash,
            "scene_rng_start_hash": scene_hash,
            "matched_stay_reward": float(stay_result.reward),
            "matched_move_reward": float(move_result.reward),
            "matched_delta_reward": float(move_result.reward - stay_result.reward),
            "matched_stay_reward_decomposition": stay_row[
                "raw_reward_breakdown"
            ],
            "matched_move_reward_decomposition": dict(
                move_result.reward_breakdown or {}
            ),
        }
    )
    rows = [stay_row, move_row]
    for index in range(max(int(sequential_steps), 1)):
        before_positions = env.current_positions_meters.copy()
        before_queue = env.queue_lengths.copy()
        before_users = env.user_positions.copy()
        result = env.step_top(stay_action)
        row = result_row(
            env,
            result,
            0,
            index + 1,
            index + 1,
            stay_action,
            layer2_identity,
        )
        row.update(
            {
                "training_update": False,
                "smoke_phase": "sequential_continuity",
                "position_carried_from_previous_step": bool(
                    np.array_equal(before_positions, env.current_positions_meters)
                ),
                "queue_state_continuous": bool(
                    np.any(before_queue != env.queue_lengths)
                    or np.any(env.last_queue_arrivals > 0.0)
                ),
                "user_mobility_continuous": bool(
                    np.any(before_users != env.user_positions)
                ),
            }
        )
        rows.append(row)
    return rows, 1 + max(int(sequential_steps), 1)


def result_row(
    env,
    result,
    episode_index: int,
    slow_step_index: int,
    global_step: int,
    action: ContinuousPlacementTopAction,
    layer2_identity: str,
) -> dict[str, Any]:
    audit = rollout_scientific_audit(env)
    switching = env.last_switching
    fast_records = env.last_fast_records
    displacement = np.asarray(switching["displacement_meters"], dtype=float).reshape(-1)
    quantiles = np.quantile(displacement, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
    reward = canonical_reward_breakdown(env, result)
    scheduler_metrics = scheduler_result_metrics(env)
    initialization = dict(
        getattr(env, "continuous_initialization_metadata", {}) or {}
    )
    return {
        "episode_index": int(episode_index),
        "slow_step_index": int(slow_step_index),
        "global_step": int(global_step),
        "initial_placement_mode": str(
            initialization.get("source_placement_mode", "unknown")
        ),
        "trajectory_offset": int(
            initialization.get("trajectory_offset_warmup_steps", 0)
        ),
        "stay": bool(action.stay),
        "duration": int(action.duration),
        "target_position_min_m": float(np.min(env.current_positions_meters)),
        "target_position_max_m": float(np.max(env.current_positions_meters)),
        "target_position_mean_m": float(np.mean(env.current_positions_meters)),
        "moved_fa_count": int(switching["moved_fa_count"]),
        "moved_element_count": int(switching["moved_active_port_count"]),
        "moved_fa_fraction": float(switching["moved_fa_fraction"]),
        "moved_element_fraction": float(switching["moved_active_port_fraction"]),
        "maximum_displacement_m": float(switching["max_distance"]),
        "mean_displacement_m": float(np.mean(displacement)),
        "displacement_q0_m": float(quantiles[0]),
        "displacement_q25_m": float(quantiles[1]),
        "displacement_q50_m": float(quantiles[2]),
        "displacement_q75_m": float(quantiles[3]),
        "displacement_q90_m": float(quantiles[4]),
        "displacement_q100_m": float(quantiles[5]),
        "fd_status": [str(record["fd_status"]) for record in fast_records],
        "hbf_status": [
            str(record["realized_gap"].hbf_result.status) for record in fast_records
        ],
        "hbf_power_match_error": float(audit["max_hbf_power_match_error"]),
        "communication_rates_bps": result.rate_avg.tolist(),
        "queue_departure_bits": float(np.sum(result.served_bits)),
        "queue_arrival_bits_per_user": result.queue_arrivals.tolist(),
        "queue_departure_bits_per_user": result.served_bits.tolist(),
        "queue_backlog_bits_per_user": result.queue_lengths.tolist(),
        "queue_drop_bits_per_user": result.dropped_bits.tolist(),
        "queue_conservation": bool(audit["queue_conservation_pass"]),
        "scientifically_valid": bool(audit["scientifically_valid"]),
        "scientific_audit": audit,
        "hbf_interval_audit": hbf_interval_audit_rows(
            env,
            result,
            reward,
            episode_index=episode_index,
            slow_step_index=slow_step_index,
            global_step=global_step,
        ),
        "frozen_layer2_identity": heuristic_layer2_checksum(
            env.scheduler, env.config
        )
        == layer2_identity,
        **scheduler_metrics,
        **reward,
    }


def hbf_interval_audit_rows(
    env,
    result,
    reward: dict[str, Any],
    *,
    episode_index: int,
    slow_step_index: int,
    global_step: int,
) -> list[dict[str, Any]]:
    initialization = dict(
        getattr(env, "continuous_initialization_metadata", {}) or {}
    )
    placement_mode = str(
        initialization.get("source_placement_mode", "unknown")
    )
    trajectory_offset = int(
        initialization.get("trajectory_offset_warmup_steps", 0)
    )
    rows: list[dict[str, Any]] = []
    for interval_index, record in enumerate(env.last_fast_records):
        realized_gap = record.get("realized_gap")
        if realized_gap is None or realized_gap.hbf_result is None:
            raise RuntimeError(
                "normalized sensing audit requires realized factorized-HBF intervals"
            )
        hbf_result = realized_gap.hbf_result
        audit = dict(hbf_result.audit or {})
        provenance = resolve_hbf_algorithm_provenance(
            env.hbf_preservation_config,
            system_config=env.config,
            realized_gap_schema_version=realized_gap.realized_gap_schema_version,
        )
        for key, expected in provenance.items():
            if str(audit.get(key, "")) != expected:
                raise RuntimeError(
                    f"actual-HBF audit {key} conflicts with canonical provenance"
                )
        weights = np.asarray(hbf_result.W_hbf, dtype=complex)
        power_by_rb = np.sum(np.abs(weights) ** 2, axis=(1, 2)).real
        total_power = float(np.sum(power_by_rb))
        power_square_sum = float(np.sum(power_by_rb**2))
        maximum_rb_power_fraction = (
            float(np.max(power_by_rb) / total_power)
            if total_power > 0.0
            else float("nan")
        )
        effective_powered_rb_count = (
            float(total_power**2 / power_square_sum)
            if power_square_sum > 0.0
            else 0.0
        )
        fast_reward = float(record["fast_reward"])
        fast_reward_error = float(
            fast_reward
            - float(record["fast_reward_breakdown"]["fast_reward"])
        )
        ledger = record["queue_ledger"]
        identity_payload = {
            "placement_mode": placement_mode,
            "trajectory_offset": trajectory_offset,
            "episode_index": int(episode_index),
            "slow_step_index": int(slow_step_index),
            "global_step": int(global_step),
            "fast_interval_index": int(interval_index),
            "physical_state_hash": record["physical_state_hash"],
        }
        interval_identity = hashlib.sha256(
            json.dumps(
                identity_payload, sort_keys=True, separators=(",", ":")
            ).encode("ascii")
        ).hexdigest()
        fd_audit = dict(record["fd_result"].audit or {})
        reward_authority = audit.get("sensing_reward_authority")
        rows.append(
            {
                **identity_payload,
                "interval_identity": interval_identity,
                "channel_hash": record["channel_hash"],
                "schedule_hash": record["schedule_hash"],
                "placement_hash": record["placement_hash"],
                "M4_effective_hash": provenance[
                    "effective_hbf_algorithm_hash"
                ],
                "hbf_algorithm_hash_schema": provenance[
                    "hbf_algorithm_hash_schema"
                ],
                "sensing_objective_mode": audit.get(
                    "sensing_objective_mode",
                    env.config.sensing_objective_mode,
                ),
                "sensing_objective_schema_version": audit.get(
                    "sensing_objective_schema_version"
                ),
                "realized_gap_schema_version": str(
                    realized_gap.realized_gap_schema_version
                ),
                "m4_stage2_parameterization_requested": audit.get(
                    "m4_stage2_parameterization_requested"
                ),
                "m4_stage2_parameterization_used": audit.get(
                    "m4_stage2_parameterization_used"
                ),
                "gram_basis_hash_by_rb": audit.get("gram_basis_hash_by_rb"),
                "gram_power_metric_hash_by_rb": audit.get(
                    "gram_power_metric_hash_by_rb"
                ),
                "gram_rank": audit.get("gram_rank"),
                "gram_discarded_mode_count_by_rb": audit.get(
                    "gram_discarded_mode_count_by_rb"
                ),
                "solver_status": str(hbf_result.status),
                "selected_stage2_solver": audit.get("selected_stage2_solver"),
                "stage2_candidate_attempt_count": audit.get(
                    "stage2_candidate_attempt_count"
                ),
                "stage2_solver_invocations": audit.get(
                    "stage2_solver_invocations"
                ),
                "stage2_fallback_count": audit.get(
                    "stage2_fallback_count"
                ),
                "stage2_scs_call_count": audit.get(
                    "stage2_scs_call_count"
                ),
                "stage2_retry_count": max(
                    int(audit.get("stage2_retry_count", 0)),
                    max(
                        int(audit.get("stage2_candidate_attempt_count", 1)) - 1,
                        0,
                    ),
                ),
                "stage2_invalid_candidate_count": sum(
                    bool(attempt.get("candidate_checked", False))
                    and not bool(
                        attempt.get("candidate_passed_all_postchecks", False)
                    )
                    for attempt in audit.get("stage2_candidate_attempts", [])
                ),
                "stage2_candidate_attempts": [
                    {
                        "attempt_name": attempt.get("attempt_name"),
                        "solver": attempt.get("solver"),
                        "solver_status": attempt.get("solver_status"),
                        "runtime_s": attempt.get("runtime_s"),
                        "candidate_checked": attempt.get("candidate_checked"),
                        "candidate_passed_all_postchecks": attempt.get(
                            "candidate_passed_all_postchecks"
                        ),
                        "candidate_failure_reason": attempt.get(
                            "candidate_failure_reason"
                        ),
                    }
                    for attempt in audit.get("stage2_candidate_attempts", [])
                ],
                "full_covariance_stage1_status": audit.get(
                    "full_covariance_stage1_status"
                ),
                "full_covariance_stage2_status": audit.get(
                    "full_covariance_stage2_status"
                ),
                "full_covariance_final_status": audit.get(
                    "full_covariance_final_status"
                ),
                "stage1_fallback_used": bool(
                    audit.get("stage1_fallback_used", False)
                ),
                "stage2_fallback_used": bool(
                    audit.get("fallback_used", False)
                ),
                "fallback_used": bool(
                    audit.get("stage1_fallback_used", False)
                    or audit.get("fallback_used", False)
                ),
                "fd_fallback_reason": str(
                    fd_audit.get("fd_fallback_reason", "")
                ),
                "assigned_sensing_rb_count_by_object": audit.get(
                    "assigned_sensing_rb_count_by_object"
                ),
                "required_sensing_object_indices": audit.get(
                    "required_sensing_object_indices"
                ),
                "sensing_required_object_coverage_valid": audit.get(
                    "sensing_required_object_coverage_valid"
                ),
                "sensing_reference_by_object": audit.get(
                    "sensing_reference_by_object"
                ),
                "sensing_reference_valid": audit.get(
                    "sensing_reference_valid"
                ),
                "sensing_reference_reuse_match": audit.get(
                    "sensing_reference_reuse_match"
                ),
                "sensing_illumination_hbf_by_object": audit.get(
                    "sensing_illumination_hbf_by_object"
                ),
                "sensing_normalized_hbf_by_object": audit.get(
                    "sensing_normalized_hbf_by_object"
                ),
                "sensing_normalized_hbf_min": audit.get(
                    "sensing_normalized_hbf_min"
                ),
                "sensing_normalized_hbf_mean": audit.get(
                    "sensing_normalized_hbf_mean"
                ),
                "sensing_utility_hbf": audit.get("sensing_utility_hbf"),
                "q_abs_hbf_by_object": audit.get("q_abs_hbf_by_object"),
                "q_abs_capped_hbf_by_object": audit.get(
                    "q_abs_capped_hbf_by_object"
                ),
                "q_abs_hbf_min": audit.get("q_abs_hbf_min"),
                "q_abs_capped_hbf_mean": audit.get(
                    "q_abs_capped_hbf_mean"
                ),
                "q_abs_secondary_cap": audit.get("q_abs_secondary_cap"),
                "relative_fairness_target": audit.get(
                    "relative_fairness_target"
                ),
                "q_rel_by_object": audit.get("q_rel_by_object"),
                "q_rel_mean": audit.get("q_rel_mean"),
                "relative_fairness_required_by_object": audit.get(
                    "relative_fairness_required_by_object"
                ),
                "relative_fairness_margin_by_object": audit.get(
                    "relative_fairness_margin_by_object"
                ),
                "minimum_relative_fairness_margin": audit.get(
                    "minimum_relative_fairness_margin"
                ),
                "first_failed_relative_fairness_object": audit.get(
                    "first_failed_relative_fairness_object"
                ),
                "relative_fairness_satisfied": audit.get(
                    "relative_fairness_satisfied"
                ),
                "fairness_deficit": audit.get("fairness_deficit"),
                "lambda_fair": audit.get("lambda_fair"),
                "fairness_penalty": audit.get("fairness_penalty"),
                "base_sensing_utility_before_fairness_penalty": audit.get(
                    "base_sensing_utility_before_fairness_penalty"
                ),
                "penalized_sensing_utility_after_fairness_penalty": audit.get(
                    "penalized_sensing_utility_after_fairness_penalty"
                ),
                "relative_fairness_is_fatal": audit.get(
                    "relative_fairness_is_fatal"
                ),
                "hard_postchecks_all_passed": audit.get(
                    "hard_postchecks_all_passed"
                ),
                "actual_hbf_reward_authority_confirmed": audit.get(
                    "actual_hbf_reward_authority_confirmed"
                ),
                "worst_sensing_object_hbf": audit.get(
                    "worst_sensing_object_hbf"
                ),
                "historical_sum_only_sensing_illumination_hbf": audit.get(
                    "sensing_weighted_sum_hbf_baseline"
                ),
                "sensing_reward_authority": reward_authority,
                "actual_hbf_metric_available": bool(
                    audit.get("actual_hbf_metric_available", False)
                ),
                "hbf_reward_authority_confirmed": bool(
                    reward_authority == "realized_factorized_hbf"
                    and record["fast_metric"].backend == "HBF"
                    and np.isclose(
                        record["fast_metric"].sensing_score,
                        float(audit.get("sensing_utility_hbf", np.nan)),
                        rtol=0.0,
                        atol=1.0e-10,
                    )
                ),
                "physical_power_by_rb": power_by_rb.tolist(),
                "maximum_rb_power_fraction": maximum_rb_power_fraction,
                "effective_powered_rb_count": effective_powered_rb_count,
                "actual_user_rates_bps": record[
                    "fast_metric"
                ].rate_per_user.tolist(),
                "factorized_hbf_gamma_fraction": audit.get(
                    "factorized_hbf_gamma_fraction"
                ),
                "active_user_rate_target_fraction": audit.get(
                    "active_user_rate_target_fraction"
                ),
                "physical_power_budget_valid": audit.get(
                    "physical_power_budget_valid"
                ),
                "raw_covariance_minimum_eigenvalue": audit.get(
                    "raw_stage2_candidate_minimum_eigenvalue"
                ),
                "stage2_numerical_schema": audit.get(
                    "stage2_numerical_schema"
                ),
                "stage2_numerical_contract_hash": audit.get(
                    "stage2_numerical_contract_hash"
                ),
                "stage2_fallback_classifier": audit.get(
                    "stage2_fallback_classifier"
                ),
                "stage2_failure_allowlist_hash": audit.get(
                    "stage2_failure_allowlist_hash"
                ),
                "stage2_primary_representation": audit.get(
                    "stage2_primary_representation"
                ),
                "stage2_fallback_representation": audit.get(
                    "stage2_fallback_representation"
                ),
                "stage2_primary_solver_invocation_count": audit.get(
                    "stage2_primary_solver_invocation_count"
                ),
                "stage2_fallback_solver_invocation_count": audit.get(
                    "stage2_fallback_solver_invocation_count"
                ),
                "stage2_total_clarabel_invocation_count": audit.get(
                    "stage2_total_clarabel_invocation_count"
                ),
                "stage2_total_scs_invocation_count": audit.get(
                    "stage2_total_scs_invocation_count"
                ),
                "stage2_candidate_count_before_fallback": audit.get(
                    "stage2_candidate_count_before_fallback"
                ),
                "stage2_fallback_eligibility": audit.get(
                    "stage2_fallback_eligibility"
                ),
                "stage2_fallback_invoked": audit.get(
                    "stage2_fallback_invoked"
                ),
                "stage2_fallback_reason": audit.get(
                    "stage2_fallback_reason"
                ),
                "stage2_root_failure_signature_id": audit.get(
                    "stage2_root_failure_signature_id"
                ),
                "stage2_root_failure_signature": audit.get(
                    "stage2_root_failure_signature"
                ),
                "stage2_candidate_source": audit.get(
                    "stage2_candidate_source"
                ),
                "stage2_reward_based_candidate_selection": audit.get(
                    "stage2_reward_based_candidate_selection"
                ),
                "stage2_physical_problem_hash_before_d2": audit.get(
                    "stage2_physical_problem_hash_before_d2"
                ),
                "stage2_physical_problem_hash_before_d1": audit.get(
                    "stage2_physical_problem_hash_before_d1"
                ),
                "stage2_canonical_mathematical_problem_hash_before_d2": audit.get(
                    "stage2_canonical_mathematical_problem_hash_before_d2"
                ),
                "stage2_canonical_mathematical_problem_hash_before_d1": audit.get(
                    "stage2_canonical_mathematical_problem_hash_before_d1"
                ),
                "stage2_d2_canonical_hashes": audit.get(
                    "stage2_d2_canonical_hashes"
                ),
                "stage2_d1_transform_hashes": audit.get(
                    "stage2_d1_transform_hashes"
                ),
                "stage2_d2_primary_status": audit.get(
                    "stage2_d2_primary_status"
                ),
                "stage2_d2_primary_exception": audit.get(
                    "stage2_d2_primary_exception"
                ),
                "stage2_d2_raw_solver_status": audit.get(
                    "stage2_d2_raw_solver_status"
                ),
                "stage2_d2_raw_solver_status_class": audit.get(
                    "stage2_d2_raw_solver_status_class"
                ),
                "stage2_d2_exception_type": audit.get(
                    "stage2_d2_exception_type"
                ),
                "stage2_d2_exception_module": audit.get(
                    "stage2_d2_exception_module"
                ),
                "stage2_d2_exception_message": audit.get(
                    "stage2_d2_exception_message"
                ),
                "stage2_d2_exception_repr": audit.get(
                    "stage2_d2_exception_repr"
                ),
                "stage2_d2_exception_mro": audit.get(
                    "stage2_d2_exception_mro"
                ),
                "stage2_d1_fallback_status": audit.get(
                    "stage2_d1_fallback_status"
                ),
                "covariance_realization_mapping": audit.get(
                    "covariance_realization_mapping"
                ),
                "projection_applied": audit.get("projection_applied"),
                "projection_applied_block_count": audit.get(
                    "projection_applied_block_count"
                ),
                "aggregate_projection_correction": audit.get(
                    "aggregate_frobenius_correction"
                ),
                "raw_negative_spectral_mass": (
                    sum(
                        float(row.get("raw_negative_spectral_mass", 0.0))
                        for row in audit.get(
                            "realization_diagnostics_by_block", []
                        )
                    )
                    if "realization_diagnostics_by_block" in audit
                    else None
                ),
                "all_realized_covariances_finite": audit.get(
                    "all_realized_covariances_finite"
                ),
                "all_realized_covariances_hermitian": audit.get(
                    "all_realized_covariances_hermitian"
                ),
                "all_realized_covariances_psd": audit.get(
                    "all_realized_covariances_psd"
                ),
                "provisional_covariance_sensing_utility": audit.get(
                    "provisional_covariance_sensing_utility"
                ),
                "actual_hbf_sensing_utility": audit.get(
                    "actual_hbf_sensing_utility"
                ),
                "actual_hbf_sensing_quality_valid": audit.get(
                    "actual_hbf_sensing_quality_valid"
                ),
                "actual_hbf_authoritative_acceptance_valid": audit.get(
                    "actual_hbf_authoritative_acceptance_valid"
                ),
                "v11_solver_contract_valid": audit.get(
                    "v11_solver_contract_valid"
                ),
                "actual_rate_domain_valid": audit.get(
                    "actual_hbf_rate_domain_valid"
                ),
                "actual_hbf_q_metrics_finite": audit.get(
                    "actual_hbf_q_metrics_finite"
                ),
                "covariance_reconstruction_valid": audit.get(
                    "post_factorization_covariance_reconstruction_valid"
                ),
                "raw_covariance_power_w": audit.get(
                    "raw_covariance_power_w"
                ),
                "factorized_hbf_power_w": audit.get(
                    "factorized_hbf_power_w"
                ),
                "raw_covariance_power_valid": audit.get(
                    "raw_covariance_power_valid"
                ),
                "post_factorization_power_valid": audit.get(
                    "post_factorization_power_valid"
                ),
                "post_factorization_constraint_valid": audit.get(
                    "post_factorization_constraint_valid"
                ),
                "factorization_valid": audit.get("factorization_valid"),
                "tiny_psd_projection_applied": any(
                    bool(attempt.get("tiny_psd_projection_applied", False))
                    for attempt in audit.get("stage2_candidate_attempts", [])
                ),
                "post_gamma_status": audit.get("post_gamma_status"),
                "post_rate_target_status": audit.get(
                    "post_rate_target_status"
                ),
                "post_power_status": audit.get("post_power_status"),
                "post_factorization_status": audit.get(
                    "post_factorization_status"
                ),
                "queue_conservation_pass": bool(ledger.conservation_pass),
                "fast_reward": fast_reward,
                "fast_reward_reconciliation_error": fast_reward_error,
                "top_reward": float(result.reward),
                "top_reward_reconciliation_error": float(
                    reward["reward_reconciliation_error"]
                ),
                "queue_reward_reconciliation_pass": bool(
                    ledger.conservation_pass
                    and abs(fast_reward_error) <= 1.0e-10
                    and abs(reward["reward_reconciliation_error"]) <= 1.0e-10
                ),
                "wall_clock_duration_seconds": float(result.cycle_time),
                "active_interval_duration_seconds": float(
                    env.config.pilot_time + env.config.data_time
                ),
                "stage1_runtime_seconds": audit.get(
                    "stage1_solve_time_seconds",
                    audit.get("primary_stage1_solve_time"),
                ),
                "stage2_runtime_seconds": audit.get("stage2_solve_time"),
            }
        )
    return rows


def scheduler_result_metrics(env) -> dict[str, Any]:
    records = list(env.last_fast_records)
    if not records:
        return {
            "layer2_scheduler_class": type(env.scheduler).__name__,
            "scheduler_fast_interval_count": 0,
        }
    user_counts = []
    object_counts = []
    rb_users = []
    rb_objects = []
    actual_rates = []
    departures = []
    arrivals = []
    drops = []
    queue_before = []
    queue_after = []
    selected_rho = []
    scheduler_diagnostics = []
    upper_reference_rates = []
    safe_reference_rates = []
    frozen_reference_rates = []
    target_rates = []
    relative_violations = []
    relative_satisfaction = []
    service_arrival_ratios = []
    arrival_rates = []
    reference_floor_active = []
    predicted_feasibility_classes = []
    for record in records:
        schedule = record["schedule"]
        counts_c = np.sum(schedule.M_c, axis=0).astype(int)
        counts_s = np.sum(schedule.M_s, axis=0).astype(int)
        users = np.argmax(schedule.M_c, axis=1).astype(int)
        objects = np.argmax(schedule.M_s, axis=1).astype(int)
        rho = np.asarray(record["csi"].rho_cs, dtype=float)[
            np.arange(env.config.num_rb), users, objects
        ]
        ledger = record["queue_ledger"]
        user_counts.append(counts_c)
        object_counts.append(counts_s)
        rb_users.append(users)
        rb_objects.append(objects)
        actual_rates.append(record["fast_metric"].rate_per_user.copy())
        departures.append(ledger.actual_served.copy())
        arrivals.append(
            ledger.arrivals_before_service + ledger.arrivals_after_service
        )
        drops.append(ledger.dropped_bits.copy())
        queue_before.append(ledger.queue_before.copy())
        queue_after.append(ledger.queue_after.copy())
        selected_rho.append(rho)
        qos = record.get("qos_metrics")
        if qos is not None:
            upper_reference_rates.append(
                np.asarray(qos["R_ref_upper_bps"], dtype=float)
            )
            safe_reference_rates.append(
                np.asarray(qos["R_ref_safe_bps"], dtype=float)
            )
            frozen_reference_rates.append(
                np.asarray(qos["R_ref_predecision_frozen_bps"], dtype=float)
            )
            target_rates.append(np.asarray(qos["R_target_bps"], dtype=float))
            relative_violations.append(
                np.asarray(qos["relative_qos_violation"], dtype=float)
            )
            relative_satisfaction.append(
                np.asarray(qos["relative_qos_satisfaction"], dtype=float)
            )
            service_arrival_ratios.append(
                np.asarray(qos["actual_service_to_arrival_ratio"], dtype=float)
            )
            arrival_rates.append(np.asarray(qos["arrival_rate_bps"], dtype=float))
            reference_floor_active.append(
                np.asarray(qos["reference_floor_active"], dtype=bool)
            )
            predicted_feasibility_classes.append(
                list(qos["predicted_traffic_feasibility_class"])
            )
        if record.get("scheduler_diagnostics") is not None:
            scheduler_diagnostics.append(record["scheduler_diagnostics"])
    user_counts_array = np.stack(user_counts)
    object_counts_array = np.stack(object_counts)
    actual_rate_array = np.stack(actual_rates)
    selected_rho_array = np.concatenate(selected_rho)
    result = {
        "layer2_scheduler_class": type(env.scheduler).__name__,
        "scheduler_config_hash": getattr(
            env.scheduler, "scheduler_config_hash", None
        ),
        "scheduler_fast_interval_count": len(records),
        "rb_to_user_by_interval": np.stack(rb_users).tolist(),
        "rb_to_object_by_interval": np.stack(rb_objects).tolist(),
        "per_user_rb_counts_by_interval": user_counts_array.tolist(),
        "per_object_rb_counts_by_interval": object_counts_array.tolist(),
        "per_user_actual_hbf_rate_by_interval_bps": actual_rate_array.tolist(),
        "per_user_actual_departure_by_interval_bits": np.stack(departures).tolist(),
        "per_user_arrival_by_interval_bits": np.stack(arrivals).tolist(),
        "per_user_drop_by_interval_bits": np.stack(drops).tolist(),
        "per_user_queue_before_by_interval_bits": np.stack(queue_before).tolist(),
        "per_user_queue_after_by_interval_bits": np.stack(queue_after).tolist(),
        "communication_coverage_every_interval": bool(
            np.all(user_counts_array >= 1)
        ),
        "sensing_coverage_every_interval": bool(
            np.all(object_counts_array >= 1)
        ),
        "communication_cap_every_interval": bool(
            np.all(user_counts_array <= 4)
        ),
        "sensing_cap_every_interval": bool(np.all(object_counts_array <= 5)),
        "allocation_count_jain_fairness_by_interval": [
            jain_fairness(row) for row in user_counts_array
        ],
        "actual_hbf_rate_jain_fairness_by_interval": [
            jain_fairness(row) for row in actual_rate_array
        ],
        "assigned_rho_cs_mean": float(np.mean(selected_rho_array)),
        "assigned_rho_cs_max": float(np.max(selected_rho_array)),
        "assigned_rho_cs_by_interval": [
            np.asarray(row, dtype=float).tolist() for row in selected_rho
        ],
        "assigned_rho_cs_quantiles": np.quantile(
            selected_rho_array, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
        ).tolist(),
    }
    if upper_reference_rates:
        result.update(
            {
                "per_user_R_ref_proxy_by_interval_bps": np.stack(
                    upper_reference_rates
                ).tolist(),
                "per_user_R_ref_upper_by_interval_bps": np.stack(
                    upper_reference_rates
                ).tolist(),
                "per_user_R_ref_safe_by_interval_bps": np.stack(
                    safe_reference_rates
                ).tolist(),
                "per_user_R_ref_predecision_frozen_by_interval_bps": np.stack(
                    frozen_reference_rates
                ).tolist(),
                "per_user_R_target_by_interval_bps": np.stack(target_rates).tolist(),
                "per_user_relative_qos_violation_by_interval": np.stack(
                    relative_violations
                ).tolist(),
                "per_user_relative_qos_satisfaction_by_interval": np.stack(
                    relative_satisfaction
                ).tolist(),
                "per_user_service_to_arrival_ratio_by_interval": np.stack(
                    service_arrival_ratios
                ).tolist(),
                "per_user_arrival_rate_by_interval_bps": np.stack(
                    arrival_rates
                ).tolist(),
                "per_user_reference_floor_active_by_interval": np.stack(
                    reference_floor_active
                ).tolist(),
                "per_user_predicted_feasibility_class_by_interval": (
                    predicted_feasibility_classes
                ),
                "qos_config_hash": env.qos_config.checksum(),
                "qos_config": env.qos_config.to_dict(),
                "frozen_predecision_reference": copy.deepcopy(
                    env.last_predecision_reference_audit
                ),
            }
        )
    if scheduler_diagnostics:
        result.update(
            {
                "scheduler_threshold_relaxation_count_by_interval": [
                    int(row["threshold_relaxation_count"])
                    for row in scheduler_diagnostics
                ],
                "scheduler_active_correlation_threshold_by_interval": [
                    float(row["active_correlation_threshold"])
                    for row in scheduler_diagnostics
                ],
                "scheduler_pairs_admitted_after_relaxation_by_interval": [
                    int(row["pairs_admitted_after_relaxation"])
                    for row in scheduler_diagnostics
                ],
                "scheduler_selected_joint_score_by_interval": [
                    np.asarray(row["selected_joint_score"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "scheduler_selected_queue_relief_by_interval": [
                    np.asarray(row["selected_queue_relief"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "scheduler_selected_sensing_need_by_interval": [
                    np.asarray(row["selected_sensing_need"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "scheduler_selected_qos_relief_by_interval": [
                    np.asarray(row["selected_qos_relief"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "scheduler_assignment_stage_sequence_by_interval": [
                    list(row["assignment_stage_sequence"])
                    for row in scheduler_diagnostics
                ],
                "scheduler_remaining_qos_deficit_by_interval_bps": [
                    np.asarray(row["remaining_qos_deficit_bps"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "scheduler_predicted_qos_deficit_closure_rate_by_interval": [
                    float(row["predicted_qos_deficit_closure_rate"])
                    for row in scheduler_diagnostics
                ],
                "scheduler_predicted_qos_deficit_closure_by_interval": [
                    np.asarray(row["predicted_qos_deficit_closure"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "assigned_rb_indices_by_interval": [
                    np.asarray(row["assigned_rb_indices"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "assigned_sensing_object_indices_by_interval": [
                    np.asarray(row["assigned_sensing_object_indices"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "R_predicted_assigned_raw_by_interval_bps": [
                    np.asarray(row["R_predicted_assigned_raw_bps"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "R_predicted_assigned_calibrated_by_interval_bps": [
                    np.asarray(
                        row["R_predicted_assigned_calibrated_bps"]
                    ).tolist()
                    for row in scheduler_diagnostics
                ],
                "actual_over_raw_ratio_by_interval": [
                    np.asarray(row["actual_over_raw_ratio"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "actual_over_calibrated_ratio_by_interval": [
                    np.asarray(row["actual_over_calibrated_ratio"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "eta_hbf_used_by_interval": [
                    np.asarray(row["eta_hbf_used"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "safe_factor_used_by_interval": [
                    np.asarray(row["safe_factor_used"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "calibration_sample_count_by_interval": [
                    np.asarray(row["calibration_sample_count"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "raw_rate_bin_by_interval": [
                    np.asarray(row["raw_rate_bin"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "actual_qos_deficit_by_interval_bps": [
                    np.asarray(row["actual_qos_deficit_bps"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "actual_qos_satisfaction_by_interval": [
                    np.asarray(row["actual_qos_satisfaction"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "active_user_violation_by_interval": [
                    np.asarray(row["active_user_violation"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "scheduler_safe_residual_sample_counts_by_interval": [
                    np.asarray(row["safe_residual_sample_counts"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "scheduler_calibration_update_mask_by_interval": [
                    np.asarray(row["calibration_update_mask"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "scheduler_calibration_transition_valid_by_interval": [
                    bool(row["calibration_transition_valid"])
                    for row in scheduler_diagnostics
                ],
                "scheduler_predicted_qos_infeasibility_reasons_by_interval": [
                    list(row["predicted_qos_infeasibility_reasons"])
                    for row in scheduler_diagnostics
                ],
                "scheduler_hbf_realizability_factor_before_by_interval": [
                    np.asarray(row["hbf_realizability_factor_before"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "scheduler_hbf_realizability_factor_after_by_interval": [
                    np.asarray(row["hbf_realizability_factor_after"]).tolist()
                    for row in scheduler_diagnostics
                ],
                "scheduler_calibration_ratio_clipped_by_interval": [
                    np.asarray(row["calibration_ratio_clipped"]).tolist()
                    for row in scheduler_diagnostics
                ],
            }
        )
    return result


def canonical_reward_breakdown(env, result) -> dict[str, Any]:
    raw = {str(key): float(value) for key, value in (result.reward_breakdown or {}).items()}
    if "reward_top" in raw:
        sensing_term = raw["top_sensing_term"]
        rate_penalty = raw["top_rate_penalty"]
        queue_penalty = raw["top_queue_penalty"]
        slack_penalty = raw["top_slack_penalty"]
        energy_penalty = raw["top_energy_penalty"]
        time_penalty = 0.0
        queue_drop_penalty = 0.0
        component_sum = (
            sensing_term
            - rate_penalty
            - queue_penalty
            - slack_penalty
            - energy_penalty
        )
    elif "reward" in raw:
        sensing_term = raw["sensing_term"]
        rate_penalty = raw["rate_violation_penalty"]
        queue_penalty = raw["queue_penalty"]
        slack_penalty = float(raw.get("slack_penalty", 0.0))
        energy_penalty = raw["movement_energy_penalty"]
        time_penalty = raw["movement_time_penalty"]
        queue_drop_penalty = float(raw.get("queue_drop_penalty", 0.0))
        component_sum = (
            sensing_term
            - rate_penalty
            - queue_penalty
            - slack_penalty
            - energy_penalty
            - time_penalty
            - queue_drop_penalty
        )
    else:
        raise RuntimeError("environment did not provide a recognized reward decomposition")
    total_reward = float(result.reward)
    reconciliation_error = float(total_reward - component_sum)
    if not np.isclose(total_reward, component_sum, rtol=0.0, atol=1.0e-10):
        raise RuntimeError(
            "environment reward does not reconcile with its exact reward components"
        )
    return {
        "total_reward": total_reward,
        "reward": total_reward,
        "sensing_utility": float(result.sensing_avg),
        "sensing_reward_term": float(sensing_term),
        "active_user_rate_violation": float(
            np.sum(env.last_wallclock_metrics.rate_violations)
        ),
        "active_user_rate_violation_bps": float(
            np.sum(env.last_wallclock_metrics.rate_violations)
        ),
        "rate_violation_penalty": float(rate_penalty),
        "queue_backlog_bits": float(np.sum(result.queue_lengths)),
        "queue_backlog_penalty": float(queue_penalty),
        "queue_drop_bits": float(np.sum(result.dropped_bits)),
        "queue_drop_penalty": float(queue_drop_penalty),
        "switching_time_seconds": float(result.tau_sw),
        "switching_time_s": float(result.tau_sw),
        "switching_time_penalty": float(time_penalty),
        "switching_energy_joules": float(result.e_sw),
        "switching_energy_j": float(result.e_sw),
        "switching_energy_penalty": float(energy_penalty),
        "slack_penalty": float(slack_penalty),
        "reward_component_sum": float(component_sum),
        "reward_reconciliation_error": reconciliation_error,
        "raw_reward_breakdown": raw,
    }


def _update_diagnostics_row(update) -> dict[str, Any]:
    return {
        "actor_loss": float(update.actor.actor_loss),
        "critic_loss": float(update.critic.critic_loss),
        "update_entropy": float(update.actor.entropy),
        "actor_gradient_norm": float(update.actor.gradient_norm),
        "actor_clipped_gradient_norm": float(update.actor.clipped_gradient_norm),
        "critic_gradient_norm": float(update.critic.gradient_norm),
        "critic_clipped_gradient_norm": float(update.critic.clipped_gradient_norm),
        "position_head_gradient_norm": float(
            update.actor.position_head_gradient_norm
        ),
        "position_log_std_gradient_norm": float(
            update.actor.position_log_std_gradient_norm
        ),
        "stay_head_gradient_norm": float(update.actor.stay_head_gradient_norm),
        "duration_head_gradient_norm": float(
            update.actor.duration_head_gradient_norm
        ),
        "stay_duration_trunk_gradient_norm": float(
            update.actor.stay_duration_trunk_gradient_norm
        ),
        "position_trunk_gradient_norm": float(
            update.actor.position_trunk_gradient_norm
        ),
        "beta_position": float(update.actor.beta_position),
        "actor_gradients_finite": bool(update.actor.gradients_finite),
        "critic_gradients_finite": bool(update.critic.gradients_finite),
        "actor_maximum_absolute_gradient": float(
            update.actor.maximum_absolute_gradient
        ),
        "critic_maximum_absolute_gradient": float(
            update.critic.maximum_absolute_gradient
        ),
        "actor_nonfinite_gradient_count": int(
            update.actor.nonfinite_gradient_count
        ),
        "critic_nonfinite_gradient_count": int(
            update.critic.nonfinite_gradient_count
        ),
        "actor_clipped_gradient_count": int(
            update.actor.clipped_gradient_count
        ),
        "critic_clipped_gradient_count": int(
            update.critic.clipped_gradient_count
        ),
        "actor_parameters_changed": bool(update.actor.parameters_changed),
        "critic_parameters_changed": bool(update.critic.parameters_changed),
        "rollout_transitions_consumed": int(update.consumed_transitions),
        "return_mean": float(np.mean(update.returns)),
        "return_std": float(np.std(update.returns)),
        "raw_advantage_mean": float(np.mean(update.advantages)),
        "advantage_mean": float(np.mean(update.advantages)),
        "raw_advantage_std": float(np.std(update.advantages)),
        "raw_advantage_min": float(np.min(update.advantages)),
        "raw_advantage_max": float(np.max(update.advantages)),
        "normalized_advantage_mean": float(
            np.mean(update.normalized_advantages)
        ),
        "normalized_advantage_std": float(
            np.std(update.normalized_advantages)
        ),
        "normalized_advantage_min": float(
            np.min(update.normalized_advantages)
        ),
        "normalized_advantage_max": float(
            np.max(update.normalized_advantages)
        ),
        "advantage_normalization_fallback": bool(
            update.advantage_normalization_fallback
        ),
        "bootstrap_value": float(update.bootstrap_values[-1]),
        "bootstrap_values": update.bootstrap_values.tolist(),
        "terminated_count": int(update.terminated_count),
        "truncated_count": int(update.truncated_count),
    }


def _trainer_state(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "algorithm": "on_policy_advantage_actor_critic",
        "actor_learning_rate": float(args.learning_rate),
        "critic_learning_rate": float(args.critic_learning_rate),
        "entropy_coefficient": float(args.entropy_coef),
        "gradient_clip": float(args.grad_clip),
        "gamma_fast": float(args.gamma_fast),
        "lambda_gae": float(args.gae_lambda),
        "beta_position": float(args.beta_position),
        "rollout_steps": int(args.rollout_steps),
        "matched_stay_auxiliary_coefficient": 0.0,
        "position_initial_std": float(args.position_std),
        "position_radius_wavelengths": float(args.position_radius_wavelengths),
        "position_log_std_min": float(args.position_log_std_min),
        "position_log_std_max": float(args.position_log_std_max),
        "stale_warmup_steps": int(args.stale_warmup_steps),
    }


def _parse_offsets(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError(f"invalid trajectory offset list: {value!r}") from exc


def _parse_placement_modes(value: str) -> tuple[str, ...]:
    modes = tuple(item.strip() for item in value.split(",") if item.strip())
    if not modes:
        raise ValueError("initial-placement mode list must not be empty")
    unknown = sorted(set(modes).difference(CONTINUOUS_INITIAL_PLACEMENT_MODES))
    if unknown:
        raise ValueError(f"unknown initial-placement modes: {unknown}")
    if len(set(modes)) != len(modes):
        raise ValueError("initial-placement modes must be unique")
    return modes


def _resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.run_dir is not None:
        return args.run_dir
    if args.resume_metadata is not None:
        return args.resume_metadata.parent.parent
    return (
        Path("runs")
        / "layer1_continuous_16rf"
        / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_scenario9_a2c")
    )


def _snapshot_hash(snapshot: dict[str, Any]) -> str:
    return hashlib.sha256(pickle.dumps(snapshot, protocol=5)).hexdigest()


def _value_hash(value: Any) -> str:
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(_jsonable(row), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(_jsonable(row), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(_jsonable(value), sort_keys=True)
                    if isinstance(value, (dict, list, tuple, np.ndarray))
                    else value
                    for key, value in row.items()
                }
            )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        json.dump(_jsonable(value), handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


if __name__ == "__main__":
    main()
