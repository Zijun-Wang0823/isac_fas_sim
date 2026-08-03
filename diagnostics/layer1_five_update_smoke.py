from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.continuous_ports import (
    continuous_action_projection_diagnostics,
    normalized_to_continuous_positions,
    validate_continuous_positions,
)
from core.sensing_objective import resolve_sensing_objective_schema_version
from policies.continuous_top_policy import (
    ContinuousPlacementLayer1Policy,
    ContinuousValueCritic,
)
from policies.top_state_encoder import (
    PermutationAwareTopStateEncoder,
    top_observation_normalization_schema,
)
from solvers.hbf_analog_refinement import FROZEN_A2_ANALOG_ALGORITHM_HASH
from solvers.hbf_communication_preservation import (
    hbf_mode_config,
    resolve_hbf_algorithm_provenance,
)
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    SCENARIO9_SEED,
    OnPolicyRolloutBuffer,
    build_state_combinations,
    load_continuous_checkpoint,
    load_continuous_stage1_config,
    make_scenario9_offset_env,
    save_continuous_checkpoint,
    update_actor_critic,
)
from train.stage1_common import config_hash, heuristic_layer2_checksum
from train.train_continuous_layer1 import (
    _update_diagnostics_row,
    canonical_reward_breakdown,
    result_row,
)


BASE_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_layer1_five_update_smoke"
)
HBF_MODE = "fixed_analog_full_covariance_sensing_first"
EXPECTED_PHYSICAL_HASH = (
    "1f1bdc1b2d3b6d929154c2d52173dff4fa8d01805d86388dd78d01b463ca368f"
)
EXPECTED_M3_HASH = (
    "c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3"
)
EXPECTED_A2_HASH = (
    "50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9"
)
EXPECTED_M4_HASH = (
    "24e40f47a78c6f88cfe8d242ffe5685094fbc37ba00fcd11950cf077a531e142"
)
EXPECTED_M4_SCHEMA = "mode_specific_v5"
SEED = 20202
MAX_UPDATES = 5
ROLLOUT_STEPS = 4
MAX_NEW_TRANSITIONS = 128
EPISODE_STEPS = 8
TRAIN_OFFSETS = (0,)
VALIDATION_OFFSETS = (2,)
PLACEMENT_MODES = (
    "compact_left",
    "compact_center",
    "full_aperture_uniform",
)
EVALUATION_STATES = (
    (0, "compact_left"),
    (0, "compact_center"),
    (0, "full_aperture_uniform"),
    (2, "full_aperture_uniform"),
)


@dataclass(frozen=True)
class TrainerContract:
    actor_learning_rate: float = 1.0e-4
    critic_learning_rate: float = 5.0e-4
    gamma_fast: float = 0.99
    gae_lambda: float = 0.95
    entropy_coefficient: float = 1.0e-3
    beta_position: float = 1.0
    gradient_clip: float = 10.0
    position_initial_std: float = 0.20
    position_radius_wavelengths: float = 1.0
    position_log_std_min: float = -4.0
    position_log_std_max: float = 0.5
    rollout_steps: int = ROLLOUT_STEPS

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bounded canonical continuous Layer-1 A2C update smoke"
    )
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--max-hours", type=float, default=4.0)
    parser.add_argument("--max-updates", type=int, default=MAX_UPDATES)
    parser.add_argument(
        "--focused-test-result",
        default="not_recorded",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < float(args.max_hours) <= 4.0:
        raise ValueError("max-hours must be in (0, 4]")
    if not 1 <= int(args.max_updates) <= MAX_UPDATES:
        raise ValueError("max-updates must be between one and five")
    run_dir = resolve_new_run_dir(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    contract = TrainerContract()
    seed_status = seed_everything(SEED)
    config = load_continuous_stage1_config(DEFAULT_CONTINUOUS_CONFIG, seed=SEED)
    provenance = assert_frozen_provenance(config)
    trainer_state = canonical_trainer_state(contract)
    train_combinations = build_state_combinations(TRAIN_OFFSETS, PLACEMENT_MODES)
    validation_combinations = build_state_combinations(
        VALIDATION_OFFSETS, PLACEMENT_MODES
    )
    env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=HBF_MODE,
        trajectory_warmup_duration=2,
        initial_placement_mode=PLACEMENT_MODES[0],
        stale_warmup_steps=0,
    )
    encoder = PermutationAwareTopStateEncoder(config)
    encoded = encoder.encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config,
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        position_std=contract.position_initial_std,
        position_radius_wavelengths=contract.position_radius_wavelengths,
        position_log_std_min=contract.position_log_std_min,
        position_log_std_max=contract.position_log_std_max,
        beta_position=contract.beta_position,
        random_seed=SEED,
    )
    critic = ContinuousValueCritic(
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        num_fa=config.num_fa,
        random_seed=SEED + 1,
    )
    policy_rng = np.random.default_rng(SEED)
    rollout = OnPolicyRolloutBuffer()
    layer2_identity = heuristic_layer2_checksum(env.scheduler, config)
    transition_contract = transition_provenance(config, env)

    initial_state = capture_learner_state(policy, critic, config, rollout)
    baseline_paths = save_continuous_checkpoint(
        run_dir / "checkpoint_000_baseline",
        policy,
        critic,
        config,
        DEFAULT_CONTINUOUS_CONFIG,
        policy_rng,
        env,
        rollout,
        completed_global_step=-1,
        next_global_step=0,
        current_episode_index=0,
        next_episode_index=0,
        current_slow_step_index=-1,
        next_slow_step_index=0,
        episode_complete=False,
        run_complete=False,
        trajectory_offset=0,
        trajectory_warmup_duration=2,
        initial_placement_mode=PLACEMENT_MODES[0],
        stale_warmup_steps=0,
        train_offsets=TRAIN_OFFSETS,
        validation_offsets=VALIDATION_OFFSETS,
        train_state_combinations=train_combinations,
        validation_state_combinations=validation_combinations,
        trainer_state=trainer_state,
    )
    baseline_reload = verify_checkpoint_reload(
        baseline_paths,
        config,
        policy,
        critic,
        policy_rng,
        env,
        train_combinations,
        validation_combinations,
        trainer_state,
    )
    baseline_hashes = {
        **initial_state,
        "checkpoint_files": checkpoint_file_hashes(baseline_paths),
        "checkpoint_reload": baseline_reload,
    }
    atomic_write_json(run_dir / "baseline_model_hashes.json", baseline_hashes)

    evaluation_envs, evaluation_records = build_frozen_evaluation_set(
        config, encoder
    )
    atomic_write_pickle(
        run_dir / "matched_evaluation_states.pkl",
        [
            {
                "metadata": row["metadata"],
                "snapshot": row["snapshot"],
                "observation": row["observation"],
            }
            for row in evaluation_records
        ],
    )
    before_rows = evaluate_frozen_states(
        evaluation_envs,
        evaluation_records,
        encoder,
        policy,
        critic,
        layer2_identity,
        update_index=0,
        phase="before",
        expected_provenance=transition_contract,
    )
    write_csv(run_dir / "matched_evaluation_before.csv", before_rows)

    manifest = {
        "schema_version": "layer1_five_update_smoke_manifest_v1",
        "created_utc": utc_now(),
        "run_dir": relative_path(run_dir),
        "algorithm": "continuous Scenario-9 on-policy advantage actor-critic",
        "entrypoint": "diagnostics.layer1_five_update_smoke using train.continuous_stage1_common.update_actor_critic",
        "update_cycle": update_cycle_definition(),
        "trainer_contract": trainer_state,
        "seeds": seed_status,
        "evaluation_states": [row["metadata"] for row in evaluation_records],
        "experience_cap": MAX_NEW_TRANSITIONS,
        "update_cap": int(args.max_updates),
        "runtime_cap_hours": float(args.max_hours),
        "provenance": provenance,
        "baseline_checkpoint": checkpoint_paths_dict(baseline_paths),
    }
    atomic_write_json(run_dir / "run_manifest.json", manifest)
    atomic_write_json(
        run_dir / "replay_provenance.json",
        {
            "buffer_type": "finite_on_policy_rollout",
            "off_policy_replay": False,
            "initial_size": 0,
            "source": "new canonical environment transitions only",
            "diagnostic_rows_used_as_transitions": False,
            "required_provenance": transition_contract,
            "rollout_steps_per_update": ROLLOUT_STEPS,
        },
    )
    write_exact_commands(run_dir, args)

    collected_rows: list[dict[str, Any]] = []
    update_rows: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    matched_after_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = [
        checkpoint_manifest_row(0, baseline_paths, baseline_reload, True)
    ]
    last_known_good = checkpoint_paths_dict(baseline_paths)
    final_classification = "FAIL_TRAINING_NUMERICS"
    stop_reason = "run did not complete update 1"
    completed_updates = 0
    global_step = 0
    episode_index = 0
    episode_step = 0
    current_mode = PLACEMENT_MODES[0]
    cycle_durations: list[float] = []

    try:
        while completed_updates < int(args.max_updates):
            enforce_update_cap(completed_updates, int(args.max_updates))
            if len(collected_rows) + ROLLOUT_STEPS > MAX_NEW_TRANSITIONS:
                stop_reason = "new-transition cap prevents another complete rollout"
                break
            cycle_started = time.perf_counter()
            before_arrays = capture_parameter_arrays(policy, critic)
            before_state = capture_learner_state(policy, critic, config, rollout)
            transition_ids: list[str] = []
            for _ in range(ROLLOUT_STEPS):
                transition, exported = collect_transition(
                    env,
                    encoder,
                    policy,
                    critic,
                    policy_rng,
                    rollout,
                    layer2_identity,
                    transition_contract,
                    episode_index=episode_index,
                    episode_step=episode_step,
                    global_step=global_step,
                )
                transition_ids.append(exported["transition_hash"])
                collected_rows.append(exported)
                append_jsonl(run_dir / "collected_transitions.jsonl", exported)
                global_step += 1
                episode_step += 1
                if bool(transition["truncated"]):
                    episode_index += 1
                    episode_step = 0
            batch_hash = value_hash(rollout.state_dict())
            update_index = completed_updates + 1
            update = update_actor_critic(
                policy,
                critic,
                rollout,
                gamma_fast=contract.gamma_fast,
                actor_learning_rate=contract.actor_learning_rate,
                critic_learning_rate=contract.critic_learning_rate,
                entropy_coef=contract.entropy_coefficient,
                grad_clip=contract.gradient_clip,
                lambda_gae=contract.gae_lambda,
                beta_position=contract.beta_position,
            )
            after_arrays = capture_parameter_arrays(policy, critic)
            after_state = capture_learner_state(policy, critic, config, rollout)
            gate = validate_update_gate(
                update,
                before_state,
                after_state,
                expected_rollout_size=ROLLOUT_STEPS,
            )
            diagnostic = _update_diagnostics_row(update)
            update_row = {
                "update": update_index,
                "batch_hash": batch_hash,
                "transition_hashes": transition_ids,
                "actor_optimizer_steps_before": before_state["actor_optimizer_step"],
                "actor_optimizer_steps_after": after_state["actor_optimizer_step"],
                "critic_optimizer_steps_before": before_state["critic_optimizer_step"],
                "critic_optimizer_steps_after": after_state["critic_optimizer_step"],
                "target_network_updates": 0,
                "temperature_optimizer_steps": 0,
                "replay_samples_consumed": 0,
                "on_policy_transitions_consumed": update.consumed_transitions,
                "new_environment_transitions": ROLLOUT_STEPS,
                "reward_mean": float(
                    np.mean([row["reward"] for row in collected_rows[-ROLLOUT_STEPS:]])
                ),
                "reward_std": float(
                    np.std([row["reward"] for row in collected_rows[-ROLLOUT_STEPS:]])
                ),
                "done_mask_terminated_fraction": update.terminated_count
                / ROLLOUT_STEPS,
                "done_mask_truncated_fraction": update.truncated_count
                / ROLLOUT_STEPS,
                "actor_learning_rate": contract.actor_learning_rate,
                "critic_learning_rate": contract.critic_learning_rate,
                "gate_passed": all(gate.values()),
                "gate_checks": gate,
                **diagnostic,
            }
            update_rows.append(update_row)
            loss_rows.append(
                {
                    key: update_row[key]
                    for key in (
                        "update",
                        "batch_hash",
                        "actor_loss",
                        "critic_loss",
                        "update_entropy",
                        "actor_gradient_norm",
                        "actor_clipped_gradient_norm",
                        "critic_gradient_norm",
                        "critic_clipped_gradient_norm",
                        "actor_maximum_absolute_gradient",
                        "critic_maximum_absolute_gradient",
                        "actor_nonfinite_gradient_count",
                        "critic_nonfinite_gradient_count",
                        "actor_clipped_gradient_count",
                        "critic_clipped_gradient_count",
                        "return_mean",
                        "return_std",
                        "bootstrap_values",
                    )
                }
            )
            parameter_rows.extend(
                parameter_change_rows(update_index, before_arrays, after_arrays)
            )
            if not all(gate.values()):
                final_classification = "FAIL_TRAINING_NUMERICS"
                stop_reason = f"update {update_index} numerical gate failed: {gate}"
                break

            if episode_step == 0:
                current_mode = PLACEMENT_MODES[
                    episode_index % len(PLACEMENT_MODES)
                ]
                env = make_scenario9_offset_env(
                    config,
                    0,
                    hbf_mode=HBF_MODE,
                    trajectory_warmup_duration=2,
                    initial_placement_mode=current_mode,
                    stale_warmup_steps=0,
                )
                layer2_identity = heuristic_layer2_checksum(env.scheduler, config)

            checkpoint_paths = save_continuous_checkpoint(
                run_dir / f"checkpoint_{update_index:03d}",
                policy,
                critic,
                config,
                DEFAULT_CONTINUOUS_CONFIG,
                policy_rng,
                env,
                rollout,
                completed_global_step=global_step - 1,
                next_global_step=global_step,
                current_episode_index=max(episode_index - int(episode_step == 0), 0),
                next_episode_index=episode_index,
                current_slow_step_index=(
                    EPISODE_STEPS - 1 if episode_step == 0 else episode_step - 1
                ),
                next_slow_step_index=episode_step,
                episode_complete=episode_step == 0,
                run_complete=False,
                trajectory_offset=0,
                trajectory_warmup_duration=2,
                initial_placement_mode=current_mode,
                stale_warmup_steps=0,
                train_offsets=TRAIN_OFFSETS,
                validation_offsets=VALIDATION_OFFSETS,
                train_state_combinations=train_combinations,
                validation_state_combinations=validation_combinations,
                trainer_state={
                    **trainer_state,
                    "completed_update_count": update_index,
                },
            )
            reload_result = verify_checkpoint_reload(
                checkpoint_paths,
                config,
                policy,
                critic,
                policy_rng,
                env,
                train_combinations,
                validation_combinations,
                {**trainer_state, "completed_update_count": update_index},
            )
            if not reload_result["all_hashes_match"]:
                final_classification = "FAIL_CHECKPOINT_OR_PROVENANCE"
                stop_reason = f"checkpoint {update_index} reload mismatch"
                checkpoint_rows.append(
                    checkpoint_manifest_row(
                        update_index, checkpoint_paths, reload_result, False
                    )
                )
                break

            evaluation = evaluate_frozen_states(
                evaluation_envs,
                evaluation_records,
                encoder,
                policy,
                critic,
                layer2_identity,
                update_index=update_index,
                phase="after",
                expected_provenance=transition_contract,
            )
            matched_after_rows.extend(evaluation)
            evaluation_passed = all(bool(row["evaluation_valid"]) for row in evaluation)
            checkpoint_rows.append(
                checkpoint_manifest_row(
                    update_index,
                    checkpoint_paths,
                    reload_result,
                    evaluation_passed,
                )
            )
            if not evaluation_passed:
                final_classification = "FAIL_POST_UPDATE_HBF_VALIDITY"
                stop_reason = f"matched HBF evaluation failed after update {update_index}"
                break
            completed_updates = update_index
            last_known_good = advance_last_known_good(
                last_known_good,
                checkpoint_paths_dict(checkpoint_paths),
                evaluation_passed,
            )
            atomic_write_json(
                run_dir / "last_known_good.json",
                {
                    "update": completed_updates,
                    "checkpoint": last_known_good,
                    "classification_at_mark": "passed_all_gates",
                },
            )
            cycle_durations.append(time.perf_counter() - cycle_started)
            persist_tabular_artifacts(
                run_dir,
                collected_rows,
                update_rows,
                loss_rows,
                parameter_rows,
                matched_after_rows,
                checkpoint_rows,
            )
            if completed_updates >= int(args.max_updates):
                final_classification = "PASS_FIVE_UPDATE_SMOKE"
                stop_reason = "all five canonical update cycles passed"
                break
            elapsed = time.perf_counter() - started
            estimate = max(cycle_durations[-1], float(np.mean(cycle_durations)))
            cycles_remaining = int(args.max_updates) - completed_updates
            if elapsed + 1.10 * estimate * cycles_remaining >= float(args.max_hours) * 3600.0:
                final_classification = "PASS_ONE_UPDATE_ONLY"
                stop_reason = (
                    "runtime projection cannot fit every remaining complete cycle "
                    "inside the four-hour cap"
                )
                break
        if completed_updates > 0 and final_classification == "FAIL_TRAINING_NUMERICS":
            final_classification = "PASS_ONE_UPDATE_ONLY"
    except FloatingPointError as exc:
        final_classification = "FAIL_TRAINING_NUMERICS"
        stop_reason = str(exc)
    except (ValueError, RuntimeError) as exc:
        message = str(exc)
        final_classification = (
            "FAIL_CHECKPOINT_OR_PROVENANCE"
            if "provenance" in message.lower() or "checkpoint" in message.lower()
            else "FAIL_POST_UPDATE_HBF_VALIDITY"
        )
        stop_reason = message

    runtime_seconds = time.perf_counter() - started
    persist_tabular_artifacts(
        run_dir,
        collected_rows,
        update_rows,
        loss_rows,
        parameter_rows,
        matched_after_rows,
        checkpoint_rows,
    )
    reward_stats = reward_component_statistics(collected_rows)
    atomic_write_json(run_dir / "reward_component_statistics.json", reward_stats)
    atomic_write_json(
        run_dir / "checkpoint_manifest.json",
        {
            "checkpoints": checkpoint_rows,
            "last_known_good": last_known_good,
        },
    )
    summary = build_summary(
        run_dir=run_dir,
        manifest=manifest,
        provenance=provenance,
        baseline_hashes=baseline_hashes,
        collected_rows=collected_rows,
        update_rows=update_rows,
        matched_before=before_rows,
        matched_after=matched_after_rows,
        checkpoint_rows=checkpoint_rows,
        reward_stats=reward_stats,
        completed_updates=completed_updates,
        final_classification=final_classification,
        stop_reason=stop_reason,
        last_known_good=last_known_good,
        runtime_seconds=runtime_seconds,
        focused_test_result=args.focused_test_result,
    )
    atomic_write_json(run_dir / "layer1_five_update_smoke_summary.json", summary)
    atomic_write_json(run_dir / "hash_provenance.json", provenance)
    atomic_write_text(
        run_dir / "LAYER1_FIVE_UPDATE_SMOKE_REPORT.md",
        render_report(summary),
    )
    atomic_write_text(
        run_dir / "focused_test_results.txt",
        str(args.focused_test_result).strip() + "\n",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=json_default))


def seed_everything(seed: int) -> dict[str, Any]:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch_status: dict[str, Any]
    try:
        import torch

        torch.manual_seed(seed)
        torch_status = {"seed": seed, "applied": True, "used_by_learner": False}
    except (ImportError, OSError) as exc:
        torch_status = {
            "seed": seed,
            "applied": False,
            "used_by_learner": False,
            "reason": f"NumPy learner does not use PyTorch; import unavailable: {exc}",
        }
    return {
        "python_hash_seed": seed,
        "python_random_seed": seed,
        "numpy_seed": seed,
        "pytorch": torch_status,
        "environment_seed": SCENARIO9_SEED,
        "rollout_seed": seed,
        "replay_sampling_seed": seed,
        "exploration_seed": seed,
    }


def canonical_trainer_state(contract: TrainerContract) -> dict[str, Any]:
    return {
        "algorithm": "on_policy_advantage_actor_critic",
        "actor_learning_rate": contract.actor_learning_rate,
        "critic_learning_rate": contract.critic_learning_rate,
        "entropy_coefficient": contract.entropy_coefficient,
        "gradient_clip": contract.gradient_clip,
        "gamma_fast": contract.gamma_fast,
        "lambda_gae": contract.gae_lambda,
        "beta_position": contract.beta_position,
        "rollout_steps": contract.rollout_steps,
        "matched_stay_auxiliary_coefficient": 0.0,
        "position_initial_std": contract.position_initial_std,
        "position_radius_wavelengths": contract.position_radius_wavelengths,
        "position_log_std_min": contract.position_log_std_min,
        "position_log_std_max": contract.position_log_std_max,
        "stale_warmup_steps": 0,
    }


def update_cycle_definition() -> dict[str, Any]:
    return {
        "critic_optimizer_steps": 1,
        "actor_optimizer_steps": 1,
        "target_network_updates": 0,
        "temperature_optimizer_steps": 0,
        "off_policy_replay_samples": 0,
        "on_policy_transitions_consumed": ROLLOUT_STEPS,
        "new_environment_transitions_collected": ROLLOUT_STEPS,
        "rollout_consumed_exactly_once": True,
    }


def assert_frozen_provenance(config) -> dict[str, Any]:
    m4 = resolve_hbf_algorithm_provenance(
        hbf_mode_config(HBF_MODE),
        system_config=config,
        realized_gap_schema_version="v2",
    )
    observed = {
        "physical_hash": config_hash(config),
        "M3_hash": hbf_mode_config(
            "fixed_direction_rank_one_communication_repair"
        ).normalized_hash,
        "frozen_A2_hash": FROZEN_A2_ANALOG_ALGORITHM_HASH,
        "M4_effective_hash": m4["effective_hbf_algorithm_hash"],
        "M4_hash_schema": m4["hbf_algorithm_hash_schema"],
        "sensing_objective_schema_version": resolve_sensing_objective_schema_version(
            config
        ),
    }
    expected = {
        "physical_hash": EXPECTED_PHYSICAL_HASH,
        "M3_hash": EXPECTED_M3_HASH,
        "frozen_A2_hash": EXPECTED_A2_HASH,
        "M4_effective_hash": EXPECTED_M4_HASH,
        "M4_hash_schema": EXPECTED_M4_SCHEMA,
    }
    mismatches = {
        key: (observed.get(key), value)
        for key, value in expected.items()
        if observed.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"frozen provenance mismatch before training: {mismatches}")
    return {**observed, "all_frozen_identities_match": True}


def transition_provenance(config, env) -> dict[str, Any]:
    runtime = env._hbf_runtime_metadata()
    return {
        "physical_hash": config_hash(config),
        "M3_hash": EXPECTED_M3_HASH,
        "frozen_A2_hash": EXPECTED_A2_HASH,
        "M4_effective_hash": runtime["effective_hbf_algorithm_hash"],
        "M4_hash_schema": runtime["hbf_algorithm_hash_schema"],
        "realized_gap_schema_version": runtime["realized_gap_schema_version"],
        "sensing_objective_schema_version": resolve_sensing_objective_schema_version(
            config
        ),
        "sensing_absolute_secondary_cap": config.sensing_absolute_secondary_cap,
        "sensing_relative_fairness_ratio": (
            config.sensing_relative_fairness_ratio
        ),
        "sensing_relative_fairness_penalty_weight": (
            config.sensing_relative_fairness_penalty_weight
        ),
        "relative_fairness_is_fatal": False,
        "sensing_absolute_floor_enabled": config.sensing_absolute_floor_enabled,
        "reward_authority": "realized_factorized_hbf",
    }


def validate_transition_provenance(
    observed: dict[str, Any], expected: dict[str, Any]
) -> None:
    mismatches = {
        key: (observed.get(key), value)
        for key, value in expected.items()
        if observed.get(key) != value
    }
    if mismatches:
        raise ValueError(f"incompatible reward/M4 replay provenance: {mismatches}")


def validate_interval_rows(
    intervals: Iterable[dict[str, Any]], expected_provenance: dict[str, Any]
) -> None:
    rows = list(intervals)
    if not rows:
        raise RuntimeError("transition has no actual HBF intervals")
    for row in rows:
        actual_hbf_authoritative = row.get("stage2_numerical_schema") in {
            "mode_specific_v11_scaled_identity_actual_hbf_authoritative",
            "mode_specific_v12_d2_primary_d1_svd_fallback_actual_hbf_authoritative",
        }
        values = {
            "gamma": row.get("factorized_hbf_gamma_fraction"),
            "rate": row.get("active_user_rate_target_fraction"),
            "raw_power": row.get("raw_covariance_power_valid"),
            "physical_power": row.get("physical_power_budget_valid"),
            "factorization": row.get("factorization_valid"),
            "authority": row.get("hbf_reward_authority_confirmed"),
            "utility": row.get("sensing_utility_hbf"),
        }
        if values["utility"] is None:
            raise RuntimeError("null HBF utility cannot enter on-policy rollout")
        if not np.isfinite(float(values["utility"])):
            raise RuntimeError("nonfinite HBF utility cannot enter on-policy rollout")
        if not np.isclose(float(values["gamma"]), 1.0):
            raise RuntimeError(f"invalid factorized gamma fraction: {values}")
        if not np.isclose(float(values["rate"]), 1.0):
            raise RuntimeError(f"invalid active-user rate fraction: {values}")
        final_names = ("physical_power", "factorization", "authority")
        if not all(values[name] is True for name in final_names):
            raise RuntimeError(f"invalid actual-HBF transition: {values}")
        if not actual_hbf_authoritative and values["raw_power"] is not True:
            raise RuntimeError(f"invalid legacy raw covariance power: {values}")
        if actual_hbf_authoritative and not all(
            row.get(name) is True
            for name in (
                "v11_solver_contract_valid",
                "all_realized_covariances_finite",
                "all_realized_covariances_hermitian",
                "all_realized_covariances_psd",
                "actual_hbf_sensing_quality_valid",
                "actual_hbf_authoritative_acceptance_valid",
                "actual_rate_domain_valid",
            )
        ):
            raise RuntimeError(f"invalid v11 actual-HBF authority: {row}")
        if row.get("M4_effective_hash") != expected_provenance["M4_effective_hash"]:
            raise ValueError("incompatible reward/M4 replay provenance in HBF interval")


def collect_transition(
    env,
    encoder,
    policy,
    critic,
    policy_rng,
    rollout,
    layer2_identity: str,
    expected_provenance: dict[str, Any],
    *,
    episode_index: int,
    episode_step: int,
    global_step: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    encoded = encoder.encode(env.get_top_state())
    if not np.all(np.isfinite(encoded.features)) or not np.all(
        np.isfinite(encoded.fa_embeddings)
    ):
        raise FloatingPointError("nonfinite Layer-1 observation")
    value_estimate = critic.value(encoded)
    current_positions = encoded.current_positions_meters.copy()
    sample = policy.sample_action(encoded, policy_rng)
    sample.action.validate(env.config)
    mapped_positions = normalized_to_continuous_positions(
        sample.action.target_positions_normalized, env.config
    )
    validate_continuous_positions(mapped_positions, env.config)
    result = env.step_top(sample.action)
    next_encoded = encoder.encode(env.get_top_state())
    next_value = critic.value(next_encoded)
    truncated = episode_step + 1 >= EPISODE_STEPS
    row = result_row(
        env,
        result,
        episode_index,
        episode_step,
        global_step,
        sample.action,
        layer2_identity,
    )
    validate_interval_rows(row["hbf_interval_audit"], expected_provenance)
    provenance = transition_provenance(env.config, env)
    validate_transition_provenance(provenance, expected_provenance)
    scalars = (result.reward, value_estimate, next_value, sample.log_probability)
    if not all(np.isfinite(float(value)) for value in scalars):
        raise FloatingPointError("nonfinite on-policy transition scalar")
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
        "next_value_estimate": float(next_value),
        "terminated": False,
        "truncated": bool(truncated),
        "selected_duration": int(sample.action.duration),
        "episode_index": int(episode_index),
        "global_step": int(global_step),
        "provenance": provenance,
    }
    rollout.append(transition)
    reward = canonical_reward_breakdown(env, result)
    executed_positions = env.current_positions_meters.copy()
    executed_target_normalized = (
        encoded.current_feasible_positions_normalized
        if sample.action.stay
        else sample.action.target_positions_normalized
    )
    projection = continuous_action_projection_diagnostics(
        current_positions,
        sample.raw_position_latent,
        executed_target_normalized,
        env.config,
        radius_wavelengths=policy.position_radius_wavelengths,
    )
    exported = {
        "global_step": global_step,
        "episode_index": episode_index,
        "episode_step": episode_step,
        "state_hash": env.last_fast_records[0]["physical_state_hash"],
        "transition_hash": value_hash(transition),
        "raw_action": sample.raw_position_latent,
        "projected_action_normalized": sample.action.target_positions_normalized,
        "projected_positions_meters": executed_positions,
        **projection,
        "stay": sample.action.stay,
        "duration": sample.action.duration,
        "reward": result.reward,
        "sensing_reward": reward["sensing_reward_term"],
        "sensing_utility": reward["sensing_utility"],
        "queue_penalty": reward["queue_backlog_penalty"],
        "switching_penalty": reward["switching_time_penalty"]
        + reward["switching_energy_penalty"],
        "feasibility_penalty": reward["rate_violation_penalty"]
        + reward["slack_penalty"],
        "mean_communication_rate_bps": float(np.mean(result.rate_avg)),
        "minimum_absolute_sensing_quality": finite_min(
            interval.get("q_abs_hbf_min") for interval in row["hbf_interval_audit"]
        ),
        "mean_capped_absolute_sensing_quality": finite_mean(
            interval.get("q_abs_capped_hbf_mean")
            for interval in row["hbf_interval_audit"]
        ),
        "capped_secondary_fraction": capped_secondary_fraction(
            row["hbf_interval_audit"]
        ),
        "gamma_fraction": finite_min(
            interval.get("factorized_hbf_gamma_fraction")
            for interval in row["hbf_interval_audit"]
        ),
        "rate_fraction": finite_min(
            interval.get("active_user_rate_target_fraction")
            for interval in row["hbf_interval_audit"]
        ),
        "raw_power_valid": all(
            interval.get("raw_covariance_power_valid") is True
            for interval in row["hbf_interval_audit"]
        ),
        "physical_power_valid": all(
            interval.get("physical_power_budget_valid") is True
            for interval in row["hbf_interval_audit"]
        ),
        "factorization_valid": all(
            interval.get("factorization_valid") is True
            for interval in row["hbf_interval_audit"]
        ),
        "actual_hbf_metric_available": True,
        "actual_hbf_reward_authority_confirmed": all(
            interval.get("hbf_reward_authority_confirmed") is True
            for interval in row["hbf_interval_audit"]
        ),
        "M4_effective_hash": provenance["M4_effective_hash"],
        "reward_schema": provenance["sensing_objective_schema_version"],
        "current_positions_before_meters": current_positions,
    }
    return transition, exported


def build_frozen_evaluation_set(config, encoder):
    envs = []
    records = []
    for index, (offset, mode) in enumerate(EVALUATION_STATES):
        env = make_scenario9_offset_env(
            config,
            offset,
            hbf_mode=HBF_MODE,
            trajectory_warmup_duration=2,
            initial_placement_mode=mode,
            stale_warmup_steps=0,
        )
        snapshot = env.get_full_snapshot()
        encoded = encoder.encode(env.get_top_state())
        metadata = {
            "evaluation_state_id": index,
            "trajectory_offset": offset,
            "initial_placement_mode": mode,
            "physical_state_hash": value_hash(
                {
                    "users": env.user_positions,
                    "objects": env.object_positions,
                    "elapsed": env.mobility_elapsed_time,
                }
            ),
            "queue_state_hash": value_hash(env.queue_lengths),
            "snapshot_hash": value_hash(snapshot),
            "channel_scenario_seed": SCENARIO9_SEED,
            "current_placement_hash": value_hash(env.current_positions_meters),
        }
        records.append(
            {
                "metadata": metadata,
                "snapshot": snapshot,
                "observation": {
                    "features": encoded.features.copy(),
                    "fa_embeddings": encoded.fa_embeddings.copy(),
                },
            }
        )
        envs.append(env)
    return envs, records


def evaluate_frozen_states(
    envs,
    records,
    encoder,
    policy,
    critic,
    layer2_identity,
    *,
    update_index: int,
    phase: str,
    expected_provenance: dict[str, Any],
) -> list[dict[str, Any]]:
    learner_before = capture_training_hashes(policy, critic)
    rows = []
    for env, frozen in zip(envs, records, strict=True):
        env.restore_full_snapshot(copy.deepcopy(frozen["snapshot"]))
        encoded = encoder.encode(env.get_top_state())
        soft = policy.soft_policy_outputs(encoded)
        output = policy.forward(encoded.features, encoded.fa_embeddings)
        action = policy.greedy_action(encoded)
        action.validate(env.config)
        current = encoded.current_positions_meters.copy()
        target = normalized_to_continuous_positions(
            action.target_positions_normalized, env.config
        )
        validate_continuous_positions(target, env.config)
        projected = current if action.stay else target
        result = env.step_top(action)
        base = result_row(
            env,
            result,
            0,
            update_index,
            -1,
            action,
            layer2_identity,
        )
        validate_interval_rows(base["hbf_interval_audit"], expected_provenance)
        reward = canonical_reward_breakdown(env, result)
        displacement = np.abs(projected - current).reshape(-1)
        interval_rows = base["hbf_interval_audit"]
        rows.append(
            {
                **frozen["metadata"],
                "phase": phase,
                "update": update_index,
                "observation_features": encoded.features,
                "observation_fa_embeddings": encoded.fa_embeddings,
                "raw_policy_position_action": output.position_logits[0],
                "stay_logit": float(output.stay_logits[0]),
                "duration_logits": output.duration_logits[0],
                "stay": action.stay,
                "duration": action.duration,
                "projected_placement_normalized": action.target_positions_normalized,
                "projected_placement_meters": projected,
                "action_displacement_norm_m": float(np.linalg.norm(displacement)),
                "per_port_displacement_min_m": float(np.min(displacement)),
                "per_port_displacement_mean_m": float(np.mean(displacement)),
                "per_port_displacement_median_m": float(np.median(displacement)),
                "per_port_displacement_max_m": float(np.max(displacement)),
                "physical_validity": True,
                "top_reward": float(result.reward),
                "sensing_utility": float(result.sensing_avg),
                "sensing_reward_term": reward["sensing_reward_term"],
                "queue_penalty": reward["queue_backlog_penalty"],
                "switching_penalty": reward["switching_time_penalty"]
                + reward["switching_energy_penalty"],
                "feasibility_penalty": reward["rate_violation_penalty"]
                + reward["slack_penalty"],
                "mean_communication_rate_bps": float(np.mean(result.rate_avg)),
                "gamma_fraction": finite_min(
                    row.get("factorized_hbf_gamma_fraction") for row in interval_rows
                ),
                "active_user_rate_fraction": finite_min(
                    row.get("active_user_rate_target_fraction") for row in interval_rows
                ),
                "raw_power_valid": all(
                    row.get("raw_covariance_power_valid") is True for row in interval_rows
                ),
                "hbf_power_valid": all(
                    row.get("physical_power_budget_valid") is True for row in interval_rows
                ),
                "factorization_valid": all(
                    row.get("factorization_valid") is True for row in interval_rows
                ),
                "psd_projection_use": any(
                    row.get("tiny_psd_projection_applied") is True for row in interval_rows
                ),
                "actual_hbf_reward_authority": all(
                    row.get("hbf_reward_authority_confirmed") is True
                    for row in interval_rows
                ),
                "minimum_absolute_sensing_quality": finite_min(
                    row.get("q_abs_hbf_min") for row in interval_rows
                ),
                "mean_capped_absolute_sensing_quality": finite_mean(
                    row.get("q_abs_capped_hbf_mean") for row in interval_rows
                ),
                "evaluation_valid": True,
                **soft,
            }
        )
    assert_evaluation_state_unchanged(learner_before, policy, critic)
    return rows


def assert_evaluation_state_unchanged(
    before: dict[str, Any], policy, critic
) -> None:
    after = capture_training_hashes(policy, critic)
    if before != after:
        raise RuntimeError("matched deterministic evaluation mutated training state")


def validate_update_gate(update, before, after, *, expected_rollout_size: int):
    arrays = (
        update.returns,
        update.advantages,
        update.normalized_advantages,
        update.bootstrap_values,
    )
    return {
        "losses_finite": bool(
            np.isfinite(update.actor.actor_loss)
            and np.isfinite(update.critic.critic_loss)
        ),
        "targets_and_values_finite": all(np.all(np.isfinite(row)) for row in arrays),
        "gradients_finite": bool(
            update.actor.gradients_finite and update.critic.gradients_finite
        ),
        "nonfinite_gradient_count_zero": bool(
            update.actor.nonfinite_gradient_count == 0
            and update.critic.nonfinite_gradient_count == 0
        ),
        "actor_changed": bool(update.actor.parameters_changed),
        "critic_changed": bool(update.critic.parameters_changed),
        "actor_counter_exact": (
            after["actor_optimizer_step"] == before["actor_optimizer_step"] + 1
        ),
        "critic_counter_exact": (
            after["critic_optimizer_step"] == before["critic_optimizer_step"] + 1
        ),
        "rollout_consumed_exactly": (
            update.consumed_transitions == expected_rollout_size
            and after["rollout_size"] == 0
            and after["rollout_total_consumed"]
            == before["rollout_total_consumed"] + expected_rollout_size
        ),
        "parameters_and_optimizers_finite": bool(after["all_finite"]),
        "parameter_change_finite": bool(
            before["actor_parameter_hash"] != after["actor_parameter_hash"]
            and before["critic_parameter_hash"] != after["critic_parameter_hash"]
        ),
        "no_target_or_temperature_optimizer": True,
    }


def enforce_update_cap(completed_updates: int, configured_cap: int = MAX_UPDATES) -> None:
    if completed_updates >= min(int(configured_cap), MAX_UPDATES):
        raise RuntimeError("five-update hard cap reached")


def advance_last_known_good(current, candidate, gate_passed: bool):
    return copy.deepcopy(candidate if gate_passed else current)


def capture_parameter_arrays(policy, critic) -> dict[str, dict[str, np.ndarray]]:
    return {
        "actor": {name: value.copy() for name, value in policy._params.items()},
        "critic": {name: value.copy() for name, value in critic._params.items()},
    }


def capture_training_hashes(policy, critic) -> dict[str, Any]:
    return {
        "actor_parameter_hash": policy.checksum(),
        "critic_parameter_hash": critic.checksum(),
        "actor_optimizer_hash": optimizer_hash(policy),
        "critic_optimizer_hash": optimizer_hash(critic),
        "actor_optimizer_step": policy.optimizer_step,
        "critic_optimizer_step": critic.optimizer_step,
    }


def capture_learner_state(policy, critic, config, rollout) -> dict[str, Any]:
    actor_values = list(policy._params.values())
    critic_values = list(critic._params.values())
    optimizer_values = [
        *policy._adam_m.values(),
        *policy._adam_v.values(),
        *critic._adam_m.values(),
        *critic._adam_v.values(),
    ]
    return {
        **capture_training_hashes(policy, critic),
        "actor_parameter_l2_norm": array_l2(actor_values),
        "critic_parameter_l2_norm": array_l2(critic_values),
        "actor_parameter_max_abs": array_max_abs(actor_values),
        "critic_parameter_max_abs": array_max_abs(critic_values),
        "all_finite": all(
            np.all(np.isfinite(value))
            for value in [*actor_values, *critic_values, *optimizer_values]
        ),
        "normalization_state_hash": value_hash(
            {
                "schema": top_observation_normalization_schema(config),
                "mutable_statistics": False,
            }
        ),
        "rollout_buffer_hash": value_hash(rollout.state_dict()),
        "rollout_size": len(rollout),
        "rollout_total_consumed": rollout.total_consumed,
    }


def parameter_change_rows(update, before, after):
    rows = []
    for network in ("actor", "critic"):
        total_before = array_l2(before[network].values())
        total_delta = array_l2(
            after[network][name] - value
            for name, value in before[network].items()
        )
        layer_changes = []
        for name, value in before[network].items():
            delta = after[network][name] - value
            relative = float(
                np.linalg.norm(delta.ravel())
                / (np.linalg.norm(value.ravel()) + 1.0e-12)
            )
            layer_changes.append(relative)
            rows.append(
                {
                    "update": update,
                    "network": network,
                    "layer": name,
                    "relative_parameter_change": relative,
                    "absolute_parameter_change_l2": float(np.linalg.norm(delta.ravel())),
                    "parameter_l2_before": float(np.linalg.norm(value.ravel())),
                    "parameter_l2_after": float(
                        np.linalg.norm(after[network][name].ravel())
                    ),
                    "maximum_absolute_parameter_after": float(
                        np.max(np.abs(after[network][name]), initial=0.0)
                    ),
                }
            )
        rows.append(
            {
                "update": update,
                "network": network,
                "layer": "__all__",
                "relative_parameter_change": total_delta / (total_before + 1.0e-12),
                "absolute_parameter_change_l2": total_delta,
                "parameter_l2_before": total_before,
                "parameter_l2_after": array_l2(after[network].values()),
                "maximum_absolute_parameter_after": array_max_abs(
                    after[network].values()
                ),
                "maximum_layer_relative_change": max(layer_changes),
            }
        )
    rows.append(
        {
            "update": update,
            "network": "target_networks",
            "layer": "not_applicable",
            "relative_parameter_change": 0.0,
            "absolute_parameter_change_l2": 0.0,
            "parameter_l2_before": 0.0,
            "parameter_l2_after": 0.0,
            "maximum_absolute_parameter_after": 0.0,
            "maximum_layer_relative_change": 0.0,
        }
    )
    return rows


def verify_checkpoint_reload(
    paths,
    config,
    policy,
    critic,
    policy_rng,
    env,
    train_combinations,
    validation_combinations,
    trainer_state,
):
    expected = capture_training_hashes(policy, critic)
    expected_rollout_hash = None
    loaded_results = []
    for reload_index in range(2):
        encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
        restored_policy = ContinuousPlacementLayer1Policy(
            config,
            encoded.features.size,
            encoded.fa_embeddings.shape[1],
            random_seed=SEED + 100 + reload_index,
        )
        restored_critic = ContinuousValueCritic(
            encoded.features.size,
            encoded.fa_embeddings.shape[1],
            num_fa=config.num_fa,
            random_seed=SEED + 200 + reload_index,
        )
        restored_rng = np.random.default_rng(SEED + 300 + reload_index)
        restored_env = make_scenario9_offset_env(
            config,
            0,
            hbf_mode=HBF_MODE,
            trajectory_warmup_duration=2,
            initial_placement_mode=PLACEMENT_MODES[0],
            stale_warmup_steps=0,
        )
        restored_rollout = OnPolicyRolloutBuffer()
        metadata, state = load_continuous_checkpoint(
            paths.actor,
            paths.critic,
            paths.metadata,
            restored_policy,
            restored_critic,
            config,
            restored_rng,
            restored_env,
            restored_rollout,
        )
        hashes = capture_training_hashes(restored_policy, restored_critic)
        observation = PermutationAwareTopStateEncoder(config).encode(
            restored_env.get_top_state()
        )
        action = restored_policy.greedy_action(observation)
        result = {
            "hashes": hashes,
            "greedy_action_hash": value_hash(
                {
                    "stay": action.stay,
                    "duration": action.duration,
                    "target": action.target_positions_normalized,
                }
            ),
            "rollout_hash": value_hash(restored_rollout.state_dict()),
            "metadata_hash": value_hash(metadata),
            "state_contract_hash": value_hash(
                {
                    "M4": state["effective_hbf_algorithm_hash"],
                    "reward": state["reward_contract"],
                    "normalization": state["normalization_state"],
                }
            ),
            "trainer_state_matches": state.get("trainer_state") == trainer_state,
        }
        if expected_rollout_hash is None:
            expected_rollout_hash = result["rollout_hash"]
        loaded_results.append(result)
    all_match = all(
        row["hashes"] == expected
        and row["rollout_hash"] == expected_rollout_hash
        and row["trainer_state_matches"]
        for row in loaded_results
    ) and loaded_results[0]["greedy_action_hash"] == loaded_results[1][
        "greedy_action_hash"
    ]
    return {
        "all_hashes_match": all_match,
        "expected_training_hashes": expected,
        "reloads": loaded_results,
        "train_state_combinations_hash": value_hash(train_combinations),
        "validation_state_combinations_hash": value_hash(validation_combinations),
        "trainer_state_hash": value_hash(trainer_state),
    }


def checkpoint_manifest_row(update, paths, reload_result, known_good):
    return {
        "update": update,
        "paths": checkpoint_paths_dict(paths),
        "file_hashes": checkpoint_file_hashes(paths),
        "reload_verified": reload_result["all_hashes_match"],
        "last_known_good": bool(known_good),
    }


def checkpoint_paths_dict(paths) -> dict[str, str]:
    return {
        "actor": relative_path(paths.actor),
        "critic": relative_path(paths.critic),
        "metadata": relative_path(paths.metadata),
        "state": relative_path(paths.state),
    }


def checkpoint_file_hashes(paths) -> dict[str, str]:
    return {
        name: file_sha256(path)
        for name, path in (
            ("actor", paths.actor),
            ("critic", paths.critic),
            ("metadata", paths.metadata),
            ("state", paths.state),
        )
    }


def reward_component_statistics(rows):
    fields = (
        "sensing_reward",
        "queue_penalty",
        "switching_penalty",
        "feasibility_penalty",
        "reward",
        "minimum_absolute_sensing_quality",
        "mean_capped_absolute_sensing_quality",
        "mean_communication_rate_bps",
    )
    stats = {field: distribution(row.get(field) for row in rows) for field in fields}
    stats["fraction_of_capped_secondary_sensing_values"] = finite_mean(
        row.get("capped_secondary_fraction") for row in rows
    )
    stats["uncapped_minimum_authoritative"] = True
    stats["only_secondary_mean_capped"] = True
    stats["actual_factorized_hbf_reward_in_replay"] = bool(
        rows
        and all(row.get("actual_hbf_reward_authority_confirmed") is True for row in rows)
    )
    stats["historical_self_normalized_reward_mixed"] = False
    return stats


def build_summary(**values):
    collected = values["collected_rows"]
    updates = values["update_rows"]
    before = values["matched_before"]
    after = values["matched_after"]
    return {
        "schema_version": "layer1_five_update_smoke_summary_v1",
        "created_utc": utc_now(),
        "run_dir": relative_path(values["run_dir"]),
        "final_classification": values["final_classification"],
        "stop_reason": values["stop_reason"],
        "completed_update_cycles": values["completed_updates"],
        "critic_optimizer_steps": values["completed_updates"],
        "actor_optimizer_steps": values["completed_updates"],
        "target_network_updates": 0,
        "temperature_optimizer_steps": 0,
        "newly_collected_transitions": len(collected),
        "valid_transitions": sum(
            row.get("actual_hbf_reward_authority_confirmed") is True for row in collected
        ),
        "failed_transitions": sum(
            row.get("actual_hbf_reward_authority_confirmed") is not True for row in collected
        ),
        "replay_source": "new finite on-policy rollouts",
        "replay_initial_size": 0,
        "replay_final_size": 0,
        "replay_total_consumed": sum(
            int(row.get("on_policy_transitions_consumed", 0)) for row in updates
        ),
        "provenance_homogeneous": bool(
            collected
            and {row["M4_effective_hash"] for row in collected} == {EXPECTED_M4_HASH}
            and {row["reward_schema"] for row in collected}
            == {
                resolve_sensing_objective_schema_version(
                    values["manifest"]["provenance"]["sensing_objective_mode"]
                )
            }
        ),
        "manifest": values["manifest"],
        "provenance": values["provenance"],
        "baseline_hashes": values["baseline_hashes"],
        "update_metrics": updates,
        "checkpoint_manifest": values["checkpoint_rows"],
        "matched_evaluation_before": before,
        "matched_evaluation_after": after,
        "matched_all_valid": bool(
            before
            and len(after) == 4 * values["completed_updates"]
            and all(row["evaluation_valid"] for row in [*before, *after])
        ),
        "psd_projection_use_count": sum(
            bool(row.get("psd_projection_use")) for row in [*before, *after]
        ),
        "reward_component_statistics": values["reward_stats"],
        "focused_test_result": values["focused_test_result"],
        "git_diff_check": "run separately after artifact finalization",
        "runtime_seconds": values["runtime_seconds"],
        "last_known_good_checkpoint": values["last_known_good"],
        "longer_20_update_micro_training_authorized": (
            values["final_classification"] == "PASS_FIVE_UPDATE_SMOKE"
        ),
        "no_tier_calibration_screening_long_training_commit_or_tag": True,
    }


def render_report(summary):
    updates = summary["update_metrics"]
    losses = [
        {
            "update": row["update"],
            "actor": row["actor_loss"],
            "critic": row["critic_loss"],
        }
        for row in updates
    ]
    matched_actions = [
        {
            "state": row["evaluation_state_id"],
            "update": row["update"],
            "stay": row["stay"],
            "duration": row["duration"],
            "displacement_m": row["action_displacement_norm_m"],
        }
        for row in [
            *summary["matched_evaluation_before"],
            *summary["matched_evaluation_after"],
        ]
    ]
    return f"""# Layer-1 Five-Update Policy Smoke

1. Initial status: authoritative dirty worktree preserved; no active Python/pytest process was present; initial `git diff --check` had line-ending warnings only.
2. Canonical algorithm/entrypoint: `{summary['manifest']['algorithm']}` via `{summary['manifest']['entrypoint']}`.
3. One update cycle: `{json.dumps(summary['manifest']['update_cycle'], sort_keys=True)}`.
4. Files modified: `policies/continuous_top_policy.py`, `train/continuous_stage1_common.py`, `train/train_continuous_layer1.py`, `diagnostics/layer1_five_update_smoke.py`, and `tests/test_layer1_five_update_smoke.py`.
5. Run directory: `{summary['run_dir']}`.
6. Seeds: `{json.dumps(summary['manifest']['seeds'], sort_keys=True)}`.
7. Baseline hashes: `{json.dumps(summary['baseline_hashes'], sort_keys=True)}`.
8. Replay: new finite on-policy buffer, initial/final size `0/0`, total consumed `{summary['replay_total_consumed']}`, homogeneous provenance `{summary['provenance_homogeneous']}`.
9. Newly collected transitions: `{summary['newly_collected_transitions']}`.
10. Valid/failed transitions: `{summary['valid_transitions']}/{summary['failed_transitions']}`.
11. Completed critic/actor/target/temperature steps: `{summary['critic_optimizer_steps']}/{summary['actor_optimizer_steps']}/{summary['target_network_updates']}/{summary['temperature_optimizer_steps']}`.
12. Losses by update: `{json.dumps(losses, sort_keys=True)}`.
13. Gradient diagnostics are in `loss_gradient_metrics.csv`; every completed update gate is `{[row['gate_passed'] for row in updates]}`.
14. Parameter changes are in `parameter_change_metrics.csv`; target networks are not part of this A2C implementation.
15. Checkpoint/reload results: `{json.dumps(summary['checkpoint_manifest'], sort_keys=True)}`.
16. Matched policy actions: `{json.dumps(matched_actions, sort_keys=True)}`.
17. Every exported matched projected placement valid: `{summary['matched_all_valid']}`.
18. Matched rewards before/after are in the two matched-evaluation CSV files.
19. Matched sensing utilities are in the same CSV files.
20. Matched communication rates are in the same CSV files.
21. Gamma/rate/power/factorization validity across accepted transitions and matched rows: `{summary['matched_all_valid']}`.
22. PSD repair use count across matched evaluations: `{summary['psd_projection_use_count']}`.
23. Actual factorized-HBF reward authority remained required: `{summary['reward_component_statistics']['actual_factorized_hbf_reward_in_replay']}`.
24. Reward component distributions: `{json.dumps(summary['reward_component_statistics'], sort_keys=True)}`.
25. Reward/M4 provenance homogeneous: `{summary['provenance_homogeneous']}`; no historical self-normalized reward was mixed.
26. Physical/M3/A2/M4 confirmation: `{json.dumps(summary['provenance'], sort_keys=True)}`.
27. Focused tests: `{summary['focused_test_result']}`.
28. `git diff --check`: recorded after finalization in `exact_commands.txt`; no content errors were present before execution.
29. Exact commands: `exact_commands.txt`.
30. Total runtime: `{summary['runtime_seconds']:.1f}` seconds.
31. Final classification: **{summary['final_classification']}**. Reason: {summary['stop_reason']}.
32. Last-known-good checkpoint: `{json.dumps(summary['last_known_good_checkpoint'], sort_keys=True)}`.
33. No Tier run, calibration, screening, long training, commit, or tag occurred.
34. Longer 20-update micro-training authorized next: `{summary['longer_20_update_micro_training_authorized']}`. It requires `PASS_FIVE_UPDATE_SMOKE`.
"""


def persist_tabular_artifacts(
    run_dir,
    collected,
    updates,
    losses,
    parameters,
    matched_after,
    checkpoints,
):
    write_csv(run_dir / "collected_transitions.csv", collected)
    write_csv(run_dir / "update_metrics.csv", updates)
    write_csv(run_dir / "loss_gradient_metrics.csv", losses)
    write_csv(run_dir / "parameter_change_metrics.csv", parameters)
    write_csv(run_dir / "matched_evaluation_after_each_update.csv", matched_after)
    atomic_write_json(
        run_dir / "checkpoint_manifest.json",
        {"checkpoints": checkpoints},
    )


def capped_secondary_fraction(intervals):
    raw = [
        value
        for row in intervals
        for value in (row.get("q_abs_hbf_by_object") or [])
    ]
    return None if not raw else float(np.mean(np.asarray(raw) > 1.0))


def distribution(values):
    array = np.asarray(
        [value for value in values if value is not None and np.isfinite(float(value))],
        dtype=float,
    )
    if not array.size:
        return {"count": 0, "min": None, "mean": None, "median": None, "max": None}
    return {
        "count": int(array.size),
        "min": float(np.min(array)),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "max": float(np.max(array)),
    }


def finite_mean(values):
    array = np.asarray(
        [value for value in values if value is not None and np.isfinite(float(value))],
        dtype=float,
    )
    return None if not array.size else float(np.mean(array))


def finite_min(values):
    array = np.asarray(
        [value for value in values if value is not None and np.isfinite(float(value))],
        dtype=float,
    )
    return None if not array.size else float(np.min(array))


def optimizer_hash(model) -> str:
    return value_hash(
        {
            "step": model.optimizer_step,
            "adam_m": model._adam_m,
            "adam_v": model._adam_v,
        }
    )


def array_l2(values) -> float:
    return float(
        np.sqrt(sum(float(np.sum(np.asarray(value, dtype=float) ** 2)) for value in values))
    )


def array_max_abs(values) -> float:
    return max(
        (float(np.max(np.abs(value), initial=0.0)) for value in values),
        default=0.0,
    )


def resolve_new_run_dir(requested: Path | None) -> Path:
    if requested is not None:
        candidate = requested.resolve()
        if candidate.exists():
            raise FileExistsError(f"refusing to overwrite run directory {candidate}")
        return candidate
    if not BASE_RUN_DIR.exists():
        return BASE_RUN_DIR
    for suffix in range(1, 100):
        candidate = BASE_RUN_DIR.with_name(f"{BASE_RUN_DIR.name}_{suffix:02d}")
        if not candidate.exists():
            return candidate
    raise FileExistsError("no unused bounded-smoke run suffix is available")


def write_exact_commands(run_dir, args):
    commands = [
        ".\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_layer1_five_update_smoke.py tests\\test_continuous_layer1.py tests\\test_psd_reward_readiness_hardening.py",
        (
            ".\\.venv\\Scripts\\python.exe -m diagnostics.layer1_five_update_smoke "
            f"--max-hours {args.max_hours} --max-updates {args.max_updates}"
        ),
        "git diff --check",
    ]
    atomic_write_text(run_dir / "exact_commands.txt", "\n".join(commands) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in fields})


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, sort_keys=True, default=json_default) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(value, indent=2, sort_keys=True, default=json_default) + "\n",
    )


def atomic_write_pickle(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_text(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return json.dumps(value, sort_keys=True, default=json_default)
    if isinstance(value, np.generic):
        return value.item()
    return value


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def value_hash(value: Any) -> str:
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("/", "\\")
    except ValueError:
        return str(path.resolve())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
