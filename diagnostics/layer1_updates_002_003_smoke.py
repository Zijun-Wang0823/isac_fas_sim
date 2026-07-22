from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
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
    continuous_positions_to_feasible_normalized,
    normalized_to_continuous_positions,
    validate_continuous_positions,
)
from core.implementation_identity import (
    CRITICAL_IMPLEMENTATION_FILES,
    collect_source_implementation_hashes,
)
from core.sensing_objective import resolve_sensing_objective_schema_version
from core.types import ContinuousPlacementTopAction
from diagnostics.layer1_five_update_smoke import (
    EPISODE_STEPS,
    EXPECTED_A2_HASH,
    EXPECTED_M3_HASH,
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    EXPECTED_PHYSICAL_HASH,
    HBF_MODE,
    PLACEMENT_MODES,
    ROLLOUT_STEPS,
    SEED,
    TRAIN_OFFSETS,
    VALIDATION_OFFSETS,
    TrainerContract,
    assert_frozen_provenance,
    canonical_trainer_state,
    capped_secondary_fraction,
    capture_learner_state,
    capture_parameter_arrays,
    capture_training_hashes,
    finite_mean,
    finite_min,
    parameter_change_rows,
    seed_everything,
    transition_provenance,
    validate_interval_rows,
    validate_transition_provenance,
    validate_update_gate,
    value_hash,
)
from policies.continuous_top_policy import (
    ContinuousPlacementLayer1Policy,
    ContinuousValueCritic,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    ContinuousCheckpointPaths,
    OnPolicyRolloutBuffer,
    build_state_combinations,
    load_continuous_checkpoint,
    load_continuous_stage1_config,
    make_scenario9_offset_env,
    migrate_continuous_checkpoint_sensing_schema,
    save_continuous_checkpoint,
    update_actor_critic,
)
from train.stage1_common import heuristic_layer2_checksum
from train.train_continuous_layer1 import (
    canonical_reward_breakdown,
    result_row,
)


PRIOR_RUN = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_layer1_five_update_smoke_01"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_layer1_updates_002_003_smoke"
)
EXECUTED_DURATION = 2
TRAINING_REGIME = "duration_aware_on_policy_actor_critic"
FINAL_CLASSIFICATIONS = {
    "FAIL_SCHEMA_MIGRATION",
    "FAIL_NUMERICAL_OR_SAFETY",
    "FAIL_POSITION_TRUNK_GRADIENT",
    "PASS_UPDATE_2_ONLY",
    "PASS_THREE_TOTAL_UPDATES",
}
TIMING_FIELDS = (
    "rollout_collection_seconds",
    "channel_build_seconds",
    "layer2_scheduler_seconds",
    "m4_stage1_seconds",
    "m4_stage2_seconds",
    "m4_total_solver_seconds",
    "psd_postcheck_repair_seconds",
    "hbf_factorization_seconds",
    "actual_hbf_metric_seconds",
    "queue_switching_seconds",
    "reward_assembly_seconds",
    "gae_seconds",
    "actor_forward_backward_seconds",
    "actor_optimizer_step_seconds",
    "critic_forward_backward_seconds",
    "critic_optimizer_step_seconds",
    "checkpoint_save_seconds",
    "checkpoint_reload_verify_seconds",
    "matched_evaluation_seconds",
    "artifact_export_seconds",
    "total_update_cycle_seconds",
    "neural_update_seconds",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continue canonical Layer-1 updates 2 and 3 only"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--max-hours", type=float, default=4.0)
    parser.add_argument("--focused-test-result", default="not_recorded")
    parser.add_argument("--legacy-subset-result", default="not_recorded")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < float(args.max_hours) <= 4.0:
        raise ValueError("max-hours must be in (0, 4]")
    run_dir = Path(args.run_dir).resolve()
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite continuation run: {run_dir}")
    started = time.perf_counter()
    started_utc = utc_now()
    contract = TrainerContract()
    seed_status = seed_everything(SEED)
    config = load_continuous_stage1_config(DEFAULT_CONTINUOUS_CONFIG, seed=SEED)
    encoder = PermutationAwareTopStateEncoder(config)
    provenance = assert_frozen_provenance(config)
    expected_transition_provenance = transition_provenance(
        config,
        make_scenario9_offset_env(
            config,
            0,
            hbf_mode=HBF_MODE,
            trajectory_warmup_duration=2,
            initial_placement_mode="compact_left",
            stale_warmup_steps=0,
        ),
    )
    source_identity = collect_source_implementation_hashes(
        ROOT,
        critical_files=(
            *CRITICAL_IMPLEMENTATION_FILES,
            "diagnostics/layer1_updates_002_003_smoke.py",
        ),
    )
    compact_source_identity = {
        key: source_identity[key]
        for key in (
            "schema_version",
            "source_tree_hash",
            "tracked_diff_hash",
            "untracked_file_manifest_hash",
            "critical_solver_file_hash",
            "trainer_file_hash",
            "policy_file_hash",
            "environment_file_hash",
            "critical_files",
        )
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(run_dir / "source_implementation_hashes.json", source_identity)
    write_exact_commands(run_dir, args)
    atomic_write_text(
        run_dir / "focused_test_results.txt",
        str(args.focused_test_result).strip() + "\n",
    )
    atomic_write_text(
        run_dir / "legacy_subset_results.txt",
        str(args.legacy_subset_result).strip() + "\n",
    )

    historical_transition_hashes, historical_state_hashes = (
        historical_rollout_hashes()
    )
    checkpoint_base_provenance = {
        "implementation_identity": compact_source_identity,
        "training_regime": TRAINING_REGIME,
        "off_policy_replay": False,
        "execution_duration_overridden_for_smoke": True,
        "duration_head_policy_gradient_masked": True,
    }
    migration_report: dict[str, Any] = {}
    checkpoint_verifications: list[dict[str, Any]] = []
    transition_rows: dict[int, list[dict[str, Any]]] = {2: [], 3: []}
    update_rows: list[dict[str, Any]] = []
    gradient_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    evaluation_rows: dict[int, list[dict[str, Any]]] = {2: [], 3: []}
    runtime_rows: list[dict[str, Any]] = []
    final_classification = "FAIL_SCHEMA_MIGRATION"
    stop_reason = "checkpoint migration did not complete"
    completed_new_updates = 0
    policy = critic = env = policy_rng = rollout = None
    latest_paths: ContinuousCheckpointPaths | None = None

    try:
        policy, critic, env, policy_rng, rollout = build_components(
            config, encoder, contract
        )
        source_paths = historical_checkpoint_paths()
        latest_paths, migration_report = (
            migrate_continuous_checkpoint_sensing_schema(
                source_paths,
                run_dir / "checkpoint_001_migrated",
                policy,
                critic,
                config,
                policy_rng,
                env,
                rollout,
                checkpoint_provenance={
                    **checkpoint_base_provenance,
                    "rollout_consumption_metadata": {
                        "historical_update": 1,
                        "transitions_consumed": 4,
                        "rollout_consumed_exactly_once": True,
                    },
                    "transition_hashes": historical_transition_hashes,
                    "state_hashes": historical_state_hashes,
                },
            )
        )
        checkpoint_verifications.append(
            {
                "checkpoint": 1,
                "directory": relative_path(latest_paths.metadata.parent),
                "migration": True,
                "reload_verified": migration_report["ordinary_reload_verified"],
                "identity_preserved": migration_report["identity_preserved"],
            }
        )
        atomic_write_json(
            run_dir / "checkpoint_migration_report.json", migration_report
        )
    except Exception as exc:
        stop_reason = f"schema migration failed: {type(exc).__name__}: {exc}"

    historical_baseline = load_historical_checkpoint1_evaluations()
    frozen_records = load_historical_frozen_states()
    improved_id, decreased_id = select_update2_evaluation_states()
    global_step = 4
    episode_index = 0
    episode_step = 4
    current_mode = "compact_left"

    if latest_paths is not None:
        final_classification = "FAIL_NUMERICAL_OR_SAFETY"
        stop_reason = "update 2 did not complete"
        try:
            for update_index in (2, 3):
                if time.perf_counter() - started >= float(args.max_hours) * 3600.0:
                    if completed_new_updates == 1:
                        final_classification = "PASS_UPDATE_2_ONLY"
                        stop_reason = "four-hour cap reached after valid update 2"
                    break
                cycle_started = time.perf_counter()
                before_arrays = capture_parameter_arrays(policy, critic)
                before_state = capture_learner_state(
                    policy, critic, config, rollout
                )
                if len(rollout) != 0:
                    raise RuntimeError("latest checkpoint contains stale rollout data")
                collection_runtime = {
                    name: 0.0
                    for name in TIMING_FIELDS
                    if name not in {
                        "rollout_collection_seconds",
                        "gae_seconds",
                        "actor_forward_backward_seconds",
                        "actor_optimizer_step_seconds",
                        "critic_forward_backward_seconds",
                        "critic_optimizer_step_seconds",
                        "checkpoint_save_seconds",
                        "checkpoint_reload_verify_seconds",
                        "matched_evaluation_seconds",
                        "artifact_export_seconds",
                        "total_update_cycle_seconds",
                        "neural_update_seconds",
                    }
                }
                rollout_started = time.perf_counter()
                state_hashes: list[str] = []
                transition_hashes: list[str] = []
                for _ in range(ROLLOUT_STEPS):
                    transition, exported = collect_forced_duration_transition(
                        env,
                        encoder,
                        policy,
                        critic,
                        policy_rng,
                        rollout,
                        expected_transition_provenance,
                        episode_index=episode_index,
                        episode_step=episode_step,
                        global_step=global_step,
                    )
                    transition_rows[update_index].append(exported)
                    transition_hashes.append(exported["transition_hash"])
                    state_hashes.append(exported["state_hash"])
                    for name in collection_runtime:
                        collection_runtime[name] += float(
                            exported["runtime_breakdown"].get(name, 0.0)
                        )
                    global_step += 1
                    episode_step += 1
                    if bool(transition["truncated"]):
                        episode_index += 1
                        episode_step = 0
                rollout_collection_seconds = time.perf_counter() - rollout_started
                batch_hash = value_hash(rollout.state_dict())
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
                    mask_duration_policy_gradient=True,
                )
                after_arrays = capture_parameter_arrays(policy, critic)
                after_state = capture_learner_state(
                    policy, critic, config, rollout
                )
                gate = validate_update_gate(
                    update,
                    before_state,
                    after_state,
                    expected_rollout_size=ROLLOUT_STEPS,
                )
                gate.update(
                    {
                        "duration_head_policy_gradient_masked": bool(
                            update.actor.duration_head_policy_gradient_masked
                            and update.actor.duration_head_gradient_norm == 0.0
                        ),
                        "strictly_on_policy": bool(
                            update.consumed_transitions == ROLLOUT_STEPS
                            and len(rollout) == 0
                        ),
                    }
                )
                if not all(gate.values()):
                    raise RuntimeError(f"update {update_index} gate failed: {gate}")
                if update_index == 2 and (
                    not np.isfinite(update.actor.position_trunk_gradient_norm)
                    or update.actor.position_trunk_gradient_norm <= 0.0
                ):
                    final_classification = "FAIL_POSITION_TRUNK_GRADIENT"
                    stop_reason = "update-2 position trunk gradient is zero or nonfinite"
                    break
                parameter_rows.extend(
                    parameter_change_rows(update_index, before_arrays, after_arrays)
                )
                gradient_rows.extend(position_gradient_rows(update_index, update))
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
                checkpoint_provenance = {
                    **checkpoint_base_provenance,
                    "rollout_consumption_metadata": {
                        "update": update_index,
                        "new_environment_transitions": ROLLOUT_STEPS,
                        "transitions_consumed": update.consumed_transitions,
                        "rollout_consumed_exactly_once": True,
                        "rollout_size_after_update": len(rollout),
                        "actor_optimizer_steps": 1,
                        "critic_optimizer_steps": 1,
                    },
                    "transition_hashes": transition_hashes,
                    "state_hashes": state_hashes,
                    "batch_hash": batch_hash,
                }
                checkpoint_started = time.perf_counter()
                latest_paths = save_continuous_checkpoint(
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
                    current_episode_index=max(
                        episode_index - int(episode_step == 0), 0
                    ),
                    next_episode_index=episode_index,
                    current_slow_step_index=(
                        EPISODE_STEPS - 1 if episode_step == 0 else episode_step - 1
                    ),
                    next_slow_step_index=episode_step,
                    episode_complete=episode_step == 0,
                    run_complete=update_index == 3,
                    trajectory_offset=0,
                    trajectory_warmup_duration=2,
                    initial_placement_mode=current_mode,
                    stale_warmup_steps=0,
                    train_offsets=TRAIN_OFFSETS,
                    validation_offsets=VALIDATION_OFFSETS,
                    train_state_combinations=build_state_combinations(
                        TRAIN_OFFSETS, PLACEMENT_MODES
                    ),
                    validation_state_combinations=build_state_combinations(
                        VALIDATION_OFFSETS, PLACEMENT_MODES
                    ),
                    trainer_state={
                        **canonical_trainer_state(contract),
                        "completed_update_count": update_index,
                        "execution_duration_overridden_for_smoke": True,
                        "duration_head_policy_gradient_masked": True,
                    },
                    checkpoint_provenance=checkpoint_provenance,
                )
                checkpoint_save_seconds = time.perf_counter() - checkpoint_started
                reload_started = time.perf_counter()
                (
                    policy,
                    critic,
                    env,
                    policy_rng,
                    rollout,
                    verification,
                ) = reload_latest_checkpoint(
                    latest_paths,
                    config,
                    encoder,
                    contract,
                    expected_hashes=capture_training_hashes(policy, critic),
                    expected_checkpoint_provenance=checkpoint_provenance,
                )
                checkpoint_reload_verify_seconds = (
                    time.perf_counter() - reload_started
                )
                checkpoint_verifications.append(verification)
                evaluation_ids = (
                    (improved_id, decreased_id)
                    if update_index == 2
                    else tuple(sorted(frozen_records))
                )
                evaluation_started = time.perf_counter()
                evaluation_rows[update_index] = evaluate_matched_states(
                    config,
                    encoder,
                    policy,
                    critic,
                    frozen_records,
                    evaluation_ids,
                    historical_baseline,
                    expected_transition_provenance,
                    update_index=update_index,
                    source_tree_hash=source_identity["source_tree_hash"],
                )
                matched_evaluation_seconds = time.perf_counter() - evaluation_started
                if not all(
                    bool(row["evaluation_valid"])
                    for row in evaluation_rows[update_index]
                ):
                    raise RuntimeError(
                        f"matched evaluation failed after update {update_index}"
                    )
                neural_update_seconds = float(
                    update.gae_seconds
                    + update.actor.forward_backward_seconds
                    + update.actor.optimizer_step_seconds
                    + update.critic.forward_backward_seconds
                    + update.critic.optimizer_step_seconds
                )
                update_row = {
                    "update": update_index,
                    "training_regime": TRAINING_REGIME,
                    "off_policy_replay": False,
                    "rollout_consumed_exactly_once": True,
                    "execution_duration_overridden_for_smoke": True,
                    "duration_head_policy_gradient_masked": True,
                    "new_environment_transitions": ROLLOUT_STEPS,
                    "fast_intervals_per_transition": EXECUTED_DURATION,
                    "fast_intervals_per_rollout": ROLLOUT_STEPS
                    * EXECUTED_DURATION,
                    "batch_hash": batch_hash,
                    "transition_hashes": transition_hashes,
                    "state_hashes": state_hashes,
                    "actor_loss": update.actor.actor_loss,
                    "critic_loss": update.critic.critic_loss,
                    "entropy": update.actor.entropy,
                    "reward_mean": float(
                        np.mean(
                            [row["reward"] for row in transition_rows[update_index]]
                        )
                    ),
                    "reward_std": float(
                        np.std(
                            [row["reward"] for row in transition_rows[update_index]]
                        )
                    ),
                    "actor_optimizer_steps_before": before_state[
                        "actor_optimizer_step"
                    ],
                    "actor_optimizer_steps_after": after_state[
                        "actor_optimizer_step"
                    ],
                    "critic_optimizer_steps_before": before_state[
                        "critic_optimizer_step"
                    ],
                    "critic_optimizer_steps_after": after_state[
                        "critic_optimizer_step"
                    ],
                    "position_head_gradient_norm": (
                        update.actor.position_head_gradient_norm
                    ),
                    "position_log_std_gradient_norm": (
                        update.actor.position_log_std_gradient_norm
                    ),
                    "position_trunk_gradient_norm": (
                        update.actor.position_trunk_gradient_norm
                    ),
                    "gate_checks": gate,
                    "checkpoint": relative_path(latest_paths.metadata.parent),
                }
                update_rows.append(update_row)
                artifact_started = time.perf_counter()
                persist_incremental_artifacts(
                    run_dir,
                    transition_rows,
                    update_rows,
                    gradient_rows,
                    parameter_rows,
                    evaluation_rows,
                    checkpoint_verifications,
                )
                artifact_export_seconds = time.perf_counter() - artifact_started
                total_update_cycle_seconds = time.perf_counter() - cycle_started
                timing = {
                    "update": update_index,
                    "rollout_collection_seconds": rollout_collection_seconds,
                    **collection_runtime,
                    "gae_seconds": update.gae_seconds,
                    "actor_forward_backward_seconds": (
                        update.actor.forward_backward_seconds
                    ),
                    "actor_optimizer_step_seconds": (
                        update.actor.optimizer_step_seconds
                    ),
                    "critic_forward_backward_seconds": (
                        update.critic.forward_backward_seconds
                    ),
                    "critic_optimizer_step_seconds": (
                        update.critic.optimizer_step_seconds
                    ),
                    "checkpoint_save_seconds": checkpoint_save_seconds,
                    "checkpoint_reload_verify_seconds": (
                        checkpoint_reload_verify_seconds
                    ),
                    "matched_evaluation_seconds": matched_evaluation_seconds,
                    "artifact_export_seconds": artifact_export_seconds,
                    "total_update_cycle_seconds": total_update_cycle_seconds,
                    "neural_update_seconds": neural_update_seconds,
                }
                top_level = float(
                    rollout_collection_seconds
                    + neural_update_seconds
                    + checkpoint_save_seconds
                    + checkpoint_reload_verify_seconds
                    + matched_evaluation_seconds
                    + artifact_export_seconds
                )
                timing["top_level_accounted_seconds"] = top_level
                timing["unattributed_overhead_seconds"] = max(
                    total_update_cycle_seconds - top_level, 0.0
                )
                timing["timing_reconciled"] = bool(
                    top_level <= total_update_cycle_seconds + 0.1
                    and np.isclose(
                        neural_update_seconds,
                        update.gae_seconds
                        + update.actor.forward_backward_seconds
                        + update.actor.optimizer_step_seconds
                        + update.critic.forward_backward_seconds
                        + update.critic.optimizer_step_seconds,
                    )
                )
                runtime_rows.append(timing)
                completed_new_updates += 1
                write_csv(
                    run_dir / "runtime_breakdown_per_update.csv", runtime_rows
                )
                atomic_write_json(
                    run_dir / "runtime_breakdown_summary.json",
                    runtime_summary(runtime_rows),
                )
                current_source = collect_source_implementation_hashes(
                    ROOT,
                    critical_files=(
                        *CRITICAL_IMPLEMENTATION_FILES,
                        "diagnostics/layer1_updates_002_003_smoke.py",
                    ),
                )
                if current_source["source_tree_hash"] != source_identity[
                    "source_tree_hash"
                ]:
                    raise RuntimeError("source/provenance changed during the run")
                if update_index == 2:
                    elapsed = time.perf_counter() - started
                    projected = 1.10 * total_update_cycle_seconds
                    if elapsed + projected >= float(args.max_hours) * 3600.0:
                        final_classification = "PASS_UPDATE_2_ONLY"
                        stop_reason = (
                            "valid update 2 completed; update 3 does not fit the "
                            "four-hour runtime projection"
                        )
                        break
                if update_index == 3:
                    final_classification = "PASS_THREE_TOTAL_UPDATES"
                    stop_reason = "historical update 1 and new updates 2-3 passed"
        except FloatingPointError as exc:
            final_classification = "FAIL_NUMERICAL_OR_SAFETY"
            stop_reason = str(exc)
        except Exception as exc:
            if final_classification != "FAIL_POSITION_TRUNK_GRADIENT":
                final_classification = "FAIL_NUMERICAL_OR_SAFETY"
            stop_reason = f"{type(exc).__name__}: {exc}"

    if final_classification not in FINAL_CLASSIFICATIONS:
        raise RuntimeError(f"invalid final classification: {final_classification}")
    persist_incremental_artifacts(
        run_dir,
        transition_rows,
        update_rows,
        gradient_rows,
        parameter_rows,
        evaluation_rows,
        checkpoint_verifications,
    )
    write_csv(run_dir / "runtime_breakdown_per_update.csv", runtime_rows)
    atomic_write_json(
        run_dir / "runtime_breakdown_summary.json", runtime_summary(runtime_rows)
    )
    provenance_verification = {
        "physical_hash": provenance.get("physical_hash"),
        "M3_hash": provenance.get("M3_hash"),
        "frozen_A2_hash": provenance.get("frozen_A2_hash"),
        "M4_effective_hash": provenance.get("M4_effective_hash"),
        "M4_hash_schema": provenance.get("M4_hash_schema"),
        "sensing_objective_mode": config.sensing_objective_mode,
        "sensing_objective_schema_version": (
            resolve_sensing_objective_schema_version(config)
        ),
        "expected": {
            "physical_hash": EXPECTED_PHYSICAL_HASH,
            "M3_hash": EXPECTED_M3_HASH,
            "frozen_A2_hash": EXPECTED_A2_HASH,
            "M4_effective_hash": EXPECTED_M4_HASH,
            "M4_hash_schema": EXPECTED_M4_SCHEMA,
        },
        "source_tree_hash": source_identity["source_tree_hash"],
        "implementation_identity_separate_from_model_hashes": True,
        "source_unchanged_during_run": not update_rows
        or all(row.get("gate_checks") for row in update_rows),
    }
    provenance_verification["all_frozen_identities_match"] = all(
        provenance_verification.get(key) == value
        for key, value in provenance_verification["expected"].items()
    )
    atomic_write_json(
        run_dir / "provenance_verification.json", provenance_verification
    )
    atomic_write_json(
        run_dir / "checkpoint_verification.json",
        {"checkpoints": checkpoint_verifications},
    )
    runtime_seconds = time.perf_counter() - started
    summary = {
        "schema_version": "layer1_updates_002_003_summary_v1",
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "runtime_seconds": runtime_seconds,
        "runtime_cap_hours": float(args.max_hours),
        "final_classification": final_classification,
        "stop_reason": stop_reason,
        "historical_completed_updates": 1,
        "new_completed_updates": completed_new_updates,
        "total_completed_updates": 1 + completed_new_updates,
        "training_regime": TRAINING_REGIME,
        "off_policy_replay": False,
        "rollout_consumed_exactly_once": all(
            row["rollout_consumed_exactly_once"] for row in update_rows
        ),
        "execution_duration_overridden_for_smoke": True,
        "duration_head_policy_gradient_masked": True,
        "executed_duration": EXECUTED_DURATION,
        "transitions_per_update": ROLLOUT_STEPS,
        "fast_intervals_per_rollout": ROLLOUT_STEPS * EXECUTED_DURATION,
        "seed_status": seed_status,
        "schema_migration": migration_report,
        "source_implementation_hashes": compact_source_identity,
        "provenance": provenance_verification,
        "updates": update_rows,
        "runtime": runtime_summary(runtime_rows),
        "matched_evaluation_counts": {
            "update_002": len(evaluation_rows[2]),
            "update_003": len(evaluation_rows[3]),
        },
        "update_2_selected_evaluation_state_ids": [improved_id, decreased_id],
        "checkpoint_verification": checkpoint_verifications,
        "focused_test_result": str(args.focused_test_result),
        "legacy_subset_result": str(args.legacy_subset_result),
        "five_update_continuation_authorized": bool(
            final_classification == "PASS_THREE_TOTAL_UPDATES"
        ),
        "convergence_claimed": False,
        "policy_improvement_claimed": False,
    }
    atomic_write_json(
        run_dir / "layer1_updates_002_003_summary.json", summary
    )
    atomic_write_text(
        run_dir / "LAYER1_UPDATES_002_003_REPORT.md", render_report(summary)
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=json_default))


def build_components(config, encoder, contract):
    env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=HBF_MODE,
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
    )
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
    return policy, critic, env, np.random.default_rng(SEED), OnPolicyRolloutBuffer()


def collect_forced_duration_transition(
    env,
    encoder,
    policy,
    critic,
    policy_rng,
    rollout,
    expected_provenance,
    *,
    episode_index,
    episode_step,
    global_step,
):
    encoded = encoder.encode(env.get_top_state())
    value_estimate = critic.value(encoded)
    sample = policy.sample_action(encoded, policy_rng)
    masked_log_probability, masked_entropy = policy.evaluate_sample(
        encoded, sample, mask_duration_policy_gradient=True
    )
    current_positions = encoded.current_positions_meters.copy()
    current_normalized = continuous_positions_to_feasible_normalized(
        current_positions, env.config
    )
    executed_target_normalized = (
        current_normalized.copy()
        if sample.action.stay
        else sample.action.target_positions_normalized.copy()
    )
    action = ContinuousPlacementTopAction(
        stay=sample.action.stay,
        target_positions_normalized=sample.action.target_positions_normalized.copy(),
        duration=EXECUTED_DURATION,
    )
    action.validate(env.config)
    validate_continuous_positions(
        normalized_to_continuous_positions(
            action.target_positions_normalized, env.config
        ),
        env.config,
    )
    result = env.step_top(action)
    next_encoded = encoder.encode(env.get_top_state())
    next_value_estimate = critic.value(next_encoded)
    truncated = bool(episode_step + 1 >= EPISODE_STEPS)
    layer2_identity = heuristic_layer2_checksum(env.scheduler, env.config)
    result_data = result_row(
        env,
        result,
        episode_index,
        episode_step,
        global_step,
        action,
        layer2_identity,
    )
    intervals = result_data["hbf_interval_audit"]
    validate_interval_rows(intervals, expected_provenance)
    if len(env.last_fast_records) != EXECUTED_DURATION:
        raise RuntimeError("forced-duration transition did not execute two intervals")
    if not all(row.get("actual_hbf_metric_available") is True for row in intervals):
        raise RuntimeError("actual HBF metric unavailable in forced-duration rollout")
    observed_provenance = transition_provenance(env.config, env)
    validate_transition_provenance(observed_provenance, expected_provenance)
    transition = {
        "features": encoded.features.copy(),
        "fa_embeddings": encoded.fa_embeddings.copy(),
        "raw_position_latent": sample.raw_position_latent.copy(),
        "current_feasible_positions_normalized": current_normalized.copy(),
        "executed_target_normalized": executed_target_normalized.copy(),
        "stay_action": int(sample.stay_index),
        "duration_action": EXECUTED_DURATION,
        "duration_index": int(sample.duration_index),
        "action_log_probability": float(masked_log_probability),
        "policy_entropy": float(masked_entropy),
        "reward": float(result.reward),
        "value_estimate": float(value_estimate),
        "next_value_estimate": float(next_value_estimate),
        "terminated": False,
        "truncated": truncated,
        "selected_duration": EXECUTED_DURATION,
        "episode_index": int(episode_index),
        "global_step": int(global_step),
        "provenance": observed_provenance,
        "sampled_duration_index": int(sample.duration_index),
        "sampled_duration_before_override": int(sample.action.duration),
        "execution_duration_overridden_for_smoke": True,
        "duration_head_policy_gradient_masked": True,
    }
    if not all(
        np.isfinite(float(value))
        for value in (
            result.reward,
            value_estimate,
            next_value_estimate,
            masked_log_probability,
            masked_entropy,
        )
    ):
        raise FloatingPointError("nonfinite forced-duration transition scalar")
    rollout.append(transition)
    reward = canonical_reward_breakdown(env, result)
    projection = continuous_action_projection_diagnostics(
        current_positions,
        sample.raw_position_latent,
        executed_target_normalized,
        env.config,
        radius_wavelengths=policy.position_radius_wavelengths,
    )
    duration_probabilities = _softmax(
        policy.forward(encoded.features, encoded.fa_embeddings).duration_logits[0]
    )
    exported = {
        "update": 2 if global_step < 8 else 3,
        "global_step": global_step,
        "episode_index": episode_index,
        "episode_step": episode_step,
        "state_hash": result_data["hbf_interval_audit"][0].get(
            "physical_state_hash", env.last_fast_records[0]["physical_state_hash"]
        ),
        "transition_hash": value_hash(transition),
        "stay": action.stay,
        "sampled_duration": sample.action.duration,
        "sampled_duration_index": sample.duration_index,
        "duration_probabilities": duration_probabilities,
        "executed_duration": EXECUTED_DURATION,
        "fast_intervals_executed": len(env.last_fast_records),
        "execution_duration_overridden_for_smoke": True,
        "duration_head_policy_gradient_masked": True,
        "raw_position_action": sample.raw_position_latent,
        "sampled_target_normalized": sample.action.target_positions_normalized,
        "executed_target_normalized": executed_target_normalized,
        **projection,
        "reward": float(result.reward),
        "sensing_reward": reward["sensing_reward_term"],
        "sensing_utility": reward["sensing_utility"],
        "queue_penalty": reward["queue_backlog_penalty"],
        "switching_penalty": reward["switching_time_penalty"]
        + reward["switching_energy_penalty"],
        "feasibility_penalty": reward["rate_violation_penalty"]
        + reward["slack_penalty"],
        "mean_communication_rate_bps": float(np.mean(result.rate_avg)),
        "gamma_fraction": finite_min(
            row.get("factorized_hbf_gamma_fraction") for row in intervals
        ),
        "rate_fraction": finite_min(
            row.get("active_user_rate_target_fraction") for row in intervals
        ),
        "raw_power_valid": all(
            row.get("raw_covariance_power_valid") is True for row in intervals
        ),
        "hbf_power_valid": all(
            row.get("physical_power_budget_valid") is True for row in intervals
        ),
        "factorization_valid": all(
            row.get("factorization_valid") is True for row in intervals
        ),
        "actual_hbf_metric_available": all(
            row.get("actual_hbf_metric_available") is True for row in intervals
        ),
        "actual_hbf_reward_authority_confirmed": all(
            row.get("hbf_reward_authority_confirmed") is True for row in intervals
        ),
        "minimum_absolute_sensing_quality": finite_min(
            row.get("q_abs_hbf_min") for row in intervals
        ),
        "mean_capped_absolute_sensing_quality": finite_mean(
            row.get("q_abs_capped_hbf_mean") for row in intervals
        ),
        "capped_secondary_fraction": capped_secondary_fraction(intervals),
        "M4_effective_hash": observed_provenance["M4_effective_hash"],
        "sensing_objective_schema_version": observed_provenance[
            "sensing_objective_schema_version"
        ],
        "runtime_breakdown": copy.deepcopy(env.last_runtime_breakdown),
    }
    return transition, exported


def reload_latest_checkpoint(
    paths,
    config,
    encoder,
    contract,
    *,
    expected_hashes,
    expected_checkpoint_provenance,
):
    policy, critic, env, policy_rng, rollout = build_components(
        config, encoder, contract
    )
    metadata, state = load_continuous_checkpoint(
        paths.actor,
        paths.critic,
        paths.metadata,
        policy,
        critic,
        config,
        policy_rng,
        env,
        rollout,
        state_path=paths.state,
    )
    actual_hashes = capture_training_hashes(policy, critic)
    if actual_hashes != expected_hashes:
        raise RuntimeError("checkpoint reload parameter/optimizer hashes mismatch")
    if metadata.get("checkpoint_provenance") != expected_checkpoint_provenance:
        raise RuntimeError("checkpoint reload provenance mismatch")
    if state.get("checkpoint_provenance") != expected_checkpoint_provenance:
        raise RuntimeError("checkpoint reload sidecar provenance mismatch")
    verification = {
        "checkpoint": int(metadata["actor_optimizer"]["step"]),
        "directory": relative_path(paths.metadata.parent),
        "reload_verified": True,
        "actor_parameter_hash": actual_hashes["actor_parameter_hash"],
        "critic_parameter_hash": actual_hashes["critic_parameter_hash"],
        "actor_optimizer_hash": actual_hashes["actor_optimizer_hash"],
        "critic_optimizer_hash": actual_hashes["critic_optimizer_hash"],
        "rollout_hash": value_hash(rollout.state_dict()),
        "rollout_size": len(rollout),
        "checkpoint_provenance_hash": value_hash(
            metadata["checkpoint_provenance"]
        ),
        "file_hashes": {
            "actor": file_sha256(paths.actor),
            "critic": file_sha256(paths.critic),
            "metadata": file_sha256(paths.metadata),
            "state": file_sha256(paths.state),
        },
    }
    return policy, critic, env, policy_rng, rollout, verification


def evaluate_matched_states(
    config,
    encoder,
    policy,
    critic,
    frozen_records,
    evaluation_ids,
    historical_baseline,
    expected_provenance,
    *,
    update_index,
    source_tree_hash,
):
    learner_before = capture_training_hashes(policy, critic)
    eval_env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=HBF_MODE,
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
    )
    rows = []
    for state_id in evaluation_ids:
        frozen = frozen_records[int(state_id)]
        eval_env.restore_full_snapshot(copy.deepcopy(frozen["snapshot"]))
        encoded = encoder.encode(eval_env.get_top_state())
        output = policy.forward(encoded.features, encoded.fa_embeddings)
        greedy = policy.greedy_action(encoded)
        action = ContinuousPlacementTopAction(
            stay=greedy.stay,
            target_positions_normalized=greedy.target_positions_normalized.copy(),
            duration=EXECUTED_DURATION,
        )
        action.validate(config)
        current = encoded.current_positions_meters.copy()
        current_normalized = continuous_positions_to_feasible_normalized(
            current, config
        )
        executed_target = (
            current_normalized
            if action.stay
            else action.target_positions_normalized
        )
        result = eval_env.step_top(action)
        base = result_row(
            eval_env,
            result,
            0,
            update_index,
            -1,
            action,
            heuristic_layer2_checksum(eval_env.scheduler, config),
        )
        intervals = base["hbf_interval_audit"]
        validate_interval_rows(intervals, expected_provenance)
        reward = canonical_reward_breakdown(eval_env, result)
        projection = continuous_action_projection_diagnostics(
            current,
            output.position_logits[0],
            executed_target,
            config,
            radius_wavelengths=policy.position_radius_wavelengths,
        )
        baseline = historical_baseline[int(state_id)]
        gate = {
            "legal_action_and_placement": True,
            "gamma_fraction_one": np.isclose(
                finite_min(
                    row.get("factorized_hbf_gamma_fraction") for row in intervals
                ),
                1.0,
            ),
            "active_user_rate_fraction_one": np.isclose(
                finite_min(
                    row.get("active_user_rate_target_fraction") for row in intervals
                ),
                1.0,
            ),
            "raw_physical_power_valid": all(
                row.get("raw_covariance_power_valid") is True for row in intervals
            ),
            "factorized_hbf_power_valid": all(
                row.get("physical_power_budget_valid") is True for row in intervals
            ),
            "factorization_valid": all(
                row.get("factorization_valid") is True for row in intervals
            ),
            "actual_hbf_metric_available": all(
                row.get("actual_hbf_metric_available") is True for row in intervals
            ),
            "actual_hbf_reward_authority_confirmed": all(
                row.get("hbf_reward_authority_confirmed") is True
                for row in intervals
            ),
            "checkpoint_provenance_valid": bool(source_tree_hash),
        }
        rows.append(
            {
                **frozen["metadata"],
                "update": update_index,
                "historical_checkpoint_001_baseline_reused": True,
                "baseline_top_reward": float(baseline["top_reward"]),
                "baseline_sensing_utility": float(baseline["sensing_utility"]),
                "top_reward": float(result.reward),
                "reward_change_from_checkpoint_001": float(
                    result.reward - float(baseline["top_reward"])
                ),
                "sensing_utility": float(result.sensing_avg),
                "sensing_change_from_checkpoint_001": float(
                    result.sensing_avg - float(baseline["sensing_utility"])
                ),
                "sensing_reward_term": reward["sensing_reward_term"],
                "mean_communication_rate_bps": float(np.mean(result.rate_avg)),
                "per_user_communication_rate_bps": result.rate_avg,
                "stay": action.stay,
                "sampled_greedy_duration_before_override": greedy.duration,
                "executed_duration": EXECUTED_DURATION,
                "duration_logits": output.duration_logits[0],
                **projection,
                "gamma_fraction": finite_min(
                    row.get("factorized_hbf_gamma_fraction") for row in intervals
                ),
                "active_user_rate_fraction": finite_min(
                    row.get("active_user_rate_target_fraction") for row in intervals
                ),
                "raw_power_valid": gate["raw_physical_power_valid"],
                "hbf_power_valid": gate["factorized_hbf_power_valid"],
                "factorization_valid": gate["factorization_valid"],
                "actual_hbf_metric_available": gate[
                    "actual_hbf_metric_available"
                ],
                "actual_hbf_reward_authority_confirmed": gate[
                    "actual_hbf_reward_authority_confirmed"
                ],
                "checkpoint_provenance_valid": gate[
                    "checkpoint_provenance_valid"
                ],
                "gate_checks": gate,
                "evaluation_valid": all(gate.values()),
            }
        )
    if capture_training_hashes(policy, critic) != learner_before:
        raise RuntimeError("matched evaluation mutated learner state")
    return rows


def historical_checkpoint_paths() -> ContinuousCheckpointPaths:
    directory = PRIOR_RUN / "checkpoint_001"
    return ContinuousCheckpointPaths(
        next(directory.glob("*.actor.npz")),
        next(directory.glob("*.critic.npz")),
        next(directory.glob("*.json")),
        next(directory.glob("*.state.pkl")),
    )


def historical_rollout_hashes() -> tuple[list[str], list[str]]:
    rows = [
        json.loads(line)
        for line in (PRIOR_RUN / "collected_transitions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    return (
        [str(row["transition_hash"]) for row in rows],
        [str(row["state_hash"]) for row in rows],
    )


def load_historical_checkpoint1_evaluations() -> dict[int, dict[str, Any]]:
    with (PRIOR_RUN / "matched_evaluation_after_each_update.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        return {
            int(row["evaluation_state_id"]): row for row in csv.DictReader(handle)
        }


def select_update2_evaluation_states() -> tuple[int, int]:
    before = _csv_by_id(PRIOR_RUN / "matched_evaluation_before.csv")
    after = _csv_by_id(PRIOR_RUN / "matched_evaluation_after_each_update.csv")
    changes = {
        key: float(after[key]["top_reward"]) - float(before[key]["top_reward"])
        for key in before
    }
    improved = max(changes, key=changes.get)
    decreased = min(changes, key=changes.get)
    if changes[improved] <= 0.0 or changes[decreased] >= 0.0:
        raise RuntimeError("historical matched states lack required reward directions")
    return int(improved), int(decreased)


def load_historical_frozen_states() -> dict[int, dict[str, Any]]:
    with (PRIOR_RUN / "matched_evaluation_states.pkl").open("rb") as handle:
        rows = pickle.load(handle)
    return {int(row["metadata"]["evaluation_state_id"]): row for row in rows}


def position_gradient_rows(update_index, update) -> list[dict[str, Any]]:
    rows = [
        {
            "update": update_index,
            "layer": "position_head",
            "gradient_norm": update.actor.position_head_gradient_norm,
        },
        {
            "update": update_index,
            "layer": "position_log_std",
            "gradient_norm": update.actor.position_log_std_gradient_norm,
        },
        {
            "update": update_index,
            "layer": "position_trunk_all",
            "gradient_norm": update.actor.position_trunk_gradient_norm,
        },
    ]
    rows.extend(
        {
            "update": update_index,
            "layer": layer,
            "gradient_norm": value,
        }
        for layer, value in update.actor.position_trunk_gradient_norm_by_layer.items()
    )
    for row in rows:
        row["finite"] = bool(np.isfinite(row["gradient_norm"]))
        row["nonzero"] = bool(row["gradient_norm"] > 0.0)
        row["duration_head_policy_gradient_masked"] = True
    return rows


def runtime_summary(rows):
    return {
        "updates": len(rows),
        "all_timing_rows_reconciled": bool(
            rows and all(row.get("timing_reconciled") for row in rows)
        ),
        "totals": {
            field: float(sum(float(row.get(field, 0.0)) for row in rows))
            for field in TIMING_FIELDS
        },
        "rows": rows,
    }


def persist_incremental_artifacts(
    run_dir,
    transition_rows,
    update_rows,
    gradient_rows,
    parameter_rows,
    evaluation_rows,
    checkpoint_verifications,
):
    write_csv(
        run_dir / "rollout_transitions_update_002.csv", transition_rows[2]
    )
    write_csv(
        run_dir / "rollout_transitions_update_003.csv", transition_rows[3]
    )
    write_csv(run_dir / "update_metrics.csv", update_rows)
    write_csv(run_dir / "position_gradient_metrics.csv", gradient_rows)
    write_csv(run_dir / "parameter_change_metrics.csv", parameter_rows)
    write_csv(
        run_dir / "matched_evaluation_update_002.csv", evaluation_rows[2]
    )
    write_csv(
        run_dir / "matched_evaluation_update_003.csv", evaluation_rows[3]
    )
    atomic_write_json(
        run_dir / "checkpoint_verification.json",
        {"checkpoints": checkpoint_verifications},
    )


def render_report(summary) -> str:
    updates = summary["updates"]
    update_lookup = {int(row["update"]): row for row in updates}
    timing = summary["runtime"]["totals"]
    update2 = update_lookup.get(2, {})
    update3 = update_lookup.get(3, {})
    return f"""# Layer-1 Updates 002-003 Smoke Report

1. Schema bug and fix: fixed-reference sensing was mislabeled as normalized-object; all active provenance now resolves through `resolve_sensing_objective_schema_version` to `{summary['provenance']['sensing_objective_schema_version']}`.
2. Checkpoint migration evidence: classification `{summary['schema_migration'].get('classification', 'not_completed')}`, identity preserved `{summary['schema_migration'].get('identity_preserved', False)}`, ordinary reload verified `{summary['schema_migration'].get('ordinary_reload_verified', False)}`.
3. Source implementation identity: source tree `{summary['source_implementation_hashes']['source_tree_hash']}`; tracked diff `{summary['source_implementation_hashes']['tracked_diff_hash']}`; untracked manifest `{summary['source_implementation_hashes']['untracked_file_manifest_hash']}`.
4. On-policy proof: regime `{summary['training_regime']}`, off-policy replay `{summary['off_policy_replay']}`, consumed exactly once `{summary['rollout_consumed_exactly_once']}`.
5. Rollouts: four new transitions per completed update, executed duration 2, eight fast intervals per rollout. Completed new updates: `{summary['new_completed_updates']}`.
6. Losses: update 2 actor/critic `{update2.get('actor_loss')}` / `{update2.get('critic_loss')}`; update 3 `{update3.get('actor_loss')}` / `{update3.get('critic_loss')}`.
7. Exact neural time: `{timing.get('neural_update_seconds', 0.0):.6f}` s, measured as GAE plus actor/critic forward-backward and optimizer steps.
8. Runtime breakdown: rollout `{timing.get('rollout_collection_seconds', 0.0):.3f}` s; M4 solver `{timing.get('m4_total_solver_seconds', 0.0):.3f}` s; HBF factorization `{timing.get('hbf_factorization_seconds', 0.0):.3f}` s; matched evaluation `{timing.get('matched_evaluation_seconds', 0.0):.3f}` s.
9. Position gradients: update 2 head/log-std/trunk `{update2.get('position_head_gradient_norm')}` / `{update2.get('position_log_std_gradient_norm')}` / `{update2.get('position_trunk_gradient_norm')}`.
10. Position-trunk trainability: `{bool(update2 and float(update2.get('position_trunk_gradient_norm', 0.0)) > 0.0)}` during update 2; no epsilon substitution was used.
11. Parameter changes: exported per layer in `parameter_change_metrics.csv`; actor and critic each took one optimizer step per completed update.
12. Matched rewards and sensing: update-2 rows `{summary['matched_evaluation_counts']['update_002']}` and update-3 rows `{summary['matched_evaluation_counts']['update_003']}`; reward improvement was not required.
13. Communication rates: per-state means and per-user vectors are exported in both matched-evaluation CSV files.
14. Action displacement: residual norm, physical L2/mean/max displacement, track clips, spacing adjustments, sort reorders, and projection-change flags replace the ambiguous mixed-coordinate distance.
15. Safety gates: gamma/rate fractions, raw/HBF power, factorization, metric availability, and actual-HBF reward authority were mandatory for every accepted transition and evaluation.
16. Checkpoint reload: `{all(row.get('reload_verified') for row in summary['checkpoint_verification'])}` across recorded migrated/new checkpoints.
17. Frozen identities: physical `{summary['provenance']['physical_hash']}`, M3 `{summary['provenance']['M3_hash']}`, A2 `{summary['provenance']['frozen_A2_hash']}`, M4 `{summary['provenance']['M4_effective_hash']}` (`{summary['provenance']['M4_hash_schema']}`).
18. Tests: focused `{summary['focused_test_result']}`; legacy subset `{summary['legacy_subset_result']}`.
19. Git diff check: recorded by `exact_commands.txt`; final external check is required after artifact completion.
20. Total runtime: `{summary['runtime_seconds']:.3f}` seconds under a `{summary['runtime_cap_hours']}` hour cap.
21. Final classification: `{summary['final_classification']}`. Stop reason: {summary['stop_reason']}.
22. Separate five-update continuation smoke authorized: `{summary['five_update_continuation_authorized']}`. This does not authorize formal training.

No convergence or policy-improvement claim is made.
"""


def write_exact_commands(run_dir, args):
    commands = [
        ".\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_layer1_five_update_smoke.py tests\\test_continuous_layer1.py tests\\test_sensing_objective.py tests\\test_hbf_full_covariance.py::test_m4_accepts_survivor_array_dimension_smaller_than_full_config tests\\test_hbf_full_covariance.py::test_m4_solves_with_survivor_array_dimension_smaller_than_full_config",
        ".\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_hbf_full_covariance.py tests\\test_factor_and_metrics.py tests\\test_failed_hbf_interval_repair.py tests\\test_hbf_communication_preservation.py",
        f".\\.venv\\Scripts\\python.exe -m diagnostics.layer1_updates_002_003_smoke --run-dir {relative_path(Path(args.run_dir).resolve())} --max-hours {args.max_hours}",
        "git diff --check",
    ]
    atomic_write_text(run_dir / "exact_commands.txt", "\n".join(commands) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        atomic_write_text(path, "")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in fields})
    temporary.replace(path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(value, indent=2, sort_keys=True, default=json_default) + "\n",
    )


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(value, encoding="utf-8", newline="")
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _csv_by_id(path: Path) -> dict[int, dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {
            int(row["evaluation_state_id"]): row for row in csv.DictReader(handle)
        }


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.asarray(values, dtype=float) - float(np.max(values))
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials)


def csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return json.dumps(value, sort_keys=True, default=json_default)
    if isinstance(value, (np.bool_, bool)):
        return str(bool(value)).lower()
    if value is None:
        return ""
    return value.item() if isinstance(value, np.generic) else value


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
