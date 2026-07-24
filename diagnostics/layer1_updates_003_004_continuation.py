from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time
import traceback
from typing import Any, Iterable
import warnings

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
from core.solver_advisory import SolverAdvisoryCollector
from core.types import ContinuousPlacementTopAction
from diagnostics.failed_transition_rate_domain_repair_update2 import (
    checkpoint_paths,
    collect_solver_attempts,
    derive_rate_domain_rows,
    file_sha256,
)
from diagnostics.layer1_five_update_smoke import (
    EPISODE_STEPS,
    EXPECTED_A2_HASH,
    EXPECTED_M3_HASH,
    EXPECTED_PHYSICAL_HASH,
    HBF_MODE,
    PLACEMENT_MODES,
    ROLLOUT_STEPS,
    SEED,
    TRAIN_OFFSETS,
    VALIDATION_OFFSETS,
    TrainerContract,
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
from diagnostics.layer1_updates_002_003_smoke import (
    build_components,
    load_historical_checkpoint1_evaluations,
    load_historical_frozen_states,
    reload_latest_checkpoint,
    select_update2_evaluation_states,
)
from train.terminal_solver_failure import (
    NORMAL_HBF_SUCCESS,
    SOLVER_FAILURE_TERMINAL,
    TerminalSolverFailureContract,
    audit_terminal_solver_failure_eligibility,
    compose_terminal_solver_failure_return,
    reset_environment_after_terminal_failure,
    validate_terminal_transition,
)
from diagnostics.scaled_epigraph_phase1_recovery_update2 import (
    current_provenance,
    selected_psd_diagnostics,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    build_state_combinations,
    load_continuous_checkpoint,
    load_continuous_stage1_config,
    make_scenario9_offset_env,
    save_continuous_checkpoint,
    update_actor_critic,
)
from train.stage1_common import heuristic_layer2_checksum
from train.train_continuous_layer1 import canonical_reward_breakdown, result_row


UPDATE2_RUN = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_scaled_epigraph_phase1_recovery_update2"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_layer1_updates_003_004_continuation"
)
CURRENT_M4_HASH = "02f4c75dac6497756407530d3758d8c746589ede29f158a19621f5b5dd88a17d"
CURRENT_M4_SCHEMA = "mode_specific_v6"
EXECUTED_DURATION = 2
TRAINING_REGIME = "duration_aware_on_policy_actor_critic"
BASELINE_COMMIT = "198f7ac3c8c898e59a085d6f2fff05b624e1174e"
REMOTE_BRANCH = "codex/scaled-phase1-updates-3-4"
FINAL_CLASSIFICATIONS = {
    "FAIL_GIT_AUTH_OR_REMOTE",
    "FAIL_BASELINE_COMMIT_OR_PUSH",
    "FAIL_CHECKPOINT_OR_PROVENANCE",
    "FAIL_NUMERICAL_OR_SAFETY",
    "FAIL_POSITION_TRUNK_GRADIENT",
    "FAIL_POLICY_DEGRADATION_GUARD",
    "PASS_UPDATE3_ONLY",
    "PASS_FOUR_TOTAL_UPDATES",
}
TIMING_FIELDS = (
    "rollout_collection_seconds",
    "channel_build_seconds",
    "layer2_scheduler_seconds",
    "m4_stage1_seconds",
    "phase1a_seconds",
    "scaled_stage2_seconds",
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
        description="Continue validated Layer-1 checkpoint 002 through updates 3 and 4"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--max-hours", type=float, default=4.0)
    parser.add_argument("--focused-test-result", default="not_recorded")
    parser.add_argument("--legacy-subset-result", default="not_recorded")
    parser.add_argument("--baseline-commit", default=BASELINE_COMMIT)
    parser.add_argument("--remote-branch", default=REMOTE_BRANCH)
    parser.add_argument(
        "--repair-failed-artifacts-only",
        action="store_true",
        help="complete failure artifacts from an existing replay package without running training",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < float(args.max_hours) <= 4.0:
        raise ValueError("max-hours must be in (0, 4]")
    run_dir = Path(args.run_dir).resolve()
    if args.repair_failed_artifacts_only:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"continuation run does not exist: {run_dir}")
        config = load_continuous_stage1_config(DEFAULT_CONTINUOUS_CONFIG, seed=SEED)
        manifest = repair_failed_transition_artifacts(
            run_dir,
            config,
            focused_test_result=args.focused_test_result,
            legacy_subset_result=args.legacy_subset_result,
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite continuation run: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    started_utc = utc_now()
    contract = TrainerContract()
    seed_status = seed_everything(SEED)
    config = load_continuous_stage1_config(DEFAULT_CONTINUOUS_CONFIG, seed=SEED)
    encoder = PermutationAwareTopStateEncoder(config)
    source_identity = collect_source_implementation_hashes(
        ROOT,
        critical_files=(
            *CRITICAL_IMPLEMENTATION_FILES,
            "diagnostics/layer1_updates_003_004_continuation.py",
        ),
    )
    compact_source = compact_source_identity(source_identity)
    atomic_write_json(run_dir / "source_implementation_hashes.json", source_identity)
    atomic_write_text(
        run_dir / "focused_test_results.txt",
        str(args.focused_test_result).strip() + "\n",
    )
    atomic_write_text(
        run_dir / "legacy_subset_results.txt",
        str(args.legacy_subset_result).strip() + "\n",
    )
    write_exact_commands(run_dir, args)
    git_preflight = {
        "baseline_commit_hash": str(args.baseline_commit),
        "baseline_remote_branch": str(args.remote_branch),
        "baseline_push_result": "verified_before_training",
        "local_head_at_start": git_output("rev-parse", "HEAD"),
        "current_branch": git_output("branch", "--show-current"),
        "origin_url": git_output("remote", "get-url", "origin"),
    }
    atomic_write_json(
        run_dir / "git_publish_report.json",
        {
            **git_preflight,
            "final_commit_hash": None,
            "final_push_result": "pending_external_publication",
            "remote_hash_verified": False,
            "pull_request_url": None,
        },
    )

    provenance = current_provenance(config)
    expected_provenance = expected_provenance_contract(config, provenance)
    atomic_write_json(run_dir / "provenance_verification.json", expected_provenance)
    historical_update2_hashes = load_update2_transition_hashes()
    transition_rows: dict[int, list[dict[str, Any]]] = {3: [], 4: []}
    update_rows: list[dict[str, Any]] = []
    gradient_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    evaluation_rows: dict[int, list[dict[str, Any]]] = {3: [], 4: []}
    checkpoint_verifications: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    failure_manifest: dict[str, Any] = {
        "schema_version": "layer1_failed_transition_manifest_v1",
        "failures": [],
    }
    atomic_write_json(run_dir / "failed_transition_manifest.json", failure_manifest)
    classification = "FAIL_CHECKPOINT_OR_PROVENANCE"
    stop_reason = "checkpoint 002 verification did not complete"
    completed_updates: list[int] = []
    checkpoint2_baseline: dict[int, dict[str, Any]] = {}
    policy = critic = env = policy_rng = rollout = None

    try:
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            starting_verification,
        ) = load_and_verify_checkpoint2(config, encoder, contract, expected_provenance)
        checkpoint_verifications.append(starting_verification)
        atomic_write_json(
            run_dir / "checkpoint_verification.json",
            {"checkpoints": checkpoint_verifications},
        )
        historical_baseline = load_historical_checkpoint1_evaluations()
        frozen_records = load_historical_frozen_states()
        improved_id, difficult_id = select_update2_evaluation_states()
        baseline_started = time.perf_counter()
        baseline_rows, baseline_phase, baseline_actions = evaluate_matched_states_monitored(
            config,
            encoder,
            policy,
            critic,
            frozen_records,
            tuple(sorted(frozen_records)),
            historical_baseline,
            expected_provenance["transition_provenance"],
            update_index=2,
            source_tree_hash=compact_source["source_tree_hash"],
            phase_source="checkpoint_002_baseline",
        )
        baseline_seconds = time.perf_counter() - baseline_started
        checkpoint2_baseline = {
            int(row["evaluation_state_id"]): row for row in baseline_rows
        }
        write_csv(run_dir / "matched_evaluation_checkpoint_002_baseline.csv", baseline_rows)
        phase_rows.extend(baseline_phase)
        action_rows.extend(baseline_actions)
        persist_incremental_artifacts(
            run_dir,
            transition_rows,
            update_rows,
            gradient_rows,
            parameter_rows,
            action_rows,
            phase_rows,
            evaluation_rows,
            checkpoint_verifications,
        )
    except Exception as exc:
        stop_reason = f"checkpoint/provenance verification failed: {type(exc).__name__}: {exc}"
        baseline_seconds = 0.0

    if policy is not None and checkpoint2_baseline:
        classification = "FAIL_NUMERICAL_OR_SAFETY"
        stop_reason = "update 3 did not complete"
        global_step = int(metadata["next_global_step"])
        episode_index = int(metadata["next_episode_index"])
        episode_step = int(metadata["next_slow_step_index"])
        current_mode = str(metadata.get("initial_placement_mode", "compact_left"))
        try:
            for update_index in (3, 4):
                if not update_fits_runtime_budget(
                    update_index,
                    started,
                    float(args.max_hours) * 3600.0,
                    runtime_rows,
                    baseline_seconds,
                ):
                    if completed_updates == [3]:
                        classification = "PASS_UPDATE3_ONLY"
                        stop_reason = "update 4 did not fit the conservative runtime forecast"
                    break
                cycle_started = time.perf_counter()
                before_arrays = capture_parameter_arrays(policy, critic)
                before_state = capture_learner_state(policy, critic, config, rollout)
                position_std_before = policy.position_std_values()
                if len(rollout) != 0:
                    raise RuntimeError("loaded checkpoint contains stale rollout data")
                collection_runtime = zero_collection_runtime()
                rollout_started = time.perf_counter()
                batch_transition_hashes: list[str] = []
                batch_state_hashes: list[str] = []
                for transition_offset in range(ROLLOUT_STEPS):
                    transition, exported, new_phase_rows, new_action_row = (
                        collect_forced_duration_transition_atomic(
                            env,
                            encoder,
                            policy,
                            critic,
                            policy_rng,
                            rollout,
                            expected_provenance["transition_provenance"],
                            run_dir=run_dir,
                            failure_manifest=failure_manifest,
                            update_index=update_index,
                            transition_offset=transition_offset,
                            episode_index=episode_index,
                            episode_step=episode_step,
                            global_step=global_step,
                        )
                    )
                    transition_rows[update_index].append(exported)
                    phase_rows.extend(new_phase_rows)
                    action_rows.append(new_action_row)
                    batch_transition_hashes.append(exported["transition_hash"])
                    batch_state_hashes.append(exported["state_hash"])
                    accumulate_collection_runtime(
                        collection_runtime,
                        exported["runtime_breakdown"],
                        new_phase_rows,
                    )
                    persist_incremental_artifacts(
                        run_dir,
                        transition_rows,
                        update_rows,
                        gradient_rows,
                        parameter_rows,
                        action_rows,
                        phase_rows,
                        evaluation_rows,
                        checkpoint_verifications,
                    )
                    global_step += 1
                    episode_step += 1
                    if bool(transition["truncated"]):
                        episode_index += 1
                        episode_step = 0
                rollout_collection_seconds = time.perf_counter() - rollout_started
                assert_fresh_on_policy_hashes(
                    update_index,
                    batch_transition_hashes,
                    historical_update2_hashes,
                    transition_rows,
                )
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
                after_state = capture_learner_state(policy, critic, config, rollout)
                position_std_after = policy.position_std_values()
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
                new_gradient_rows = comprehensive_gradient_rows(update_index, update)
                new_parameter_rows = enriched_parameter_rows(
                    update_index, before_arrays, after_arrays, update
                )
                gradient_rows.extend(new_gradient_rows)
                parameter_rows.extend(new_parameter_rows)
                position_delta = position_trunk_parameter_delta(new_parameter_rows)
                position_gate = position_continuity_gate(
                    update, position_delta, new_gradient_rows
                )
                if not all(gate.values()):
                    raise RuntimeError(f"update {update_index} gate failed: {gate}")
                if not position_gate["passed"]:
                    classification = "FAIL_POSITION_TRUNK_GRADIENT"
                    stop_reason = (
                        f"update {update_index} position continuity gate failed: "
                        f"{position_gate}"
                    )
                    break
                checkpoint_provenance = {
                    "implementation_identity": compact_source,
                    "training_regime": TRAINING_REGIME,
                    "off_policy_replay": False,
                    "execution_duration_overridden_for_smoke": True,
                    "duration_head_policy_gradient_masked": True,
                    "rollout_consumption_metadata": {
                        "update": update_index,
                        "new_environment_transitions": ROLLOUT_STEPS,
                        "transitions_consumed": update.consumed_transitions,
                        "rollout_consumed_exactly_once": True,
                        "rollout_size_after_update": len(rollout),
                        "actor_optimizer_steps": 1,
                        "critic_optimizer_steps": 1,
                    },
                    "transition_hashes": batch_transition_hashes,
                    "state_hashes": batch_state_hashes,
                    "batch_hash": batch_hash,
                }
                checkpoint_started = time.perf_counter()
                paths = save_continuous_checkpoint(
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
                    run_complete=update_index == 4,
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
                expected_hashes = capture_training_hashes(policy, critic)
                (
                    policy,
                    critic,
                    env,
                    policy_rng,
                    rollout,
                    verification,
                ) = reload_latest_checkpoint(
                    paths,
                    config,
                    encoder,
                    contract,
                    expected_hashes=expected_hashes,
                    expected_checkpoint_provenance=checkpoint_provenance,
                )
                checkpoint_reload_seconds = time.perf_counter() - reload_started
                checkpoint_verifications.append(verification)
                evaluation_ids = (
                    (improved_id, difficult_id)
                    if update_index == 3
                    else tuple(sorted(frozen_records))
                )
                evaluation_started = time.perf_counter()
                evaluations, eval_phase, eval_actions = evaluate_matched_states_monitored(
                    config,
                    encoder,
                    policy,
                    critic,
                    frozen_records,
                    evaluation_ids,
                    historical_baseline,
                    expected_provenance["transition_provenance"],
                    update_index=update_index,
                    source_tree_hash=compact_source["source_tree_hash"],
                    phase_source="matched_evaluation",
                )
                matched_evaluation_seconds = time.perf_counter() - evaluation_started
                attach_checkpoint2_baseline(evaluations, checkpoint2_baseline)
                evaluation_rows[update_index] = evaluations
                phase_rows.extend(eval_phase)
                action_rows.extend(eval_actions)
                if not all(bool(row["evaluation_valid"]) for row in evaluations):
                    raise RuntimeError(
                        f"matched evaluation failed after update {update_index}"
                    )
                degradation = policy_degradation_guard(
                    update_index, evaluations, update_rows
                )
                neural_update_seconds = float(
                    update.gae_seconds
                    + update.actor.forward_backward_seconds
                    + update.actor.optimizer_step_seconds
                    + update.critic.forward_backward_seconds
                    + update.critic.optimizer_step_seconds
                )
                phase_stats = aggregate_phase1_usage(
                    [
                        row
                        for row in phase_rows
                        if int(row.get("update", -1)) == update_index
                        and row.get("source") == "rollout"
                    ]
                )
                update_row = {
                    "update": update_index,
                    "training_regime": TRAINING_REGIME,
                    "off_policy_replay": False,
                    "rollout_consumed_exactly_once": True,
                    "new_environment_transitions": ROLLOUT_STEPS,
                    "fast_intervals_per_rollout": ROLLOUT_STEPS
                    * EXECUTED_DURATION,
                    "batch_hash": batch_hash,
                    "transition_hashes": batch_transition_hashes,
                    "state_hashes": batch_state_hashes,
                    "actor_loss": update.actor.actor_loss,
                    "critic_loss": update.critic.critic_loss,
                    "entropy": update.actor.entropy,
                    "reward_mean": float(
                        np.mean([row["reward"] for row in transition_rows[update_index]])
                    ),
                    "reward_std": float(
                        np.std([row["reward"] for row in transition_rows[update_index]])
                    ),
                    "actor_optimizer_steps_before": before_state["actor_optimizer_step"],
                    "actor_optimizer_steps_after": after_state["actor_optimizer_step"],
                    "critic_optimizer_steps_before": before_state[
                        "critic_optimizer_step"
                    ],
                    "critic_optimizer_steps_after": after_state[
                        "critic_optimizer_step"
                    ],
                    "position_head_gradient_norm": update.actor.position_head_gradient_norm,
                    "position_log_std_gradient_norm": update.actor.position_log_std_gradient_norm,
                    "position_trunk_gradient_norm": update.actor.position_trunk_gradient_norm,
                    "position_trunk_parameter_delta_l2": position_delta,
                    "position_std_before": position_std_before,
                    "position_std_after": position_std_after,
                    "gate_checks": gate,
                    "position_continuity_gate": position_gate,
                    "phase1_usage": phase_stats,
                    "degradation_guard": degradation,
                    "checkpoint": relative_path(paths.metadata.parent),
                }
                update_rows.append(update_row)
                artifact_started = time.perf_counter()
                persist_incremental_artifacts(
                    run_dir,
                    transition_rows,
                    update_rows,
                    gradient_rows,
                    parameter_rows,
                    action_rows,
                    phase_rows,
                    evaluation_rows,
                    checkpoint_verifications,
                )
                artifact_export_seconds = time.perf_counter() - artifact_started
                total_cycle_seconds = time.perf_counter() - cycle_started
                timing = build_timing_row(
                    update_index,
                    rollout_collection_seconds,
                    collection_runtime,
                    update,
                    checkpoint_save_seconds,
                    checkpoint_reload_seconds,
                    matched_evaluation_seconds,
                    artifact_export_seconds,
                    total_cycle_seconds,
                )
                runtime_rows.append(timing)
                completed_updates.append(update_index)
                write_csv(run_dir / "runtime_breakdown_per_update.csv", runtime_rows)
                atomic_write_json(
                    run_dir / "runtime_breakdown_summary.json",
                    runtime_summary(runtime_rows, baseline_seconds),
                )
                current_source = collect_source_implementation_hashes(
                    ROOT,
                    critical_files=(
                        *CRITICAL_IMPLEMENTATION_FILES,
                        "diagnostics/layer1_updates_003_004_continuation.py",
                    ),
                )
                if current_source["source_tree_hash"] != source_identity["source_tree_hash"]:
                    raise RuntimeError("source/provenance changed during continuation")
                if degradation["failed"]:
                    classification = "FAIL_POLICY_DEGRADATION_GUARD"
                    stop_reason = degradation["reason"]
                    break
                if update_index == 3:
                    classification = "PASS_UPDATE3_ONLY"
                    stop_reason = "update 3 and both matched evaluations passed"
                else:
                    classification = "PASS_FOUR_TOTAL_UPDATES"
                    stop_reason = "historical updates 1-2 and new updates 3-4 passed"
        except Exception as exc:
            if classification != "FAIL_POSITION_TRUNK_GRADIENT":
                classification = "FAIL_NUMERICAL_OR_SAFETY"
            stop_reason = f"{type(exc).__name__}: {exc}"

    if classification not in FINAL_CLASSIFICATIONS:
        raise RuntimeError(f"invalid final classification: {classification}")
    persist_incremental_artifacts(
        run_dir,
        transition_rows,
        update_rows,
        gradient_rows,
        parameter_rows,
        action_rows,
        phase_rows,
        evaluation_rows,
        checkpoint_verifications,
    )
    write_csv(run_dir / "runtime_breakdown_per_update.csv", runtime_rows)
    runtime = runtime_summary(runtime_rows, baseline_seconds)
    runtime["total_task_seconds"] = time.perf_counter() - started
    runtime["runtime_cap_hours"] = float(args.max_hours)
    atomic_write_json(run_dir / "runtime_breakdown_summary.json", runtime)
    summary = {
        "schema_version": "layer1_updates_003_004_continuation_v1",
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "final_classification": classification,
        "stop_reason": stop_reason,
        "historical_completed_updates": 2,
        "new_completed_updates": completed_updates,
        "total_completed_updates": 2 + len(completed_updates),
        "training_regime": TRAINING_REGIME,
        "off_policy_replay": False,
        "transitions_per_update": ROLLOUT_STEPS,
        "executed_duration": EXECUTED_DURATION,
        "fast_intervals_per_rollout": ROLLOUT_STEPS * EXECUTED_DURATION,
        "seed_status": seed_status,
        "git_preflight": git_preflight,
        "starting_checkpoint_verification": (
            checkpoint_verifications[0] if checkpoint_verifications else None
        ),
        "provenance": expected_provenance,
        "source_implementation_hashes": compact_source,
        "checkpoint2_matched_baseline": list(checkpoint2_baseline.values()),
        "updates": update_rows,
        "phase1_usage": {
            str(index): aggregate_phase1_usage(
                [
                    row
                    for row in phase_rows
                    if int(row.get("update", -1)) == index
                    and row.get("source") == "rollout"
                ]
            )
            for index in (3, 4)
        },
        "policy_action_trends": policy_action_trends(action_rows),
        "runtime": runtime,
        "checkpoint_verification": checkpoint_verifications,
        "failed_transition_count": len(failure_manifest["failures"]),
        "focused_test_result": str(args.focused_test_result),
        "legacy_subset_result": str(args.legacy_subset_result),
        "update5_to_10_smoke_authorized": bool(
            classification == "PASS_FOUR_TOTAL_UPDATES"
        ),
        "convergence_claimed": False,
        "policy_improvement_claimed": False,
    }
    atomic_write_json(run_dir / "layer1_updates_003_004_summary.json", summary)
    atomic_write_text(
        run_dir / "LAYER1_UPDATES_003_004_REPORT.md", render_report(summary)
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=json_default))


def load_and_verify_checkpoint2(config, encoder, contract, expected_provenance):
    paths = checkpoint_paths(UPDATE2_RUN / "checkpoint_002")
    expected = json.loads(
        (UPDATE2_RUN / "checkpoint_002_verification.json").read_text(encoding="utf-8")
    )
    policy, critic, env, policy_rng, rollout = build_components(config, encoder, contract)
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
    hashes = capture_training_hashes(policy, critic)
    for key in (
        "actor_parameter_hash",
        "critic_parameter_hash",
        "actor_optimizer_hash",
        "critic_optimizer_hash",
    ):
        if hashes[key] != expected[key]:
            raise RuntimeError(f"checkpoint 002 {key} mismatch")
    if int(metadata["actor_optimizer"]["step"]) != 2:
        raise RuntimeError("checkpoint 002 actor counter is not 2")
    if int(metadata["critic_optimizer"]["step"]) != 2:
        raise RuntimeError("checkpoint 002 critic counter is not 2")
    if len(rollout) != 0:
        raise RuntimeError("checkpoint 002 contains stale rollout data")
    for key, path in (
        ("actor", paths.actor),
        ("critic", paths.critic),
        ("metadata", paths.metadata),
        ("state", paths.state),
    ):
        if file_sha256(path) != expected["file_hashes"][key]:
            raise RuntimeError(f"checkpoint 002 {key} file hash mismatch")
    validate_transition_provenance(
        transition_provenance(config, env),
        expected_provenance["transition_provenance"],
    )
    verification = {
        **expected,
        "checkpoint": 2,
        "reload_verified": True,
        "actor_optimizer_step": 2,
        "critic_optimizer_step": 2,
        "rollout_size": 0,
        "reward_contract": metadata.get("reward_contract"),
        "sensing_objective_schema_version": metadata.get(
            "sensing_objective_schema_version"
        ),
        "scaled_epigraph_configuration": {
            "M4_effective_hash": expected_provenance["M4_effective_hash"],
            "M4_hash_schema": expected_provenance["M4_hash_schema"],
            "phase1_enabled": True,
        },
        "actual_hbf_reward_authority": "realized_factorized_hbf",
    }
    return policy, critic, env, policy_rng, rollout, metadata, verification


def expected_provenance_contract(config, provenance):
    expected = {
        "physical_hash": EXPECTED_PHYSICAL_HASH,
        "M3_hash": EXPECTED_M3_HASH,
        "frozen_A2_hash": EXPECTED_A2_HASH,
        "M4_effective_hash": CURRENT_M4_HASH,
        "M4_hash_schema": CURRENT_M4_SCHEMA,
    }
    observed = {
        "physical_hash": provenance["physical_hash_after"],
        "M3_hash": provenance["M3_hash_after"],
        "frozen_A2_hash": provenance["frozen_A2_hash_after"],
        "M4_effective_hash": provenance["M4_hash_after"],
        "M4_hash_schema": provenance["M4_schema_after"],
    }
    mismatches = {
        key: (observed.get(key), value)
        for key, value in expected.items()
        if observed.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"frozen continuation provenance mismatch: {mismatches}")
    probe_env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=HBF_MODE,
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
    )
    transition = transition_provenance(config, probe_env)
    if transition["M4_effective_hash"] != CURRENT_M4_HASH:
        raise RuntimeError("active environment does not use scaled M4")
    return {
        **observed,
        "expected": expected,
        "all_frozen_identities_match": True,
        "sensing_objective_mode": config.sensing_objective_mode,
        "sensing_objective_schema_version": resolve_sensing_objective_schema_version(
            config
        ),
        "transition_provenance": transition,
    }


def collect_forced_duration_transition_atomic(
    env,
    encoder,
    policy,
    critic,
    policy_rng,
    rollout,
    expected_provenance,
    *,
    run_dir,
    failure_manifest,
    update_index,
    transition_offset,
    episode_index,
    episode_step,
    global_step,
    terminal_failure_contract: TerminalSolverFailureContract | None = None,
    gamma_fast: float | None = None,
):
    context: dict[str, Any] = {
        "update": update_index,
        "transition_offset": transition_offset,
        "episode_index": episode_index,
        "episode_step": episode_step,
        "global_step": global_step,
        "pre_action_environment_snapshot": copy.deepcopy(env.get_full_snapshot()),
        "policy_rng_state": copy.deepcopy(policy_rng.bit_generator.state),
        "numpy_rng_state": copy.deepcopy(np.random.get_state()),
        "python_rng_state": copy.deepcopy(random.getstate()),
    }
    caught: list[warnings.WarningMessage] = []
    try:
        encoded = encoder.encode(env.get_top_state())
        if not np.all(np.isfinite(encoded.features)) or not np.all(
            np.isfinite(encoded.fa_embeddings)
        ):
            raise FloatingPointError("nonfinite Layer-1 observation")
        context["state_observation_hash"] = value_hash(
            {
                "features": encoded.features,
                "fa_embeddings": encoded.fa_embeddings,
                "current_positions": encoded.current_positions_meters,
            }
        )
        value_estimate = critic.value(encoded)
        sample = policy.sample_action(encoded, policy_rng)
        context["post_sampling_policy_rng_state"] = copy.deepcopy(
            policy_rng.bit_generator.state
        )
        masked_log_probability, masked_entropy = policy.evaluate_sample(
            encoded, sample, mask_duration_policy_gradient=True
        )
        current_positions = encoded.current_positions_meters.copy()
        current_normalized = continuous_positions_to_feasible_normalized(
            current_positions, env.config
        )
        executed_target = (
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
        projection = continuous_action_projection_diagnostics(
            current_positions,
            sample.raw_position_latent,
            executed_target,
            env.config,
            radius_wavelengths=policy.position_radius_wavelengths,
        )
        output = policy.forward(encoded.features, encoded.fa_embeddings)
        stay_probability = stable_sigmoid(float(output.stay_logits[0]))
        context.update(
            {
                "raw_sampled_latent": sample.raw_position_latent,
                "sampled_stay": bool(sample.action.stay),
                "sampled_duration": int(sample.action.duration),
                "sampled_duration_index": int(sample.duration_index),
                "position_action": sample.action.target_positions_normalized,
                "projected_physical_placement": executed_target,
                "projection_diagnostics": projection,
                "stay_probability": stay_probability,
            }
        )
        with SolverAdvisoryCollector(
            update=update_index,
            transition=transition_offset,
            source="rollout",
            global_step=global_step,
        ) as solver_advisory_collector:
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                result = env.step_top(action)
        caught.extend(recorded)
        next_encoded = encoder.encode(env.get_top_state())
        next_value_estimate = critic.value(next_encoded)
        truncated = bool(episode_step + 1 >= EPISODE_STEPS)
        result_data = result_row(
            env,
            result,
            episode_index,
            episode_step,
            global_step,
            action,
            heuristic_layer2_checksum(env.scheduler, env.config),
        )
        intervals = result_data["hbf_interval_audit"]
        validate_interval_rows(intervals, expected_provenance)
        invalid_log2_count = invalid_log2_warning_count(caught)
        if invalid_log2_count:
            raise RuntimeError("invalid log2 warning appeared in rollout transition")
        if len(env.last_fast_records) != EXECUTED_DURATION:
            raise RuntimeError("forced-duration transition did not execute two intervals")
        observed_provenance = transition_provenance(env.config, env)
        validate_transition_provenance(observed_provenance, expected_provenance)
        scalars = (
            result.reward,
            value_estimate,
            next_value_estimate,
            masked_log_probability,
            masked_entropy,
        )
        if not all(np.isfinite(float(value)) for value in scalars):
            raise FloatingPointError("nonfinite forced-duration transition scalar")
        transition = {
            "features": encoded.features.copy(),
            "fa_embeddings": encoded.fa_embeddings.copy(),
            "raw_position_latent": sample.raw_position_latent.copy(),
            "current_feasible_positions_normalized": current_normalized.copy(),
            "executed_target_normalized": executed_target.copy(),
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
            "outcome_type": NORMAL_HBF_SUCCESS,
        }
        rollout.append(transition)
        reward = canonical_reward_breakdown(env, result)
        phase_rows = extract_phase1_rows(
            env.last_fast_records,
            update=update_index,
            global_step=global_step,
            source="rollout",
            invalid_log2_count=invalid_log2_count,
        )
        duration_probabilities = softmax(output.duration_logits[0])
        exported = {
            "update": update_index,
            "global_step": global_step,
            "episode_index": episode_index,
            "episode_step": episode_step,
            "state_hash": env.last_fast_records[0]["physical_state_hash"],
            "transition_hash": value_hash(transition),
            "stay_probability": stay_probability,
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
            "executed_target_normalized": executed_target,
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
            "invalid_log2_warning_count": invalid_log2_count,
            "warning_records": warning_rows(caught),
            "solver_advisory_records": copy.deepcopy(
                solver_advisory_collector.records
            ),
            "pre_action_environment_snapshot_hash": value_hash(
                context["pre_action_environment_snapshot"]
            ),
            "policy_rng_state_hash": value_hash(context["policy_rng_state"]),
            "numpy_rng_state_hash": value_hash(context["numpy_rng_state"]),
            "python_rng_state_hash": value_hash(context["python_rng_state"]),
            "state_observation_hash": context["state_observation_hash"],
            "physical_state_hashes": [
                row.get("physical_state_hash") for row in env.last_fast_records
            ],
            "placement_hashes": [
                row.get("placement_hash") for row in env.last_fast_records
            ],
            "channel_hashes": [
                row.get("channel_hash") for row in env.last_fast_records
            ],
            "schedule_hashes": [
                row.get("schedule_hash") for row in env.last_fast_records
            ],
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
            "outcome_type": NORMAL_HBF_SUCCESS,
        }
        action_row = action_diagnostic_row(
            "sampled_rollout",
            update_index,
            global_step,
            None,
            stay_probability,
            action.stay,
            projection,
            phase_rows,
        )
        return transition, exported, phase_rows, action_row
    except Exception as exc:
        if "solver_advisory_collector" in locals():
            context["solver_advisory_records"] = copy.deepcopy(
                solver_advisory_collector.records
            )
        if terminal_failure_contract is not None:
            try:
                terminalized = _terminalize_collected_solver_failure(
                    context=context,
                    env=env,
                    encoder=encoder,
                    policy_rng=policy_rng,
                    rollout=rollout,
                    expected_provenance=expected_provenance,
                    exception=exc,
                    caught=caught,
                    terminal_failure_contract=terminal_failure_contract,
                    gamma_fast=gamma_fast,
                    encoded=locals().get("encoded"),
                    value_estimate=locals().get("value_estimate"),
                    sample=locals().get("sample"),
                    current_normalized=locals().get("current_normalized"),
                    executed_target=locals().get("executed_target"),
                    masked_log_probability=locals().get(
                        "masked_log_probability"
                    ),
                    masked_entropy=locals().get("masked_entropy"),
                    projection=locals().get("projection"),
                    output=locals().get("output"),
                    stay_probability=locals().get("stay_probability"),
                    action=locals().get("action"),
                    update_index=update_index,
                    transition_offset=transition_offset,
                    episode_index=episode_index,
                    episode_step=episode_step,
                    global_step=global_step,
                )
            except Exception as terminal_exc:
                context["terminalization_error"] = {
                    "type": type(terminal_exc).__name__,
                    "message": str(terminal_exc),
                    "traceback": traceback.format_exc(),
                }
                persist_failed_transition(
                    run_dir,
                    failure_manifest,
                    context,
                    env,
                    caught,
                    terminal_exc,
                    env.config,
                )
                raise
            if terminalized is not None:
                return terminalized
        persist_failed_transition(
            run_dir,
            failure_manifest,
            context,
            env,
            caught,
            exc,
            env.config,
        )
        raise


def _terminalize_collected_solver_failure(
    *,
    context,
    env,
    encoder,
    policy_rng,
    rollout,
    expected_provenance,
    exception,
    caught,
    terminal_failure_contract,
    gamma_fast,
    encoded,
    value_estimate,
    sample,
    current_normalized,
    executed_target,
    masked_log_probability,
    masked_entropy,
    projection,
    output,
    stay_probability,
    action,
    update_index,
    transition_offset,
    episode_index,
    episode_step,
    global_step,
):
    terminal_started = time.perf_counter()
    required_locals = {
        "encoded": encoded,
        "value_estimate": value_estimate,
        "sample": sample,
        "current_normalized": current_normalized,
        "executed_target": executed_target,
        "masked_log_probability": masked_log_probability,
        "masked_entropy": masked_entropy,
        "projection": projection,
        "output": output,
        "stay_probability": stay_probability,
        "action": action,
    }
    if any(value is None for value in required_locals.values()):
        context["terminal_eligibility"] = {
            "eligible": False,
            "reason": "failure occurred outside the solver/candidate-validation path",
            "missing_context": [
                name for name, value in required_locals.items() if value is None
            ],
        }
        return None
    if gamma_fast is None:
        raise ValueError("gamma_fast is required for terminal reward composition")

    records = copy.deepcopy(env.last_fast_records)
    solver_records = copy.deepcopy(context.get("solver_advisory_records", []))
    raw_warnings = warning_rows(caught)
    eligibility = audit_terminal_solver_failure_eligibility(
        records,
        solver_records,
        raw_warnings,
        config=env.config,
        exception=exception,
    )
    context["terminal_eligibility"] = copy.deepcopy(eligibility)
    if not eligibility["eligible"]:
        return None

    failed_index = int(eligibility["failed_interval_index"])
    valid_rewards = list(eligibility["valid_pre_failure_rewards"])
    terminal_return = compose_terminal_solver_failure_return(
        valid_rewards,
        failed_interval_index=failed_index,
        gamma_fast=float(gamma_fast),
        penalty=float(terminal_failure_contract.penalty),
    )
    failure_runtime_breakdown = copy.deepcopy(env.last_runtime_breakdown)
    observed_provenance = transition_provenance(env.config, env)
    validate_transition_provenance(observed_provenance, expected_provenance)
    invalid_log2_count = invalid_log2_warning_count(caught)
    if invalid_log2_count:
        raise RuntimeError(
            "invalid log2 warning cannot be terminalized"
        )

    post_sampling_rng_hash_before_reset = value_hash(
        policy_rng.bit_generator.state
    )
    expected_post_sampling_hash = value_hash(
        context["post_sampling_policy_rng_state"]
    )
    if post_sampling_rng_hash_before_reset != expected_post_sampling_hash:
        raise RuntimeError("policy RNG changed before terminal reset")
    reset = reset_environment_after_terminal_failure(
        env,
        context["pre_action_environment_snapshot"],
        state_hash_fn=value_hash,
    )
    post_sampling_rng_hash_after_reset = value_hash(
        policy_rng.bit_generator.state
    )
    if post_sampling_rng_hash_after_reset != expected_post_sampling_hash:
        raise RuntimeError("terminal reset rewound or changed the policy RNG")

    executed_intervals = failed_index + 1
    transition = {
        "features": encoded.features.copy(),
        "fa_embeddings": encoded.fa_embeddings.copy(),
        "raw_position_latent": sample.raw_position_latent.copy(),
        "current_feasible_positions_normalized": current_normalized.copy(),
        "executed_target_normalized": executed_target.copy(),
        "stay_action": int(sample.stay_index),
        "duration_action": EXECUTED_DURATION,
        "duration_index": int(sample.duration_index),
        "action_log_probability": float(masked_log_probability),
        "policy_entropy": float(masked_entropy),
        "reward": terminal_return,
        "value_estimate": float(value_estimate),
        "next_value_estimate": 0.0,
        "terminated": True,
        "truncated": False,
        "selected_duration": executed_intervals,
        "episode_index": int(episode_index),
        "global_step": int(global_step),
        "provenance": observed_provenance,
        "sampled_duration_index": int(sample.duration_index),
        "sampled_duration_before_override": int(sample.action.duration),
        "execution_duration_overridden_for_smoke": True,
        "duration_head_policy_gradient_masked": True,
        "outcome_type": SOLVER_FAILURE_TERMINAL,
        "terminal_transition_schema": terminal_failure_contract.schema_version,
        "bootstrap_value": 0.0,
        "discount_to_next_value": 0.0,
        "requested_duration": int(action.duration),
        "executed_intervals_before_and_including_failure": executed_intervals,
        "failed_interval_index": failed_index,
        "valid_pre_failure_rewards": valid_rewards,
        "terminal_penalty": float(terminal_failure_contract.penalty),
        "actual_hbf_metric_available": False,
        "actual_hbf_reward_authority_confirmed": False,
        "invalid_candidate_executed": False,
        "solver_calls_added_by_terminal_contract": 0,
        "episode_boundary_after_transition": True,
        **reset,
        "policy_rng_post_sampling_hash": expected_post_sampling_hash,
        "policy_rng_after_reset_hash": post_sampling_rng_hash_after_reset,
        "policy_rng_rewound_during_reset": False,
    }
    validate_terminal_transition(transition)
    rollout.append(transition)

    phase_rows = extract_phase1_rows(
        records[:executed_intervals],
        update=update_index,
        global_step=global_step,
        source="solver_failure_terminal",
        invalid_log2_count=invalid_log2_count,
    )
    duration_probabilities = softmax(output.duration_logits[0])
    exported = {
        "update": update_index,
        "global_step": global_step,
        "episode_index": episode_index,
        "episode_step": episode_step,
        "outcome_type": SOLVER_FAILURE_TERMINAL,
        "terminal_transition_schema": terminal_failure_contract.schema_version,
        "state_hash": records[0]["physical_state_hash"],
        "transition_hash": value_hash(transition),
        "stay_probability": float(stay_probability),
        "stay": bool(action.stay),
        "sampled_duration": int(sample.action.duration),
        "sampled_duration_index": int(sample.duration_index),
        "duration_probabilities": duration_probabilities,
        "requested_duration": int(action.duration),
        "fast_intervals_observed": len(records),
        "executed_intervals_before_and_including_failure": executed_intervals,
        "failed_interval_index": failed_index,
        "execution_duration_overridden_for_smoke": True,
        "duration_head_policy_gradient_masked": True,
        "raw_position_action": sample.raw_position_latent,
        "sampled_target_normalized": sample.action.target_positions_normalized,
        "executed_target_normalized": executed_target,
        **projection,
        "reward": terminal_return,
        "valid_pre_failure_rewards": valid_rewards,
        "terminal_penalty": float(terminal_failure_contract.penalty),
        "terminal_return": terminal_return,
        "bootstrap_value": 0.0,
        "discount_to_next_value": 0.0,
        "terminated": True,
        "done": True,
        "actual_hbf_metric_available": False,
        "actual_hbf_reward_authority_confirmed": False,
        "invalid_candidate_executed": False,
        "solver_calls_added_by_terminal_contract": 0,
        "terminal_eligibility": eligibility,
        "solver_attempts_used": eligibility["solver_attempts_used"],
        "failure_exception_type": type(exception).__name__,
        "failure_exception_message": str(exception),
        "invalid_log2_warning_count": 0,
        "warning_records": raw_warnings,
        "solver_advisory_records": solver_records,
        "pre_action_environment_snapshot_hash": value_hash(
            context["pre_action_environment_snapshot"]
        ),
        "policy_rng_state_hash": value_hash(context["policy_rng_state"]),
        "post_sampling_policy_rng_state_hash": expected_post_sampling_hash,
        "numpy_rng_state_hash": value_hash(context["numpy_rng_state"]),
        "python_rng_state_hash": value_hash(context["python_rng_state"]),
        "state_observation_hash": context["state_observation_hash"],
        "physical_state_hashes": [
            row.get("physical_state_hash") for row in records[:executed_intervals]
        ],
        "placement_hashes": [
            row.get("placement_hash") for row in records[:executed_intervals]
        ],
        "channel_hashes": [
            row.get("channel_hash") for row in records[:executed_intervals]
        ],
        "schedule_hashes": [
            row.get("schedule_hash") for row in records[:executed_intervals]
        ],
        "runtime_breakdown": failure_runtime_breakdown,
        "failed_interval_hbf_audit": eligibility["failed_interval_audit"],
        "reset_state_hash": reset["reset_state_hash"],
        "pre_action_state_hash": reset["pre_action_state_hash"],
        "reset_matches_pre_action_state": True,
        "policy_rng_rewound_during_reset": False,
        "policy_rng_after_reset_hash": post_sampling_rng_hash_after_reset,
        "_terminal_records": records,
        "terminal_transition_composition_seconds": float(
            time.perf_counter() - terminal_started
        ),
    }
    action_row = action_diagnostic_row(
        "solver_failure_terminal",
        update_index,
        global_step,
        None,
        float(stay_probability),
        bool(action.stay),
        projection,
        phase_rows,
    )
    return transition, exported, phase_rows, action_row


def evaluate_matched_states_monitored(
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
    phase_source,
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
    rows: list[dict[str, Any]] = []
    all_phase: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    for state_id in evaluation_ids:
        frozen = frozen_records[int(state_id)]
        eval_env.restore_full_snapshot(copy.deepcopy(frozen["snapshot"]))
        encoded = encoder.encode(eval_env.get_top_state())
        output = policy.forward(encoded.features, encoded.fa_embeddings)
        stay_probability = stable_sigmoid(float(output.stay_logits[0]))
        greedy = policy.greedy_action(encoded)
        action = ContinuousPlacementTopAction(
            stay=greedy.stay,
            target_positions_normalized=greedy.target_positions_normalized.copy(),
            duration=EXECUTED_DURATION,
        )
        action.validate(config)
        current = encoded.current_positions_meters.copy()
        current_normalized = continuous_positions_to_feasible_normalized(current, config)
        executed_target = (
            current_normalized
            if action.stay
            else action.target_positions_normalized.copy()
        )
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            result = eval_env.step_top(action)
        invalid_count = invalid_log2_warning_count(recorded)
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
        validate_transition_provenance(
            transition_provenance(config, eval_env), expected_provenance
        )
        reward = canonical_reward_breakdown(eval_env, result)
        projection = continuous_action_projection_diagnostics(
            current,
            output.position_logits[0],
            executed_target,
            config,
            radius_wavelengths=policy.position_radius_wavelengths,
        )
        phase = extract_phase1_rows(
            eval_env.last_fast_records,
            update=update_index,
            global_step=-1,
            source=phase_source,
            evaluation_state_id=int(state_id),
            invalid_log2_count=invalid_count,
        )
        all_phase.extend(phase)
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
            "finite_actual_hbf_sensing_utility": bool(
                np.isfinite(float(result.sensing_avg))
            ),
            "actual_hbf_metric_available": all(
                row.get("actual_hbf_metric_available") is True for row in intervals
            ),
            "actual_hbf_reward_authority_confirmed": all(
                row.get("hbf_reward_authority_confirmed") is True
                for row in intervals
            ),
            "checkpoint_provenance_valid": bool(source_tree_hash),
            "invalid_log2_warning_count_zero": invalid_count == 0,
        }
        row = {
            **frozen["metadata"],
            "update": update_index,
            "historical_checkpoint_001_baseline_reused": True,
            "baseline_top_reward_checkpoint_001": float(baseline["top_reward"]),
            "baseline_sensing_utility_checkpoint_001": float(
                baseline["sensing_utility"]
            ),
            "top_reward": float(result.reward),
            "sensing_utility": float(result.sensing_avg),
            "sensing_reward_term": reward["sensing_reward_term"],
            "mean_communication_rate_bps": float(np.mean(result.rate_avg)),
            "per_user_communication_rate_bps": result.rate_avg,
            "stay_probability": stay_probability,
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
            "actual_hbf_metric_available": gate["actual_hbf_metric_available"],
            "actual_hbf_reward_authority_confirmed": gate[
                "actual_hbf_reward_authority_confirmed"
            ],
            "checkpoint_provenance_valid": gate["checkpoint_provenance_valid"],
            "invalid_log2_warning_count": invalid_count,
            "gate_checks": gate,
            "evaluation_valid": all(gate.values()),
        }
        rows.append(row)
        actions.append(
            action_diagnostic_row(
                phase_source,
                update_index,
                -1,
                int(state_id),
                stay_probability,
                action.stay,
                projection,
                phase,
            )
        )
    if capture_training_hashes(policy, critic) != learner_before:
        raise RuntimeError("matched evaluation mutated learner state")
    return rows, all_phase, actions


def extract_phase1_rows(
    records,
    *,
    update,
    global_step,
    source,
    invalid_log2_count,
    evaluation_state_id=None,
):
    rows = []
    for interval_index, record in enumerate(records):
        realized = record.get("realized_gap")
        hbf_result = None if realized is None else realized.hbf_result
        audit = {} if hbf_result is None else hbf_result.audit or {}
        phase1 = audit.get("phase1a_candidate") or {}
        phase1_attempts = audit.get("phase1_attempts", [])
        stage2_attempts = audit.get("stage2_candidate_attempts", [])
        phase1a_attempts = [
            attempt for attempt in phase1_attempts if attempt.get("phase") == "phase1a"
        ]
        phase1_runtime = float(
            sum(float(attempt.get("runtime_s", 0.0)) for attempt in phase1a_attempts)
        )
        stage2_runtime = float(audit.get("stage2_solve_time", 0.0) or 0.0)
        relative = np.asarray(
            phase1.get("relative_fairness_slack_by_object", []), dtype=float
        )
        absolute = np.asarray(
            phase1.get("absolute_min_epigraph_slack_by_object", []), dtype=float
        )
        total_slack = float(np.sum(relative) + np.sum(absolute))
        tiny_projection = bool(
            any(
                attempt.get("tiny_psd_projection_applied") is True
                for attempt in stage2_attempts
            )
        )
        primary_status = str(audit.get("primary_stage2_status", "not_recorded"))
        cold_status = str(audit.get("cold_primary_stage2_status", "not_run"))
        fallback_status = str(audit.get("fallback_status", "not_used"))
        direct_success = bool(
            audit.get("fallback_used") is not True
            and cold_status in {"not_run", ""}
            and primary_status in {"optimal", "optimal_inaccurate"}
        )
        rows.append(
            {
                "update": update,
                "source": source,
                "global_step": global_step,
                "evaluation_state_id": evaluation_state_id,
                "fast_interval_index": interval_index,
                "physical_state_hash": record.get("physical_state_hash"),
                "channel_hash": record.get("channel_hash"),
                "schedule_hash": record.get("schedule_hash"),
                "placement_hash": record.get("placement_hash"),
                "phase1_invoked": audit.get("phase1_enabled") is True,
                "phase1_reason": (
                    "scaled_epigraph_phase1_enabled"
                    if audit.get("phase1_enabled") is True
                    else "not_enabled"
                ),
                "phase1_status": audit.get("phase1a_status"),
                "phase1_total_slack": total_slack,
                "phase1_maximum_slack": phase1.get("maximum_sensing_slack"),
                "phase1_runtime_seconds": phase1_runtime,
                "phase1_anchor_hash": value_hash(phase1) if phase1 else "",
                "phase2_warm_started_from_phase1": audit.get(
                    "phase1a_anchor_warm_start_propagated"
                )
                is True,
                "primary_solver_status": primary_status,
                "cold_retry_status": cold_status,
                "fallback_status": fallback_status,
                "number_of_solver_attempts": len(phase1_attempts)
                + len(stage2_attempts),
                "tiny_psd_projection_used": tiny_projection,
                "invalid_log2_warning_count": invalid_log2_count,
                "phase2_runtime_seconds": stage2_runtime,
                "direct_phase2_success": direct_success,
                "phase1_zero_slack": bool(
                    audit.get("phase1a_status") == "zero_slack_feasible"
                    and total_slack <= float(audit.get("phase1a_slack_tolerance", 1e-8))
                ),
                "phase1_recovery": bool(
                    audit.get("phase1a_status") == "zero_slack_feasible"
                    and hbf_result is not None
                    and hbf_result.status == "ok"
                ),
                "survivor_element_count": audit.get("num_available_elements"),
                "hbf_status": None if hbf_result is None else hbf_result.status,
            }
        )
    return rows


def aggregate_phase1_usage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if not count:
        return {
            "fast_interval_count": 0,
            "phase1_invocation_fraction": 0.0,
            "phase1_zero_slack_fraction": 0.0,
            "phase1_recovery_fraction": 0.0,
            "direct_phase2_success_fraction": 0.0,
            "cold_retry_fraction": 0.0,
            "fallback_fraction": 0.0,
            "mean_phase1_runtime_seconds": 0.0,
            "median_phase1_runtime_seconds": 0.0,
            "max_phase1_runtime_seconds": 0.0,
            "mean_phase2_runtime_seconds": 0.0,
            "median_phase2_runtime_seconds": 0.0,
            "max_phase2_runtime_seconds": 0.0,
            "mean_total_m4_runtime_seconds": 0.0,
        }
    phase1_runtime = np.asarray(
        [float(row["phase1_runtime_seconds"]) for row in rows], dtype=float
    )
    phase2_runtime = np.asarray(
        [float(row["phase2_runtime_seconds"]) for row in rows], dtype=float
    )
    fraction = lambda key: float(np.mean([bool(row.get(key)) for row in rows]))
    return {
        "fast_interval_count": count,
        "phase1_invocation_fraction": fraction("phase1_invoked"),
        "phase1_zero_slack_fraction": fraction("phase1_zero_slack"),
        "phase1_recovery_fraction": fraction("phase1_recovery"),
        "direct_phase2_success_fraction": fraction("direct_phase2_success"),
        "cold_retry_fraction": float(
            np.mean(
                [row.get("cold_retry_status") not in {"not_run", ""} for row in rows]
            )
        ),
        "fallback_fraction": float(
            np.mean(
                [row.get("fallback_status") not in {"not_used", "not_run", ""} for row in rows]
            )
        ),
        "mean_phase1_runtime_seconds": float(np.mean(phase1_runtime)),
        "median_phase1_runtime_seconds": float(np.median(phase1_runtime)),
        "max_phase1_runtime_seconds": float(np.max(phase1_runtime)),
        "mean_phase2_runtime_seconds": float(np.mean(phase2_runtime)),
        "median_phase2_runtime_seconds": float(np.median(phase2_runtime)),
        "max_phase2_runtime_seconds": float(np.max(phase2_runtime)),
        "mean_total_m4_runtime_seconds": float(
            np.mean(phase1_runtime + phase2_runtime)
        ),
    }


def comprehensive_gradient_rows(update_index, update):
    actor = update.actor
    critic = update.critic
    specs = [
        ("actor", "all", "all", actor.gradient_norm, actor.clipped_gradient_norm),
        ("actor", "position", "position_head", actor.position_head_gradient_norm, None),
        ("actor", "position", "position_log_std", actor.position_log_std_gradient_norm, None),
        ("actor", "stay", "stay_head", actor.stay_head_gradient_norm, None),
        ("actor", "duration", "duration_head", actor.duration_head_gradient_norm, None),
        (
            "actor",
            "shared",
            "stay_duration_trunk",
            actor.stay_duration_trunk_gradient_norm,
            None,
        ),
        (
            "actor",
            "position",
            "position_trunk_all",
            actor.position_trunk_gradient_norm,
            None,
        ),
        ("critic", "value", "all", critic.gradient_norm, critic.clipped_gradient_norm),
    ]
    specs.extend(
        ("actor", "position", layer, norm, None)
        for layer, norm in actor.position_trunk_gradient_norm_by_layer.items()
    )
    rows = []
    for network, branch, layer, norm, clipped_norm in specs:
        diag = actor if network == "actor" else critic
        rows.append(
            {
                "update": update_index,
                "network": network,
                "branch": branch,
                "layer": layer,
                "gradient_norm": norm,
                "clipped_gradient_norm": clipped_norm,
                "finite": bool(np.isfinite(norm)),
                "nonzero": bool(norm > 0.0),
                "nonfinite_count": diag.nonfinite_gradient_count,
                "clipping_status": bool(diag.clipped_gradient_count > 0),
                "duration_head_policy_gradient_masked": True,
            }
        )
    return rows


def enriched_parameter_rows(update_index, before, after, update):
    rows = parameter_change_rows(update_index, before, after)
    for row in rows:
        delta = float(row.get("absolute_parameter_change_l2", 0.0))
        values = (
            row.get("relative_parameter_change"),
            delta,
            row.get("parameter_l2_before"),
            row.get("parameter_l2_after"),
            row.get("maximum_absolute_parameter_after"),
        )
        row["parameter_delta_norm"] = delta
        row["parameter_norm"] = row.get("parameter_l2_after")
        row["finite"] = bool(
            all(value is not None and np.isfinite(float(value)) for value in values)
        )
        row["nonzero_delta"] = bool(delta > 0.0)
        diag = update.actor if row.get("network") == "actor" else update.critic
        row["nonfinite_count"] = (
            0 if row.get("network") == "target_networks" else diag.nonfinite_gradient_count
        )
        row["clipping_status"] = (
            False
            if row.get("network") == "target_networks"
            else bool(diag.clipped_gradient_count > 0)
        )
    return rows


def position_trunk_parameter_delta(rows):
    trunk_layers = {
        "position_global_weight",
        "position_global_bias",
        "position_fa_weight",
        "position_fa_bias",
    }
    squared = sum(
        float(row["absolute_parameter_change_l2"]) ** 2
        for row in rows
        if row.get("network") == "actor" and row.get("layer") in trunk_layers
    )
    return float(np.sqrt(squared))


def position_continuity_gate(update, position_delta, gradient_rows):
    required = {
        row["layer"]: row
        for row in gradient_rows
        if row["layer"] in {"position_head", "position_log_std", "position_trunk_all"}
    }
    checks = {
        "position_head_gradient_finite_nonzero": bool(
            required["position_head"]["finite"] and required["position_head"]["nonzero"]
        ),
        "position_log_std_gradient_finite_nonzero": bool(
            required["position_log_std"]["finite"]
            and required["position_log_std"]["nonzero"]
        ),
        "position_trunk_gradient_finite_nonzero": bool(
            required["position_trunk_all"]["finite"]
            and required["position_trunk_all"]["nonzero"]
        ),
        "position_trunk_parameter_delta_finite_nonzero": bool(
            np.isfinite(position_delta) and position_delta > 0.0
        ),
        "all_actor_gradients_finite": bool(update.actor.gradients_finite),
        "all_critic_gradients_finite": bool(update.critic.gradients_finite),
    }
    return {**checks, "position_trunk_parameter_delta_l2": position_delta, "passed": all(checks.values())}


def policy_degradation_guard(update_index, evaluations, previous_updates):
    ratios = [float(row["reward_fraction_change_from_checkpoint_002"]) for row in evaluations]
    all_decline_40 = bool(ratios and all(value < -0.40 for value in ratios))
    current_mean = float(np.mean(ratios)) if ratios else 0.0
    prior_mean = None
    if previous_updates:
        prior = previous_updates[-1].get("degradation_guard", {})
        prior_mean = prior.get("mean_reward_fraction_change")
    consecutive_mean_30 = bool(
        prior_mean is not None and float(prior_mean) < -0.30 and current_mean < -0.30
    )
    failed = all_decline_40 or consecutive_mean_30
    reason = ""
    if all_decline_40:
        reason = f"all update-{update_index} matched rewards declined by more than 40%"
    elif consecutive_mean_30:
        reason = "mean matched reward declined by more than 30% in consecutive updates"
    return {
        "update": update_index,
        "reward_fraction_changes": ratios,
        "mean_reward_fraction_change": current_mean,
        "all_matched_decline_more_than_40_percent": all_decline_40,
        "consecutive_mean_decline_more_than_30_percent": consecutive_mean_30,
        "failed": failed,
        "reason": reason,
    }


def attach_checkpoint2_baseline(evaluations, baseline):
    for row in evaluations:
        base = baseline[int(row["evaluation_state_id"])]
        reward = float(row["top_reward"])
        base_reward = float(base["top_reward"])
        sensing = float(row["sensing_utility"])
        base_sensing = float(base["sensing_utility"])
        row["checkpoint_002_baseline_top_reward"] = base_reward
        row["reward_change_from_checkpoint_002"] = reward - base_reward
        row["reward_fraction_change_from_checkpoint_002"] = (
            (reward - base_reward) / max(abs(base_reward), 1e-12)
        )
        row["checkpoint_002_baseline_sensing_utility"] = base_sensing
        row["sensing_change_from_checkpoint_002"] = sensing - base_sensing


def persist_failed_transition(run_dir, manifest, context, env, caught, exc, config):
    failure_index = len(manifest["failures"])
    directory = run_dir / "failed_transitions" / f"failure_{failure_index:03d}"
    directory.mkdir(parents=True, exist_ok=False)
    records = copy.deepcopy(getattr(env, "last_fast_records", []))
    full_package = {
        **context,
        "post_failure_environment_snapshot": copy.deepcopy(env.get_full_snapshot()),
        "fast_records": records,
        "survivor_mapping": copy.deepcopy(getattr(env, "last_survivor_mapping", None)),
        "warning_records": warning_rows(caught),
        "exception_type": type(exc).__name__,
        "exception_message": str(exc),
        "warning_traceback": traceback.format_exc(),
        "runtime_breakdown": copy.deepcopy(getattr(env, "last_runtime_breakdown", {})),
    }
    atomic_write_pickle(directory / "full_replay_package.pkl", full_package)
    finalize_failed_transition_artifacts(
        run_dir, directory, manifest, full_package, config
    )


def finalize_failed_transition_artifacts(
    run_dir, directory, manifest, full_package, config
):
    records = copy.deepcopy(full_package.get("fast_records", []))
    solver = collect_solver_attempts(records)
    rate_rows = derive_rate_domain_rows(records, config)
    psd_rows = []
    warning_record_rows = full_package.get("warning_records", [])
    invalid_log2_count = sum(
        "log2" in str(row.get("message", "")).lower()
        for row in warning_record_rows
    )
    phase_rows = extract_phase1_rows(
        records,
        update=full_package.get("update"),
        global_step=full_package.get("global_step"),
        source="failed_transition",
        invalid_log2_count=invalid_log2_count,
    )
    for interval, record in enumerate(records):
        realized = record.get("realized_gap")
        hbf = None if realized is None else realized.hbf_result
        audit = {} if hbf is None else hbf.audit or {}
        for row in selected_psd_diagnostics(audit):
            psd_rows.append({"interval": interval, **row})
    atomic_write_json(directory / "solver_attempts.json", solver)
    write_csv(directory / "rate_domain_diagnostics.csv", rate_rows)
    write_csv(directory / "psd_diagnostics_by_block.csv", psd_rows)
    write_csv(directory / "phase1_solver_usage.csv", phase_rows)
    context = full_package
    failure_index = int(directory.name.rsplit("_", maxsplit=1)[-1])
    summary = {
        "failure_index": failure_index,
        "directory": relative_path(directory),
        "update": context.get("update"),
        "global_step": context.get("global_step"),
        "state_hash": context.get("state_observation_hash"),
        "physical_state_hashes": [row.get("physical_state_hash") for row in records],
        "placement_hashes": [row.get("placement_hash") for row in records],
        "channel_hashes": [row.get("channel_hash") for row in records],
        "schedule_hashes": [row.get("schedule_hash") for row in records],
        "exception_type": full_package.get("exception_type"),
        "exception_message": full_package.get("exception_message"),
        "full_package_sha256": file_sha256(directory / "full_replay_package.pkl"),
        "optimizer_step_forbidden": True,
    }
    atomic_write_json(directory / "failure_summary.json", summary)
    retained = [
        row for row in manifest["failures"] if row.get("directory") != summary["directory"]
    ]
    manifest["failures"] = sorted(
        [*retained, summary], key=lambda row: int(row["failure_index"])
    )
    atomic_write_json(run_dir / "failed_transition_manifest.json", manifest)
    return summary, phase_rows


def repair_failed_transition_artifacts(
    run_dir,
    config,
    *,
    focused_test_result="not_recorded",
    legacy_subset_result="not_recorded",
):
    manifest_path = run_dir / "failed_transition_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "schema_version": "layer1_failed_transition_manifest_v1",
            "failures": [],
        }
    repaired_phase_rows = []
    repaired_action_rows = []
    failure_runtime_rows = []
    failure_root = run_dir / "failed_transitions"
    for directory in sorted(failure_root.glob("failure_*")):
        package_path = directory / "full_replay_package.pkl"
        if not package_path.is_file():
            continue
        with package_path.open("rb") as handle:
            full_package = pickle.load(handle)
        _, phase_rows = finalize_failed_transition_artifacts(
            run_dir, directory, manifest, full_package, config
        )
        repaired_phase_rows.extend(phase_rows)
        projection = full_package.get("projection_diagnostics")
        if projection:
            repaired_action_rows.append(
                action_diagnostic_row(
                    "failed_transition",
                    full_package.get("update"),
                    full_package.get("global_step"),
                    None,
                    full_package.get("stay_probability"),
                    full_package.get("sampled_stay"),
                    projection,
                    phase_rows,
                )
            )
        failure_runtime_rows.append(
            {
                "update": full_package.get("update"),
                "global_step": full_package.get("global_step"),
                **full_package.get("runtime_breakdown", {}),
            }
        )
    if not manifest["failures"]:
        raise RuntimeError("no failed-transition replay package was found")

    merge_repaired_csv_rows(
        run_dir / "phase1_solver_usage.csv",
        repaired_phase_rows,
        replacement_source="failed_transition",
    )
    merge_repaired_csv_rows(
        run_dir / "policy_action_diagnostics.csv",
        repaired_action_rows,
        replacement_source="failed_transition",
    )

    summary_path = run_dir / "layer1_updates_003_004_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        first_failure = manifest["failures"][0]
        original_stop_reason = summary.get("stop_reason")
        summary["stop_reason"] = (
            f"{first_failure['exception_type']}: "
            f"{first_failure['exception_message']}"
        )
        summary["failed_transition_count"] = len(manifest["failures"])
        summary["failed_transition_phase1_usage"] = aggregate_phase1_usage(
            repaired_phase_rows
        )
        summary["failed_transition_runtime_breakdown"] = failure_runtime_rows
        summary["matched_evaluations"] = {
            str(index): read_csv_rows(
                run_dir / f"matched_evaluation_update_{index:03d}.csv"
            )
            for index in (3, 4)
        }
        if focused_test_result != "not_recorded":
            summary["focused_test_result"] = str(focused_test_result)
        if legacy_subset_result != "not_recorded":
            summary["legacy_subset_result"] = str(legacy_subset_result)
        publish_path = run_dir / "git_publish_report.json"
        if publish_path.is_file():
            summary["git_publication"] = json.loads(
                publish_path.read_text(encoding="utf-8")
            )
        summary["artifact_repair"] = {
            "reason": "failed-transition rate-domain export omitted the required config",
            "original_stop_reason": original_stop_reason,
            "training_source_tree_hash": summary.get(
                "source_implementation_hashes", {}
            ).get("source_tree_hash"),
            "post_run_diagnostic_sha256": file_sha256(Path(__file__)),
            "environment_or_optimizer_reexecuted": False,
            "underlying_failure_recovered_from_full_replay_package": True,
        }
        atomic_write_json(summary_path, summary)
        atomic_write_text(
            run_dir / "LAYER1_UPDATES_003_004_REPORT.md", render_report(summary)
        )
    return manifest


def merge_repaired_csv_rows(path, repaired_rows, *, replacement_source):
    retained = [
        row
        for row in read_csv_rows(path)
        if row.get("source") != replacement_source
    ]
    write_csv(path, [*retained, *repaired_rows])


def read_csv_rows(path):
    if not path.is_file() or not path.stat().st_size:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def action_diagnostic_row(
    source,
    update,
    global_step,
    evaluation_state_id,
    stay_probability,
    stay,
    projection,
    phase_rows,
):
    survivors = [row.get("survivor_element_count") for row in phase_rows]
    return {
        "source": source,
        "update": update,
        "global_step": global_step,
        "evaluation_state_id": evaluation_state_id,
        "stay_probability": stay_probability,
        "sampled_stay": stay,
        "raw_position_residual_norm": projection["raw_position_residual_norm"],
        "physical_target_displacement_l2_m": projection[
            "physical_target_displacement_l2_m"
        ],
        "mean_element_displacement_m": projection["mean_element_displacement_m"],
        "maximum_element_displacement_m": projection["max_element_displacement_m"],
        "track_clipping_count": projection["num_track_clips"],
        "spacing_adjustment_count": projection["num_spacing_adjustments"],
        "sorting_reorder_count": projection["num_sort_reorders"],
        "action_projection_changed": projection["action_projection_changed"],
        "survivor_count_per_fast_interval": survivors,
    }


def policy_action_trends(rows):
    result = {}
    for update in (2, 3, 4):
        selected = [
            row
            for row in rows
            if int(row.get("update", -1)) == update
            and row.get("source") in {"sampled_rollout", "checkpoint_002_baseline"}
        ]
        if not selected:
            continue
        result[str(update)] = {
            "action_count": len(selected),
            "mean_stay_probability": float(
                np.mean([float(row["stay_probability"]) for row in selected])
            ),
            "sampled_stay_fraction": float(
                np.mean([bool(row["sampled_stay"]) for row in selected])
            ),
            "projection_changed_fraction": float(
                np.mean([bool(row["action_projection_changed"]) for row in selected])
            ),
            "mean_element_displacement_m": float(
                np.mean([float(row["mean_element_displacement_m"]) for row in selected])
            ),
            "maximum_element_displacement_m": float(
                np.max([float(row["maximum_element_displacement_m"]) for row in selected])
            ),
            "track_clipping_count": int(
                sum(int(row["track_clipping_count"]) for row in selected)
            ),
        }
    return result


def update_fits_runtime_budget(update_index, started, cap_seconds, runtime_rows, baseline_seconds):
    elapsed = time.perf_counter() - started
    if update_index == 3:
        forecast = max(3600.0, 1.2 * max(baseline_seconds, 1.0) * 3.0)
    else:
        if not runtime_rows:
            return False
        prior = float(runtime_rows[-1]["total_update_cycle_seconds"])
        prior_eval = float(runtime_rows[-1]["matched_evaluation_seconds"])
        forecast = 1.20 * (prior + prior_eval)
    return bool(elapsed + forecast < cap_seconds)


def assert_fresh_on_policy_hashes(update_index, hashes, historical, transition_rows):
    if len(hashes) != ROLLOUT_STEPS or len(set(hashes)) != ROLLOUT_STEPS:
        raise RuntimeError(f"update {update_index} transition hashes are not four unique rows")
    prior = set(historical)
    for earlier in (3,):
        if earlier < update_index:
            prior.update(row["transition_hash"] for row in transition_rows[earlier])
    overlap = prior.intersection(hashes)
    if overlap:
        raise RuntimeError(f"update {update_index} reused transition hashes: {overlap}")


def load_update2_transition_hashes():
    path = UPDATE2_RUN / "rollout_transitions_update_002.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [str(row["transition_hash"]) for row in csv.DictReader(handle)]


def build_timing_row(
    update_index,
    rollout_seconds,
    collection,
    update,
    checkpoint_save,
    checkpoint_reload,
    matched,
    artifact,
    total,
):
    neural = float(
        update.gae_seconds
        + update.actor.forward_backward_seconds
        + update.actor.optimizer_step_seconds
        + update.critic.forward_backward_seconds
        + update.critic.optimizer_step_seconds
    )
    row = {
        "update": update_index,
        "rollout_collection_seconds": rollout_seconds,
        **collection,
        "gae_seconds": update.gae_seconds,
        "actor_forward_backward_seconds": update.actor.forward_backward_seconds,
        "actor_optimizer_step_seconds": update.actor.optimizer_step_seconds,
        "critic_forward_backward_seconds": update.critic.forward_backward_seconds,
        "critic_optimizer_step_seconds": update.critic.optimizer_step_seconds,
        "checkpoint_save_seconds": checkpoint_save,
        "checkpoint_reload_verify_seconds": checkpoint_reload,
        "matched_evaluation_seconds": matched,
        "artifact_export_seconds": artifact,
        "total_update_cycle_seconds": total,
        "neural_update_seconds": neural,
    }
    top = float(rollout_seconds + neural + checkpoint_save + checkpoint_reload + matched + artifact)
    row["top_level_accounted_seconds"] = top
    row["unattributed_overhead_seconds"] = max(total - top, 0.0)
    row["timing_reconciled"] = bool(top <= total + 0.1)
    return row


def zero_collection_runtime():
    return {
        "channel_build_seconds": 0.0,
        "layer2_scheduler_seconds": 0.0,
        "m4_stage1_seconds": 0.0,
        "phase1a_seconds": 0.0,
        "scaled_stage2_seconds": 0.0,
        "m4_total_solver_seconds": 0.0,
        "psd_postcheck_repair_seconds": 0.0,
        "hbf_factorization_seconds": 0.0,
        "actual_hbf_metric_seconds": 0.0,
        "queue_switching_seconds": 0.0,
        "reward_assembly_seconds": 0.0,
    }


def accumulate_collection_runtime(target, runtime, phase_rows):
    aliases = {
        "channel_build_seconds": "channel_build_seconds",
        "layer2_scheduler_seconds": "layer2_scheduler_seconds",
        "m4_stage1_seconds": "m4_stage1_seconds",
        "m4_total_solver_seconds": "m4_total_solver_seconds",
        "psd_postcheck_repair_seconds": "psd_postcheck_repair_seconds",
        "hbf_factorization_seconds": "hbf_factorization_seconds",
        "actual_hbf_metric_seconds": "actual_hbf_metric_seconds",
        "queue_switching_seconds": "queue_switching_seconds",
        "reward_assembly_seconds": "reward_assembly_seconds",
    }
    for target_key, source_key in aliases.items():
        target[target_key] += float(runtime.get(source_key, 0.0))
    target["phase1a_seconds"] += float(
        sum(float(row["phase1_runtime_seconds"]) for row in phase_rows)
    )
    target["scaled_stage2_seconds"] += float(
        sum(float(row["phase2_runtime_seconds"]) for row in phase_rows)
    )


def runtime_summary(rows, baseline_seconds):
    return {
        "completed_updates": len(rows),
        "checkpoint2_baseline_evaluation_seconds": float(baseline_seconds),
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
    action_rows,
    phase_rows,
    evaluation_rows,
    checkpoint_verifications,
):
    write_csv(run_dir / "rollout_transitions_update_003.csv", transition_rows[3])
    write_csv(run_dir / "rollout_transitions_update_004.csv", transition_rows[4])
    write_csv(run_dir / "update_metrics.csv", update_rows)
    write_csv(run_dir / "position_gradient_metrics.csv", gradient_rows)
    write_csv(run_dir / "parameter_change_metrics.csv", parameter_rows)
    write_csv(run_dir / "policy_action_diagnostics.csv", action_rows)
    write_csv(run_dir / "phase1_solver_usage.csv", phase_rows)
    write_csv(run_dir / "matched_evaluation_update_003.csv", evaluation_rows[3])
    write_csv(run_dir / "matched_evaluation_update_004.csv", evaluation_rows[4])
    atomic_write_json(
        run_dir / "checkpoint_verification.json",
        {"checkpoints": checkpoint_verifications},
    )


def git_artifact_exclusion_reason(path: str | Path, size_bytes: int) -> str:
    value = str(path).replace("\\", "/").lower()
    if size_bytes > 25 * 1024 * 1024:
        return "over_25mb"
    if any(value.endswith(suffix) for suffix in (".npz", ".npy", ".mat", ".pkl")):
        return "binary_checkpoint_or_array"
    if "checkpoint_" in value or "/__pycache__/" in f"/{value}":
        return "checkpoint_or_cache"
    return ""


def compact_source_identity(source):
    return {
        key: source[key]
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


def render_report(summary):
    updates = {int(row["update"]): row for row in summary["updates"]}
    update3 = updates.get(3)
    matched3 = summary.get("matched_evaluations", {}).get("3", [])
    checkpoint3 = next(
        (
            row
            for row in summary.get("checkpoint_verification", [])
            if int(row.get("checkpoint", -1)) == 3
        ),
        None,
    )
    publication = summary.get("git_publication", {})
    phase3 = {} if update3 is None else update3["phase1_usage"]
    failed_phase = summary.get("failed_transition_phase1_usage", {})
    trends = summary.get("policy_action_trends", {})
    trend2 = trends.get("2", trends.get(2, {}))
    trend3 = trends.get("3", trends.get(3, {}))
    matched_text = ", ".join(
        (
            f"state {row.get('evaluation_state_id')}: reward {row.get('top_reward')}, "
            f"sensing {row.get('sensing_utility')}, fractional reward change "
            f"{row.get('reward_fraction_change_from_checkpoint_002')}"
        )
        for row in matched3
    ) or "not available"
    runtime3 = next(
        (
            row
            for row in summary.get("runtime", {}).get("rows", [])
            if int(row.get("update", -1)) == 3
        ),
        {},
    )
    failure_runtime = next(
        iter(summary.get("failed_transition_runtime_breakdown", [])), {}
    )
    lines = [
        "# Layer-1 Updates 003-004 Continuation",
        "",
        "This was a bounded continuation smoke. It does not establish convergence or policy improvement.",
        "",
        "## 1. Initial Git And Authentication",
        "",
        f"Branch `{summary['git_preflight']['current_branch']}`; origin `{summary['git_preflight']['origin_url']}`. Remote read and push dry-run authentication passed before training.",
        "",
        "## 2. Baseline PASS_UPDATE2 Publication",
        "",
        f"Commit `{summary['git_preflight']['baseline_commit_hash']}` was pushed to `{summary['git_preflight']['baseline_remote_branch']}`; result `{summary['git_preflight']['baseline_push_result']}`.",
        "",
        "## 3. Starting Checkpoint 002",
        "",
        f"Independent reload `{summary['starting_checkpoint_verification'].get('reload_verified')}`; actor/critic optimizer counters `{summary['starting_checkpoint_verification'].get('actor_optimizer_step')}` / `{summary['starting_checkpoint_verification'].get('critic_optimizer_step')}`; rollout size `{summary['starting_checkpoint_verification'].get('rollout_size')}`; realized-HBF reward authority `{summary['starting_checkpoint_verification'].get('actual_hbf_reward_authority')}`.",
        "",
        "## 4. Frozen Identities",
        "",
        f"Physical `{summary['provenance']['physical_hash']}`; M3 `{summary['provenance']['M3_hash']}`; A2 `{summary['provenance']['frozen_A2_hash']}`; M4 `{summary['provenance']['M4_effective_hash']}` / `{summary['provenance']['M4_hash_schema']}`; source tree `{summary['source_implementation_hashes']['source_tree_hash']}`. All frozen identities matched.",
        "",
        "## 5. Update 3 Rollout And Optimizer",
        "",
        f"Four fresh transitions and eight fast intervals completed. Actor/critic counters advanced exactly once to `{None if update3 is None else update3['actor_optimizer_steps_after']}` / `{None if update3 is None else update3['critic_optimizer_steps_after']}`; rollout was consumed exactly once and cleared.",
        "",
        "## 6. Update 4 Result",
        "",
        f"Update 4 stopped on its first fresh transition before any optimizer step: `{summary['stop_reason']}`. One of two executed intervals failed HBF relative-fairness postchecks; the partial rollout was forbidden from training.",
        "",
        "## 7. Fresh On-Policy Proof",
        "",
        f"Training regime `{summary['training_regime']}`; replay `{summary['off_policy_replay']}`. Update 3 has `{None if update3 is None else update3['new_environment_transitions']}` unique transition hashes checked against update 2, and duration was externally fixed to `{summary['executed_duration']}` with the duration-head policy-gradient term masked.",
        "",
        "## 8. Actor And Critic Losses",
        "",
        f"Update 3 actor loss `{None if update3 is None else update3['actor_loss']}`; critic loss `{None if update3 is None else update3['critic_loss']}`; both finite. Update 4 had no neural update.",
        "",
        "## 9. Gradients And Parameter Deltas",
        "",
        f"Update 3 actor/critic total gradient norms were finite. Position head/log-std/trunk norms were `{None if update3 is None else update3['position_head_gradient_norm']}`, `{None if update3 is None else update3['position_log_std_gradient_norm']}`, and `{None if update3 is None else update3['position_trunk_gradient_norm']}`. Branch/layer parameter norms and deltas are in `position_gradient_metrics.csv` and `parameter_change_metrics.csv`; duration head deltas are zero because its learning term was masked.",
        "",
        "## 10. Position-Trunk Continuity",
        "",
        f"Gate passed `{None if update3 is None else update3['position_continuity_gate']['passed']}` with finite nonzero trunk delta `{None if update3 is None else update3['position_trunk_parameter_delta_l2']}`.",
        "",
        "## 11. Policy Action And Projection Trends",
        "",
        f"Checkpoint 002 to update 3: mean stay probability `{trend2.get('mean_stay_probability')}` to `{trend3.get('mean_stay_probability')}`; sampled-stay fraction `{trend2.get('sampled_stay_fraction')}` to `{trend3.get('sampled_stay_fraction')}`; mean displacement `{trend2.get('mean_element_displacement_m')}` m to `{trend3.get('mean_element_displacement_m')}` m; projection-change fraction remained `{trend3.get('projection_changed_fraction')}`. Update-4 failed-action diagnostics are retained locally.",
        "",
        "## 12. Phase-I Use And Runtime",
        "",
        f"Update 3 invocation/zero-slack/recovery fractions `{phase3.get('phase1_invocation_fraction')}` / `{phase3.get('phase1_zero_slack_fraction')}` / `{phase3.get('phase1_recovery_fraction')}`; mean Phase-I/Phase-II/M4 times `{phase3.get('mean_phase1_runtime_seconds')}` / `{phase3.get('mean_phase2_runtime_seconds')}` / `{phase3.get('mean_total_m4_runtime_seconds')}` seconds. Failed update-4 transition invocation/zero-slack/recovery `{failed_phase.get('phase1_invocation_fraction')}` / `{failed_phase.get('phase1_zero_slack_fraction')}` / `{failed_phase.get('phase1_recovery_fraction')}`.",
        "",
        "## 13. Direct, Cold, And Fallback Use",
        "",
        f"Update 3 direct/cold/fallback fractions `{phase3.get('direct_phase2_success_fraction')}` / `{phase3.get('cold_retry_fraction')}` / `{phase3.get('fallback_fraction')}`. Failed update-4 transition: `{failed_phase.get('direct_phase2_success_fraction')}` / `{failed_phase.get('cold_retry_fraction')}` / `{failed_phase.get('fallback_fraction')}`; the failed interval rejected primary and cold candidates on relative fairness, then rejected fallback on material PSD failure.",
        "",
        "## 14. Physical And HBF Safety",
        "",
        "All four accepted update-3 transitions and both matched evaluations had gamma/rate fractions 1, valid raw and factorized power, valid factorization, realized-HBF metric availability and authority, and zero invalid-log2 warnings. The update-4 failed interval had null HBF utility and was rejected.",
        "",
        "## 15. Matched Rewards And Sensing",
        "",
        f"Update 3 matched evaluations: {matched_text}. These observations are safety diagnostics, not evidence of policy improvement.",
        "",
        "## 16. Policy-Degradation Guard",
        "",
        f"Update 3 guard failed `{None if update3 is None else update3['degradation_guard']['failed']}`; mean reward fractional change `{None if update3 is None else update3['degradation_guard']['mean_reward_fraction_change']}`. Update 4 did not complete and therefore has no matched guard result.",
        "",
        "## 17. Checkpoint Reloads",
        "",
        f"Checkpoint 003 reload verified `{None if checkpoint3 is None else checkpoint3.get('reload_verified')}`; actor `{None if checkpoint3 is None else checkpoint3.get('actor_parameter_hash')}`; critic `{None if checkpoint3 is None else checkpoint3.get('critic_parameter_hash')}`. Checkpoint 004 was not created.",
        "",
        "## 18. Runtime Breakdown",
        "",
        f"Checkpoint-002 matched baseline `{summary['runtime'].get('checkpoint2_baseline_evaluation_seconds')}` s; update-3 rollout `{runtime3.get('rollout_collection_seconds')}` s; matched evaluation `{runtime3.get('matched_evaluation_seconds')}` s; pure neural update `{runtime3.get('neural_update_seconds')}` s; total update cycle `{runtime3.get('total_update_cycle_seconds')}` s. Failed update-4 transition M4/queue times `{failure_runtime.get('m4_total_solver_seconds')}` / `{failure_runtime.get('queue_switching_seconds')}` s.",
        "",
        "## 19. Tests",
        "",
        f"Recorded pre-run focused result `{summary['focused_test_result']}` and legacy result `{summary['legacy_subset_result']}`. Post-run results are stored in the corresponding text files after publication validation.",
        "",
        "## 20. Git Diff Check",
        "",
        "Final `git diff --check` status is recorded in the lightweight release evidence and publication report.",
        "",
        "## 21. Files Excluded From Git",
        "",
        "Checkpoint 003, NPZ/PKL state, the 128 MB full replay package, raw run CSV/JSON traces, and caches remain local. Paths, sizes, and SHA-256 values are recorded in the local-artifact manifest.",
        "",
        "## 22. Final Commit",
        "",
        f"`{publication.get('final_commit_hash')}`.",
        "",
        "## 23. Remote Branch And Push",
        "",
        f"Branch `{publication.get('baseline_remote_branch', summary['git_preflight']['baseline_remote_branch'])}`; result `{publication.get('final_push_result')}`; remote hash verified `{publication.get('remote_hash_verified')}`.",
        "",
        "## 24. Pull Request",
        "",
        f"`{publication.get('pull_request_url')}`. The GitHub CLI was unavailable, so a pushed branch is sufficient.",
        "",
        "## 25. Final Classification",
        "",
        f"`{summary['final_classification']}`.",
        "",
        "## 26. Later Updates 5-10",
        "",
        f"Authorized: `{summary['update5_to_10_smoke_authorized']}`. Formal training is not authorized.",
    ]
    return "\n".join(lines) + "\n"


def write_exact_commands(run_dir, args):
    commands = [
        ".\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_layer1_updates_003_004_continuation.py tests\\test_scaled_epigraph_phase1.py tests\\test_gram_whitened_stage2.py tests\\test_rate_domain_safety.py tests\\test_psd_reward_readiness_hardening.py tests\\test_continuous_layer1.py tests\\test_partial_service_switching.py",
        ".\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_hbf_full_covariance.py tests\\test_active_user_qos_and_hbf_service.py tests\\test_partial_service_switching.py",
        f".\\.venv\\Scripts\\python.exe -m diagnostics.layer1_updates_003_004_continuation --run-dir {relative_path(Path(args.run_dir).resolve())} --max-hours {args.max_hours}",
        "git diff --check",
    ]
    atomic_write_text(run_dir / "exact_commands.txt", "\n".join(commands) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        atomic_write_text(path, "")
        return
    fields: list[str] = []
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


def atomic_write_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
    temporary.replace(path)


def warning_rows(records: Iterable[warnings.WarningMessage]):
    return [
        {
            "category": record.category.__name__,
            "message": str(record.message),
            "filename": str(record.filename),
            "lineno": int(record.lineno),
        }
        for record in records
    ]


def invalid_log2_warning_count(records: Iterable[warnings.WarningMessage]) -> int:
    return sum("log2" in str(record.message).lower() for record in records)


def csv_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist())
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, default=json_default)
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    if hasattr(value, "__dict__"):
        return vars(value)
    return str(value)


def stable_sigmoid(value: float) -> float:
    if value >= 0.0:
        return float(1.0 / (1.0 + np.exp(-value)))
    exp_value = float(np.exp(value))
    return float(exp_value / (1.0 + exp_value))


def softmax(values):
    array = np.asarray(values, dtype=float)
    shifted = array - float(np.max(array))
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials)


def relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def git_output(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    return completed.stdout.strip()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
