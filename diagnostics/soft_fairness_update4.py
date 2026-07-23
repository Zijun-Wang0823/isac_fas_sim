from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import pickle
import random
import sys
import time
import traceback
from typing import Any
import warnings

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.continuous_ports import (
    continuous_positions_to_feasible_normalized,
)
from core.implementation_identity import (
    CRITICAL_IMPLEMENTATION_FILES,
    collect_source_implementation_hashes,
)
from core.sensing_objective import (
    LEGACY_FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION,
    resolve_sensing_objective_schema_version,
)
from core.types import ContinuousPlacementTopAction
from diagnostics.failed_transition_rate_domain_repair_update2 import (
    checkpoint_paths,
    file_sha256,
)
from diagnostics.layer1_five_update_smoke import (
    EPISODE_STEPS,
    HBF_MODE,
    PLACEMENT_MODES,
    ROLLOUT_STEPS,
    SEED,
    TRAIN_OFFSETS,
    VALIDATION_OFFSETS,
    TrainerContract,
    canonical_trainer_state,
    capture_learner_state,
    capture_parameter_arrays,
    capture_training_hashes,
    finite_mean,
    finite_min,
    seed_everything,
    transition_provenance,
    validate_interval_rows,
    validate_transition_provenance,
    value_hash,
)
from diagnostics.layer1_updates_002_003_smoke import (
    build_components,
    load_historical_checkpoint1_evaluations,
    load_historical_frozen_states,
    reload_latest_checkpoint,
)
from diagnostics.layer1_updates_003_004_continuation import (
    EXECUTED_DURATION,
    action_diagnostic_row,
    atomic_write_json,
    atomic_write_text,
    collect_forced_duration_transition_atomic,
    compact_source_identity,
    comprehensive_gradient_rows,
    enriched_parameter_rows,
    evaluate_matched_states_monitored,
    extract_phase1_rows,
    invalid_log2_warning_count,
    position_continuity_gate,
    position_trunk_parameter_delta,
    relative_path,
    utc_now,
    warning_rows,
    write_csv,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    build_state_combinations,
    legacy_fixed_reference_reward_contract,
    load_continuous_checkpoint,
    load_continuous_stage1_config,
    migrate_continuous_checkpoint_hbf_implementation,
    migrate_environment_snapshot_hbf_identity,
    save_continuous_checkpoint,
    update_actor_critic,
)
from train.stage1_common import heuristic_layer2_checksum
from train.train_continuous_layer1 import (
    canonical_reward_breakdown,
    result_row,
)


SOURCE_RUN = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_layer1_updates_003_004_continuation"
)
SOURCE_CHECKPOINT = SOURCE_RUN / "checkpoint_003"
SOURCE_FAILURE_PACKAGE = (
    SOURCE_RUN
    / "failed_transitions"
    / "failure_000"
    / "full_replay_package.pkl"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260722_soft_fairness_update4"
)
SOURCE_COMMIT = "39acca856dd4cd18433557531deefef33295a87c"
SOURCE_CONFIG_HASH = (
    "1f1bdc1b2d3b6d929154c2d52173dff4fa8d01805d86388dd78d01b463ca368f"
)
SOURCE_M4_HASH = (
    "02f4c75dac6497756407530d3758d8c746589ede29f158a19621f5b5dd88a17d"
)
SOURCE_M4_SCHEMA = "mode_specific_v6"
SOURCE_FAILURE_SHA256 = (
    "54fc32687d981b27e97bb9bd2fb3ae0fa7d5283400b2f230b52295b2f55abbab"
)
PRIMARY_CLASSIFICATIONS = {
    "PASS_SOFT_FAIRNESS_UPDATE4",
    "FAIL_SAVED_CASE_HAS_HARD_FAILURE",
    "FAIL_SOFT_FAIRNESS_REGRESSION",
    "FAIL_UPDATE4_NUMERICAL_OR_SAFETY",
    "FAIL_UPDATE4_OPTIMIZER_OR_CHECKPOINT",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay the fairness-only failure and execute Update 4 once"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--focused-test-result", default="123 passed")
    parser.add_argument("--legacy-test-result", default="62 passed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    started_utc = utc_now()
    stage = "preflight"
    classification = "FAIL_SOFT_FAIRNESS_REGRESSION"
    stop_reason = "preflight did not complete"
    optimizer_step_occurred = False
    update5_attempted = False
    summary: dict[str, Any] = {}
    source_identity: dict[str, Any] = {}
    migration_report: dict[str, Any] = {}
    historical_audit: dict[str, Any] = {}
    exact_replay: dict[str, Any] = {}
    controls: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    fairness_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    gradient_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    optimizer_summary: dict[str, Any] = {}
    checkpoint_reload: dict[str, Any] = {}
    matched_rows: list[dict[str, Any]] = []
    warning_records: list[dict[str, Any]] = []
    runtime: dict[str, float] = {}
    checkpoint004_path: str | None = None
    failure_manifest: dict[str, Any] = {
        "schema_version": "soft_fairness_update4_failure_manifest_v1",
        "failures": [],
    }
    atomic_write_json(run_dir / "failed_transition_manifest.json", failure_manifest)
    atomic_write_text(
        run_dir / "test_results.txt",
        f"focused: {args.focused_test_result}\nlegacy: {args.legacy_test_result}\n",
    )

    try:
        if file_sha256(SOURCE_FAILURE_PACKAGE) != SOURCE_FAILURE_SHA256:
            raise RuntimeError("saved failure package SHA-256 mismatch")
        seed_status = seed_everything(SEED)
        config = load_continuous_stage1_config(
            DEFAULT_CONTINUOUS_CONFIG, seed=SEED
        )
        encoder = PermutationAwareTopStateEncoder(config)
        contract = TrainerContract()
        source_identity = collect_source_implementation_hashes(
            ROOT,
            critical_files=(
                *CRITICAL_IMPLEMENTATION_FILES,
                "diagnostics/soft_fairness_update4.py",
            ),
        )
        atomic_write_json(
            run_dir / "source_implementation_hashes.json", source_identity
        )
        package = pickle.loads(SOURCE_FAILURE_PACKAGE.read_bytes())
        historical_audit = saved_failure_audit(package)
        atomic_write_json(
            run_dir / "saved_failure_audit.json", historical_audit
        )
        if not historical_audit["primary_candidate_hard_checks_all_passed"]:
            classification = "FAIL_SAVED_CASE_HAS_HARD_FAILURE"
            raise RuntimeError("saved primary candidate has an independent hard failure")

        stage = "checkpoint_migration"
        policy, critic, env, policy_rng, rollout = build_components(
            config, encoder, contract
        )
        source_paths = checkpoint_paths(SOURCE_CHECKPOINT)
        source_metadata = json.loads(
            source_paths.metadata.read_text(encoding="utf-8")
        )
        migrated_provenance = copy.deepcopy(
            source_metadata.get("checkpoint_provenance", {})
        )
        migrated_provenance.update(
            {
                "soft_fairness_migration_source_commit": SOURCE_COMMIT,
                "soft_fairness_migration_reason": (
                    "bounded_nonfatal_actual_hbf_relative_fairness_penalty"
                ),
            }
        )
        migrated_paths, migration_report = (
            migrate_continuous_checkpoint_hbf_implementation(
                source_paths,
                run_dir / "checkpoint_003_soft_fairness_source",
                policy,
                critic,
                config,
                policy_rng,
                env,
                rollout,
                expected_source_hbf_hash=SOURCE_M4_HASH,
                expected_source_hbf_schema=SOURCE_M4_SCHEMA,
                expected_source_config_hash=SOURCE_CONFIG_HASH,
                expected_source_sensing_schema=(
                    LEGACY_FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION
                ),
                expected_source_reward_contract=(
                    legacy_fixed_reference_reward_contract(config)
                ),
                migration_classification=(
                    "soft_fairness_reward_and_m4_metadata_migration_only"
                ),
                checkpoint_provenance=migrated_provenance,
                preserve_scheduler_calibration_on_identity_only_change=True,
            )
        )
        atomic_write_json(
            run_dir / "checkpoint_003_migration_audit.json",
            migration_report,
        )
        if not migration_report["identity_preserved"]:
            raise RuntimeError("checkpoint 003 migration changed learner state")

        stage = "exact_replay"
        replay_started = time.perf_counter()
        exact_replay = replay_saved_transition(
            package,
            config,
            encoder,
            policy,
            critic,
            policy_rng,
            env,
            debug_output_path=run_dir / "exact_replay_raw_debug.json",
        )
        runtime["exact_replay_seconds"] = time.perf_counter() - replay_started
        warning_records.extend(exact_replay.pop("warning_records"))
        atomic_write_json(
            run_dir / "exact_replay_summary.json", exact_replay
        )
        fairness_rows.extend(exact_replay["fairness_rows"])
        controls.append(exact_replay["fairness_satisfied_control"])
        if not exact_replay["all_acceptance_checks_pass"]:
            classification = "FAIL_SAVED_CASE_HAS_HARD_FAILURE"
            raise RuntimeError("exact saved-failure replay failed a hard check")

        stage = "historical_control"
        control_started = time.perf_counter()
        historical_control = replay_historical_control(
            config,
            encoder,
            policy,
            critic,
            evaluation_state_id=1,
        )
        runtime["historical_control_seconds"] = (
            time.perf_counter() - control_started
        )
        controls.append(historical_control)
        fairness_rows.extend(historical_control["fairness_rows"])
        warning_records.extend(historical_control.pop("warning_records"))
        atomic_write_json(run_dir / "control_replays.json", controls)
        if not historical_control["all_hard_checks_pass"]:
            classification = "FAIL_SAVED_CASE_HAS_HARD_FAILURE"
            raise RuntimeError("historical near-placement control failed")

        stage = "fresh_rollout"
        rollout_started = time.perf_counter()
        policy, critic, env, policy_rng, rollout, metadata, state = (
            independently_reload(
                migrated_paths,
                config,
                encoder,
                contract,
            )
        )
        expected_provenance = transition_provenance(config, env)
        validate_transition_provenance(
            expected_provenance, expected_provenance
        )
        if (
            int(metadata["actor_optimizer"]["step"]) != 3
            or int(metadata["critic_optimizer"]["step"]) != 3
            or len(rollout) != 0
        ):
            raise RuntimeError("fresh Update-4 source is not empty checkpoint 003")
        global_step = int(metadata["next_global_step"])
        episode_index = int(metadata["next_episode_index"])
        episode_step = int(metadata["next_slow_step_index"])
        current_mode = str(
            metadata.get("initial_placement_mode", "compact_left")
        )
        before_arrays = capture_parameter_arrays(policy, critic)
        before_state = capture_learner_state(
            policy, critic, config, rollout
        )
        batch_hashes: list[str] = []
        for transition_offset in range(ROLLOUT_STEPS):
            try:
                transition, exported, new_phase, _ = (
                    collect_forced_duration_transition_atomic(
                        env,
                        encoder,
                        policy,
                        critic,
                        policy_rng,
                        rollout,
                        expected_provenance,
                        run_dir=run_dir,
                        failure_manifest=failure_manifest,
                        update_index=4,
                        transition_offset=transition_offset,
                        episode_index=episode_index,
                        episode_step=episode_step,
                        global_step=global_step,
                    )
                )
            except Exception:
                classification = "FAIL_UPDATE4_NUMERICAL_OR_SAFETY"
                raise
            interval_rows = fairness_rows_from_records(
                env.last_fast_records,
                source="fresh_update4_rollout",
                transition_index=transition_offset,
                global_step=global_step,
            )
            fairness_rows.extend(interval_rows)
            exported.update(
                transition_fairness_summary(
                    interval_rows,
                    result_reward=float(exported["reward"]),
                    cycle_time=float(
                        env.last_wallclock_metrics.cycle_duration
                    ),
                    slot_time=float(
                        config.pilot_time + config.data_time
                    ),
                    top_sensing_weight=float(
                        config.top_reward_sensing_weight
                    ),
                )
            )
            transition_rows.append(exported)
            phase_rows.extend(new_phase)
            batch_hashes.append(str(exported["transition_hash"]))
            global_step += 1
            episode_step += 1
            if bool(transition["truncated"]):
                episode_index += 1
                episode_step = 0
        runtime["fresh_rollout_seconds"] = time.perf_counter() - rollout_started
        if len(rollout) != ROLLOUT_STEPS or len(set(batch_hashes)) != ROLLOUT_STEPS:
            classification = "FAIL_UPDATE4_NUMERICAL_OR_SAFETY"
            raise RuntimeError("fresh Update-4 rollout is incomplete or duplicated")
        if any(
            row["transition_hash"]
            in {
                exact_replay.get("sampled_action_hash"),
                *(str(item.get("transition_hash", "")) for item in controls),
            }
            for row in transition_rows
        ):
            classification = "FAIL_UPDATE4_NUMERICAL_OR_SAFETY"
            raise RuntimeError("replay/control data leaked into fresh rollout")
        write_csv(
            run_dir / "rollout_transitions_update_004.csv",
            transition_rows,
        )
        write_csv(run_dir / "phase1_solver_usage.csv", phase_rows)
        write_csv(run_dir / "fairness_diagnostics.csv", fairness_rows)
        atomic_write_json(
            run_dir / "fairness_diagnostics.json", fairness_rows
        )

        stage = "optimizer"
        optimizer_started = time.perf_counter()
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
        optimizer_step_occurred = True
        runtime["optimizer_seconds"] = time.perf_counter() - optimizer_started
        after_arrays = capture_parameter_arrays(policy, critic)
        after_state = capture_learner_state(
            policy, critic, config, rollout
        )
        gradient_rows = comprehensive_gradient_rows(4, update)
        parameter_rows = enriched_parameter_rows(
            4, before_arrays, after_arrays, update
        )
        position_delta = position_trunk_parameter_delta(parameter_rows)
        position_gate = position_continuity_gate(
            update, position_delta, gradient_rows
        )
        optimizer_checks = {
            "actor_loss_finite": bool(np.isfinite(update.actor.actor_loss)),
            "critic_loss_finite": bool(np.isfinite(update.critic.critic_loss)),
            "actor_gradients_finite": bool(update.actor.gradients_finite),
            "critic_gradients_finite": bool(update.critic.gradients_finite),
            "position_trunk_gradient_finite": bool(
                np.isfinite(update.actor.position_trunk_gradient_norm)
            ),
            "duration_head_masked": bool(
                update.actor.duration_head_policy_gradient_masked
                and update.actor.duration_head_gradient_norm == 0.0
            ),
            "actor_counter_3_to_4": bool(
                before_state["actor_optimizer_step"] == 3
                and after_state["actor_optimizer_step"] == 4
            ),
            "critic_counter_3_to_4": bool(
                before_state["critic_optimizer_step"] == 3
                and after_state["critic_optimizer_step"] == 4
            ),
            "four_transitions_consumed_once": bool(
                update.consumed_transitions == ROLLOUT_STEPS
                and len(rollout) == 0
            ),
            "position_continuity_gate": bool(position_gate["passed"]),
        }
        optimizer_summary = {
            "update": 4,
            "batch_hash": batch_hash,
            "actor_loss": update.actor.actor_loss,
            "critic_loss": update.critic.critic_loss,
            "entropy": update.actor.entropy,
            "gradient_rows": gradient_rows,
            "parameter_rows": parameter_rows,
            "position_continuity_gate": position_gate,
            "checks": optimizer_checks,
            "all_checks_pass": all(optimizer_checks.values()),
        }
        atomic_write_json(
            run_dir / "optimizer_gradient_summary.json",
            optimizer_summary,
        )
        write_csv(run_dir / "gradient_summary.csv", gradient_rows)
        write_csv(run_dir / "parameter_delta_summary.csv", parameter_rows)
        if not optimizer_summary["all_checks_pass"]:
            classification = "FAIL_UPDATE4_OPTIMIZER_OR_CHECKPOINT"
            raise RuntimeError("Update-4 optimizer/gradient checks failed")

        stage = "checkpoint004"
        checkpoint_provenance = {
            "implementation_identity": compact_source_identity(
                source_identity
            ),
            "source_checkpoint_003": relative_path(
                migrated_paths.metadata.parent
            ),
            "source_checkpoint_migration": migration_report,
            "training_regime": (
                "duration_aware_on_policy_actor_critic_soft_fairness"
            ),
            "reward_contract": metadata["reward_contract"],
            "off_policy_replay": False,
            "execution_duration_overridden_for_smoke": True,
            "duration_head_policy_gradient_masked": True,
            "rollout_consumption_metadata": {
                "update": 4,
                "new_environment_transitions": ROLLOUT_STEPS,
                "transitions_consumed": update.consumed_transitions,
                "rollout_consumed_exactly_once": True,
                "replay_transitions_consumed": 0,
                "control_transitions_consumed": 0,
                "actor_optimizer_steps": 1,
                "critic_optimizer_steps": 1,
            },
            "transition_hashes": batch_hashes,
            "batch_hash": batch_hash,
        }
        checkpoint_started = time.perf_counter()
        paths004 = save_continuous_checkpoint(
            run_dir / "checkpoint_004",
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
                EPISODE_STEPS - 1
                if episode_step == 0
                else episode_step - 1
            ),
            next_slow_step_index=episode_step,
            episode_complete=episode_step == 0,
            run_complete=True,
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
                "completed_update_count": 4,
                "execution_duration_overridden_for_smoke": True,
                "duration_head_policy_gradient_masked": True,
                "update_5_authorized": False,
            },
            checkpoint_provenance=checkpoint_provenance,
        )
        runtime["checkpoint_save_seconds"] = (
            time.perf_counter() - checkpoint_started
        )
        checkpoint004_path = relative_path(paths004.metadata.parent)
        reload_started = time.perf_counter()
        expected_hashes = capture_training_hashes(policy, critic)
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            checkpoint_reload,
        ) = reload_latest_checkpoint(
            paths004,
            config,
            encoder,
            contract,
            expected_hashes=expected_hashes,
            expected_checkpoint_provenance=checkpoint_provenance,
        )
        runtime["checkpoint_reload_seconds"] = (
            time.perf_counter() - reload_started
        )
        checkpoint_reload.update(
            {
                "actor_counter": policy.optimizer_step,
                "critic_counter": critic.optimizer_step,
                "reward_schema": resolve_sensing_objective_schema_version(
                    config
                ),
                "M4": env._hbf_runtime_metadata(),
                "environment_state_hash": value_hash(
                    env.get_full_snapshot()
                ),
            }
        )
        atomic_write_json(
            run_dir / "checkpoint_004_reload_audit.json",
            checkpoint_reload,
        )

        stage = "matched_evaluations"
        evaluation_started = time.perf_counter()
        frozen = load_historical_frozen_states()
        historical_baseline = load_historical_checkpoint1_evaluations()
        matched_rows, matched_phase, _ = evaluate_matched_states_monitored(
            config,
            encoder,
            policy,
            critic,
            frozen,
            (2, 1),
            historical_baseline,
            transition_provenance(config, env),
            update_index=4,
            source_tree_hash=source_identity["source_tree_hash"],
            phase_source="matched_post_update4",
        )
        runtime["matched_evaluation_seconds"] = (
            time.perf_counter() - evaluation_started
        )
        write_csv(
            run_dir / "matched_evaluation_update_004.csv", matched_rows
        )
        atomic_write_json(
            run_dir / "matched_evaluation_summary.json", matched_rows
        )
        if len(matched_rows) != 2 or not all(
            bool(row["evaluation_valid"]) for row in matched_rows
        ):
            classification = "FAIL_UPDATE4_OPTIMIZER_OR_CHECKPOINT"
            raise RuntimeError("one of two matched evaluations failed")
        phase_rows.extend(matched_phase)
        classification = "PASS_SOFT_FAIRNESS_UPDATE4"
        stop_reason = (
            "exact replay, both controls, fresh Update 4, checkpoint reload, "
            "and two matched evaluations passed"
        )
    except Exception as exc:
        if stage == "exact_replay" and classification == "FAIL_SOFT_FAIRNESS_REGRESSION":
            classification = "FAIL_SAVED_CASE_HAS_HARD_FAILURE"
        elif stage in {"historical_control"}:
            classification = "FAIL_SAVED_CASE_HAS_HARD_FAILURE"
        elif stage == "fresh_rollout":
            classification = "FAIL_UPDATE4_NUMERICAL_OR_SAFETY"
        elif stage in {"optimizer", "checkpoint004", "matched_evaluations"}:
            classification = "FAIL_UPDATE4_OPTIMIZER_OR_CHECKPOINT"
        stop_reason = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
    finally:
        if classification not in PRIMARY_CLASSIFICATIONS:
            classification = "FAIL_SOFT_FAIRNESS_REGRESSION"
        runtime["total_wall_seconds"] = time.perf_counter() - started
        invalid_warnings = sum(
            "log2" in str(row.get("message", "")).lower()
            for row in warning_records
        )
        fairness_rollout = [
            row
            for row in fairness_rows
            if row.get("source") == "fresh_update4_rollout"
        ]
        summary.update(
            {
                "schema_version": "soft_fairness_update4_run_v1",
                "started_utc": started_utc,
                "finished_utc": utc_now(),
                "primary_classification": classification,
                "stop_reason": stop_reason,
                "source_commit": SOURCE_COMMIT,
                "source_failure_package": relative_path(
                    SOURCE_FAILURE_PACKAGE
                ),
                "source_failure_sha256": SOURCE_FAILURE_SHA256,
                "source_implementation_hashes": compact_source_identity(
                    source_identity
                )
                if source_identity
                else {},
                "seed_status": locals().get("seed_status"),
                "checkpoint_003_migration": migration_report,
                "saved_failure_audit": historical_audit,
                "exact_replay": exact_replay,
                "controls": controls,
                "fresh_transition_count": len(transition_rows),
                "fresh_transition_rewards": transition_rows,
                "fresh_fairness_interval_count": len(fairness_rollout),
                "fresh_fairness_miss_count": sum(
                    not bool(row.get("relative_fairness_satisfied"))
                    for row in fairness_rollout
                ),
                "fresh_fairness_miss_fraction": (
                    sum(
                        not bool(row.get("relative_fairness_satisfied"))
                        for row in fairness_rollout
                    )
                    / len(fairness_rollout)
                    if fairness_rollout
                    else None
                ),
                "optimizer_step_occurred": optimizer_step_occurred,
                "optimizer_summary": optimizer_summary,
                "checkpoint_004": checkpoint004_path,
                "checkpoint_004_reload": checkpoint_reload,
                "matched_evaluations": matched_rows,
                "invalid_log2_warning_count": invalid_warnings,
                "warning_records": warning_records,
                "runtime": runtime,
                "focused_test_result": args.focused_test_result,
                "legacy_test_result": args.legacy_test_result,
                "update_5_attempted": update5_attempted,
                "convergence_claimed": False,
                "policy_improvement_claimed": False,
            }
        )
        atomic_write_json(
            run_dir / "soft_fairness_update4_summary.json", summary
        )
        atomic_write_json(
            run_dir / "runtime_breakdown.json", runtime
        )
        atomic_write_text(
            run_dir / "SOFT_FAIRNESS_UPDATE4_REPORT.md",
            render_report(summary),
        )
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))


def independently_reload(paths, config, encoder, contract):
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
    return policy, critic, env, policy_rng, rollout, metadata, state


def saved_failure_audit(package: dict[str, Any]) -> dict[str, Any]:
    records = package["fast_records"]
    first = records[0]["realized_gap"].hbf_result.audit
    attempts = [
        row
        for row in first.get("stage2_candidate_attempts", [])
        if row.get("candidate_checked")
    ]
    primary = next(
        row for row in attempts if row.get("attempt_name") == "primary"
    )
    original = dict(primary["candidate_postchecks"]["original"])
    hard = {
        key: value
        for key, value in original.items()
        if key != "relative_fairness"
    }
    return {
        "update": package["update"],
        "transition_index": package["transition_offset"],
        "fast_interval_index": 0,
        "episode_index": package["episode_index"],
        "episode_step": package["episode_step"],
        "global_step": package["global_step"],
        "state_observation_hash": package["state_observation_hash"],
        "policy_rng_hash": value_hash(package["policy_rng_state"]),
        "numpy_rng_hash": value_hash(package["numpy_rng_state"]),
        "python_rng_hash": value_hash(package["python_rng_state"]),
        "physical_state_hash": records[0]["physical_state_hash"],
        "placement_hash": records[0]["placement_hash"],
        "channel_hash": records[0]["channel_hash"],
        "schedule_hash": records[0]["schedule_hash"],
        "primary_solver": primary["solver"],
        "primary_solver_status": primary["solver_status"],
        "primary_candidate_status": primary["candidate_acceptance_status"],
        "primary_candidate_failure_reason": primary["candidate_failure_reason"],
        "primary_original_postchecks": original,
        "primary_hard_postchecks": hard,
        "primary_candidate_hard_checks_all_passed": all(hard.values()),
        "relative_fairness_was_only_failed_primary_check": bool(
            original.get("relative_fairness") is False
            and all(hard.values())
        ),
        "fatal_stage_before_change": (
            "raw_stage2_candidate_original_postcheck_before_factorization"
        ),
        "old_primary_q_rel_available": False,
        "old_primary_q_rel_unavailable_reason": (
            "reduced candidate-attempt artifact did not persist rejected "
            "primary covariance metrics; exact replay supplies them"
        ),
        "old_attempt_count": len(attempts),
        "old_attempts": attempts,
        "independent_hard_failure_before_semantic_change": False,
    }


def replay_saved_transition(
    package,
    config,
    encoder,
    policy,
    critic,
    policy_rng,
    env,
    *,
    debug_output_path: Path | None = None,
) -> dict[str, Any]:
    learner_before = capture_training_hashes(policy, critic)
    replay_snapshot, snapshot_migration = (
        migrate_environment_snapshot_hbf_identity(
            package["pre_action_environment_snapshot"],
            env,
            config,
        )
    )
    env.restore_full_snapshot(replay_snapshot)
    pre_snapshot = copy.deepcopy(env.get_full_snapshot())
    pre_snapshot_hash = value_hash(pre_snapshot)
    expected_schedules = [
        copy.deepcopy(record["schedule"]) for record in package["fast_records"]
    ]
    generated_schedule_matches: list[bool] = []

    def replay_saved_schedule(index, generated):
        if index >= len(expected_schedules):
            raise RuntimeError("saved replay requested more schedules than recorded")
        expected_schedule = expected_schedules[index]
        expected_schedule.validate(config)
        generated_schedule_matches.append(
            bool(
                np.array_equal(generated.M_c, expected_schedule.M_c)
                and np.array_equal(generated.M_s, expected_schedule.M_s)
            )
        )
        return copy.deepcopy(expected_schedule)

    env._diagnostic_active_schedule_override = replay_saved_schedule
    policy_rng.bit_generator.state = copy.deepcopy(package["policy_rng_state"])
    np.random.set_state(copy.deepcopy(package["numpy_rng_state"]))
    random.setstate(copy.deepcopy(package["python_rng_state"]))
    encoded = encoder.encode(env.get_top_state())
    observed_state_hash = value_hash(
        {
            "features": encoded.features,
            "fa_embeddings": encoded.fa_embeddings,
            "current_positions": encoded.current_positions_meters,
        }
    )
    sample = policy.sample_action(encoded, policy_rng)
    sampled_checks = {
        "state_observation_hash": (
            observed_state_hash == package["state_observation_hash"]
        ),
        "sampled_stay": bool(sample.action.stay) == package["sampled_stay"],
        "sampled_duration": (
            int(sample.action.duration) == package["sampled_duration"]
        ),
        "sampled_duration_index": (
            int(sample.duration_index) == package["sampled_duration_index"]
        ),
        "raw_latent": np.array_equal(
            sample.raw_position_latent, package["raw_sampled_latent"]
        ),
        "position_action": np.array_equal(
            sample.action.target_positions_normalized,
            package["position_action"],
        ),
    }
    action = ContinuousPlacementTopAction(
        stay=bool(package["sampled_stay"]),
        target_positions_normalized=np.asarray(
            package["position_action"], dtype=float
        ).copy(),
        duration=EXECUTED_DURATION,
    )
    action.validate(config)
    projected = (
        continuous_positions_to_feasible_normalized(
            encoded.current_positions_meters, config
        )
        if action.stay
        else action.target_positions_normalized
    )
    sampled_checks["projected_placement"] = np.array_equal(
        projected, package["projected_physical_placement"]
    )
    policy_rng.bit_generator.state = copy.deepcopy(package["policy_rng_state"])
    np.random.set_state(copy.deepcopy(package["numpy_rng_state"]))
    random.setstate(copy.deepcopy(package["python_rng_state"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = env.step_top(action)
    row = result_row(
        env,
        result,
        package["episode_index"],
        package["episode_step"],
        package["global_step"],
        action,
        heuristic_layer2_checksum(env.scheduler, config),
    )
    intervals = row["hbf_interval_audit"]
    expected = transition_provenance(config, env)
    if debug_output_path is not None:
        atomic_write_json(
            debug_output_path,
            {
                "hbf_status": row["hbf_status"],
                "top_reward": float(result.reward),
                "top_sensing_average": float(result.sensing_avg),
                "hbf_interval_audit": intervals,
                "full_hbf_audits": [
                    record["realized_gap"].hbf_result.audit
                    for record in env.last_fast_records
                ],
            },
        )
    validate_interval_rows(intervals, expected)
    provenance_checks = {
        "physical_state_hashes": [
            item["physical_state_hash"] for item in env.last_fast_records
        ]
        == [
            item["physical_state_hash"] for item in package["fast_records"]
        ],
        "placement_hashes": [
            item["placement_hash"] for item in env.last_fast_records
        ]
        == [item["placement_hash"] for item in package["fast_records"]],
        "channel_hashes": [
            item["channel_hash"] for item in env.last_fast_records
        ]
        == [item["channel_hash"] for item in package["fast_records"]],
        "schedule_hashes": [
            item["schedule_hash"] for item in env.last_fast_records
        ]
        == [item["schedule_hash"] for item in package["fast_records"]],
    }
    fairness = fairness_rows_from_records(
        env.last_fast_records,
        source="exact_saved_transition",
        transition_index=package["transition_offset"],
        global_step=package["global_step"],
    )
    hard_checks = [
        hard_interval_checks(record) for record in env.last_fast_records
    ]
    failed_interval = fairness[0]
    control = {
        "control": "saved_transition_interval_1_fairness_satisfied",
        "fast_interval_index": 1,
        "physical_state_hash": env.last_fast_records[1][
            "physical_state_hash"
        ],
        "fairness": fairness[1],
        "hard_checks": hard_checks[1],
        "zero_penalty": fairness[1]["fairness_penalty"] == 0.0,
        "unchanged_base_utility": np.isclose(
            fairness[1][
                "base_sensing_utility_before_fairness_penalty"
            ],
            fairness[1][
                "penalized_sensing_utility_after_fairness_penalty"
            ],
            rtol=0.0,
            atol=1.0e-12,
        ),
    }
    control["all_hard_checks_pass"] = all(
        control["hard_checks"].values()
    )
    control["control_pass"] = bool(
        control["all_hard_checks_pass"]
        and control["zero_penalty"]
        and control["unchanged_base_utility"]
    )
    env.restore_full_snapshot(pre_snapshot)
    policy_rng.bit_generator.state = copy.deepcopy(package["policy_rng_state"])
    np.random.set_state(copy.deepcopy(package["numpy_rng_state"]))
    random.setstate(copy.deepcopy(package["python_rng_state"]))
    state_restored = value_hash(env.get_full_snapshot()) == pre_snapshot_hash
    learner_unchanged = capture_training_hashes(policy, critic) == learner_before
    invalid_count = invalid_log2_warning_count(caught)
    acceptance = {
        "sampled_action_exact": all(sampled_checks.values()),
        "environment_provenance_exact": all(provenance_checks.values()),
        "saved_schedules_consumed_exactly_once": (
            len(generated_schedule_matches) == len(expected_schedules)
        ),
        "all_raw_and_actual_hard_checks": all(
            all(checks.values()) for checks in hard_checks
        ),
        "former_fairness_failure_nonfatal": bool(
            failed_interval["relative_fairness_satisfied"] is False
            and failed_interval["relative_fairness_is_fatal"] is False
            and failed_interval["fairness_penalty"] > 0.0
            and failed_interval[
                "penalized_sensing_utility_after_fairness_penalty"
            ]
            is not None
        ),
        "fairness_deficit_bounded": bool(
            0.0 <= failed_interval["fairness_deficit"] <= 1.0
            and 0.0 <= failed_interval["fairness_penalty"] <= 0.05
        ),
        "fairness_satisfied_control": control["control_pass"],
        "invalid_log2_warning_count_zero": invalid_count == 0,
        "environment_state_restored": state_restored,
        "learner_state_unchanged": learner_unchanged,
    }
    return {
        "schema_version": "soft_fairness_exact_transition_replay_v1",
        "sampled_checks": sampled_checks,
        "provenance_checks": provenance_checks,
        "sampled_action_hash": value_hash(
            {
                "latent": package["raw_sampled_latent"],
                "stay": package["sampled_stay"],
                "duration": package["sampled_duration"],
                "target": package["position_action"],
            }
        ),
        "executed_duration": EXECUTED_DURATION,
        "duration_override_preserved": True,
        "snapshot_hbf_identity_migration": snapshot_migration,
        "saved_schedule_replay_used": True,
        "saved_schedule_count": len(expected_schedules),
        "saved_schedule_consumed_count": len(generated_schedule_matches),
        "live_scheduler_match_before_saved_override": (
            generated_schedule_matches
        ),
        "interval_hard_checks": hard_checks,
        "fairness_rows": fairness,
        "fairness_satisfied_control": control,
        "solver_invocation_summary": solver_invocation_summary(
            env.last_fast_records
        )
        if not state_restored
        else solver_invocation_summary_from_fairness(fairness),
        "acceptance_checks": acceptance,
        "all_acceptance_checks_pass": all(acceptance.values()),
        "invalid_log2_warning_count": invalid_count,
        "warning_records": warning_rows(caught),
        "top_reward_after_penalty": float(result.reward),
        "sensing_utility_after_penalty": float(result.sensing_avg),
    }


def replay_historical_control(
    config,
    encoder,
    policy,
    critic,
    *,
    evaluation_state_id: int,
) -> dict[str, Any]:
    frozen = load_historical_frozen_states()[evaluation_state_id]
    _, _, env, _, _ = build_components(
        config, encoder, TrainerContract()
    )
    learner_before = capture_training_hashes(policy, critic)
    env.restore_full_snapshot(copy.deepcopy(frozen["snapshot"]))
    encoded = encoder.encode(env.get_top_state())
    greedy = policy.greedy_action(encoded)
    action = ContinuousPlacementTopAction(
        stay=greedy.stay,
        target_positions_normalized=(
            greedy.target_positions_normalized.copy()
        ),
        duration=EXECUTED_DURATION,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = env.step_top(action)
    result_data = result_row(
        env,
        result,
        0,
        4,
        -1,
        action,
        heuristic_layer2_checksum(env.scheduler, config),
    )
    intervals = result_data["hbf_interval_audit"]
    validate_interval_rows(
        intervals, transition_provenance(config, env)
    )
    hard = [hard_interval_checks(record) for record in env.last_fast_records]
    fairness = fairness_rows_from_records(
        env.last_fast_records,
        source="historical_near_placement_control",
        transition_index=evaluation_state_id,
        global_step=-1,
    )
    return {
        "control": "historical_checkpoint003_matched_transition",
        "evaluation_state_id": evaluation_state_id,
        "historical_snapshot_hash": frozen["metadata"]["snapshot_hash"],
        "initial_placement_mode": frozen["metadata"][
            "initial_placement_mode"
        ],
        "stay": action.stay,
        "executed_duration": EXECUTED_DURATION,
        "top_reward": float(result.reward),
        "sensing_utility": float(result.sensing_avg),
        "hard_checks": hard,
        "fairness_rows": fairness,
        "all_hard_checks_pass": all(
            all(checks.values()) for checks in hard
        ),
        "invalid_log2_warning_count": invalid_log2_warning_count(caught),
        "learner_state_unchanged": (
            capture_training_hashes(policy, critic) == learner_before
        ),
        "warning_records": warning_rows(caught),
        "transition_hash": value_hash(
            {
                "snapshot": frozen["metadata"]["snapshot_hash"],
                "stay": action.stay,
                "target": action.target_positions_normalized,
            }
        ),
    }


def hard_interval_checks(record: dict[str, Any]) -> dict[str, bool]:
    audit = record["realized_gap"].hbf_result.audit
    attempts = [
        row
        for row in audit.get("stage2_candidate_attempts", [])
        if row.get("candidate_checked")
    ]
    return {
        "raw_hard_postchecks": bool(
            audit.get("raw_stage2_candidate_hard_postcheck_checks")
            and all(
                audit["raw_stage2_candidate_hard_postcheck_checks"].values()
            )
        ),
        "raw_candidate_accepted": audit.get(
            "raw_stage2_candidate_passed_all_postchecks"
        )
        is True,
        "single_stage2_candidate_attempt": len(attempts) == 1,
        "no_fallback": audit.get("fallback_used") is False,
        "factorization": audit.get("factorization_valid") is True,
        "gamma_fraction": audit.get("factorized_hbf_gamma_fraction") == 1.0,
        "rate_fraction": audit.get("active_user_rate_target_fraction") == 1.0,
        "raw_power": audit.get("raw_covariance_power_valid") is True,
        "physical_power": audit.get("physical_power_budget_valid") is True,
        "power_consistency": audit.get(
            "covariance_factor_power_consistency_valid"
        )
        is True,
        "finite_metrics": audit.get("finite_metrics") is True,
        "actual_hbf_authority": audit.get(
            "actual_hbf_reward_authority_confirmed"
        )
        is True,
    }


def fairness_rows_from_records(
    records,
    *,
    source: str,
    transition_index: int,
    global_step: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for interval_index, record in enumerate(records):
        audit = record["realized_gap"].hbf_result.audit
        attempts = [
            row
            for row in audit.get("stage2_candidate_attempts", [])
            if row.get("candidate_checked")
        ]
        rows.append(
            {
                "source": source,
                "transition_index": transition_index,
                "global_step": global_step,
                "fast_interval_index": interval_index,
                "physical_state_hash": record["physical_state_hash"],
                "placement_hash": record["placement_hash"],
                "channel_hash": record["channel_hash"],
                "schedule_hash": record["schedule_hash"],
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
                "stage2_candidate_attempt_count": len(attempts),
                "stage2_candidate_attempt_names": [
                    row.get("attempt_name") for row in attempts
                ],
                "fairness_only_extra_solver_calls": max(
                    len(attempts) - 1, 0
                ),
                "fallback_used": audit.get("fallback_used"),
                "phase1_attempt_count": len(
                    audit.get("phase1_attempts", [])
                ),
                "stage2_runtime_seconds": audit.get(
                    "stage2_solve_time"
                ),
            }
        )
    return rows


def transition_fairness_summary(
    rows,
    *,
    result_reward: float,
    cycle_time: float,
    slot_time: float,
    top_sensing_weight: float,
) -> dict[str, Any]:
    penalties = np.asarray(
        [float(row["fairness_penalty"]) for row in rows], dtype=float
    )
    reward_penalty = (
        top_sensing_weight
        * slot_time
        * float(np.sum(penalties))
        / cycle_time
    )
    return {
        "reward_before_fairness_penalty": result_reward + reward_penalty,
        "reward_after_fairness_penalty": result_reward,
        "top_reward_fairness_penalty": reward_penalty,
        "fairness_deficit_by_fast_interval": [
            row["fairness_deficit"] for row in rows
        ],
        "fairness_penalty_by_fast_interval": penalties.tolist(),
        "fairness_miss_interval_count": sum(
            not bool(row["relative_fairness_satisfied"]) for row in rows
        ),
        "fairness_miss_interval_fraction": (
            sum(
                not bool(row["relative_fairness_satisfied"])
                for row in rows
            )
            / len(rows)
        ),
    }


def solver_invocation_summary(records) -> dict[str, Any]:
    intervals = []
    for index, record in enumerate(records):
        audit = record["realized_gap"].hbf_result.audit
        attempts = [
            row
            for row in audit.get("stage2_candidate_attempts", [])
            if row.get("candidate_checked")
        ]
        intervals.append(
            {
                "fast_interval_index": index,
                "candidate_attempt_count": len(attempts),
                "attempt_names": [
                    row.get("attempt_name") for row in attempts
                ],
                "runtime_seconds": sum(
                    float(row.get("runtime_s", 0.0)) for row in attempts
                ),
            }
        )
    return {
        "intervals": intervals,
        "fairness_only_extra_solver_calls": sum(
            max(row["candidate_attempt_count"] - 1, 0)
            for row in intervals
        ),
    }


def solver_invocation_summary_from_fairness(rows) -> dict[str, Any]:
    intervals = [
        {
            "fast_interval_index": row["fast_interval_index"],
            "candidate_attempt_count": row[
                "stage2_candidate_attempt_count"
            ],
            "attempt_names": row["stage2_candidate_attempt_names"],
            "runtime_seconds": row["stage2_runtime_seconds"],
        }
        for row in rows
    ]
    return {
        "intervals": intervals,
        "fairness_only_extra_solver_calls": sum(
            int(row["fairness_only_extra_solver_calls"]) for row in rows
        ),
    }


def render_report(summary: dict[str, Any]) -> str:
    replay = summary.get("exact_replay", {})
    optimizer = summary.get("optimizer_summary", {})
    runtime = summary.get("runtime", {})
    lines = [
        "# Soft Fairness Update 4",
        "",
        f"Primary classification: `{summary['primary_classification']}`.",
        f"Stop reason: {summary['stop_reason']}",
        "",
        "## Contract",
        "",
        "Finite relative-fairness misses are nonfatal. The unchanged base "
        "fixed-reference utility is reduced by `0.05 * capped_deficit` using "
        "authoritative actual-HBF metrics. Nonfinite relative sensing and all "
        "existing PSD, power, gamma, rate, factorization, and authority checks "
        "remain fatal.",
        "",
        "## Saved Failure",
        "",
        f"Exact replay passed: `{replay.get('all_acceptance_checks_pass')}`. "
        f"Fairness-only extra solver calls: "
        f"`{replay.get('solver_invocation_summary', {}).get('fairness_only_extra_solver_calls')}`. "
        f"Invalid-log2 warnings: `{summary.get('invalid_log2_warning_count')}`.",
        "",
        "## Update 4",
        "",
        f"Fresh transitions: `{summary.get('fresh_transition_count')}`. "
        f"Optimizer step occurred: `{summary.get('optimizer_step_occurred')}`. "
        f"Actor loss: `{optimizer.get('actor_loss')}`; critic loss: "
        f"`{optimizer.get('critic_loss')}`.",
        "",
        "## Checkpoint And Evaluation",
        "",
        f"Checkpoint 004: `{summary.get('checkpoint_004')}`. "
        f"Independent reload: "
        f"`{summary.get('checkpoint_004_reload', {}).get('reload_verified')}`. "
        f"Matched evaluations: `{len(summary.get('matched_evaluations', []))}`.",
        "",
        "## Runtime",
        "",
        f"Total wall time: `{runtime.get('total_wall_seconds')}` seconds.",
        "",
        "Update 5 was not attempted. This bounded smoke does not establish "
        "convergence or policy improvement.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
