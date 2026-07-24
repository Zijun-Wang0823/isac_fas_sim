from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import pickle
import random
import sys
import time
import traceback
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.implementation_identity import (
    CRITICAL_IMPLEMENTATION_FILES,
    collect_source_implementation_hashes,
)
from core.sensing_objective import resolve_sensing_objective_schema_version
from diagnostics.failed_transition_rate_domain_repair_update2 import (
    checkpoint_paths,
    file_sha256,
)
from diagnostics.layer1_five_update_smoke import (
    EPISODE_STEPS,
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
    seed_everything,
    transition_provenance,
    validate_transition_provenance,
    value_hash,
)
from diagnostics.layer1_updates_002_003_smoke import (
    load_historical_frozen_states,
    reload_latest_checkpoint,
)
from diagnostics.layer1_updates_003_004_continuation import (
    EXECUTED_DURATION,
    action_diagnostic_row,
    atomic_write_json,
    atomic_write_pickle,
    atomic_write_text,
    collect_forced_duration_transition_atomic,
    compact_source_identity,
    comprehensive_gradient_rows,
    enriched_parameter_rows,
    extract_phase1_rows,
    position_continuity_gate,
    position_trunk_parameter_delta,
    relative_path,
    utc_now,
    write_csv,
)
from diagnostics.soft_fairness_update4 import (
    fairness_rows_from_records,
    transition_fairness_summary,
)
from diagnostics.soft_fairness_updates_005_006 import (
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    EXPECTED_REWARD_SCHEMA,
    SOURCE_CHECKPOINT,
    advisory_category_counts,
    advisory_count,
    aggregate_advisory_audit,
    aggregate_fairness_audit,
    audit_checkpoint004,
    build_solver_advisory_rows,
    evaluate_fixed_matched_states,
    independently_reload,
    optimizer_gate,
    persist_matched_stage,
    update_critic_then_actor,
    validate_collected_transition,
    validate_fairness_rows,
    validate_on_policy_batch,
    load_historical_transition_hashes,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    build_state_combinations,
    load_continuous_stage1_config,
    save_continuous_checkpoint,
)
from train.terminal_solver_failure import (
    NORMAL_HBF_SUCCESS,
    SOLVER_FAILURE_TERMINAL,
    TERMINAL_SOLVER_FAILURE_SCHEMA,
    TerminalSolverFailureContract,
    audit_terminal_solver_failure_eligibility,
    compose_terminal_solver_failure_return,
    validate_terminal_transition,
)


SOURCE_COMMIT = "4540d52762eeb97e8e03c26530225c2bcbce3f02"
SOURCE_IMPLEMENTATION_HASH = (
    "f65f655cc232ced76b5f75b71b748d9e514b099bf8483f1d49273049fe3f497f"
)
FRESH_POLICY_RNG_SEED = 50505
HISTORICAL_RUN = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260723_soft_fairness_updates_005_006_retry03"
)
HISTORICAL_FAILURE_PACKAGE = (
    HISTORICAL_RUN
    / "failed_transitions"
    / "failure_000"
    / "full_replay_package.pkl"
)
HISTORICAL_CONTROL_PACKAGES = (
    HISTORICAL_RUN
    / "transition_packages"
    / "update_005_transition_000.pkl",
    HISTORICAL_RUN
    / "transition_packages"
    / "update_005_transition_001.pkl",
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260724_terminal_solver_failure_update5"
)
CLASSIFICATIONS = {
    "PASS_TERMINAL_SOLVER_FAILURE_UPDATE5",
    "PASS_TERMINAL_CONTRACT_ONLY",
    "FAIL_TERMINAL_CONTRACT",
    "FAIL_ON_POLICY_INTEGRITY",
    "FAIL_NUMERICAL_OR_SAFETY",
    "FAIL_GIT_PREFLIGHT",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Terminalize exhausted solver failures and run Update 5 only"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--focused-test-result", default="not_recorded")
    parser.add_argument("--legacy-test-result", default="not_recorded")
    parser.add_argument("--contract-test-result", default="not_recorded")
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
    classification = "FAIL_NUMERICAL_OR_SAFETY"
    stop_reason = "run did not complete"
    failure_manifest = {
        "schema_version": "terminal_solver_failure_update5_failures_v1",
        "failures": [],
    }
    atomic_write_json(run_dir / "failure_manifest.json", failure_manifest)

    source_identity: dict[str, Any] = {}
    checkpoint004_audit: dict[str, Any] = {}
    historical_replay: dict[str, Any] = {}
    historical_controls: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    fairness_rows: list[dict[str, Any]] = []
    advisory_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []
    gradient_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    checkpoint_reload_audit: dict[str, Any] = {}
    update_audit: dict[str, Any] = {}
    runtime: dict[str, Any] = {}
    latest_checkpoint = SOURCE_CHECKPOINT

    try:
        seed_status = seed_everything(SEED)
        config = load_continuous_stage1_config(
            DEFAULT_CONTINUOUS_CONFIG, seed=SEED
        )
        encoder = PermutationAwareTopStateEncoder(config)
        trainer_contract = TrainerContract()
        terminal_contract = TerminalSolverFailureContract()
        source_identity = collect_source_implementation_hashes(
            ROOT,
            critical_files=(
                *CRITICAL_IMPLEMENTATION_FILES,
                "train/terminal_solver_failure.py",
                "diagnostics/layer1_updates_003_004_continuation.py",
                "diagnostics/terminal_solver_failure_update5.py",
            ),
        )
        atomic_write_json(
            run_dir / "source_implementation_hashes.json", source_identity
        )

        stage = "checkpoint004_audit"
        paths004 = checkpoint_paths(SOURCE_CHECKPOINT)
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            state,
        ) = independently_reload(
            paths004, config, encoder, trainer_contract
        )
        checkpoint004_audit = audit_checkpoint004(
            paths004,
            policy,
            critic,
            env,
            rollout,
            metadata,
            state,
            source_identity,
        )
        atomic_write_json(
            run_dir / "checkpoint_004_audit.json", checkpoint004_audit
        )
        if not checkpoint004_audit["all_checks_pass"]:
            raise RuntimeError("checkpoint 004 audit failed")
        expected_provenance = transition_provenance(config, env)
        validate_transition_provenance(
            expected_provenance, expected_provenance
        )

        stage = "historical_failure_package_audit"
        historical_started = time.perf_counter()
        historical_replay = audit_historical_failure_package(
            config, trainer_contract.gamma_fast
        )
        historical_controls = [
            audit_historical_control(path)
            for path in HISTORICAL_CONTROL_PACKAGES
        ]
        runtime["historical_saved_package_audit_seconds"] = (
            time.perf_counter() - historical_started
        )
        atomic_write_json(
            run_dir / "historical_failure_terminalization.json",
            historical_replay,
        )
        atomic_write_json(
            run_dir / "historical_success_controls.json",
            historical_controls,
        )
        if not historical_replay["all_checks_pass"]:
            classification = "FAIL_TERMINAL_CONTRACT"
            raise RuntimeError("historical failure terminalization audit failed")
        if not all(row["all_checks_pass"] for row in historical_controls):
            raise RuntimeError("historical successful control audit failed")

        stage = "matched_pre_update5"
        frozen = load_historical_frozen_states()
        matched_started = time.perf_counter()
        (
            pre_matched,
            pre_advisories,
            pre_phases,
            pre_actions,
        ) = evaluate_fixed_matched_states(
            config,
            encoder,
            policy,
            critic,
            frozen,
            expected_provenance,
            stage_name="checkpoint_004_pre_update5",
            update_index=4,
            source_tree_hash=source_identity["source_tree_hash"],
        )
        runtime["pre_update_matched_seconds"] = (
            time.perf_counter() - matched_started
        )
        if not all(row["evaluation_valid"] for row in pre_matched):
            raise RuntimeError("pre-update matched evaluation failed")
        persist_matched_stage(
            run_dir, "checkpoint_004_pre_update5", pre_matched
        )
        matched_rows.extend(pre_matched)
        advisory_rows.extend(pre_advisories)
        phase_rows.extend(pre_phases)
        action_rows.extend(pre_actions)

        stage = "fresh_update5_rollout"
        policy_rng = np.random.default_rng(FRESH_POLICY_RNG_SEED)
        fresh_rng_initial_hash = value_hash(policy_rng.bit_generator.state)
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
        source_policy_hash = str(before_state["actor_parameter_hash"])
        source_critic_hash = str(before_state["critic_parameter_hash"])
        if len(rollout) != 0:
            classification = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("checkpoint 004 rollout is not empty")

        historical_hashes = set(load_historical_transition_hashes())
        historical_hashes.update(
            row["transition_hash"] for row in historical_controls
        )
        historical_action_hashes = {
            row["raw_action_hash"] for row in historical_controls
        }
        current_hashes: list[str] = []
        current_action_hashes: list[str] = []
        current_rows: list[dict[str, Any]] = []
        current_fairness: list[dict[str, Any]] = []
        current_advisories: list[dict[str, Any]] = []
        current_phases: list[dict[str, Any]] = []
        current_actions: list[dict[str, Any]] = []
        collection_started = time.perf_counter()

        for transition_offset in range(ROLLOUT_STEPS):
            pre_context = {
                "update": 5,
                "transition_offset": transition_offset,
                "global_step": global_step,
                "source_checkpoint": relative_path(SOURCE_CHECKPOINT),
                "source_policy_hash": source_policy_hash,
                "source_critic_hash": source_critic_hash,
                "pre_action_environment_snapshot": copy.deepcopy(
                    env.get_full_snapshot()
                ),
                "pre_action_continuation_state": copy.deepcopy(
                    env.get_continuation_state()
                ),
                "policy_rng_state": copy.deepcopy(
                    policy_rng.bit_generator.state
                ),
                "numpy_rng_state": copy.deepcopy(np.random.get_state()),
                "python_rng_state": copy.deepcopy(random.getstate()),
            }
            transition, exported, new_phases, new_action = (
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
                    update_index=5,
                    transition_offset=transition_offset,
                    episode_index=episode_index,
                    episode_step=episode_step,
                    global_step=global_step,
                    terminal_failure_contract=terminal_contract,
                    gamma_fast=trainer_contract.gamma_fast,
                )
            )
            outcome = str(exported["outcome_type"])
            records = (
                list(exported.pop("_terminal_records"))
                if outcome == SOLVER_FAILURE_TERMINAL
                else list(env.last_fast_records)
            )
            captured_warnings = list(
                exported.pop("warning_records", [])
            )
            captured_solver_records = list(
                exported.pop("solver_advisory_records", [])
            )
            valid_record_count = (
                int(exported["failed_interval_index"])
                if outcome == SOLVER_FAILURE_TERMINAL
                else len(records)
            )
            transition_fairness = fairness_rows_from_records(
                records[:valid_record_count],
                source=f"fresh_update5_{outcome}",
                transition_index=transition_offset,
                global_step=global_step,
            )
            if outcome == NORMAL_HBF_SUCCESS:
                exported.update(
                    transition_fairness_summary(
                        transition_fairness,
                        result_reward=float(exported["reward"]),
                        cycle_time=float(
                            env.last_wallclock_metrics.cycle_duration
                        ),
                        slot_time=float(config.pilot_time + config.data_time),
                        top_sensing_weight=float(
                            config.top_reward_sensing_weight
                        ),
                    )
                )
            else:
                exported.update(
                    terminal_fairness_summary(transition_fairness)
                )
            transition_advisories = build_solver_advisory_rows(
                records,
                captured_warnings,
                update=5,
                transition=transition_offset,
                source=f"fresh_update5_{outcome}",
                global_step=global_step,
                solver_advisory_records=captured_solver_records,
            )
            package = build_transition_package(
                pre_context,
                transition,
                exported,
                env,
                records,
                transition_fairness,
                transition_advisories,
            )
            package_path = (
                run_dir
                / "transition_packages"
                / f"update_005_transition_{transition_offset:03d}.pkl"
            )
            atomic_write_pickle(package_path, package)
            atomic_write_json(
                package_path.with_suffix(".json"),
                compact_transition_package(package, package_path),
            )

            if outcome == NORMAL_HBF_SUCCESS:
                gate = validate_collected_transition(
                    exported,
                    transition_fairness,
                    transition_advisories,
                )
            elif outcome == SOLVER_FAILURE_TERMINAL:
                gate = validate_terminal_collected_transition(
                    transition,
                    exported,
                    transition_fairness,
                    transition_advisories,
                    gamma_fast=trainer_contract.gamma_fast,
                )
            else:
                classification = "FAIL_TERMINAL_CONTRACT"
                raise RuntimeError(f"unknown transition outcome {outcome!r}")
            if not gate["all_checks_pass"]:
                classification = (
                    "FAIL_TERMINAL_CONTRACT"
                    if outcome == SOLVER_FAILURE_TERMINAL
                    else "FAIL_NUMERICAL_OR_SAFETY"
                )
                raise RuntimeError(
                    f"fresh transition {transition_offset} failed its outcome gate"
                )

            exported.update(
                {
                    "source_checkpoint": relative_path(SOURCE_CHECKPOINT),
                    "source_policy_hash": source_policy_hash,
                    "source_critic_hash": source_critic_hash,
                    "transition_package": relative_path(package_path),
                    "outcome_gate": gate,
                    "advisory_count": advisory_count(
                        transition_advisories
                    ),
                    "advisory_categories": sorted(
                        advisory_category_counts(
                            transition_advisories
                        )
                    ),
                }
            )
            current_rows.append(exported)
            current_hashes.append(str(exported["transition_hash"]))
            current_action_hashes.append(
                value_hash(transition["raw_position_latent"])
            )
            current_fairness.extend(transition_fairness)
            current_advisories.extend(transition_advisories)
            current_phases.extend(new_phases)
            current_actions.append(new_action)

            global_step += 1
            if bool(transition["terminated"]):
                episode_index += 1
                episode_step = 0
            else:
                episode_step += 1
                if bool(transition["truncated"]):
                    episode_index += 1
                    episode_step = 0

        runtime["rollout_collection_seconds"] = (
            time.perf_counter() - collection_started
        )
        integrity = validate_on_policy_batch(
            5,
            current_hashes,
            historical_hashes,
            {},
            source_policy_hash,
            source_critic_hash,
            current_rows,
            policy,
            critic,
            rollout,
        )
        integrity["checks"].update(
            {
                "no_old_partial_transition_hash_reused": not bool(
                    set(current_hashes) & historical_hashes
                ),
                "no_old_partial_action_reused": not bool(
                    set(current_action_hashes) & historical_action_hashes
                ),
                "every_sampled_action_entered_once": (
                    len(current_rows) == ROLLOUT_STEPS
                    and len(rollout) == ROLLOUT_STEPS
                ),
                "outcomes_are_explicit": all(
                    row["outcome_type"]
                    in {NORMAL_HBF_SUCCESS, SOLVER_FAILURE_TERMINAL}
                    for row in current_rows
                ),
                "no_selective_resampling": [
                    row["global_step"] for row in current_rows
                ]
                == list(range(int(metadata["next_global_step"]), global_step)),
            }
        )
        integrity["all_checks_pass"] = all(
            integrity["checks"].values()
        )
        if not integrity["all_checks_pass"]:
            classification = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("fresh Update-5 on-policy integrity failed")

        stage = "update5_optimizer"
        batch_hash = value_hash(rollout.state_dict())
        optimizer_started = time.perf_counter()
        update = update_critic_then_actor(
            policy, critic, rollout, trainer_contract
        )
        runtime["optimizer_total_seconds"] = (
            time.perf_counter() - optimizer_started
        )
        after_arrays = capture_parameter_arrays(policy, critic)
        after_state = capture_learner_state(
            policy, critic, config, rollout
        )
        gradient_rows = comprehensive_gradient_rows(5, update)
        parameter_rows = enriched_parameter_rows(
            5, before_arrays, after_arrays, update
        )
        position_delta = position_trunk_parameter_delta(parameter_rows)
        position_gate = position_continuity_gate(
            update, position_delta, gradient_rows
        )
        optimizer_audit = optimizer_gate(
            5, before_state, after_state, update, position_gate
        )
        optimizer_audit["terminal_bootstrap_values_zero"] = all(
            float(update.bootstrap_values[index]) == 0.0
            for index, row in enumerate(current_rows)
            if row["outcome_type"] == SOLVER_FAILURE_TERMINAL
        )
        optimizer_audit["position_log_std_statistics"] = distribution(
            after_arrays["actor"]["position_log_std"]
        )
        optimizer_audit["all_checks_pass"] = bool(
            optimizer_audit["all_checks_pass"]
            and optimizer_audit["terminal_bootstrap_values_zero"]
        )
        if not optimizer_audit["all_checks_pass"]:
            raise RuntimeError("Update-5 optimizer audit failed")

        stage = "checkpoint005"
        checkpoint_provenance = {
            "implementation_identity": compact_source_identity(
                source_identity
            ),
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": relative_path(SOURCE_CHECKPOINT),
            "training_regime": (
                "duration_aware_on_policy_actor_critic_terminal_solver_failure"
            ),
            "reward_contract": metadata["reward_contract"],
            "terminal_transition_schema": TERMINAL_SOLVER_FAILURE_SCHEMA,
            "terminal_penalty": terminal_contract.penalty,
            "off_policy_replay": False,
            "historical_replay_used_for_training": False,
            "execution_duration_overridden_for_smoke": True,
            "duration_head_policy_gradient_masked": True,
            "critic_step_executed_before_actor_step": True,
            "rollout_consumption_metadata": {
                "update": 5,
                "new_environment_transitions": ROLLOUT_STEPS,
                "normal_hbf_success_count": sum(
                    row["outcome_type"] == NORMAL_HBF_SUCCESS
                    for row in current_rows
                ),
                "solver_failure_terminal_count": sum(
                    row["outcome_type"] == SOLVER_FAILURE_TERMINAL
                    for row in current_rows
                ),
                "transitions_consumed": update.consumed_transitions,
                "rollout_consumed_exactly_once": True,
                "actor_optimizer_steps": 1,
                "critic_optimizer_steps": 1,
            },
            "transition_hashes": current_hashes,
            "batch_hash": batch_hash,
            "solver_calls_added_by_terminal_contract": 0,
            "fairness_solver_calls": 0,
        }
        checkpoint_started = time.perf_counter()
        checkpoint_dir = run_dir / "checkpoint_005"
        paths005 = save_continuous_checkpoint(
            checkpoint_dir,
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
                **canonical_trainer_state(trainer_contract),
                "completed_update_count": 5,
                "terminal_transition_schema": (
                    TERMINAL_SOLVER_FAILURE_SCHEMA
                ),
                "terminal_penalty": terminal_contract.penalty,
                "duration_head_policy_gradient_masked": True,
                "next_update_authorized": False,
                "update_6_authorized": False,
                "update_7_authorized": False,
            },
            checkpoint_provenance=checkpoint_provenance,
        )
        runtime["checkpoint_save_seconds"] = (
            time.perf_counter() - checkpoint_started
        )
        expected_hashes = capture_training_hashes(policy, critic)
        reload_started = time.perf_counter()
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            checkpoint_reload_audit,
        ) = reload_latest_checkpoint(
            paths005,
            config,
            encoder,
            trainer_contract,
            expected_hashes=expected_hashes,
            expected_checkpoint_provenance=checkpoint_provenance,
        )
        runtime["checkpoint_reload_seconds"] = (
            time.perf_counter() - reload_started
        )
        reloaded_metadata = json.loads(
            paths005.metadata.read_text(encoding="utf-8")
        )
        reloaded_state = pickle.loads(paths005.state.read_bytes())
        terminal_schema_metadata, terminal_schema_state = (
            checkpoint_terminal_schemas(reloaded_metadata, reloaded_state)
        )
        checkpoint_reload_audit.update(
            {
                "actor_counter": policy.optimizer_step,
                "critic_counter": critic.optimizer_step,
                "learner": capture_learner_state(
                    policy, critic, config, rollout
                ),
                "reward_schema": (
                    resolve_sensing_objective_schema_version(config)
                ),
                "M4": env._hbf_runtime_metadata(),
                "terminal_schema_metadata": terminal_schema_metadata,
                "terminal_schema_state": terminal_schema_state,
                "rollout_size": len(rollout),
            }
        )
        checkpoint_reload_audit["all_checks_pass"] = bool(
            checkpoint_reload_audit["reload_verified"]
            and checkpoint_reload_audit["actor_counter"] == 5
            and checkpoint_reload_audit["critic_counter"] == 5
            and checkpoint_reload_audit["learner"]["all_finite"]
            and checkpoint_reload_audit["reward_schema"]
            == EXPECTED_REWARD_SCHEMA
            and checkpoint_reload_audit["M4"][
                "effective_hbf_algorithm_hash"
            ]
            == EXPECTED_M4_HASH
            and checkpoint_reload_audit["M4"][
                "hbf_algorithm_hash_schema"
            ]
            == EXPECTED_M4_SCHEMA
            and checkpoint_reload_audit["terminal_schema_metadata"]
            == TERMINAL_SOLVER_FAILURE_SCHEMA
            and checkpoint_reload_audit["terminal_schema_state"]
            == TERMINAL_SOLVER_FAILURE_SCHEMA
            and checkpoint_reload_audit["rollout_size"] == 0
        )
        atomic_write_json(
            run_dir / "checkpoint_005_reload_audit.json",
            checkpoint_reload_audit,
        )
        if not checkpoint_reload_audit["all_checks_pass"]:
            raise RuntimeError("checkpoint 005 independent reload failed")
        latest_checkpoint = checkpoint_dir

        stage = "matched_post_update5"
        matched_started = time.perf_counter()
        (
            post_matched,
            post_advisories,
            post_phases,
            post_actions,
        ) = evaluate_fixed_matched_states(
            config,
            encoder,
            policy,
            critic,
            frozen,
            transition_provenance(config, env),
            stage_name="checkpoint_005_post_update5",
            update_index=5,
            source_tree_hash=source_identity["source_tree_hash"],
        )
        runtime["post_update_matched_seconds"] = (
            time.perf_counter() - matched_started
        )
        if not all(row["evaluation_valid"] for row in post_matched):
            raise RuntimeError("post-update matched evaluation failed")
        persist_matched_stage(
            run_dir, "checkpoint_005_post_update5", post_matched
        )
        matched_rows.extend(post_matched)
        advisory_rows.extend(post_advisories)
        phase_rows.extend(post_phases)
        action_rows.extend(post_actions)

        transition_rows.extend(current_rows)
        fairness_rows.extend(current_fairness)
        advisory_rows.extend(current_advisories)
        phase_rows.extend(current_phases)
        action_rows.extend(current_actions)
        update_audit = build_update_audit(
            update,
            optimizer_audit,
            integrity,
            current_rows,
            current_fairness,
            current_advisories,
            current_phases,
            pre_matched,
            post_matched,
            gradient_rows,
            parameter_rows,
            batch_hash,
            paths005,
            fresh_rng_initial_hash,
        )
        classification = "PASS_TERMINAL_SOLVER_FAILURE_UPDATE5"
        stop_reason = (
            "historical terminal contract passed; four fresh actions were "
            "consumed once; Update 5 and checkpoint 005 passed"
        )
    except Exception as exc:
        if classification not in {
            "FAIL_TERMINAL_CONTRACT",
            "FAIL_ON_POLICY_INTEGRITY",
            "FAIL_GIT_PREFLIGHT",
        }:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
        stop_reason = f"{type(exc).__name__}: {exc}"
        failure_manifest["failures"].append(
            {
                "stage": stage,
                "classification": classification,
                "reason": stop_reason,
                "traceback": traceback.format_exc(),
                "latest_valid_checkpoint": relative_path(latest_checkpoint),
            }
        )
        atomic_write_json(
            run_dir / "failure_manifest.json", failure_manifest
        )
    finally:
        if classification not in CLASSIFICATIONS:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
        runtime["total_wall_seconds"] = time.perf_counter() - started
        fairness_audit = aggregate_fairness_audit(
            fairness_rows,
            transition_rows,
            matched_rows,
            action_rows,
            phase_rows,
        )
        advisory_audit = aggregate_advisory_audit(advisory_rows)
        cost_audit = build_cost_audit(
            transition_rows,
            advisory_rows,
            phase_rows,
        )
        summary = {
            "schema_version": "terminal_solver_failure_update5_run_v1",
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            "primary_classification": classification,
            "stop_reason": stop_reason,
            "source_commit": SOURCE_COMMIT,
            "source_implementation_hash": SOURCE_IMPLEMENTATION_HASH,
            "current_implementation_identity": (
                compact_source_identity(source_identity)
                if source_identity
                else {}
            ),
            "checkpoint_004_audit": checkpoint004_audit,
            "historical_failure_replay": historical_replay,
            "historical_success_controls": historical_controls,
            "fresh_update5": update_audit,
            "fresh_transitions": transition_rows,
            "fairness_audit": fairness_audit,
            "advisory_audit": advisory_audit,
            "cost_and_failure_audit": cost_audit,
            "checkpoint_005_reload_audit": checkpoint_reload_audit,
            "matched_evaluations": matched_rows,
            "runtime": runtime,
            "latest_valid_checkpoint": relative_path(latest_checkpoint),
            "actor_counter": (
                policy.optimizer_step if "policy" in locals() else None
            ),
            "critic_counter": (
                critic.optimizer_step if "critic" in locals() else None
            ),
            "tests": {
                "focused": args.focused_test_result,
                "legacy": args.legacy_test_result,
                "contract": args.contract_test_result,
            },
            "seed_status": locals().get("seed_status"),
            "fresh_policy_rng_seed": FRESH_POLICY_RNG_SEED,
            "historical_replay_used_for_training": False,
            "update_6_attempted": False,
            "update_7_attempted": False,
            "convergence_claimed": False,
            "policy_improvement_claimed": False,
            "failure_manifest": failure_manifest,
        }
        atomic_write_json(
            run_dir / "terminal_solver_failure_update5_summary.json",
            summary,
        )
        atomic_write_text(
            run_dir / "TERMINAL_SOLVER_FAILURE_UPDATE5_REPORT.md",
            render_report(summary),
        )
        persist_tables(
            run_dir,
            transition_rows,
            fairness_rows,
            advisory_rows,
            phase_rows,
            matched_rows,
            gradient_rows,
            parameter_rows,
        )
        print(
            json.dumps(
                {
                    "primary_classification": classification,
                    "stop_reason": stop_reason,
                    "latest_valid_checkpoint": relative_path(
                        latest_checkpoint
                    ),
                    "actor_counter": summary["actor_counter"],
                    "critic_counter": summary["critic_counter"],
                    "fresh_update5": update_audit,
                    "cost_and_failure_audit": cost_audit,
                    "tests": summary["tests"],
                    "update_6_attempted": False,
                },
                indent=2,
                default=json_default,
            )
        )


def audit_historical_failure_package(config, gamma_fast):
    before_size = HISTORICAL_FAILURE_PACKAGE.stat().st_size
    before_hash = file_sha256(HISTORICAL_FAILURE_PACKAGE)
    package = pickle.loads(HISTORICAL_FAILURE_PACKAGE.read_bytes())
    solver_count_before = len(package["solver_advisory_records"])
    eligibility = audit_terminal_solver_failure_eligibility(
        package["fast_records"],
        package["solver_advisory_records"],
        package["warning_records"],
        config=config,
        exception=RuntimeError(package["exception_message"]),
    )
    terminal_return = compose_terminal_solver_failure_return(
        eligibility["valid_pre_failure_rewards"],
        failed_interval_index=int(eligibility["failed_interval_index"]),
        gamma_fast=gamma_fast,
    )
    diagnostic_transition = {
        "outcome_type": SOLVER_FAILURE_TERMINAL,
        "terminal_transition_schema": TERMINAL_SOLVER_FAILURE_SCHEMA,
        "terminated": True,
        "truncated": False,
        "next_value_estimate": 0.0,
        "bootstrap_value": 0.0,
        "discount_to_next_value": 0.0,
        "reward": terminal_return,
        "actual_hbf_metric_available": False,
        "actual_hbf_reward_authority_confirmed": False,
        "invalid_candidate_executed": False,
        "solver_calls_added_by_terminal_contract": 0,
    }
    validate_terminal_transition(diagnostic_transition)
    solver_count_after = len(package["solver_advisory_records"])
    stage2 = [
        row
        for row in package["solver_advisory_records"]
        if int(row.get("fast_interval", -1))
        == eligibility["failed_interval_index"]
        and row.get("phase") == "stage2"
    ]
    checks = {
        "package_hash_stable": (
            file_sha256(HISTORICAL_FAILURE_PACKAGE) == before_hash
            and HISTORICAL_FAILURE_PACKAGE.stat().st_size == before_size
        ),
        "global_step_is_18": package["global_step"] == 18,
        "transition_offset_is_2": package["transition_offset"] == 2,
        "eligibility_passed": eligibility["eligible"],
        "clarabel_svd_exception_present": any(
            row.get("solver_name") == "CLARABEL"
            and row.get("exception_type") == "PanicException"
            and "SVD(1)" in row.get("exception_message", "")
            for row in stage2
        ),
        "scs_failed_candidate_present": any(
            row.get("solver_name") == "SCS"
            and row.get("solver_status") == "optimal_inaccurate"
            for row in stage2
        )
        and "psd_within_tolerance"
        in str(eligibility["failed_candidate_reason"])
        and "physical_power"
        in str(eligibility["failed_candidate_reason"]),
        "invalid_log2_warning_absent": not any(
            "log2" in str(row.get("message", "")).lower()
            for row in package["warning_records"]
        ),
        "fairness_not_failure_cause": "fairness"
        not in eligibility["failure_text"],
        "no_additional_solver_attempt": (
            solver_count_before == solver_count_after
            and eligibility["solver_calls_added_by_terminal_contract"] == 0
        ),
        "terminal_reward_finite": np.isfinite(terminal_return),
        "diagnostic_not_inserted_into_rollout": True,
    }
    return {
        "package": relative_path(HISTORICAL_FAILURE_PACKAGE),
        "package_sha256": before_hash,
        "package_size_bytes": before_size,
        "global_step": package["global_step"],
        "transition_offset": package["transition_offset"],
        "eligibility": eligibility,
        "terminal_transition": diagnostic_transition,
        "valid_pre_failure_reward_contribution": float(
            eligibility["valid_pre_failure_rewards"][0]
            if eligibility["valid_pre_failure_rewards"]
            else 0.0
        ),
        "terminal_penalty": -0.10,
        "composed_terminal_return": terminal_return,
        "solver_attempt_count_before": solver_count_before,
        "solver_attempt_count_after": solver_count_after,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def audit_historical_control(path):
    package = pickle.loads(path.read_bytes())
    exported = package["exported_transition"]
    fairness = package["fairness_diagnostics"]
    advisories = package["advisory_audit"]
    audits = package["full_m4_hbf_audits"]
    checks = {
        "normal_hbf_reward_finite": np.isfinite(exported["reward"]),
        "all_hard_postchecks_passed": all(
            row.get("hard_postchecks_all_passed") is True for row in audits
        ),
        "all_factorizations_valid": all(
            row.get("factorization_valid") is True for row in audits
        ),
        "all_actual_hbf_authoritative": all(
            row.get("actual_hbf_reward_authority_confirmed") is True
            for row in audits
        ),
        "fairness_contract_unchanged": validate_fairness_rows(fairness),
        "advisories_known_and_mapped": all(
            row["advisory_known"]
            and not row["advisory_fatal"]
            and row["advisory_mapping_complete"]
            for row in advisories
        ),
        "diagnostic_only": True,
    }
    return {
        "package": relative_path(path),
        "package_sha256": file_sha256(path),
        "transition_hash": exported["transition_hash"],
        "raw_action_hash": value_hash(
            package["transition"]["raw_position_latent"]
        ),
        "reward": exported["reward"],
        "fairness_penalties": [
            row["fairness_penalty"] for row in fairness
        ],
        "solver_attempt_count": len(advisories),
        "advisory_count": advisory_count(advisories),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def terminal_fairness_summary(rows):
    deficits = [float(row["fairness_deficit"]) for row in rows]
    penalties = [float(row["fairness_penalty"]) for row in rows]
    return {
        "pre_fairness_reward": None,
        "fairness_deficit": max(deficits, default=0.0),
        "fairness_penalty": sum(penalties),
        "final_reward": None,
        "fairness_valid_prefix_interval_count": len(rows),
        "fairness_only_extra_solver_calls": 0,
    }


def validate_terminal_collected_transition(
    transition,
    exported,
    fairness,
    advisories,
    *,
    gamma_fast,
):
    validate_terminal_transition(transition)
    eligibility = exported["terminal_eligibility"]
    expected_return = compose_terminal_solver_failure_return(
        exported["valid_pre_failure_rewards"],
        failed_interval_index=exported["failed_interval_index"],
        gamma_fast=gamma_fast,
        penalty=exported["terminal_penalty"],
    )
    checks = {
        "eligibility_passed": eligibility["eligible"],
        "return_composition_exact": np.isclose(
            exported["terminal_return"],
            expected_return,
            rtol=0.0,
            atol=1.0e-15,
        ),
        "zero_bootstrap": (
            transition["next_value_estimate"] == 0.0
            and transition["bootstrap_value"] == 0.0
            and transition["discount_to_next_value"] == 0.0
        ),
        "reset_matches_pre_action": (
            exported["reset_matches_pre_action_state"] is True
            and exported["reset_state_hash"]
            == exported["pre_action_state_hash"]
        ),
        "policy_rng_not_rewound": (
            exported["policy_rng_rewound_during_reset"] is False
            and exported["policy_rng_after_reset_hash"]
            == exported["post_sampling_policy_rng_state_hash"]
        ),
        "no_invalid_candidate_executed": (
            exported["invalid_candidate_executed"] is False
        ),
        "no_solver_calls_added": (
            exported["solver_calls_added_by_terminal_contract"] == 0
        ),
        "warnings_known_and_mapped": all(
            row["advisory_known"]
            and not row["advisory_fatal"]
            and row["advisory_mapping_complete"]
            for row in advisories
        ),
        "fairness_prefix_valid": (
            not fairness or validate_fairness_rows(fairness)
        ),
        "fairness_added_no_solver_calls": all(
            row["fairness_only_extra_solver_calls"] == 0
            for row in fairness
        ),
    }
    return {**checks, "all_checks_pass": all(checks.values())}


def build_transition_package(
    pre_context,
    transition,
    exported,
    env,
    records,
    fairness,
    advisories,
):
    return {
        "schema_version": "terminal_solver_failure_transition_replay_v1",
        **copy.deepcopy(pre_context),
        "outcome_type": exported["outcome_type"],
        "transition": copy.deepcopy(transition),
        "exported_transition": copy.deepcopy(exported),
        "post_action_environment_snapshot": copy.deepcopy(
            env.get_full_snapshot()
        ),
        "post_action_continuation_state": copy.deepcopy(
            env.get_continuation_state()
        ),
        "post_action_state_identifier": value_hash(
            env.get_full_snapshot()
        ),
        "policy_rng_post_state_hash": exported.get(
            "post_sampling_policy_rng_state_hash",
            exported.get("policy_rng_state_hash"),
        ),
        "fairness_diagnostics": copy.deepcopy(fairness),
        "advisory_audit": copy.deepcopy(advisories),
        "full_m4_hbf_audits": [
            copy.deepcopy(record["realized_gap"].hbf_result.audit)
            for record in records
        ],
        "interval_provenance": [
            {
                "physical_state_hash": record.get("physical_state_hash"),
                "placement_hash": record.get("placement_hash"),
                "channel_hash": record.get("channel_hash"),
                "schedule_hash": record.get("schedule_hash"),
            }
            for record in records
        ],
        "runtime_breakdown": copy.deepcopy(
            exported["runtime_breakdown"]
        ),
    }


def compact_transition_package(package, path):
    exported = package["exported_transition"]
    return {
        "schema_version": package["schema_version"],
        "outcome_type": package["outcome_type"],
        "update": package["update"],
        "transition_offset": package["transition_offset"],
        "global_step": package["global_step"],
        "source_checkpoint": package["source_checkpoint"],
        "source_policy_hash": package["source_policy_hash"],
        "source_critic_hash": package["source_critic_hash"],
        "pre_action_state_identifier": value_hash(
            package["pre_action_environment_snapshot"]
        ),
        "post_action_state_identifier": package[
            "post_action_state_identifier"
        ],
        "policy_rng_pre_state_hash": value_hash(
            package["policy_rng_state"]
        ),
        "policy_rng_post_state_hash": package[
            "policy_rng_post_state_hash"
        ],
        "transition_hash": exported["transition_hash"],
        "reward": exported["reward"],
        "failed_interval_index": exported.get("failed_interval_index"),
        "terminal_penalty": exported.get("terminal_penalty"),
        "reset_state_hash": exported.get("reset_state_hash"),
        "interval_provenance": package["interval_provenance"],
        "fairness_diagnostics": package["fairness_diagnostics"],
        "advisory_count": advisory_count(package["advisory_audit"]),
        "advisory_categories": advisory_category_counts(
            package["advisory_audit"]
        ),
        "runtime_breakdown": package["runtime_breakdown"],
        "full_replay_package": relative_path(path),
    }


def build_update_audit(
    update,
    optimizer_audit,
    integrity,
    transitions,
    fairness,
    advisories,
    phases,
    pre_matched,
    post_matched,
    gradients,
    parameters,
    batch_hash,
    paths,
    fresh_rng_initial_hash,
):
    terminal = [
        row
        for row in transitions
        if row["outcome_type"] == SOLVER_FAILURE_TERMINAL
    ]
    normal = [
        row
        for row in transitions
        if row["outcome_type"] == NORMAL_HBF_SUCCESS
    ]
    actor_all = next(
        row
        for row in parameters
        if row["network"] == "actor" and row["layer"] == "__all__"
    )
    critic_all = next(
        row
        for row in parameters
        if row["network"] == "critic" and row["layer"] == "__all__"
    )
    position_head_delta = float(
        np.sqrt(
            sum(
                float(row["absolute_parameter_change_l2"]) ** 2
                for row in parameters
                if row["network"] == "actor"
                and row["layer"] in {"position_weight", "position_bias"}
            )
        )
    )
    return {
        "status": "completed",
        "fresh_transition_count": len(transitions),
        "normal_hbf_success_count": len(normal),
        "solver_failure_terminal_count": len(terminal),
        "terminal_failure_rate": len(terminal) / len(transitions),
        "every_sampled_action_consumed_once": (
            update.consumed_transitions == len(transitions) == ROLLOUT_STEPS
        ),
        "no_action_discarded_or_selectively_resampled": (
            integrity["all_checks_pass"]
        ),
        "fresh_policy_rng_initial_hash": fresh_rng_initial_hash,
        "batch_hash": batch_hash,
        "transition_hashes": [
            row["transition_hash"] for row in transitions
        ],
        "outcome_types": [row["outcome_type"] for row in transitions],
        "actor_loss": update.actor.actor_loss,
        "critic_loss": update.critic.critic_loss,
        "actor_gradient_norm": update.actor.gradient_norm,
        "critic_gradient_norm": update.critic.gradient_norm,
        "position_head_gradient_norm": (
            update.actor.position_head_gradient_norm
        ),
        "position_trunk_gradient_norm": (
            update.actor.position_trunk_gradient_norm
        ),
        "position_trunk_gradient_norm_by_layer": (
            update.actor.position_trunk_gradient_norm_by_layer
        ),
        "stay_head_gradient_norm": update.actor.stay_head_gradient_norm,
        "duration_head_gradient_norm": (
            update.actor.duration_head_gradient_norm
        ),
        "duration_head_policy_gradient_masked": (
            update.actor.duration_head_policy_gradient_masked
        ),
        "position_trunk_parameter_delta_l2": (
            position_trunk_parameter_delta(parameters)
        ),
        "position_head_parameter_delta_l2": position_head_delta,
        "actor_parameter_delta_l2": actor_all[
            "absolute_parameter_change_l2"
        ],
        "critic_parameter_delta_l2": critic_all[
            "absolute_parameter_change_l2"
        ],
        "entropy": update.actor.entropy,
        "returns": update.returns,
        "advantages": update.advantages,
        "bootstrap_values": update.bootstrap_values,
        "optimizer_audit": optimizer_audit,
        "rollout_integrity": integrity,
        "mean_reward": float(
            np.mean([row["reward"] for row in transitions])
        ),
        "mean_fairness_penalty": float(
            np.mean(
                [row["fairness_penalty"] for row in fairness],
                dtype=float,
            )
        )
        if fairness
        else 0.0,
        "solver_attempt_count": len(advisories),
        "phase1_interval_invocation_count": sum(
            row.get("phase1_invoked") is True for row in phases
        ),
        "retry_fallback_count": sum(
            row.get("cold_retry_status") not in {"not_run", "", None}
            or row.get("fallback_status") not in {"not_used", "", None}
            for row in phases
        ),
        "advisory_count": advisory_count(advisories),
        "pre_matched_mean_reward": float(
            np.mean([row["top_reward"] for row in pre_matched])
        ),
        "post_matched_mean_reward": float(
            np.mean([row["top_reward"] for row in post_matched])
        ),
        "checkpoint": relative_path(paths.metadata.parent),
    }


def build_cost_audit(transitions, advisories, phases):
    terminal = [
        row
        for row in transitions
        if row.get("outcome_type") == SOLVER_FAILURE_TERMINAL
    ]
    normal_count = sum(
        row.get("outcome_type") == NORMAL_HBF_SUCCESS
        for row in transitions
    )
    primary_attempts = sum(
        row.get("phase") == "stage2"
        and row.get("attempt_identifier") == "primary"
        for row in advisories
    )
    fallback_attempts = sum(
        "fallback" in str(row.get("attempt_identifier", ""))
        or "retry" in str(row.get("attempt_identifier", ""))
        for row in advisories
    )
    unsuccessful_seconds = sum(
        float(row.get("solver_runtime_seconds", 0.0))
        for row in advisories
        if row.get("solver_status") == "exception"
        or row.get("all_candidate_postchecks_passed") is False
    )
    return {
        "normal_transition_count": normal_count,
        "terminal_solver_failure_transition_count": len(terminal),
        "terminal_failure_rate": (
            len(terminal) / len(transitions) if transitions else 0.0
        ),
        "terminal_failure_stages": [
            row["terminal_eligibility"].get("failed_stage2_status")
            for row in terminal
        ],
        "primary_stage2_attempt_count": primary_attempts,
        "existing_retry_fallback_attempt_count": fallback_attempts,
        "solver_calls_added_by_terminal_contract": sum(
            row.get("solver_calls_added_by_terminal_contract", 0)
            for row in terminal
        ),
        "phase1_interval_invocation_count": sum(
            row.get("phase1_invoked") is True for row in phases
        ),
        "phase1_solve_count": sum(
            str(row.get("phase", "")).startswith("phase1")
            for row in advisories
        ),
        "advisory_categories": advisory_category_counts(advisories),
        "invalid_log2_domain_warning_count": sum(
            row.get("advisory_category") == "fatal_numerical_warning"
            for row in advisories
        ),
        "unsuccessful_solver_attempt_seconds": unsuccessful_seconds,
        "terminal_transition_composition_seconds": sum(
            row.get("terminal_transition_composition_seconds", 0.0)
            for row in terminal
        ),
        "valid_pre_failure_reward_contribution": sum(
            sum(row.get("valid_pre_failure_rewards", []))
            for row in terminal
        ),
        "total_terminal_penalty": sum(
            row.get("terminal_penalty", 0.0) for row in terminal
        ),
        "action_discarded_or_selectively_resampled": False,
        "invalid_hbf_candidate_treated_as_executed": False,
    }


def checkpoint_terminal_schemas(metadata, state):
    """Resolve the terminal schema from the two persisted checkpoint stores."""
    metadata_schema = metadata.get("checkpoint_provenance", {}).get(
        "terminal_transition_schema"
    )
    state_schema = state.get("trainer_state", {}).get(
        "terminal_transition_schema"
    )
    return metadata_schema, state_schema


def persist_tables(
    run_dir,
    transitions,
    fairness,
    advisories,
    phases,
    matched,
    gradients,
    parameters,
):
    write_csv(run_dir / "fresh_update5_transitions.csv", transitions)
    write_csv(run_dir / "fairness_audit.csv", fairness)
    write_csv(run_dir / "solver_advisory_audit.csv", advisories)
    write_csv(run_dir / "phase1_solver_usage.csv", phases)
    write_csv(run_dir / "matched_evaluations.csv", matched)
    write_csv(run_dir / "gradient_norms.csv", gradients)
    write_csv(run_dir / "parameter_deltas.csv", parameters)


def distribution(values):
    array = np.asarray(values, dtype=float)
    return {
        "minimum": float(np.min(array)),
        "mean": float(np.mean(array)),
        "maximum": float(np.max(array)),
        "std": float(np.std(array)),
    }


def render_report(summary):
    update = summary.get("fresh_update5", {})
    cost = summary.get("cost_and_failure_audit", {})
    return (
        "# Terminal Solver-Failure Update 5\n\n"
        f"- Classification: `{summary['primary_classification']}`\n"
        f"- Stop reason: `{summary['stop_reason']}`\n"
        f"- Normal transitions: `{cost.get('normal_transition_count')}`\n"
        "- Terminal solver-failure transitions: "
        f"`{cost.get('terminal_solver_failure_transition_count')}`\n"
        f"- Actor/critic counters: `{summary.get('actor_counter')}` / "
        f"`{summary.get('critic_counter')}`\n"
        f"- Actor loss: `{update.get('actor_loss')}`\n"
        f"- Critic loss: `{update.get('critic_loss')}`\n"
        "- Solver calls added by terminal contract: "
        f"`{cost.get('solver_calls_added_by_terminal_contract')}`\n"
        f"- Update 6 attempted: `{summary['update_6_attempted']}`\n\n"
        "A terminal solver failure is an environment outcome, not an "
        "authoritative HBF solution. This smoke test does not establish "
        "convergence or policy improvement.\n"
    )


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if hasattr(value, "__dict__"):
        return vars(value)
    return str(value)


if __name__ == "__main__":
    main()
