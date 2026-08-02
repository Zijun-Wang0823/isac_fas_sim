from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import pickle
import random
import re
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
    finite_min,
    seed_everything,
    transition_provenance,
    validate_interval_rows,
    validate_transition_provenance,
    value_hash,
)
from diagnostics.layer1_updates_002_003_smoke import (
    build_components,
    load_historical_frozen_states,
    reload_latest_checkpoint,
)
from diagnostics.layer1_updates_003_004_continuation import (
    EXECUTED_DURATION,
    accumulate_collection_runtime,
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
    softmax,
    stable_sigmoid,
    utc_now,
    warning_rows,
    write_csv,
    zero_collection_runtime,
)
from diagnostics.soft_fairness_update4 import (
    fairness_rows_from_records,
    hard_interval_checks,
    transition_fairness_summary,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    ActorCriticUpdateDiagnostics,
    DEFAULT_CONTINUOUS_CONFIG,
    build_state_combinations,
    load_continuous_checkpoint,
    load_continuous_stage1_config,
    make_scenario9_offset_env,
    save_continuous_checkpoint,
)
from train.stage1_common import heuristic_layer2_checksum
from train.train_continuous_layer1 import canonical_reward_breakdown, result_row


SOURCE_COMMIT = "1c7b42301eee905a4be15af5f7615cad0707cdd8"
SOURCE_RUN = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260722_soft_fairness_update4_retry05"
)
SOURCE_CHECKPOINT = SOURCE_RUN / "checkpoint_004"
SOURCE_IMPLEMENTATION_HASH = (
    "6345faca3728e0adab2555b6c0355da6003ac1a2f68528f2fd84d0ae17f3081b"
)
SOURCE_IDENTITY_PATH = SOURCE_RUN / "source_implementation_hashes.json"
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260723_soft_fairness_updates_005_006"
)
EXPECTED_REWARD_SCHEMA = (
    "fixed_reference_absolute_capped_secondary_nonfatal_relative_fairness_"
    "lambda_0p05_actual_hbf_v3"
)
EXPECTED_M4_HASH = (
    "61896b99bfc104a7182a6afd350fd941ffe8732bce04399c124b867485dc78ae"
)
EXPECTED_M4_SCHEMA = "mode_specific_v7"
MATCHED_STATE_IDS = (2, 1)
UPDATES = (5, 6)
KNOWN_INACCURATE_TEXT = (
    "solution may be inaccurate. try another solver, adjusting the solver "
    "settings, or solve with verbose=true for more information."
)
PRIMARY_CLASSIFICATIONS = {
    "PASS_SOFT_FAIRNESS_UPDATES_5_6",
    "PASS_UPDATE5_ONLY",
    "FAIL_NUMERICAL_OR_SAFETY",
    "FAIL_ON_POLICY_INTEGRITY",
    "FAIL_SOFT_FAIRNESS_CONTRACT",
    "FAIL_GIT_PREFLIGHT",
}
FATAL_WARNING_PATTERNS = (
    "invalid log2",
    "invalid value",
    "overflow",
    "divide by zero",
    "divide-by-zero",
    "nonfinite",
    "non-finite",
    "domain error",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute guarded Layer-1 soft-fairness Updates 5 and 6"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--focused-test-result", default="not_recorded")
    parser.add_argument("--legacy-test-result", default="not_recorded")
    parser.add_argument("--additional-test-result", default="not_recorded")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    started_utc = utc_now()
    stage = "checkpoint004_audit"
    classification = "FAIL_NUMERICAL_OR_SAFETY"
    stop_reason = "checkpoint 004 audit did not complete"
    source_identity: dict[str, Any] = {}
    checkpoint004_audit: dict[str, Any] = {}
    update_rows: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    fairness_rows: list[dict[str, Any]] = []
    advisory_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    gradient_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    transition_hashes_by_update: dict[int, list[str]] = {}
    matched_by_stage: dict[str, list[dict[str, Any]]] = {}
    latest_checkpoint = SOURCE_CHECKPOINT
    completed_updates: list[int] = []
    update_attempted = {5: False, 6: False, 7: False}
    failure_manifest: dict[str, Any] = {
        "schema_version": "soft_fairness_updates_005_006_failure_manifest_v1",
        "failures": [],
    }
    atomic_write_json(run_dir / "failure_manifest.json", failure_manifest)
    atomic_write_json(
        run_dir / "test_results.json",
        {
            "focused": args.focused_test_result,
            "legacy": args.legacy_test_result,
            "additional": args.additional_test_result,
        },
    )

    try:
        seed_status = seed_everything(SEED)
        config = load_continuous_stage1_config(DEFAULT_CONTINUOUS_CONFIG, seed=SEED)
        encoder = PermutationAwareTopStateEncoder(config)
        contract = TrainerContract()
        source_identity = collect_source_implementation_hashes(
            ROOT,
            critical_files=(
                *CRITICAL_IMPLEMENTATION_FILES,
                "diagnostics/soft_fairness_update4.py",
                "diagnostics/soft_fairness_updates_005_006.py",
            ),
        )
        source_identity["comparison_to_update4_run"] = compare_source_identity()
        atomic_write_json(run_dir / "source_implementation_hashes.json", source_identity)

        paths004 = checkpoint_paths(SOURCE_CHECKPOINT)
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            state,
        ) = independently_reload(paths004, config, encoder, contract)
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
        atomic_write_json(run_dir / "checkpoint_004_preflight_audit.json", checkpoint004_audit)
        if not checkpoint004_audit["all_checks_pass"]:
            raise RuntimeError("checkpoint 004 contract audit failed")

        expected_provenance = transition_provenance(config, env)
        validate_transition_provenance(expected_provenance, expected_provenance)
        frozen = load_historical_frozen_states()
        stage = "matched_pre_update5"
        matched_started = time.perf_counter()
        baseline_rows, baseline_advisories, baseline_phases, baseline_actions = (
            evaluate_fixed_matched_states(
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
        )
        baseline_seconds = time.perf_counter() - matched_started
        matched_by_stage["checkpoint_004_pre_update5"] = baseline_rows
        matched_rows.extend(baseline_rows)
        advisory_rows.extend(baseline_advisories)
        phase_rows.extend(baseline_phases)
        action_rows.extend(baseline_actions)
        persist_matched_stage(run_dir, "checkpoint_004_pre_update5", baseline_rows)
        write_csv(
            run_dir / "solver_advisory_audit_pre_update5.csv",
            baseline_advisories,
        )
        atomic_write_json(
            run_dir / "solver_advisory_audit_pre_update5.json",
            baseline_advisories,
        )
        write_csv(
            run_dir / "phase1_solver_usage_pre_update5.csv",
            baseline_phases,
        )
        if not all(bool(row["evaluation_valid"]) for row in baseline_rows):
            raise RuntimeError("pre-update matched baseline failed a hard check")

        historical_hashes = load_historical_transition_hashes()
        global_step = int(metadata["next_global_step"])
        episode_index = int(metadata["next_episode_index"])
        episode_step = int(metadata["next_slow_step_index"])
        current_mode = str(metadata.get("initial_placement_mode", "compact_left"))
        current_checkpoint_paths = paths004

        for update_index in UPDATES:
            stage = f"update{update_index}_rollout"
            update_attempted[update_index] = True
            update_started = time.perf_counter()
            rollout_started = time.perf_counter()
            before_arrays = capture_parameter_arrays(policy, critic)
            before_state = capture_learner_state(policy, critic, config, rollout)
            source_policy_hash = str(before_state["actor_parameter_hash"])
            source_critic_hash = str(before_state["critic_parameter_hash"])
            if len(rollout) != 0:
                classification = "FAIL_ON_POLICY_INTEGRITY"
                raise RuntimeError("update source checkpoint contains a nonempty rollout")
            collection_runtime = zero_collection_runtime()
            current_transition_rows: list[dict[str, Any]] = []
            current_transition_hashes: list[str] = []
            current_fairness_rows: list[dict[str, Any]] = []
            current_advisory_rows: list[dict[str, Any]] = []
            current_phase_rows: list[dict[str, Any]] = []
            current_action_rows: list[dict[str, Any]] = []

            for transition_offset in range(ROLLOUT_STEPS):
                pre_context = {
                    "update": update_index,
                    "transition_offset": transition_offset,
                    "global_step": global_step,
                    "source_checkpoint": relative_path(
                        current_checkpoint_paths.metadata.parent
                    ),
                    "source_policy_hash": source_policy_hash,
                    "source_critic_hash": source_critic_hash,
                    "pre_action_continuation_state": copy.deepcopy(
                        env.get_continuation_state()
                    ),
                    "policy_rng_state": copy.deepcopy(policy_rng.bit_generator.state),
                    "numpy_rng_state": copy.deepcopy(np.random.get_state()),
                    "python_rng_state": copy.deepcopy(random.getstate()),
                }
                try:
                    transition, exported, new_phase_rows, new_action_row = (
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
                            update_index=update_index,
                            transition_offset=transition_offset,
                            episode_index=episode_index,
                            episode_step=episode_step,
                            global_step=global_step,
                        )
                    )
                    captured_warnings = list(exported.pop("warning_records", []))
                    captured_solver_records = list(
                        exported.pop("solver_advisory_records", [])
                    )
                    interval_fairness = fairness_rows_from_records(
                        env.last_fast_records,
                        source=f"fresh_update{update_index}_rollout",
                        transition_index=transition_offset,
                        global_step=global_step,
                    )
                    exported.update(
                        transition_fairness_summary(
                            interval_fairness,
                            result_reward=float(exported["reward"]),
                            cycle_time=float(env.last_wallclock_metrics.cycle_duration),
                            slot_time=float(config.pilot_time + config.data_time),
                            top_sensing_weight=float(config.top_reward_sensing_weight),
                        )
                    )
                    transition_advisories = build_solver_advisory_rows(
                        env.last_fast_records,
                        captured_warnings,
                        update=update_index,
                        transition=transition_offset,
                        source=f"fresh_update{update_index}_rollout",
                        global_step=global_step,
                        solver_advisory_records=captured_solver_records,
                    )
                    package = build_success_transition_package(
                        pre_context,
                        transition,
                        exported,
                        env,
                        interval_fairness,
                        transition_advisories,
                    )
                    package_path = (
                        run_dir
                        / "transition_packages"
                        / f"update_{update_index:03d}_transition_{transition_offset:03d}.pkl"
                    )
                    atomic_write_pickle(package_path, package)
                    atomic_write_json(
                        package_path.with_suffix(".json"),
                        compact_transition_package(package, package_path),
                    )
                except Exception as exc:
                    persist_outer_failure(
                        run_dir,
                        failure_manifest,
                        pre_context,
                        env,
                        exc,
                    )
                    raise

                gate = validate_collected_transition(
                    exported,
                    interval_fairness,
                    transition_advisories,
                )
                exported.update(
                    {
                        "source_checkpoint": pre_context["source_checkpoint"],
                        "source_policy_hash": source_policy_hash,
                        "source_critic_hash": source_critic_hash,
                        "transition_package": relative_path(package_path),
                        "hard_gate_checks": gate,
                        "advisory_count": advisory_count(
                            transition_advisories
                        ),
                        "advisory_categories": sorted(
                            {
                                row["advisory_category"]
                                for row in transition_advisories
                                if row["advisory_category"] != "none"
                            }
                        ),
                    }
                )
                if not gate["all_checks_pass"]:
                    if not gate["fairness_contract_valid"]:
                        classification = "FAIL_SOFT_FAIRNESS_CONTRACT"
                    raise RuntimeError(
                        f"update {update_index} transition {transition_offset} "
                        "failed a hard or advisory gate"
                    )
                current_transition_rows.append(exported)
                current_transition_hashes.append(str(exported["transition_hash"]))
                current_fairness_rows.extend(interval_fairness)
                current_advisory_rows.extend(transition_advisories)
                current_phase_rows.extend(new_phase_rows)
                current_action_rows.append(new_action_row)
                accumulate_collection_runtime(
                    collection_runtime,
                    exported["runtime_breakdown"],
                    new_phase_rows,
                )
                global_step += 1
                episode_step += 1
                if bool(transition["truncated"]):
                    episode_index += 1
                    episode_step = 0

            rollout_seconds = time.perf_counter() - rollout_started
            integrity = validate_on_policy_batch(
                update_index,
                current_transition_hashes,
                historical_hashes,
                transition_hashes_by_update,
                source_policy_hash,
                source_critic_hash,
                current_transition_rows,
                policy,
                critic,
                rollout,
            )
            if not integrity["all_checks_pass"]:
                classification = "FAIL_ON_POLICY_INTEGRITY"
                raise RuntimeError(f"update {update_index} on-policy integrity failed")

            stage = f"update{update_index}_optimizer"
            batch_hash = value_hash(rollout.state_dict())
            optimizer_started = time.perf_counter()
            update = update_critic_then_actor(
                policy,
                critic,
                rollout,
                contract,
            )
            optimizer_seconds = time.perf_counter() - optimizer_started
            after_arrays = capture_parameter_arrays(policy, critic)
            after_state = capture_learner_state(policy, critic, config, rollout)
            current_gradient_rows = comprehensive_gradient_rows(update_index, update)
            current_parameter_rows = enriched_parameter_rows(
                update_index, before_arrays, after_arrays, update
            )
            position_delta = position_trunk_parameter_delta(current_parameter_rows)
            position_gate = position_continuity_gate(
                update, position_delta, current_gradient_rows
            )
            optimizer_audit = optimizer_gate(
                update_index,
                before_state,
                after_state,
                update,
                position_gate,
            )
            optimizer_audit["position_log_std_statistics"] = distribution(
                after_arrays["actor"]["position_log_std"]
            )
            if not optimizer_audit["all_checks_pass"]:
                raise RuntimeError(f"update {update_index} optimizer audit failed")

            checkpoint_provenance = {
                "implementation_identity": compact_source_identity(source_identity),
                "source_checkpoint": relative_path(
                    current_checkpoint_paths.metadata.parent
                ),
                "training_regime": (
                    "duration_aware_on_policy_actor_critic_soft_fairness"
                ),
                "reward_contract": metadata["reward_contract"],
                "off_policy_replay": False,
                "execution_duration_overridden_for_smoke": True,
                "duration_head_policy_gradient_masked": True,
                "critic_step_executed_before_actor_step": True,
                "rollout_consumption_metadata": {
                    "update": update_index,
                    "new_environment_transitions": ROLLOUT_STEPS,
                    "transitions_consumed": update.consumed_transitions,
                    "rollout_consumed_exactly_once": True,
                    "replay_transitions_consumed": 0,
                    "actor_optimizer_steps": 1,
                    "critic_optimizer_steps": 1,
                },
                "transition_hashes": current_transition_hashes,
                "batch_hash": batch_hash,
                "advisory_categories": sorted(
                    {
                        row["advisory_category"]
                        for row in current_advisory_rows
                        if row["advisory_category"] != "none"
                    }
                ),
                "fairness_solver_calls": 0,
            }
            stage = f"checkpoint{update_index:03d}"
            checkpoint_started = time.perf_counter()
            checkpoint_dir = run_dir / f"checkpoint_{update_index:03d}"
            paths = save_continuous_checkpoint(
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
                    **canonical_trainer_state(contract),
                    "completed_update_count": update_index,
                    "execution_duration_overridden_for_smoke": True,
                    "duration_head_policy_gradient_masked": True,
                    "next_update_authorized": update_index == 5,
                    "update_7_authorized": False,
                },
                checkpoint_provenance=checkpoint_provenance,
            )
            checkpoint_save_seconds = time.perf_counter() - checkpoint_started
            expected_hashes = capture_training_hashes(policy, critic)
            reload_started = time.perf_counter()
            (
                policy,
                critic,
                env,
                policy_rng,
                rollout,
                reload_audit,
            ) = reload_latest_checkpoint(
                paths,
                config,
                encoder,
                contract,
                expected_hashes=expected_hashes,
                expected_checkpoint_provenance=checkpoint_provenance,
            )
            checkpoint_reload_seconds = time.perf_counter() - reload_started
            reload_audit.update(
                {
                    "actor_counter": policy.optimizer_step,
                    "critic_counter": critic.optimizer_step,
                    "all_arrays_and_optimizer_states_finite": capture_learner_state(
                        policy, critic, config, rollout
                    )["all_finite"],
                    "reward_schema": resolve_sensing_objective_schema_version(config),
                    "M4": env._hbf_runtime_metadata(),
                    "rollout_size": len(rollout),
                    "rollout_total_consumed": rollout.total_consumed,
                }
            )
            reload_audit["all_checks_pass"] = bool(
                reload_audit["reload_verified"]
                and reload_audit["actor_counter"] == update_index
                and reload_audit["critic_counter"] == update_index
                and reload_audit["all_arrays_and_optimizer_states_finite"]
                and reload_audit["reward_schema"] == EXPECTED_REWARD_SCHEMA
                and reload_audit["M4"]["effective_hbf_algorithm_hash"]
                == EXPECTED_M4_HASH
                and reload_audit["rollout_size"] == 0
            )
            atomic_write_json(
                run_dir / f"checkpoint_{update_index:03d}_reload_audit.json",
                reload_audit,
            )
            if not reload_audit["all_checks_pass"]:
                raise RuntimeError(f"checkpoint {update_index:03d} reload failed")

            stage = f"matched_post_update{update_index}"
            matched_started = time.perf_counter()
            (
                current_matched_rows,
                current_matched_advisories,
                current_matched_phases,
                current_matched_actions,
            ) = evaluate_fixed_matched_states(
                config,
                encoder,
                policy,
                critic,
                frozen,
                transition_provenance(config, env),
                stage_name=f"checkpoint_{update_index:03d}_post_update",
                update_index=update_index,
                source_tree_hash=source_identity["source_tree_hash"],
            )
            matched_seconds = time.perf_counter() - matched_started
            if not all(bool(row["evaluation_valid"]) for row in current_matched_rows):
                raise RuntimeError(
                    f"post-update {update_index} matched evaluation failed"
                )

            stage_key = f"checkpoint_{update_index:03d}_post_update"
            matched_by_stage[stage_key] = current_matched_rows
            persist_matched_stage(run_dir, stage_key, current_matched_rows)
            transition_hashes_by_update[update_index] = current_transition_hashes
            historical_hashes.update(current_transition_hashes)
            latest_checkpoint = checkpoint_dir
            current_checkpoint_paths = paths
            completed_updates.append(update_index)
            transition_rows.extend(current_transition_rows)
            fairness_rows.extend(current_fairness_rows)
            advisory_rows.extend(current_advisory_rows)
            phase_rows.extend(current_phase_rows)
            action_rows.extend(current_action_rows)
            matched_rows.extend(current_matched_rows)
            advisory_rows.extend(current_matched_advisories)
            phase_rows.extend(current_matched_phases)
            action_rows.extend(current_matched_actions)
            gradient_rows.extend(current_gradient_rows)
            parameter_rows.extend(current_parameter_rows)
            checkpoint_rows.append(reload_audit)

            update_runtime = {
                "update": update_index,
                "rollout_collection_seconds": rollout_seconds,
                **collection_runtime,
                "gae_seconds": update.gae_seconds,
                "critic_forward_backward_seconds": (
                    update.critic.forward_backward_seconds
                ),
                "critic_optimizer_step_seconds": update.critic.optimizer_step_seconds,
                "actor_forward_backward_seconds": (
                    update.actor.forward_backward_seconds
                ),
                "actor_optimizer_step_seconds": update.actor.optimizer_step_seconds,
                "optimizer_total_seconds": optimizer_seconds,
                "checkpoint_save_seconds": checkpoint_save_seconds,
                "checkpoint_reload_seconds": checkpoint_reload_seconds,
                "matched_evaluation_seconds": matched_seconds,
                "total_update_cycle_seconds": time.perf_counter() - update_started,
            }
            runtime_rows.append(update_runtime)
            update_row = build_update_row(
                update_index,
                update,
                optimizer_audit,
                integrity,
                current_transition_rows,
                current_fairness_rows,
                current_advisory_rows,
                current_phase_rows,
                current_matched_rows,
                current_gradient_rows,
                current_parameter_rows,
                update_runtime,
                batch_hash,
                paths,
            )
            update_rows.append(update_row)
            persist_incremental_artifacts(
                run_dir,
                update_rows,
                transition_rows,
                fairness_rows,
                advisory_rows,
                phase_rows,
                gradient_rows,
                parameter_rows,
                matched_rows,
                checkpoint_rows,
                action_rows,
                runtime_rows,
            )
            metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))

        classification = "PASS_SOFT_FAIRNESS_UPDATES_5_6"
        stop_reason = (
            "Updates 5 and 6 each consumed four fresh transitions, executed "
            "one critic and one actor step, reloaded, and passed matched checks"
        )
    except Exception as exc:
        if classification not in {
            "FAIL_ON_POLICY_INTEGRITY",
            "FAIL_SOFT_FAIRNESS_CONTRACT",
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
                "completed_updates": completed_updates,
                "latest_valid_checkpoint": relative_path(latest_checkpoint),
            }
        )
        atomic_write_json(run_dir / "failure_manifest.json", failure_manifest)
    finally:
        if classification not in PRIMARY_CLASSIFICATIONS:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
        fairness_audit = aggregate_fairness_audit(
            fairness_rows,
            transition_rows,
            matched_rows,
            action_rows,
            phase_rows,
        )
        advisory_audit = aggregate_advisory_audit(advisory_rows)
        trend_table = build_trend_table(update_rows)
        summary = {
            "schema_version": "soft_fairness_updates_005_006_run_v1",
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            "primary_classification": classification,
            "stop_reason": stop_reason,
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": relative_path(SOURCE_CHECKPOINT),
            "source_update4_implementation_hash": SOURCE_IMPLEMENTATION_HASH,
            "current_implementation_identity": compact_source_identity(
                source_identity
            )
            if source_identity
            else {},
            "current_implementation_comparison": source_identity.get(
                "comparison_to_update4_run", {}
            ),
            "checkpoint_004_audit": checkpoint004_audit,
            "seed_status": locals().get("seed_status"),
            "update_attempted": update_attempted,
            "completed_updates": completed_updates,
            "updates": update_rows,
            "fresh_transition_count": len(transition_rows),
            "fresh_transition_hashes": transition_hashes_by_update,
            "latest_valid_checkpoint": relative_path(latest_checkpoint),
            "latest_actor_counter": (
                int(locals()["policy"].optimizer_step)
                if "policy" in locals()
                else None
            ),
            "latest_critic_counter": (
                int(locals()["critic"].optimizer_step)
                if "critic" in locals()
                else None
            ),
            "matched_evaluations": matched_by_stage,
            "fairness_audit": fairness_audit,
            "advisory_audit": advisory_audit,
            "runtime": {
                "pre_update_matched_seconds": locals().get(
                    "baseline_seconds", None
                ),
                "update_rows": runtime_rows,
                "total_wall_seconds": time.perf_counter() - started,
            },
            "trend_table": trend_table,
            "test_results": {
                "focused": args.focused_test_result,
                "legacy": args.legacy_test_result,
                "additional": args.additional_test_result,
            },
            "failure_manifest": failure_manifest,
            "update_7_attempted": False,
            "convergence_claimed": False,
            "policy_improvement_claimed": False,
        }
        atomic_write_json(
            run_dir / "soft_fairness_updates_005_006_summary.json", summary
        )
        atomic_write_text(
            run_dir / "LAYER1_SOFT_FAIRNESS_UPDATES_005_006_REPORT.md",
            render_report(summary),
        )
        print(json.dumps(summary, indent=2, sort_keys=True, default=json_default))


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


def compare_source_identity() -> dict[str, Any]:
    previous = json.loads(SOURCE_IDENTITY_PATH.read_text(encoding="utf-8"))
    current_hashes = {
        row["relative_path"]: file_sha256(ROOT / row["relative_path"])
        for row in previous["critical_files"]
    }
    mismatches = {
        row["relative_path"]: {
            "update4_run": row["sha256"],
            "current": current_hashes[row["relative_path"]],
        }
        for row in previous["critical_files"]
        if current_hashes[row["relative_path"]] != row["sha256"]
    }
    return {
        "update4_run_source_tree_hash": previous["source_tree_hash"],
        "update4_run_tracked_diff_hash": previous["tracked_diff_hash"],
        "update4_run_untracked_manifest_hash": previous[
            "untracked_file_manifest_hash"
        ],
        "critical_file_count_compared": len(previous["critical_files"]),
        "critical_file_mismatches": mismatches,
        "critical_files_byte_identical": not mismatches,
        "expected_hash_difference_reason": (
            "Update 4 recorded a dirty tracked diff and two then-untracked "
            "diagnostic/test files before commit; the published source commit "
            "contains the same critical file bytes, while this continuation "
            "adds a new audit runner."
        ),
    }


def audit_checkpoint004(
    paths,
    policy,
    critic,
    env,
    rollout,
    metadata,
    state,
    source_identity,
) -> dict[str, Any]:
    learner = capture_learner_state(policy, critic, env.config, rollout)
    provenance = metadata.get("checkpoint_provenance", {})
    checks = {
        "actor_counter_is_4": policy.optimizer_step == 4,
        "critic_counter_is_4": critic.optimizer_step == 4,
        "actor_critic_optimizer_states_present_and_finite": learner["all_finite"],
        "policy_rng_present": "policy_rng_state" in state,
        "numpy_rng_present": "numpy_rng_state" in state,
        "python_rng_present": "python_rng_state" in state,
        "environment_snapshot_present": "environment_snapshot" in state,
        "soft_fairness_reward_schema": (
            metadata.get("sensing_objective_schema_version")
            == EXPECTED_REWARD_SCHEMA
        ),
        "m4_identity_present": (
            metadata.get("effective_hbf_algorithm_hash") == EXPECTED_M4_HASH
            and metadata.get("hbf_algorithm_hash_schema") == EXPECTED_M4_SCHEMA
        ),
        "implementation_identity_present": bool(
            provenance.get("implementation_identity")
        ),
        "actual_hbf_authority_persisted": (
            metadata.get("reward_contract", {}).get("reward_authority")
            == "realized_factorized_hbf"
        ),
        "rollout_empty": len(rollout) == 0,
        "rollout_total_consumed_is_16": rollout.total_consumed == 16,
        "no_partial_rollout_reusable": (
            len(rollout) == 0 and int(metadata.get("rollout_size", -1)) == 0
        ),
        "current_implementation_hash_present": bool(
            source_identity.get("source_tree_hash")
        ),
    }
    return {
        "schema_version": "checkpoint_004_soft_fairness_continuation_audit_v1",
        "directory": relative_path(paths.metadata.parent),
        "file_hashes": {
            "actor": file_sha256(paths.actor),
            "critic": file_sha256(paths.critic),
            "metadata": file_sha256(paths.metadata),
            "state": file_sha256(paths.state),
        },
        "actor_counter": policy.optimizer_step,
        "critic_counter": critic.optimizer_step,
        "learner_state": learner,
        "reward_contract": metadata.get("reward_contract"),
        "M4": env._hbf_runtime_metadata(),
        "checkpoint_provenance_hash": value_hash(provenance),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def normalize_warning_text(message: Any) -> str:
    return re.sub(r"\s+", " ", str(message).strip()).lower()


def classify_warning(record: dict[str, Any]) -> dict[str, Any]:
    normalized = normalize_warning_text(record.get("message", ""))
    if any(pattern in normalized for pattern in FATAL_WARNING_PATTERNS):
        classification = "fatal_numerical_warning"
        fatal = True
        known = True
    elif normalized == KNOWN_INACCURATE_TEXT:
        classification = "cvxpy_solution_may_be_inaccurate"
        fatal = False
        known = True
    else:
        classification = "unseen_warning_category"
        fatal = True
        known = False
    return {
        **record,
        "normalized_warning_text": normalized,
        "advisory_category": classification,
        "fatal": fatal,
        "known_category": known,
    }


def build_solver_advisory_rows(
    records,
    captured_warnings: Iterable[dict[str, Any]],
    *,
    update: int,
    transition: int,
    source: str,
    global_step: int,
    solver_advisory_records: Iterable[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if solver_advisory_records is not None:
        return _direct_solver_advisory_rows(
            records,
            captured_warnings,
            solver_advisory_records,
            update=update,
            transition=transition,
            source=source,
            global_step=global_step,
        )
    attempts: list[dict[str, Any]] = []
    for interval_index, record in enumerate(records):
        realized = record.get("realized_gap")
        hbf_result = None if realized is None else realized.hbf_result
        audit = {} if hbf_result is None else hbf_result.audit or {}
        final_postchecks = bool(audit.get("hard_postchecks_all_passed"))
        factorization = audit.get("factorization_valid") is True
        actual_hbf = (
            audit.get("actual_hbf_reward_authority_confirmed") is True
            and audit.get("finite_metrics") is True
            and audit.get("physical_power_budget_valid") is True
            and audit.get("factorized_hbf_gamma_fraction") == 1.0
            and audit.get("active_user_rate_target_fraction") == 1.0
        )
        fixed_reference = record.get("fixed_sensing_reference") or {}
        reference_fd_audit = fixed_reference.get("reference_fd_audit") or {}
        if (
            fixed_reference.get("cache_hit") is False
            and reference_fd_audit
        ):
            attempts.append(
                _attempt_row(
                    update,
                    transition,
                    interval_index,
                    source,
                    global_step,
                    phase="fixed_reference_fd",
                    attempt_identifier="fixed_reference_fd_primary",
                    solver=reference_fd_audit.get(
                        "fd_solver",
                        reference_fd_audit.get("solver", "unknown"),
                    ),
                    warm=reference_fd_audit.get(
                        "fd_warm_start_used",
                        reference_fd_audit.get("warm_start", False),
                    ),
                    status=fixed_reference.get(
                        "reference_fd_status",
                        reference_fd_audit.get("fd_solver_status"),
                    ),
                    iterations=reference_fd_audit.get(
                        "fd_solver_iterations",
                        reference_fd_audit.get("num_iters"),
                    ),
                    runtime=reference_fd_audit.get("fd_solve_time", 0.0),
                    candidate_postchecks=True,
                    final_postchecks=final_postchecks,
                    factorization=factorization,
                    actual_hbf=actual_hbf,
                )
            )
        fd_audit = getattr(record.get("fd_result"), "audit", {}) or {}
        attempts.append(
            _attempt_row(
                update,
                transition,
                interval_index,
                source,
                global_step,
                phase="reduced_fd",
                attempt_identifier="reduced_fd_primary",
                solver=fd_audit.get("fd_solver", fd_audit.get("solver", "unknown")),
                warm=fd_audit.get(
                    "fd_warm_start_used",
                    fd_audit.get(
                        "fd_warm_start", fd_audit.get("warm_start", False)
                    ),
                ),
                status=record.get("fd_status", fd_audit.get("fd_solver_status")),
                iterations=fd_audit.get(
                    "fd_solver_iterations", fd_audit.get("num_iters")
                ),
                runtime=fd_audit.get("fd_solve_time", 0.0),
                candidate_postchecks=bool(
                    str(record.get("fd_status", "")).lower()
                    in {"optimal", "optimal_inaccurate", "ok"}
                ),
                final_postchecks=final_postchecks,
                factorization=factorization,
                actual_hbf=actual_hbf,
            )
        )
        primary_stage1_solver = audit.get("primary_stage1_solver")
        if str(primary_stage1_solver or "").strip().lower() not in {
            "",
            "none",
            "not_run",
        }:
            attempts.append(
                _attempt_row(
                    update,
                    transition,
                    interval_index,
                    source,
                    global_step,
                    phase="m4_stage1",
                    attempt_identifier="primary_stage1",
                    solver=primary_stage1_solver,
                    warm=audit.get("warm_start_values_accepted", False),
                    status=audit.get("primary_stage1_status"),
                    iterations=audit.get("primary_stage1_num_iters"),
                    runtime=audit.get("primary_stage1_solve_time", 0.0),
                    candidate_postchecks=bool(
                        audit.get("stage1_primary_postcheck", {}).get(
                            "valid", audit.get("m3_certificate_valid", False)
                        )
                    ),
                    final_postchecks=final_postchecks,
                    factorization=factorization,
                    actual_hbf=actual_hbf,
                )
            )
        if audit.get("stage1_fallback_used") is True:
            attempts.append(
                _attempt_row(
                    update,
                    transition,
                    interval_index,
                    source,
                    global_step,
                    phase="m4_stage1",
                    attempt_identifier="fallback_stage1",
                    solver=audit.get("stage1_fallback_solver"),
                    warm=False,
                    status=audit.get("stage1_fallback_status"),
                    iterations=audit.get("stage1_fallback_num_iters"),
                    runtime=audit.get("stage1_fallback_solve_time", 0.0),
                    candidate_postchecks=bool(
                        audit.get("stage1_fallback_postcheck", {}).get("valid", False)
                    ),
                    final_postchecks=final_postchecks,
                    factorization=factorization,
                    actual_hbf=actual_hbf,
                )
            )
        for attempt in audit.get("phase1_attempts", []):
            attempts.append(
                _attempt_row(
                    update,
                    transition,
                    interval_index,
                    source,
                    global_step,
                    phase=str(attempt.get("phase", "phase1")),
                    attempt_identifier=str(attempt.get("attempt_name", "phase1")),
                    solver=attempt.get("solver"),
                    warm=attempt.get("warm_start", False),
                    status=attempt.get("status"),
                    iterations=attempt.get("iterations"),
                    runtime=attempt.get("runtime_s", 0.0),
                    candidate_postchecks=bool(
                        attempt.get("candidate_trustworthy", False)
                    ),
                    final_postchecks=final_postchecks,
                    factorization=factorization,
                    actual_hbf=actual_hbf,
                )
            )
        for attempt in audit.get("stage2_candidate_attempts", []):
            attempts.append(
                _attempt_row(
                    update,
                    transition,
                    interval_index,
                    source,
                    global_step,
                    phase="stage2",
                    attempt_identifier=str(
                        attempt.get("attempt_name", "stage2_candidate")
                    ),
                    solver=attempt.get("solver"),
                    warm=attempt.get("warm_start", False),
                    status=attempt.get(
                        "solver_status", attempt.get("status")
                    ),
                    iterations=attempt.get("iterations"),
                    runtime=attempt.get("runtime_s", 0.0),
                    candidate_postchecks=bool(
                        attempt.get("candidate_passed_all_postchecks", False)
                    ),
                    final_postchecks=final_postchecks,
                    factorization=factorization,
                    actual_hbf=actual_hbf,
                )
            )

    classified = [classify_warning(dict(row)) for row in captured_warnings]
    inaccurate_indices = [
        index
        for index, attempt in enumerate(attempts)
        if str(attempt["solver_status"]).strip().lower() == "optimal_inaccurate"
    ]
    inaccurate_warnings = [
        row
        for row in classified
        if row["advisory_category"] == "cvxpy_solution_may_be_inaccurate"
    ]
    # CVXPY may retain ``optimal_inaccurate`` as the solver status without
    # emitting a Python warning for every such solve. The auditable invariant
    # is that every warning maps to an eligible attempt, not the converse.
    mapping_complete = len(inaccurate_warnings) <= len(inaccurate_indices)
    for attempt in attempts:
        attempt.update(
            {
                "warning_category": "",
                "normalized_warning_text": "",
                "advisory_category": "none",
                "advisory_fatal": False,
                "advisory_known": True,
                "advisory_mapping_complete": mapping_complete,
            }
        )
    for index, warning in zip(
        inaccurate_indices, inaccurate_warnings, strict=False
    ):
        attempts[index].update(
            {
                "warning_category": warning.get("category", ""),
                "normalized_warning_text": warning[
                    "normalized_warning_text"
                ],
                "advisory_category": warning["advisory_category"],
                "advisory_fatal": warning["fatal"],
                "advisory_known": warning["known_category"],
            }
        )
    unmatched = [
        row
        for row in classified
        if row["advisory_category"] != "cvxpy_solution_may_be_inaccurate"
    ]
    for warning in unmatched:
        attempts.append(
            {
                "update": update,
                "transition": transition,
                "fast_interval": None,
                "source": source,
                "global_step": global_step,
                "phase": "unmapped_warning",
                "attempt_identifier": "unmapped_warning",
                "solver_name": "unknown",
                "warm_cold_status": "unknown",
                "solver_status": "unknown",
                "solver_iterations": None,
                "solver_runtime_seconds": 0.0,
                "all_candidate_postchecks_passed": False,
                "all_interval_hard_postchecks_passed": False,
                "factorization_passed": False,
                "actual_hbf_hard_checks_passed": False,
                "warning_category": warning.get("category", ""),
                "normalized_warning_text": warning[
                    "normalized_warning_text"
                ],
                "advisory_category": warning["advisory_category"],
                "advisory_fatal": warning["fatal"],
                "advisory_known": warning["known_category"],
                "advisory_mapping_complete": False,
            }
        )
    if not mapping_complete:
        for attempt in attempts:
            attempt["advisory_mapping_complete"] = False
    return attempts


def _direct_solver_advisory_rows(
    records,
    captured_warnings,
    solver_advisory_records,
    *,
    update,
    transition,
    source,
    global_step,
):
    outcomes = {}
    for interval_index, record in enumerate(records):
        audit = record["realized_gap"].hbf_result.audit
        outcomes[interval_index] = {
            "audit": audit,
            "final_postchecks": bool(audit.get("hard_postchecks_all_passed")),
            "factorization": audit.get("factorization_valid") is True,
            "actual_hbf": bool(
                audit.get("actual_hbf_reward_authority_confirmed") is True
                and audit.get("finite_metrics") is True
                and audit.get("physical_power_budget_valid") is True
                and audit.get("factorized_hbf_gamma_fraction") == 1.0
                and audit.get("active_user_rate_target_fraction") == 1.0
            ),
        }
    all_final = bool(
        outcomes and all(row["final_postchecks"] for row in outcomes.values())
    )
    all_factorization = bool(
        outcomes and all(row["factorization"] for row in outcomes.values())
    )
    all_actual = bool(
        outcomes and all(row["actual_hbf"] for row in outcomes.values())
    )
    rows = []
    central_warning_signatures = []
    for solve in solver_advisory_records:
        interval = int(solve.get("fast_interval", -1))
        outcome = outcomes.get(interval)
        audit = {} if outcome is None else outcome["audit"]
        classified = [
            classify_warning(dict(item))
            for item in solve.get("warnings", [])
        ]
        central_warning_signatures.extend(
            warning_signature(item) for item in classified
        )
        category = "none"
        fatal = False
        known = True
        if classified:
            categories = {
                str(item["advisory_category"]) for item in classified
            }
            if len(categories) == 1:
                category = next(iter(categories))
            else:
                category = "multiple_warning_categories"
            fatal = any(bool(item["fatal"]) for item in classified)
            known = all(bool(item["known_category"]) for item in classified)
            if len(categories) > 1:
                fatal = True
                known = False
        final_postchecks = (
            all_final if outcome is None else outcome["final_postchecks"]
        )
        factorization = (
            all_factorization if outcome is None else outcome["factorization"]
        )
        actual_hbf = all_actual if outcome is None else outcome["actual_hbf"]
        phase = str(solve.get("phase", "unknown"))
        attempt_identifier = str(
            solve.get("attempt_identifier", "unknown")
        )
        candidate_postchecks = _candidate_postcheck_for_direct_solve(
            audit,
            phase,
            attempt_identifier,
            solve.get("solver_status"),
        )
        rows.append(
            {
                "update": update,
                "transition": transition,
                "fast_interval": interval,
                "source": source,
                "global_step": global_step,
                "phase": phase,
                "attempt_identifier": attempt_identifier,
                "solver_name": str(solve.get("solver_name", "unknown")),
                "warm_cold_status": str(
                    solve.get("warm_cold_status", "unknown")
                ),
                "solver_status": str(
                    solve.get("solver_status", "unknown")
                ),
                "solver_iterations": solve.get("solver_iterations"),
                "solver_runtime_seconds": float(
                    solve.get("solver_runtime_seconds", 0.0)
                ),
                "solver_reported_runtime_seconds": solve.get(
                    "solver_reported_runtime_seconds"
                ),
                "solver_primal_residual": solve.get(
                    "solver_primal_residual", "NOT_EXPOSED"
                ),
                "solver_dual_residual": solve.get(
                    "solver_dual_residual", "NOT_EXPOSED"
                ),
                "solver_absolute_gap": solve.get(
                    "solver_absolute_gap", "NOT_EXPOSED"
                ),
                "solver_relative_gap": solve.get(
                    "solver_relative_gap", "NOT_EXPOSED"
                ),
                "solver_native_termination_status": solve.get(
                    "solver_native_termination_status", "NOT_EXPOSED"
                ),
                "solver_native_diagnostics": copy.deepcopy(
                    solve.get(
                        "solver_native_diagnostics",
                        {
                            "primal_residual": "NOT_EXPOSED",
                            "dual_residual": "NOT_EXPOSED",
                            "absolute_gap": "NOT_EXPOSED",
                            "relative_gap": "NOT_EXPOSED",
                            "termination_status": "NOT_EXPOSED",
                        },
                    )
                ),
                "all_candidate_postchecks_passed": candidate_postchecks,
                "all_interval_hard_postchecks_passed": final_postchecks,
                "factorization_passed": factorization,
                "actual_hbf_hard_checks_passed": actual_hbf,
                "warning_count": len(classified),
                "warning_category": (
                    ""
                    if not classified
                    else ",".join(
                        str(item.get("category", ""))
                        for item in classified
                    )
                ),
                "normalized_warning_text": (
                    ""
                    if not classified
                    else " | ".join(
                        item["normalized_warning_text"]
                        for item in classified
                    )
                ),
                "warning_records": classified,
                "advisory_category": category,
                "advisory_fatal": fatal,
                "advisory_known": known,
                "advisory_mapping_complete": True,
                "exact_solve_boundary_capture": True,
            }
        )

    outer = [classify_warning(dict(item)) for item in captured_warnings]
    outer_signatures = sorted(warning_signature(item) for item in outer)
    central_signatures = sorted(central_warning_signatures)
    mapping_complete = outer_signatures == central_signatures
    if not mapping_complete:
        for row in rows:
            row["advisory_mapping_complete"] = False
        central_remaining = list(central_signatures)
        for item in outer:
            signature = warning_signature(item)
            if signature in central_remaining:
                central_remaining.remove(signature)
                continue
            rows.append(
                {
                    "update": update,
                    "transition": transition,
                    "fast_interval": None,
                    "source": source,
                    "global_step": global_step,
                    "phase": "unmapped_warning",
                    "attempt_identifier": "unmapped_warning",
                    "solver_name": "unknown",
                    "warm_cold_status": "unknown",
                    "solver_status": "unknown",
                    "solver_iterations": None,
                    "solver_runtime_seconds": 0.0,
                    "solver_reported_runtime_seconds": None,
                    "solver_primal_residual": "NOT_EXPOSED",
                    "solver_dual_residual": "NOT_EXPOSED",
                    "solver_absolute_gap": "NOT_EXPOSED",
                    "solver_relative_gap": "NOT_EXPOSED",
                    "solver_native_termination_status": "NOT_EXPOSED",
                    "all_candidate_postchecks_passed": False,
                    "all_interval_hard_postchecks_passed": False,
                    "factorization_passed": False,
                    "actual_hbf_hard_checks_passed": False,
                    "warning_count": 1,
                    "warning_category": item.get("category", ""),
                    "normalized_warning_text": item[
                        "normalized_warning_text"
                    ],
                    "warning_records": [item],
                    "advisory_category": "unmapped_solver_warning",
                    "advisory_fatal": True,
                    "advisory_known": False,
                    "advisory_mapping_complete": False,
                    "exact_solve_boundary_capture": False,
                }
            )
    return rows


def _candidate_postcheck_for_direct_solve(
    audit,
    phase,
    attempt_identifier,
    status,
):
    normalized_status = str(status or "").strip().lower()
    if phase in {
        "predecision_qos_fd",
        "fixed_reference_fd",
        "reduced_fd",
        "fd_sdp",
    }:
        return normalized_status in {"optimal", "optimal_inaccurate", "ok"}
    if phase in {"phase1a", "phase1b"}:
        for attempt in audit.get("phase1_attempts", []):
            if str(attempt.get("attempt_name")) == attempt_identifier:
                return bool(attempt.get("candidate_trustworthy"))
    if phase == "stage2":
        for attempt in audit.get("stage2_candidate_attempts", []):
            if str(attempt.get("attempt_name")) == attempt_identifier:
                return bool(
                    attempt.get("candidate_passed_all_postchecks")
                    or (
                        not attempt.get("candidate_checked", True)
                        and normalized_status
                        in {"optimal", "optimal_inaccurate"}
                    )
                )
    if phase == "m4_stage1":
        return bool(audit.get("m3_certificate_valid"))
    if phase == "stage2a":
        return normalized_status in {"optimal", "optimal_inaccurate"}
    return normalized_status in {"optimal", "optimal_inaccurate", "ok"}


def warning_signature(item):
    return (
        str(item.get("category", "")),
        normalize_warning_text(item.get("message", "")),
    )


def _attempt_row(
    update,
    transition,
    interval,
    source,
    global_step,
    *,
    phase,
    attempt_identifier,
    solver,
    warm,
    status,
    iterations,
    runtime,
    candidate_postchecks,
    final_postchecks,
    factorization,
    actual_hbf,
):
    return {
        "update": update,
        "transition": transition,
        "fast_interval": interval,
        "source": source,
        "global_step": global_step,
        "phase": phase,
        "attempt_identifier": attempt_identifier,
        "solver_name": str(solver or "unknown"),
        "warm_cold_status": "warm" if bool(warm) else "cold",
        "solver_status": str(status or "unknown").strip().lower(),
        "solver_iterations": iterations,
        "solver_runtime_seconds": float(runtime or 0.0),
        "all_candidate_postchecks_passed": bool(candidate_postchecks),
        "all_interval_hard_postchecks_passed": bool(final_postchecks),
        "factorization_passed": bool(factorization),
        "actual_hbf_hard_checks_passed": bool(actual_hbf),
    }


def validate_collected_transition(exported, fairness, advisories):
    penalties = np.asarray(
        [row.get("fairness_penalty", np.nan) for row in fairness], dtype=float
    )
    deficits = np.asarray(
        [row.get("fairness_deficit", np.nan) for row in fairness], dtype=float
    )
    warning_gate = bool(
        all(
            row["advisory_known"]
            and not row["advisory_fatal"]
            and row["advisory_mapping_complete"]
            for row in advisories
        )
    )
    fairness_gate = bool(
        deficits.size
        and np.all(np.isfinite(deficits))
        and np.all((deficits >= 0.0) & (deficits <= 1.0))
        and np.all(np.isfinite(penalties))
        and np.all((penalties >= 0.0) & (penalties <= 0.05))
        and np.allclose(penalties, 0.05 * deficits, rtol=0.0, atol=1.0e-15)
        and all(row.get("relative_fairness_is_fatal") is False for row in fairness)
        and all(
            int(row.get("fairness_only_extra_solver_calls", -1)) == 0
            for row in fairness
        )
    )
    checks = {
        "raw_power_valid": exported.get("raw_power_valid") is True,
        "actual_hbf_power_valid": exported.get("hbf_power_valid") is True,
        "factorization_valid": exported.get("factorization_valid") is True,
        "actual_hbf_metric_available": (
            exported.get("actual_hbf_metric_available") is True
        ),
        "actual_hbf_authority": (
            exported.get("actual_hbf_reward_authority_confirmed") is True
        ),
        "gamma_fraction_one": np.isclose(
            float(exported.get("gamma_fraction", np.nan)), 1.0
        ),
        "rate_fraction_one": np.isclose(
            float(exported.get("rate_fraction", np.nan)), 1.0
        ),
        "invalid_log2_zero": (
            int(exported.get("invalid_log2_warning_count", -1)) == 0
        ),
        "hard_interval_checks": all(
            all(hard_interval_checks(record).values())
            for record in _records_from_last_package_context(exported)
        )
        if "_records" in exported
        else all(row.get("hard_postchecks_all_passed") is True for row in fairness),
        "advisories_known_nonfatal_and_mapped": warning_gate,
        "fairness_contract_valid": fairness_gate,
    }
    return {**checks, "all_checks_pass": all(checks.values())}


def _records_from_last_package_context(exported):
    return exported.get("_records", [])


def validate_on_policy_batch(
    update_index,
    hashes,
    historical_hashes,
    transition_hashes_by_update,
    source_policy_hash,
    source_critic_hash,
    rows,
    policy,
    critic,
    rollout,
):
    prior = set(historical_hashes)
    for values in transition_hashes_by_update.values():
        prior.update(values)
    checks = {
        "exactly_four_transitions": len(hashes) == ROLLOUT_STEPS,
        "four_unique_transition_hashes": len(set(hashes)) == ROLLOUT_STEPS,
        "no_historical_or_prior_update_overlap": not prior.intersection(hashes),
        "single_source_policy": all(
            row["source_policy_hash"] == source_policy_hash for row in rows
        ),
        "single_source_critic": all(
            row["source_critic_hash"] == source_critic_hash for row in rows
        ),
        "policy_unchanged_during_collection": policy.checksum()
        == source_policy_hash,
        "critic_unchanged_during_collection": critic.checksum()
        == source_critic_hash,
        "rollout_contains_exactly_four": len(rollout) == ROLLOUT_STEPS,
        "global_steps_unique": len({int(row["global_step"]) for row in rows})
        == ROLLOUT_STEPS,
        "no_selective_resampling": [int(row["global_step"]) for row in rows]
        == list(
            range(
                int(rows[0]["global_step"]),
                int(rows[0]["global_step"]) + ROLLOUT_STEPS,
            )
        ),
    }
    return {
        "update": update_index,
        "transition_hashes": hashes,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def update_critic_then_actor(policy, critic, rollout, contract):
    gae_started = time.perf_counter()
    (
        returns,
        advantages,
        normalized_advantages,
        bootstrap_values,
        normalization_fallback,
    ) = rollout.duration_aware_gae(contract.gamma_fast, contract.gae_lambda)
    gae_seconds = time.perf_counter() - gae_started
    transitions = rollout.transitions
    critic_result = critic.critic_update(
        transitions,
        returns,
        learning_rate=contract.critic_learning_rate,
        grad_clip=contract.gradient_clip,
    )
    actor_result = policy.actor_update(
        transitions,
        normalized_advantages,
        learning_rate=contract.actor_learning_rate,
        entropy_coef=contract.entropy_coefficient,
        grad_clip=contract.gradient_clip,
        beta_position=contract.beta_position,
        mask_duration_policy_gradient=True,
    )
    consumed = len(rollout.consume())
    return ActorCriticUpdateDiagnostics(
        returns=returns,
        advantages=advantages,
        normalized_advantages=normalized_advantages,
        bootstrap_values=bootstrap_values,
        advantage_normalization_fallback=normalization_fallback,
        terminated_count=sum(bool(row["terminated"]) for row in transitions),
        truncated_count=sum(bool(row["truncated"]) for row in transitions),
        actor=actor_result,
        critic=critic_result,
        consumed_transitions=consumed,
        gae_seconds=float(gae_seconds),
    )


def optimizer_gate(
    update_index,
    before,
    after,
    update,
    position_gate,
):
    checks = {
        "actor_counter_exact": (
            before["actor_optimizer_step"] == update_index - 1
            and after["actor_optimizer_step"] == update_index
        ),
        "critic_counter_exact": (
            before["critic_optimizer_step"] == update_index - 1
            and after["critic_optimizer_step"] == update_index
        ),
        "actor_loss_finite": np.isfinite(update.actor.actor_loss),
        "critic_loss_finite": np.isfinite(update.critic.critic_loss),
        "actor_gradients_finite": update.actor.gradients_finite,
        "critic_gradients_finite": update.critic.gradients_finite,
        "all_parameters_and_optimizer_states_finite": after["all_finite"],
        "duration_head_masked": (
            update.actor.duration_head_policy_gradient_masked
            and update.actor.duration_head_gradient_norm == 0.0
        ),
        "position_continuity": position_gate["passed"],
        "four_transitions_consumed_once": (
            update.consumed_transitions == ROLLOUT_STEPS
            and after["rollout_size"] == 0
            and after["rollout_total_consumed"]
            == before["rollout_total_consumed"] + ROLLOUT_STEPS
        ),
    }
    return {
        "checks": checks,
        "position_continuity_gate": position_gate,
        "all_checks_pass": all(checks.values()),
    }


def evaluate_fixed_matched_states(
    config,
    encoder,
    policy,
    critic,
    frozen_records,
    expected_provenance,
    *,
    stage_name,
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
    all_advisories = []
    all_phase = []
    all_actions = []
    for state_id in MATCHED_STATE_IDS:
        frozen = frozen_records[int(state_id)]
        eval_env.restore_full_snapshot(copy.deepcopy(frozen["snapshot"]))
        encoded = encoder.encode(eval_env.get_top_state())
        neural_started = time.perf_counter()
        output = policy.forward(encoded.features, encoded.fa_embeddings)
        greedy = policy.greedy_action(encoded)
        critic_value = critic.value(encoded)
        neural_forward_seconds = time.perf_counter() - neural_started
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
            current_normalized.copy()
            if action.stay
            else action.target_positions_normalized.copy()
        )
        projection = continuous_action_projection_diagnostics(
            current,
            output.position_logits[0],
            executed_target,
            config,
            radius_wavelengths=policy.position_radius_wavelengths,
        )
        evaluation_started = time.perf_counter()
        with SolverAdvisoryCollector(
            update=update_index,
            transition=int(state_id),
            source=stage_name,
            global_step=-1,
        ) as solver_advisory_collector:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = eval_env.step_top(action)
        wall_seconds = time.perf_counter() - evaluation_started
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
        captured = warning_rows(caught)
        advisories = build_solver_advisory_rows(
            eval_env.last_fast_records,
            captured,
            update=update_index,
            transition=int(state_id),
            source=stage_name,
            global_step=-1,
            solver_advisory_records=solver_advisory_collector.records,
        )
        interval_fairness = fairness_rows_from_records(
            eval_env.last_fast_records,
            source=stage_name,
            transition_index=int(state_id),
            global_step=-1,
        )
        fairness = transition_fairness_summary(
            interval_fairness,
            result_reward=float(result.reward),
            cycle_time=float(eval_env.last_wallclock_metrics.cycle_duration),
            slot_time=float(config.pilot_time + config.data_time),
            top_sensing_weight=float(config.top_reward_sensing_weight),
        )
        reward = canonical_reward_breakdown(eval_env, result)
        phase = extract_phase1_rows(
            eval_env.last_fast_records,
            update=update_index,
            global_step=-1,
            source=stage_name,
            evaluation_state_id=int(state_id),
            invalid_log2_count=sum(
                "log2" in normalize_warning_text(row.get("message", ""))
                for row in captured
            ),
        )
        audits = [
            record["realized_gap"].hbf_result.audit
            for record in eval_env.last_fast_records
        ]
        solver_attempt_count = len(advisories)
        retry_fallback_count = sum(
            int(audit.get("stage2_candidate_attempt_count", 0)) > 1
            or audit.get("fallback_used") is True
            for audit in audits
        )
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
            "raw_power_valid": all(
                row.get("stage2_numerical_schema")
                == "mode_specific_v11_scaled_identity_actual_hbf_authoritative"
                or row.get("raw_covariance_power_valid") is True
                for row in intervals
            ),
            "actual_hbf_power_valid": all(
                row.get("physical_power_budget_valid") is True for row in intervals
            ),
            "factorization_valid": all(
                row.get("factorization_valid") is True for row in intervals
            ),
            "finite_actual_hbf_sensing": np.isfinite(float(result.sensing_avg)),
            "actual_hbf_authority": all(
                row.get("hbf_reward_authority_confirmed") is True
                for row in intervals
            ),
            "checkpoint_provenance": bool(source_tree_hash),
            "warning_safety": all(
                row["advisory_known"]
                and not row["advisory_fatal"]
                and row["advisory_mapping_complete"]
                for row in advisories
            ),
            "fairness_contract": validate_fairness_rows(interval_fairness),
        }
        row = {
            **frozen["metadata"],
            "stage": stage_name,
            "update": update_index,
            "deterministic_policy_action": {
                "stay": action.stay,
                "target_positions_normalized": action.target_positions_normalized,
                "greedy_duration_before_override": greedy.duration,
                "executed_duration": EXECUTED_DURATION,
            },
            "deterministic_policy_action_hash": value_hash(
                {
                    "stay": action.stay,
                    "target": action.target_positions_normalized,
                    "duration": EXECUTED_DURATION,
                }
            ),
            "observation_hash": value_hash(
                {
                    "features": encoded.features,
                    "fa_embeddings": encoded.fa_embeddings,
                    "current_positions": encoded.current_positions_meters,
                }
            ),
            "policy_distribution_parameters": {
                "position_mean": output.position_logits[0],
                "position_std": policy.position_std_values(),
                "stay_logit": float(output.stay_logits[0]),
                "stay_probability": stable_sigmoid(
                    float(output.stay_logits[0])
                ),
                "duration_logits": output.duration_logits[0],
                "duration_probabilities": softmax(
                    output.duration_logits[0]
                ),
                "duration_head_policy_gradient_masked": True,
            },
            "critic_value": float(critic_value),
            "projected_placement_hash": value_hash(executed_target),
            "raw_action_norm": float(np.linalg.norm(output.position_logits[0])),
            **projection,
            "solver_attempt_count": solver_attempt_count,
            "phase1_invocation_count": sum(
                audit.get("phase1_enabled") is True for audit in audits
            ),
            "retry_fallback_count": retry_fallback_count,
            "cvxpy_advisory_count": advisory_category_counts(
                advisories
            ).get("cvxpy_solution_may_be_inaccurate", 0),
            "invalid_log2_warning_count": sum(
                any(pattern in normalize_warning_text(item.get("message", ""))
                    for pattern in FATAL_WARNING_PATTERNS)
                for item in captured
            ),
            "advisory_categories": sorted(
                {
                    item["advisory_category"]
                    for item in advisories
                    if item["advisory_category"] != "none"
                }
            ),
            "raw_full_covariance_psd_margin": [
                audit.get("raw_stage2_candidate_minimum_eigenvalue")
                for audit in audits
            ],
            "raw_power_w": [
                audit.get("raw_covariance_power_w") for audit in audits
            ],
            "actual_hbf_power_w": [
                audit.get("factorized_hbf_power_w") for audit in audits
            ],
            "gamma_satisfaction_fraction": finite_min(
                audit.get("factorized_hbf_gamma_fraction") for audit in audits
            ),
            "rate_satisfaction_fraction": finite_min(
                audit.get("active_user_rate_target_fraction") for audit in audits
            ),
            "factorization_valid": gate["factorization_valid"],
            "actual_hbf_authority": gate["actual_hbf_authority"],
            "communication_rates_bps": base["communication_rates_bps"],
            "mean_communication_rate_bps": float(
                np.mean(base["communication_rates_bps"])
            ),
            "hbf_interval_audit": intervals,
            "q_abs_by_target_by_interval": [
                audit.get("q_abs_hbf_by_object") for audit in audits
            ],
            "q_rel_by_target_by_interval": [
                audit.get("q_rel_by_object") for audit in audits
            ],
            "pre_fairness_reward": fairness[
                "reward_before_fairness_penalty"
            ],
            "fairness_deficit_by_interval": fairness[
                "fairness_deficit_by_fast_interval"
            ],
            "fairness_penalty_by_interval": fairness[
                "fairness_penalty_by_fast_interval"
            ],
            "first_failed_relative_fairness_object_by_interval": [
                row.get("first_failed_relative_fairness_object")
                for row in interval_fairness
            ],
            "final_reward": float(result.reward),
            "top_reward": float(result.reward),
            "sensing_utility": float(result.sensing_avg),
            "sensing_reward_term": reward["sensing_reward_term"],
            "runtime_breakdown": copy.deepcopy(eval_env.last_runtime_breakdown),
            "evaluation_wall_seconds": wall_seconds,
            "neural_forward_seconds": float(neural_forward_seconds),
            "gate_checks": gate,
            "evaluation_valid": all(gate.values()),
        }
        rows.append(row)
        all_advisories.extend(advisories)
        all_phase.extend(phase)
        all_actions.append(
            action_diagnostic_row(
                stage_name,
                update_index,
                -1,
                int(state_id),
                stable_sigmoid(float(output.stay_logits[0])),
                action.stay,
                projection,
                phase,
            )
        )
    if capture_training_hashes(policy, critic) != learner_before:
        raise RuntimeError("matched evaluation mutated learner state")
    return rows, all_advisories, all_phase, all_actions


def validate_fairness_rows(rows):
    deficits = np.asarray([row.get("fairness_deficit") for row in rows], dtype=float)
    penalties = np.asarray([row.get("fairness_penalty") for row in rows], dtype=float)
    return bool(
        deficits.size
        and np.all(np.isfinite(deficits))
        and np.all((deficits >= 0.0) & (deficits <= 1.0))
        and np.all(np.isfinite(penalties))
        and np.all((penalties >= 0.0) & (penalties <= 0.05))
        and np.allclose(penalties, 0.05 * deficits, rtol=0.0, atol=1.0e-15)
        and all(row.get("relative_fairness_is_fatal") is False for row in rows)
        and all(
            int(row.get("fairness_only_extra_solver_calls", -1)) == 0
            for row in rows
        )
    )


def build_success_transition_package(
    pre_context,
    transition,
    exported,
    env,
    fairness,
    advisories,
):
    return {
        "schema_version": "soft_fairness_success_transition_replay_v1",
        **pre_context,
        "transition": copy.deepcopy(transition),
        "exported_transition": copy.deepcopy(exported),
        "post_action_continuation_state": copy.deepcopy(
            env.get_continuation_state()
        ),
        "post_action_state_identifier": value_hash(env.get_continuation_state()),
        "fairness_diagnostics": copy.deepcopy(fairness),
        "advisory_audit": copy.deepcopy(advisories),
        "full_m4_hbf_audits": [
            copy.deepcopy(record["realized_gap"].hbf_result.audit)
            for record in env.last_fast_records
        ],
        "interval_provenance": [
            {
                "physical_state_hash": record.get("physical_state_hash"),
                "placement_hash": record.get("placement_hash"),
                "channel_hash": record.get("channel_hash"),
                "schedule_hash": record.get("schedule_hash"),
            }
            for record in env.last_fast_records
        ],
        "runtime_breakdown": copy.deepcopy(env.last_runtime_breakdown),
    }


def compact_transition_package(package, path):
    return {
        "schema_version": package["schema_version"],
        "update": package["update"],
        "transition_offset": package["transition_offset"],
        "global_step": package["global_step"],
        "source_checkpoint": package["source_checkpoint"],
        "source_policy_hash": package["source_policy_hash"],
        "source_critic_hash": package["source_critic_hash"],
        "pre_action_state_identifier": value_hash(
            package["pre_action_continuation_state"]
        ),
        "post_action_state_identifier": package[
            "post_action_state_identifier"
        ],
        "policy_rng_state_hash": value_hash(package["policy_rng_state"]),
        "numpy_rng_state_hash": value_hash(package["numpy_rng_state"]),
        "python_rng_state_hash": value_hash(package["python_rng_state"]),
        "transition_hash": package["exported_transition"]["transition_hash"],
        "interval_provenance": package["interval_provenance"],
        "fairness_diagnostics": package["fairness_diagnostics"],
        "advisory_audit": package["advisory_audit"],
        "runtime_breakdown": package["runtime_breakdown"],
        "full_replay_package": relative_path(path),
    }


def persist_outer_failure(run_dir, manifest, pre_context, env, exc):
    index = len(manifest["failures"])
    directory = run_dir / "failed_transitions" / f"outer_failure_{index:03d}"
    directory.mkdir(parents=True, exist_ok=False)
    package = {
        "schema_version": "soft_fairness_updates_005_006_failure_replay_v1",
        **pre_context,
        "post_failure_continuation_state": copy.deepcopy(
            env.get_continuation_state()
        ),
        "fast_records": copy.deepcopy(getattr(env, "last_fast_records", [])),
        "runtime_breakdown": copy.deepcopy(
            getattr(env, "last_runtime_breakdown", {})
        ),
        "exception_type": type(exc).__name__,
        "exception_message": str(exc),
        "traceback": traceback.format_exc(),
    }
    path = directory / "full_replay_package.pkl"
    atomic_write_pickle(path, package)
    row = {
        "index": index,
        "update": pre_context.get("update"),
        "transition_offset": pre_context.get("transition_offset"),
        "global_step": pre_context.get("global_step"),
        "reason": f"{type(exc).__name__}: {exc}",
        "package": relative_path(path),
        "package_sha256": file_sha256(path),
    }
    manifest["failures"].append(row)
    atomic_write_json(run_dir / "failure_manifest.json", manifest)


def build_update_row(
    update_index,
    update,
    optimizer_audit,
    integrity,
    transitions,
    fairness,
    advisories,
    phases,
    matched,
    gradients,
    parameters,
    runtime,
    batch_hash,
    paths,
):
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
        "update": update_index,
        "status": "completed",
        "fresh_transition_count": len(transitions),
        "batch_hash": batch_hash,
        "transition_hashes": [row["transition_hash"] for row in transitions],
        "rollout_integrity": integrity,
        "actor_loss": update.actor.actor_loss,
        "critic_loss": update.critic.critic_loss,
        "entropy": update.actor.entropy,
        "position_log_std": optimizer_audit[
            "position_log_std_statistics"
        ],
        "actor_gradient_norm": update.actor.gradient_norm,
        "critic_gradient_norm": update.critic.gradient_norm,
        "position_head_gradient_norm": update.actor.position_head_gradient_norm,
        "position_trunk_gradient_norm": update.actor.position_trunk_gradient_norm,
        "stay_head_gradient_norm": update.actor.stay_head_gradient_norm,
        "duration_head_gradient_norm": update.actor.duration_head_gradient_norm,
        "duration_head_policy_gradient_masked": (
            update.actor.duration_head_policy_gradient_masked
        ),
        "position_trunk_gradient_norm_by_layer": (
            update.actor.position_trunk_gradient_norm_by_layer
        ),
        "position_trunk_parameter_delta_l2": position_trunk_parameter_delta(
            parameters
        ),
        "position_head_parameter_delta_l2": position_head_delta,
        "actor_parameter_delta_l2": actor_all[
            "absolute_parameter_change_l2"
        ],
        "critic_parameter_delta_l2": critic_all[
            "absolute_parameter_change_l2"
        ],
        "optimizer_audit": optimizer_audit,
        "mean_rollout_reward": float(
            np.mean([float(row["reward"]) for row in transitions])
        ),
        "matched_mean_reward": float(
            np.mean([float(row["top_reward"]) for row in matched])
        ),
        "mean_fairness_penalty": float(
            np.mean([float(row["fairness_penalty"]) for row in fairness])
        ),
        "fairness_miss_count": sum(
            not bool(row["relative_fairness_satisfied"]) for row in fairness
        ),
        "hard_failure_count": 0,
        "solver_attempt_count": len(advisories),
        "phase1_invocation_count": sum(
            row.get("phase1_invoked") is True for row in phases
        ),
        "solver_retry_fallback_count": sum(
            row.get("cold_retry_status") not in {"not_run", "", None}
            or row.get("fallback_status") not in {"not_used", "", None}
            for row in phases
        ),
        "advisory_count": advisory_count(advisories),
        "advisory_categories": sorted(
            {
                row["advisory_category"]
                for row in advisories
                if row["advisory_category"] != "none"
            }
        ),
        "runtime": runtime,
        "checkpoint": relative_path(paths.metadata.parent),
    }


def aggregate_fairness_audit(
    fairness_rows,
    transition_rows,
    matched_rows,
    action_rows,
    phase_rows,
):
    deficit_values = [
        float(row["fairness_deficit"]) for row in fairness_rows
    ]
    penalty_values = [
        float(row["fairness_penalty"]) for row in fairness_rows
    ]
    for row in matched_rows:
        deficit_values.extend(
            float(value)
            for value in row.get("fairness_deficit_by_interval", [])
        )
        penalty_values.extend(
            float(value)
            for value in row.get("fairness_penalty_by_interval", [])
        )
    deficits = np.asarray(deficit_values, dtype=float)
    penalties = np.asarray(penalty_values, dtype=float)
    responsible: dict[str, int] = {}
    for row in fairness_rows:
        if float(row["fairness_deficit"]) <= 0.0:
            continue
        target = str(row.get("first_failed_relative_fairness_object"))
        responsible[target] = responsible.get(target, 0) + 1
    for row in matched_rows:
        for deficit, target in zip(
            row.get("fairness_deficit_by_interval", []),
            row.get(
                "first_failed_relative_fairness_object_by_interval", []
            ),
            strict=True,
        ):
            if float(deficit) <= 0.0:
                continue
            key = str(target)
            responsible[key] = responsible.get(key, 0) + 1
    transition_penalties = [
        float(row.get("top_reward_fairness_penalty", 0.0))
        for row in transition_rows
    ]
    matched_penalties = [
        float(row["pre_fairness_reward"]) - float(row["final_reward"])
        for row in matched_rows
    ]
    samples = []
    for row in transition_rows:
        samples.append(
            {
                "penalty": float(
                    np.mean(row.get("fairness_penalty_by_fast_interval", [0.0]))
                ),
                "pre_reward": float(row.get("reward_before_fairness_penalty", 0.0)),
                "displacement": float(
                    row.get("physical_target_displacement_l2_m", 0.0)
                ),
                "projection_count": float(
                    row.get("num_track_clips", 0)
                    + row.get("num_spacing_adjustments", 0)
                    + row.get("num_sort_reorders", 0)
                ),
                "solver_runtime": float(
                    row.get("runtime_breakdown", {}).get(
                        "m4_total_solver_seconds", 0.0
                    )
                ),
            }
        )
    for row in matched_rows:
        samples.append(
            {
                "penalty": float(
                    np.mean(
                        row.get("fairness_penalty_by_interval", [0.0])
                    )
                ),
                "pre_reward": float(
                    row.get("pre_fairness_reward", 0.0)
                ),
                "displacement": float(
                    row.get("physical_target_displacement_l2_m", 0.0)
                ),
                "projection_count": float(
                    row.get("num_track_clips", 0)
                    + row.get("num_spacing_adjustments", 0)
                    + row.get("num_sort_reorders", 0)
                ),
                "solver_runtime": float(
                    row.get("runtime_breakdown", {}).get(
                        "m4_total_solver_seconds", 0.0
                    )
                ),
            }
        )
    return {
        "interval_count": int(deficits.size),
        "nonzero_deficit_fraction": (
            float(np.mean(deficits > 0.0)) if deficits.size else None
        ),
        "fairness_deficit": distribution(deficits),
        "fairness_penalty": distribution(penalties),
        "total_reward_reduction": float(
            sum(transition_penalties) + sum(matched_penalties)
        ),
        "target_maximum_deficit_frequency": responsible,
        "solver_calls_attributable_solely_to_fairness": 0,
        "fairness_changed_retry_or_fallback": False,
        "correlations": {
            "penalty_vs_pre_fairness_reward": correlation(
                samples, "penalty", "pre_reward"
            ),
            "penalty_vs_action_displacement": correlation(
                samples, "penalty", "displacement"
            ),
            "penalty_vs_projection_count": correlation(
                samples, "penalty", "projection_count"
            ),
            "penalty_vs_solver_runtime": correlation(
                samples, "penalty", "solver_runtime"
            ),
        },
    }


def distribution(values):
    array = np.asarray(values, dtype=float)
    if not array.size:
        return {"minimum": None, "median": None, "mean": None, "maximum": None}
    return {
        "minimum": float(np.min(array)),
        "median": float(np.median(array)),
        "mean": float(np.mean(array)),
        "maximum": float(np.max(array)),
    }


def correlation(samples, left, right):
    if len(samples) < 2:
        return None
    x = np.asarray([row[left] for row in samples], dtype=float)
    y = np.asarray([row[right] for row in samples], dtype=float)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def aggregate_advisory_audit(rows):
    categories = advisory_category_counts(rows)
    return {
        "solver_attempt_count": len(rows),
        "advisory_count": sum(categories.values()),
        "categories": categories,
        "fatal_warning_count": sum(
            count_row_warnings(row)
            for row in rows
            if bool(row["advisory_fatal"])
        ),
        "unseen_advisory_count": sum(
            count_row_warnings(row)
            for row in rows
            if not bool(row["advisory_known"])
        ),
        "mapping_failure_count": sum(
            not bool(row["advisory_mapping_complete"]) for row in rows
        ),
        "invalid_numerical_warning_count": categories.get(
            "fatal_numerical_warning", 0
        ),
    }


def advisory_category_counts(rows):
    categories: dict[str, int] = {}
    for row in rows:
        warning_records = row.get("warning_records") or []
        if warning_records:
            for warning in warning_records:
                category = str(
                    warning.get("advisory_category")
                    or classify_warning(dict(warning))["advisory_category"]
                )
                if category != "none":
                    categories[category] = categories.get(category, 0) + 1
            continue
        category = str(row["advisory_category"])
        if category != "none":
            categories[category] = categories.get(category, 0) + 1
    return categories


def count_row_warnings(row):
    warning_records = row.get("warning_records") or []
    if warning_records:
        return len(warning_records)
    return int(str(row.get("advisory_category", "none")) != "none")


def advisory_count(rows):
    return sum(advisory_category_counts(rows).values())


def build_trend_table(current_updates):
    rows = []
    update2 = read_json_if_exists(
        ROOT
        / "runs"
        / "layer1_continuous_16rf"
        / "20260720_scaled_epigraph_phase1_recovery_update2"
        / "update_002_metrics.json"
    )
    update3_rows = read_csv_if_exists(
        ROOT
        / "runs"
        / "layer1_continuous_16rf"
        / "20260720_layer1_updates_003_004_continuation"
        / "update_metrics.csv"
    )
    update3 = update3_rows[0] if update3_rows else {}
    update4 = read_json_if_exists(
        SOURCE_RUN / "soft_fairness_update4_summary.json"
    )
    rows.append(historical_trend_row(2, update2))
    rows.append(historical_trend_row(3, update3))
    rows.append(
        {
            "update": 4,
            "completion_status": (
                "completed"
                if update4.get("primary_classification")
                == "PASS_SOFT_FAIRNESS_UPDATE4"
                else "missing"
            ),
            "fresh_transitions": update4.get("fresh_transition_count"),
            "actor_loss": update4.get("optimizer_summary", {}).get("actor_loss"),
            "critic_loss": update4.get("optimizer_summary", {}).get("critic_loss"),
            "position_trunk_gradient": gradient_from_update4(update4),
            "position_trunk_parameter_delta": update4.get(
                "optimizer_summary", {}
            )
            .get("position_continuity_gate", {})
            .get("position_trunk_parameter_delta_l2"),
            "mean_rollout_reward": mean_or_none(
                [row.get("reward") for row in update4.get("fresh_transition_rewards", [])]
            ),
            "matched_mean_reward": mean_or_none(
                [row.get("top_reward") for row in update4.get("matched_evaluations", [])]
            ),
            "mean_fairness_penalty": mean_or_none(
                [
                    row.get("fairness_penalty")
                    for row in update4.get("fresh_transition_rewards", [])
                    if row.get("fairness_penalty") is not None
                ]
            ),
            "hard_failure_count": 0,
            "solver_retry_fallback_count": 0,
            "advisory_count": len(update4.get("warning_records", [])),
            "wall_clock_seconds": update4.get("runtime", {}).get(
                "total_wall_seconds"
            ),
        }
    )
    rows.extend(
        {
            "update": row["update"],
            "completion_status": row["status"],
            "fresh_transitions": row["fresh_transition_count"],
            "actor_loss": row["actor_loss"],
            "critic_loss": row["critic_loss"],
            "position_trunk_gradient": row[
                "position_trunk_gradient_norm"
            ],
            "position_trunk_parameter_delta": row[
                "position_trunk_parameter_delta_l2"
            ],
            "mean_rollout_reward": row["mean_rollout_reward"],
            "matched_mean_reward": row["matched_mean_reward"],
            "mean_fairness_penalty": row["mean_fairness_penalty"],
            "hard_failure_count": row["hard_failure_count"],
            "solver_retry_fallback_count": row[
                "solver_retry_fallback_count"
            ],
            "advisory_count": row["advisory_count"],
            "wall_clock_seconds": row["runtime"][
                "total_update_cycle_seconds"
            ],
        }
        for row in current_updates
    )
    return rows


def historical_trend_row(update, payload):
    return {
        "update": update,
        "completion_status": "completed" if payload else "missing",
        "fresh_transitions": first_present(
            payload, "fresh_transition_count", "new_environment_transitions"
        ),
        "actor_loss": payload.get("actor_loss") if payload else None,
        "critic_loss": payload.get("critic_loss") if payload else None,
        "position_trunk_gradient": payload.get(
            "position_trunk_gradient_norm"
        )
        if payload
        else None,
        "position_trunk_parameter_delta": payload.get(
            "position_trunk_parameter_delta_l2"
        )
        if payload
        else None,
        "mean_rollout_reward": first_present(
            payload, "reward_mean", "mean_rollout_reward"
        ),
        "matched_mean_reward": payload.get("matched_mean_reward")
        if payload
        else None,
        "mean_fairness_penalty": None,
        "hard_failure_count": 0 if payload else None,
        "solver_retry_fallback_count": None,
        "advisory_count": None,
        "wall_clock_seconds": None,
    }


def gradient_from_update4(summary):
    for row in summary.get("optimizer_summary", {}).get("gradient_rows", []):
        if row.get("layer") == "position_trunk_all":
            return row.get("gradient_norm")
    return None


def first_present(payload, *keys):
    if not payload:
        return None
    for key in keys:
        if payload.get(key) is not None:
            return payload[key]
    return None


def mean_or_none(values):
    finite = [float(value) for value in values if value is not None and np.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def load_historical_transition_hashes():
    paths = (
        ROOT
        / "runs"
        / "layer1_continuous_16rf"
        / "20260720_scaled_epigraph_phase1_recovery_update2"
        / "rollout_transitions_update_002.csv",
        ROOT
        / "runs"
        / "layer1_continuous_16rf"
        / "20260720_layer1_updates_003_004_continuation"
        / "rollout_transitions_update_003.csv",
        SOURCE_RUN / "rollout_transitions_update_004.csv",
    )
    hashes = set()
    for path in paths:
        for row in read_csv_if_exists(path):
            if row.get("transition_hash"):
                hashes.add(str(row["transition_hash"]))
    return hashes


def read_csv_if_exists(path):
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json_if_exists(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def persist_matched_stage(run_dir, stage, rows):
    write_csv(run_dir / f"matched_{stage}.csv", rows)
    atomic_write_json(run_dir / f"matched_{stage}.json", rows)


def persist_incremental_artifacts(
    run_dir,
    updates,
    transitions,
    fairness,
    advisories,
    phases,
    gradients,
    parameters,
    matched,
    checkpoints,
    actions,
    runtimes,
):
    atomic_write_json(run_dir / "update_metrics.json", updates)
    write_csv(run_dir / "update_metrics.csv", updates)
    for index in UPDATES:
        selected = [row for row in transitions if int(row["update"]) == index]
        if selected:
            write_csv(
                run_dir / f"rollout_transitions_update_{index:03d}.csv",
                selected,
            )
    write_csv(run_dir / "fairness_diagnostics.csv", fairness)
    atomic_write_json(run_dir / "fairness_diagnostics.json", fairness)
    write_csv(run_dir / "solver_advisory_audit.csv", advisories)
    atomic_write_json(run_dir / "solver_advisory_audit.json", advisories)
    write_csv(run_dir / "phase1_solver_usage.csv", phases)
    write_csv(run_dir / "gradient_summary.csv", gradients)
    write_csv(run_dir / "parameter_delta_summary.csv", parameters)
    write_csv(run_dir / "matched_evaluations.csv", matched)
    atomic_write_json(run_dir / "checkpoint_reload_audits.json", checkpoints)
    write_csv(run_dir / "policy_action_diagnostics.csv", actions)
    atomic_write_json(run_dir / "runtime_breakdown.json", runtimes)


def render_report(summary):
    lines = [
        "# Layer-1 Soft-Fairness Updates 005-006",
        "",
        f"Primary classification: `{summary['primary_classification']}`.",
        "",
        summary["stop_reason"],
        "",
        "This is a bounded continuation smoke. It does not establish "
        "convergence or policy improvement.",
        "",
        "## Updates",
        "",
    ]
    for row in summary.get("updates", []):
        lines.append(
            f"- Update {row['update']}: four transitions, actor/critic losses "
            f"`{row['actor_loss']}` / `{row['critic_loss']}`, position-trunk "
            f"gradient `{row['position_trunk_gradient_norm']}`, delta "
            f"`{row['position_trunk_parameter_delta_l2']}`."
        )
    fairness = summary.get("fairness_audit", {})
    advisory = summary.get("advisory_audit", {})
    lines.extend(
        [
            "",
            "## Fairness And Advisories",
            "",
            f"- Fairness miss fraction: `{fairness.get('nonzero_deficit_fraction')}`.",
            f"- Fairness-only solver calls: "
            f"`{fairness.get('solver_calls_attributable_solely_to_fairness')}`.",
            f"- Advisory categories: `{advisory.get('categories')}`.",
            f"- Invalid numerical warnings: "
            f"`{advisory.get('invalid_numerical_warning_count')}`.",
            "",
            "Update 7 was not attempted.",
            "",
        ]
    )
    return "\n".join(lines)


def json_default(value):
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


if __name__ == "__main__":
    main()
