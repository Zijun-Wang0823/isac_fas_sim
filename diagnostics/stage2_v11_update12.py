from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np

from diagnostics import layer1_updates_003_004_continuation as collector
from diagnostics import soft_fairness_updates_005_006 as shared
from diagnostics import identity_stage2_minipilot_008_010 as engine
from diagnostics.identity_stage2_update5 import (
    checkpoint_fingerprint,
    fingerprints_match,
    scheduler_calibration_hash,
)
from diagnostics.identity_stage2_update6 import (
    exact_policy_and_critic_diagnostics,
    grouped_parameter_deltas,
    learner_observation_snapshot,
    optimizer_state_hashes,
    rollout_observations,
)
from diagnostics.identity_stage2_update7 import critic_calibration_audit
from diagnostics.layer1_five_update_smoke import (
    EPISODE_STEPS,
    PLACEMENT_MODES,
    ROLLOUT_STEPS,
    TRAIN_OFFSETS,
    VALIDATION_OFFSETS,
    canonical_trainer_state,
    capture_learner_state,
    capture_parameter_arrays,
    capture_training_hashes,
    transition_provenance,
    value_hash,
)
from diagnostics.layer1_updates_003_004_continuation import (
    EXECUTED_DURATION,
    atomic_write_json,
    atomic_write_pickle,
    comprehensive_gradient_rows,
    enriched_parameter_rows,
    position_continuity_gate,
    position_trunk_parameter_delta,
    relative_path,
    write_csv,
)
from diagnostics.soft_fairness_update4 import (
    fairness_rows_from_records,
    transition_fairness_summary,
)
from diagnostics.stage2_v11_actual_hbf_authority import DEFAULT_RUN_DIR
from diagnostics.stage2_v11_migration import (
    MIGRATION_DIR,
    TARGET_HBF_HASH,
    TARGET_HBF_SCHEMA,
    _load_target,
)
from solvers.hbf_communication_preservation import (
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    scaled_identity_v11_hbf_config,
)
from solvers.stage2_scaled_identity import (
    V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
    V11_STAGE2_NUMERICAL_CONTRACT_HASH,
)
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    build_state_combinations,
    save_continuous_checkpoint,
    semantic_value_sha256,
)


ROOT = Path(__file__).resolve().parents[1]
UPDATE = 12
GLOBAL_STEPS = (44, 45, 46, 47)
CHECKPOINT_DIR = DEFAULT_RUN_DIR / "update_012" / "checkpoint_012"
RESULT_PATH = DEFAULT_RUN_DIR / "update_012" / "accepted_update_result.json"
TRANSITION_CONTEXT_SCHEMA = "stage2_v11_update12_transition_context_v1"
RESULT_SCHEMA = "stage2_v11_update12_result_v1"
CHECKPOINT_PROVENANCE_SCHEMA = "stage2_v11_update12_checkpoint_provenance_v1"
CHECKPOINT_EXPECTED_SCHEMA = "stage2_v11_checkpoint012_expected_identity_v1"
CHECKPOINT_RELOAD_SCHEMA = "stage2_v11_checkpoint012_reload_v1"
ROLLOUT_SOURCE = "fresh_v11_update12_rollout"
AUTHORITY_CHECK_NAME = "v11_actual_hbf_authority"
AUTHORITY_GATE_KEY = "v11_actual_hbf_authority_gate"
SOURCE_CHECKPOINT_CHECK_NAME = "source_checkpoint_migrated_011_v11"
ALL_AUTHORITY_GATES_CHECK_NAME = "all_v11_authority_gates_pass"
INITIAL_FAILURE_CLASSIFICATION = "FAIL_UPDATE12_V11_FINAL_EFFECT"
ON_POLICY_FAILURE_CLASSIFICATION = "FAIL_UPDATE12_V11_ON_POLICY_INTEGRITY"
PERSISTENCE_FAILURE_CLASSIFICATION = "FAIL_UPDATE12_V11_PERSISTENCE"
PROVENANCE_FAILURE_CLASSIFICATION = "FAIL_V11_PROVENANCE"
PASS_CLASSIFICATION = "PASS_UPDATE12_V11"
RELOAD_MODULE = "diagnostics.stage2_v11_update12"
ROOT_SOURCE_COMMIT = "1475e198e07065d1c9db6ca804c078a58796a2a9"
CHECKPOINT_RELOAD_FAILURE_CLASSIFICATION = "FAIL_CHECKPOINT012_RELOAD"
ADDITIONAL_CHECKPOINT_PROVENANCE: dict[str, Any] = {}


def _configure_v11() -> None:
    mode = scaled_identity_v11_hbf_config()
    shared.HBF_MODE = mode
    collector.HBF_MODE = mode


def _historical_transition_hashes() -> tuple[set[str], list[str]]:
    hashes: set[str] = set()
    sources: list[str] = []
    root = ROOT / "runs" / "layer1_continuous_16rf"
    for path in sorted(root.glob("**/rollout_transitions_update_*.csv")):
        sources.append(str(path.resolve()))
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                item = str(row.get("transition_hash", "")).strip()
                if item:
                    hashes.add(item)
    return hashes, sources


def _all_finite(values: Any) -> bool:
    try:
        return bool(np.all(np.isfinite(np.asarray(values, dtype=float))))
    except (TypeError, ValueError):
        return False


def _v11_transition_gate(
    exported: dict[str, Any], env: Any
) -> dict[str, Any]:
    intervals = list(exported.get("hbf_interval_audit", []))
    continuation = env.get_continuation_state()
    fields = continuation["fields"]
    queues = np.asarray(fields["queue_lengths"], dtype=float)
    drops = np.asarray(fields["last_dropped_bits"], dtype=float)
    expected_mapping = "actual_hbf_authoritative_psd_projection_v1"
    checks = {
        "exactly_two_intervals": len(intervals) == EXECUTED_DURATION,
        "schema_exact": bool(intervals) and all(
            row.get("stage2_numerical_schema")
            == V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA
            for row in intervals
        ),
        "contract_hash_exact": bool(intervals) and all(
            row.get("stage2_numerical_contract_hash")
            == V11_STAGE2_NUMERICAL_CONTRACT_HASH
            for row in intervals
        ),
        "mapping_exact": bool(intervals) and all(
            row.get("covariance_realization_mapping") == expected_mapping
            for row in intervals
        ),
        "one_solve_only": bool(intervals) and all(
            int(row.get("stage2_solver_invocations", -1)) == 1
            and int(row.get("stage2_candidate_attempt_count", -1)) == 1
            for row in intervals
        ),
        "one_clarabel_candidate_completed": bool(intervals) and all(
            row.get("solver_status") == "ok"
            and len(row.get("stage2_candidate_attempts", [])) == 1
            and str(
                row["stage2_candidate_attempts"][0].get("solver", "")
            ).upper()
            == "CLARABEL"
            and str(
                row["stage2_candidate_attempts"][0].get(
                    "solver_status", ""
                )
            ).lower()
            in {"optimal", "optimal_inaccurate", "solved", "almostsolved"}
            for row in intervals
        ),
        "no_retry_fallback_or_scs": bool(intervals) and all(
            int(row.get("stage2_retry_count", -1)) == 0
            and int(row.get("stage2_fallback_count", -1)) == 0
            and row.get("stage2_fallback_used") is False
            and int(row.get("stage2_scs_call_count", -1)) == 0
            for row in intervals
        ),
        "realized_covariances_valid": bool(intervals) and all(
            row.get("all_realized_covariances_finite") is True
            and row.get("all_realized_covariances_hermitian") is True
            and row.get("all_realized_covariances_psd") is True
            for row in intervals
        ),
        "factorization_and_reconstruction_valid": bool(intervals) and all(
            row.get("factorization_valid") is True
            and row.get("covariance_reconstruction_valid") is True
            for row in intervals
        ),
        "actual_hbf_power_valid": bool(intervals) and all(
            row.get("physical_power_budget_valid") is True
            and row.get("post_factorization_power_valid") is True
            for row in intervals
        ),
        "actual_hbf_gamma_and_rate_one": bool(intervals) and all(
            np.isclose(
                float(row.get("factorized_hbf_gamma_fraction", np.nan)), 1.0
            )
            and np.isclose(
                float(row.get("active_user_rate_target_fraction", np.nan)), 1.0
            )
            for row in intervals
        ),
        "actual_hbf_domains_and_q_valid": bool(intervals) and all(
            row.get("actual_rate_domain_valid") is True
            and row.get("actual_hbf_q_metrics_finite") is True
            and _all_finite(row.get("actual_user_rates_bps"))
            for row in intervals
        ),
        "actual_hbf_sensing_and_authority_valid": bool(intervals) and all(
            row.get("actual_hbf_sensing_quality_valid") is True
            and row.get("actual_hbf_authoritative_acceptance_valid") is True
            and row.get("v11_solver_contract_valid") is True
            and row.get("hbf_reward_authority_confirmed") is True
            for row in intervals
        ),
        "invalid_log2_zero": int(
            exported.get("invalid_log2_warning_count", -1)
        ) == 0,
        "reward_finite": np.isfinite(float(exported.get("reward", np.nan))),
        "queue_finite_and_bounded": bool(
            np.all(np.isfinite(queues))
            and np.all(queues >= 0.0)
            and np.all(queues <= float(env.config.queue_max_bits))
        ),
        "dropped_bits_zero": bool(np.all(drops == 0.0)),
        "switching_finite": bool(
            np.isfinite(float(fields["last_tau_sw"]))
            and np.isfinite(float(fields["last_e_sw"]))
        ),
    }
    return {
        "schema_version": "stage2_v11_transition_authority_gate_v1",
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def _pre_context(
    *,
    paths: Any,
    policy: Any,
    critic: Any,
    env: Any,
    policy_rng: np.random.Generator,
    transition_index: int,
    global_step: int,
) -> dict[str, Any]:
    state = copy.deepcopy(env.get_continuation_state())
    return {
        "schema_version": TRANSITION_CONTEXT_SCHEMA,
        "update": UPDATE,
        "transition_index": transition_index,
        "transition_offset": transition_index,
        "global_step": global_step,
        "source_checkpoint": str(MIGRATION_DIR.resolve()),
        "source_checkpoint_hashes": engine.checkpoint_file_hashes(paths),
        "source_policy_hash": policy.checksum(),
        "source_critic_hash": critic.checksum(),
        "pre_action_continuation_state": state,
        "pre_state_hash": value_hash(state),
        "policy_rng_state": copy.deepcopy(policy_rng.bit_generator.state),
        "numpy_rng_state": copy.deepcopy(np.random.get_state()),
        "python_rng_state": copy.deepcopy(random.getstate()),
        "old_v8_transition_consumed": False,
        "diagnostic_bundle_consumed": False,
    }


def _reload_checkpoint(checkpoint: Path, output: Path) -> dict[str, Any]:
    (
        _config,
        _encoder,
        _contract,
        paths,
        policy,
        critic,
        env,
        _policy_rng,
        rollout,
        metadata,
        state,
    ) = _load_target(checkpoint)
    runtime = env._hbf_runtime_metadata()
    provenance = metadata.get("checkpoint_provenance", {})
    target_consumed = int(GLOBAL_STEPS[-1]) + 1
    completed_global_step = int(GLOBAL_STEPS[-1])
    checks = {
        f"actor_counter_{UPDATE}": policy.optimizer_step == UPDATE,
        f"critic_counter_{UPDATE}": critic.optimizer_step == UPDATE,
        "rollout_empty": len(rollout) == 0,
        f"rollout_consumed_{target_consumed}": (
            rollout.total_consumed == target_consumed
        ),
        f"next_global_step_{target_consumed}": (
            int(metadata.get("next_global_step", -1)) == target_consumed
        ),
        f"completed_global_step_{completed_global_step}": int(
            metadata.get("completed_global_step", -1)
        )
        == completed_global_step,
        "v11_hbf_identity": (
            runtime["effective_hbf_algorithm_hash"] == TARGET_HBF_HASH
            and runtime["hbf_algorithm_hash_schema"] == TARGET_HBF_SCHEMA
        ),
        "v11_numerical_identity": (
            runtime["stage2_numerical_schema"]
            == V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA
            and runtime["stage2_numerical_contract_hash"]
            == V11_STAGE2_NUMERICAL_CONTRACT_HASH
        ),
        "four_fresh_transition_hashes": len(
            provenance.get("transition_hashes", [])
        ) == ROLLOUT_STEPS,
        "no_retired_references": (
            provenance.get("old_v8_transition_consumed") is False
            and provenance.get("diagnostic_bundle_consumed") is False
        ),
        "additional_checkpoint_provenance": all(
            provenance.get(key) == value
            for key, value in ADDITIONAL_CHECKPOINT_PROVENANCE.items()
        ),
        "environment_reload_exact": semantic_value_sha256(
            state["environment_snapshot"]
        ) == semantic_value_sha256(env.get_full_snapshot()),
    }
    payload = {
        "schema_version": CHECKPOINT_RELOAD_SCHEMA,
        "checkpoint": str(checkpoint.resolve()),
        "file_hashes": engine.checkpoint_file_hashes(paths),
        "actor_parameter_hash": policy.checksum(),
        "critic_parameter_hash": critic.checksum(),
        "runtime": runtime,
        "checkpoint_provenance": provenance,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    atomic_write_json(output, payload)
    return payload


def run_update(run_dir: Path = DEFAULT_RUN_DIR) -> dict[str, Any]:
    _configure_v11()
    update_dir = run_dir / f"update_{UPDATE:03d}"
    package_dir = update_dir / "transition_packages"
    checkpoint_dir = update_dir / f"checkpoint_{UPDATE:03d}"
    if checkpoint_dir.exists():
        raise FileExistsError(f"refusing to overwrite {checkpoint_dir}")
    update_dir.mkdir(parents=True, exist_ok=True)
    package_dir.mkdir(parents=True, exist_ok=True)
    source_before = checkpoint_fingerprint(MIGRATION_DIR)
    started = time.perf_counter()
    result: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA,
        "classification": INITIAL_FAILURE_CLASSIFICATION,
        "optimizer_attempted": False,
        "checkpoint_saved": False,
        "partial_unconsumed_batch_exists": False,
        "all_checks_pass": False,
    }
    try:
        (
            config,
            encoder,
            contract,
            paths,
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            _state,
        ) = _load_target(MIGRATION_DIR)
        if not (
            policy.optimizer_step == critic.optimizer_step == UPDATE - 1
            and len(rollout) == 0
            and rollout.total_consumed == int(GLOBAL_STEPS[0])
            and int(metadata["next_global_step"]) == int(GLOBAL_STEPS[0])
        ):
            raise RuntimeError(
                f"checkpoint-{UPDATE - 1:03d} continuation mismatch"
            )
        source_policy_hash = policy.checksum()
        source_critic_hash = critic.checksum()
        expected_provenance = transition_provenance(config, env)
        historical_hashes, historical_sources = _historical_transition_hashes()
        transition_rows: list[dict[str, Any]] = []
        transition_hashes: list[str] = []
        fairness_rows: list[dict[str, Any]] = []
        advisory_rows: list[dict[str, Any]] = []
        failure_manifest: dict[str, Any] = {"failures": []}
        global_step = int(metadata["next_global_step"])
        episode_index = int(metadata["next_episode_index"])
        episode_step = int(metadata["next_slow_step_index"])

        for transition_index in range(ROLLOUT_STEPS):
            pre = _pre_context(
                paths=paths,
                policy=policy,
                critic=critic,
                env=env,
                policy_rng=policy_rng,
                transition_index=transition_index,
                global_step=global_step,
            )
            try:
                transition, exported, phase_rows, action_row = (
                    collector.collect_forced_duration_transition_atomic(
                        env,
                        encoder,
                        policy,
                        critic,
                        policy_rng,
                        rollout,
                        expected_provenance,
                        run_dir=update_dir,
                        failure_manifest=failure_manifest,
                        update_index=UPDATE,
                        transition_offset=transition_index,
                        episode_index=episode_index,
                        episode_step=episode_step,
                        global_step=global_step,
                    )
                )
                captured = list(exported.pop("warning_records", []))
                solver_records = list(
                    exported.pop("solver_advisory_records", [])
                )
                fairness = fairness_rows_from_records(
                    env.last_fast_records,
                    source=ROLLOUT_SOURCE,
                    transition_index=transition_index,
                    global_step=global_step,
                )
                exported.update(
                    transition_fairness_summary(
                        fairness,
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
                advisories = shared.build_solver_advisory_rows(
                    env.last_fast_records,
                    captured,
                    update=UPDATE,
                    transition=transition_index,
                    source=ROLLOUT_SOURCE,
                    global_step=global_step,
                    solver_advisory_records=solver_records,
                )
                hard_gate = shared.validate_collected_transition(
                    exported, fairness, advisories
                )
                v11_gate = _v11_transition_gate(exported, env)
                combined_checks = {
                    "legacy_hard_gate": hard_gate["all_checks_pass"],
                    AUTHORITY_CHECK_NAME: v11_gate["all_checks_pass"],
                }
                combined = {
                    "checks": combined_checks,
                    "all_checks_pass": all(combined_checks.values()),
                }
                exported.update(
                    {
                        "source_checkpoint": str(MIGRATION_DIR.resolve()),
                        "source_policy_hash": source_policy_hash,
                        "source_critic_hash": source_critic_hash,
                        "checkpoint_policy_version": UPDATE - 1,
                        "transition_index": transition_index,
                        "pre_state_hash": pre["pre_state_hash"],
                        "next_state_hash": value_hash(
                            env.get_continuation_state()
                        ),
                        "hard_gate_checks": combined,
                        AUTHORITY_GATE_KEY: v11_gate,
                        "old_v8_transition_consumed": False,
                        "diagnostic_bundle_consumed": False,
                        "phase_rows": phase_rows,
                        "action_row": action_row,
                    }
                )
                package = shared.build_success_transition_package(
                    pre, transition, exported, env, fairness, advisories
                )
                package_path = package_dir / (
                    f"update_{UPDATE:03d}_transition_{transition_index:03d}.pkl"
                )
                atomic_write_pickle(package_path, package)
                atomic_write_json(
                    package_path.with_suffix(".json"),
                    shared.compact_transition_package(package, package_path),
                )
                exported["transition_package"] = relative_path(package_path)
                if not combined["all_checks_pass"]:
                    raise RuntimeError(
                        f"transition {transition_index} failed v11 authority"
                    )
            except Exception:
                result["partial_unconsumed_batch_exists"] = bool(
                    transition_rows or len(rollout)
                )
                atomic_write_json(
                    package_dir
                    / (
                        f"update_{UPDATE:03d}_transition_"
                        f"{transition_index:03d}_failure_context.json"
                    ),
                    {
                        "pre_context": pre,
                        "failure_manifest": failure_manifest,
                        "traceback": traceback.format_exc(),
                        "failed_action_discarded": False,
                        "replacement_collected": False,
                        "incomplete_batch_consumed": False,
                    },
                )
                raise

            transition_rows.append(exported)
            transition_hashes.append(str(exported["transition_hash"]))
            fairness_rows.extend(fairness)
            advisory_rows.extend(advisories)
            atomic_write_json(
                update_dir / f"rollout_transitions_update_{UPDATE:03d}.json",
                transition_rows,
            )
            write_csv(
                update_dir / f"rollout_transitions_update_{UPDATE:03d}.csv",
                transition_rows,
            )
            global_step += 1
            episode_step += 1
            if bool(transition["truncated"]):
                episode_index += 1
                episode_step = 0

        integrity = shared.validate_on_policy_batch(
            UPDATE,
            transition_hashes,
            historical_hashes,
            {},
            source_policy_hash,
            source_critic_hash,
            transition_rows,
            policy,
            critic,
            rollout,
        )
        integrity["checks"].update(
            {
                (
                    f"global_steps_{GLOBAL_STEPS[0]}_through_"
                    f"{GLOBAL_STEPS[-1]}"
                ): [
                    int(row["global_step"]) for row in transition_rows
                ] == list(GLOBAL_STEPS),
                SOURCE_CHECKPOINT_CHECK_NAME: all(
                    row["source_checkpoint"] == str(MIGRATION_DIR.resolve())
                    for row in transition_rows
                ),
                ALL_AUTHORITY_GATES_CHECK_NAME: all(
                    row[AUTHORITY_GATE_KEY]["all_checks_pass"]
                    for row in transition_rows
                ),
                "no_old_v8_or_diagnostic_consumption": all(
                    row["old_v8_transition_consumed"] is False
                    and row["diagnostic_bundle_consumed"] is False
                    for row in transition_rows
                ),
                "rollout_unconsumed_before_transaction": (
                    len(rollout) == ROLLOUT_STEPS
                    and rollout.total_consumed == int(GLOBAL_STEPS[0])
                ),
            }
        )
        integrity["all_checks_pass"] = all(integrity["checks"].values())
        integrity["historical_transition_hash_count"] = len(historical_hashes)
        integrity["historical_transition_hash_sources"] = historical_sources
        atomic_write_json(update_dir / "on_policy_integrity_gate.json", integrity)
        if not integrity["all_checks_pass"]:
            result["classification"] = ON_POLICY_FAILURE_CLASSIFICATION
            result["partial_unconsumed_batch_exists"] = True
            raise RuntimeError(
                f"Update-{UPDATE} on-policy integrity gate failed"
            )

        observations = rollout_observations(rollout.transitions, config)
        learner_before = learner_observation_snapshot(policy, critic, observations)
        before_arrays = capture_parameter_arrays(policy, critic)
        before_state = capture_learner_state(policy, critic, config, rollout)
        before_optimizer = optimizer_state_hashes(policy, critic)
        result["optimizer_attempted"] = True
        update_result = shared.update_critic_then_actor(
            policy, critic, rollout, contract
        )
        after_arrays = capture_parameter_arrays(policy, critic)
        after_state = capture_learner_state(policy, critic, config, rollout)
        after_optimizer = optimizer_state_hashes(policy, critic)
        learner_after = learner_observation_snapshot(policy, critic, observations)
        policy_diagnostics = exact_policy_and_critic_diagnostics(
            learner_before, learner_after
        )
        grouped = grouped_parameter_deltas(before_arrays, after_arrays)
        groups = {row["group"]: row for row in grouped}
        gradients = comprehensive_gradient_rows(UPDATE, update_result)
        parameters = enriched_parameter_rows(
            UPDATE, before_arrays, after_arrays, update_result
        )
        position_delta = position_trunk_parameter_delta(parameters)
        position_gate = position_continuity_gate(
            update_result, position_delta, gradients
        )
        base_optimizer_gate = shared.optimizer_gate(
            UPDATE,
            before_state,
            after_state,
            update_result,
            position_gate,
        )
        calibration = critic_calibration_audit(
            [row["critic_value"] for row in learner_before],
            update_result.returns,
            [row["critic_value"] for row in learner_after],
        )
        transaction_checks = {
            "base_optimizer_gate": base_optimizer_gate["all_checks_pass"],
            "actor_relative_delta": groups["full_actor"][
                "relative_parameter_delta_l2"
            ] <= 0.005,
            "critic_relative_delta": groups["full_critic"][
                "relative_parameter_delta_l2"
            ] <= 0.05,
            "position_trunk_relative_delta": groups["position_trunk"][
                "relative_parameter_delta_l2"
            ] <= 0.002,
            "rollout_mean_active_head_kl": policy_diagnostics[
                "mean_combined_active_head_kl_old_to_new"
            ] <= 0.05,
            "critic_post_pre_mse_ratio": calibration["passed"],
            "position_trunk_gradient_nonzero": (
                np.isfinite(update_result.actor.position_trunk_gradient_norm)
                and update_result.actor.position_trunk_gradient_norm > 0.0
            ),
            "position_trunk_delta_nonzero": (
                np.isfinite(position_delta) and position_delta > 0.0
            ),
            "duration_gradient_exact_zero": (
                update_result.actor.duration_head_gradient_norm == 0.0
            ),
            "duration_delta_exact_zero": (
                groups["duration_head"]["absolute_parameter_delta_l2"] == 0.0
                and groups["duration_head"]["relative_parameter_delta_l2"] == 0.0
            ),
            f"counters_{UPDATE}_{UPDATE}": (
                policy.optimizer_step == critic.optimizer_step == UPDATE
            ),
            f"consumed_{GLOBAL_STEPS[-1] + 1}_and_empty": (
                rollout.total_consumed == int(GLOBAL_STEPS[-1]) + 1
                and len(rollout) == 0
            ),
            "all_values_finite": bool(
                after_state["all_finite"]
                and policy_diagnostics["all_finite"]
                and all(row["finite"] for row in grouped)
            ),
        }
        transaction_gate = {
            "checks": transaction_checks,
            "all_checks_pass": all(transaction_checks.values()),
        }
        optimizer = {
            "actor_loss": float(update_result.actor.actor_loss),
            "critic_loss": float(update_result.critic.critic_loss),
            "entropy": float(update_result.actor.entropy),
            "actor_gradient_norm": float(update_result.actor.gradient_norm),
            "critic_gradient_norm": float(update_result.critic.gradient_norm),
            "position_trunk_gradient_norm": float(
                update_result.actor.position_trunk_gradient_norm
            ),
            "duration_head_gradient_norm": float(
                update_result.actor.duration_head_gradient_norm
            ),
            "returns": update_result.returns,
            "advantages": update_result.advantages,
            "normalized_advantages": update_result.normalized_advantages,
            "grouped_parameter_deltas": grouped,
            "policy_diagnostics": policy_diagnostics,
            "critic_calibration": calibration,
            "optimizer_state_hashes_before": before_optimizer,
            "optimizer_state_hashes_after": after_optimizer,
            "transaction_gate": transaction_gate,
        }
        atomic_write_json(update_dir / "optimizer_transaction_audit.json", optimizer)
        write_csv(update_dir / "gradient_metrics.csv", gradients)
        write_csv(update_dir / "parameter_change_metrics.csv", parameters)
        write_csv(update_dir / "grouped_parameter_change_metrics.csv", grouped)
        if not transaction_gate["all_checks_pass"]:
            result["classification"] = PERSISTENCE_FAILURE_CLASSIFICATION
            result["partial_unconsumed_batch_exists"] = True
            raise RuntimeError(
                f"Update-{UPDATE} optimizer transaction gate failed"
            )

        provenance = {
            "schema_version": CHECKPOINT_PROVENANCE_SCHEMA,
            "root_source_commit": ROOT_SOURCE_COMMIT,
            "source_checkpoint": str(MIGRATION_DIR.resolve()),
            "source_checkpoint_file_hashes": engine.checkpoint_file_hashes(paths),
            "migration_lineage": copy.deepcopy(
                metadata.get("hbf_implementation_migration", {})
            ),
            "production_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            "effective_hbf_algorithm_hash": TARGET_HBF_HASH,
            "hbf_algorithm_hash_schema": TARGET_HBF_SCHEMA,
            "stage2_numerical_schema": V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
            "stage2_numerical_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
            "covariance_realization_mapping": "actual_hbf_authoritative_psd_projection_v1",
            "update": UPDATE,
            "new_environment_transitions": ROLLOUT_STEPS,
            "transition_hashes": transition_hashes,
            "batch_hash": semantic_value_sha256(
                {
                    "transitions": transition_hashes,
                    "returns": update_result.returns,
                    "advantages": update_result.advantages,
                }
            ),
            "off_policy_replay": False,
            "old_v8_transition_consumed": False,
            "diagnostic_bundle_consumed": False,
            "actual_hbf_reward_authority": True,
            "duration_head_policy_gradient_masked": True,
            "critic_step_executed_before_actor_step": True,
            "actor_optimizer_steps": 1,
            "critic_optimizer_steps": 1,
            f"update_{UPDATE + 1}_authorized": False,
            **copy.deepcopy(ADDITIONAL_CHECKPOINT_PROVENANCE),
        }
        paths012 = save_continuous_checkpoint(
            checkpoint_dir,
            policy,
            critic,
            config,
            DEFAULT_CONTINUOUS_CONFIG,
            policy_rng,
            env,
            rollout,
            completed_global_step=int(GLOBAL_STEPS[-1]),
            next_global_step=int(GLOBAL_STEPS[-1]) + 1,
            current_episode_index=max(episode_index - int(episode_step == 0), 0),
            next_episode_index=episode_index,
            current_slow_step_index=(
                EPISODE_STEPS - 1 if episode_step == 0 else episode_step - 1
            ),
            next_slow_step_index=episode_step,
            episode_complete=episode_step == 0,
            run_complete=True,
            trajectory_offset=int(metadata.get("trajectory_offset", 0)),
            trajectory_warmup_duration=int(
                metadata.get("trajectory_warmup_duration", 2)
            ),
            initial_placement_mode=str(
                metadata.get("initial_placement_mode", "compact_left")
            ),
            stale_warmup_steps=int(metadata.get("stale_warmup_steps", 0)),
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
                "completed_update_count": UPDATE,
                "execution_duration_overridden_for_smoke": True,
                "duration_head_policy_gradient_masked": True,
                "next_update_authorized": False,
                f"update_{UPDATE + 1}_authorized": False,
            },
            checkpoint_provenance=provenance,
        )
        expected = {
            "schema_version": CHECKPOINT_EXPECTED_SCHEMA,
            "checkpoint": str(checkpoint_dir.resolve()),
            "file_hashes": engine.checkpoint_file_hashes(paths012),
            "training_hashes": capture_training_hashes(policy, critic),
            "policy_rng_hash": value_hash(policy_rng.bit_generator.state),
            "numpy_rng_hash": value_hash(np.random.get_state()),
            "python_rng_hash": value_hash(random.getstate()),
            "environment_snapshot_semantic_hash": semantic_value_sha256(
                env.get_full_snapshot()
            ),
            "scheduler_calibration_hash": scheduler_calibration_hash(
                env.get_continuation_state()["scheduler_state"]
            ),
            "rollout_state_hash": value_hash(rollout.state_dict()),
            "checkpoint_provenance_hash": value_hash(provenance),
            "transition_hashes": transition_hashes,
        }
        atomic_write_json(
            update_dir / f"checkpoint_{UPDATE:03d}_expected_identity.json",
            expected,
        )
        reload_path = update_dir / f"checkpoint_{UPDATE:03d}_reload.json"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                RELOAD_MODULE,
                "--mode",
                "reload",
                "--checkpoint",
                str(checkpoint_dir),
                "--output",
                str(reload_path),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        (update_dir / f"checkpoint_{UPDATE:03d}_reload.stdout.log").write_text(
            completed.stdout, encoding="utf-8"
        )
        (update_dir / f"checkpoint_{UPDATE:03d}_reload.stderr.log").write_text(
            completed.stderr, encoding="utf-8"
        )
        reload = (
            json.loads(reload_path.read_text(encoding="utf-8"))
            if reload_path.is_file()
            else {"all_checks_pass": False}
        )
        if completed.returncode != 0 or not reload["all_checks_pass"]:
            result["classification"] = CHECKPOINT_RELOAD_FAILURE_CLASSIFICATION
            raise RuntimeError(
                f"checkpoint {UPDATE:03d} fresh reload failed"
            )

        result.update(
            {
                "classification": PASS_CLASSIFICATION,
                "checkpoint_saved": True,
                "checkpoint": str(checkpoint_dir.resolve()),
                "checkpoint_file_hashes": engine.checkpoint_file_hashes(paths012),
                "transition_hashes": transition_hashes,
                "transition_rows": transition_rows,
                "on_policy_integrity": integrity,
                "optimizer": optimizer,
                "checkpoint_reload": reload,
                "partial_unconsumed_batch_exists": False,
                "all_checks_pass": True,
            }
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    finally:
        source_after = checkpoint_fingerprint(MIGRATION_DIR)
        result["source_checkpoint_before"] = source_before
        result["source_checkpoint_after"] = source_after
        result["source_checkpoint_unchanged"] = fingerprints_match(
            source_before, source_after
        )
        result["wall_seconds"] = time.perf_counter() - started
        if not result["source_checkpoint_unchanged"]:
            result["classification"] = PROVENANCE_FAILURE_CLASSIFICATION
            result["all_checks_pass"] = False
        atomic_write_json(update_dir / "accepted_update_result.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("run", "reload"), default="run")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "reload":
        if args.checkpoint is None or args.output is None:
            raise ValueError("reload mode requires checkpoint and output")
        payload = _reload_checkpoint(
            args.checkpoint.resolve(), args.output.resolve()
        )
        print(json.dumps({"reload_passed": payload["all_checks_pass"]}))
        if not payload["all_checks_pass"]:
            raise SystemExit(1)
        return
    result = run_update(args.run_dir.resolve())
    print(
        json.dumps(
            {
                "classification": result["classification"],
                "all_checks_pass": result["all_checks_pass"],
            }
        )
    )
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
