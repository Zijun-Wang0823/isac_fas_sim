from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
from typing import Any
import time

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
    ROLLOUT_STEPS,
    SEED,
    TrainerContract,
    capture_learner_state,
    capture_training_hashes,
    seed_everything,
    transition_provenance,
    value_hash,
)
from diagnostics.layer1_updates_002_003_smoke import (
    load_historical_frozen_states,
    reload_latest_checkpoint,
)
from diagnostics.layer1_updates_003_004_continuation import (
    action_diagnostic_row,
    atomic_write_json,
    atomic_write_text,
    compact_source_identity,
    extract_phase1_rows,
    position_continuity_gate,
    position_trunk_parameter_delta,
    relative_path,
    utc_now,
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
    evaluate_fixed_matched_states,
    independently_reload,
    load_historical_transition_hashes,
    optimizer_gate,
    persist_matched_stage,
    validate_collected_transition,
)
from diagnostics.terminal_solver_failure_update5 import (
    FRESH_POLICY_RNG_SEED,
    HISTORICAL_CONTROL_PACKAGES,
    SOURCE_COMMIT,
    SOURCE_IMPLEMENTATION_HASH,
    build_cost_audit,
    build_update_audit,
    checkpoint_terminal_schemas,
    persist_tables,
    render_report,
    validate_terminal_collected_transition,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    OnPolicyRolloutBuffer,
    load_continuous_stage1_config,
)
from train.terminal_solver_failure import (
    NORMAL_HBF_SUCCESS,
    SOLVER_FAILURE_TERMINAL,
    TERMINAL_SOLVER_FAILURE_SCHEMA,
)


DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260723_terminal_solver_failure_update5"
)
POST_MATCHED_BUNDLE = "checkpoint_005_post_update5_closeout.json"
INITIAL_RELOAD_AUDIT_EVENT = {
    "stage": "checkpoint005",
    "classification": "FAIL_NUMERICAL_OR_SAFETY",
    "reason": "RuntimeError: checkpoint 005 independent reload failed",
    "latest_valid_checkpoint": relative_path(SOURCE_CHECKPOINT),
    "recovered_as_audit_location_error": True,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Close out an already-trained terminal-failure Update 5"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--focused-test-result", default="pending")
    parser.add_argument("--legacy-test-result", default="pending")
    parser.add_argument("--contract-test-result", default="pending")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Update-5 run directory is missing: {run_dir}")

    started = time.perf_counter()
    started_utc = utc_now()
    seed_status = seed_everything(SEED)
    config = load_continuous_stage1_config(DEFAULT_CONTINUOUS_CONFIG, seed=SEED)
    encoder = PermutationAwareTopStateEncoder(config)
    contract = TrainerContract()

    prior_summary = read_json(
        run_dir / "terminal_solver_failure_update5_summary.json"
    )
    prior_failure_manifest = read_json(run_dir / "failure_manifest.json")
    training_identity = read_json(run_dir / "source_implementation_hashes.json")
    checkpoint004_audit = read_json(run_dir / "checkpoint_004_audit.json")
    historical_replay = read_json(
        run_dir / "historical_failure_terminalization.json"
    )
    historical_controls = read_json(
        run_dir / "historical_success_controls.json"
    )

    (
        transitions,
        transition_rows,
        fairness_rows,
        fresh_advisories,
        fresh_phases,
        fresh_actions,
        package_audit,
    ) = reconstruct_fresh_rollout(run_dir, contract)
    gradient_rows = read_csv_rows(run_dir / "gradient_norms.csv")
    parameter_rows = read_csv_rows(run_dir / "parameter_deltas.csv")

    (
        source_policy,
        source_critic,
        _,
        _,
        source_rollout,
        source_metadata,
        _,
    ) = independently_reload(
        checkpoint_paths(SOURCE_CHECKPOINT),
        config,
        encoder,
        contract,
    )
    source_state = capture_learner_state(
        source_policy, source_critic, config, source_rollout
    )
    recovered_update, reconstructed_batch_hash = (
        recover_update_diagnostics_without_step(
        source_policy,
        source_critic,
        transitions,
        contract,
        gradient_rows,
        )
    )
    integrity = audit_reconstructed_rollout(
        transitions,
        transition_rows,
        historical_controls,
        source_state,
        source_metadata,
        reconstructed_batch_hash,
        run_dir,
    )
    if not integrity["all_checks_pass"]:
        raise RuntimeError("reconstructed fresh rollout integrity failed")
    batch_hash = integrity["checkpoint_batch_hash"]

    paths005 = checkpoint_paths(run_dir / "checkpoint_005")
    (
        loaded_policy,
        loaded_critic,
        loaded_env,
        _,
        loaded_rollout,
        loaded_metadata,
        loaded_state,
    ) = independently_reload(paths005, config, encoder, contract)
    expected_hashes = capture_training_hashes(loaded_policy, loaded_critic)
    expected_provenance = copy.deepcopy(
        loaded_metadata["checkpoint_provenance"]
    )
    (
        policy,
        critic,
        env,
        _,
        rollout,
        checkpoint_reload_audit,
    ) = reload_latest_checkpoint(
        paths005,
        config,
        encoder,
        contract,
        expected_hashes=expected_hashes,
        expected_checkpoint_provenance=expected_provenance,
    )
    after_state = capture_learner_state(policy, critic, config, rollout)
    metadata_schema, state_schema = checkpoint_terminal_schemas(
        loaded_metadata, loaded_state
    )
    checkpoint_reload_audit.update(
        {
            "actor_counter": policy.optimizer_step,
            "critic_counter": critic.optimizer_step,
            "learner": after_state,
            "reward_schema": resolve_sensing_objective_schema_version(config),
            "M4": env._hbf_runtime_metadata(),
            "terminal_schema_metadata": metadata_schema,
            "terminal_schema_state": state_schema,
            "rollout_size": len(rollout),
            "rollout_total_consumed": rollout.total_consumed,
            "policy_rng_state_present": bool(
                loaded_metadata.get("policy_rng_state")
                and loaded_state.get("policy_rng_state")
            ),
            "environment_snapshot_present": (
                loaded_state.get("environment_snapshot") is not None
            ),
            "implementation_identity_matches_training_run": (
                expected_provenance.get("implementation_identity")
                == compact_source_identity(training_identity)
            ),
            "checkpoint_file_hashes": {
                "actor": file_sha256(paths005.actor),
                "critic": file_sha256(paths005.critic),
                "metadata": file_sha256(paths005.metadata),
                "state": file_sha256(paths005.state),
            },
        }
    )
    checkpoint_reload_audit["all_checks_pass"] = bool(
        checkpoint_reload_audit["reload_verified"]
        and checkpoint_reload_audit["actor_counter"] == 5
        and checkpoint_reload_audit["critic_counter"] == 5
        and checkpoint_reload_audit["learner"]["all_finite"]
        and checkpoint_reload_audit["reward_schema"] == EXPECTED_REWARD_SCHEMA
        and checkpoint_reload_audit["M4"]["effective_hbf_algorithm_hash"]
        == EXPECTED_M4_HASH
        and checkpoint_reload_audit["M4"]["hbf_algorithm_hash_schema"]
        == EXPECTED_M4_SCHEMA
        and checkpoint_reload_audit["terminal_schema_metadata"]
        == TERMINAL_SOLVER_FAILURE_SCHEMA
        and checkpoint_reload_audit["terminal_schema_state"]
        == TERMINAL_SOLVER_FAILURE_SCHEMA
        and checkpoint_reload_audit["rollout_size"] == 0
        and checkpoint_reload_audit["rollout_total_consumed"] == 20
        and checkpoint_reload_audit["policy_rng_state_present"]
        and checkpoint_reload_audit["environment_snapshot_present"]
        and checkpoint_reload_audit[
            "implementation_identity_matches_training_run"
        ]
    )
    atomic_write_json(
        run_dir / "checkpoint_005_reload_audit.json",
        checkpoint_reload_audit,
    )
    if not checkpoint_reload_audit["all_checks_pass"]:
        raise RuntimeError("checkpoint 005 corrected independent reload failed")

    position_delta = position_trunk_parameter_delta(parameter_rows)
    position_gate = position_continuity_gate(
        recovered_update, position_delta, gradient_rows
    )
    optimizer_audit = optimizer_gate(
        5,
        source_state,
        after_state,
        recovered_update,
        position_gate,
    )
    optimizer_audit.update(
        {
            "loss_recovery_used_optimizer_step": False,
            "loss_recovery_method": (
                "checkpoint_004 forward evaluation over immutable saved rollout"
            ),
            "checkpoint_005_parameter_hashes_match_reload": True,
            "terminal_bootstrap_values_zero": all(
                float(recovered_update.bootstrap_values[index]) == 0.0
                for index, row in enumerate(transition_rows)
                if row["outcome_type"] == SOLVER_FAILURE_TERMINAL
            ),
        }
    )
    optimizer_audit["all_checks_pass"] = bool(
        optimizer_audit["all_checks_pass"]
        and optimizer_audit["terminal_bootstrap_values_zero"]
    )
    if not optimizer_audit["all_checks_pass"]:
        raise RuntimeError("recovered Update-5 optimizer audit failed")

    pre_matched = read_json(
        run_dir / "matched_checkpoint_004_pre_update5.json"
    )
    pre_advisories = [
        row
        for row in read_csv_rows(run_dir / "solver_advisory_audit.csv")
        if row.get("source") == "checkpoint_004_pre_update5"
    ]
    pre_phases = [
        row
        for row in read_csv_rows(run_dir / "phase1_solver_usage.csv")
        if row.get("source") == "checkpoint_004_pre_update5"
    ]

    post_bundle_path = run_dir / POST_MATCHED_BUNDLE
    post_started = time.perf_counter()
    if post_bundle_path.exists():
        post_bundle = read_json(post_bundle_path)
        post_reused = True
    else:
        frozen = load_historical_frozen_states()
        post_matched, post_advisories, post_phases, post_actions = (
            evaluate_fixed_matched_states(
                config,
                encoder,
                policy,
                critic,
                frozen,
                transition_provenance(config, env),
                stage_name="checkpoint_005_post_update5",
                update_index=5,
                source_tree_hash=training_identity["source_tree_hash"],
            )
        )
        post_bundle = {
            "matched": post_matched,
            "advisories": post_advisories,
            "phases": post_phases,
            "actions": post_actions,
        }
        atomic_write_json(post_bundle_path, post_bundle)
        post_reused = False
    post_matched = post_bundle["matched"]
    post_advisories = post_bundle["advisories"]
    post_phases = post_bundle["phases"]
    post_actions = post_bundle["actions"]
    if not all(row["evaluation_valid"] for row in post_matched):
        raise RuntimeError("post-update matched evaluation failed")
    persist_matched_stage(
        run_dir, "checkpoint_005_post_update5", post_matched
    )

    matched_rows = [*pre_matched, *post_matched]
    advisory_rows = [
        *pre_advisories,
        *fresh_advisories,
        *post_advisories,
    ]
    phase_rows = [*pre_phases, *fresh_phases, *post_phases]
    action_rows = [*fresh_actions, *post_actions]
    update_audit = build_update_audit(
        recovered_update,
        optimizer_audit,
        integrity,
        transition_rows,
        fairness_rows,
        fresh_advisories,
        fresh_phases,
        pre_matched,
        post_matched,
        gradient_rows,
        parameter_rows,
        batch_hash,
        paths005,
        value_hash(
            np.random.default_rng(FRESH_POLICY_RNG_SEED).bit_generator.state
        ),
    )
    update_audit.update(
        {
            "atomic_transition_package_audit": package_audit,
            "losses_recovered_without_optimizer_step": True,
        }
    )

    fairness_audit = aggregate_fairness_audit(
        fairness_rows,
        transition_rows,
        matched_rows,
        action_rows,
        phase_rows,
    )
    advisory_audit = aggregate_advisory_audit(advisory_rows)
    cost_audit = build_cost_audit(
        transition_rows, advisory_rows, phase_rows
    )
    cost_audit["fresh_rollout_only"] = build_cost_audit(
        transition_rows, fresh_advisories, fresh_phases
    )
    cost_audit["fairness_solver_calls"] = 0
    cost_audit["new_contract_added_solver_calls"] = 0

    prior_runtime = prior_summary.get("runtime", {})
    training_runtime = unwrap_original_training_runtime(prior_runtime)
    prior_closeout_runtime = find_solver_closeout_runtime(prior_runtime)
    runtime = {
        "original_update5_run": training_runtime,
        "original_update5_total_wall_seconds": training_runtime.get(
            "total_wall_seconds"
        ),
        "post_matched_closeout_total_wall_seconds": (
            prior_closeout_runtime.get("closeout_total_wall_seconds")
            if post_reused
            else time.perf_counter() - started
        ),
        "post_matched_evaluation_seconds": (
            prior_closeout_runtime.get("closeout_post_matched_seconds")
            if post_reused
            else time.perf_counter() - post_started
        ),
        "report_refresh_wall_seconds": time.perf_counter() - started,
        "post_matched_bundle_reused": post_reused,
    }
    closeout_identity = collect_source_implementation_hashes(
        ROOT,
        critical_files=(
            *CRITICAL_IMPLEMENTATION_FILES,
            "train/terminal_solver_failure.py",
            "diagnostics/layer1_updates_003_004_continuation.py",
            "diagnostics/terminal_solver_failure_update5.py",
            "diagnostics/terminal_solver_failure_update5_closeout.py",
        ),
    )
    recovered_manifest = {
        "schema_version": "terminal_solver_failure_update5_failures_v1",
        "failures": [],
        "recovered_closeout_events": recovered_closeout_events(
            prior_failure_manifest
        ),
        "recovery": {
            "reason": (
                "checkpoint schema was persisted under checkpoint_provenance; "
                "the initial audit queried an absent top-level trainer_state"
            ),
            "optimizer_steps_executed_during_closeout": 0,
            "solver_calls_executed_during_rollout_reconstruction": 0,
            "post_matched_evaluation_only": True,
        },
    }
    atomic_write_json(run_dir / "failure_manifest.json", recovered_manifest)

    summary = {
        "schema_version": "terminal_solver_failure_update5_run_v1",
        "started_utc": prior_summary.get("started_utc"),
        "closeout_started_utc": started_utc,
        "finished_utc": utc_now(),
        "primary_classification": "PASS_TERMINAL_SOLVER_FAILURE_UPDATE5",
        "stop_reason": (
            "terminal contract, four-action Update 5, checkpoint reload, and "
            "matched safety evaluations passed"
        ),
        "source_commit": SOURCE_COMMIT,
        "source_implementation_hash": SOURCE_IMPLEMENTATION_HASH,
        "training_implementation_identity": compact_source_identity(
            training_identity
        ),
        "closeout_implementation_identity": compact_source_identity(
            closeout_identity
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
        "latest_valid_checkpoint": relative_path(paths005.metadata.parent),
        "actor_counter": policy.optimizer_step,
        "critic_counter": critic.optimizer_step,
        "tests": {
            "focused": args.focused_test_result,
            "legacy": args.legacy_test_result,
            "contract": args.contract_test_result,
        },
        "seed_status": seed_status,
        "historical_replay_used_for_training": False,
        "closeout_optimizer_steps": 0,
        "update_6_attempted": False,
        "update_7_attempted": False,
        "convergence_claimed": False,
        "policy_improvement_claimed": False,
        "failure_manifest": recovered_manifest,
    }
    atomic_write_json(
        run_dir / "terminal_solver_failure_update5_summary.json", summary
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
                "primary_classification": summary["primary_classification"],
                "latest_valid_checkpoint": summary["latest_valid_checkpoint"],
                "actor_counter": summary["actor_counter"],
                "critic_counter": summary["critic_counter"],
                "fresh_update5": update_audit,
                "cost_and_failure_audit": cost_audit,
                "matched_evaluations": [
                    {
                        "stage": row["stage"],
                        "state": row["evaluation_state_id"],
                        "reward": row["top_reward"],
                        "valid": row["evaluation_valid"],
                    }
                    for row in matched_rows
                ],
                "update_6_attempted": False,
            },
            indent=2,
            default=json_default,
        )
    )


def reconstruct_fresh_rollout(run_dir, contract):
    package_paths = sorted((run_dir / "transition_packages").glob("*.pkl"))
    if len(package_paths) != ROLLOUT_STEPS:
        raise RuntimeError("exactly four fresh transition packages are required")
    transitions = []
    rows = []
    fairness_rows = []
    advisory_rows = []
    phase_rows = []
    action_rows = []
    package_checks = []
    for package_path in package_paths:
        package = pickle.loads(package_path.read_bytes())
        transition = copy.deepcopy(package["transition"])
        exported = copy.deepcopy(package["exported_transition"])
        fairness = copy.deepcopy(package["fairness_diagnostics"])
        advisories = copy.deepcopy(package["advisory_audit"])
        offset = int(package["transition_offset"])
        global_step = int(package["global_step"])
        outcome = str(package["outcome_type"])
        records = audit_records_from_package(package)
        phases = extract_phase1_rows(
            records,
            update=5,
            global_step=global_step,
            source=f"fresh_update5_{outcome}",
            invalid_log2_count=int(
                exported.get("invalid_log2_warning_count", 0)
            ),
        )
        if outcome == NORMAL_HBF_SUCCESS:
            gate = validate_collected_transition(
                exported, fairness, advisories
            )
        elif outcome == SOLVER_FAILURE_TERMINAL:
            gate = validate_terminal_collected_transition(
                transition,
                exported,
                fairness,
                advisories,
                gamma_fast=contract.gamma_fast,
            )
        else:
            raise RuntimeError(f"unknown saved transition outcome {outcome!r}")
        exported.update(
            {
                "source_checkpoint": package["source_checkpoint"],
                "source_policy_hash": package["source_policy_hash"],
                "source_critic_hash": package["source_critic_hash"],
                "transition_package": relative_path(package_path),
                "outcome_gate": gate,
                "advisory_count": advisory_count(advisories),
                "advisory_categories": sorted(
                    advisory_category_counts(advisories)
                ),
            }
        )
        projection = {
            key: exported[key]
            for key in (
                "raw_position_residual_norm",
                "physical_target_displacement_l2_m",
                "mean_element_displacement_m",
                "max_element_displacement_m",
                "num_track_clips",
                "num_spacing_adjustments",
                "num_sort_reorders",
                "action_projection_changed",
            )
        }
        action = action_diagnostic_row(
            f"fresh_update5_{outcome}",
            5,
            global_step,
            None,
            exported["stay_probability"],
            exported["stay"],
            projection,
            phases,
        )
        checks = {
            "schema": (
                package["schema_version"]
                == "terminal_solver_failure_transition_replay_v1"
            ),
            "update_is_5": int(package["update"]) == 5,
            "offset_matches_filename_order": offset == len(transitions),
            "global_step_is_contiguous": global_step == 16 + offset,
            "transition_hash_matches": (
                exported["transition_hash"]
                == package["exported_transition"]["transition_hash"]
            ),
            "source_checkpoint_is_004": (
                package["source_checkpoint"] == relative_path(SOURCE_CHECKPOINT)
            ),
            "outcome_gate_passes": gate["all_checks_pass"],
        }
        package_checks.append(
            {
                "path": relative_path(package_path),
                "sha256": file_sha256(package_path),
                "checks": checks,
                "all_checks_pass": all(checks.values()),
            }
        )
        transitions.append(transition)
        rows.append(exported)
        fairness_rows.extend(fairness)
        advisory_rows.extend(advisories)
        phase_rows.extend(phases)
        action_rows.append(action)
    audit = {
        "package_count": len(package_checks),
        "packages": package_checks,
        "all_checks_pass": all(
            row["all_checks_pass"] for row in package_checks
        ),
        "solver_calls_during_reconstruction": 0,
        "optimizer_steps_during_reconstruction": 0,
    }
    if not audit["all_checks_pass"]:
        raise RuntimeError("atomic transition package reconstruction failed")
    return (
        transitions,
        rows,
        fairness_rows,
        advisory_rows,
        phase_rows,
        action_rows,
        audit,
    )


def audit_records_from_package(package):
    records = []
    for audit, provenance in zip(
        package["full_m4_hbf_audits"],
        package["interval_provenance"],
        strict=True,
    ):
        records.append(
            {
                **copy.deepcopy(provenance),
                "realized_gap": SimpleNamespace(
                    hbf_result=SimpleNamespace(
                        audit=copy.deepcopy(audit),
                        status=(
                            "ok"
                            if audit.get(
                                "actual_hbf_reward_authority_confirmed"
                            )
                            is True
                            else "failed"
                        ),
                    )
                ),
            }
        )
    return records


def recover_update_diagnostics_without_step(
    policy, critic, transitions, contract, gradient_rows
):
    rollout = OnPolicyRolloutBuffer(transitions)
    rollout.total_consumed = 16
    batch_hash = value_hash(rollout.state_dict())
    (
        returns,
        advantages,
        normalized,
        bootstrap_values,
        normalization_fallback,
    ) = rollout.duration_aware_gae(contract.gamma_fast, contract.gae_lambda)

    log_probabilities = []
    entropies = []
    for transition in transitions:
        cache = policy._forward_cache(
            transition["features"], transition["fa_embeddings"]
        )
        log_probabilities.append(
            policy._objective_log_probability_from_cache(
                cache,
                np.asarray(
                    transition["raw_position_latent"], dtype=float
                ),
                int(transition["stay_action"]),
                int(transition["duration_index"]),
                contract.beta_position,
                mask_duration_policy_gradient=True,
            )
        )
        entropies.append(
            policy._entropy_from_cache(
                cache,
                int(transition["stay_action"]),
                include_duration=False,
            )
        )
    actor_loss = -float(
        np.mean(normalized * np.asarray(log_probabilities))
        + contract.entropy_coefficient * np.mean(entropies)
    )
    features = np.stack(
        [np.asarray(row["features"], dtype=float) for row in transitions]
    )
    fa_embeddings = np.stack(
        [
            np.asarray(row["fa_embeddings"], dtype=float)
            for row in transitions
        ]
    )
    predictions = critic._forward_cache(features, fa_embeddings)["value"]
    critic_loss = float(0.5 * np.mean((predictions - returns) ** 2))

    gradients = {
        (str(row["network"]), str(row["layer"])): row
        for row in gradient_rows
    }
    actor_all = gradients[("actor", "all")]
    critic_all = gradients[("critic", "all")]
    trunk_layers = {
        layer: float(gradients[("actor", layer)]["gradient_norm"])
        for layer in (
            "position_global_weight",
            "position_global_bias",
            "position_fa_weight",
            "position_fa_bias",
        )
    }
    actor = SimpleNamespace(
        actor_loss=actor_loss,
        entropy=float(np.mean(entropies)),
        gradient_norm=float(actor_all["gradient_norm"]),
        clipped_gradient_norm=float(actor_all["clipped_gradient_norm"]),
        position_head_gradient_norm=float(
            gradients[("actor", "position_head")]["gradient_norm"]
        ),
        position_log_std_gradient_norm=float(
            gradients[("actor", "position_log_std")]["gradient_norm"]
        ),
        stay_head_gradient_norm=float(
            gradients[("actor", "stay_head")]["gradient_norm"]
        ),
        duration_head_gradient_norm=float(
            gradients[("actor", "duration_head")]["gradient_norm"]
        ),
        stay_duration_trunk_gradient_norm=float(
            gradients[("actor", "stay_duration_trunk")]["gradient_norm"]
        ),
        position_trunk_gradient_norm=float(
            gradients[("actor", "position_trunk_all")]["gradient_norm"]
        ),
        position_trunk_gradient_norm_by_layer=trunk_layers,
        gradients_finite=all(
            bool(row["finite"])
            for row in gradient_rows
            if row["network"] == "actor"
        ),
        nonfinite_gradient_count=int(actor_all["nonfinite_count"]),
        clipped_gradient_count=int(bool(actor_all["clipping_status"])),
        duration_head_policy_gradient_masked=True,
    )
    critic_diag = SimpleNamespace(
        critic_loss=critic_loss,
        gradient_norm=float(critic_all["gradient_norm"]),
        clipped_gradient_norm=float(critic_all["clipped_gradient_norm"]),
        gradients_finite=bool(critic_all["finite"]),
        nonfinite_gradient_count=int(critic_all["nonfinite_count"]),
        clipped_gradient_count=int(bool(critic_all["clipping_status"])),
    )
    return (
        SimpleNamespace(
            returns=returns,
            advantages=advantages,
            normalized_advantages=normalized,
            bootstrap_values=bootstrap_values,
            advantage_normalization_fallback=normalization_fallback,
            terminated_count=sum(
                bool(row["terminated"]) for row in transitions
            ),
            truncated_count=sum(
                bool(row["truncated"]) for row in transitions
            ),
            actor=actor,
            critic=critic_diag,
            consumed_transitions=len(transitions),
            gae_seconds=0.0,
        ),
        batch_hash,
    )


def audit_reconstructed_rollout(
    transitions,
    rows,
    historical_controls,
    source_state,
    source_metadata,
    batch_hash,
    run_dir,
):
    paths005 = checkpoint_paths(run_dir / "checkpoint_005")
    metadata005 = read_json(paths005.metadata)
    provenance = metadata005["checkpoint_provenance"]
    hashes = [row["transition_hash"] for row in rows]
    action_hashes = [
        value_hash(row["raw_position_latent"]) for row in transitions
    ]
    historical_hashes = set(load_historical_transition_hashes())
    historical_hashes.update(
        row["transition_hash"] for row in historical_controls
    )
    historical_action_hashes = {
        value_hash(
            pickle.loads(path.read_bytes())["transition"][
                "raw_position_latent"
            ]
        )
        for path in HISTORICAL_CONTROL_PACKAGES
    }
    consumption = provenance["rollout_consumption_metadata"]
    first_package = pickle.loads(
        sorted((run_dir / "transition_packages").glob("*.pkl"))[
            0
        ].read_bytes()
    )
    checks = {
        "exactly_four_transitions": len(rows) == ROLLOUT_STEPS,
        "four_unique_transition_hashes": len(set(hashes)) == ROLLOUT_STEPS,
        "four_unique_action_hashes": len(set(action_hashes)) == ROLLOUT_STEPS,
        "no_historical_transition_reused": not (
            set(hashes) & historical_hashes
        ),
        "no_historical_action_reused": not (
            set(action_hashes) & historical_action_hashes
        ),
        "single_checkpoint004_policy": all(
            row["source_policy_hash"]
            == source_state["actor_parameter_hash"]
            for row in rows
        ),
        "single_checkpoint004_critic": all(
            row["source_critic_hash"]
            == source_state["critic_parameter_hash"]
            for row in rows
        ),
        "source_counters_are_4_4": (
            source_state["actor_optimizer_step"] == 4
            and source_state["critic_optimizer_step"] == 4
        ),
        "source_rollout_was_empty": (
            source_state["rollout_size"] == 0
            and source_state["rollout_total_consumed"] == 16
        ),
        "global_steps_contiguous": [
            int(row["global_step"]) for row in rows
        ]
        == [16, 17, 18, 19],
        "outcomes_explicit": all(
            row["outcome_type"]
            in {NORMAL_HBF_SUCCESS, SOLVER_FAILURE_TERMINAL}
            for row in rows
        ),
        "all_outcome_gates_pass": all(
            row["outcome_gate"]["all_checks_pass"] for row in rows
        ),
        "checkpoint_batch_hash_present": (
            isinstance(provenance.get("batch_hash"), str)
            and len(provenance["batch_hash"]) == 64
        ),
        "transition_hashes_match_checkpoint": (
            hashes == provenance["transition_hashes"]
        ),
        "four_consumed_exactly_once": (
            consumption["new_environment_transitions"] == 4
            and consumption["transitions_consumed"] == 4
            and consumption["rollout_consumed_exactly_once"] is True
        ),
        "exactly_one_actor_and_critic_step": (
            consumption["actor_optimizer_steps"] == 1
            and consumption["critic_optimizer_steps"] == 1
        ),
        "historical_replay_not_training_data": (
            provenance["historical_replay_used_for_training"] is False
        ),
        "fresh_rng_seed_recorded": (
            value_hash(
                np.random.default_rng(
                    FRESH_POLICY_RNG_SEED
                ).bit_generator.state
            )
            == value_hash(first_package["policy_rng_state"])
        ),
        "checkpoint004_next_global_step_is_16": (
            int(source_metadata["next_global_step"]) == 16
        ),
    }
    return {
        "update": 5,
        "transition_hashes": hashes,
        "action_hashes": action_hashes,
        "checkpoint_batch_hash": provenance["batch_hash"],
        "reconstructed_pickle_batch_hash": batch_hash,
        "pickle_batch_hash_cross_reload_comparable": False,
        "pickle_batch_hash_note": (
            "value_hash uses pickle bytes, whose memoization depends on object "
            "aliasing; transition hashes and consumption metadata are the "
            "cross-reload integrity authorities"
        ),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            {key: coerce_csv_value(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def unwrap_original_training_runtime(runtime):
    current = runtime
    while (
        isinstance(current, dict)
        and "total_wall_seconds" not in current
        and isinstance(current.get("original_update5_run"), dict)
    ):
        current = current["original_update5_run"]
    return copy.deepcopy(current)


def find_solver_closeout_runtime(runtime):
    current = runtime
    while isinstance(current, dict):
        if "post_matched_evaluation_seconds" in current:
            return {
                "closeout_total_wall_seconds": current.get(
                    "post_matched_closeout_total_wall_seconds"
                ),
                "closeout_post_matched_seconds": current.get(
                    "post_matched_evaluation_seconds"
                ),
            }
        if (
            current.get("post_matched_bundle_reused") is False
            and "closeout_total_wall_seconds" in current
        ):
            return copy.deepcopy(current)
        current = current.get("original_update5_run")
    return {}


def recovered_closeout_events(manifest):
    events = manifest.get(
        "recovered_closeout_events", manifest.get("failures", [])
    )
    return copy.deepcopy(events or [INITIAL_RELOAD_AUDIT_EVENT])


def coerce_csv_value(value: str | None) -> Any:
    if value is None or value == "":
        return None
    if value == "True":
        return True
    if value == "False":
        return False
    if value in {"None", "null"}:
        return None
    if value[0] in "[{":
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


if __name__ == "__main__":
    main()
