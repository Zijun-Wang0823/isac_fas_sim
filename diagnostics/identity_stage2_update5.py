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
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.implementation_identity import (
    CRITICAL_IMPLEMENTATION_FILES,
    collect_source_implementation_hashes,
)
from core.solver_advisory import solver_advisory_context_snapshot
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
    seed_everything,
    transition_provenance,
    validate_transition_provenance,
    value_hash,
)
from diagnostics.layer1_updates_002_003_smoke import (
    load_historical_frozen_states,
)
from diagnostics.layer1_updates_003_004_continuation import (
    EXECUTED_DURATION,
    accumulate_collection_runtime,
    atomic_write_json,
    atomic_write_pickle,
    atomic_write_text,
    compact_source_identity,
    comprehensive_gradient_rows,
    enriched_parameter_rows,
    extract_phase1_rows,
    position_continuity_gate,
    position_trunk_parameter_delta,
    relative_path,
    utc_now,
    warning_rows,
    write_csv,
    zero_collection_runtime,
)
from diagnostics.soft_fairness_update4 import (
    fairness_rows_from_records,
    transition_fairness_summary,
)
from diagnostics import soft_fairness_updates_005_006 as shared
from diagnostics.stage2_conditioning_forensics import canonical_problem_identity
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from solvers import hbf_full_covariance
from solvers.hbf_communication_preservation import (
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    full_covariance_sensing_first_hbf_config,
)
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    build_state_combinations,
    load_continuous_stage1_config,
    migrate_environment_snapshot_hbf_identity,
    save_continuous_checkpoint,
    semantic_value_sha256,
)
from train.train_continuous_layer1 import canonical_reward_breakdown


SOURCE_COMMIT = "a442558038a9eb7fd2ec156b633da7f6449e9466"
SOURCE_CHECKPOINT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260724_stage2_production_basis_stability"
    / "checkpoint_004_identity_migrated"
)
HISTORICAL_CHECKPOINT_005 = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260723_terminal_solver_failure_update5"
    / "checkpoint_005"
)
MATCHED_STATES = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_layer1_five_update_smoke_01"
    / "matched_evaluation_states.pkl"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260725_identity_stage2_update5"
)
EXPECTED_M4_HASH = (
    "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"
)
EXPECTED_M4_SCHEMA = "mode_specific_v8"
EXPECTED_GAP_SCHEMA = "v2"
EXPECTED_REWARD_SCHEMA = (
    "fixed_reference_absolute_capped_secondary_nonfatal_relative_fairness_"
    "lambda_0p05_actual_hbf_v3"
)
MATCHED_STATE_IDS = (2, 1)
UPDATE_INDEX = 5
PRIMARY_CLASSIFICATIONS = {
    "PASS_IDENTITY_UPDATE5",
    "FAIL_NUMERICAL_OR_SAFETY",
    "FAIL_ON_POLICY_INTEGRITY",
    "FAIL_CHECKPOINT_PROVENANCE",
    "FAIL_IDENTITY_CONTRACT",
    "FAIL_GIT_PREFLIGHT",
}
CALIBRATION_FIELDS = (
    "hbf_realizability_factor",
    "hbf_calibration_sample_counts",
    "safe_factor_prior",
    "safe_residual_samples",
    "safe_residual_sample_counts",
    "safe_residual_total_counts",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one identity-v8 Layer-1 Update 5 smoke"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    return parser.parse_args()


def validate_source_checkpoint_path(path: Path) -> None:
    if path.resolve() != SOURCE_CHECKPOINT.resolve():
        raise ValueError("source checkpoint is not the explicit migrated checkpoint 004")
    if not path.name.startswith("checkpoint_004"):
        raise ValueError("source checkpoint directory is not checkpoint 004")
    if path.resolve() == HISTORICAL_CHECKPOINT_005.resolve():
        raise ValueError("historical checkpoint 005 cannot be a source checkpoint")


def validate_checkpoint_destination(path: Path) -> None:
    if path.resolve() == HISTORICAL_CHECKPOINT_005.resolve():
        raise ValueError("new checkpoint destination collides with historical checkpoint")
    if path.resolve() == SOURCE_CHECKPOINT.resolve():
        raise ValueError("new checkpoint destination collides with source checkpoint")
    if path.name != "checkpoint_005":
        raise ValueError("new checkpoint destination must be checkpoint_005")


def checkpoint_fingerprint(directory: Path) -> dict[str, Any]:
    resolved = directory.resolve()
    files = sorted(path for path in resolved.iterdir() if path.is_file())
    return {
        "directory": str(resolved),
        "preexisting": resolved.is_dir(),
        "eligible_for_automatic_selection": False,
        "source_learner": False,
        "output_directory": False,
        "files": {
            path.name: {
                "absolute_path": str(path.resolve()),
                "size_bytes": int(path.stat().st_size),
                "sha256": file_sha256(path),
                "mtime_ns": int(path.stat().st_mtime_ns),
                "mtime_utc": datetime.fromtimestamp(
                    path.stat().st_mtime, tz=timezone.utc
                ).isoformat(),
            }
            for path in files
        },
    }


def fingerprints_match(before: dict[str, Any], after: dict[str, Any]) -> bool:
    return before == after


def scheduler_calibration_hash(scheduler_state: dict[str, Any]) -> str:
    return value_hash(
        {key: scheduler_state.get(key) for key in CALIBRATION_FIELDS}
    )


class Stage2CanonicalRecorder:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._original = hbf_full_covariance.solve_problem_with_advisory_capture

    def install(self) -> None:
        original = self._original
        records = self.records

        def instrumented(
            problem: Any,
            *,
            solver: str,
            warm_start: bool,
            phase: str,
            attempt_identifier: str,
            solve_kwargs: dict[str, Any],
        ) -> Any:
            if phase == "stage2":
                context = solver_advisory_context_snapshot()
                records.append(
                    {
                        **context,
                        **canonical_problem_identity(problem, solver=solver),
                        "phase": phase,
                        "attempt_identifier": attempt_identifier,
                        "warm_start": bool(warm_start),
                        "solver_options_hash": value_hash(solve_kwargs),
                        "recorded_before_solve": True,
                    }
                )
            return original(
                problem,
                solver=solver,
                warm_start=warm_start,
                phase=phase,
                attempt_identifier=attempt_identifier,
                solve_kwargs=solve_kwargs,
            )

        hbf_full_covariance.solve_problem_with_advisory_capture = instrumented

    def restore(self) -> None:
        hbf_full_covariance.solve_problem_with_advisory_capture = self._original

    def since(self, marker: int) -> list[dict[str, Any]]:
        return copy.deepcopy(self.records[marker:])


def audit_source_checkpoint(
    paths,
    policy,
    critic,
    env,
    policy_rng,
    rollout,
    metadata,
    state,
    implementation_identity,
) -> dict[str, Any]:
    validate_source_checkpoint_path(paths.metadata.parent)
    learner = capture_learner_state(policy, critic, env.config, rollout)
    runtime = env._hbf_runtime_metadata()
    migration = metadata.get("hbf_implementation_migration", {})
    snapshot = state.get("environment_snapshot")
    scheduler_saved = (
        {} if not isinstance(snapshot, dict) else snapshot.get("scheduler_state", {})
    )
    scheduler_loaded = env.get_continuation_state().get("scheduler_state", {})
    file_hashes = {
        "actor": file_sha256(paths.actor),
        "critic": file_sha256(paths.critic),
        "metadata": file_sha256(paths.metadata),
        "state": file_sha256(paths.state),
    }
    checks = {
        "explicit_checkpoint_004_path": paths.metadata.parent.resolve()
        == SOURCE_CHECKPOINT.resolve(),
        "checkpoint_number_004": (
            policy.optimizer_step == 4
            and critic.optimizer_step == 4
            and paths.metadata.parent.name.startswith("checkpoint_004")
        ),
        "actor_counter_4": policy.optimizer_step == 4,
        "critic_counter_4": critic.optimizer_step == 4,
        "identity_production_basis": (
            full_covariance_sensing_first_hbf_config().m4_stage2_parameterization
            == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
        "identity_m4_hash": runtime["effective_hbf_algorithm_hash"]
        == EXPECTED_M4_HASH,
        "identity_m4_schema": runtime["hbf_algorithm_hash_schema"]
        == EXPECTED_M4_SCHEMA,
        "realized_gap_v2": runtime["realized_gap_schema_version"]
        == EXPECTED_GAP_SCHEMA,
        "metadata_identity_matches": (
            metadata.get("effective_hbf_algorithm_hash") == EXPECTED_M4_HASH
            and metadata.get("hbf_algorithm_hash_schema") == EXPECTED_M4_SCHEMA
            and metadata.get("realized_gap_schema_version")
            == EXPECTED_GAP_SCHEMA
        ),
        "explicit_identity_migration_present": (
            migration.get("classification")
            == "stage2_identity_basis_metadata_only_migration"
        ),
        "actor_critic_and_optimizer_finite": learner["all_finite"],
        "actor_optimizer_state_present": bool(policy._adam_m and policy._adam_v),
        "critic_optimizer_state_present": bool(critic._adam_m and critic._adam_v),
        "policy_rng_state_present": "policy_rng_state" in state,
        "numpy_rng_state_present": "numpy_rng_state" in state,
        "python_rng_state_present": "python_rng_state" in state,
        "environment_state_present": isinstance(snapshot, dict),
        "rollout_state_present": "rollout_buffer" in state,
        "scheduler_calibration_present": all(
            key in scheduler_saved for key in CALIBRATION_FIELDS
        ),
        "scheduler_calibration_restored_unchanged": (
            scheduler_calibration_hash(scheduler_saved)
            == scheduler_calibration_hash(scheduler_loaded)
        ),
        "rollout_empty": len(rollout) == 0,
        "rollout_total_consumed_16": rollout.total_consumed == 16,
        "no_partial_rollout_reusable": (
            len(rollout) == 0 and int(metadata.get("rollout_size", -1)) == 0
        ),
        "source_actor_hash_matches_metadata": (
            file_hashes["actor"] == metadata.get("actor_sha256")
        ),
        "source_critic_hash_matches_metadata": (
            file_hashes["critic"] == metadata.get("critic_sha256")
        ),
        "source_state_hash_matches_metadata": (
            file_hashes["state"] == metadata.get("environment_state_sha256")
        ),
        "reward_schema_unchanged": (
            metadata.get("sensing_objective_schema_version")
            == EXPECTED_REWARD_SCHEMA
        ),
        "implementation_identity_present": bool(
            implementation_identity.get("source_tree_hash")
        ),
        "historical_checkpoint_not_selected": (
            paths.metadata.parent.resolve()
            != HISTORICAL_CHECKPOINT_005.resolve()
        ),
    }
    return {
        "schema_version": "identity_v8_checkpoint004_explicit_audit_v1",
        "directory": str(paths.metadata.parent.resolve()),
        "file_hashes": file_hashes,
        "actor_counter": policy.optimizer_step,
        "critic_counter": critic.optimizer_step,
        "learner_state": learner,
        "policy_rng_hash": value_hash(policy_rng.bit_generator.state),
        "numpy_rng_hash": value_hash(np.random.get_state()),
        "python_rng_hash": value_hash(random.getstate()),
        "environment_state_hash": value_hash(env.get_continuation_state()),
        "scheduler_calibration_hash": scheduler_calibration_hash(
            scheduler_loaded
        ),
        "rollout_state_hash": value_hash(rollout.state_dict()),
        "M4": runtime,
        "production_basis": (
            full_covariance_sensing_first_hbf_config().m4_stage2_parameterization
        ),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def prepare_identity_matched_states(config, env) -> dict[int, dict[str, Any]]:
    frozen = load_historical_frozen_states()
    prepared: dict[int, dict[str, Any]] = {}
    for state_id in MATCHED_STATE_IDS:
        row = copy.deepcopy(frozen[int(state_id)])
        migrated, migration = migrate_environment_snapshot_hbf_identity(
            row["snapshot"], env, config
        )
        row["snapshot"] = migrated
        row["metadata"] = {
            **row["metadata"],
            "identity_snapshot_migration": migration,
        }
        prepared[int(state_id)] = row
    return prepared


def attach_canonical_identity(
    row: dict[str, Any],
    canonical_attempts: list[dict[str, Any]],
) -> dict[str, Any]:
    intervals = row.get("hbf_interval_audit", [])
    contextual = any(
        "fast_interval" in attempt for attempt in canonical_attempts
    )
    normal_attempts = (
        [
            attempt
            for attempt in canonical_attempts
            if int(attempt.get("fast_interval", -1)) >= 0
        ]
        if contextual
        else canonical_attempts
    )
    switching_attempts = (
        [
            attempt
            for attempt in canonical_attempts
            if int(attempt.get("fast_interval", -1)) < 0
        ]
        if contextual
        else []
    )
    exact_count = len(normal_attempts) == len(intervals)
    if exact_count:
        ordered_normal = sorted(
            normal_attempts,
            key=lambda attempt: int(attempt.get("fast_interval", 0)),
        )
        for interval, canonical in zip(intervals, ordered_normal, strict=True):
            interval["canonical_stage2_problem"] = canonical
            interval["canonical_stage2_problem_hash"] = canonical[
                "canonical_data_hash"
            ]
    checks = {
        "canonical_attempt_count_equals_interval_count": exact_count,
        "all_intervals_identity": bool(
            intervals
            and all(
                item.get("m4_stage2_parameterization_used")
                == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
                for item in intervals
            )
        ),
        "no_whitened_or_orthonormal_runtime_basis": all(
            item.get("m4_stage2_parameterization_used")
            not in {
                "gram_whitened_zero_slack",
                "gram_orthonormal_zero_slack",
            }
            for item in intervals
        ),
        "identity_hash_active": all(
            item.get("M4_effective_hash") == EXPECTED_M4_HASH
            and item.get("hbf_algorithm_hash_schema") == EXPECTED_M4_SCHEMA
            and item.get("realized_gap_schema_version") == EXPECTED_GAP_SCHEMA
            for item in intervals
        ),
        "basis_hashes_present": all(
            bool(item.get("gram_basis_hash_by_rb")) for item in intervals
        ),
        "canonical_hashes_present_and_finite": bool(
            exact_count
            and normal_attempts
            and all(
                item.get("finite") is True
                and bool(item.get("canonical_data_hash"))
                for item in normal_attempts
            )
        ),
        "no_duplicate_stage2_solve_in_any_context": all(
            sum(
                int(other.get("fast_interval", -999))
                == int(item.get("fast_interval", -999))
                for other in canonical_attempts
            )
            == 1
            for item in canonical_attempts
        )
        if contextual
        else len(canonical_attempts) == len(intervals),
        "exactly_one_stage2_attempt_per_interval": all(
            int(item.get("stage2_candidate_attempt_count", -1)) == 1
            and int(item.get("stage2_retry_count", -1)) == 0
            for item in intervals
        ),
        "no_stage2_fallback": all(
            item.get("stage2_fallback_used") is False for item in intervals
        ),
        "no_invalid_candidate": all(
            int(item.get("stage2_invalid_candidate_count", -1)) == 0
            for item in intervals
        ),
        "hard_physical_checks": all(
            item.get("hard_postchecks_all_passed") is True
            and item.get("raw_covariance_power_valid") is True
            and item.get("physical_power_budget_valid") is True
            and item.get("factorized_hbf_gamma_fraction") == 1.0
            and item.get("active_user_rate_target_fraction") == 1.0
            and item.get("factorization_valid") is True
            and item.get("actual_hbf_reward_authority_confirmed") is True
            for item in intervals
        ),
    }
    gate = {**checks, "all_checks_pass": all(checks.values())}
    row["identity_v8_interval_gate"] = gate
    row["stage2_canonical_attempts"] = canonical_attempts
    row["normal_stage2_canonical_attempts"] = normal_attempts
    row["switching_stage2_canonical_attempts"] = switching_attempts
    if "evaluation_valid" in row:
        row["evaluation_valid"] = bool(
            row["evaluation_valid"] and gate["all_checks_pass"]
        )
    return gate


def evaluate_identity_matched_states(
    config,
    encoder,
    policy,
    critic,
    frozen,
    expected_provenance,
    recorder,
    *,
    stage_name: str,
    update_index: int,
    source_tree_hash: str,
):
    rows: list[dict[str, Any]] = []
    advisories: list[dict[str, Any]] = []
    phases: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    original_ids = shared.MATCHED_STATE_IDS
    try:
        for state_id in MATCHED_STATE_IDS:
            shared.MATCHED_STATE_IDS = (int(state_id),)
            marker = len(recorder.records)
            current_rows, current_advisories, current_phases, current_actions = (
                shared.evaluate_fixed_matched_states(
                    config,
                    encoder,
                    policy,
                    critic,
                    frozen,
                    expected_provenance,
                    stage_name=stage_name,
                    update_index=update_index,
                    source_tree_hash=source_tree_hash,
                )
            )
            if len(current_rows) != 1:
                raise RuntimeError("matched evaluation returned an unexpected row count")
            attach_canonical_identity(
                current_rows[0], recorder.since(marker)
            )
            rows.extend(current_rows)
            advisories.extend(current_advisories)
            phases.extend(current_phases)
            actions.extend(current_actions)
    finally:
        shared.MATCHED_STATE_IDS = original_ids
    return rows, advisories, phases, actions


def historical_transition_hashes() -> tuple[set[str], list[str]]:
    hashes = set(shared.load_historical_transition_hashes())
    sources: list[str] = []
    pattern = "20260723*/rollout_transitions_update_005.csv"
    root = ROOT / "runs" / "layer1_continuous_16rf"
    for path in sorted(root.glob(pattern)):
        sources.append(str(path.resolve()))
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                transition_hash = str(row.get("transition_hash", "")).strip()
                if transition_hash:
                    hashes.add(transition_hash)
    return hashes, sources


def checkpoint_expected_identity(
    policy,
    critic,
    env,
    policy_rng,
    rollout,
    provenance,
    paths,
    implementation_identity,
) -> dict[str, Any]:
    continuation = env.get_continuation_state()
    return {
        "source_commit": SOURCE_COMMIT,
        "source_tree_hash": implementation_identity["source_tree_hash"],
        "training_hashes": capture_training_hashes(policy, critic),
        "policy_rng_hash": value_hash(policy_rng.bit_generator.state),
        "numpy_rng_hash": value_hash(np.random.get_state()),
        "python_rng_hash": value_hash(random.getstate()),
        "environment_state_hash": value_hash(continuation),
        "environment_snapshot_semantic_hash": semantic_value_sha256(
            env.get_full_snapshot()
        ),
        "scheduler_calibration_hash": scheduler_calibration_hash(
            continuation["scheduler_state"]
        ),
        "rollout_state_hash": value_hash(rollout.state_dict()),
        "checkpoint_provenance": provenance,
        "checkpoint_provenance_hash": value_hash(provenance),
        "file_hashes": {
            "actor": file_sha256(paths.actor),
            "critic": file_sha256(paths.critic),
            "metadata": file_sha256(paths.metadata),
            "state": file_sha256(paths.state),
        },
        "expected_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        "expected_m4_hash": EXPECTED_M4_HASH,
        "expected_m4_schema": EXPECTED_M4_SCHEMA,
        "expected_gap_schema": EXPECTED_GAP_SCHEMA,
        "expected_actor_counter": 5,
        "expected_critic_counter": 5,
        "expected_rollout_size": 0,
        "expected_rollout_total_consumed": 20,
        "historical_checkpoint_005": str(HISTORICAL_CHECKPOINT_005.resolve()),
    }


def optimizer_summary(
    update,
    optimizer_gate,
    gradient_rows,
    parameter_rows,
    position_delta,
    after_parameter_arrays,
    before,
    after,
) -> dict[str, Any]:
    actor_all = next(
        row
        for row in parameter_rows
        if row["network"] == "actor" and row["layer"] == "__all__"
    )
    critic_all = next(
        row
        for row in parameter_rows
        if row["network"] == "critic" and row["layer"] == "__all__"
    )
    position_head_delta = float(
        np.sqrt(
            sum(
                float(row["absolute_parameter_change_l2"]) ** 2
                for row in parameter_rows
                if row["network"] == "actor"
                and row["layer"] in {"position_weight", "position_bias"}
            )
        )
    )
    return {
        "actor_loss": update.actor.actor_loss,
        "critic_loss": update.critic.critic_loss,
        "entropy": update.actor.entropy,
        "position_log_std_statistics": shared.distribution(
            after_parameter_arrays["actor"]["position_log_std"]
        ),
        "actor_gradient_norm": update.actor.gradient_norm,
        "critic_gradient_norm": update.critic.gradient_norm,
        "position_head_gradient_norm": update.actor.position_head_gradient_norm,
        "position_trunk_gradient_norm": update.actor.position_trunk_gradient_norm,
        "position_trunk_gradient_norm_by_layer": (
            update.actor.position_trunk_gradient_norm_by_layer
        ),
        "stay_head_gradient_norm": update.actor.stay_head_gradient_norm,
        "duration_head_gradient_norm": update.actor.duration_head_gradient_norm,
        "duration_head_policy_gradient_masked": (
            update.actor.duration_head_policy_gradient_masked
        ),
        "actor_parameter_delta_l2": actor_all[
            "absolute_parameter_change_l2"
        ],
        "critic_parameter_delta_l2": critic_all[
            "absolute_parameter_change_l2"
        ],
        "position_head_parameter_delta_l2": position_head_delta,
        "position_trunk_parameter_delta_l2": position_delta,
        "actor_counter_before": before["actor_optimizer_step"],
        "actor_counter_after": after["actor_optimizer_step"],
        "critic_counter_before": before["critic_optimizer_step"],
        "critic_counter_after": after["critic_optimizer_step"],
        "returns": update.returns,
        "advantages": update.advantages,
        "normalized_advantages": update.normalized_advantages,
        "bootstrap_values": update.bootstrap_values,
        "advantage_normalization_fallback": (
            update.advantage_normalization_fallback
        ),
        "consumed_transitions": update.consumed_transitions,
        "gae_seconds": update.gae_seconds,
        "critic_forward_backward_seconds": (
            update.critic.forward_backward_seconds
        ),
        "critic_optimizer_step_seconds": update.critic.optimizer_step_seconds,
        "actor_forward_backward_seconds": update.actor.forward_backward_seconds,
        "actor_optimizer_step_seconds": update.actor.optimizer_step_seconds,
        "gradient_rows": gradient_rows,
        "parameter_rows": parameter_rows,
        "gate": optimizer_gate,
    }


def flatten_intervals(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        interval
        for row in rows
        for interval in row.get("hbf_interval_audit", [])
    ]


def runtime_solver_audit(
    pre_rows,
    transition_rows,
    post_rows,
    advisories,
) -> dict[str, Any]:
    intervals = flatten_intervals(
        [*pre_rows, *transition_rows, *post_rows]
    )
    stage2_runtime = np.asarray(
        [
            float(row["stage2_runtime_seconds"])
            for row in intervals
            if row.get("stage2_runtime_seconds") is not None
        ],
        dtype=float,
    )
    warning_text = " ".join(
        str(row.get("normalized_warning_text", "")) for row in advisories
    ).lower()
    category_counts = shared.advisory_category_counts(advisories)
    return {
        "valid_interval_count": len(intervals),
        "total_solver_attempt_count_all_phases": len(advisories),
        "stage2_solver_attempt_count": sum(
            int(row.get("stage2_candidate_attempt_count", 0))
            for row in intervals
        ),
        "canonical_stage2_solve_count": sum(
            len(row.get("stage2_canonical_attempts", []))
            for row in [*pre_rows, *transition_rows, *post_rows]
        ),
        "normal_canonical_stage2_solve_count": sum(
            len(row.get("normal_stage2_canonical_attempts", []))
            for row in [*pre_rows, *transition_rows, *post_rows]
        ),
        "switching_canonical_stage2_solve_count": sum(
            len(row.get("switching_stage2_canonical_attempts", []))
            for row in [*pre_rows, *transition_rows, *post_rows]
        ),
        "clarabel_svd_exception_count": warning_text.count("svd"),
        "stage2_retry_count": sum(
            int(row.get("stage2_retry_count", 0)) for row in intervals
        ),
        "stage2_fallback_count": sum(
            bool(row.get("stage2_fallback_used", False)) for row in intervals
        ),
        "invalid_candidate_count": sum(
            int(row.get("stage2_invalid_candidate_count", 0))
            for row in intervals
        ),
        "accepted_invalid_covariance_count": sum(
            not bool(row.get("hard_postchecks_all_passed", False))
            and bool(row.get("actual_hbf_metric_available", False))
            for row in intervals
        ),
        "known_advisory_counts": category_counts,
        "unknown_advisory_count": sum(
            not bool(row.get("advisory_known", False)) for row in advisories
        ),
        "fatal_advisory_count": sum(
            bool(row.get("advisory_fatal", False)) for row in advisories
        ),
        "invalid_numerical_warning_count": sum(
            int(row.get("invalid_log2_warning_count", 0))
            for row in [*pre_rows, *transition_rows, *post_rows]
        ),
        "expected_stage2_runtime_per_valid_interval_seconds": (
            None if not stage2_runtime.size else float(np.mean(stage2_runtime))
        ),
        "maximum_stage2_interval_runtime_seconds": (
            None if not stage2_runtime.size else float(np.max(stage2_runtime))
        ),
    }


def render_local_report(summary: dict[str, Any]) -> str:
    optimizer = summary.get("optimizer", {})
    solver = summary.get("solver_runtime_audit", {})
    return f"""# Identity-v8 Layer-1 Update 5 smoke

Primary classification: **{summary["primary_classification"]}**

Source commit: `{SOURCE_COMMIT}`

Source checkpoint: `{summary["source_checkpoint_audit"].get("directory")}`

The run collected `{summary.get("fresh_transition_count", 0)}` entirely fresh
transitions, computed the existing duration-aware GAE, executed one critic
step followed by one actor step, and stopped before Update 6.

## Identity and solver

- Production basis: `{summary.get("production_basis")}`
- M4/HBF hash: `{EXPECTED_M4_HASH}`
- M4 schema: `{EXPECTED_M4_SCHEMA}`
- Stage-2 attempts: `{solver.get("stage2_solver_attempt_count")}`
- CLARABEL SVD exceptions: `{solver.get("clarabel_svd_exception_count")}`
- Retries/fallbacks: `{solver.get("stage2_retry_count")}` /
  `{solver.get("stage2_fallback_count")}`
- Invalid/accepted-invalid candidates: `{solver.get("invalid_candidate_count")}` /
  `{solver.get("accepted_invalid_covariance_count")}`

## Optimizer

- Actor loss: `{optimizer.get("actor_loss")}`
- Critic loss: `{optimizer.get("critic_loss")}`
- Position-trunk gradient norm: `{optimizer.get("position_trunk_gradient_norm")}`
- Position-trunk parameter delta: `{optimizer.get("position_trunk_parameter_delta_l2")}`
- Counters: actor `{optimizer.get("actor_counter_before")} -> {optimizer.get("actor_counter_after")}`,
  critic `{optimizer.get("critic_counter_before")} -> {optimizer.get("critic_counter_after")}`

## Checkpoints

New checkpoint: `{summary.get("new_checkpoint_005")}`

Fresh-process reload and post-update matched evaluations:
`{summary.get("checkpoint_005_fresh_reload", {}).get("all_checks_pass")}`.

The excluded historical checkpoint 005 was byte-identical before and after:
`{summary.get("historical_checkpoint_005_unchanged")}`.

## Limits

- Exactly one update was run.
- Update 6 was not attempted or authorized.
- This smoke test does not establish convergence or policy improvement.
"""


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {run_dir}")
    validate_source_checkpoint_path(SOURCE_CHECKPOINT)
    historical_before = checkpoint_fingerprint(HISTORICAL_CHECKPOINT_005)
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    started_utc = utc_now()
    classification = "FAIL_NUMERICAL_OR_SAFETY"
    stop_reason = "run did not reach the guarded Update 5 completion"
    stage = "source_checkpoint_audit"
    recorder = Stage2CanonicalRecorder()
    recorder.install()

    source_audit: dict[str, Any] = {}
    source_identity: dict[str, Any] = {}
    pre_rows: list[dict[str, Any]] = []
    pre_advisories: list[dict[str, Any]] = []
    pre_phases: list[dict[str, Any]] = []
    pre_actions: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    fairness_rows: list[dict[str, Any]] = []
    rollout_advisories: list[dict[str, Any]] = []
    rollout_phases: list[dict[str, Any]] = []
    rollout_actions: list[dict[str, Any]] = []
    gradient_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    integrity: dict[str, Any] = {}
    optimizer: dict[str, Any] = {}
    fresh_reload: dict[str, Any] = {}
    checkpoint_dir: Path | None = None
    collection_runtime = zero_collection_runtime()
    failure: dict[str, Any] = {}
    update6_attempted = False
    actor_steps_executed = 0
    critic_steps_executed = 0
    discarded_actions = 0
    replacement_actions = 0

    atomic_write_json(
        run_dir / "run_manifest.json",
        {
            "schema_version": "identity_stage2_update5_manifest_v1",
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "historical_checkpoint_005": str(
                HISTORICAL_CHECKPOINT_005.resolve()
            ),
            "output_directory": str(run_dir),
            "authorized_updates": [5],
            "update_6_authorized": False,
            "required_fresh_transitions": ROLLOUT_STEPS,
            "production_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            "M4_hash": EXPECTED_M4_HASH,
            "M4_schema": EXPECTED_M4_SCHEMA,
            "realized_gap_schema": EXPECTED_GAP_SCHEMA,
        },
    )
    atomic_write_json(
        run_dir / "historical_checkpoint_005_before.json",
        historical_before,
    )

    try:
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
                "train/train_continuous_layer1.py",
                "diagnostics/soft_fairness_updates_005_006.py",
                "diagnostics/identity_stage2_update5.py",
                "diagnostics/identity_stage2_update5_reload_worker.py",
            ),
        )
        atomic_write_json(
            run_dir / "source_implementation_hashes.json", source_identity
        )

        paths004 = checkpoint_paths(SOURCE_CHECKPOINT)
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            state,
        ) = shared.independently_reload(paths004, config, encoder, contract)
        source_audit = audit_source_checkpoint(
            paths004,
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            state,
            source_identity,
        )
        atomic_write_json(
            run_dir / "checkpoint_004_explicit_identity_audit.json",
            source_audit,
        )
        if not source_audit["all_checks_pass"]:
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("explicit migrated checkpoint 004 audit failed")

        expected_provenance = transition_provenance(config, env)
        validate_transition_provenance(
            expected_provenance, expected_provenance
        )
        frozen = prepare_identity_matched_states(config, env)
        stage = "matched_pre_update5"
        pre_started = time.perf_counter()
        pre_rows, pre_advisories, pre_phases, pre_actions = (
            evaluate_identity_matched_states(
                config,
                encoder,
                policy,
                critic,
                frozen,
                expected_provenance,
                recorder,
                stage_name="checkpoint_004_pre_update5",
                update_index=4,
                source_tree_hash=source_identity["source_tree_hash"],
            )
        )
        pre_seconds = time.perf_counter() - pre_started
        atomic_write_json(
            run_dir / "matched_checkpoint_004_pre_update5.json", pre_rows
        )
        write_csv(
            run_dir / "matched_checkpoint_004_pre_update5.csv", pre_rows
        )
        if not all(row["evaluation_valid"] for row in pre_rows):
            classification = "FAIL_IDENTITY_CONTRACT"
            raise RuntimeError("pre-update matched identity evaluation failed")

        prior_hashes, prior_hash_sources = historical_transition_hashes()
        global_step = int(metadata["next_global_step"])
        episode_index = int(metadata["next_episode_index"])
        episode_step = int(metadata["next_slow_step_index"])
        current_mode = str(metadata.get("initial_placement_mode", "compact_left"))
        before_arrays = capture_parameter_arrays(policy, critic)
        before_state = capture_learner_state(policy, critic, config, rollout)
        source_policy_hash = before_state["actor_parameter_hash"]
        source_critic_hash = before_state["critic_parameter_hash"]
        if len(rollout) != 0:
            classification = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("source checkpoint contains a reusable rollout")

        stage = "update5_rollout"
        rollout_started = time.perf_counter()
        transition_hashes: list[str] = []
        for transition_index in range(ROLLOUT_STEPS):
            marker = len(recorder.records)
            pre_context = {
                "update": UPDATE_INDEX,
                "transition_index": transition_index,
                "transition_offset": transition_index,
                "global_step": global_step,
                "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
                "source_policy_hash": source_policy_hash,
                "source_critic_hash": source_critic_hash,
                "pre_state_hash": value_hash(env.get_continuation_state()),
                "pre_action_continuation_state": copy.deepcopy(
                    env.get_continuation_state()
                ),
                "policy_rng_state": copy.deepcopy(
                    policy_rng.bit_generator.state
                ),
                "numpy_rng_state": copy.deepcopy(np.random.get_state()),
                "python_rng_state": copy.deepcopy(random.getstate()),
            }
            failure_manifest = {
                "schema_version": "identity_update5_failure_manifest_v1",
                "failures": [],
            }
            try:
                transition, exported, phase_rows, action_row = (
                    shared.collect_forced_duration_transition_atomic(
                        env,
                        encoder,
                        policy,
                        critic,
                        policy_rng,
                        rollout,
                        expected_provenance,
                        run_dir=run_dir,
                        failure_manifest=failure_manifest,
                        update_index=UPDATE_INDEX,
                        transition_offset=transition_index,
                        episode_index=episode_index,
                        episode_step=episode_step,
                        global_step=global_step,
                    )
                )
                attach_canonical_identity(
                    exported, recorder.since(marker)
                )
                captured = list(exported.pop("warning_records", []))
                solver_records = list(
                    exported.pop("solver_advisory_records", [])
                )
                interval_fairness = fairness_rows_from_records(
                    env.last_fast_records,
                    source="fresh_identity_update5_rollout",
                    transition_index=transition_index,
                    global_step=global_step,
                )
                exported.update(
                    transition_fairness_summary(
                        interval_fairness,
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
                    update=UPDATE_INDEX,
                    transition=transition_index,
                    source="fresh_identity_update5_rollout",
                    global_step=global_step,
                    solver_advisory_records=solver_records,
                )
                gate = shared.validate_collected_transition(
                    exported, interval_fairness, advisories
                )
                identity_gate = exported["identity_v8_interval_gate"]
                combined_gate = {
                    **gate,
                    "identity_v8_contract": identity_gate[
                        "all_checks_pass"
                    ],
                }
                combined_gate["all_checks_pass"] = all(
                    value
                    for key, value in combined_gate.items()
                    if key != "all_checks_pass"
                )
                exported.update(
                    {
                        "source_checkpoint": str(
                            SOURCE_CHECKPOINT.resolve()
                        ),
                        "source_policy_hash": source_policy_hash,
                        "source_critic_hash": source_critic_hash,
                        "checkpoint_policy_version": 4,
                        "transition_index": transition_index,
                        "pre_state_hash": pre_context["pre_state_hash"],
                        "next_state_hash": value_hash(
                            env.get_continuation_state()
                        ),
                        "hard_gate_checks": combined_gate,
                        "advisory_count": shared.advisory_count(advisories),
                        "advisory_categories": sorted(
                            {
                                row["advisory_category"]
                                for row in advisories
                                if row["advisory_category"] != "none"
                            }
                        ),
                    }
                )
                package = shared.build_success_transition_package(
                    pre_context,
                    transition,
                    exported,
                    env,
                    interval_fairness,
                    advisories,
                )
                package_path = (
                    run_dir
                    / "transition_packages"
                    / (
                        f"update_005_transition_{transition_index:03d}.pkl"
                    )
                )
                atomic_write_pickle(package_path, package)
                atomic_write_json(
                    package_path.with_suffix(".json"),
                    shared.compact_transition_package(package, package_path),
                )
                exported["transition_package"] = relative_path(package_path)
                if not combined_gate["all_checks_pass"]:
                    if not identity_gate["all_checks_pass"]:
                        classification = "FAIL_IDENTITY_CONTRACT"
                    raise RuntimeError(
                        f"transition {transition_index} failed a hard gate"
                    )
            except Exception:
                discarded_actions += 1
                atomic_write_json(
                    run_dir
                    / "transition_packages"
                    / (
                        f"update_005_transition_{transition_index:03d}"
                        "_failure_context.json"
                    ),
                    {
                        "pre_context": pre_context,
                        "failure_manifest": failure_manifest,
                        "traceback": traceback.format_exc(),
                    },
                )
                raise

            transition_rows.append(exported)
            transition_hashes.append(str(exported["transition_hash"]))
            fairness_rows.extend(interval_fairness)
            rollout_advisories.extend(advisories)
            rollout_phases.extend(phase_rows)
            rollout_actions.append(action_row)
            accumulate_collection_runtime(
                collection_runtime,
                exported["runtime_breakdown"],
                phase_rows,
            )
            atomic_write_json(
                run_dir / "rollout_transitions_update_005.json",
                transition_rows,
            )
            write_csv(
                run_dir / "rollout_transitions_update_005.csv",
                transition_rows,
            )
            global_step += 1
            episode_step += 1
            if bool(transition["truncated"]):
                episode_index += 1
                episode_step = 0
        rollout_seconds = time.perf_counter() - rollout_started

        integrity = shared.validate_on_policy_batch(
            UPDATE_INDEX,
            transition_hashes,
            prior_hashes,
            {},
            source_policy_hash,
            source_critic_hash,
            transition_rows,
            policy,
            critic,
            rollout,
        )
        integrity["prior_transition_hash_sources"] = prior_hash_sources
        integrity["prior_transition_hash_count"] = len(prior_hashes)
        integrity["checks"].update(
            {
                "sampled_actions_exactly_four": len(transition_rows)
                == ROLLOUT_STEPS,
                "rollout_entries_exactly_four": len(rollout)
                == ROLLOUT_STEPS,
                "discarded_actions_zero": discarded_actions == 0,
                "replacement_actions_zero": replacement_actions == 0,
                "reused_actions_zero": not prior_hashes.intersection(
                    transition_hashes
                ),
                "all_from_explicit_checkpoint004": all(
                    row["source_checkpoint"]
                    == str(SOURCE_CHECKPOINT.resolve())
                    for row in transition_rows
                ),
                "single_checkpoint_policy_version": {
                    row["checkpoint_policy_version"]
                    for row in transition_rows
                }
                == {4},
                "all_fast_intervals_identity_v8": all(
                    row["identity_v8_interval_gate"]["all_checks_pass"]
                    for row in transition_rows
                ),
                "no_transition_previously_consumed": (
                    before_state["rollout_total_consumed"] == 16
                    and rollout.total_consumed == 16
                ),
            }
        )
        integrity["all_checks_pass"] = all(integrity["checks"].values())
        atomic_write_json(
            run_dir / "on_policy_integrity_gate_update_005.json", integrity
        )
        if not integrity["all_checks_pass"]:
            classification = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("Update 5 on-policy integrity gate failed")

        stage = "update5_optimizer"
        optimizer_started = time.perf_counter()
        update = shared.update_critic_then_actor(
            policy, critic, rollout, contract
        )
        critic_steps_executed += 1
        actor_steps_executed += 1
        optimizer_seconds = time.perf_counter() - optimizer_started
        after_arrays = capture_parameter_arrays(policy, critic)
        after_state = capture_learner_state(policy, critic, config, rollout)
        gradient_rows = comprehensive_gradient_rows(UPDATE_INDEX, update)
        parameter_rows = enriched_parameter_rows(
            UPDATE_INDEX, before_arrays, after_arrays, update
        )
        position_delta = position_trunk_parameter_delta(parameter_rows)
        position_gate = position_continuity_gate(
            update, position_delta, gradient_rows
        )
        optimizer_gate = shared.optimizer_gate(
            UPDATE_INDEX,
            before_state,
            after_state,
            update,
            position_gate,
        )
        optimizer_gate["checks"].update(
            {
                "exactly_one_actor_step_executed": actor_steps_executed == 1,
                "exactly_one_critic_step_executed": critic_steps_executed == 1,
                "position_trunk_gradient_nonzero": (
                    np.isfinite(update.actor.position_trunk_gradient_norm)
                    and update.actor.position_trunk_gradient_norm > 0.0
                ),
                "position_trunk_delta_nonzero": (
                    np.isfinite(position_delta) and position_delta > 0.0
                ),
            }
        )
        optimizer_gate["all_checks_pass"] = all(
            optimizer_gate["checks"].values()
        )
        optimizer = optimizer_summary(
            update,
            optimizer_gate,
            gradient_rows,
            parameter_rows,
            position_delta,
            after_arrays,
            before_state,
            after_state,
        )
        atomic_write_json(
            run_dir / "optimizer_update_005_audit.json", optimizer
        )
        write_csv(run_dir / "position_gradient_metrics.csv", gradient_rows)
        write_csv(run_dir / "parameter_change_metrics.csv", parameter_rows)
        if not optimizer_gate["all_checks_pass"]:
            raise RuntimeError("Update 5 optimizer audit failed")

        checkpoint_dir = run_dir / "checkpoint_005"
        validate_checkpoint_destination(checkpoint_dir)
        if checkpoint_dir.exists():
            raise FileExistsError("new checkpoint 005 destination exists")
        checkpoint_provenance = {
            "schema_version": "identity_stage2_update5_provenance_v1",
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_file_hashes": source_audit["file_hashes"],
            "implementation_identity": compact_source_identity(
                source_identity
            ),
            "production_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            "effective_hbf_algorithm_hash": EXPECTED_M4_HASH,
            "hbf_algorithm_hash_schema": EXPECTED_M4_SCHEMA,
            "realized_gap_schema_version": EXPECTED_GAP_SCHEMA,
            "reward_contract": metadata["reward_contract"],
            "off_policy_replay": False,
            "execution_duration_overridden_for_smoke": True,
            "duration_head_policy_gradient_masked": True,
            "critic_step_executed_before_actor_step": True,
            "update": UPDATE_INDEX,
            "new_environment_transitions": ROLLOUT_STEPS,
            "transition_hashes": transition_hashes,
            "batch_hash": value_hash(
                {
                    "transitions": transition_hashes,
                    "returns": update.returns,
                    "advantages": update.advantages,
                }
            ),
            "rollout_consumed_exactly_once": True,
            "actor_optimizer_steps": 1,
            "critic_optimizer_steps": 1,
            "update_6_authorized": False,
            "historical_checkpoint_005_excluded": str(
                HISTORICAL_CHECKPOINT_005.resolve()
            ),
        }
        stage = "checkpoint005_save"
        checkpoint_started = time.perf_counter()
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
                **canonical_trainer_state(contract),
                "completed_update_count": 5,
                "execution_duration_overridden_for_smoke": True,
                "duration_head_policy_gradient_masked": True,
                "next_update_authorized": False,
                "update_6_authorized": False,
            },
            checkpoint_provenance=checkpoint_provenance,
        )
        checkpoint_save_seconds = time.perf_counter() - checkpoint_started
        expected_identity = checkpoint_expected_identity(
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            checkpoint_provenance,
            paths005,
            source_identity,
        )
        expected_path = run_dir / "checkpoint_005_expected_identity.json"
        atomic_write_json(expected_path, expected_identity)

        stage = "checkpoint005_fresh_reload_and_post_matched"
        worker_output = (
            run_dir / "checkpoint_005_fresh_reload_and_post_matched.json"
        )
        worker_stdout = run_dir / "checkpoint_005_reload_worker.stdout.log"
        worker_stderr = run_dir / "checkpoint_005_reload_worker.stderr.log"
        reload_started = time.perf_counter()
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "diagnostics.identity_stage2_update5_reload_worker",
                "--checkpoint-dir",
                str(checkpoint_dir),
                "--expected",
                str(expected_path),
                "--output",
                str(worker_output),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        checkpoint_reload_seconds = time.perf_counter() - reload_started
        atomic_write_text(worker_stdout, completed.stdout)
        atomic_write_text(worker_stderr, completed.stderr)
        if completed.returncode != 0:
            raise RuntimeError(
                "fresh-process checkpoint 005 reload worker failed: "
                f"{completed.stderr[-2000:]}"
            )
        fresh_reload = json.loads(worker_output.read_text(encoding="utf-8"))
        if not fresh_reload.get("all_checks_pass", False):
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError(
                "fresh-process checkpoint 005 identity/reload audit failed"
            )
        post_rows = fresh_reload["post_update_matched_rows"]
        post_advisories = fresh_reload["post_update_advisories"]
        if not all(row["evaluation_valid"] for row in post_rows):
            raise RuntimeError("post-update matched evaluation failed")

        historical_after = checkpoint_fingerprint(
            HISTORICAL_CHECKPOINT_005
        )
        atomic_write_json(
            run_dir / "historical_checkpoint_005_after.json",
            historical_after,
        )
        if not fingerprints_match(historical_before, historical_after):
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("historical checkpoint 005 changed")

        all_advisories = [
            *pre_advisories,
            *rollout_advisories,
            *post_advisories,
        ]
        solver_audit = runtime_solver_audit(
            pre_rows, transition_rows, post_rows, all_advisories
        )
        required_solver_checks = {
            "all_16_intervals_valid": solver_audit["valid_interval_count"] == 16,
            "one_stage2_solve_per_interval": (
                solver_audit["stage2_solver_attempt_count"] == 16
                and solver_audit[
                    "normal_canonical_stage2_solve_count"
                ]
                == 16
                and solver_audit["canonical_stage2_solve_count"]
                == 16
                + solver_audit["switching_canonical_stage2_solve_count"]
            ),
            "no_clarabel_svd": (
                solver_audit["clarabel_svd_exception_count"] == 0
            ),
            "no_retry": solver_audit["stage2_retry_count"] == 0,
            "no_fallback": solver_audit["stage2_fallback_count"] == 0,
            "no_invalid_candidate": (
                solver_audit["invalid_candidate_count"] == 0
            ),
            "no_accepted_invalid_covariance": (
                solver_audit["accepted_invalid_covariance_count"] == 0
            ),
            "no_unknown_advisory": (
                solver_audit["unknown_advisory_count"] == 0
            ),
            "no_fatal_advisory": solver_audit["fatal_advisory_count"] == 0,
            "no_invalid_numerical_warning": (
                solver_audit["invalid_numerical_warning_count"] == 0
            ),
        }
        solver_audit["checks"] = required_solver_checks
        solver_audit["all_checks_pass"] = all(
            required_solver_checks.values()
        )
        if not solver_audit["all_checks_pass"]:
            raise RuntimeError("aggregate solver/runtime safety audit failed")

        classification = "PASS_IDENTITY_UPDATE5"
        stop_reason = (
            "four fresh transitions were consumed once, one critic and one "
            "actor step advanced counters to 5/5, the run-specific checkpoint "
            "005 reloaded in a fresh process, and both matched states passed"
        )
    except Exception as exc:
        if classification not in {
            "FAIL_ON_POLICY_INTEGRITY",
            "FAIL_CHECKPOINT_PROVENANCE",
            "FAIL_IDENTITY_CONTRACT",
            "FAIL_GIT_PREFLIGHT",
        }:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
        stop_reason = f"{type(exc).__name__}: {exc}"
        failure = {
            "stage": stage,
            "classification": classification,
            "reason": stop_reason,
            "traceback": traceback.format_exc(),
            "discarded_incomplete_batch": bool(transition_rows),
            "actor_steps_executed": actor_steps_executed,
            "critic_steps_executed": critic_steps_executed,
            "new_checkpoint_005_created": checkpoint_dir is not None
            and checkpoint_dir.exists(),
        }
        atomic_write_json(run_dir / "failure.json", failure)
    finally:
        recorder.restore()
        try:
            historical_after = checkpoint_fingerprint(
                HISTORICAL_CHECKPOINT_005
            )
        except Exception as exc:
            historical_after = {
                "fingerprint_error": f"{type(exc).__name__}: {exc}"
            }
        historical_unchanged = fingerprints_match(
            historical_before, historical_after
        )
        if not historical_unchanged:
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            stop_reason = "historical checkpoint 005 fingerprint changed"
        if classification not in PRIMARY_CLASSIFICATIONS:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
        post_rows = fresh_reload.get("post_update_matched_rows", [])
        post_advisories = fresh_reload.get("post_update_advisories", [])
        all_advisories = [
            *pre_advisories,
            *rollout_advisories,
            *post_advisories,
        ]
        solver_audit = (
            runtime_solver_audit(
                pre_rows, transition_rows, post_rows, all_advisories
            )
            if pre_rows or transition_rows or post_rows
            else {}
        )
        fairness_audit = shared.aggregate_fairness_audit(
            fairness_rows,
            transition_rows,
            [*pre_rows, *post_rows],
            [*pre_actions, *rollout_actions],
            [*pre_phases, *rollout_phases],
        )
        summary = {
            "schema_version": "identity_stage2_layer1_update005_v1",
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            "primary_classification": classification,
            "stop_reason": stop_reason,
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_audit": source_audit,
            "historical_checkpoint_005_before": historical_before,
            "historical_checkpoint_005_after": historical_after,
            "historical_checkpoint_005_unchanged": historical_unchanged,
            "historical_checkpoint_005_loaded_as_learner": False,
            "production_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            "M4_effective_hash": EXPECTED_M4_HASH,
            "M4_schema": EXPECTED_M4_SCHEMA,
            "realized_gap_schema": EXPECTED_GAP_SCHEMA,
            "implementation_identity": (
                compact_source_identity(source_identity)
                if source_identity
                else {}
            ),
            "seed_status": locals().get("seed_status"),
            "pre_update_matched_rows": pre_rows,
            "fresh_transition_count": len(transition_rows),
            "transition_rows": transition_rows,
            "on_policy_integrity": integrity,
            "fairness_audit": fairness_audit,
            "optimizer": optimizer,
            "actor_optimizer_steps_executed": actor_steps_executed,
            "critic_optimizer_steps_executed": critic_steps_executed,
            "new_checkpoint_005": (
                None if checkpoint_dir is None else str(checkpoint_dir)
            ),
            "checkpoint_005_fresh_reload": fresh_reload,
            "post_update_matched_rows": post_rows,
            "solver_runtime_audit": solver_audit,
            "runtime": {
                "pre_update_matched_seconds": locals().get(
                    "pre_seconds"
                ),
                "rollout_collection_seconds": locals().get(
                    "rollout_seconds"
                ),
                **collection_runtime,
                "optimizer_total_seconds": locals().get(
                    "optimizer_seconds"
                ),
                "checkpoint_save_seconds": locals().get(
                    "checkpoint_save_seconds"
                ),
                "checkpoint_reload_and_post_matched_seconds": locals().get(
                    "checkpoint_reload_seconds"
                ),
                "total_wall_seconds": time.perf_counter() - started,
            },
            "failure": failure,
            "update_6_attempted": update6_attempted,
            "update_6_authorized": False,
            "convergence_claimed": False,
            "policy_improvement_claimed": False,
        }
        atomic_write_json(
            run_dir / "identity_stage2_update5_summary.json", summary
        )
        atomic_write_text(
            run_dir / "IDENTITY_STAGE2_UPDATE5_REPORT.md",
            render_local_report(summary),
        )
        print(
            json.dumps(
                {
                    "primary_classification": classification,
                    "stop_reason": stop_reason,
                    "fresh_transition_count": len(transition_rows),
                    "actor_steps": actor_steps_executed,
                    "critic_steps": critic_steps_executed,
                    "historical_checkpoint_005_unchanged": (
                        historical_unchanged
                    ),
                    "update_6_attempted": update6_attempted,
                    "run_dir": str(run_dir),
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        if classification != "PASS_IDENTITY_UPDATE5":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
