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
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.implementation_identity import (
    CRITICAL_IMPLEMENTATION_FILES,
    collect_source_implementation_hashes,
)
from diagnostics import soft_fairness_updates_005_006 as shared
from diagnostics.failed_transition_rate_domain_repair_update2 import (
    checkpoint_paths,
    file_sha256,
)
from diagnostics.identity_stage2_update5 import (
    Stage2CanonicalRecorder,
    attach_canonical_identity,
    checkpoint_fingerprint,
    fingerprints_match,
    scheduler_calibration_hash,
)
from diagnostics.identity_stage2_update6 import (
    aggregate_solver_gate,
    build_frozen_observations,
    canonical_learner_snapshot_hash,
    evaluate_frozen_panel,
    exact_policy_and_critic_diagnostics,
    grouped_parameter_deltas,
    historical_transition_hashes,
    learner_observation_snapshot,
    optimizer_state_hashes,
    phase_exclusive_runtime,
    prepare_frozen_panel,
    rollout_observations,
)
from diagnostics.layer1_five_update_smoke import (
    EPISODE_STEPS,
    PLACEMENT_MODES,
    ROLLOUT_STEPS,
    SEED,
    TRAIN_OFFSETS,
    VALIDATION_OFFSETS,
    TrainerContract,
    capture_learner_state,
    capture_parameter_arrays,
    capture_training_hashes,
    seed_everything,
    transition_provenance,
    validate_transition_provenance,
    value_hash,
)
from diagnostics.layer1_updates_003_004_continuation import (
    EXECUTED_DURATION,
    atomic_write_json,
    atomic_write_pickle,
    atomic_write_text,
    compact_source_identity,
    relative_path,
    utc_now,
    write_csv,
)
from diagnostics.soft_fairness_update4 import (
    fairness_rows_from_records,
    transition_fairness_summary,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from solvers.hbf_communication_preservation import (
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    full_covariance_sensing_first_hbf_config,
)
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    load_continuous_stage1_config,
    semantic_value_sha256,
)


SOURCE_COMMIT = "e2f5993d248ec6b00b3f703ab3c43c0723587a9d"
SOURCE_BRANCH = "codex/identity-stage2-update6"
OUTPUT_BRANCH = "codex/identity-stage2-update7"
SOURCE_CHECKPOINT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260725_identity_stage2_update6_retry04"
    / "checkpoint_006"
)
SOURCE_BASELINE_WORKER = (
    SOURCE_CHECKPOINT.parent
    / "checkpoint_006_fresh_reload_and_post_panel.json"
)
TRACKED_BASELINE_SUMMARY = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_update_006_summary.json"
)
TRACKED_BASELINE_REPORT = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_update_006.md"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260726_identity_stage2_update7"
)
EXPECTED_SOURCE_HASHES = {
    "actor": "ad74b4dde935649644f718fc702129584dcb641bec54eb2c307dd338fd9538a7",
    "critic": "91bbb1e9ae08f32598db58ed492e5028dc2021dbc5d4d6198b357663dcc70a0d",
    "metadata": "04b9bc55a377414713eafb1df80c1acd639fd657d5e8e0f631707110d78d15eb",
    "state": "99b65759bb2a36b979b117d72a2336ef13d2fc92571960a74a34b6657c8d5660",
}
EXPECTED_ENVIRONMENT_SEMANTIC_HASH = (
    "9387f116c01eab4c0f0122d5061f261e2b57f1c232b1069e8cf80e77e70e24e2"
)
EXPECTED_M4_HASH = (
    "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"
)
EXPECTED_M4_SCHEMA = "mode_specific_v8"
EXPECTED_GAP_SCHEMA = "v2"
EXPECTED_PANEL_IDS = (2, 1, 0, 3)
EXPECTED_OBSERVATION_HASHES = {
    2: "0f97d548252b8730485911129891f89477833fa6675aefd04fe9f4762221c1ca",
    1: "6dba83612048e75fbc9959827289ec4fccaec48424336996945d817f59cf67d0",
    0: "83ab5634b873a4e4e19f004ff5e4af76ee6d452b088798e9e5d243ce96cdd621",
    3: "880efaae71b64f8fa9a0d08566cbfa78c7ca63feebd900ada8e1f0782f8efc27",
}
EXPECTED_BASELINE_REWARDS = {
    2: 0.2305836810147415,
    1: 0.26796199689868977,
    0: 0.20711662887655125,
    3: 0.2353714345644497,
}
CALIBRATION_FIELDS = (
    "hbf_realizability_factor",
    "hbf_calibration_sample_counts",
    "safe_factor_prior",
    "safe_residual_samples",
    "safe_residual_sample_counts",
    "safe_residual_total_counts",
)
PERSISTENCE_THRESHOLDS = {
    "full_actor_relative_delta": 0.005,
    "full_critic_relative_delta": 0.05,
    "position_trunk_relative_delta": 0.002,
    "rollout_mean_combined_kl": 0.05,
    "frozen_mean_combined_kl": 0.03,
    "frozen_max_state_combined_kl": 0.06,
    "rollout_mean_relative_value_drift": 0.30,
    "frozen_mean_relative_value_drift": 0.25,
    "frozen_max_relative_value_drift": 0.50,
    "critic_post_to_pre_mse_ratio": 1.20,
}
PRIMARY_CLASSIFICATIONS = {
    "PASS_IDENTITY_UPDATE7",
    "FAIL_FROZEN_BASELINE_PROVENANCE",
    "FAIL_NUMERICAL_OR_SAFETY",
    "FAIL_ON_POLICY_INTEGRITY",
    "FAIL_CRITIC_CALIBRATION_GATE",
    "FAIL_UPDATE_MAGNITUDE_GATE",
    "FAIL_CHECKPOINT_PROVENANCE",
    "FAIL_IDENTITY_CONTRACT",
    "FAIL_GIT_PREFLIGHT",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run exactly one guarded identity-v8 Layer-1 Update 7"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--verified-remote-source-hash", default="")
    return parser.parse_args()


def source_checkpoint_paths():
    return checkpoint_paths(SOURCE_CHECKPOINT)


def checkpoint_file_hashes(paths) -> dict[str, str]:
    return {
        "actor": file_sha256(paths.actor),
        "critic": file_sha256(paths.critic),
        "metadata": file_sha256(paths.metadata),
        "state": file_sha256(paths.state),
    }


def validate_source_checkpoint_path(path: Path) -> None:
    if path.resolve() != SOURCE_CHECKPOINT.resolve():
        raise ValueError("source checkpoint is not the explicit checkpoint_006")
    if path.name != "checkpoint_006":
        raise ValueError("source checkpoint directory is not checkpoint_006")


def validate_checkpoint007_destination(path: Path) -> None:
    resolved = path.resolve()
    validate_source_checkpoint_path(SOURCE_CHECKPOINT)
    if path.name != "checkpoint_007":
        raise ValueError("new checkpoint destination must be checkpoint_007")
    if resolved == SOURCE_CHECKPOINT.resolve():
        raise ValueError("checkpoint_007 collides with checkpoint_006")


def git_blob_matches(commit: str, path: Path) -> tuple[bool, str, str]:
    relative = path.resolve().relative_to(ROOT).as_posix()
    expected = subprocess.run(
        ["git", "rev-parse", f"{commit}:{relative}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    actual = subprocess.run(
        ["git", "hash-object", str(path.resolve())],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return bool(expected and expected == actual), expected, actual


def git_preflight_audit(verified_remote_source_hash: str) -> dict[str, Any]:
    def run(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(arguments),
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    object_type = run("git", "cat-file", "-t", SOURCE_COMMIT)
    commit_show = run("git", "show", "--no-patch", "--oneline", SOURCE_COMMIT)
    branch = run("git", "branch", "--show-current")
    status = run("git", "status", "--short")
    git_dir = ROOT / ".git"
    active_operations = [
        name
        for name in (
            "MERGE_HEAD",
            "CHERRY_PICK_HEAD",
            "REVERT_HEAD",
            "REBASE_HEAD",
            "rebase-apply",
            "rebase-merge",
        )
        if (git_dir / name).exists()
    ]
    status_rows = [
        row
        for row in status.stdout.splitlines()
        if row.strip() and not row.endswith(".vscode/")
    ]
    checks = {
        "source_commit_present": (
            object_type.returncode == 0 and object_type.stdout.strip() == "commit"
        ),
        "source_commit_readable": commit_show.returncode == 0,
        "remote_source_hash_exact": (
            verified_remote_source_hash.strip() == SOURCE_COMMIT
        ),
        "output_branch_exact": branch.stdout.strip() == OUTPUT_BRANCH,
        "no_active_git_operation": not active_operations,
        "worktree_changes_preservable": all(
            row[:2] in {" M", "M ", "??", "A ", " A"} for row in status_rows
        ),
    }
    return {
        "source_commit": SOURCE_COMMIT,
        "source_branch": SOURCE_BRANCH,
        "output_branch": branch.stdout.strip(),
        "verified_remote_source_hash": verified_remote_source_hash.strip(),
        "commit_show": commit_show.stdout.strip(),
        "status_rows": status.stdout.splitlines(),
        "active_operations": active_operations,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def audit_source_checkpoint(
    paths,
    policy,
    critic,
    env,
    policy_rng,
    rollout,
    metadata,
    state,
) -> dict[str, Any]:
    validate_source_checkpoint_path(paths.metadata.parent)
    learner = capture_learner_state(policy, critic, env.config, rollout)
    runtime = env._hbf_runtime_metadata()
    snapshot = state.get("environment_snapshot")
    continuation = env.get_continuation_state()
    stored_semantic_hash = semantic_value_sha256(snapshot)
    loaded_semantic_hash = semantic_value_sha256(env.get_full_snapshot())
    file_hashes = checkpoint_file_hashes(paths)
    scheduler_saved = (
        {} if not isinstance(snapshot, dict) else snapshot.get("scheduler_state", {})
    )
    provenance = metadata.get("checkpoint_provenance", {})
    checks = {
        "explicit_checkpoint_006_path": (
            paths.metadata.parent.resolve() == SOURCE_CHECKPOINT.resolve()
        ),
        "checkpoint_number_006": paths.metadata.parent.name == "checkpoint_006",
        "checkpoint_file_hashes_exact": file_hashes == EXPECTED_SOURCE_HASHES,
        "actor_counter_6": policy.optimizer_step == 6,
        "critic_counter_6": critic.optimizer_step == 6,
        "rollout_empty": len(rollout) == 0,
        "rollout_total_consumed_24": rollout.total_consumed == 24,
        "metadata_rollout_empty": int(metadata.get("rollout_size", -1)) == 0,
        "metadata_total_consumed_24": (
            int(metadata.get("rollout_total_consumed", -1)) == 24
        ),
        "next_global_step_24": int(metadata.get("next_global_step", -1)) == 24,
        "completed_global_step_23": (
            int(metadata.get("completed_global_step", -1)) == 23
        ),
        "actor_critic_optimizer_finite": learner["all_finite"],
        "actor_optimizer_state_present": bool(policy._adam_m and policy._adam_v),
        "critic_optimizer_state_present": bool(critic._adam_m and critic._adam_v),
        "rng_states_present": all(
            key in state
            for key in ("policy_rng_state", "numpy_rng_state", "python_rng_state")
        ),
        "policy_rng_finite_present": bool(policy_rng.bit_generator.state),
        "environment_state_present": isinstance(snapshot, dict),
        "environment_semantic_hash_exact": (
            stored_semantic_hash
            == loaded_semantic_hash
            == EXPECTED_ENVIRONMENT_SEMANTIC_HASH
        ),
        "scheduler_calibration_present": all(
            key in scheduler_saved for key in CALIBRATION_FIELDS
        ),
        "scheduler_calibration_restored": (
            scheduler_calibration_hash(scheduler_saved)
            == scheduler_calibration_hash(continuation["scheduler_state"])
        ),
        "identity_basis_exact": (
            full_covariance_sensing_first_hbf_config().m4_stage2_parameterization
            == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
            and provenance.get("production_basis")
            == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
        "identity_m4_hash_exact": (
            runtime["effective_hbf_algorithm_hash"]
            == metadata.get("effective_hbf_algorithm_hash")
            == EXPECTED_M4_HASH
        ),
        "identity_m4_schema_exact": (
            runtime["hbf_algorithm_hash_schema"]
            == metadata.get("hbf_algorithm_hash_schema")
            == EXPECTED_M4_SCHEMA
        ),
        "realized_gap_schema_exact": (
            runtime["realized_gap_schema_version"]
            == metadata.get("realized_gap_schema_version")
            == EXPECTED_GAP_SCHEMA
        ),
        "no_v7_or_whitened_translation": (
            provenance.get("production_basis")
            == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
            and metadata.get("hbf_algorithm_hash_schema") != "mode_specific_v7"
        ),
        "no_stale_rollout_reusable": (
            len(rollout) == 0
            and int(metadata.get("rollout_size", -1)) == 0
            and provenance.get("rollout_consumed_exactly_once") is True
        ),
        "update_7_not_previously_authorized": (
            provenance.get("update_7_authorized") is False
        ),
    }
    return {
        "schema_version": "identity_v8_checkpoint006_explicit_audit_v1",
        "directory": str(paths.metadata.parent.resolve()),
        "file_hashes": file_hashes,
        "actor_counter": policy.optimizer_step,
        "critic_counter": critic.optimizer_step,
        "rollout_size": len(rollout),
        "rollout_total_consumed": rollout.total_consumed,
        "learner_state": learner,
        "policy_rng_hash": value_hash(policy_rng.bit_generator.state),
        "environment_snapshot_semantic_hashes": {
            "required": EXPECTED_ENVIRONMENT_SEMANTIC_HASH,
            "stored": stored_semantic_hash,
            "loaded": loaded_semantic_hash,
        },
        "scheduler_calibration_hash": scheduler_calibration_hash(
            continuation["scheduler_state"]
        ),
        "runtime_identity": runtime,
        "checkpoint_provenance": provenance,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def validate_cached_baseline() -> dict[str, Any]:
    summary_blob_ok, summary_blob_expected, summary_blob_actual = git_blob_matches(
        SOURCE_COMMIT,
        TRACKED_BASELINE_SUMMARY,
    )
    report_blob_ok, report_blob_expected, report_blob_actual = git_blob_matches(
        SOURCE_COMMIT,
        TRACKED_BASELINE_REPORT,
    )
    summary = json.loads(TRACKED_BASELINE_SUMMARY.read_text(encoding="utf-8"))
    worker = json.loads(SOURCE_BASELINE_WORKER.read_text(encoding="utf-8"))
    rows = worker.get("post_update_frozen_rows", [])
    action_rows = worker.get("post_update_action_rows", [])
    ids = [int(row.get("evaluation_state_id", -1)) for row in rows]
    row_by_id = {int(row["evaluation_state_id"]): row for row in rows}
    comparison_by_id = {
        int(row["evaluation_state_id"]): row
        for row in summary.get("pre_post_frozen_comparison", [])
    }
    required_row_fields = {
        "deterministic_policy_action",
        "deterministic_policy_action_hash",
        "projected_placement_hash",
        "final_reward",
        "sensing_utility",
        "mean_communication_rate_bps",
        "q_abs_by_target_by_interval",
        "q_rel_by_target_by_interval",
        "fairness_deficit_by_interval",
        "fairness_penalty_by_interval",
        "identity_v8_interval_gate",
        "gate_checks",
        "hbf_interval_audit",
        "actual_hbf_power_w",
        "raw_power_w",
    }
    rows_complete = bool(rows) and all(
        required_row_fields.issubset(row) for row in rows
    )
    physical_checks = bool(rows) and all(
        row.get("evaluation_valid") is True
        and row.get("identity_v8_interval_gate", {}).get("all_checks_pass") is True
        and all(row.get("gate_checks", {}).values())
        for row in rows
    )
    cross_match = all(
        state_id in row_by_id
        and state_id in comparison_by_id
        and row_by_id[state_id]["observation_hash"]
        == EXPECTED_OBSERVATION_HASHES[state_id]
        and np.isclose(
            float(row_by_id[state_id]["final_reward"]),
            EXPECTED_BASELINE_REWARDS[state_id],
            rtol=0.0,
            atol=1.0e-15,
        )
        and np.isclose(
            float(comparison_by_id[state_id]["reward_post"]),
            EXPECTED_BASELINE_REWARDS[state_id],
            rtol=0.0,
            atol=1.0e-15,
        )
        for state_id in EXPECTED_PANEL_IDS
    )
    tracked_checkpoint = summary.get("checkpoint_006", {})
    checks = {
        "tracked_summary_blob_exact": summary_blob_ok,
        "tracked_report_blob_exact": report_blob_ok,
        "tracked_classification_pass": (
            summary.get("primary_classification") == "PASS_IDENTITY_UPDATE6"
            and summary.get("all_closeout_checks_pass") is True
        ),
        "tracked_checkpoint_hashes_exact": (
            tracked_checkpoint.get("file_hashes") == EXPECTED_SOURCE_HASHES
        ),
        "tracked_semantic_hash_exact": (
            tracked_checkpoint.get("environment_snapshot_semantic_hashes", {}).get(
                "expected"
            )
            == EXPECTED_ENVIRONMENT_SEMANTIC_HASH
        ),
        "worker_full_evidence_present": SOURCE_BASELINE_WORKER.is_file(),
        "worker_all_checks_pass": worker.get("all_checks_pass") is True,
        "panel_order_exact": ids == list(EXPECTED_PANEL_IDS),
        "all_rows_complete": rows_complete,
        "all_actions_present": (
            len(action_rows) == 4
            and [int(row["evaluation_state_id"]) for row in action_rows]
            == list(EXPECTED_PANEL_IDS)
        ),
        "tracked_worker_evidence_cross_matches": cross_match,
        "all_physical_hbf_checks_pass": physical_checks,
        "identity_v8_every_interval": all(
            row.get("identity_v8_interval_gate", {}).get("all_checks_pass") is True
            for row in rows
        ),
    }
    evidence_hash = semantic_value_sha256(
        {
            "source_commit": SOURCE_COMMIT,
            "checkpoint_hashes": EXPECTED_SOURCE_HASHES,
            "summary_blob": summary_blob_actual,
            "report_blob": report_blob_actual,
            "worker_file_sha256": file_sha256(SOURCE_BASELINE_WORKER),
            "ordered_rows": rows,
            "ordered_actions": action_rows,
        }
    )
    compact_rows = [
        {
            "evaluation_state_id": int(row["evaluation_state_id"]),
            "observation_hash": row["observation_hash"],
            "action_hash": row["deterministic_policy_action_hash"],
            "placement_hash": row["projected_placement_hash"],
            "reward": float(row["final_reward"]),
            "sensing_utility": float(row["sensing_utility"]),
            "mean_communication_rate_bps": float(
                row["mean_communication_rate_bps"]
            ),
            "q_abs_by_target_by_interval": row[
                "q_abs_by_target_by_interval"
            ],
            "q_rel_by_target_by_interval": row[
                "q_rel_by_target_by_interval"
            ],
            "fairness_deficit_by_interval": row[
                "fairness_deficit_by_interval"
            ],
            "fairness_penalty_by_interval": row[
                "fairness_penalty_by_interval"
            ],
            "evaluation_valid": bool(row["evaluation_valid"]),
        }
        for row in rows
    ]
    return {
        "schema_version": "identity_update7_cached_update6_baseline_v1",
        "source_commit": SOURCE_COMMIT,
        "source_checkpoint_hashes": EXPECTED_SOURCE_HASHES,
        "summary_blob": {
            "expected": summary_blob_expected,
            "actual": summary_blob_actual,
        },
        "report_blob": {
            "expected": report_blob_expected,
            "actual": report_blob_actual,
        },
        "worker_file": str(SOURCE_BASELINE_WORKER.resolve()),
        "worker_file_sha256": file_sha256(SOURCE_BASELINE_WORKER),
        "cache_evidence_hash": evidence_hash,
        "physical_pre_panel_rerun_count": 0,
        "pre_panel_evidence_reused_read_only": True,
        "rows": compact_rows,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def critic_calibration_audit(
    predictions_before: Iterable[float],
    returns: Iterable[float],
    predictions_after: Iterable[float],
) -> dict[str, Any]:
    before = np.asarray(list(predictions_before), dtype=float)
    targets = np.asarray(list(returns), dtype=float)
    after = np.asarray(list(predictions_after), dtype=float)
    if before.shape != targets.shape or after.shape != targets.shape:
        raise ValueError("critic calibration arrays must have identical shapes")
    if not before.size or not all(
        np.all(np.isfinite(value)) for value in (before, targets, after)
    ):
        raise ValueError("critic calibration arrays must be finite and nonempty")
    pre_error = before - targets
    post_error = after - targets
    target_variance = float(np.var(targets))
    explained_before = (
        None
        if target_variance <= 1.0e-15
        else float(1.0 - np.var(pre_error) / target_variance)
    )
    explained_after = (
        None
        if target_variance <= 1.0e-15
        else float(1.0 - np.var(post_error) / target_variance)
    )
    pre_mse = float(np.mean(pre_error**2))
    post_mse = float(np.mean(post_error**2))
    rows = []
    for index, (old, new, target) in enumerate(zip(before, after, targets)):
        change = float(new - old)
        rows.append(
            {
                "rollout_index": index,
                "target_return": float(target),
                "prediction_before": float(old),
                "prediction_after": float(new),
                "absolute_value_change": abs(change),
                "relative_value_change": abs(change) / max(abs(float(old)), 1.0e-12),
            }
        )
    ratio = post_mse / max(pre_mse, 1.0e-30)
    return {
        "pre_mse": pre_mse,
        "post_mse": post_mse,
        "post_to_pre_mse_ratio": ratio,
        "pre_mae": float(np.mean(np.abs(pre_error))),
        "post_mae": float(np.mean(np.abs(post_error))),
        "pre_explained_variance": explained_before,
        "post_explained_variance": explained_after,
        "rows": rows,
        "threshold": PERSISTENCE_THRESHOLDS[
            "critic_post_to_pre_mse_ratio"
        ],
        "passed": bool(
            np.isfinite(ratio)
            and ratio
            <= PERSISTENCE_THRESHOLDS["critic_post_to_pre_mse_ratio"]
        ),
    }


def augment_policy_diagnostics(
    diagnostics: dict[str, Any],
    before_rows: Iterable[dict[str, Any]],
    after_rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    before_by_hash = {row["observation_hash"]: row for row in before_rows}
    after_by_hash = {row["observation_hash"]: row for row in after_rows}
    flips = []
    for row in diagnostics["rows"]:
        old = before_by_hash[row["observation_hash"]]
        new = after_by_hash[row["observation_hash"]]
        row.update(
            {
                "stay_logit_before": float(old["stay_logit"]),
                "stay_logit_after": float(new["stay_logit"]),
                "stay_probability_before": float(old["stay_probability"]),
                "stay_probability_after": float(new["stay_probability"]),
                "stay_probability_distance_from_half_before": abs(
                    float(old["stay_probability"]) - 0.5
                ),
                "stay_probability_distance_from_half_after": abs(
                    float(new["stay_probability"]) - 0.5
                ),
                "stay_threshold_margin_before": (
                    float(old["stay_probability"]) - 0.5
                ),
                "stay_threshold_margin_after": (
                    float(new["stay_probability"]) - 0.5
                ),
            }
        )
        if row["deterministic_stay_changed"]:
            flips.append(
                {
                    "label": row["label"],
                    "state_id": row.get("state_id"),
                    "probability_before": row["stay_probability_before"],
                    "probability_after": row["stay_probability_after"],
                    "threshold_margin_before": row[
                        "stay_threshold_margin_before"
                    ],
                    "threshold_margin_after": row[
                        "stay_threshold_margin_after"
                    ],
                }
            )
    diagnostics["maximum_state_combined_active_head_kl"] = float(
        max(
            row["combined_active_head_kl_old_to_new"]
            for row in diagnostics["rows"]
        )
    )
    diagnostics["maximum_critic_value_relative_change"] = float(
        max(row["critic_value_relative_change"] for row in diagnostics["rows"])
    )
    diagnostics["deterministic_stay_flip_count"] = len(flips)
    diagnostics["deterministic_stay_flips"] = flips
    return diagnostics


def persistence_gate(
    grouped_deltas: Iterable[dict[str, Any]],
    rollout_diagnostics: dict[str, Any],
    frozen_diagnostics: dict[str, Any],
    calibration: dict[str, Any],
) -> dict[str, Any]:
    groups = {row["group"]: row for row in grouped_deltas}
    checks = {
        "all_grouped_relative_deltas_finite": all(
            row["finite"]
            and np.isfinite(float(row["relative_parameter_delta_l2"]))
            for row in groups.values()
        ),
        "full_actor_relative_delta": (
            groups["full_actor"]["relative_parameter_delta_l2"]
            <= PERSISTENCE_THRESHOLDS["full_actor_relative_delta"]
        ),
        "full_critic_relative_delta": (
            groups["full_critic"]["relative_parameter_delta_l2"]
            <= PERSISTENCE_THRESHOLDS["full_critic_relative_delta"]
        ),
        "position_trunk_relative_delta": (
            groups["position_trunk"]["relative_parameter_delta_l2"]
            <= PERSISTENCE_THRESHOLDS["position_trunk_relative_delta"]
        ),
        "rollout_mean_combined_kl": (
            rollout_diagnostics["mean_combined_active_head_kl_old_to_new"]
            <= PERSISTENCE_THRESHOLDS["rollout_mean_combined_kl"]
        ),
        "frozen_mean_combined_kl": (
            frozen_diagnostics["mean_combined_active_head_kl_old_to_new"]
            <= PERSISTENCE_THRESHOLDS["frozen_mean_combined_kl"]
        ),
        "frozen_max_state_combined_kl": (
            frozen_diagnostics["maximum_state_combined_active_head_kl"]
            <= PERSISTENCE_THRESHOLDS["frozen_max_state_combined_kl"]
        ),
        "rollout_mean_relative_value_drift": (
            rollout_diagnostics["mean_critic_value_relative_change"]
            <= PERSISTENCE_THRESHOLDS[
                "rollout_mean_relative_value_drift"
            ]
        ),
        "frozen_mean_relative_value_drift": (
            frozen_diagnostics["mean_critic_value_relative_change"]
            <= PERSISTENCE_THRESHOLDS[
                "frozen_mean_relative_value_drift"
            ]
        ),
        "frozen_max_relative_value_drift": (
            frozen_diagnostics["maximum_critic_value_relative_change"]
            <= PERSISTENCE_THRESHOLDS["frozen_max_relative_value_drift"]
        ),
        "critic_calibration": calibration["passed"],
    }
    return {
        "thresholds": PERSISTENCE_THRESHOLDS,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def runtime_microprofile(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    breakdowns = [
        row.get("runtime_breakdown", {})
        for row in rows
        if isinstance(row.get("runtime_breakdown"), dict)
    ]

    def total(name: str) -> float:
        return float(sum(float(row.get(name, 0.0)) for row in breakdowns))

    reduced_parent = sum(
        total(name)
        for name in (
            "predecision_qos_fd_seconds",
            "reduced_fd_seconds",
            "fixed_reference_fd_seconds",
        )
    )
    reduced_names = (
        "matrix_tensor_assembly_seconds",
        "decomposition_factorization_seconds",
        "per_rb_solve_search_seconds",
        "candidate_scoring_seconds",
        "reconstruction_postcheck_seconds",
        "python_orchestration_allocation_seconds",
        "unattributed_seconds",
    )
    reduced = {
        name: total(f"reduced_fd_{name}") for name in reduced_names
    }
    switching_parent = total("switching_service_protocol_seconds")
    switching_names = (
        "switch_decision_construction_seconds",
        "switch_cost_time_evaluation_seconds",
        "service_queue_update_seconds",
        "stage2_solve_seconds",
        "state_mutation_seconds",
        "protocol_postcheck_seconds",
        "python_orchestration_serialization_seconds",
        "unattributed_seconds",
    )
    switching = {
        name: total(f"switching_service_{name}") for name in switching_names
    }
    reduced_instrumented_child = float(sum(reduced.values()))
    reduced_outer_orchestration = max(
        reduced_parent - reduced_instrumented_child,
        0.0,
    )
    reduced["python_orchestration_allocation_seconds"] += (
        reduced_outer_orchestration
    )
    reduced_child = float(sum(reduced.values()))
    switching_child = float(sum(switching.values()))
    tolerance = 1.0e-6
    checks = {
        "rows_present": bool(breakdowns),
        "all_timers_finite_nonnegative": all(
            np.isfinite(value) and value >= 0.0
            for value in (
                reduced_parent,
                switching_parent,
                *reduced.values(),
                *switching.values(),
            )
        ),
        "reduced_children_within_parent": (
            reduced_child <= reduced_parent + tolerance
        ),
        "switching_children_within_parent": (
            switching_child <= switching_parent + tolerance
        ),
        "reduced_accounted_fraction_one": (
            reduced_parent <= tolerance
            or abs(reduced_child / reduced_parent - 1.0) <= 1.0e-6
        ),
        "switching_accounted_fraction_one": (
            switching_parent <= tolerance
            or abs(switching_child / switching_parent - 1.0) <= 1.0e-6
        ),
    }
    return {
        "reduced_fd": {
            "parent_seconds": reduced_parent,
            "children": reduced,
            "child_sum_seconds": reduced_child,
            "accounted_fraction": (
                1.0 if reduced_parent <= tolerance else reduced_child / reduced_parent
            ),
            "candidate_scoring_status": "NOT_PRESENT",
        },
        "switching_service": {
            "parent_seconds": switching_parent,
            "children": switching,
            "child_sum_seconds": switching_child,
            "accounted_fraction": (
                1.0
                if switching_parent <= tolerance
                else switching_child / switching_parent
            ),
            "switch_cost_time_evaluation_status": (
                "OUTSIDE_EXISTING_SWITCHING_SERVICE_PARENT"
            ),
        },
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def solver_native_residual_summary(
    advisories: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    fields = (
        "solver_primal_residual",
        "solver_dual_residual",
        "solver_absolute_gap",
        "solver_relative_gap",
    )
    rows = list(advisories)
    output: dict[str, Any] = {}
    for field in fields:
        exposed = [
            float(row[field])
            for row in rows
            if isinstance(row.get(field), (int, float))
            and np.isfinite(float(row[field]))
        ]
        output[field] = {
            "exposed_count": len(exposed),
            "not_exposed_count": sum(
                row.get(field, "NOT_EXPOSED") == "NOT_EXPOSED"
                for row in rows
            ),
            "minimum": None if not exposed else min(exposed),
            "mean": None if not exposed else float(np.mean(exposed)),
            "maximum": None if not exposed else max(exposed),
        }
    output["solver_call_count"] = len(rows)
    output["native_termination_statuses"] = sorted(
        {
            str(row.get("solver_native_termination_status", "NOT_EXPOSED"))
            for row in rows
        }
    )
    output["values_inferred"] = False
    return output


def transaction_payload_hash(package: dict[str, Any]) -> str:
    return semantic_value_sha256(
        {
            "source_checkpoint": package["source_checkpoint"],
            "source_checkpoint_hashes": package["source_checkpoint_hashes"],
            "source_policy_hash": package["source_policy_hash"],
            "source_critic_hash": package["source_critic_hash"],
            "rollout_state": package["rollout_state"],
            "post_rollout_environment_snapshot": package[
                "post_rollout_environment_snapshot"
            ],
            "policy_rng_state": package["policy_rng_state"],
            "numpy_rng_state": package["numpy_rng_state"],
            "python_rng_state": package["python_rng_state"],
            "transition_hashes": package["transition_hashes"],
            "transition_steps": package["transition_steps"],
            "frozen_observation_hashes": [
                row["observation_hash"]
                for row in package["frozen_observations"]
            ],
            "progression": package["progression"],
        }
    )


def _post_comparison(
    baseline_rows: Iterable[dict[str, Any]],
    post_rows: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    baseline = {
        int(row["evaluation_state_id"]): row for row in baseline_rows
    }
    output = []
    for post in post_rows:
        state_id = int(post["evaluation_state_id"])
        pre = baseline[state_id]
        output.append(
            {
                "evaluation_state_id": state_id,
                "observation_hash_pre": pre["observation_hash"],
                "observation_hash_post": post["observation_hash"],
                "action_hash_pre": pre["deterministic_policy_action_hash"],
                "action_hash_post": post["deterministic_policy_action_hash"],
                "placement_hash_pre": pre["projected_placement_hash"],
                "placement_hash_post": post["projected_placement_hash"],
                "reward_pre": float(pre["final_reward"]),
                "reward_post": float(post["final_reward"]),
                "reward_change": float(post["final_reward"])
                - float(pre["final_reward"]),
                "sensing_utility_pre": float(pre["sensing_utility"]),
                "sensing_utility_post": float(post["sensing_utility"]),
                "mean_communication_rate_bps_pre": float(
                    pre["mean_communication_rate_bps"]
                ),
                "mean_communication_rate_bps_post": float(
                    post["mean_communication_rate_bps"]
                ),
                "fairness_deficit_pre": pre[
                    "fairness_deficit_by_interval"
                ],
                "fairness_deficit_post": post[
                    "fairness_deficit_by_interval"
                ],
                "fairness_penalty_pre": pre[
                    "fairness_penalty_by_interval"
                ],
                "fairness_penalty_post": post[
                    "fairness_penalty_by_interval"
                ],
                "pre_valid": bool(pre["evaluation_valid"]),
                "post_valid": bool(post["evaluation_valid"]),
            }
        )
    return output


def render_local_report(summary: dict[str, Any]) -> str:
    worker = summary.get("transaction_worker", {})
    optimizer = worker.get("optimizer", {})
    return f"""# Identity-v8 Layer-1 Update 7 smoke

Primary classification: **{summary["primary_classification"]}**

Source commit: `{SOURCE_COMMIT}`

Source checkpoint: `{SOURCE_CHECKPOINT}`

Cached pre-panel evidence was reused read-only. Physical pre-panel reruns:
`{summary.get("cached_pre_panel", {}).get("physical_pre_panel_rerun_count")}`.

The run collected `{summary.get("fresh_transition_count", 0)}` fresh
transitions. The transactional worker executed critic/actor steps
`{worker.get("critic_steps_executed", 0)}` /
`{worker.get("actor_steps_executed", 0)}` and saved checkpoint 007 only after
the fixed persistence gates passed.

## Optimizer

- Actor / critic loss: `{optimizer.get("actor_loss")}` /
  `{optimizer.get("critic_loss")}`
- Counters: actor `{optimizer.get("actor_counter_before")} -> {optimizer.get("actor_counter_after")}`;
  critic `{optimizer.get("critic_counter_before")} -> {optimizer.get("critic_counter_after")}`

## Limits

- Update 8 was not attempted.
- This one-update stability smoke does not establish convergence or policy
  improvement.
"""


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {run_dir}")
    validate_source_checkpoint_path(SOURCE_CHECKPOINT)
    source_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    started_utc = utc_now()
    classification = "FAIL_NUMERICAL_OR_SAFETY"
    stop_reason = "Update 7 did not reach guarded completion"
    stage = "git_preflight"
    recorder = Stage2CanonicalRecorder()
    recorder.install()

    git_preflight: dict[str, Any] = {}
    source_audit: dict[str, Any] = {}
    source_identity: dict[str, Any] = {}
    cached_baseline: dict[str, Any] = {}
    panel_manifest: dict[str, Any] = {}
    transition_rows: list[dict[str, Any]] = []
    transition_hashes: list[str] = []
    rollout_advisories: list[dict[str, Any]] = []
    rollout_phases: list[dict[str, Any]] = []
    rollout_actions: list[dict[str, Any]] = []
    fairness_rows: list[dict[str, Any]] = []
    integrity: dict[str, Any] = {}
    transaction_worker: dict[str, Any] = {}
    fresh_reload: dict[str, Any] = {}
    solver_audit: dict[str, Any] = {}
    residual_audit: dict[str, Any] = {}
    microprofile: dict[str, Any] = {}
    fairness_audit: dict[str, Any] = {}
    failure: dict[str, Any] = {}
    checkpoint_dir: Path | None = None
    source_after: dict[str, Any] = {}
    update8_attempted = False

    atomic_write_json(
        run_dir / "run_manifest.json",
        {
            "schema_version": "identity_stage2_update7_manifest_v1",
            "source_commit": SOURCE_COMMIT,
            "source_branch": SOURCE_BRANCH,
            "output_branch": OUTPUT_BRANCH,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_hashes": EXPECTED_SOURCE_HASHES,
            "output_directory": str(run_dir),
            "authorized_updates": [7],
            "update_8_authorized": False,
            "required_fresh_transitions": 4,
            "required_global_steps": [24, 25, 26, 27],
            "production_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            "M4_hash": EXPECTED_M4_HASH,
            "M4_schema": EXPECTED_M4_SCHEMA,
            "realized_gap_schema": EXPECTED_GAP_SCHEMA,
            "cached_pre_panel_required": True,
            "physical_pre_panel_rerun_authorized": False,
        },
    )
    atomic_write_json(run_dir / "checkpoint006_before.json", source_before)

    try:
        git_preflight = git_preflight_audit(
            args.verified_remote_source_hash
        )
        atomic_write_json(run_dir / "git_preflight.json", git_preflight)
        if not git_preflight["all_checks_pass"]:
            classification = "FAIL_GIT_PREFLIGHT"
            raise RuntimeError("Git preflight failed")

        stage = "source_checkpoint_audit"
        seed_status = seed_everything(SEED)
        config = load_continuous_stage1_config(
            DEFAULT_CONTINUOUS_CONFIG,
            seed=SEED,
        )
        encoder = PermutationAwareTopStateEncoder(config)
        contract = TrainerContract()
        source_identity = collect_source_implementation_hashes(
            ROOT,
            critical_files=(
                *CRITICAL_IMPLEMENTATION_FILES,
                "core/solver_advisory.py",
                "solvers/fd_reduced_sdp.py",
                "envs/protocol_env.py",
                "diagnostics/soft_fairness_updates_005_006.py",
                "diagnostics/identity_stage2_update7.py",
                "diagnostics/identity_stage2_update7_transaction_worker.py",
                "diagnostics/identity_stage2_update7_reload_worker.py",
            ),
        )
        atomic_write_json(
            run_dir / "source_implementation_hashes.json",
            source_identity,
        )
        paths006 = source_checkpoint_paths()
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            state,
        ) = shared.independently_reload(
            paths006,
            config,
            encoder,
            contract,
        )
        source_audit = audit_source_checkpoint(
            paths006,
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            state,
        )
        atomic_write_json(
            run_dir / "checkpoint_006_explicit_identity_audit.json",
            source_audit,
        )
        if not source_audit["all_checks_pass"]:
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("explicit checkpoint_006 provenance failed")

        stage = "cached_frozen_baseline"
        cached_baseline = validate_cached_baseline()
        atomic_write_json(
            run_dir / "cached_checkpoint006_pre_panel_audit.json",
            cached_baseline,
        )
        if not cached_baseline["all_checks_pass"]:
            classification = "FAIL_FROZEN_BASELINE_PROVENANCE"
            raise RuntimeError("cached Update 6 frozen baseline failed")
        cached_worker = json.loads(
            SOURCE_BASELINE_WORKER.read_text(encoding="utf-8")
        )
        cached_pre_rows = cached_worker["post_update_frozen_rows"]
        cached_pre_advisories = cached_worker["post_update_advisories"]
        cached_pre_phases = cached_worker["post_update_phase_rows"]
        cached_pre_actions = cached_worker["post_update_action_rows"]

        expected_provenance = transition_provenance(config, env)
        validate_transition_provenance(
            expected_provenance,
            expected_provenance,
        )
        frozen, panel_manifest = prepare_frozen_panel(config, env)
        panel_manifest = {
            **panel_manifest,
            "schema_version": "identity_update7_cached_frozen_panel_v1",
            "cached_pre_panel_evidence_hash": cached_baseline[
                "cache_evidence_hash"
            ],
            "physical_pre_panel_rerun_count": 0,
        }
        if panel_manifest["ordered_state_ids"] != list(EXPECTED_PANEL_IDS):
            classification = "FAIL_FROZEN_BASELINE_PROVENANCE"
            raise RuntimeError("frozen panel order differs from Update 6")
        frozen_observations = build_frozen_observations(
            config,
            encoder,
            frozen,
            panel_manifest["ordered_state_ids"],
        )
        panel_manifest["observation_hashes"] = [
            {
                "state_id": int(row["state_id"]),
                "label": row["label"],
                "observation_hash": row["observation_hash"],
            }
            for row in frozen_observations
        ]
        if any(
            row["observation_hash"]
            != EXPECTED_OBSERVATION_HASHES[int(row["state_id"])]
            for row in frozen_observations
        ):
            classification = "FAIL_FROZEN_BASELINE_PROVENANCE"
            raise RuntimeError("frozen observation hash differs from cache")
        frozen_before = learner_observation_snapshot(
            policy,
            critic,
            frozen_observations,
        )
        cached_frozen_learner = cached_worker[
            "post_update_frozen_observation_snapshots"
        ]
        if canonical_learner_snapshot_hash(
            frozen_before
        ) != canonical_learner_snapshot_hash(cached_frozen_learner):
            classification = "FAIL_FROZEN_BASELINE_PROVENANCE"
            raise RuntimeError("cached learner baseline differs from checkpoint_006")
        atomic_write_json(
            run_dir / "frozen_panel_manifest.json",
            panel_manifest,
        )
        atomic_write_json(
            run_dir / "frozen_learner_snapshot_before_update7.json",
            frozen_before,
        )

        stage = "fresh_update7_rollout"
        prior_hashes, prior_hash_sources = historical_transition_hashes()
        global_step = int(metadata["next_global_step"])
        episode_index = int(metadata["next_episode_index"])
        episode_step = int(metadata["next_slow_step_index"])
        current_mode = str(
            metadata.get("initial_placement_mode", "compact_left")
        )
        collection_before = capture_learner_state(
            policy,
            critic,
            config,
            rollout,
        )
        source_policy_hash = collection_before["actor_parameter_hash"]
        source_critic_hash = collection_before["critic_parameter_hash"]
        source_training_hashes = capture_training_hashes(policy, critic)
        rollout_started = time.perf_counter()
        for transition_index in range(ROLLOUT_STEPS):
            marker = len(recorder.records)
            pre_context = {
                "update": 7,
                "transition_index": transition_index,
                "transition_offset": transition_index,
                "global_step": global_step,
                "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
                "source_checkpoint_hashes": EXPECTED_SOURCE_HASHES,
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
                "schema_version": "identity_update7_failure_manifest_v1",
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
                        update_index=7,
                        transition_offset=transition_index,
                        episode_index=episode_index,
                        episode_step=episode_step,
                        global_step=global_step,
                    )
                )
                attach_canonical_identity(exported, recorder.since(marker))
                captured = list(exported.pop("warning_records", []))
                solver_records = list(
                    exported.pop("solver_advisory_records", [])
                )
                interval_fairness = fairness_rows_from_records(
                    env.last_fast_records,
                    source="fresh_identity_update7_rollout",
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
                        slot_time=float(
                            config.pilot_time + config.data_time
                        ),
                        top_sensing_weight=float(
                            config.top_reward_sensing_weight
                        ),
                    )
                )
                advisories = shared.build_solver_advisory_rows(
                    env.last_fast_records,
                    captured,
                    update=7,
                    transition=transition_index,
                    source="fresh_identity_update7_rollout",
                    global_step=global_step,
                    solver_advisory_records=solver_records,
                )
                hard_gate = shared.validate_collected_transition(
                    exported,
                    interval_fairness,
                    advisories,
                )
                identity_gate = exported["identity_v8_interval_gate"]
                combined_gate = {
                    **hard_gate,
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
                        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
                        "source_checkpoint_hashes": EXPECTED_SOURCE_HASHES,
                        "source_policy_hash": source_policy_hash,
                        "source_critic_hash": source_critic_hash,
                        "checkpoint_policy_version": 6,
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
                    / f"update_007_transition_{transition_index:03d}.pkl"
                )
                atomic_write_pickle(package_path, package)
                atomic_write_json(
                    package_path.with_suffix(".json"),
                    shared.compact_transition_package(
                        package,
                        package_path,
                    ),
                )
                exported["transition_package"] = relative_path(package_path)
                if not combined_gate["all_checks_pass"]:
                    if not identity_gate["all_checks_pass"]:
                        classification = "FAIL_IDENTITY_CONTRACT"
                    raise RuntimeError(
                        f"transition {transition_index} failed a hard gate"
                    )
            except Exception:
                atomic_write_json(
                    run_dir
                    / "transition_packages"
                    / (
                        f"update_007_transition_{transition_index:03d}"
                        "_failure_context.json"
                    ),
                    {
                        "pre_context": pre_context,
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
            rollout_advisories.extend(advisories)
            rollout_phases.extend(phase_rows)
            rollout_actions.append(action_row)
            fairness_rows.extend(interval_fairness)
            atomic_write_json(
                run_dir / "rollout_transitions_update_007.json",
                transition_rows,
            )
            write_csv(
                run_dir / "rollout_transitions_update_007.csv",
                transition_rows,
            )
            global_step += 1
            episode_step += 1
            if bool(transition["truncated"]):
                episode_index += 1
                episode_step = 0
        rollout_seconds = time.perf_counter() - rollout_started

        integrity = shared.validate_on_policy_batch(
            7,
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
                "sampled_actions_exactly_four": len(transition_rows) == 4,
                "rollout_entries_exactly_four": len(rollout) == 4,
                "global_steps_exactly_24_through_27": [
                    int(row["global_step"]) for row in transition_rows
                ]
                == [24, 25, 26, 27],
                "all_from_explicit_checkpoint006": all(
                    row["source_checkpoint"]
                    == str(SOURCE_CHECKPOINT.resolve())
                    for row in transition_rows
                ),
                "single_checkpoint_policy_version": {
                    row["checkpoint_policy_version"]
                    for row in transition_rows
                }
                == {6},
                "all_fast_intervals_identity_v8": all(
                    row["identity_v8_interval_gate"]["all_checks_pass"]
                    for row in transition_rows
                ),
                "total_consumed_before_update_24": (
                    rollout.total_consumed == 24
                ),
                "discarded_actions_zero": True,
                "replacement_actions_zero": True,
                "reused_actions_zero": True,
                "mixed_policy_versions_zero": True,
                "duration_semantics_preserved": all(
                    row["executed_duration"] == EXECUTED_DURATION
                    and row["duration_head_policy_gradient_masked"] is True
                    for row in transition_rows
                ),
                "policy_critic_unchanged_during_collection": (
                    capture_training_hashes(policy, critic)
                    == source_training_hashes
                ),
            }
        )
        integrity["all_checks_pass"] = all(
            integrity["checks"].values()
        )
        atomic_write_json(
            run_dir / "on_policy_integrity_gate_update_007.json",
            integrity,
        )
        if not integrity["all_checks_pass"]:
            classification = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("Update 7 on-policy integrity gate failed")

        rollout_observation_rows = rollout_observations(
            rollout.transitions,
            config,
        )
        rollout_before = learner_observation_snapshot(
            policy,
            critic,
            rollout_observation_rows,
        )
        if not all(row["all_finite"] for row in rollout_before):
            raise RuntimeError("nonfinite rollout learner snapshot")
        progression = {
            "current_episode_index": max(
                episode_index - int(episode_step == 0),
                0,
            ),
            "next_episode_index": episode_index,
            "current_slow_step_index": (
                EPISODE_STEPS - 1 if episode_step == 0 else episode_step - 1
            ),
            "next_slow_step_index": episode_step,
            "episode_complete": episode_step == 0,
            "initial_placement_mode": current_mode,
        }
        transaction_package = {
            "schema_version": "identity_update7_transaction_v1",
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_hashes": EXPECTED_SOURCE_HASHES,
            "source_policy_hash": source_policy_hash,
            "source_critic_hash": source_critic_hash,
            "source_training_hashes": source_training_hashes,
            "rollout_state": copy.deepcopy(rollout.state_dict()),
            "post_rollout_environment_snapshot": copy.deepcopy(
                env.get_full_snapshot()
            ),
            "policy_rng_state": copy.deepcopy(
                policy_rng.bit_generator.state
            ),
            "numpy_rng_state": copy.deepcopy(np.random.get_state()),
            "python_rng_state": copy.deepcopy(random.getstate()),
            "transition_hashes": transition_hashes,
            "transition_steps": [24, 25, 26, 27],
            "transition_rows": transition_rows,
            "rollout_observation_hashes": [
                row["observation_hash"] for row in rollout_observation_rows
            ],
            "rollout_learner_snapshot_hash": value_hash(rollout_before),
            "frozen_panel": panel_manifest,
            "frozen_observations": frozen_observations,
            "frozen_learner_snapshot_hash": value_hash(frozen_before),
            "progression": progression,
            "implementation_identity": compact_source_identity(
                source_identity
            ),
            "cached_baseline_evidence_hash": cached_baseline[
                "cache_evidence_hash"
            ],
        }
        transaction_package["transaction_hash"] = transaction_payload_hash(
            transaction_package
        )
        transaction_path = run_dir / "update7_transaction.pkl"
        atomic_write_pickle(transaction_path, transaction_package)
        atomic_write_json(
            run_dir / "update7_transaction_manifest.json",
            {
                "schema_version": transaction_package["schema_version"],
                "transaction_hash": transaction_package["transaction_hash"],
                "source_checkpoint": transaction_package[
                    "source_checkpoint"
                ],
                "source_checkpoint_hashes": EXPECTED_SOURCE_HASHES,
                "transition_hashes": transition_hashes,
                "transition_steps": [24, 25, 26, 27],
                "rollout_size": len(rollout),
                "rollout_total_consumed": rollout.total_consumed,
                "full_transaction_package": str(transaction_path.resolve()),
            },
        )

        stage = "transactional_update7"
        checkpoint_dir = run_dir / "checkpoint_007"
        validate_checkpoint007_destination(checkpoint_dir)
        transaction_output = run_dir / "transaction_worker_result.json"
        expected_output = run_dir / "checkpoint_007_expected_identity.json"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "diagnostics.identity_stage2_update7_transaction_worker",
                "--transaction",
                str(transaction_path),
                "--checkpoint-dir",
                str(checkpoint_dir),
                "--expected-output",
                str(expected_output),
                "--output",
                str(transaction_output),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        atomic_write_text(
            run_dir / "transaction_worker.stdout.log",
            completed.stdout,
        )
        atomic_write_text(
            run_dir / "transaction_worker.stderr.log",
            completed.stderr,
        )
        transaction_worker = json.loads(
            transaction_output.read_text(encoding="utf-8")
        )
        if completed.returncode != 0:
            classification = str(
                transaction_worker.get(
                    "classification",
                    "FAIL_NUMERICAL_OR_SAFETY",
                )
            )
            raise RuntimeError(
                "transaction worker refused persistence: "
                + str(transaction_worker.get("error", "unknown failure"))
            )
        if not (
            transaction_worker.get("all_checks_pass") is True
            and transaction_worker.get("checkpoint_007_saved") is True
        ):
            raise RuntimeError("transaction worker did not authorize checkpoint")

        stage = "checkpoint007_fresh_reload_and_post_panel"
        reload_output = run_dir / "checkpoint_007_reload_and_post_panel.json"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "diagnostics.identity_stage2_update7_reload_worker",
                "--checkpoint-dir",
                str(checkpoint_dir),
                "--expected",
                str(expected_output),
                "--output",
                str(reload_output),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        atomic_write_text(
            run_dir / "reload_worker.stdout.log",
            completed.stdout,
        )
        atomic_write_text(
            run_dir / "reload_worker.stderr.log",
            completed.stderr,
        )
        fresh_reload = json.loads(
            reload_output.read_text(encoding="utf-8")
        )
        if completed.returncode != 0 or not fresh_reload.get(
            "all_checks_pass",
            False,
        ):
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("checkpoint_007 fresh reload/post panel failed")

        post_rows = fresh_reload["post_update_frozen_rows"]
        post_advisories = fresh_reload["post_update_advisories"]
        post_phases = fresh_reload["post_update_phase_rows"]
        post_actions = fresh_reload["post_update_action_rows"]
        expected_hashes = [
            EXPECTED_OBSERVATION_HASHES[state_id]
            for state_id in EXPECTED_PANEL_IDS
        ]
        if (
            [row["observation_hash"] for row in post_rows]
            != expected_hashes
            or not all(row["evaluation_valid"] for row in post_rows)
        ):
            raise RuntimeError("post-update frozen panel gate failed")
        reloaded_frozen = fresh_reload[
            "post_update_frozen_observation_snapshots"
        ]
        worker_frozen_after = transaction_worker[
            "frozen_policy_critic_diagnostics"
        ]
        reloaded_diagnostics = augment_policy_diagnostics(
            exact_policy_and_critic_diagnostics(
                frozen_before,
                reloaded_frozen,
            ),
            frozen_before,
            reloaded_frozen,
        )
        if (
            reloaded_diagnostics[
                "mean_combined_active_head_kl_old_to_new"
            ]
            != worker_frozen_after[
                "mean_combined_active_head_kl_old_to_new"
            ]
            or reloaded_diagnostics[
                "mean_critic_value_relative_change"
            ]
            != worker_frozen_after[
                "mean_critic_value_relative_change"
            ]
        ):
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("worker and reload learner diagnostics differ")

        all_rows = [
            *cached_pre_rows,
            *transition_rows,
            *post_rows,
        ]
        all_advisories = [
            *cached_pre_advisories,
            *rollout_advisories,
            *post_advisories,
        ]
        solver_audit = aggregate_solver_gate(
            cached_pre_rows,
            transition_rows,
            post_rows,
            all_advisories,
        )
        if not solver_audit["all_checks_pass"]:
            raise RuntimeError("aggregate solver safety audit failed")
        residual_audit = {
            "cached_update6": solver_native_residual_summary(
                cached_pre_advisories
            ),
            "update7_rollout": solver_native_residual_summary(
                rollout_advisories
            ),
            "update7_post_panel": solver_native_residual_summary(
                post_advisories
            ),
        }
        microprofile = runtime_microprofile(
            [*transition_rows, *post_rows]
        )
        if not microprofile["all_checks_pass"]:
            raise RuntimeError("nested runtime microprofile failed")
        fairness_audit = shared.aggregate_fairness_audit(
            fairness_rows,
            transition_rows,
            [*cached_pre_rows, *post_rows],
            [*cached_pre_actions, *rollout_actions, *post_actions],
            [*cached_pre_phases, *rollout_phases, *post_phases],
        )
        rollout_runtime = phase_exclusive_runtime(
            phase_wall_seconds=rollout_seconds,
            rows=transition_rows,
            phase="fresh_rollout",
        )
        post_runtime = phase_exclusive_runtime(
            phase_wall_seconds=float(
                fresh_reload["timings"]["post_evaluation_seconds"]
            ),
            rows=post_rows,
            phase="post_update_frozen_evaluation",
        )
        runtime_accounting = {
            "rollout": rollout_runtime,
            "post_evaluation": post_runtime,
            "nested_microprofile": microprofile,
        }
        pre_post = _post_comparison(cached_pre_rows, post_rows)

        source_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
        if not fingerprints_match(source_before, source_after):
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("checkpoint_006 changed")
        classification = "PASS_IDENTITY_UPDATE7"
        stop_reason = (
            "cached checkpoint_006 panel provenance passed; four fresh "
            "transitions were consumed once; transactional critic/actor gates "
            "passed; checkpoint_007 reloaded; and the four-state post panel passed"
        )
    except Exception as exc:
        if classification not in PRIMARY_CLASSIFICATIONS - {
            "PASS_IDENTITY_UPDATE7"
        }:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
        stop_reason = f"{type(exc).__name__}: {exc}"
        failure = {
            "stage": stage,
            "classification": classification,
            "reason": stop_reason,
            "traceback": traceback.format_exc(),
            "failed_action_discarded": False,
            "replacement_action_collected": False,
            "incomplete_batch_consumed": False,
            "transaction_worker_optimizer_attempted": transaction_worker.get(
                "optimizer_attempted",
                False,
            ),
            "transaction_worker_critic_steps": transaction_worker.get(
                "critic_steps_executed",
                0,
            ),
            "transaction_worker_actor_steps": transaction_worker.get(
                "actor_steps_executed",
                0,
            ),
            "checkpoint_007_saved": transaction_worker.get(
                "checkpoint_007_saved",
                False,
            ),
        }
        atomic_write_json(run_dir / "failure.json", failure)
    finally:
        recorder.restore()
        try:
            source_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
        except Exception as exc:
            source_after = {
                "fingerprint_error": f"{type(exc).__name__}: {exc}"
            }
        source_unchanged = fingerprints_match(source_before, source_after)
        if not source_unchanged:
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            stop_reason = "checkpoint_006 fingerprint changed"
        post_rows = fresh_reload.get("post_update_frozen_rows", [])
        pre_post = (
            _post_comparison(
                json.loads(
                    SOURCE_BASELINE_WORKER.read_text(encoding="utf-8")
                ).get("post_update_frozen_rows", []),
                post_rows,
            )
            if post_rows
            else []
        )
        summary = {
            "schema_version": "identity_stage2_layer1_update007_v1",
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            "total_wall_seconds": time.perf_counter() - started,
            "primary_classification": classification,
            "stop_reason": stop_reason,
            "git_preflight": git_preflight,
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_audit": source_audit,
            "source_checkpoint_before": source_before,
            "source_checkpoint_after": source_after,
            "source_checkpoint_unchanged": source_unchanged,
            "cached_pre_panel": cached_baseline,
            "frozen_evaluation_panel": panel_manifest,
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
            "fresh_transition_count": len(transition_rows),
            "transition_steps": [
                int(row["global_step"]) for row in transition_rows
            ],
            "transition_hashes": transition_hashes,
            "transition_rows": transition_rows,
            "on_policy_integrity": integrity,
            "transaction_worker": transaction_worker,
            "checkpoint_007": (
                None if checkpoint_dir is None else str(checkpoint_dir)
            ),
            "checkpoint_007_fresh_reload": fresh_reload,
            "post_update_frozen_rows": post_rows,
            "cached_pre_post_comparison": pre_post,
            "solver_advisory_audit": solver_audit,
            "solver_native_residual_audit": residual_audit,
            "runtime_microprofile": microprofile,
            "fairness_audit": fairness_audit,
            "runtime_accounting": locals().get("runtime_accounting", {}),
            "failure": failure,
            "update_8_attempted": update8_attempted,
            "convergence_claimed": False,
            "policy_improvement_claimed": False,
        }
        atomic_write_json(
            run_dir / "identity_stage2_update7_summary.json",
            summary,
        )
        atomic_write_text(
            run_dir / "IDENTITY_STAGE2_UPDATE7_REPORT.md",
            render_local_report(summary),
        )
        print(
            json.dumps(
                {
                    "primary_classification": classification,
                    "stop_reason": stop_reason,
                    "fresh_transition_count": len(transition_rows),
                    "source_checkpoint_unchanged": source_unchanged,
                    "checkpoint_007_saved": transaction_worker.get(
                        "checkpoint_007_saved",
                        False,
                    ),
                    "update_8_attempted": update8_attempted,
                    "run_dir": str(run_dir),
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        if classification != "PASS_IDENTITY_UPDATE7":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
