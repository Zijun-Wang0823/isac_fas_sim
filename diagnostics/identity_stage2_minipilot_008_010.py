from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import pickle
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
    optimizer_summary,
    phase_exclusive_runtime,
    prepare_frozen_panel,
    rollout_observations,
)
from diagnostics.identity_stage2_update7 import (
    CALIBRATION_FIELDS,
    EXPECTED_GAP_SCHEMA,
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    EXPECTED_OBSERVATION_HASHES,
    EXPECTED_PANEL_IDS,
    augment_policy_diagnostics,
    critic_calibration_audit,
    persistence_gate,
    runtime_microprofile,
    solver_native_residual_summary,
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
from diagnostics.layer1_updates_003_004_continuation import (
    EXECUTED_DURATION,
    atomic_write_json,
    atomic_write_pickle,
    atomic_write_text,
    compact_source_identity,
    comprehensive_gradient_rows,
    enriched_parameter_rows,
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
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from solvers.hbf_communication_preservation import (
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    full_covariance_sensing_first_hbf_config,
)
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    build_state_combinations,
    load_continuous_stage1_config,
    save_continuous_checkpoint,
    semantic_value_sha256,
)


SOURCE_COMMIT = "b37491949e07ff4c60c0b3728bbc36847b4930eb"
SOURCE_BRANCH = "codex/identity-stage2-update7"
OUTPUT_BRANCH = "codex/identity-stage2-minipilot-008-010"
SOURCE_CHECKPOINT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260726_identity_stage2_update7_retry02"
    / "checkpoint_007"
)
SOURCE_RUN_DIR = SOURCE_CHECKPOINT.parent
SOURCE_EXPECTED_IDENTITY = (
    SOURCE_RUN_DIR / "checkpoint_007_expected_identity.json"
)
SOURCE_RELOAD_EVIDENCE = (
    SOURCE_RUN_DIR / "checkpoint_007_reload_and_post_panel.json"
)
SOURCE_UPDATE = 7
TRACKED_UPDATE7_SUMMARY = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_update_007_summary.json"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260726_identity_stage2_minipilot_008_010"
)
EXPECTED_SOURCE_HASHES = {
    "actor": "3dc6a5f729b7aef711c2d366f95558eacbbe0d3446b2489591920ff7f37bc340",
    "critic": "7f3a4e7c11b5353900adb69e7676221baa4cb8c5e71fb2587e0706ef6ca2f895",
    "metadata": "a9f75ebe35fe20e216b9873fbbc07d5f6d22240cff4a6db62b01faa4eb83753a",
    "state": "f2570a43487520908110ce9c1dc10b1dc83cf23af9234ecab3323d86a1628a52",
}
EXPECTED_SOURCE_ENVIRONMENT_HASH = (
    "e247e1a99ae6343682c3f878eb65dae36c0619181f9608122b52890db0d7fef1"
)
UPDATES = (8, 9, 10)
PRIMARY_CLASSIFICATIONS = {
    "PASS_IDENTITY_MINIPILOT_008_010",
    "EARLY_STOP_AFTER_UPDATE8",
    "EARLY_STOP_AFTER_UPDATE9",
    "FAIL_UPDATE8_BEFORE_PERSISTENCE",
    "FAIL_NUMERICAL_OR_SAFETY",
    "FAIL_ON_POLICY_INTEGRITY",
    "FAIL_CHECKPOINT_PROVENANCE",
    "FAIL_PANEL_PROVENANCE",
    "FAIL_IDENTITY_CONTRACT",
    "FAIL_PERSISTENCE_GATE",
    "FAIL_GIT_PREFLIGHT",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transactional identity-v8 Updates 8 through 10 mini-pilot"
    )
    parser.add_argument(
        "--mode",
        choices=("run", "transaction", "reload", "finalize-interrupted"),
        default="run",
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--verified-remote-source-hash", default="")
    parser.add_argument("--transaction", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--update", type=int)
    return parser.parse_args()


def checkpoint_file_hashes(paths) -> dict[str, str]:
    return {
        "actor": file_sha256(paths.actor),
        "critic": file_sha256(paths.critic),
        "metadata": file_sha256(paths.metadata),
        "state": file_sha256(paths.state),
    }


def validate_checkpoint_location(path: Path, update: int) -> None:
    if path.resolve().name != f"checkpoint_{update:03d}":
        raise ValueError(f"checkpoint path is not checkpoint_{update:03d}")
    if (
        update == SOURCE_UPDATE
        and path.resolve() != SOURCE_CHECKPOINT.resolve()
    ):
        raise ValueError(
            f"checkpoint_{SOURCE_UPDATE:03d} is not the explicit source "
            "checkpoint"
        )
    if update > SOURCE_UPDATE and path.resolve() == SOURCE_CHECKPOINT.resolve():
        raise ValueError(
            f"output checkpoint collides with checkpoint_{SOURCE_UPDATE:03d}"
        )


def compact_panel_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "state_id": int(row["evaluation_state_id"]),
            "observation_hash": row["observation_hash"],
            "action_hash": row["deterministic_policy_action_hash"],
            "placement_hash": row["projected_placement_hash"],
            "reward": float(row["final_reward"]),
            "sensing_utility": float(row["sensing_utility"]),
            "mean_communication_rate_bps": float(
                row["mean_communication_rate_bps"]
            ),
            "q_abs_by_interval": row["q_abs_by_target_by_interval"],
            "q_rel_by_interval": row["q_rel_by_target_by_interval"],
            "fairness_deficit_by_interval": row[
                "fairness_deficit_by_interval"
            ],
            "fairness_penalty_by_interval": row[
                "fairness_penalty_by_interval"
            ],
            "raw_power_w_by_interval": row["raw_power_w"],
            "actual_hbf_power_w_by_interval": row["actual_hbf_power_w"],
            "gamma_satisfaction_fraction": float(
                row["gamma_satisfaction_fraction"]
            ),
            "active_user_rate_satisfaction_fraction": float(
                row["rate_satisfaction_fraction"]
            ),
            "valid": bool(row["evaluation_valid"]),
        }
        for row in rows
    ]


def canonical_numeric_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return canonical_numeric_value(value.tolist())
    if isinstance(value, np.generic):
        return canonical_numeric_value(value.item())
    if isinstance(value, dict):
        return {
            str(key): canonical_numeric_value(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]),
            )
        }
    if isinstance(value, (list, tuple)):
        return [canonical_numeric_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def panel_evidence_hash(
    *,
    checkpoint_hashes: dict[str, str],
    training_hashes: dict[str, str],
    rows: list[dict[str, Any]],
    snapshots: list[dict[str, Any]],
    advisories: list[dict[str, Any]],
    phases: list[dict[str, Any]],
    actions: list[dict[str, Any]],
) -> str:
    return semantic_value_sha256(
        canonical_numeric_value(
            {
            "checkpoint_hashes": checkpoint_hashes,
            "training_hashes": training_hashes,
            "ordered_state_ids": list(EXPECTED_PANEL_IDS),
            "observation_hashes": [
                EXPECTED_OBSERVATION_HASHES[state_id]
                for state_id in EXPECTED_PANEL_IDS
            ],
            "compact_rows": compact_panel_rows(rows),
            "learner_snapshot_hash": canonical_learner_snapshot_hash(
                snapshots
            ),
            "advisories": advisories,
            "phase_rows": phases,
            "action_rows": actions,
            "production_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            "M4_hash": EXPECTED_M4_HASH,
            "M4_schema": EXPECTED_M4_SCHEMA,
            "realized_gap_schema": EXPECTED_GAP_SCHEMA,
            }
        )
    )


def transaction_payload_hash(package: dict[str, Any]) -> str:
    return semantic_value_sha256(
        {
            key: package[key]
            for key in sorted(package)
            if key != "transaction_hash"
        }
    )


def git_preflight_audit(remote_hash: str) -> dict[str, Any]:
    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(args),
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    object_type = run("git", "cat-file", "-t", SOURCE_COMMIT)
    commit_show = run("git", "show", "--no-patch", "--oneline", SOURCE_COMMIT)
    branch = run("git", "branch", "--show-current")
    status = run("git", "status", "--short")
    active = [
        name
        for name in (
            "MERGE_HEAD",
            "CHERRY_PICK_HEAD",
            "REVERT_HEAD",
            "REBASE_HEAD",
            "rebase-apply",
            "rebase-merge",
        )
        if (ROOT / ".git" / name).exists()
    ]
    status_rows = [
        row
        for row in status.stdout.splitlines()
        if row.strip() and not row.endswith(".vscode/")
    ]
    checks = {
        "source_commit_present": (
            object_type.returncode == 0
            and object_type.stdout.strip() == "commit"
        ),
        "source_commit_readable": commit_show.returncode == 0,
        "remote_source_hash_exact": remote_hash.strip() == SOURCE_COMMIT,
        "output_branch_exact": branch.stdout.strip() == OUTPUT_BRANCH,
        "no_active_git_operation": not active,
        "worktree_changes_preservable": all(
            row[:2] in {" M", "M ", "??", "A ", " A"}
            for row in status_rows
        ),
    }
    return {
        "source_commit": SOURCE_COMMIT,
        "source_branch": SOURCE_BRANCH,
        "output_branch": branch.stdout.strip(),
        "verified_remote_source_hash": remote_hash.strip(),
        "status_rows": status.stdout.splitlines(),
        "active_operations": active,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def load_components(checkpoint: Path):
    config = load_continuous_stage1_config(
        DEFAULT_CONTINUOUS_CONFIG,
        seed=SEED,
    )
    encoder = PermutationAwareTopStateEncoder(config)
    contract = TrainerContract()
    paths = checkpoint_paths(checkpoint)
    loaded = shared.independently_reload(paths, config, encoder, contract)
    return config, encoder, contract, paths, loaded


def audit_checkpoint(
    checkpoint: Path,
    update: int,
    expected: dict[str, Any],
    loaded,
) -> dict[str, Any]:
    validate_checkpoint_location(checkpoint, update)
    policy, critic, env, policy_rng, rollout, metadata, state = loaded
    paths = checkpoint_paths(checkpoint)
    learner = capture_learner_state(policy, critic, env.config, rollout)
    runtime = env._hbf_runtime_metadata()
    continuation = env.get_continuation_state()
    snapshot = state.get("environment_snapshot")
    stored_environment_hash = semantic_value_sha256(snapshot)
    loaded_environment_hash = semantic_value_sha256(env.get_full_snapshot())
    file_hashes = checkpoint_file_hashes(paths)
    provenance = metadata.get("checkpoint_provenance", {})
    checks = {
        "explicit_checkpoint_path": (
            paths.metadata.parent.resolve() == checkpoint.resolve()
        ),
        "checkpoint_number_exact": checkpoint.name == f"checkpoint_{update:03d}",
        "checkpoint_file_hashes_exact": file_hashes == expected["file_hashes"],
        "actor_counter_exact": policy.optimizer_step == update,
        "critic_counter_exact": critic.optimizer_step == update,
        "rollout_empty": len(rollout) == 0,
        "rollout_total_consumed_exact": rollout.total_consumed == 4 * update,
        "metadata_rollout_empty": int(metadata.get("rollout_size", -1)) == 0,
        "metadata_total_consumed_exact": (
            int(metadata.get("rollout_total_consumed", -1)) == 4 * update
        ),
        "next_global_step_exact": (
            int(metadata.get("next_global_step", -1)) == 4 * update
        ),
        "completed_global_step_exact": (
            int(metadata.get("completed_global_step", -1)) == 4 * update - 1
        ),
        "training_hashes_exact": (
            capture_training_hashes(policy, critic)
            == expected["training_hashes"]
        ),
        "learner_and_optimizer_finite": learner["all_finite"],
        "optimizer_states_present": bool(
            policy._adam_m
            and policy._adam_v
            and critic._adam_m
            and critic._adam_v
        ),
        "policy_rng_exact": (
            value_hash(policy_rng.bit_generator.state)
            == expected["policy_rng_hash"]
        ),
        "numpy_rng_exact": (
            value_hash(np.random.get_state())
            == expected["numpy_rng_hash"]
        ),
        "python_rng_exact": (
            value_hash(random.getstate())
            == expected["python_rng_hash"]
        ),
        "environment_semantic_hash_exact": (
            stored_environment_hash
            == loaded_environment_hash
            == expected["environment_snapshot_semantic_hash"]
        ),
        "scheduler_calibration_exact": (
            scheduler_calibration_hash(continuation["scheduler_state"])
            == expected["scheduler_calibration_hash"]
        ),
        "rollout_state_exact": (
            value_hash(rollout.state_dict())
            == expected["rollout_state_hash"]
        ),
        "checkpoint_provenance_exact": (
            provenance == expected["checkpoint_provenance"]
            and state.get("checkpoint_provenance") == provenance
        ),
        "identity_basis_exact": (
            full_covariance_sensing_first_hbf_config().m4_stage2_parameterization
            == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
            and provenance.get("production_basis")
            == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
        "identity_v8_exact": (
            runtime["effective_hbf_algorithm_hash"]
            == metadata.get("effective_hbf_algorithm_hash")
            == EXPECTED_M4_HASH
            and runtime["hbf_algorithm_hash_schema"]
            == metadata.get("hbf_algorithm_hash_schema")
            == EXPECTED_M4_SCHEMA
            and runtime["realized_gap_schema_version"]
            == metadata.get("realized_gap_schema_version")
            == EXPECTED_GAP_SCHEMA
        ),
        "no_v7_or_whitened_metadata": (
            metadata.get("hbf_algorithm_hash_schema") != "mode_specific_v7"
            and provenance.get("production_basis")
            == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
    }
    return {
        "schema_version": "identity_minipilot_checkpoint_audit_v1",
        "checkpoint": str(checkpoint.resolve()),
        "update": update,
        "file_hashes": file_hashes,
        "training_hashes": capture_training_hashes(policy, critic),
        "learner_state": learner,
        "environment_snapshot_semantic_hashes": {
            "expected": expected["environment_snapshot_semantic_hash"],
            "stored": stored_environment_hash,
            "loaded": loaded_environment_hash,
        },
        "runtime_identity": runtime,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def validate_update7_source_and_cache() -> dict[str, Any]:
    tracked = json.loads(TRACKED_UPDATE7_SUMMARY.read_text(encoding="utf-8"))
    expected = json.loads(SOURCE_EXPECTED_IDENTITY.read_text(encoding="utf-8"))
    evidence = json.loads(SOURCE_RELOAD_EVIDENCE.read_text(encoding="utf-8"))
    config, encoder, contract, paths, loaded = load_components(
        SOURCE_CHECKPOINT
    )
    del config, encoder, contract
    source_audit = audit_checkpoint(
        SOURCE_CHECKPOINT,
        7,
        expected,
        loaded,
    )
    rows = evidence["post_update_frozen_rows"]
    snapshots = evidence["post_update_frozen_observation_snapshots"]
    compact = compact_panel_rows(rows)
    tracked_checkpoint = tracked["checkpoint_007"]
    tracked_panel = tracked["frozen_panel"]
    checks = {
        "tracked_primary_classification": (
            tracked["primary_classification"] == "PASS_IDENTITY_UPDATE7"
        ),
        "tracked_source_commit_exact": (
            subprocess.run(
                [
                    "git",
                    "merge-base",
                    "--is-ancestor",
                    SOURCE_COMMIT,
                    "HEAD",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            ).returncode
            == 0
        ),
        "source_file_hashes_exact": (
            checkpoint_file_hashes(paths) == EXPECTED_SOURCE_HASHES
            == tracked_checkpoint["file_hashes"]
        ),
        "source_environment_hash_exact": (
            expected["environment_snapshot_semantic_hash"]
            == EXPECTED_SOURCE_ENVIRONMENT_HASH
            == tracked_checkpoint["semantic_environment_hashes"]["expected"]
        ),
        "source_checkpoint_audit": source_audit["all_checks_pass"],
        "reload_evidence_passed": evidence["all_checks_pass"] is True,
        "panel_order_exact": (
            tracked_panel["order"] == list(EXPECTED_PANEL_IDS)
            and [
                int(row["evaluation_state_id"]) for row in rows
            ] == list(EXPECTED_PANEL_IDS)
        ),
        "observation_hashes_exact": [
            row["observation_hash"] for row in rows
        ] == [
            EXPECTED_OBSERVATION_HASHES[state_id]
            for state_id in EXPECTED_PANEL_IDS
        ],
        "tracked_compact_panel_exact": (
            semantic_value_sha256(compact)
            == semantic_value_sha256(tracked_panel["post_rows"])
        ),
        "cached_learner_matches_checkpoint": (
            canonical_learner_snapshot_hash(snapshots)
            == canonical_learner_snapshot_hash(
                learner_observation_snapshot(
                    loaded[0],
                    loaded[1],
                    expected["frozen_observations"],
                )
            )
        ),
        "physical_pre_panel_rerun_count_zero": True,
    }
    cache_hash = panel_evidence_hash(
        checkpoint_hashes=checkpoint_file_hashes(paths),
        training_hashes=capture_training_hashes(loaded[0], loaded[1]),
        rows=rows,
        snapshots=snapshots,
        advisories=evidence["post_update_advisories"],
        phases=evidence["post_update_phase_rows"],
        actions=evidence["post_update_action_rows"],
    )
    return {
        "schema_version": "identity_minipilot_update7_cache_audit_v1",
        "source_audit": source_audit,
        "expected_identity": expected,
        "cached_panel": {
            "rows": rows,
            "snapshots": snapshots,
            "advisories": evidence["post_update_advisories"],
            "phases": evidence["post_update_phase_rows"],
            "actions": evidence["post_update_action_rows"],
            "evidence_hash": cache_hash,
            "physical_pre_panel_rerun_count": 0,
        },
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def detailed_runtime_profile(
    rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    breakdowns = [
        row["runtime_breakdown"]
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
        "input_validation_seconds",
        "tensor_matrix_preparation_seconds",
        "cvxpy_expression_problem_construction_seconds",
        "canonicalization_get_problem_data_seconds",
        "decomposition_factorization_seconds",
        "per_rb_solve_search_seconds",
        "result_extraction_seconds",
        "covariance_assembly_seconds",
        "validation_audit_seconds",
        "detailed_python_orchestration_seconds",
        "detailed_unattributed_seconds",
    )
    reduced = {
        name: total(f"reduced_fd_{name}") for name in reduced_names
    }
    reduced["detailed_python_orchestration_seconds"] += max(
        reduced_parent - sum(reduced.values()),
        0.0,
    )
    switching_parent = total("switching_service_end_to_end_seconds")
    switching_names = (
        "target_placement_application_seconds",
        "movement_distance_time_energy_seconds",
        "channel_rebuild_seconds",
        "scheduling_seconds",
        "reduced_fd_seconds",
        "phase1_seconds",
        "stage1_seconds",
        "detailed_stage2_seconds",
        "factorization_seconds",
        "actual_hbf_validation_seconds",
        "queue_arrival_service_drop_seconds",
        "reward_contribution_seconds",
        "hbf_orchestration_seconds",
        "detailed_orchestration_seconds",
        "detailed_unattributed_seconds",
    )
    switching = {
        name: total(f"switching_service_{name}")
        for name in switching_names
    }
    tolerance = 1.0e-5
    reduced_sum = float(sum(reduced.values()))
    switching_sum = float(sum(switching.values()))
    values = (
        reduced_parent,
        switching_parent,
        *reduced.values(),
        *switching.values(),
    )
    checks = {
        "rows_present": bool(breakdowns),
        "all_finite_nonnegative": all(
            np.isfinite(value) and value >= 0.0 for value in values
        ),
        "reduced_children_within_parent": (
            reduced_sum <= reduced_parent + tolerance
        ),
        "switching_children_within_parent": (
            switching_sum <= switching_parent + tolerance
        ),
        "reduced_accounted": (
            reduced_parent <= tolerance
            or abs(reduced_sum / reduced_parent - 1.0) <= 1.0e-5
        ),
        "switching_accounted": (
            switching_parent <= tolerance
            or abs(switching_sum / switching_parent - 1.0) <= 1.0e-5
        ),
    }
    return {
        "reduced_fd": {
            "parent_seconds": reduced_parent,
            "children": reduced,
            "child_sum_seconds": reduced_sum,
            "accounted_fraction": (
                1.0 if reduced_parent <= tolerance else reduced_sum / reduced_parent
            ),
            "canonicalization_status": (
                "NOT_SEPARATELY_EXPOSED; INCLUDED_IN_SOLVE_SEARCH"
            ),
        },
        "switching_service": {
            "parent_seconds": switching_parent,
            "children": switching,
            "child_sum_seconds": switching_sum,
            "accounted_fraction": (
                1.0
                if switching_parent <= tolerance
                else switching_sum / switching_parent
            ),
        },
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def expected_checkpoint_identity(
    policy,
    critic,
    env,
    policy_rng,
    rollout,
    provenance,
    paths,
    package,
    update: int,
) -> dict[str, Any]:
    continuation = env.get_continuation_state()
    return {
        "root_source_commit": SOURCE_COMMIT,
        "source_checkpoint": package["source_checkpoint"],
        "source_checkpoint_hashes": package["source_checkpoint_hashes"],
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
        "file_hashes": checkpoint_file_hashes(paths),
        "expected_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        "expected_m4_hash": EXPECTED_M4_HASH,
        "expected_m4_schema": EXPECTED_M4_SCHEMA,
        "expected_gap_schema": EXPECTED_GAP_SCHEMA,
        "expected_actor_counter": update,
        "expected_critic_counter": update,
        "expected_rollout_size": 0,
        "expected_rollout_total_consumed": 4 * update,
        "frozen_panel": package["frozen_panel"],
        "frozen_observations": package["frozen_observations"],
        "transaction_hash": package["transaction_hash"],
        "update": update,
    }


def run_transaction_worker(args: argparse.Namespace) -> None:
    if not all(
        value is not None
        for value in (
            args.transaction,
            args.checkpoint_dir,
            args.expected,
            args.output,
            args.update,
        )
    ):
        raise ValueError("transaction mode requires all worker arguments")
    update = int(args.update)
    if update not in UPDATES:
        raise ValueError("transaction update must be 8, 9, or 10")
    checkpoint_dir = args.checkpoint_dir.resolve()
    validate_checkpoint_location(checkpoint_dir, update)
    if checkpoint_dir.exists():
        raise FileExistsError(f"refusing to overwrite {checkpoint_dir}")
    source007_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    payload: dict[str, Any] = {
        "schema_version": "identity_stage2_minipilot_transaction_worker_v1",
        "update": update,
        "fresh_process": True,
        "classification": "FAIL_NUMERICAL_OR_SAFETY",
        "optimizer_attempted": False,
        "critic_steps_executed": 0,
        "actor_steps_executed": 0,
        "checkpoint_saved": False,
        "all_checks_pass": False,
    }
    exit_code = 1
    started = time.perf_counter()
    try:
        with args.transaction.resolve().open("rb") as handle:
            package = pickle.load(handle)
        if package.get("schema_version") != (
            "identity_stage2_minipilot_transaction_v1"
        ):
            raise ValueError("unexpected mini-pilot transaction schema")
        if int(package.get("update", -1)) != update:
            raise ValueError("transaction update mismatch")
        if package.get("transaction_hash") != transaction_payload_hash(
            package
        ):
            payload["classification"] = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("transaction package hash mismatch")

        source_checkpoint = Path(package["source_checkpoint"]).resolve()
        source_update = update - 1
        validate_checkpoint_location(source_checkpoint, source_update)
        source_before = checkpoint_fingerprint(source_checkpoint)
        (
            config,
            _encoder,
            contract,
            source_paths,
            loaded,
        ) = load_components(source_checkpoint)
        source_audit = audit_checkpoint(
            source_checkpoint,
            source_update,
            package["source_expected_identity"],
            loaded,
        )
        payload["source_checkpoint_audit"] = source_audit
        if not source_audit["all_checks_pass"]:
            payload["classification"] = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("transaction source checkpoint audit failed")
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            _state,
        ) = loaded
        if (
            checkpoint_file_hashes(source_paths)
            != package["source_checkpoint_hashes"]
            or capture_training_hashes(policy, critic)
            != package["source_training_hashes"]
            or policy.checksum() != package["source_policy_hash"]
            or critic.checksum() != package["source_critic_hash"]
        ):
            payload["classification"] = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("worker source learner differs from collector")

        rollout.load_state_dict(copy.deepcopy(package["rollout_state"]))
        env.restore_full_snapshot(
            copy.deepcopy(package["post_rollout_environment_snapshot"])
        )
        policy_rng.bit_generator.state = copy.deepcopy(
            package["policy_rng_state"]
        )
        np.random.set_state(copy.deepcopy(package["numpy_rng_state"]))
        random.setstate(copy.deepcopy(package["python_rng_state"]))
        required_steps = list(range(4 * source_update, 4 * update))
        restore_checks = {
            "rollout_four": len(rollout) == ROLLOUT_STEPS,
            "rollout_total_consumed_before_exact": (
                rollout.total_consumed == 4 * source_update
            ),
            "global_steps_exact": [
                int(row["global_step"]) for row in rollout.transitions
            ] == required_steps,
            "environment_snapshot_exact": (
                semantic_value_sha256(env.get_full_snapshot())
                == semantic_value_sha256(
                    package["post_rollout_environment_snapshot"]
                )
            ),
            "policy_rng_exact": (
                value_hash(policy_rng.bit_generator.state)
                == value_hash(package["policy_rng_state"])
            ),
            "numpy_rng_exact": (
                value_hash(np.random.get_state())
                == value_hash(package["numpy_rng_state"])
            ),
            "python_rng_exact": (
                value_hash(random.getstate())
                == value_hash(package["python_rng_state"])
            ),
            "policy_unchanged": (
                policy.checksum() == package["source_policy_hash"]
            ),
            "critic_unchanged": (
                critic.checksum() == package["source_critic_hash"]
            ),
        }
        payload["transaction_restore_checks"] = restore_checks
        if not all(restore_checks.values()):
            payload["classification"] = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("transaction state restore failed")

        rollout_observation_rows = rollout_observations(
            rollout.transitions,
            config,
        )
        if [
            row["observation_hash"] for row in rollout_observation_rows
        ] != package["rollout_observation_hashes"]:
            payload["classification"] = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("rollout observation hashes changed")
        rollout_before = learner_observation_snapshot(
            policy,
            critic,
            rollout_observation_rows,
        )
        frozen_before = learner_observation_snapshot(
            policy,
            critic,
            package["frozen_observations"],
        )
        if (
            canonical_learner_snapshot_hash(rollout_before)
            != package["rollout_learner_snapshot_hash"]
            or canonical_learner_snapshot_hash(frozen_before)
            != package["frozen_learner_snapshot_hash"]
        ):
            payload["classification"] = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("pre-update learner snapshots changed")

        (
            returns,
            _advantages,
            _normalized_advantages,
            _bootstrap_values,
            _fallback,
        ) = rollout.duration_aware_gae(
            contract.gamma_fast,
            contract.gae_lambda,
        )
        before_arrays = capture_parameter_arrays(policy, critic)
        before_state = capture_learner_state(
            policy,
            critic,
            config,
            rollout,
        )
        before_optimizer_hashes = optimizer_state_hashes(policy, critic)
        payload["optimizer_attempted"] = True
        optimizer_started = time.perf_counter()
        update_result = shared.update_critic_then_actor(
            policy,
            critic,
            rollout,
            contract,
        )
        payload["critic_steps_executed"] = 1
        payload["actor_steps_executed"] = 1
        optimizer_seconds = time.perf_counter() - optimizer_started

        after_arrays = capture_parameter_arrays(policy, critic)
        after_state = capture_learner_state(
            policy,
            critic,
            config,
            rollout,
        )
        after_optimizer_hashes = optimizer_state_hashes(policy, critic)
        gradient_rows = comprehensive_gradient_rows(update, update_result)
        parameter_rows = enriched_parameter_rows(
            update,
            before_arrays,
            after_arrays,
            update_result,
        )
        grouped_deltas = grouped_parameter_deltas(
            before_arrays,
            after_arrays,
        )
        position_delta = position_trunk_parameter_delta(parameter_rows)
        position_gate = position_continuity_gate(
            update_result,
            position_delta,
            gradient_rows,
        )
        optimizer_gate = shared.optimizer_gate(
            update,
            before_state,
            after_state,
            update_result,
            position_gate,
        )
        groups = {row["group"]: row for row in grouped_deltas}
        optimizer_gate["checks"].update(
            {
                "exactly_one_critic_then_actor_step": (
                    payload["critic_steps_executed"] == 1
                    and payload["actor_steps_executed"] == 1
                    and before_state["critic_optimizer_step"] == source_update
                    and after_state["critic_optimizer_step"] == update
                    and before_state["actor_optimizer_step"] == source_update
                    and after_state["actor_optimizer_step"] == update
                ),
                "position_trunk_gradient_finite_nonzero": (
                    np.isfinite(
                        update_result.actor.position_trunk_gradient_norm
                    )
                    and update_result.actor.position_trunk_gradient_norm > 0.0
                ),
                "position_trunk_delta_finite_nonzero": (
                    np.isfinite(position_delta) and position_delta > 0.0
                ),
                "duration_head_gradient_exact_zero": (
                    update_result.actor.duration_head_gradient_norm == 0.0
                ),
                "duration_head_delta_exact_zero": (
                    groups["duration_head"][
                        "absolute_parameter_delta_l2"
                    ] == 0.0
                    and groups["duration_head"][
                        "relative_parameter_delta_l2"
                    ] == 0.0
                ),
                "all_grouped_deltas_finite": all(
                    row["finite"] for row in grouped_deltas
                ),
                "rollout_consumed_exact": (
                    len(rollout) == 0
                    and rollout.total_consumed == 4 * update
                ),
            }
        )
        optimizer_gate["all_checks_pass"] = all(
            optimizer_gate["checks"].values()
        )
        optimizer = optimizer_summary(
            update_result,
            optimizer_gate,
            gradient_rows,
            parameter_rows,
            grouped_deltas,
            before_state,
            after_state,
            before_optimizer_hashes,
            after_optimizer_hashes,
            contract,
        )
        optimizer["transaction_worker_seconds"] = optimizer_seconds
        payload["optimizer"] = optimizer
        if not optimizer_gate["all_checks_pass"]:
            payload["classification"] = "FAIL_PERSISTENCE_GATE"
            raise RuntimeError("transactional optimizer safety gate failed")

        rollout_after = learner_observation_snapshot(
            policy,
            critic,
            rollout_observation_rows,
        )
        frozen_after = learner_observation_snapshot(
            policy,
            critic,
            package["frozen_observations"],
        )
        rollout_diagnostics = augment_policy_diagnostics(
            exact_policy_and_critic_diagnostics(
                rollout_before,
                rollout_after,
            ),
            rollout_before,
            rollout_after,
        )
        frozen_diagnostics = augment_policy_diagnostics(
            exact_policy_and_critic_diagnostics(
                frozen_before,
                frozen_after,
            ),
            frozen_before,
            frozen_after,
        )
        calibration = critic_calibration_audit(
            [row["critic_value"] for row in rollout_before],
            returns,
            [row["critic_value"] for row in rollout_after],
        )
        gate = persistence_gate(
            grouped_deltas,
            rollout_diagnostics,
            frozen_diagnostics,
            calibration,
        )
        payload["rollout_policy_critic_diagnostics"] = rollout_diagnostics
        payload["frozen_policy_critic_diagnostics"] = frozen_diagnostics
        payload["critic_calibration"] = calibration
        payload["persistence_gate"] = gate
        payload["post_update_training_hashes"] = capture_training_hashes(
            policy,
            critic,
        )
        if not gate["all_checks_pass"]:
            payload["classification"] = "FAIL_PERSISTENCE_GATE"
            raise RuntimeError("fixed persistence gate failed")

        provenance = {
            "schema_version": "identity_stage2_minipilot_provenance_v1",
            "root_source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(source_checkpoint),
            "source_checkpoint_file_hashes": package[
                "source_checkpoint_hashes"
            ],
            "parent_checkpoint_provenance_hash": value_hash(
                metadata.get("checkpoint_provenance", {})
            ),
            "implementation_identity": package["implementation_identity"],
            "production_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            "effective_hbf_algorithm_hash": EXPECTED_M4_HASH,
            "hbf_algorithm_hash_schema": EXPECTED_M4_SCHEMA,
            "realized_gap_schema_version": EXPECTED_GAP_SCHEMA,
            "source_environment_semantic_hash": package[
                "source_expected_identity"
            ]["environment_snapshot_semantic_hash"],
            "reward_contract": metadata["reward_contract"],
            "off_policy_replay": False,
            "execution_duration_overridden_for_smoke": True,
            "duration_head_policy_gradient_masked": True,
            "critic_step_executed_before_actor_step": True,
            "transactional_worker": True,
            "transaction_hash": package["transaction_hash"],
            "update": update,
            "new_environment_transitions": ROLLOUT_STEPS,
            "transition_hashes": package["transition_hashes"],
            "batch_hash": semantic_value_sha256(
                {
                    "transitions": package["transition_hashes"],
                    "returns": update_result.returns,
                    "advantages": update_result.advantages,
                }
            ),
            "rollout_consumed_exactly_once": True,
            "actor_optimizer_steps": 1,
            "critic_optimizer_steps": 1,
            "frozen_panel": package["frozen_panel"],
            "cached_pre_panel_evidence_hash": package[
                "cached_panel_evidence_hash"
            ],
            "critic_calibration_audit": calibration,
            "persistence_gate": gate,
            "next_update_authorized": update < max(UPDATES),
            "update_11_authorized": False,
        }
        progression = package["progression"]
        output_paths = save_continuous_checkpoint(
            checkpoint_dir,
            policy,
            critic,
            config,
            DEFAULT_CONTINUOUS_CONFIG,
            policy_rng,
            env,
            rollout,
            completed_global_step=4 * update - 1,
            next_global_step=4 * update,
            current_episode_index=int(progression["current_episode_index"]),
            next_episode_index=int(progression["next_episode_index"]),
            current_slow_step_index=int(
                progression["current_slow_step_index"]
            ),
            next_slow_step_index=int(progression["next_slow_step_index"]),
            episode_complete=bool(progression["episode_complete"]),
            run_complete=True,
            trajectory_offset=0,
            trajectory_warmup_duration=2,
            initial_placement_mode=str(progression["initial_placement_mode"]),
            stale_warmup_steps=0,
            train_offsets=TRAIN_OFFSETS,
            validation_offsets=VALIDATION_OFFSETS,
            train_state_combinations=build_state_combinations(
                TRAIN_OFFSETS,
                PLACEMENT_MODES,
            ),
            validation_state_combinations=build_state_combinations(
                VALIDATION_OFFSETS,
                PLACEMENT_MODES,
            ),
            trainer_state={
                **canonical_trainer_state(contract),
                "completed_update_count": update,
                "execution_duration_overridden_for_smoke": True,
                "duration_head_policy_gradient_masked": True,
                "next_update_authorized": update < max(UPDATES),
                "update_11_authorized": False,
            },
            checkpoint_provenance=provenance,
        )
        expected = expected_checkpoint_identity(
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            provenance,
            output_paths,
            package,
            update,
        )
        atomic_write_json(args.expected.resolve(), expected)
        payload.update(
            {
                "classification": f"PASS_UPDATE_{update}",
                "checkpoint_saved": True,
                "checkpoint": str(checkpoint_dir),
                "checkpoint_file_hashes": checkpoint_file_hashes(
                    output_paths
                ),
                "expected_identity": str(args.expected.resolve()),
                "all_checks_pass": True,
            }
        )
        exit_code = 0
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()
    finally:
        source007_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
        payload["checkpoint_007_before"] = source007_before
        payload["checkpoint_007_after"] = source007_after
        payload["checkpoint_007_unchanged"] = fingerprints_match(
            source007_before,
            source007_after,
        )
        if not payload["checkpoint_007_unchanged"]:
            payload["classification"] = "FAIL_CHECKPOINT_PROVENANCE"
            payload["all_checks_pass"] = False
            exit_code = 1
        if "source_before" in locals():
            source_after = checkpoint_fingerprint(source_checkpoint)
            payload["source_checkpoint_before"] = source_before
            payload["source_checkpoint_after"] = source_after
            payload["source_checkpoint_unchanged"] = fingerprints_match(
                source_before,
                source_after,
            )
            if not payload["source_checkpoint_unchanged"]:
                payload["classification"] = "FAIL_CHECKPOINT_PROVENANCE"
                payload["all_checks_pass"] = False
                exit_code = 1
        payload["worker_wall_seconds"] = time.perf_counter() - started
        atomic_write_json(args.output.resolve(), payload)
        print(
            json.dumps(
                {
                    "classification": payload["classification"],
                    "checkpoint_saved": payload["checkpoint_saved"],
                    "critic_steps": payload["critic_steps_executed"],
                    "actor_steps": payload["actor_steps_executed"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        raise SystemExit(exit_code)


def run_reload_worker(args: argparse.Namespace) -> None:
    if not all(
        value is not None
        for value in (
            args.checkpoint_dir,
            args.expected,
            args.output,
            args.update,
        )
    ):
        raise ValueError("reload mode requires all worker arguments")
    update = int(args.update)
    if update not in UPDATES:
        raise ValueError("reload update must be 8, 9, or 10")
    checkpoint_dir = args.checkpoint_dir.resolve()
    validate_checkpoint_location(checkpoint_dir, update)
    expected = json.loads(args.expected.read_text(encoding="utf-8"))
    source007_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    recorder = Stage2CanonicalRecorder()
    recorder.install()
    checks: dict[str, bool] = {}
    payload: dict[str, Any] = {
        "schema_version": "identity_stage2_minipilot_fresh_reload_v1",
        "update": update,
        "fresh_process": True,
        "checkpoint_directory": str(checkpoint_dir),
        "post_update_frozen_rows": [],
        "post_update_advisories": [],
        "post_update_phase_rows": [],
        "post_update_action_rows": [],
        "post_update_frozen_observation_snapshots": [],
        "checks": checks,
        "timings": {},
        "all_checks_pass": False,
    }
    exit_code = 1
    started = time.perf_counter()
    try:
        reload_started = time.perf_counter()
        (
            config,
            encoder,
            _contract,
            paths,
            loaded,
        ) = load_components(checkpoint_dir)
        reload_seconds = time.perf_counter() - reload_started
        policy, critic, env, _policy_rng, rollout, _metadata, _state = loaded
        audit = audit_checkpoint(
            checkpoint_dir,
            update,
            expected,
            loaded,
        )
        checks["checkpoint_audit_passed"] = audit["all_checks_pass"]
        if not audit["all_checks_pass"]:
            raise RuntimeError("fresh checkpoint audit failed")

        expected_provenance = transition_provenance(config, env)
        frozen, panel_manifest = prepare_frozen_panel(config, env)
        ordered_ids = list(expected["frozen_panel"]["ordered_state_ids"])
        checks["frozen_panel_order_exact"] = (
            ordered_ids == list(EXPECTED_PANEL_IDS)
            and panel_manifest["ordered_state_ids"] == ordered_ids
        )
        observations = build_frozen_observations(
            config,
            encoder,
            frozen,
            ordered_ids,
        )
        checks["frozen_observation_hashes_exact"] = [
            row["observation_hash"] for row in observations
        ] == [
            EXPECTED_OBSERVATION_HASHES[state_id]
            for state_id in EXPECTED_PANEL_IDS
        ]
        snapshots = learner_observation_snapshot(
            policy,
            critic,
            observations,
        )
        checks["post_reload_learner_outputs_finite"] = all(
            row["all_finite"] for row in snapshots
        )
        learner_before_panel = capture_training_hashes(policy, critic)
        evaluation_started = time.perf_counter()
        rows, advisories, phases, actions = evaluate_frozen_panel(
            config,
            encoder,
            policy,
            critic,
            frozen,
            ordered_ids,
            expected_provenance,
            recorder,
            stage_name=f"checkpoint_{update:03d}_post_update",
            update_index=update,
            source_tree_hash=expected["checkpoint_provenance"][
                "implementation_identity"
            ]["source_tree_hash"],
        )
        evaluation_seconds = time.perf_counter() - evaluation_started
        learner_after_panel = capture_training_hashes(policy, critic)
        checks.update(
            {
                "post_panel_four_states": len(rows) == 4,
                "post_panel_order_exact": [
                    int(row["evaluation_state_id"]) for row in rows
                ] == ordered_ids,
                "post_panel_observation_hashes_exact": [
                    row["observation_hash"] for row in rows
                ] == [
                    EXPECTED_OBSERVATION_HASHES[state_id]
                    for state_id in EXPECTED_PANEL_IDS
                ],
                "post_panel_all_valid": bool(
                    rows
                    and all(row["evaluation_valid"] for row in rows)
                ),
                "post_panel_identity_v8_every_interval": all(
                    row["identity_v8_interval_gate"]["all_checks_pass"]
                    for row in rows
                ),
                "post_panel_zero_invalid_warning": all(
                    int(row.get("invalid_log2_warning_count", -1)) == 0
                    for row in rows
                ),
                "panel_did_not_mutate_learner": (
                    learner_before_panel == learner_after_panel
                ),
            }
        )
        evidence_hash = panel_evidence_hash(
            checkpoint_hashes=checkpoint_file_hashes(paths),
            training_hashes=capture_training_hashes(policy, critic),
            rows=rows,
            snapshots=snapshots,
            advisories=advisories,
            phases=phases,
            actions=actions,
        )
        payload.update(
            {
                "checkpoint_audit": audit,
                "metadata": {
                    "actor_counter": policy.optimizer_step,
                    "critic_counter": critic.optimizer_step,
                    "rollout_size": len(rollout),
                    "rollout_total_consumed": rollout.total_consumed,
                    "M4": env._hbf_runtime_metadata(),
                    "production_basis": (
                        IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
                    ),
                },
                "training_hashes": capture_training_hashes(policy, critic),
                "learner_state": capture_learner_state(
                    policy,
                    critic,
                    config,
                    rollout,
                ),
                "file_hashes": checkpoint_file_hashes(paths),
                "post_update_frozen_rows": rows,
                "post_update_advisories": advisories,
                "post_update_phase_rows": phases,
                "post_update_action_rows": actions,
                "post_update_frozen_observation_snapshots": snapshots,
                "panel_evidence_hash": evidence_hash,
                "timings": {
                    "checkpoint_reload_seconds": reload_seconds,
                    "post_evaluation_seconds": evaluation_seconds,
                },
            }
        )
        exit_code = 0
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()
    finally:
        recorder.restore()
        source007_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
        checks["checkpoint_007_unchanged"] = fingerprints_match(
            source007_before,
            source007_after,
        )
        payload["checkpoint_007_before"] = source007_before
        payload["checkpoint_007_after"] = source007_after
        payload["checks"] = checks
        payload["timings"]["worker_internal_seconds_before_output"] = (
            time.perf_counter() - started
        )
        payload["all_checks_pass"] = bool(
            checks and all(checks.values()) and exit_code == 0
        )
        if not payload["all_checks_pass"]:
            exit_code = 1
        atomic_write_json(args.output.resolve(), payload)
        print(
            json.dumps(
                {
                    "all_checks_pass": payload["all_checks_pass"],
                    "update": update,
                    "checkpoint": str(checkpoint_dir),
                    "post_panel_count": len(
                        payload["post_update_frozen_rows"]
                    ),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        raise SystemExit(exit_code)


def _source_cache_from_reload(
    reload_payload: dict[str, Any],
) -> dict[str, Any]:
    return {
        "rows": reload_payload["post_update_frozen_rows"],
        "snapshots": reload_payload[
            "post_update_frozen_observation_snapshots"
        ],
        "advisories": reload_payload["post_update_advisories"],
        "phases": reload_payload["post_update_phase_rows"],
        "actions": reload_payload["post_update_action_rows"],
        "evidence_hash": reload_payload["panel_evidence_hash"],
        "physical_pre_panel_rerun_count": 0,
    }


def run_one_update(
    *,
    update: int,
    run_dir: Path,
    source_checkpoint: Path,
    source_expected: dict[str, Any],
    cached_panel: dict[str, Any],
    source_identity: dict[str, Any],
    historical_hashes: set[str],
    transition_hashes_by_update: dict[int, list[str]],
    baseline_snapshots: list[dict[str, Any]],
    recorder: Stage2CanonicalRecorder,
    worker_module: str = "diagnostics.identity_stage2_minipilot_008_010",
) -> dict[str, Any]:
    source_update = update - 1
    update_dir = run_dir / f"update_{update:03d}"
    update_dir.mkdir(parents=True, exist_ok=False)
    source_before = checkpoint_fingerprint(source_checkpoint)
    (
        config,
        encoder,
        _contract,
        source_paths,
        loaded,
    ) = load_components(source_checkpoint)
    policy, critic, env, policy_rng, rollout, metadata, _state = loaded
    source_audit = audit_checkpoint(
        source_checkpoint,
        source_update,
        source_expected,
        loaded,
    )
    atomic_write_json(
        update_dir / "source_checkpoint_audit.json",
        source_audit,
    )
    if not source_audit["all_checks_pass"]:
        raise RuntimeError("FAIL_CHECKPOINT_PROVENANCE: source audit failed")
    if cached_panel.get("physical_pre_panel_rerun_count") != 0:
        raise RuntimeError("FAIL_PANEL_PROVENANCE: pre-panel rerun detected")

    expected_provenance = transition_provenance(config, env)
    validate_transition_provenance(
        expected_provenance,
        expected_provenance,
    )
    frozen, panel_manifest = prepare_frozen_panel(config, env)
    if panel_manifest["ordered_state_ids"] != list(EXPECTED_PANEL_IDS):
        raise RuntimeError("FAIL_PANEL_PROVENANCE: panel order changed")
    frozen_observations = build_frozen_observations(
        config,
        encoder,
        frozen,
        panel_manifest["ordered_state_ids"],
    )
    if [
        row["observation_hash"] for row in frozen_observations
    ] != [
        EXPECTED_OBSERVATION_HASHES[state_id]
        for state_id in EXPECTED_PANEL_IDS
    ]:
        raise RuntimeError("FAIL_PANEL_PROVENANCE: observation hashes changed")
    frozen_before = learner_observation_snapshot(
        policy,
        critic,
        frozen_observations,
    )
    cache_checks = {
        "physical_pre_panel_rerun_count_zero": True,
        "cached_snapshot_matches_source_learner": (
            canonical_learner_snapshot_hash(frozen_before)
            == canonical_learner_snapshot_hash(cached_panel["snapshots"])
        ),
        "cached_panel_order_exact": [
            int(row["evaluation_state_id"])
            for row in cached_panel["rows"]
        ] == list(EXPECTED_PANEL_IDS),
        "cached_observation_hashes_exact": [
            row["observation_hash"] for row in cached_panel["rows"]
        ] == [
            EXPECTED_OBSERVATION_HASHES[state_id]
            for state_id in EXPECTED_PANEL_IDS
        ],
        "cached_panel_all_valid": all(
            row["evaluation_valid"] for row in cached_panel["rows"]
        ),
        "cached_panel_identity_v8": all(
            row["identity_v8_interval_gate"]["all_checks_pass"]
            for row in cached_panel["rows"]
        ),
    }
    recomputed_cache_hash = panel_evidence_hash(
        checkpoint_hashes=checkpoint_file_hashes(source_paths),
        training_hashes=capture_training_hashes(policy, critic),
        rows=cached_panel["rows"],
        snapshots=cached_panel["snapshots"],
        advisories=cached_panel["advisories"],
        phases=cached_panel["phases"],
        actions=cached_panel["actions"],
    )
    cache_checks["cached_evidence_hash_exact"] = (
        recomputed_cache_hash == cached_panel["evidence_hash"]
    )
    cache_audit = {
        "schema_version": "identity_minipilot_cached_panel_chain_v1",
        "update": update,
        "source_checkpoint": str(source_checkpoint),
        "cached_panel_evidence_hash": cached_panel["evidence_hash"],
        "recomputed_evidence_hash": recomputed_cache_hash,
        "checks": cache_checks,
        "all_checks_pass": all(cache_checks.values()),
    }
    atomic_write_json(update_dir / "cached_panel_audit.json", cache_audit)
    if not cache_audit["all_checks_pass"]:
        raise RuntimeError("FAIL_PANEL_PROVENANCE: cached panel failed")
    panel_manifest = {
        **panel_manifest,
        "schema_version": "identity_minipilot_cached_panel_v1",
        "cached_pre_panel_evidence_hash": cached_panel["evidence_hash"],
        "physical_pre_panel_rerun_count": 0,
        "observation_hashes": [
            {
                "state_id": int(row["state_id"]),
                "label": row["label"],
                "observation_hash": row["observation_hash"],
            }
            for row in frozen_observations
        ],
    }

    transition_rows: list[dict[str, Any]] = []
    transition_hashes: list[str] = []
    rollout_advisories: list[dict[str, Any]] = []
    rollout_phases: list[dict[str, Any]] = []
    rollout_actions: list[dict[str, Any]] = []
    fairness_rows: list[dict[str, Any]] = []
    required_steps = list(range(4 * source_update, 4 * update))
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
            "update": update,
            "transition_index": transition_index,
            "transition_offset": transition_index,
            "global_step": global_step,
            "source_checkpoint": str(source_checkpoint.resolve()),
            "source_checkpoint_hashes": checkpoint_file_hashes(source_paths),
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
            "schema_version": "identity_minipilot_failure_manifest_v1",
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
                    run_dir=update_dir,
                    failure_manifest=failure_manifest,
                    update_index=update,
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
                source=f"fresh_identity_update{update}_rollout",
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
                update=update,
                transition=transition_index,
                source=f"fresh_identity_update{update}_rollout",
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
                "identity_v8_contract": identity_gate["all_checks_pass"],
            }
            combined_gate["all_checks_pass"] = all(
                value
                for key, value in combined_gate.items()
                if key != "all_checks_pass"
            )
            exported.update(
                {
                    "source_checkpoint": str(source_checkpoint.resolve()),
                    "source_checkpoint_hashes": checkpoint_file_hashes(
                        source_paths
                    ),
                    "source_policy_hash": source_policy_hash,
                    "source_critic_hash": source_critic_hash,
                    "checkpoint_policy_version": source_update,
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
                update_dir
                / "transition_packages"
                / f"update_{update:03d}_transition_{transition_index:03d}.pkl"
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
                    raise RuntimeError(
                        "FAIL_IDENTITY_CONTRACT: interval identity failed"
                    )
                raise RuntimeError(
                    "FAIL_NUMERICAL_OR_SAFETY: transition hard gate failed"
                )
        except Exception:
            atomic_write_json(
                update_dir
                / "transition_packages"
                / (
                    f"update_{update:03d}_transition_"
                    f"{transition_index:03d}_failure_context.json"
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
            update_dir / f"rollout_transitions_update_{update:03d}.json",
            transition_rows,
        )
        write_csv(
            update_dir / f"rollout_transitions_update_{update:03d}.csv",
            transition_rows,
        )
        global_step += 1
        episode_step += 1
        if bool(transition["truncated"]):
            episode_index += 1
            episode_step = 0
    rollout_seconds = time.perf_counter() - rollout_started

    integrity = shared.validate_on_policy_batch(
        update,
        transition_hashes,
        historical_hashes,
        transition_hashes_by_update,
        source_policy_hash,
        source_critic_hash,
        transition_rows,
        policy,
        critic,
        rollout,
    )
    integrity["checks"].update(
        {
            "sampled_actions_exactly_four": len(transition_rows) == 4,
            "rollout_entries_exactly_four": len(rollout) == 4,
            "global_steps_exact": [
                int(row["global_step"]) for row in transition_rows
            ] == required_steps,
            "all_from_explicit_source_checkpoint": all(
                row["source_checkpoint"] == str(source_checkpoint.resolve())
                for row in transition_rows
            ),
            "single_checkpoint_policy_version": {
                row["checkpoint_policy_version"]
                for row in transition_rows
            } == {source_update},
            "all_fast_intervals_identity_v8": all(
                row["identity_v8_interval_gate"]["all_checks_pass"]
                for row in transition_rows
            ),
            "total_consumed_before_update_exact": (
                rollout.total_consumed == 4 * source_update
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
    integrity["all_checks_pass"] = all(integrity["checks"].values())
    atomic_write_json(
        update_dir / f"on_policy_integrity_gate_update_{update:03d}.json",
        integrity,
    )
    if not integrity["all_checks_pass"]:
        raise RuntimeError("FAIL_ON_POLICY_INTEGRITY: batch failed")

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
        raise RuntimeError("FAIL_NUMERICAL_OR_SAFETY: nonfinite learner")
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
        "schema_version": "identity_stage2_minipilot_transaction_v1",
        "update": update,
        "source_commit": SOURCE_COMMIT,
        "source_checkpoint": str(source_checkpoint.resolve()),
        "source_checkpoint_hashes": checkpoint_file_hashes(source_paths),
        "source_expected_identity": source_expected,
        "source_policy_hash": source_policy_hash,
        "source_critic_hash": source_critic_hash,
        "source_training_hashes": source_training_hashes,
        "rollout_state": copy.deepcopy(rollout.state_dict()),
        "post_rollout_environment_snapshot": copy.deepcopy(
            env.get_full_snapshot()
        ),
        "policy_rng_state": copy.deepcopy(policy_rng.bit_generator.state),
        "numpy_rng_state": copy.deepcopy(np.random.get_state()),
        "python_rng_state": copy.deepcopy(random.getstate()),
        "transition_hashes": transition_hashes,
        "transition_steps": required_steps,
        "transition_rows": transition_rows,
        "rollout_observation_hashes": [
            row["observation_hash"] for row in rollout_observation_rows
        ],
        "rollout_learner_snapshot_hash": (
            canonical_learner_snapshot_hash(rollout_before)
        ),
        "frozen_panel": panel_manifest,
        "frozen_observations": frozen_observations,
        "frozen_learner_snapshot_hash": (
            canonical_learner_snapshot_hash(frozen_before)
        ),
        "progression": progression,
        "implementation_identity": compact_source_identity(source_identity),
        "cached_panel_evidence_hash": cached_panel["evidence_hash"],
    }
    transaction_package["transaction_hash"] = transaction_payload_hash(
        transaction_package
    )
    transaction_path = update_dir / f"update_{update:03d}_transaction.pkl"
    atomic_write_pickle(transaction_path, transaction_package)
    atomic_write_json(
        update_dir / f"update_{update:03d}_transaction_manifest.json",
        {
            "schema_version": transaction_package["schema_version"],
            "transaction_hash": transaction_package["transaction_hash"],
            "source_checkpoint": transaction_package["source_checkpoint"],
            "source_checkpoint_hashes": transaction_package[
                "source_checkpoint_hashes"
            ],
            "transition_hashes": transition_hashes,
            "transition_steps": required_steps,
            "rollout_size": len(rollout),
            "rollout_total_consumed": rollout.total_consumed,
            "full_transaction_package": str(transaction_path.resolve()),
        },
    )

    checkpoint_dir = update_dir / f"checkpoint_{update:03d}"
    expected_output = (
        update_dir / f"checkpoint_{update:03d}_expected_identity.json"
    )
    transaction_output = update_dir / "transaction_worker_result.json"
    worker = subprocess.run(
        [
            sys.executable,
            "-m",
            worker_module,
            "--mode",
            "transaction",
            "--update",
            str(update),
            "--transaction",
            str(transaction_path),
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--expected",
            str(expected_output),
            "--output",
            str(transaction_output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    atomic_write_text(update_dir / "transaction_worker.stdout.log", worker.stdout)
    atomic_write_text(update_dir / "transaction_worker.stderr.log", worker.stderr)
    transaction_worker = json.loads(
        transaction_output.read_text(encoding="utf-8")
    )
    if worker.returncode != 0 or not (
        transaction_worker.get("all_checks_pass") is True
        and transaction_worker.get("checkpoint_saved") is True
    ):
        raise RuntimeError(
            f"{transaction_worker.get('classification', 'FAIL_PERSISTENCE_GATE')}: "
            f"{transaction_worker.get('error', 'worker refused persistence')}"
        )

    reload_output = (
        update_dir / f"checkpoint_{update:03d}_reload_and_post_panel.json"
    )
    reload_process = subprocess.run(
        [
            sys.executable,
            "-m",
            worker_module,
            "--mode",
            "reload",
            "--update",
            str(update),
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
        update_dir / "reload_worker.stdout.log",
        reload_process.stdout,
    )
    atomic_write_text(
        update_dir / "reload_worker.stderr.log",
        reload_process.stderr,
    )
    fresh_reload = json.loads(reload_output.read_text(encoding="utf-8"))
    if reload_process.returncode != 0 or not fresh_reload.get(
        "all_checks_pass",
        False,
    ):
        raise RuntimeError(
            "FAIL_CHECKPOINT_PROVENANCE: fresh reload/post panel failed"
        )

    post_rows = fresh_reload["post_update_frozen_rows"]
    post_snapshots = fresh_reload[
        "post_update_frozen_observation_snapshots"
    ]
    adjacent_diagnostics = augment_policy_diagnostics(
        exact_policy_and_critic_diagnostics(
            frozen_before,
            post_snapshots,
        ),
        frozen_before,
        post_snapshots,
    )
    worker_diagnostics = transaction_worker[
        "frozen_policy_critic_diagnostics"
    ]
    if (
        adjacent_diagnostics[
            "mean_combined_active_head_kl_old_to_new"
        ]
        != worker_diagnostics[
            "mean_combined_active_head_kl_old_to_new"
        ]
        or adjacent_diagnostics["mean_critic_value_relative_change"]
        != worker_diagnostics["mean_critic_value_relative_change"]
    ):
        raise RuntimeError(
            "FAIL_CHECKPOINT_PROVENANCE: worker/reload diagnostics differ"
        )
    cumulative_diagnostics = augment_policy_diagnostics(
        exact_policy_and_critic_diagnostics(
            baseline_snapshots,
            post_snapshots,
        ),
        baseline_snapshots,
        post_snapshots,
    )
    cumulative_flags = {
        "mean_combined_kl_above_0p09": (
            cumulative_diagnostics[
                "mean_combined_active_head_kl_old_to_new"
            ] > 0.09
        ),
        "maximum_combined_kl_above_0p18": (
            cumulative_diagnostics[
                "maximum_state_combined_active_head_kl"
            ] > 0.18
        ),
        "diagnostic_only": True,
    }
    all_advisories = [
        *cached_panel["advisories"],
        *rollout_advisories,
        *fresh_reload["post_update_advisories"],
    ]
    solver_audit = aggregate_solver_gate(
        cached_panel["rows"],
        transition_rows,
        post_rows,
        all_advisories,
    )
    if not solver_audit["all_checks_pass"]:
        raise RuntimeError(
            "FAIL_NUMERICAL_OR_SAFETY: aggregate solver audit failed"
        )
    residual_audit = {
        "cached_pre_panel": solver_native_residual_summary(
            cached_panel["advisories"]
        ),
        "rollout": solver_native_residual_summary(rollout_advisories),
        "post_panel": solver_native_residual_summary(
            fresh_reload["post_update_advisories"]
        ),
    }
    legacy_profile = runtime_microprofile([*transition_rows, *post_rows])
    detailed_profile = detailed_runtime_profile(
        [*transition_rows, *post_rows]
    )
    if not legacy_profile["all_checks_pass"]:
        raise RuntimeError("FAIL_NUMERICAL_OR_SAFETY: runtime ledger failed")
    if not detailed_profile["all_checks_pass"]:
        raise RuntimeError(
            "FAIL_NUMERICAL_OR_SAFETY: detailed runtime ledger failed"
        )
    fairness_audit = shared.aggregate_fairness_audit(
        fairness_rows,
        transition_rows,
        [*cached_panel["rows"], *post_rows],
        [
            *cached_panel["actions"],
            *rollout_actions,
            *fresh_reload["post_update_action_rows"],
        ],
        [
            *cached_panel["phases"],
            *rollout_phases,
            *fresh_reload["post_update_phase_rows"],
        ],
    )
    source_after = checkpoint_fingerprint(source_checkpoint)
    if not fingerprints_match(source_before, source_after):
        raise RuntimeError(
            "FAIL_CHECKPOINT_PROVENANCE: source checkpoint changed"
        )
    return {
        "schema_version": "identity_stage2_minipilot_update_result_v1",
        "update": update,
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_audit": source_audit,
        "source_checkpoint_unchanged": True,
        "cached_panel_audit": cache_audit,
        "physical_pre_panel_rerun_count": 0,
        "transition_steps": required_steps,
        "transition_hashes": transition_hashes,
        "transition_rows": transition_rows,
        "on_policy_integrity": integrity,
        "rollout_advisories": rollout_advisories,
        "rollout_phases": rollout_phases,
        "rollout_actions": rollout_actions,
        "fairness_rows": fairness_rows,
        "transaction_worker": transaction_worker,
        "checkpoint": str(checkpoint_dir),
        "expected_identity_path": str(expected_output),
        "expected_identity": json.loads(
            expected_output.read_text(encoding="utf-8")
        ),
        "fresh_reload": fresh_reload,
        "post_update_frozen_rows": post_rows,
        "adjacent_frozen_policy_diagnostics": adjacent_diagnostics,
        "cumulative_from_checkpoint007_policy_diagnostics": (
            cumulative_diagnostics
        ),
        "cumulative_kl_flags": cumulative_flags,
        "solver_advisory_audit": solver_audit,
        "solver_native_residual_audit": residual_audit,
        "fairness_audit": fairness_audit,
        "runtime": {
            "rollout_collection_seconds": rollout_seconds,
            "post_evaluation_seconds": fresh_reload["timings"][
                "post_evaluation_seconds"
            ],
            "legacy_microprofile": legacy_profile,
            "detailed_microprofile": detailed_profile,
            "rollout_exclusive": phase_exclusive_runtime(
                phase_wall_seconds=rollout_seconds,
                rows=transition_rows,
                phase="fresh_rollout",
            ),
            "post_exclusive": phase_exclusive_runtime(
                phase_wall_seconds=float(
                    fresh_reload["timings"]["post_evaluation_seconds"]
                ),
                rows=post_rows,
                phase="post_update_frozen_evaluation",
            ),
        },
        "next_cached_panel": _source_cache_from_reload(fresh_reload),
        "classification": f"PASS_UPDATE_{update}",
        "all_checks_pass": True,
    }


def render_local_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Identity-v8 Updates 8-10 Mini-Pilot",
        "",
        f"- Classification: `{summary['primary_classification']}`",
        f"- Completed updates: `{summary['completed_updates']}`",
        f"- Last valid checkpoint: `{summary['last_valid_checkpoint']}`",
        f"- Checkpoint 007 unchanged: `{summary['checkpoint_007_unchanged']}`",
        f"- Update 11 attempted: `{summary['update_11_attempted']}`",
        "",
        "This is a three-update smoke with four transitions per update. It "
        "does not establish convergence or policy improvement.",
    ]
    for result in summary["updates"]:
        worker = result["transaction_worker"]
        post = result["post_update_frozen_rows"]
        lines.extend(
            [
                "",
                f"## Update {result['update']}",
                "",
                f"- Steps: `{result['transition_steps']}`",
                f"- Checkpoint: `{result['checkpoint']}`",
                f"- Actor loss: `{worker['optimizer']['actor_loss']}`",
                f"- Critic loss: `{worker['optimizer']['critic_loss']}`",
                "- Frozen rewards: `"
                + str([float(row["final_reward"]) for row in post])
                + "`",
            ]
        )
    return "\n".join(lines) + "\n"


def run_controller(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {run_dir}")
    validate_checkpoint_location(SOURCE_CHECKPOINT, 7)
    source007_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    started_utc = utc_now()
    classification = "FAIL_NUMERICAL_OR_SAFETY"
    stop_reason = "mini-pilot did not reach guarded completion"
    stage = "git_preflight"
    completed_updates: list[int] = []
    attempted_updates: list[int] = []
    update_results: list[dict[str, Any]] = []
    failure: dict[str, Any] = {}
    source_identity: dict[str, Any] = {}
    git_preflight: dict[str, Any] = {}
    source_cache_audit: dict[str, Any] = {}
    last_valid_checkpoint = SOURCE_CHECKPOINT
    update11_attempted = False
    recorder = Stage2CanonicalRecorder()
    recorder.install()
    atomic_write_json(
        run_dir / "run_manifest.json",
        {
            "schema_version": "identity_stage2_minipilot_008_010_manifest_v1",
            "source_commit": SOURCE_COMMIT,
            "source_branch": SOURCE_BRANCH,
            "output_branch": OUTPUT_BRANCH,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_hashes": EXPECTED_SOURCE_HASHES,
            "authorized_updates": list(UPDATES),
            "update_11_authorized": False,
            "four_fresh_transitions_per_update": True,
            "global_steps": {
                "8": [28, 29, 30, 31],
                "9": [32, 33, 34, 35],
                "10": [36, 37, 38, 39],
            },
            "production_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            "M4_hash": EXPECTED_M4_HASH,
            "M4_schema": EXPECTED_M4_SCHEMA,
            "realized_gap_schema": EXPECTED_GAP_SCHEMA,
            "duration_fixed": 2,
            "duration_head_policy_gradient_masked": True,
            "physical_pre_panel_rerun_authorized": False,
        },
    )
    try:
        git_preflight = git_preflight_audit(
            args.verified_remote_source_hash
        )
        atomic_write_json(run_dir / "git_preflight.json", git_preflight)
        if not git_preflight["all_checks_pass"]:
            classification = "FAIL_GIT_PREFLIGHT"
            raise RuntimeError("Git preflight failed")

        stage = "source_checkpoint_and_cache"
        seed_status = seed_everything(SEED)
        source_identity = collect_source_implementation_hashes(
            ROOT,
            critical_files=(
                *CRITICAL_IMPLEMENTATION_FILES,
                "core/solver_advisory.py",
                "solvers/fd_reduced_sdp.py",
                "envs/protocol_env.py",
                "diagnostics/soft_fairness_updates_005_006.py",
                "diagnostics/identity_stage2_update7.py",
                "diagnostics/identity_stage2_minipilot_008_010.py",
            ),
        )
        atomic_write_json(
            run_dir / "source_implementation_hashes.json",
            source_identity,
        )
        source_cache_audit = validate_update7_source_and_cache()
        atomic_write_json(
            run_dir / "checkpoint007_source_and_cache_audit.json",
            source_cache_audit,
        )
        if not source_cache_audit["all_checks_pass"]:
            classification = "FAIL_PANEL_PROVENANCE"
            raise RuntimeError("checkpoint_007 source/cache validation failed")
        baseline_snapshots = source_cache_audit["cached_panel"]["snapshots"]
        current_checkpoint = SOURCE_CHECKPOINT
        current_expected = source_cache_audit["expected_identity"]
        current_cache = source_cache_audit["cached_panel"]

        prior_hashes, prior_sources = historical_transition_hashes()
        tracked_update7 = json.loads(
            TRACKED_UPDATE7_SUMMARY.read_text(encoding="utf-8")
        )
        prior_hashes.update(tracked_update7["rollout"]["transition_hashes"])
        transition_hashes_by_update: dict[int, list[str]] = {}
        atomic_write_json(
            run_dir / "historical_transition_hash_manifest.json",
            {
                "prior_hash_count": len(prior_hashes),
                "prior_sources": prior_sources,
                "tracked_update7_hashes": tracked_update7["rollout"][
                    "transition_hashes"
                ],
            },
        )

        for update in UPDATES:
            stage = f"update_{update}"
            attempted_updates.append(update)
            result = run_one_update(
                update=update,
                run_dir=run_dir,
                source_checkpoint=current_checkpoint,
                source_expected=current_expected,
                cached_panel=current_cache,
                source_identity=source_identity,
                historical_hashes=prior_hashes,
                transition_hashes_by_update=transition_hashes_by_update,
                baseline_snapshots=baseline_snapshots,
                recorder=recorder,
            )
            update_results.append(result)
            completed_updates.append(update)
            transition_hashes_by_update[update] = result[
                "transition_hashes"
            ]
            prior_hashes.update(result["transition_hashes"])
            current_checkpoint = Path(result["checkpoint"]).resolve()
            current_expected = result["expected_identity"]
            current_cache = result["next_cached_panel"]
            last_valid_checkpoint = current_checkpoint
            atomic_write_json(
                run_dir / "incremental_minipilot_summary.json",
                {
                    "completed_updates": completed_updates,
                    "last_valid_checkpoint": str(last_valid_checkpoint),
                    "updates": update_results,
                    "checkpoint_007_unchanged": fingerprints_match(
                        source007_before,
                        checkpoint_fingerprint(SOURCE_CHECKPOINT),
                    ),
                },
            )

        classification = "PASS_IDENTITY_MINIPILOT_008_010"
        stop_reason = (
            "Updates 8, 9, and 10 each consumed four fresh transitions, "
            "executed one critic then one actor step, passed fixed gates, "
            "persisted, independently reloaded, and passed the frozen panel"
        )
    except Exception as exc:
        underlying = str(exc).split(":", 1)[0]
        if classification == "FAIL_GIT_PREFLIGHT":
            pass
        elif not completed_updates:
            classification = "FAIL_UPDATE8_BEFORE_PERSISTENCE"
        elif completed_updates == [8]:
            classification = "EARLY_STOP_AFTER_UPDATE8"
        elif completed_updates == [8, 9]:
            classification = "EARLY_STOP_AFTER_UPDATE9"
        elif underlying in PRIMARY_CLASSIFICATIONS:
            classification = underlying
        else:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
        stop_reason = f"{type(exc).__name__}: {exc}"
        failure = {
            "stage": stage,
            "underlying_classification": underlying,
            "primary_classification": classification,
            "reason": stop_reason,
            "traceback": traceback.format_exc(),
            "completed_updates": completed_updates,
            "last_valid_checkpoint": str(last_valid_checkpoint),
            "failed_action_discarded": False,
            "replacement_action_collected": False,
            "incomplete_batch_consumed": False,
        }
        atomic_write_json(run_dir / "failure.json", failure)
    finally:
        recorder.restore()
        source007_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
        source007_unchanged = fingerprints_match(
            source007_before,
            source007_after,
        )
        if not source007_unchanged:
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            stop_reason = "checkpoint_007 fingerprint changed"
        if classification not in PRIMARY_CLASSIFICATIONS:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
        summary = {
            "schema_version": "identity_stage2_minipilot_008_010_run_v1",
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            "total_wall_seconds": time.perf_counter() - started,
            "primary_classification": classification,
            "stop_reason": stop_reason,
            "git_preflight": git_preflight,
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_hashes": EXPECTED_SOURCE_HASHES,
            "source_checkpoint_before": source007_before,
            "source_checkpoint_after": source007_after,
            "checkpoint_007_unchanged": source007_unchanged,
            "source_cache_audit": source_cache_audit,
            "implementation_identity": (
                compact_source_identity(source_identity)
                if source_identity
                else {}
            ),
            "seed_status": locals().get("seed_status"),
            "attempted_updates": attempted_updates,
            "completed_updates": completed_updates,
            "updates": update_results,
            "last_valid_checkpoint": str(last_valid_checkpoint),
            "failure": failure,
            "update_11_attempted": update11_attempted,
            "convergence_claimed": False,
            "policy_improvement_claimed": False,
        }
        atomic_write_json(
            run_dir / "identity_stage2_minipilot_008_010_summary.json",
            summary,
        )
        atomic_write_text(
            run_dir / "IDENTITY_STAGE2_MINIPILOT_008_010_REPORT.md",
            render_local_report(summary),
        )
        print(
            json.dumps(
                {
                    "primary_classification": classification,
                    "completed_updates": completed_updates,
                    "last_valid_checkpoint": str(last_valid_checkpoint),
                    "checkpoint_007_unchanged": source007_unchanged,
                    "update_11_attempted": update11_attempted,
                    "run_dir": str(run_dir),
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        if classification != "PASS_IDENTITY_MINIPILOT_008_010":
            raise SystemExit(1)


def finalize_interrupted_run(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    incremental_path = run_dir / "incremental_minipilot_summary.json"
    if not incremental_path.is_file():
        raise FileNotFoundError("incremental mini-pilot summary is missing")
    incremental = json.loads(incremental_path.read_text(encoding="utf-8"))
    if incremental.get("completed_updates") != [8, 9]:
        raise RuntimeError("interrupted closeout requires accepted Updates 8 and 9")
    updates = incremental["updates"]
    checkpoint009 = Path(updates[-1]["checkpoint"]).resolve()
    expected009 = updates[-1]["expected_identity"]
    config, encoder, contract, paths009, loaded009 = load_components(
        checkpoint009
    )
    del config, encoder, contract
    checkpoint009_audit = audit_checkpoint(
        checkpoint009,
        9,
        expected009,
        loaded009,
    )
    update010_dir = run_dir / "update_010"
    rows_path = update010_dir / "rollout_transitions_update_010.json"
    partial_rows = (
        json.loads(rows_path.read_text(encoding="utf-8"))
        if rows_path.is_file()
        else []
    )
    package_files = sorted(
        (update010_dir / "transition_packages").glob(
            "update_010_transition_*.pkl"
        )
    )
    accepted_hashes = {
        transition_hash
        for result in updates
        for transition_hash in result["transition_hashes"]
    }
    partial_hashes = [
        str(row["transition_hash"]) for row in partial_rows
    ]
    checks = {
        "checkpoint009_audit_passed": checkpoint009_audit["all_checks_pass"],
        "checkpoint009_file_hashes_exact": (
            checkpoint_file_hashes(paths009) == expected009["file_hashes"]
        ),
        "checkpoint009_rollout_empty": len(loaded009[4]) == 0,
        "checkpoint009_total_consumed_36": (
            loaded009[4].total_consumed == 36
        ),
        "exactly_two_partial_transitions": len(partial_rows) == 2,
        "partial_steps_36_37": [
            int(row["global_step"]) for row in partial_rows
        ] == [36, 37],
        "partial_hashes_unique": len(set(partial_hashes)) == 2,
        "partial_hashes_not_accepted_before": (
            not accepted_hashes.intersection(partial_hashes)
        ),
        "two_atomic_replay_packages": len(package_files) == 2,
        "no_update10_transaction_package": not (
            update010_dir / "update_010_transaction.pkl"
        ).exists(),
        "no_update10_optimizer_worker": not (
            update010_dir / "transaction_worker_result.json"
        ).exists(),
        "no_checkpoint010": not (
            update010_dir / "checkpoint_010"
        ).exists(),
        "no_update10_expected_identity": not (
            update010_dir / "checkpoint_010_expected_identity.json"
        ).exists(),
        "checkpoint007_unchanged": fingerprints_match(
            updates[0]["transaction_worker"]["checkpoint_007_before"],
            checkpoint_fingerprint(SOURCE_CHECKPOINT),
        ),
    }
    interruption_audit = {
        "schema_version": "identity_minipilot_interrupted_update010_audit_v1",
        "classification": "EARLY_STOP_AFTER_UPDATE9",
        "reason": (
            "execution-time limit interrupted Update 10 after two atomic "
            "transitions; the partial batch is unconsumed and permanently "
            "ineligible for reuse or replacement"
        ),
        "checkpoint009": str(checkpoint009),
        "checkpoint009_audit": checkpoint009_audit,
        "partial_transition_steps": [
            int(row["global_step"]) for row in partial_rows
        ],
        "partial_transition_hashes": partial_hashes,
        "partial_replay_packages": [str(path.resolve()) for path in package_files],
        "partial_batch_consumed": False,
        "gae_attempted": False,
        "critic_optimizer_steps": 0,
        "actor_optimizer_steps": 0,
        "checkpoint010_saved": False,
        "replacement_actions_collected": 0,
        "discarded_actions": 0,
        "partial_batch_reuse_authorized": False,
        "update10_restart_authorized": False,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    atomic_write_json(
        run_dir / "interrupted_update_010_audit.json",
        interruption_audit,
    )
    if not interruption_audit["all_checks_pass"]:
        raise RuntimeError("interrupted Update 10 audit failed")
    source_before = updates[0]["transaction_worker"][
        "checkpoint_007_before"
    ]
    source_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    summary = {
        "schema_version": "identity_stage2_minipilot_008_010_run_v1",
        "started_utc": json.loads(
            (run_dir / "run_manifest.json").read_text(encoding="utf-8")
        ).get("started_utc"),
        "finished_utc": utc_now(),
        "total_wall_seconds": None,
        "primary_classification": "EARLY_STOP_AFTER_UPDATE9",
        "stop_reason": interruption_audit["reason"],
        "git_preflight": json.loads(
            (run_dir / "git_preflight.json").read_text(encoding="utf-8")
        ),
        "source_commit": SOURCE_COMMIT,
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "source_checkpoint_hashes": EXPECTED_SOURCE_HASHES,
        "source_checkpoint_before": source_before,
        "source_checkpoint_after": source_after,
        "checkpoint_007_unchanged": fingerprints_match(
            source_before,
            source_after,
        ),
        "source_cache_audit": json.loads(
            (
                run_dir / "checkpoint007_source_and_cache_audit.json"
            ).read_text(encoding="utf-8")
        ),
        "implementation_identity": compact_source_identity(
            json.loads(
                (
                    run_dir / "source_implementation_hashes.json"
                ).read_text(encoding="utf-8")
            )
        ),
        "attempted_updates": [8, 9, 10],
        "completed_updates": [8, 9],
        "updates": updates,
        "partial_update_010": interruption_audit,
        "last_valid_checkpoint": str(checkpoint009),
        "failure": {
            "stage": "update_010_transition_collection",
            "primary_classification": "EARLY_STOP_AFTER_UPDATE9",
            "reason": interruption_audit["reason"],
            "incomplete_batch_consumed": False,
            "optimizer_attempted": False,
            "checkpoint_010_saved": False,
        },
        "update_11_attempted": False,
        "convergence_claimed": False,
        "policy_improvement_claimed": False,
    }
    atomic_write_json(
        run_dir / "identity_stage2_minipilot_008_010_summary.json",
        summary,
    )
    atomic_write_text(
        run_dir / "IDENTITY_STAGE2_MINIPILOT_008_010_REPORT.md",
        render_local_report(summary),
    )
    print(
        json.dumps(
            {
                "primary_classification": summary["primary_classification"],
                "completed_updates": summary["completed_updates"],
                "last_valid_checkpoint": summary["last_valid_checkpoint"],
                "partial_update10_steps": interruption_audit[
                    "partial_transition_steps"
                ],
                "checkpoint_007_unchanged": summary[
                    "checkpoint_007_unchanged"
                ],
                "update_11_attempted": False,
                "run_dir": str(run_dir),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


def main() -> None:
    args = parse_args()
    if args.mode == "transaction":
        run_transaction_worker(args)
    elif args.mode == "reload":
        run_reload_worker(args)
    elif args.mode == "finalize-interrupted":
        finalize_interrupted_run(args)
    else:
        run_controller(args)


if __name__ == "__main__":
    main()
