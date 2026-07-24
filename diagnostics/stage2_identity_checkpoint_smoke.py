from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import pickle
from typing import Any
import warnings

import numpy as np

from core.continuous_ports import continuous_positions_to_feasible_normalized
from core.types import ContinuousPlacementTopAction
from diagnostics.failed_transition_rate_domain_repair_update2 import (
    checkpoint_paths,
)
from diagnostics.layer1_five_update_smoke import (
    HBF_MODE,
    SEED,
    TrainerContract,
    capture_training_hashes,
)
from diagnostics.layer1_updates_002_003_smoke import build_components
from diagnostics.stage2_basis_stability import ROOT, file_sha256, write_json
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    load_continuous_stage1_config,
    migrate_continuous_checkpoint_hbf_implementation,
    migrate_environment_snapshot_hbf_identity,
)


SOURCE_CHECKPOINT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260722_soft_fairness_update4_retry05"
    / "checkpoint_004"
)
MATCHED_STATES = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_layer1_five_update_smoke_01"
    / "matched_evaluation_states.pkl"
)
DEFAULT_OUTPUT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260724_stage2_production_basis_stability"
)
SOURCE_M4_HASH = (
    "61896b99bfc104a7182a6afd350fd941ffe8732bce04399c124b867485dc78ae"
)
SOURCE_M4_SCHEMA = "mode_specific_v7"
TARGET_M4_HASH = (
    "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"
)
TARGET_M4_SCHEMA = "mode_specific_v8"
EVALUATION_STATE_IDS = (2, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Migrate checkpoint 004 and run two no-training matched states"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _checkpoint005_fingerprint() -> dict[str, Any]:
    directory = (
        ROOT
        / "runs"
        / "layer1_continuous_16rf"
        / "20260723_terminal_solver_failure_update5"
        / "checkpoint_005"
    )
    files = sorted(path for path in directory.glob("*") if path.is_file())
    return {
        "preexisting": directory.is_dir(),
        "directory": str(directory),
        "files": {
            path.name: {
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            for path in files
        },
    }


def _record_hard_checks(record: dict[str, Any]) -> dict[str, bool]:
    result = record["realized_gap"].hbf_result
    audit = dict(result.audit or {})
    return {
        "hbf_status_ok": result.status == "ok",
        "identity_parameterization_used": (
            audit.get("m4_stage2_parameterization_used")
            == "identity_zero_slack"
        ),
        "identity_hash_active": (
            audit.get("effective_hbf_algorithm_hash") == TARGET_M4_HASH
            and audit.get("hbf_algorithm_hash_schema") == TARGET_M4_SCHEMA
        ),
        "raw_postchecks_pass": (
            audit.get("raw_stage2_candidate_passed_all_postchecks") is True
        ),
        "raw_power_valid": audit.get("raw_covariance_power_valid") is True,
        "physical_power_valid": (
            audit.get("physical_power_budget_valid") is True
        ),
        "factorized_power_valid": (
            audit.get("post_factorization_power_valid") is True
        ),
        "gamma_fraction_one": (
            audit.get("factorized_hbf_gamma_fraction") == 1.0
        ),
        "active_rate_fraction_one": (
            audit.get("active_user_rate_target_fraction") == 1.0
        ),
        "factorization_valid": audit.get("factorization_valid") is True,
        "actual_hbf_authority": (
            audit.get("actual_hbf_reward_authority_confirmed") is True
        ),
        "finite_sensing_utility": bool(
            audit.get("sensing_utility_hbf") is not None
            and np.isfinite(float(audit["sensing_utility_hbf"]))
        ),
    }


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    migration_directory = output / "checkpoint_004_identity_migrated"
    report_path = output / "checkpoint_004_identity_migration_and_smoke.json"
    if migration_directory.exists() or report_path.exists():
        raise FileExistsError("refusing to overwrite checkpoint migration evidence")
    before_checkpoint005 = _checkpoint005_fingerprint()

    config = load_continuous_stage1_config(
        DEFAULT_CONTINUOUS_CONFIG,
        seed=SEED,
    )
    encoder = PermutationAwareTopStateEncoder(config)
    policy, critic, env, policy_rng, rollout = build_components(
        config,
        encoder,
        TrainerContract(),
    )
    source_paths = checkpoint_paths(SOURCE_CHECKPOINT)
    migrated_paths, migration = (
        migrate_continuous_checkpoint_hbf_implementation(
            source_paths,
            migration_directory,
            policy,
            critic,
            config,
            policy_rng,
            env,
            rollout,
            expected_source_hbf_hash=SOURCE_M4_HASH,
            expected_source_hbf_schema=SOURCE_M4_SCHEMA,
            migration_classification=(
                "stage2_identity_basis_metadata_only_migration"
            ),
            checkpoint_provenance={
                "stage2_production_basis_stability_gate": (
                    "PASS_SWITCH_TO_IDENTITY"
                ),
                "policy_update_run": False,
            },
            preserve_scheduler_calibration_on_identity_only_change=True,
        )
    )
    if migration["M4_effective_hash"] != TARGET_M4_HASH:
        raise RuntimeError("checkpoint migration produced the wrong M4 hash")
    if migration["M4_hash_schema"] != TARGET_M4_SCHEMA:
        raise RuntimeError("checkpoint migration produced the wrong M4 schema")
    if policy.optimizer_step != 4 or critic.optimizer_step != 4:
        raise RuntimeError("checkpoint migration changed optimizer counters")

    matched = pickle.loads(MATCHED_STATES.read_bytes())
    by_id = {
        int(row["metadata"]["evaluation_state_id"]): row for row in matched
    }
    learner_before = capture_training_hashes(policy, critic)
    smoke_rows: list[dict[str, Any]] = []
    for state_id in EVALUATION_STATE_IDS:
        frozen = by_id[state_id]
        migrated_snapshot, snapshot_migration = (
            migrate_environment_snapshot_hbf_identity(
                copy.deepcopy(frozen["snapshot"]),
                env,
                config,
            )
        )
        env.restore_full_snapshot(migrated_snapshot)
        encoded = encoder.encode(env.get_top_state())
        greedy = policy.greedy_action(encoded)
        action = ContinuousPlacementTopAction(
            stay=greedy.stay,
            target_positions_normalized=(
                greedy.target_positions_normalized.copy()
            ),
            duration=2,
        )
        action.validate(config)
        current_normalized = continuous_positions_to_feasible_normalized(
            encoded.current_positions_meters,
            config,
        )
        executed_target = (
            current_normalized
            if action.stay
            else action.target_positions_normalized
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = env.step_top(action)
        interval_checks = [
            _record_hard_checks(record) for record in env.last_fast_records
        ]
        smoke_rows.append(
            {
                "evaluation_state_id": state_id,
                "source_snapshot_hash": frozen["metadata"]["snapshot_hash"],
                "snapshot_migration": snapshot_migration,
                "stay": action.stay,
                "duration": action.duration,
                "executed_target_hash": __import__("hashlib")
                .sha256(np.ascontiguousarray(executed_target).view(np.uint8))
                .hexdigest(),
                "top_reward": float(result.reward),
                "sensing_utility": float(result.sensing_avg),
                "mean_rate_bps": float(np.mean(result.rate_avg)),
                "interval_count": len(interval_checks),
                "interval_checks": interval_checks,
                "all_interval_checks_pass": all(
                    all(checks.values()) for checks in interval_checks
                ),
                "warning_count": len(caught),
                "invalid_log2_warning_count": sum(
                    "log2" in str(item.message).lower() for item in caught
                ),
            }
        )

    learner_after = capture_training_hashes(policy, critic)
    after_checkpoint005 = _checkpoint005_fingerprint()
    payload = {
        "schema_version": "stage2_identity_checkpoint004_smoke_v1",
        "source_checkpoint": str(SOURCE_CHECKPOINT),
        "migrated_checkpoint": {
            "actor": str(migrated_paths.actor),
            "critic": str(migrated_paths.critic),
            "metadata": str(migrated_paths.metadata),
            "state": str(migrated_paths.state),
        },
        "migration": migration,
        "matched_state_ids": list(EVALUATION_STATE_IDS),
        "matched_state_results": smoke_rows,
        "all_matched_states_pass": all(
            row["all_interval_checks_pass"]
            and row["invalid_log2_warning_count"] == 0
            for row in smoke_rows
        ),
        "learner_before": learner_before,
        "learner_after": learner_after,
        "learner_unchanged_by_smoke": learner_before == learner_after,
        "actor_optimizer_step": policy.optimizer_step,
        "critic_optimizer_step": critic.optimizer_step,
        "gae_run": False,
        "optimizer_step_run": False,
        "policy_update_run": False,
        "checkpoint_005_before": before_checkpoint005,
        "checkpoint_005_after": after_checkpoint005,
        "checkpoint_005_unchanged": (
            before_checkpoint005 == after_checkpoint005
        ),
        "checkpoint_005_created_by_audit": False,
    }
    write_json(report_path, payload)
    print(
        json.dumps(
            {
                "migration_identity_preserved": migration[
                    "identity_preserved"
                ],
                "all_matched_states_pass": payload[
                    "all_matched_states_pass"
                ],
                "learner_unchanged": payload["learner_unchanged_by_smoke"],
                "optimizer_steps": [
                    policy.optimizer_step,
                    critic.optimizer_step,
                ],
                "checkpoint_005_unchanged": payload[
                    "checkpoint_005_unchanged"
                ],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
