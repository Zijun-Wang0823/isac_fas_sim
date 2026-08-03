from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from diagnostics.identity_stage2_update5 import (
    checkpoint_fingerprint,
    fingerprints_match,
    scheduler_calibration_hash,
    value_hash,
)
from diagnostics.stage2_v12_migration import (
    _load_target as _load_v12_target,
    _target_environment as _target_v12_environment,
)
from diagnostics.stage2_v13_evaluation import (
    CHECKPOINT013,
    RUN_DIR,
    activate_v13_environment,
    load_v13_target,
)
from solvers.stage2_scaled_identity import (
    V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH,
    V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
    V13_FALLBACK_CLASSIFIER,
    V13_STAGE2_NUMERICAL_CONTRACT_HASH,
)
from train.continuous_stage1_common import (
    migrate_continuous_checkpoint_hbf_implementation,
    semantic_value_sha256,
)


MIGRATION_DIR = RUN_DIR / "migration_checkpoint_013_v13"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def reload_worker(checkpoint: Path, output: Path) -> dict[str, Any]:
    (
        _config,
        _encoder,
        _contract,
        paths,
        policy,
        critic,
        env,
        policy_rng,
        rollout,
        metadata,
        state,
    ) = load_v13_target(checkpoint)
    runtime = env._hbf_runtime_metadata()
    continuation = env.get_continuation_state()
    snapshot = state["environment_snapshot"]
    provenance = metadata.get("checkpoint_provenance", {})
    checks = {
        "actor_counter_13": policy.optimizer_step == 13,
        "critic_counter_13": critic.optimizer_step == 13,
        "rollout_empty": len(rollout) == 0,
        "rollout_consumed_52": rollout.total_consumed == 52,
        "next_global_step_52": int(metadata["next_global_step"]) == 52,
        "completed_global_step_51": int(metadata["completed_global_step"]) == 51,
        "v13_schema_exact": runtime["stage2_numerical_schema"]
        == V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
        "v13_contract_exact": runtime["stage2_numerical_contract_hash"]
        == V13_STAGE2_NUMERICAL_CONTRACT_HASH,
        "v13_classifier_exact": runtime["stage2_fallback_classifier"]
        == V13_FALLBACK_CLASSIFIER,
        "v13_allowlist_exact": runtime["stage2_failure_allowlist_hash"]
        == V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH,
        "migration_lineage_present": bool(provenance.get("v13_clarabel_allowlist_migration")),
        "environment_reload_exact": semantic_value_sha256(snapshot)
        == semantic_value_sha256(env.get_full_snapshot()),
        "scheduler_calibration_exact": scheduler_calibration_hash(
            snapshot["scheduler_state"]
        )
        == scheduler_calibration_hash(continuation["scheduler_state"]),
    }
    payload = {
        "schema_version": "stage2_v13_checkpoint013_fresh_reload_v1",
        "checkpoint": str(checkpoint.resolve()),
        "file_hashes": checkpoint_fingerprint(checkpoint)["files"],
        "identity": {
            "actor_parameter_hash": policy.checksum(),
            "critic_parameter_hash": critic.checksum(),
            "policy_rng_hash": value_hash(policy_rng.bit_generator.state),
            "rollout_hash": value_hash(rollout.state_dict()),
            "environment_semantic_hash": semantic_value_sha256(
                env.get_full_snapshot()
            ),
            "scheduler_calibration_hash": scheduler_calibration_hash(
                continuation["scheduler_state"]
            ),
        },
        "runtime": runtime,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "paths": {
            "actor": str(paths.actor),
            "critic": str(paths.critic),
            "metadata": str(paths.metadata),
            "state": str(paths.state),
        },
    }
    _write_json(output, payload)
    return payload


def run_migration(run_dir: Path = RUN_DIR) -> dict[str, Any]:
    destination = run_dir / MIGRATION_DIR.name
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite migration target: {destination}")
    source_before = checkpoint_fingerprint(CHECKPOINT013)
    (
        config,
        _encoder,
        _contract,
        source_paths,
        policy,
        critic,
        source_env,
        policy_rng,
        rollout,
        metadata,
        _state,
    ) = _load_v12_target(CHECKPOINT013)
    source_runtime = source_env._hbf_runtime_metadata()
    target_env = _target_v12_environment(config)
    target_runtime = activate_v13_environment(target_env)
    provenance = copy.deepcopy(metadata.get("checkpoint_provenance", {}))
    provenance.update(
        {
            "v13_clarabel_allowlist_migration": True,
            "migration_source_checkpoint": str(CHECKPOINT013.resolve()),
            "stage2_numerical_schema": (
                V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA
            ),
            "stage2_numerical_contract_hash": V13_STAGE2_NUMERICAL_CONTRACT_HASH,
            "stage2_fallback_classifier": V13_FALLBACK_CLASSIFIER,
            "stage2_failure_allowlist_hash": (
                V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH
            ),
            "old_v8_transition_consumed": False,
            "diagnostic_bundle_consumed": False,
            "update_14_authorized": False,
        }
    )
    migrated_paths, migration = migrate_continuous_checkpoint_hbf_implementation(
        source_paths,
        destination,
        policy,
        critic,
        config,
        policy_rng,
        target_env,
        rollout,
        expected_source_hbf_hash=source_runtime["effective_hbf_algorithm_hash"],
        expected_source_hbf_schema=source_runtime["hbf_algorithm_hash_schema"],
        migration_classification=(
            "v13_explicit_clarabel_failure_allowlist_metadata_migration_only"
        ),
        checkpoint_provenance=provenance,
        preserve_scheduler_calibration_on_identity_only_change=True,
    )
    reload_output = run_dir / "migration_checkpoint_013_v13_reload.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "diagnostics.stage2_v13_migration",
            "--mode",
            "reload",
            "--checkpoint",
            str(destination),
            "--output",
            str(reload_output),
        ],
        cwd=RUN_DIR.parents[2],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or not reload_output.is_file():
        raise RuntimeError(
            "fresh v13 reload failed: " + completed.stdout + completed.stderr
        )
    reload = json.loads(reload_output.read_text(encoding="utf-8"))
    source_after = checkpoint_fingerprint(CHECKPOINT013)
    destination_fingerprint = checkpoint_fingerprint(destination)
    checks = {
        "migration_identity_preserved": migration["identity_preserved"],
        "environment_identity_only_migration": migration[
            "environment_snapshot_identity_only_migration"
        ],
        "environment_semantic_reload_match": migration[
            "environment_snapshot_semantic_reload_match"
        ],
        "v13_hash_exact": migration["M4_effective_hash"]
        == target_runtime["effective_hbf_algorithm_hash"],
        "v13_schema_exact": migration["M4_hash_schema"] == "mode_specific_v13",
        "fresh_reload_passed": reload["all_checks_pass"],
        "source_checkpoint_unchanged": fingerprints_match(source_before, source_after),
        "actor_file_byte_identical": source_before["files"][source_paths.actor.name][
            "sha256"
        ]
        == destination_fingerprint["files"][migrated_paths.actor.name]["sha256"],
        "critic_file_byte_identical": source_before["files"][source_paths.critic.name][
            "sha256"
        ]
        == destination_fingerprint["files"][migrated_paths.critic.name]["sha256"],
    }
    report = {
        "schema_version": "stage2_v13_checkpoint013_migration_contract_v1",
        "source_checkpoint": str(CHECKPOINT013.resolve()),
        "migrated_checkpoint": str(destination.resolve()),
        "source_before": source_before,
        "source_after": source_after,
        "source_runtime": source_runtime,
        "target_runtime": target_runtime,
        "migration": migration,
        "fresh_reload": reload,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    _write_json(run_dir / "migration_contract_v13.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("migrate", "reload"), default="migrate")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "reload":
        if args.checkpoint is None or args.output is None:
            parser.error("reload requires --checkpoint and --output")
        result = reload_worker(args.checkpoint.resolve(), args.output.resolve())
    else:
        result = run_migration(args.run_dir.resolve())
    print(json.dumps({"migration_passed": result["all_checks_pass"]}))
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
