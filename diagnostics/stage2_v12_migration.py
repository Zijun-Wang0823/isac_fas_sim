from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from diagnostics.failed_transition_rate_domain_repair_update2 import checkpoint_paths
from diagnostics.identity_stage2_update5 import (
    checkpoint_fingerprint,
    fingerprints_match,
    scheduler_calibration_hash,
)
from diagnostics.stage2_v11_migration import (
    MIGRATION_DIR as SOURCE_CHECKPOINT,
    TARGET_HBF_HASH as SOURCE_HBF_HASH,
    TARGET_HBF_SCHEMA as SOURCE_HBF_SCHEMA,
    _load_target as _load_v11,
)
from solvers.hbf_communication_preservation import scaled_identity_v12_hbf_config
from solvers.stage2_scaled_identity import (
    V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    V12_STAGE2_NUMERICAL_CONTRACT_HASH,
)
from train.continuous_stage1_common import (
    load_continuous_checkpoint,
    make_scenario9_offset_env,
    migrate_continuous_checkpoint_hbf_implementation,
    semantic_value_sha256,
)


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf/20260802_v12_d1_svd_fallback"
)
MIGRATION_DIR = RUN_DIR / "migration_checkpoint_011_v12"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _target_environment(config: Any) -> Any:
    return make_scenario9_offset_env(
        config,
        0,
        hbf_mode=scaled_identity_v12_hbf_config(),
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
    )


def _load_target(checkpoint: Path) -> tuple[Any, ...]:
    (
        config,
        encoder,
        contract,
        _source_paths,
        policy,
        critic,
        _source_env,
        policy_rng,
        rollout,
        _source_metadata,
        _source_state,
    ) = _load_v11(SOURCE_CHECKPOINT)
    env = _target_environment(config)
    paths = checkpoint_paths(checkpoint)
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
    return (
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
        state,
    )


def reload_worker(checkpoint: Path, output: Path) -> dict[str, Any]:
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
    checks = {
        "actor_counter_11": policy.optimizer_step == 11,
        "critic_counter_11": critic.optimizer_step == 11,
        "rollout_empty": len(rollout) == 0,
        "rollout_consumed_44": rollout.total_consumed == 44,
        "next_global_step_44": int(metadata["next_global_step"]) == 44,
        "completed_global_step_43": int(metadata["completed_global_step"]) == 43,
        "v12_schema_exact": runtime["stage2_numerical_schema"]
        == V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
        "v12_contract_exact": runtime["stage2_numerical_contract_hash"]
        == V12_STAGE2_NUMERICAL_CONTRACT_HASH,
        "fallback_basis_exact": runtime["stage2_fallback_basis_name"]
        == "gram_orthonormal_zero_slack",
        "approved_exception_exact": runtime["stage2_approved_exception_type"]
        == "PanicException"
        and runtime["stage2_approved_exception_message_contains"]
        == "SVD error: SVD(1)",
        "migration_lineage_present": bool(
            provenance.get("v12_d1_svd_fallback_migration")
        ),
        "environment_reload_exact": semantic_value_sha256(
            state["environment_snapshot"]
        )
        == semantic_value_sha256(env.get_full_snapshot()),
    }
    payload = {
        "schema_version": "stage2_v12_checkpoint011_fresh_reload_v1",
        "checkpoint": str(checkpoint.resolve()),
        "file_hashes": {
            path.name: checkpoint_fingerprint(checkpoint)["files"][path.name][
                "sha256"
            ]
            for path in (paths.actor, paths.critic, paths.metadata, paths.state)
        },
        "actor_parameter_hash": policy.checksum(),
        "critic_parameter_hash": critic.checksum(),
        "scheduler_calibration_hash": scheduler_calibration_hash(
            env.get_continuation_state()["scheduler_state"]
        ),
        "runtime": runtime,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    _write_json(output, payload)
    return payload


def run_migration(run_dir: Path = RUN_DIR) -> dict[str, Any]:
    destination = run_dir / MIGRATION_DIR.name
    source_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite migration target: {destination}")
    (
        config,
        _encoder,
        _contract,
        source_paths,
        policy,
        critic,
        _source_env,
        policy_rng,
        rollout,
        metadata,
        _state,
    ) = _load_v11(SOURCE_CHECKPOINT)
    target_env = _target_environment(config)
    target_runtime = target_env._hbf_runtime_metadata()
    provenance = copy.deepcopy(metadata.get("checkpoint_provenance", {}))
    provenance.update(
        {
            "v12_d1_svd_fallback_migration": True,
            "source_commit": "6d8230a49d2392ffbf033fd6001bfceb7405e914",
            "stage2_numerical_schema": (
                V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA
            ),
            "stage2_numerical_contract_hash": (
                V12_STAGE2_NUMERICAL_CONTRACT_HASH
            ),
            "old_v8_transition_consumed": False,
            "failed_v11_update12_consumed": False,
            "diagnostic_bundle_consumed": False,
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
        expected_source_hbf_hash=SOURCE_HBF_HASH,
        expected_source_hbf_schema=SOURCE_HBF_SCHEMA,
        migration_classification=(
            "d2_primary_d1_pre_candidate_svd_fallback_metadata_migration_only"
        ),
        checkpoint_provenance=provenance,
        preserve_scheduler_calibration_on_identity_only_change=True,
    )
    reload_output = run_dir / "migration_checkpoint_011_v12_reload.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "diagnostics.stage2_v12_migration",
            "--mode",
            "reload",
            "--checkpoint",
            str(destination),
            "--output",
            str(reload_output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or not reload_output.is_file():
        raise RuntimeError(
            "fresh v12 reload failed: " + completed.stdout + completed.stderr
        )
    reload = json.loads(reload_output.read_text(encoding="utf-8"))
    source_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    checks = {
        "migration_identity_preserved": migration["identity_preserved"],
        "environment_identity_only_migration": migration[
            "environment_snapshot_identity_only_migration"
        ],
        "environment_semantic_reload_match": migration[
            "environment_snapshot_semantic_reload_match"
        ],
        "v12_hash_exact": migration["M4_effective_hash"]
        == target_runtime["effective_hbf_algorithm_hash"],
        "v12_schema_exact": migration["M4_hash_schema"] == "mode_specific_v12",
        "fresh_reload_passed": reload["all_checks_pass"],
        "source_checkpoint_unchanged": fingerprints_match(source_before, source_after),
        "actor_file_byte_identical": source_before["files"][source_paths.actor.name][
            "sha256"
        ]
        == checkpoint_fingerprint(destination)["files"][migrated_paths.actor.name][
            "sha256"
        ],
        "critic_file_byte_identical": source_before["files"][source_paths.critic.name][
            "sha256"
        ]
        == checkpoint_fingerprint(destination)["files"][migrated_paths.critic.name][
            "sha256"
        ],
    }
    report = {
        "schema_version": "stage2_v12_checkpoint011_migration_contract_v1",
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "migrated_checkpoint": str(destination.resolve()),
        "source_before": source_before,
        "source_after": source_after,
        "target_runtime": target_runtime,
        "migration": migration,
        "fresh_reload": reload,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    _write_json(run_dir / "migration_contract_v12.json", report)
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
            raise ValueError("reload requires checkpoint and output")
        result = reload_worker(args.checkpoint.resolve(), args.output.resolve())
    else:
        result = run_migration(args.run_dir.resolve())
    print(json.dumps({"migration_passed": result["all_checks_pass"]}))
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
