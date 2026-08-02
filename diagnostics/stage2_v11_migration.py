from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from diagnostics import identity_stage2_minipilot_008_010 as engine
from diagnostics.failed_transition_rate_domain_repair_update2 import checkpoint_paths
from diagnostics.identity_stage2_update5 import (
    checkpoint_fingerprint,
    fingerprints_match,
    scheduler_calibration_hash,
)
from diagnostics.stage2_v11_actual_hbf_authority import (
    DEFAULT_RUN_DIR,
    SOURCE_CHECKPOINT,
    _write_json,
)
from solvers.hbf_communication_preservation import scaled_identity_v11_hbf_config
from solvers.stage2_scaled_identity import (
    V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
    V11_STAGE2_NUMERICAL_CONTRACT_HASH,
)
from train.continuous_stage1_common import (
    load_continuous_checkpoint,
    make_scenario9_offset_env,
    migrate_continuous_checkpoint_hbf_implementation,
    semantic_value_sha256,
)


SOURCE_HBF_HASH = (
    "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"
)
SOURCE_HBF_SCHEMA = "mode_specific_v8"
TARGET_HBF_HASH = (
    "f36a67260e35d3096c61b24f8ca3b0edcf52f62dd18a24b451d64929089fb94b"
)
TARGET_HBF_SCHEMA = "mode_specific_v11"
MIGRATION_DIR = DEFAULT_RUN_DIR / "migration_checkpoint_011_v11"


def _target_environment(config: Any) -> Any:
    return make_scenario9_offset_env(
        config,
        0,
        hbf_mode=scaled_identity_v11_hbf_config(),
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
    )


def _load_target(checkpoint: Path) -> tuple[Any, ...]:
    config, encoder, contract, _, loaded = engine.load_components(SOURCE_CHECKPOINT)
    policy, critic, _source_env, policy_rng, rollout, _metadata, _state = loaded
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
    return config, encoder, contract, paths, policy, critic, env, policy_rng, rollout, metadata, state


def reload_worker(checkpoint: Path, output: Path) -> None:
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
    stored_environment_hash = semantic_value_sha256(state["environment_snapshot"])
    loaded_environment_hash = semantic_value_sha256(env.get_full_snapshot())
    checks = {
        "actor_counter_11": policy.optimizer_step == 11,
        "critic_counter_11": critic.optimizer_step == 11,
        "rollout_empty": len(rollout) == 0,
        "rollout_consumed_44": rollout.total_consumed == 44,
        "next_global_step_44": int(metadata["next_global_step"]) == 44,
        "completed_global_step_43": int(metadata["completed_global_step"]) == 43,
        "target_hbf_hash_exact": runtime["effective_hbf_algorithm_hash"] == TARGET_HBF_HASH,
        "target_hbf_schema_exact": runtime["hbf_algorithm_hash_schema"] == TARGET_HBF_SCHEMA,
        "v11_numerical_schema_exact": runtime["stage2_numerical_schema"] == V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
        "v11_contract_hash_exact": runtime["stage2_numerical_contract_hash"] == V11_STAGE2_NUMERICAL_CONTRACT_HASH,
        "environment_snapshot_semantic_reload_match": stored_environment_hash == loaded_environment_hash,
        "migration_lineage_present": bool(metadata.get("hbf_implementation_migration")),
    }
    payload = {
        "schema_version": "stage2_v11_checkpoint011_fresh_reload_v1",
        "checkpoint": str(checkpoint.resolve()),
        "file_hashes": engine.checkpoint_file_hashes(paths),
        "runtime": runtime,
        "actor_parameter_hash": policy.checksum(),
        "critic_parameter_hash": critic.checksum(),
        "scheduler_calibration_hash": scheduler_calibration_hash(
            env.get_continuation_state()["scheduler_state"]
        ),
        "stored_environment_snapshot_semantic_hash": stored_environment_hash,
        "loaded_environment_snapshot_semantic_hash": loaded_environment_hash,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    _write_json(output, payload)
    print(json.dumps({"reload_passed": payload["all_checks_pass"]}))


def run_migration(run_dir: Path = DEFAULT_RUN_DIR) -> dict[str, Any]:
    destination = run_dir / MIGRATION_DIR.name
    report_path = run_dir / "migration_contract.json"
    source_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite migration target: {destination}")

    config, _encoder, _contract, source_paths, loaded = engine.load_components(
        SOURCE_CHECKPOINT
    )
    policy, critic, _source_env, policy_rng, rollout, metadata, _state = loaded
    target_env = _target_environment(config)
    provenance = copy.deepcopy(metadata.get("checkpoint_provenance", {}))
    provenance.update(
        {
            "v11_actual_hbf_authority_migration": True,
            "source_commit": "1475e198e07065d1c9db6ca804c078a58796a2a9",
            "stage2_numerical_schema": V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
            "stage2_numerical_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
            "old_v8_update12_consumed": False,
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
        migration_classification="actual_hbf_authoritative_realization_metadata_migration_only",
        checkpoint_provenance=provenance,
        preserve_scheduler_calibration_on_identity_only_change=True,
    )
    reload_output = run_dir / "migration_checkpoint_011_v11_reload.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "diagnostics.stage2_v11_migration",
            "--mode",
            "reload",
            "--checkpoint",
            str(destination),
            "--output",
            str(reload_output),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    (run_dir / "migration_reload.stdout.log").write_text(
        completed.stdout, encoding="utf-8"
    )
    (run_dir / "migration_reload.stderr.log").write_text(
        completed.stderr, encoding="utf-8"
    )
    if completed.returncode != 0 or not reload_output.is_file():
        raise RuntimeError("fresh migrated checkpoint reload failed")
    reload = json.loads(reload_output.read_text(encoding="utf-8"))
    source_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    source_unchanged = fingerprints_match(source_before, source_after)
    checks = {
        "migration_identity_preserved": migration["identity_preserved"],
        "environment_identity_only_migration": migration[
            "environment_snapshot_identity_only_migration"
        ],
        "environment_semantic_reload_match": migration[
            "environment_snapshot_semantic_reload_match"
        ],
        "target_hbf_hash_exact": migration["M4_effective_hash"] == TARGET_HBF_HASH,
        "target_hbf_schema_exact": migration["M4_hash_schema"] == TARGET_HBF_SCHEMA,
        "fresh_reload_passed": reload["all_checks_pass"],
        "source_checkpoint_unchanged": source_unchanged,
        "actor_file_byte_identical": (
            engine.file_sha256(source_paths.actor)
            == engine.file_sha256(migrated_paths.actor)
        ),
        "critic_file_byte_identical": (
            engine.file_sha256(source_paths.critic)
            == engine.file_sha256(migrated_paths.critic)
        ),
    }
    report = {
        "schema_version": "stage2_v11_checkpoint011_migration_contract_v1",
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "migrated_checkpoint": str(destination.resolve()),
        "source_before": source_before,
        "source_after": source_after,
        "migration": migration,
        "fresh_reload": reload,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    _write_json(report_path, report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("migrate", "reload"), default="migrate")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "reload":
        if args.checkpoint is None or args.output is None:
            raise ValueError("reload mode requires --checkpoint and --output")
        reload_worker(args.checkpoint.resolve(), args.output.resolve())
    else:
        result = run_migration(args.run_dir.resolve())
        print(json.dumps({"migration_passed": result["all_checks_pass"]}))
        if not result["all_checks_pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
