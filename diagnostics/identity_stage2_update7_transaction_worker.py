from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import pickle
import random
import sys
import time
import traceback
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics import soft_fairness_updates_005_006 as shared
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
    optimizer_summary,
    rollout_observations,
)
from diagnostics.identity_stage2_update7 import (
    EXPECTED_ENVIRONMENT_SEMANTIC_HASH,
    EXPECTED_GAP_SCHEMA,
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    EXPECTED_SOURCE_HASHES,
    SOURCE_CHECKPOINT,
    SOURCE_COMMIT,
    audit_source_checkpoint,
    augment_policy_diagnostics,
    checkpoint_file_hashes,
    critic_calibration_audit,
    persistence_gate,
    source_checkpoint_paths,
    transaction_payload_hash,
    validate_checkpoint007_destination,
)
from diagnostics.layer1_five_update_smoke import (
    EPISODE_STEPS,
    PLACEMENT_MODES,
    SEED,
    TRAIN_OFFSETS,
    VALIDATION_OFFSETS,
    TrainerContract,
    canonical_trainer_state,
    capture_learner_state,
    capture_parameter_arrays,
    capture_training_hashes,
    value_hash,
)
from diagnostics.layer1_updates_003_004_continuation import (
    atomic_write_json,
    comprehensive_gradient_rows,
    enriched_parameter_rows,
    position_continuity_gate,
    position_trunk_parameter_delta,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from solvers.hbf_communication_preservation import (
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
)
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    build_state_combinations,
    load_continuous_stage1_config,
    save_continuous_checkpoint,
    semantic_value_sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transactional critic-then-actor worker for Update 7"
    )
    parser.add_argument("--transaction", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--expected-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _expected_identity(
    policy,
    critic,
    env,
    policy_rng,
    rollout,
    provenance,
    paths,
    package,
) -> dict[str, Any]:
    continuation = env.get_continuation_state()
    return {
        "source_commit": SOURCE_COMMIT,
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "source_checkpoint_hashes": EXPECTED_SOURCE_HASHES,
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
        "expected_actor_counter": 7,
        "expected_critic_counter": 7,
        "expected_rollout_size": 0,
        "expected_rollout_total_consumed": 28,
        "frozen_panel": package["frozen_panel"],
        "frozen_observations": package["frozen_observations"],
        "transaction_hash": package["transaction_hash"],
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    checkpoint_dir = args.checkpoint_dir.resolve()
    validate_checkpoint007_destination(checkpoint_dir)
    if checkpoint_dir.exists():
        raise FileExistsError(f"refusing to overwrite {checkpoint_dir}")
    source_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    payload: dict[str, Any] = {
        "schema_version": "identity_stage2_update7_transaction_worker_v1",
        "fresh_process": True,
        "classification": "FAIL_NUMERICAL_OR_SAFETY",
        "optimizer_attempted": False,
        "critic_steps_executed": 0,
        "actor_steps_executed": 0,
        "checkpoint_007_saved": False,
        "all_checks_pass": False,
    }
    exit_code = 1
    try:
        with args.transaction.resolve().open("rb") as handle:
            package = pickle.load(handle)
        if package.get("schema_version") != "identity_update7_transaction_v1":
            raise ValueError("unexpected Update 7 transaction schema")
        if package.get("transaction_hash") != transaction_payload_hash(package):
            payload["classification"] = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("transaction package hash mismatch")
        if package.get("source_checkpoint_hashes") != EXPECTED_SOURCE_HASHES:
            payload["classification"] = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("transaction source checkpoint hashes mismatch")

        config = load_continuous_stage1_config(
            DEFAULT_CONTINUOUS_CONFIG,
            seed=SEED,
        )
        encoder = PermutationAwareTopStateEncoder(config)
        contract = TrainerContract()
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
        payload["source_checkpoint_audit"] = source_audit
        if not source_audit["all_checks_pass"]:
            payload["classification"] = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("worker source checkpoint audit failed")
        source_training_hashes = capture_training_hashes(policy, critic)
        if (
            source_training_hashes != package["source_training_hashes"]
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
        restore_checks = {
            "rollout_four": len(rollout) == 4,
            "rollout_total_consumed_24": rollout.total_consumed == 24,
            "global_steps_24_through_27": [
                int(row["global_step"]) for row in rollout.transitions
            ]
            == [24, 25, 26, 27],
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
            "policy_unchanged": policy.checksum() == package["source_policy_hash"],
            "critic_unchanged": critic.checksum() == package["source_critic_hash"],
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
            raise RuntimeError("rollout observation hashes changed in worker")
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
            value_hash(rollout_before)
            != package["rollout_learner_snapshot_hash"]
            or value_hash(frozen_before)
            != package["frozen_learner_snapshot_hash"]
        ):
            payload["classification"] = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("pre-update learner snapshots changed in worker")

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
        before_state = capture_learner_state(policy, critic, config, rollout)
        before_optimizer_hashes = optimizer_state_hashes(policy, critic)

        payload["optimizer_attempted"] = True
        update_started = time.perf_counter()
        update = shared.update_critic_then_actor(
            policy,
            critic,
            rollout,
            contract,
        )
        payload["critic_steps_executed"] = 1
        payload["actor_steps_executed"] = 1
        optimizer_seconds = time.perf_counter() - update_started

        after_arrays = capture_parameter_arrays(policy, critic)
        after_state = capture_learner_state(policy, critic, config, rollout)
        after_optimizer_hashes = optimizer_state_hashes(policy, critic)
        gradient_rows = comprehensive_gradient_rows(7, update)
        parameter_rows = enriched_parameter_rows(
            7,
            before_arrays,
            after_arrays,
            update,
        )
        grouped_deltas = grouped_parameter_deltas(
            before_arrays,
            after_arrays,
        )
        position_delta = position_trunk_parameter_delta(parameter_rows)
        position_gate = position_continuity_gate(
            update,
            position_delta,
            gradient_rows,
        )
        optimizer_gate = shared.optimizer_gate(
            7,
            before_state,
            after_state,
            update,
            position_gate,
        )
        groups = {row["group"]: row for row in grouped_deltas}
        optimizer_gate["checks"].update(
            {
                "exactly_one_critic_then_actor_step": (
                    payload["critic_steps_executed"] == 1
                    and payload["actor_steps_executed"] == 1
                    and before_state["critic_optimizer_step"] == 6
                    and after_state["critic_optimizer_step"] == 7
                    and before_state["actor_optimizer_step"] == 6
                    and after_state["actor_optimizer_step"] == 7
                ),
                "position_trunk_gradient_finite_nonzero": (
                    np.isfinite(update.actor.position_trunk_gradient_norm)
                    and update.actor.position_trunk_gradient_norm > 0.0
                ),
                "position_trunk_delta_finite_nonzero": (
                    np.isfinite(position_delta) and position_delta > 0.0
                ),
                "duration_head_gradient_exact_zero": (
                    update.actor.duration_head_gradient_norm == 0.0
                ),
                "duration_head_delta_exact_zero": (
                    groups["duration_head"]["absolute_parameter_delta_l2"] == 0.0
                    and groups["duration_head"]["relative_parameter_delta_l2"]
                    == 0.0
                ),
                "all_grouped_deltas_finite": all(
                    row["finite"] for row in grouped_deltas
                ),
                "rollout_consumed_to_28": (
                    len(rollout) == 0 and rollout.total_consumed == 28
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
        if not calibration["passed"]:
            payload["classification"] = "FAIL_CRITIC_CALIBRATION_GATE"
            raise RuntimeError("critic calibration gate failed")
        if not gate["all_checks_pass"]:
            payload["classification"] = "FAIL_UPDATE_MAGNITUDE_GATE"
            raise RuntimeError("fixed update-magnitude gate failed")

        provenance = {
            "schema_version": "identity_stage2_update7_provenance_v1",
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_file_hashes": EXPECTED_SOURCE_HASHES,
            "implementation_identity": package["implementation_identity"],
            "production_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            "effective_hbf_algorithm_hash": EXPECTED_M4_HASH,
            "hbf_algorithm_hash_schema": EXPECTED_M4_SCHEMA,
            "realized_gap_schema_version": EXPECTED_GAP_SCHEMA,
            "source_environment_semantic_hash": (
                EXPECTED_ENVIRONMENT_SEMANTIC_HASH
            ),
            "reward_contract": metadata["reward_contract"],
            "off_policy_replay": False,
            "execution_duration_overridden_for_smoke": True,
            "duration_head_policy_gradient_masked": True,
            "critic_step_executed_before_actor_step": True,
            "transactional_worker": True,
            "transaction_hash": package["transaction_hash"],
            "update": 7,
            "new_environment_transitions": 4,
            "transition_hashes": package["transition_hashes"],
            "batch_hash": value_hash(
                {
                    "transitions": package["transition_hashes"],
                    "returns": update.returns,
                    "advantages": update.advantages,
                }
            ),
            "rollout_consumed_exactly_once": True,
            "actor_optimizer_steps": 1,
            "critic_optimizer_steps": 1,
            "frozen_panel": package["frozen_panel"],
            "critic_calibration_audit": calibration,
            "persistence_gate": gate,
            "update_8_authorized": False,
        }
        progression = package["progression"]
        paths007 = save_continuous_checkpoint(
            checkpoint_dir,
            policy,
            critic,
            config,
            DEFAULT_CONTINUOUS_CONFIG,
            policy_rng,
            env,
            rollout,
            completed_global_step=27,
            next_global_step=28,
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
                "completed_update_count": 7,
                "execution_duration_overridden_for_smoke": True,
                "duration_head_policy_gradient_masked": True,
                "next_update_authorized": False,
                "update_8_authorized": False,
            },
            checkpoint_provenance=provenance,
        )
        expected = _expected_identity(
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            provenance,
            paths007,
            package,
        )
        atomic_write_json(args.expected_output.resolve(), expected)
        payload.update(
            {
                "classification": "PASS_IDENTITY_UPDATE7",
                "checkpoint_007_saved": True,
                "checkpoint_007": str(checkpoint_dir),
                "checkpoint_007_file_hashes": checkpoint_file_hashes(paths007),
                "checkpoint_007_expected_identity": str(
                    args.expected_output.resolve()
                ),
                "all_checks_pass": True,
            }
        )
        exit_code = 0
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()
    finally:
        source_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
        source_unchanged = fingerprints_match(source_before, source_after)
        payload["source_checkpoint_before"] = source_before
        payload["source_checkpoint_after"] = source_after
        payload["source_checkpoint_unchanged"] = source_unchanged
        if not source_unchanged:
            payload["classification"] = "FAIL_CHECKPOINT_PROVENANCE"
            payload["all_checks_pass"] = False
            exit_code = 1
        payload["worker_wall_seconds"] = time.perf_counter() - started
        atomic_write_json(args.output.resolve(), payload)
        print(
            json.dumps(
                {
                    "classification": payload["classification"],
                    "checkpoint_007_saved": payload["checkpoint_007_saved"],
                    "critic_steps": payload["critic_steps_executed"],
                    "actor_steps": payload["actor_steps_executed"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
