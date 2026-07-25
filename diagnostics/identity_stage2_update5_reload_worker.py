from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import traceback
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics.failed_transition_rate_domain_repair_update2 import (
    checkpoint_paths,
    file_sha256,
)
from diagnostics.identity_stage2_update5 import (
    EXPECTED_GAP_SCHEMA,
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    HISTORICAL_CHECKPOINT_005,
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    Stage2CanonicalRecorder,
    checkpoint_fingerprint,
    evaluate_identity_matched_states,
    fingerprints_match,
    prepare_identity_matched_states,
    scheduler_calibration_hash,
    validate_checkpoint_destination,
)
from diagnostics.layer1_five_update_smoke import (
    SEED,
    TrainerContract,
    capture_learner_state,
    capture_training_hashes,
    transition_provenance,
    value_hash,
)
from diagnostics.layer1_updates_003_004_continuation import atomic_write_json
from diagnostics import soft_fairness_updates_005_006 as shared
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from solvers.hbf_communication_preservation import (
    full_covariance_sensing_first_hbf_config,
)
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    load_continuous_stage1_config,
    semantic_value_sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fresh-process reload and matched evaluation for checkpoint 005"
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _file_hashes(paths) -> dict[str, str]:
    return {
        "actor": file_sha256(paths.actor),
        "critic": file_sha256(paths.critic),
        "metadata": file_sha256(paths.metadata),
        "state": file_sha256(paths.state),
    }


def main() -> None:
    args = parse_args()
    checkpoint_dir = args.checkpoint_dir.resolve()
    validate_checkpoint_destination(checkpoint_dir)
    expected = json.loads(args.expected.read_text(encoding="utf-8"))
    historical_before = checkpoint_fingerprint(HISTORICAL_CHECKPOINT_005)
    recorder = Stage2CanonicalRecorder()
    recorder.install()
    payload: dict[str, Any] = {
        "schema_version": "identity_stage2_checkpoint005_fresh_reload_v1",
        "fresh_process": True,
        "checkpoint_directory": str(checkpoint_dir),
        "post_update_matched_rows": [],
        "post_update_advisories": [],
        "post_update_phase_rows": [],
        "post_update_action_rows": [],
        "checks": {},
        "all_checks_pass": False,
    }
    exit_code = 1
    try:
        config = load_continuous_stage1_config(
            DEFAULT_CONTINUOUS_CONFIG, seed=SEED
        )
        encoder = PermutationAwareTopStateEncoder(config)
        contract = TrainerContract()
        paths = checkpoint_paths(checkpoint_dir)
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            state,
        ) = shared.independently_reload(
            paths, config, encoder, contract
        )
        learner = capture_learner_state(
            policy, critic, config, rollout
        )
        training_hashes = capture_training_hashes(policy, critic)
        continuation = env.get_continuation_state()
        runtime = env._hbf_runtime_metadata()
        stored_snapshot_semantic_hash = semantic_value_sha256(
            state["environment_snapshot"]
        )
        loaded_snapshot_semantic_hash = semantic_value_sha256(
            env.get_full_snapshot()
        )
        expected_snapshot_semantic_hash = expected.get(
            "environment_snapshot_semantic_hash",
            stored_snapshot_semantic_hash,
        )
        checks = {
            "checkpoint_number_005": (
                checkpoint_dir.name == "checkpoint_005"
                and policy.optimizer_step == 5
                and critic.optimizer_step == 5
            ),
            "actor_counter_5": policy.optimizer_step == 5,
            "critic_counter_5": critic.optimizer_step == 5,
            "actor_critic_optimizer_identity": (
                training_hashes == expected["training_hashes"]
            ),
            "all_parameters_and_optimizer_states_finite": learner[
                "all_finite"
            ],
            "policy_rng_restored": (
                value_hash(policy_rng.bit_generator.state)
                == expected["policy_rng_hash"]
            ),
            "numpy_rng_restored": (
                value_hash(np.random.get_state())
                == expected["numpy_rng_hash"]
            ),
            "python_rng_restored": (
                value_hash(random.getstate())
                == expected["python_rng_hash"]
            ),
            "environment_state_restored": (
                stored_snapshot_semantic_hash
                == expected_snapshot_semantic_hash
                == loaded_snapshot_semantic_hash
            ),
            "scheduler_calibration_restored": (
                scheduler_calibration_hash(
                    continuation["scheduler_state"]
                )
                == expected["scheduler_calibration_hash"]
            ),
            "rollout_state_restored": (
                value_hash(rollout.state_dict())
                == expected["rollout_state_hash"]
                and len(rollout) == expected["expected_rollout_size"]
                and rollout.total_consumed
                == expected["expected_rollout_total_consumed"]
            ),
            "checkpoint_file_hashes_match": (
                _file_hashes(paths) == expected["file_hashes"]
            ),
            "checkpoint_provenance_matches": (
                metadata.get("checkpoint_provenance")
                == expected["checkpoint_provenance"]
                and state.get("checkpoint_provenance")
                == expected["checkpoint_provenance"]
            ),
            "source_commit_present": (
                metadata.get("checkpoint_provenance", {}).get(
                    "source_commit"
                )
                == expected["source_commit"]
            ),
            "identity_production_basis": (
                full_covariance_sensing_first_hbf_config().m4_stage2_parameterization
                == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
            ),
            "identity_v8_runtime": (
                runtime["effective_hbf_algorithm_hash"]
                == EXPECTED_M4_HASH
                and runtime["hbf_algorithm_hash_schema"]
                == EXPECTED_M4_SCHEMA
                and runtime["realized_gap_schema_version"]
                == EXPECTED_GAP_SCHEMA
            ),
            "identity_v8_metadata": (
                metadata.get("effective_hbf_algorithm_hash")
                == EXPECTED_M4_HASH
                and metadata.get("hbf_algorithm_hash_schema")
                == EXPECTED_M4_SCHEMA
                and metadata.get("realized_gap_schema_version")
                == EXPECTED_GAP_SCHEMA
            ),
            "no_v7_or_whitened_metadata": (
                "mode_specific_v7"
                not in json.dumps(metadata, sort_keys=True, default=str)
                and metadata.get("checkpoint_provenance", {}).get(
                    "production_basis"
                )
                == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
            ),
            "historical_checkpoint_not_loaded": (
                checkpoint_dir != HISTORICAL_CHECKPOINT_005.resolve()
            ),
            "update_6_not_authorized": (
                metadata.get("checkpoint_provenance", {}).get(
                    "update_6_authorized"
                )
                is False
            ),
        }
        payload["checks"] = checks
        if not all(checks.values()):
            failed = sorted(name for name, passed in checks.items() if not passed)
            raise RuntimeError(
                "checkpoint 005 fresh reload identity checks failed: "
                + ", ".join(failed)
            )

        expected_provenance = transition_provenance(config, env)
        frozen = prepare_identity_matched_states(config, env)
        learner_before_matched = capture_training_hashes(policy, critic)
        rows, advisories, phases, actions = (
            evaluate_identity_matched_states(
                config,
                encoder,
                policy,
                critic,
                frozen,
                expected_provenance,
                recorder,
                stage_name="checkpoint_005_post_update",
                update_index=5,
                source_tree_hash=expected["source_tree_hash"],
            )
        )
        learner_after_matched = capture_training_hashes(policy, critic)
        checks.update(
            {
                "post_matched_two_states": len(rows) == 2,
                "post_matched_all_valid": bool(
                    rows and all(row["evaluation_valid"] for row in rows)
                ),
                "post_matched_identity_v8_every_interval": all(
                    row["identity_v8_interval_gate"]["all_checks_pass"]
                    for row in rows
                ),
                "post_matched_zero_invalid_warning": all(
                    int(row.get("invalid_log2_warning_count", -1)) == 0
                    for row in rows
                ),
                "matched_evaluation_did_not_mutate_learner": (
                    learner_before_matched == learner_after_matched
                ),
            }
        )
        payload.update(
            {
                "metadata": {
                    "actor_counter": policy.optimizer_step,
                    "critic_counter": critic.optimizer_step,
                    "M4": runtime,
                    "production_basis": (
                        full_covariance_sensing_first_hbf_config().m4_stage2_parameterization
                    ),
                    "checkpoint_provenance_hash": value_hash(
                        metadata["checkpoint_provenance"]
                    ),
                },
                "training_hashes": training_hashes,
                "learner_state": learner,
                "file_hashes": _file_hashes(paths),
                "environment_snapshot_semantic_hashes": {
                    "expected": expected_snapshot_semantic_hash,
                    "stored": stored_snapshot_semantic_hash,
                    "loaded": loaded_snapshot_semantic_hash,
                },
                "post_update_matched_rows": rows,
                "post_update_advisories": advisories,
                "post_update_phase_rows": phases,
                "post_update_action_rows": actions,
            }
        )
        exit_code = 0
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()
        checks = dict(locals().get("checks", payload.get("checks", {})))
    finally:
        recorder.restore()
        historical_after = checkpoint_fingerprint(
            HISTORICAL_CHECKPOINT_005
        )
        checks = dict(locals().get("checks", payload.get("checks", {})))
        checks["historical_checkpoint_005_unchanged_in_worker"] = (
            fingerprints_match(historical_before, historical_after)
        )
        payload["historical_checkpoint_005_before"] = historical_before
        payload["historical_checkpoint_005_after"] = historical_after
        payload["checks"] = checks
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
                    "checkpoint": str(checkpoint_dir),
                    "post_matched_count": len(
                        payload["post_update_matched_rows"]
                    ),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
