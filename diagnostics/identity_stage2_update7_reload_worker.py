from __future__ import annotations

import argparse
import json
from pathlib import Path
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
from diagnostics.failed_transition_rate_domain_repair_update2 import (
    checkpoint_paths,
)
from diagnostics.identity_stage2_update5 import (
    Stage2CanonicalRecorder,
    checkpoint_fingerprint,
    fingerprints_match,
    scheduler_calibration_hash,
)
from diagnostics.identity_stage2_update6 import (
    build_frozen_observations,
    evaluate_frozen_panel,
    learner_observation_snapshot,
    prepare_frozen_panel,
)
from diagnostics.identity_stage2_update7 import (
    EXPECTED_GAP_SCHEMA,
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    EXPECTED_OBSERVATION_HASHES,
    EXPECTED_PANEL_IDS,
    SOURCE_CHECKPOINT,
    SOURCE_COMMIT,
    checkpoint_file_hashes,
    validate_checkpoint007_destination,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fresh-process checkpoint_007 reload and frozen panel"
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    checkpoint_dir = args.checkpoint_dir.resolve()
    validate_checkpoint007_destination(checkpoint_dir)
    expected = json.loads(args.expected.read_text(encoding="utf-8"))
    source_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    recorder = Stage2CanonicalRecorder()
    recorder.install()
    checks: dict[str, bool] = {}
    payload: dict[str, Any] = {
        "schema_version": "identity_stage2_checkpoint007_fresh_reload_v1",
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
    try:
        config = load_continuous_stage1_config(
            DEFAULT_CONTINUOUS_CONFIG,
            seed=SEED,
        )
        encoder = PermutationAwareTopStateEncoder(config)
        contract = TrainerContract()
        paths = checkpoint_paths(checkpoint_dir)
        reload_started = time.perf_counter()
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            state,
        ) = shared.independently_reload(
            paths,
            config,
            encoder,
            contract,
        )
        reload_seconds = time.perf_counter() - reload_started
        learner = capture_learner_state(policy, critic, config, rollout)
        training_hashes = capture_training_hashes(policy, critic)
        runtime = env._hbf_runtime_metadata()
        continuation = env.get_continuation_state()
        stored_semantic_hash = semantic_value_sha256(
            state["environment_snapshot"]
        )
        loaded_semantic_hash = semantic_value_sha256(env.get_full_snapshot())
        checks.update(
            {
                "checkpoint_number_007": checkpoint_dir.name == "checkpoint_007",
                "actor_counter_7": policy.optimizer_step == 7,
                "critic_counter_7": critic.optimizer_step == 7,
                "rollout_empty": len(rollout) == 0,
                "total_consumed_28": rollout.total_consumed == 28,
                "training_hashes_exact": (
                    training_hashes == expected["training_hashes"]
                ),
                "all_parameters_optimizer_states_finite": learner["all_finite"],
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
                "environment_semantic_state_restored": (
                    stored_semantic_hash
                    == loaded_semantic_hash
                    == expected["environment_snapshot_semantic_hash"]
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
                ),
                "checkpoint_file_hashes_exact": (
                    checkpoint_file_hashes(paths) == expected["file_hashes"]
                ),
                "checkpoint_provenance_exact": (
                    metadata.get("checkpoint_provenance")
                    == expected["checkpoint_provenance"]
                    and state.get("checkpoint_provenance")
                    == expected["checkpoint_provenance"]
                ),
                "source_commit_exact": (
                    metadata.get("checkpoint_provenance", {}).get(
                        "source_commit"
                    )
                    == SOURCE_COMMIT
                ),
                "transaction_hash_exact": (
                    metadata.get("checkpoint_provenance", {}).get(
                        "transaction_hash"
                    )
                    == expected["transaction_hash"]
                ),
                "identity_basis_exact": (
                    full_covariance_sensing_first_hbf_config().m4_stage2_parameterization
                    == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
                    and metadata.get("checkpoint_provenance", {}).get(
                        "production_basis"
                    )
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
                "no_v7_whitened_translation": (
                    metadata.get("hbf_algorithm_hash_schema")
                    != "mode_specific_v7"
                    and metadata.get("checkpoint_provenance", {}).get(
                        "production_basis"
                    )
                    == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
                ),
                "update_8_not_authorized": (
                    metadata.get("checkpoint_provenance", {}).get(
                        "update_8_authorized"
                    )
                    is False
                ),
                "source_checkpoint_not_loaded_as_output": (
                    checkpoint_dir != SOURCE_CHECKPOINT.resolve()
                ),
            }
        )
        if not all(checks.values()):
            raise RuntimeError(
                "checkpoint_007 reload checks failed: "
                + ", ".join(
                    sorted(name for name, passed in checks.items() if not passed)
                )
            )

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
        checks["frozen_observation_hashes_exact"] = all(
            row["observation_hash"]
            == EXPECTED_OBSERVATION_HASHES[int(row["state_id"])]
            for row in observations
        )
        post_snapshots = learner_observation_snapshot(
            policy,
            critic,
            observations,
        )
        checks["post_reload_learner_outputs_finite"] = all(
            row["all_finite"] for row in post_snapshots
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
            stage_name="checkpoint_007_post_update",
            update_index=7,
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
                ]
                == ordered_ids,
                "post_panel_observation_hashes_exact": [
                    row["observation_hash"] for row in rows
                ]
                == [
                    EXPECTED_OBSERVATION_HASHES[state_id]
                    for state_id in EXPECTED_PANEL_IDS
                ],
                "post_panel_all_valid": bool(
                    rows and all(row["evaluation_valid"] for row in rows)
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
        payload.update(
            {
                "metadata": {
                    "actor_counter": policy.optimizer_step,
                    "critic_counter": critic.optimizer_step,
                    "rollout_size": len(rollout),
                    "rollout_total_consumed": rollout.total_consumed,
                    "M4": runtime,
                    "production_basis": (
                        IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
                    ),
                },
                "training_hashes": training_hashes,
                "learner_state": learner,
                "file_hashes": checkpoint_file_hashes(paths),
                "environment_snapshot_semantic_hashes": {
                    "expected": expected[
                        "environment_snapshot_semantic_hash"
                    ],
                    "stored": stored_semantic_hash,
                    "loaded": loaded_semantic_hash,
                },
                "post_update_frozen_rows": rows,
                "post_update_advisories": advisories,
                "post_update_phase_rows": phases,
                "post_update_action_rows": actions,
                "post_update_frozen_observation_snapshots": post_snapshots,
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
        source_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
        checks["source_checkpoint_006_unchanged_in_worker"] = (
            fingerprints_match(source_before, source_after)
        )
        payload["source_checkpoint_006_before"] = source_before
        payload["source_checkpoint_006_after"] = source_after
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
                    "checkpoint": str(checkpoint_dir),
                    "post_panel_count": len(payload["post_update_frozen_rows"]),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
