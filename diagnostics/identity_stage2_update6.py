from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.continuous_ports import normalized_to_continuous_positions
from core.implementation_identity import (
    CRITICAL_IMPLEMENTATION_FILES,
    collect_source_implementation_hashes,
)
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
from diagnostics.layer1_updates_002_003_smoke import (
    load_historical_frozen_states,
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
from diagnostics import soft_fairness_updates_005_006 as shared
from policies.top_state_encoder import PermutationAwareTopStateEncoder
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


SOURCE_COMMIT = "dea864cab90d67c7b79b96e76339b8ef6e03e3eb"
SOURCE_CHECKPOINT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260725_identity_stage2_update5_retry05"
    / "checkpoint_005"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260725_identity_stage2_update6"
)
EXPECTED_M4_HASH = (
    "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"
)
EXPECTED_M4_SCHEMA = "mode_specific_v8"
EXPECTED_GAP_SCHEMA = "v2"
EXPECTED_ENVIRONMENT_SEMANTIC_HASH = (
    "e3043eca20c400f1cb1bb8be6552ce22410125219411a73f42d2b68b4307e880"
)
MANDATORY_PANEL_IDS = (2, 1)
UPDATE_INDEX = 6
PRIMARY_CLASSIFICATIONS = {
    "PASS_IDENTITY_UPDATE6",
    "FAIL_NUMERICAL_OR_SAFETY",
    "FAIL_ON_POLICY_INTEGRITY",
    "FAIL_CHECKPOINT_PROVENANCE",
    "FAIL_IDENTITY_CONTRACT",
    "FAIL_RUNTIME_ACCOUNTING",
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
ACTOR_PARAMETER_GROUPS = {
    "position_trunk": (
        "position_global_weight",
        "position_global_bias",
        "position_fa_weight",
        "position_fa_bias",
    ),
    "position_head": (
        "position_weight",
        "position_bias",
        "position_log_std",
    ),
    "stay_head": ("stay_weight", "stay_bias"),
    "duration_head": ("duration_weight", "duration_bias"),
}
EXCLUSIVE_PHYSICAL_FIELDS = {
    "channel_environment_build_seconds": ("channel_build_seconds",),
    "scheduling_seconds": ("layer2_scheduler_seconds",),
    "reduced_fd_seconds": (
        "predecision_qos_fd_seconds",
        "reduced_fd_seconds",
        "fixed_reference_fd_seconds",
    ),
    "phase1_1a_seconds": ("phase1_1a_seconds",),
    "stage2_seconds": ("m4_stage2_seconds",),
    "factorization_seconds": ("hbf_factorization_seconds",),
    "actual_hbf_validation_seconds": (
        "psd_postcheck_repair_seconds",
        "actual_hbf_metric_seconds",
    ),
    "switching_service_protocol_seconds": (
        "switching_service_protocol_seconds",
    ),
    "reward_assembly_seconds": ("reward_assembly_seconds",),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run exactly one identity-v8 Layer-1 Update 6 smoke"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument(
        "--verified-remote-source-hash",
        default="",
        help="Exact hash returned by the required external git ls-remote preflight",
    )
    return parser.parse_args()


def validate_source_checkpoint_path(path: Path) -> None:
    if path.resolve() != SOURCE_CHECKPOINT.resolve():
        raise ValueError("source checkpoint is not the explicit checkpoint 005")
    if path.name != "checkpoint_005":
        raise ValueError("source checkpoint directory is not checkpoint_005")


def find_checkpoint006_directories() -> list[Path]:
    root = ROOT / "runs"
    if not root.is_dir():
        return []
    return sorted(
        (path.resolve() for path in root.rglob("checkpoint_006") if path.is_dir()),
        key=str,
    )


def protected_checkpoint_manifest(
    directories: Iterable[Path],
) -> list[dict[str, Any]]:
    return [checkpoint_fingerprint(Path(path)) for path in directories]


def validate_checkpoint_destination(
    path: Path,
    protected_directories: Iterable[Path] = (),
) -> None:
    resolved = path.resolve()
    validate_source_checkpoint_path(SOURCE_CHECKPOINT)
    if path.name != "checkpoint_006":
        raise ValueError("new checkpoint destination must be checkpoint_006")
    if resolved == SOURCE_CHECKPOINT.resolve():
        raise ValueError("checkpoint 006 destination collides with source checkpoint")
    protected = {Path(item).resolve() for item in protected_directories}
    if resolved in protected:
        raise ValueError("checkpoint 006 destination collides with protected artifact")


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
    snapshot = state.get("environment_snapshot")
    scheduler_saved = (
        {} if not isinstance(snapshot, dict) else snapshot.get("scheduler_state", {})
    )
    scheduler_loaded = env.get_continuation_state().get("scheduler_state", {})
    stored_semantic_hash = semantic_value_sha256(snapshot)
    loaded_semantic_hash = semantic_value_sha256(env.get_full_snapshot())
    file_hashes = {
        "actor": file_sha256(paths.actor),
        "critic": file_sha256(paths.critic),
        "metadata": file_sha256(paths.metadata),
        "state": file_sha256(paths.state),
    }
    checks = {
        "explicit_checkpoint_005_path": (
            paths.metadata.parent.resolve() == SOURCE_CHECKPOINT.resolve()
        ),
        "checkpoint_number_005": (
            paths.metadata.parent.name == "checkpoint_005"
            and policy.optimizer_step == 5
            and critic.optimizer_step == 5
        ),
        "actor_counter_5": policy.optimizer_step == 5,
        "critic_counter_5": critic.optimizer_step == 5,
        "identity_production_basis": (
            full_covariance_sensing_first_hbf_config().m4_stage2_parameterization
            == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
        "identity_m4_hash": (
            runtime["effective_hbf_algorithm_hash"] == EXPECTED_M4_HASH
        ),
        "identity_m4_schema": (
            runtime["hbf_algorithm_hash_schema"] == EXPECTED_M4_SCHEMA
        ),
        "realized_gap_v2": (
            runtime["realized_gap_schema_version"] == EXPECTED_GAP_SCHEMA
        ),
        "metadata_identity_matches": (
            metadata.get("effective_hbf_algorithm_hash") == EXPECTED_M4_HASH
            and metadata.get("hbf_algorithm_hash_schema") == EXPECTED_M4_SCHEMA
            and metadata.get("realized_gap_schema_version") == EXPECTED_GAP_SCHEMA
        ),
        "actor_critic_and_optimizer_finite": learner["all_finite"],
        "actor_optimizer_state_present": bool(policy._adam_m and policy._adam_v),
        "critic_optimizer_state_present": bool(critic._adam_m and critic._adam_v),
        "policy_rng_state_present": "policy_rng_state" in state,
        "numpy_rng_state_present": "numpy_rng_state" in state,
        "python_rng_state_present": "python_rng_state" in state,
        "environment_state_present": isinstance(snapshot, dict),
        "environment_semantic_hash_exact": (
            stored_semantic_hash
            == loaded_semantic_hash
            == EXPECTED_ENVIRONMENT_SEMANTIC_HASH
        ),
        "scheduler_calibration_present": all(
            key in scheduler_saved for key in CALIBRATION_FIELDS
        ),
        "scheduler_calibration_restored_unchanged": (
            scheduler_calibration_hash(scheduler_saved)
            == scheduler_calibration_hash(scheduler_loaded)
        ),
        "rollout_empty": len(rollout) == 0,
        "rollout_total_consumed_20": rollout.total_consumed == 20,
        "no_partial_rollout_reusable": (
            len(rollout) == 0 and int(metadata.get("rollout_size", -1)) == 0
        ),
        "next_global_step_20": int(metadata.get("next_global_step", -1)) == 20,
        "completed_global_step_19": (
            int(metadata.get("completed_global_step", -1)) == 19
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
        "implementation_identity_present": bool(
            implementation_identity.get("source_tree_hash")
        ),
    }
    return {
        "schema_version": "identity_v8_checkpoint005_explicit_audit_v1",
        "directory": str(paths.metadata.parent.resolve()),
        "file_hashes": file_hashes,
        "actor_counter": policy.optimizer_step,
        "critic_counter": critic.optimizer_step,
        "learner_state": learner,
        "policy_rng_hash": value_hash(policy_rng.bit_generator.state),
        "numpy_rng_hash": value_hash(np.random.get_state()),
        "python_rng_hash": value_hash(random.getstate()),
        "environment_state_hash": value_hash(env.get_continuation_state()),
        "environment_snapshot_semantic_hashes": {
            "required": EXPECTED_ENVIRONMENT_SEMANTIC_HASH,
            "stored": stored_semantic_hash,
            "loaded": loaded_semantic_hash,
        },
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


def prepare_frozen_panel(config, env) -> tuple[
    dict[int, dict[str, Any]], dict[str, Any]
]:
    registry = load_historical_frozen_states()
    missing = [state_id for state_id in MANDATORY_PANEL_IDS if state_id not in registry]
    if missing:
        raise KeyError(f"mandatory frozen evaluation states are missing: {missing}")
    extra_ids = [
        int(state_id)
        for state_id in sorted(registry)
        if int(state_id) not in MANDATORY_PANEL_IDS
    ][:2]
    panel_ids = [*MANDATORY_PANEL_IDS, *extra_ids]
    prepared: dict[int, dict[str, Any]] = {}
    for state_id in panel_ids:
        row = copy.deepcopy(registry[int(state_id)])
        migrated, migration = migrate_environment_snapshot_hbf_identity(
            row["snapshot"], env, config
        )
        row["snapshot"] = migrated
        row["metadata"] = {
            **row["metadata"],
            "identity_snapshot_migration": migration,
        }
        prepared[int(state_id)] = row
    manifest = {
        "schema_version": "identity_update6_frozen_panel_v1",
        "mandatory_state_ids": list(MANDATORY_PANEL_IDS),
        "additional_existing_deterministic_state_ids": extra_ids,
        "ordered_state_ids": panel_ids,
        "coverage_limited_to_two_states": len(extra_ids) < 2,
        "random_controls_generated": False,
        "rollout_observations_used": False,
    }
    return prepared, manifest


def _encoded_observation(encoded, *, label: str, state_id: int | None) -> dict:
    current_positions = np.asarray(encoded.current_positions_meters)
    features = np.asarray(encoded.features)
    fa_embeddings = np.asarray(encoded.fa_embeddings)
    current_normalized = np.asarray(
        encoded.current_feasible_positions_normalized
    )
    observation = {
        "label": label,
        "state_id": state_id,
        "features": features.copy(),
        "features_dtype": str(features.dtype),
        "fa_embeddings": fa_embeddings.copy(),
        "fa_embeddings_dtype": str(fa_embeddings.dtype),
        "current_positions_meters": current_positions.copy(),
        "current_positions_dtype": str(current_positions.dtype),
        "current_feasible_positions_normalized": current_normalized.copy(),
        "current_feasible_positions_normalized_dtype": str(
            current_normalized.dtype
        ),
    }
    observation["observation_hash"] = value_hash(
        {
            "features": observation["features"],
            "fa_embeddings": observation["fa_embeddings"],
            "current_positions": observation["current_positions_meters"],
        }
    )
    return observation


def build_frozen_observations(
    config,
    encoder,
    frozen: dict[int, dict[str, Any]],
    ordered_ids: Iterable[int],
) -> list[dict[str, Any]]:
    eval_env = shared.make_scenario9_offset_env(
        config,
        0,
        hbf_mode=shared.HBF_MODE,
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
    )
    observations = []
    for state_id in ordered_ids:
        eval_env.restore_full_snapshot(
            copy.deepcopy(frozen[int(state_id)]["snapshot"])
        )
        observations.append(
            _encoded_observation(
                encoder.encode(eval_env.get_top_state()),
                label=f"frozen_state_{int(state_id)}",
                state_id=int(state_id),
            )
        )
    return observations


def rollout_observations(
    transitions: Iterable[dict[str, Any]], config
) -> list[dict[str, Any]]:
    observations = []
    for index, transition in enumerate(transitions):
        current_normalized = np.asarray(
            transition["current_feasible_positions_normalized"], dtype=float
        )
        current_positions = normalized_to_continuous_positions(
            current_normalized, config
        )
        observation = {
            "label": f"rollout_transition_{index}",
            "state_id": None,
            "features": np.asarray(transition["features"]).copy(),
            "features_dtype": str(
                np.asarray(transition["features"]).dtype
            ),
            "fa_embeddings": np.asarray(
                transition["fa_embeddings"]
            ).copy(),
            "fa_embeddings_dtype": str(
                np.asarray(transition["fa_embeddings"]).dtype
            ),
            "current_positions_meters": current_positions,
            "current_positions_dtype": str(current_positions.dtype),
            "current_feasible_positions_normalized": current_normalized.copy(),
            "current_feasible_positions_normalized_dtype": str(
                current_normalized.dtype
            ),
        }
        observation["observation_hash"] = value_hash(
            {
                "features": observation["features"],
                "fa_embeddings": observation["fa_embeddings"],
                "current_positions": observation["current_positions_meters"],
            }
        )
        observations.append(observation)
    return observations


def _encoded_namespace(observation: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        features=np.asarray(
            observation["features"],
            dtype=np.dtype(observation.get("features_dtype", "float64")),
        ),
        fa_embeddings=np.asarray(
            observation["fa_embeddings"],
            dtype=np.dtype(
                observation.get("fa_embeddings_dtype", "float64")
            ),
        ),
        current_positions_meters=np.asarray(
            observation["current_positions_meters"],
            dtype=np.dtype(
                observation.get("current_positions_dtype", "float64")
            ),
        ),
        current_feasible_positions_normalized=np.asarray(
            observation["current_feasible_positions_normalized"],
            dtype=np.dtype(
                observation.get(
                    "current_feasible_positions_normalized_dtype",
                    "float64",
                )
            ),
        ),
    )


def learner_observation_snapshot(
    policy,
    critic,
    observations: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for observation in observations:
        encoded = _encoded_namespace(observation)
        output = policy.forward(encoded.features, encoded.fa_embeddings)
        greedy = policy.greedy_action(encoded)
        stay_probability = float(
            1.0 / (1.0 + np.exp(-float(output.stay_logits[0])))
        )
        duration_logits = np.asarray(output.duration_logits[0], dtype=float)
        shifted = duration_logits - np.max(duration_logits)
        duration_probabilities = np.exp(shifted) / np.sum(np.exp(shifted))
        action = {
            "stay": bool(greedy.stay),
            "target_positions_normalized": np.asarray(
                greedy.target_positions_normalized, dtype=float
            ),
            "duration": int(greedy.duration),
        }
        row = {
            "label": observation["label"],
            "state_id": observation.get("state_id"),
            "observation_hash": observation["observation_hash"],
            "position_mean": np.asarray(
                output.position_logits[0], dtype=float
            ),
            "position_std": np.asarray(
                policy.position_std_values(), dtype=float
            ),
            "stay_logit": float(output.stay_logits[0]),
            "stay_probability": stay_probability,
            "duration_logits": duration_logits,
            "duration_probabilities": duration_probabilities,
            "duration_head_policy_gradient_masked": True,
            "critic_value": float(critic.value(encoded)),
            "deterministic_action": action,
            "deterministic_action_hash": value_hash(action),
            "projected_placement_hash": value_hash(
                action["target_positions_normalized"]
            ),
        }
        finite_values = [
            row["position_mean"],
            row["position_std"],
            row["stay_logit"],
            row["stay_probability"],
            row["duration_logits"],
            row["duration_probabilities"],
            row["critic_value"],
        ]
        row["all_finite"] = all(
            np.all(np.isfinite(np.asarray(value, dtype=float)))
            for value in finite_values
        )
        rows.append(row)
    return rows


def exact_policy_and_critic_diagnostics(
    before_rows: Iterable[dict[str, Any]],
    after_rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    before_by_hash = {row["observation_hash"]: row for row in before_rows}
    after_by_hash = {row["observation_hash"]: row for row in after_rows}
    if before_by_hash.keys() != after_by_hash.keys():
        raise ValueError("before/after observation sets do not match")
    rows = []
    for observation_hash in before_by_hash:
        old = before_by_hash[observation_hash]
        new = after_by_hash[observation_hash]
        old_mean = np.asarray(old["position_mean"], dtype=float)
        new_mean = np.asarray(new["position_mean"], dtype=float)
        if old_mean.shape != new_mean.shape:
            raise ValueError("position mean shape changed across update")
        old_std = np.broadcast_to(
            np.asarray(old["position_std"], dtype=float), old_mean.shape
        )
        new_std = np.broadcast_to(
            np.asarray(new["position_std"], dtype=float), new_mean.shape
        )
        position_terms = (
            np.log(new_std / old_std)
            + (
                old_std**2 + (old_mean - new_mean) ** 2
            )
            / (2.0 * new_std**2)
            - 0.5
        )
        position_kl = float(np.sum(position_terms))
        p = float(np.clip(old["stay_probability"], 1.0e-15, 1.0 - 1.0e-15))
        q = float(np.clip(new["stay_probability"], 1.0e-15, 1.0 - 1.0e-15))
        stay_kl = float(p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q)))
        combined_kl = position_kl + stay_kl
        old_value = float(old["critic_value"])
        new_value = float(new["critic_value"])
        value_delta = new_value - old_value
        old_action = old["deterministic_action"]
        new_action = new["deterministic_action"]
        target_delta = np.asarray(
            new_action["target_positions_normalized"], dtype=float
        ) - np.asarray(
            old_action["target_positions_normalized"], dtype=float
        )
        row = {
            "label": old["label"],
            "state_id": old.get("state_id"),
            "observation_hash": observation_hash,
            "position_head_kl_old_to_new": position_kl,
            "position_head_kl_mean_per_dimension": float(
                np.mean(position_terms)
            ),
            "stay_head_kl_old_to_new": stay_kl,
            "duration_head_kl_old_to_new": None,
            "duration_head_kl_status": "N/A: policy-gradient head masked",
            "combined_active_head_kl_old_to_new": combined_kl,
            "critic_value_before": old_value,
            "critic_value_after": new_value,
            "critic_value_absolute_change": abs(value_delta),
            "critic_value_relative_change": (
                abs(value_delta) / max(abs(old_value), 1.0e-12)
            ),
            "deterministic_target_delta_l2": float(np.linalg.norm(target_delta)),
            "deterministic_target_delta_max_abs": float(
                np.max(np.abs(target_delta), initial=0.0)
            ),
            "deterministic_stay_changed": (
                bool(old_action["stay"]) != bool(new_action["stay"])
            ),
            "deterministic_duration_changed": (
                int(old_action["duration"]) != int(new_action["duration"])
            ),
            "deterministic_action_hash_before": old[
                "deterministic_action_hash"
            ],
            "deterministic_action_hash_after": new[
                "deterministic_action_hash"
            ],
        }
        numeric = [
            position_kl,
            stay_kl,
            combined_kl,
            old_value,
            new_value,
            row["critic_value_absolute_change"],
            row["critic_value_relative_change"],
            row["deterministic_target_delta_l2"],
            row["deterministic_target_delta_max_abs"],
        ]
        row["all_finite"] = all(np.isfinite(value) for value in numeric)
        rows.append(row)
    return {
        "rows": rows,
        "mean_position_head_kl_old_to_new": float(
            np.mean([row["position_head_kl_old_to_new"] for row in rows])
        ),
        "mean_stay_head_kl_old_to_new": float(
            np.mean([row["stay_head_kl_old_to_new"] for row in rows])
        ),
        "mean_duration_head_kl_old_to_new": None,
        "duration_head_kl_status": "N/A: policy-gradient head masked",
        "mean_combined_active_head_kl_old_to_new": float(
            np.mean(
                [row["combined_active_head_kl_old_to_new"] for row in rows]
            )
        ),
        "mean_critic_value_absolute_change": float(
            np.mean([row["critic_value_absolute_change"] for row in rows])
        ),
        "mean_critic_value_relative_change": float(
            np.mean([row["critic_value_relative_change"] for row in rows])
        ),
        "all_finite": bool(rows and all(row["all_finite"] for row in rows)),
    }


def canonical_learner_snapshot_hash(
    rows: Iterable[dict[str, Any]],
) -> str:
    normalized = []
    array_fields = {
        "position_mean",
        "position_std",
        "duration_logits",
        "duration_probabilities",
    }
    for source in rows:
        row = copy.deepcopy(source)
        for name in array_fields:
            row[name] = np.asarray(row[name], dtype=np.float64)
        action = dict(row["deterministic_action"])
        action["target_positions_normalized"] = np.asarray(
            action["target_positions_normalized"], dtype=np.float64
        )
        row["deterministic_action"] = action
        normalized.append(row)
    return semantic_value_sha256(normalized)


def _parameter_group_row(
    network: str,
    group: str,
    names: Iterable[str],
    before: dict[str, dict[str, np.ndarray]],
    after: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    names = tuple(names)
    before_norm = float(
        np.sqrt(
            sum(
                float(np.sum(np.asarray(before[network][name]) ** 2))
                for name in names
            )
        )
    )
    after_norm = float(
        np.sqrt(
            sum(
                float(np.sum(np.asarray(after[network][name]) ** 2))
                for name in names
            )
        )
    )
    delta = float(
        np.sqrt(
            sum(
                float(
                    np.sum(
                        (
                            np.asarray(after[network][name])
                            - np.asarray(before[network][name])
                        )
                        ** 2
                    )
                )
                for name in names
            )
        )
    )
    relative = delta / max(before_norm, 1.0e-12)
    return {
        "network": network,
        "group": group,
        "parameter_names": list(names),
        "parameter_norm_before": before_norm,
        "parameter_norm_after": after_norm,
        "absolute_parameter_delta_l2": delta,
        "relative_parameter_delta_l2": relative,
        "finite": bool(
            all(np.isfinite(value) for value in (before_norm, after_norm, delta, relative))
        ),
    }


def grouped_parameter_deltas(
    before: dict[str, dict[str, np.ndarray]],
    after: dict[str, dict[str, np.ndarray]],
) -> list[dict[str, Any]]:
    actor_names = tuple(before["actor"])
    critic_names = tuple(before["critic"])
    rows = [
        _parameter_group_row(
            "actor", "full_actor", actor_names, before, after
        ),
        _parameter_group_row(
            "critic", "full_critic", critic_names, before, after
        ),
    ]
    rows.extend(
        _parameter_group_row(
            "actor", group, names, before, after
        )
        for group, names in ACTOR_PARAMETER_GROUPS.items()
    )
    return rows


def evaluate_frozen_panel(
    config,
    encoder,
    policy,
    critic,
    frozen,
    ordered_ids,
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
        for state_id in ordered_ids:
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
                raise RuntimeError(
                    "frozen evaluation returned an unexpected row count"
                )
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


def physical_runtime_totals(
    rows: Iterable[dict[str, Any]],
) -> dict[str, float]:
    totals = {name: 0.0 for name in EXCLUSIVE_PHYSICAL_FIELDS}
    for row in rows:
        runtime = row.get("runtime_breakdown", {})
        for target, source_names in EXCLUSIVE_PHYSICAL_FIELDS.items():
            totals[target] += sum(
                float(runtime.get(source_name, 0.0))
                for source_name in source_names
            )
    return totals


def phase_exclusive_runtime(
    *,
    phase_wall_seconds: float,
    rows: Iterable[dict[str, Any]],
    phase: str,
    serialization_seconds: float = 0.0,
) -> dict[str, Any]:
    rows = list(rows)
    physical = physical_runtime_totals(rows)
    neural = float(
        sum(float(row.get("neural_forward_seconds", 0.0)) for row in rows)
    )
    covered = sum(physical.values()) + neural + float(serialization_seconds)
    residual = float(phase_wall_seconds) - covered
    if residual < -1.0e-6:
        raise ValueError(
            f"{phase} exclusive components exceed phase wall time by {-residual}"
        )
    residual = max(residual, 0.0)
    inclusive_overlapping = {
        name: float(
            sum(
                float(row.get("runtime_breakdown", {}).get(name, 0.0))
                for row in rows
            )
        )
        for name in (
            "m4_total_solver_seconds",
            "queue_switching_seconds",
            "rate_domain_checks_seconds",
        )
    }
    return {
        "phase": phase,
        "phase_wall_seconds": float(phase_wall_seconds),
        **physical,
        "neural_forward_seconds": neural,
        "serialization_audit_seconds": float(serialization_seconds),
        "orchestration_seconds": residual,
        "accounted_seconds": covered + residual,
        "unattributed_seconds": float(phase_wall_seconds) - covered - residual,
        "inclusive_overlapping_timers_seconds": inclusive_overlapping,
    }


def reconcile_exclusive_runtime(
    total_wall_seconds: float,
    components: dict[str, float],
) -> dict[str, Any]:
    normalized = {key: float(value) for key, value in components.items()}
    finite_nonnegative = all(
        np.isfinite(value) and value >= 0.0 for value in normalized.values()
    )
    accounted = float(sum(normalized.values()))
    residual = float(total_wall_seconds) - accounted
    checks = {
        "all_components_finite_nonnegative": finite_nonnegative,
        "total_wall_finite_nonnegative": bool(
            np.isfinite(total_wall_seconds) and total_wall_seconds >= 0.0
        ),
        "nonnegative_unattributed_seconds": residual >= -1.0e-6,
        "accounted_not_greater_than_wall": (
            accounted <= float(total_wall_seconds) + 1.0e-6
        ),
    }
    if abs(residual) <= 1.0e-6:
        residual = 0.0
    return {
        "exclusive_components_seconds": normalized,
        "accounted_seconds": accounted,
        "total_wall_seconds": float(total_wall_seconds),
        "unattributed_seconds": residual,
        "accounted_fraction": (
            accounted / float(total_wall_seconds)
            if total_wall_seconds > 0.0
            else 0.0
        ),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def advisory_role(row: dict[str, Any]) -> str:
    phase = str(row.get("phase", ""))
    attempt = str(row.get("attempt_identifier", ""))
    fast_interval = int(row.get("fast_interval", -1))
    if phase == "stage2" and attempt == "primary" and fast_interval >= 0:
        return "normal_stage2"
    if (
        phase == "predecision_qos_fd"
        and attempt == "primary"
        and fast_interval < 0
    ):
        return "switching_service_stage2"
    return "phase1_1a_and_other"


def advisory_incidence_by_role(
    rows: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped = {
        "normal_stage2": [],
        "switching_service_stage2": [],
        "phase1_1a_and_other": [],
    }
    for row in rows:
        grouped[advisory_role(row)].append(row)
    result = {}
    for role, role_rows in grouped.items():
        runtimes = np.asarray(
            [
                float(row.get("solver_runtime_seconds", 0.0))
                for row in role_rows
            ],
            dtype=float,
        )
        known_count = sum(
            bool(row.get("advisory_known", False))
            and str(row.get("advisory_category", "none")) != "none"
            for row in role_rows
        )
        warning_text = " ".join(
            str(row.get("normalized_warning_text", "")).lower()
            for row in role_rows
        )
        result[role] = {
            "solve_count": len(role_rows),
            "optimal_count": sum(
                row.get("solver_status") == "optimal" for row in role_rows
            ),
            "optimal_inaccurate_count": sum(
                row.get("solver_status") == "optimal_inaccurate"
                for row in role_rows
            ),
            "known_advisory_count": known_count,
            "known_advisory_fraction": (
                known_count / len(role_rows) if role_rows else 0.0
            ),
            "unknown_advisory_count": sum(
                not bool(row.get("advisory_known", False))
                for row in role_rows
            ),
            "fatal_advisory_count": sum(
                bool(row.get("advisory_fatal", False)) for row in role_rows
            ),
            "svd_count": warning_text.count("svd"),
            "retry_count": sum(
                "retry" in str(row.get("attempt_identifier", "")).lower()
                or "cold_primary" in str(
                    row.get("attempt_identifier", "")
                ).lower()
                for row in role_rows
            ),
            "fallback_count": sum(
                "fallback" in str(row.get("attempt_identifier", "")).lower()
                for row in role_rows
            ),
            "invalid_candidate_count": sum(
                row.get("all_candidate_postchecks_passed") is False
                for row in role_rows
            ),
            "mean_runtime_seconds": (
                float(np.mean(runtimes)) if runtimes.size else 0.0
            ),
            "maximum_runtime_seconds": (
                float(np.max(runtimes)) if runtimes.size else 0.0
            ),
            "explicit_role_mapping": True,
        }
    return result


def flatten_intervals(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        interval
        for row in rows
        for interval in row.get("hbf_interval_audit", [])
    ]


def aggregate_solver_gate(
    pre_rows,
    transition_rows,
    post_rows,
    advisories,
) -> dict[str, Any]:
    all_rows = [*pre_rows, *transition_rows, *post_rows]
    intervals = flatten_intervals(all_rows)
    warning_text = " ".join(
        str(row.get("normalized_warning_text", "")).lower()
        for row in advisories
    )
    audit = {
        "valid_interval_count": len(intervals),
        "normal_stage2_solve_count": sum(
            len(row.get("normal_stage2_canonical_attempts", []))
            for row in all_rows
        ),
        "switching_service_stage2_solve_count": sum(
            len(row.get("switching_stage2_canonical_attempts", []))
            for row in all_rows
        ),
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
        "svd_count": warning_text.count("svd"),
        "unknown_advisory_count": sum(
            not bool(row.get("advisory_known", False)) for row in advisories
        ),
        "fatal_advisory_count": sum(
            bool(row.get("advisory_fatal", False)) for row in advisories
        ),
        "invalid_numerical_warning_count": sum(
            int(row.get("invalid_log2_warning_count", 0)) for row in all_rows
        ),
        "advisory_incidence_by_role": advisory_incidence_by_role(advisories),
    }
    checks = {
        "all_expected_intervals_present": len(intervals) == 24,
        "one_normal_stage2_per_interval": (
            audit["normal_stage2_solve_count"] == len(intervals)
        ),
        "normal_stage2_advisories_mapped_one_to_one": (
            audit["advisory_incidence_by_role"]["normal_stage2"][
                "solve_count"
            ]
            == audit["normal_stage2_solve_count"]
        ),
        "switching_stage2_advisories_mapped_one_to_one": (
            audit["advisory_incidence_by_role"][
                "switching_service_stage2"
            ]["solve_count"]
            == audit["switching_service_stage2_solve_count"]
        ),
        "no_svd": audit["svd_count"] == 0,
        "no_retry": audit["stage2_retry_count"] == 0,
        "no_fallback": audit["stage2_fallback_count"] == 0,
        "no_invalid_candidate": audit["invalid_candidate_count"] == 0,
        "no_accepted_invalid_covariance": (
            audit["accepted_invalid_covariance_count"] == 0
        ),
        "no_unknown_advisory": audit["unknown_advisory_count"] == 0,
        "no_fatal_advisory": audit["fatal_advisory_count"] == 0,
        "no_invalid_numerical_warning": (
            audit["invalid_numerical_warning_count"] == 0
        ),
    }
    audit["checks"] = checks
    audit["all_checks_pass"] = all(checks.values())
    return audit


def historical_transition_hashes() -> tuple[set[str], list[str]]:
    hashes = set(shared.load_historical_transition_hashes())
    sources: list[str] = []
    root = ROOT / "runs" / "layer1_continuous_16rf"
    for path in sorted(root.glob("*/rollout_transitions_update_006.csv")):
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
        "expected_actor_counter": 6,
        "expected_critic_counter": 6,
        "expected_rollout_size": 0,
        "expected_rollout_total_consumed": 24,
    }


def optimizer_summary(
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
) -> dict[str, Any]:
    by_group = {row["group"]: row for row in grouped_deltas}
    return {
        "actor_loss": float(update.actor.actor_loss),
        "critic_loss": float(update.critic.critic_loss),
        "entropy": float(update.actor.entropy),
        "actor_gradient_norm": float(update.actor.gradient_norm),
        "actor_clipped_gradient_norm": float(
            update.actor.clipped_gradient_norm
        ),
        "actor_gradient_clipping_activated": (
            int(update.actor.clipped_gradient_count) > 0
        ),
        "critic_gradient_norm": float(update.critic.gradient_norm),
        "critic_clipped_gradient_norm": float(
            update.critic.clipped_gradient_norm
        ),
        "critic_gradient_clipping_activated": (
            int(update.critic.clipped_gradient_count) > 0
        ),
        "gradient_clip_configuration": float(contract.gradient_clip),
        "position_head_gradient_norm": float(
            update.actor.position_head_gradient_norm
        ),
        "position_trunk_gradient_norm": float(
            update.actor.position_trunk_gradient_norm
        ),
        "position_trunk_gradient_norm_by_layer": (
            update.actor.position_trunk_gradient_norm_by_layer
        ),
        "stay_head_gradient_norm": float(
            update.actor.stay_head_gradient_norm
        ),
        "duration_head_gradient_norm": float(
            update.actor.duration_head_gradient_norm
        ),
        "duration_head_policy_gradient_masked": bool(
            update.actor.duration_head_policy_gradient_masked
        ),
        "returns": update.returns,
        "advantages": update.advantages,
        "normalized_advantages": update.normalized_advantages,
        "bootstrap_values": update.bootstrap_values,
        "advantage_normalization_fallback": (
            update.advantage_normalization_fallback
        ),
        "consumed_transitions": int(update.consumed_transitions),
        "gae_seconds": float(update.gae_seconds),
        "critic_forward_backward_seconds": float(
            update.critic.forward_backward_seconds
        ),
        "critic_optimizer_step_seconds": float(
            update.critic.optimizer_step_seconds
        ),
        "actor_forward_backward_seconds": float(
            update.actor.forward_backward_seconds
        ),
        "actor_optimizer_step_seconds": float(
            update.actor.optimizer_step_seconds
        ),
        "actor_counter_before": before_state["actor_optimizer_step"],
        "actor_counter_after": after_state["actor_optimizer_step"],
        "critic_counter_before": before_state["critic_optimizer_step"],
        "critic_counter_after": after_state["critic_optimizer_step"],
        "optimizer_state_hashes_before": before_optimizer_hashes,
        "optimizer_state_hashes_after": after_optimizer_hashes,
        "gradient_rows": gradient_rows,
        "parameter_rows": parameter_rows,
        "grouped_parameter_deltas": grouped_deltas,
        "position_trunk_absolute_delta_l2": by_group["position_trunk"][
            "absolute_parameter_delta_l2"
        ],
        "position_trunk_relative_delta_l2": by_group["position_trunk"][
            "relative_parameter_delta_l2"
        ],
        "gate": optimizer_gate,
    }


def optimizer_state_hashes(policy, critic) -> dict[str, str]:
    return {
        "actor_optimizer": value_hash(
            {"m": policy._adam_m, "v": policy._adam_v}
        ),
        "critic_optimizer": value_hash(
            {"m": critic._adam_m, "v": critic._adam_v}
        ),
    }


def render_local_report(summary: dict[str, Any]) -> str:
    optimizer = summary.get("optimizer", {})
    runtime = summary.get("runtime_accounting", {})
    return f"""# Identity-v8 Layer-1 Update 6 smoke

Primary classification: **{summary["primary_classification"]}**

Source commit: `{SOURCE_COMMIT}`

Source checkpoint: `{summary.get("source_checkpoint")}`

The run collected `{summary.get("fresh_transition_count", 0)}` fresh
transitions, executed exactly one critic step followed by one actor step,
saved and independently reloaded checkpoint 006, evaluated the frozen panel,
and stopped before Update 7.

## Optimizer

- Actor / critic loss: `{optimizer.get("actor_loss")}` /
  `{optimizer.get("critic_loss")}`
- Position-trunk gradient / delta: `{optimizer.get("position_trunk_gradient_norm")}` /
  `{optimizer.get("position_trunk_absolute_delta_l2")}`
- Counters: actor `{optimizer.get("actor_counter_before")} -> {optimizer.get("actor_counter_after")}`;
  critic `{optimizer.get("critic_counter_before")} -> {optimizer.get("critic_counter_after")}`

## Runtime

- Total / accounted / unattributed seconds: `{runtime.get("total_wall_seconds")}` /
  `{runtime.get("accounted_seconds")}` / `{runtime.get("unattributed_seconds")}`
- Accounted fraction: `{runtime.get("accounted_fraction")}`

## Limits

- Update 7 was not attempted.
- This one-update execution-integrity smoke does not establish convergence or
  policy improvement.
"""


def git_preflight_audit(
    verified_remote_source_hash: str = "",
) -> dict[str, Any]:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(args)} failed: {completed.stderr.strip()}"
            )
        return completed.stdout.rstrip()

    head = run("rev-parse", "HEAD")
    branch = run("branch", "--show-current")
    verified_remote_source_hash = verified_remote_source_hash.strip()
    if verified_remote_source_hash:
        remote_hash = verified_remote_source_hash
        remote_verification_method = "external_git_ls_remote"
    else:
        remote_line = run(
            "ls-remote",
            "origin",
            "refs/heads/codex/identity-stage2-update5",
        )
        remote_hash = remote_line.split()[0] if remote_line else ""
        remote_verification_method = "runner_git_ls_remote"
    status_rows = run("status", "--short").splitlines()
    checks = {
        "head_is_exact_source_commit": head == SOURCE_COMMIT,
        "branch_is_update6": branch == "codex/identity-stage2-update6",
        "remote_source_hash_exact": remote_hash == SOURCE_COMMIT,
        "no_merge_in_progress": not (ROOT / ".git" / "MERGE_HEAD").exists(),
        "no_rebase_in_progress": not (
            (ROOT / ".git" / "rebase-merge").exists()
            or (ROOT / ".git" / "rebase-apply").exists()
        ),
        "no_unsafe_tracked_source_changes_before_runner": all(
            row.startswith(" M ")
            or row.startswith("M  ")
            or row.startswith("A  ")
            or row.startswith("?? ")
            for row in status_rows
        ),
    }
    return {
        "head": head,
        "branch": branch,
        "remote_source_branch_hash": remote_hash,
        "remote_verification_method": remote_verification_method,
        "status_rows": status_rows,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def _sum_physical(
    *phase_rows: dict[str, Any],
) -> dict[str, float]:
    return {
        name: float(sum(float(row.get(name, 0.0)) for row in phase_rows))
        for name in EXCLUSIVE_PHYSICAL_FIELDS
    }


def _snapshot_hash_manifest(rows: Iterable[dict[str, Any]]) -> list[dict]:
    return [
        {
            "label": row["label"],
            "state_id": row.get("state_id"),
            "observation_hash": row["observation_hash"],
        }
        for row in rows
    ]


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {run_dir}")
    validate_source_checkpoint_path(SOURCE_CHECKPOINT)
    protected_directories = find_checkpoint006_directories()
    protected_before = protected_checkpoint_manifest(protected_directories)
    source_before = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    started_utc = utc_now()
    classification = "FAIL_NUMERICAL_OR_SAFETY"
    stop_reason = "run did not reach guarded Update 6 completion"
    stage = "git_preflight"
    recorder = Stage2CanonicalRecorder()
    recorder.install()

    source_audit: dict[str, Any] = {}
    source_identity: dict[str, Any] = {}
    git_preflight: dict[str, Any] = {}
    panel_manifest: dict[str, Any] = {}
    pre_rows: list[dict[str, Any]] = []
    pre_advisories: list[dict[str, Any]] = []
    pre_phases: list[dict[str, Any]] = []
    pre_actions: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    fairness_rows: list[dict[str, Any]] = []
    rollout_advisories: list[dict[str, Any]] = []
    rollout_phases: list[dict[str, Any]] = []
    rollout_actions: list[dict[str, Any]] = []
    frozen_observations: list[dict[str, Any]] = []
    rollout_observation_rows: list[dict[str, Any]] = []
    frozen_before_learner: list[dict[str, Any]] = []
    rollout_before_learner: list[dict[str, Any]] = []
    frozen_after_learner: list[dict[str, Any]] = []
    rollout_after_learner: list[dict[str, Any]] = []
    frozen_diagnostics: dict[str, Any] = {}
    rollout_diagnostics: dict[str, Any] = {}
    integrity: dict[str, Any] = {}
    optimizer: dict[str, Any] = {}
    fresh_reload: dict[str, Any] = {}
    runtime_accounting: dict[str, Any] = {}
    checkpoint_dir: Path | None = None
    failure: dict[str, Any] = {}
    actor_steps_executed = 0
    critic_steps_executed = 0
    discarded_actions = 0
    replacement_actions = 0
    reused_actions = 0
    update7_attempted = False
    pre_seconds = 0.0
    rollout_seconds = 0.0
    optimizer_seconds = 0.0
    checkpoint_save_seconds = 0.0
    worker_wall_seconds = 0.0
    pre_runtime: dict[str, Any] = {}
    rollout_runtime: dict[str, Any] = {}
    post_runtime: dict[str, Any] = {}
    source_after: dict[str, Any] = {}
    protected_after: list[dict[str, Any]] = []
    solver_audit: dict[str, Any] = {}
    fairness_audit: dict[str, Any] = {}

    atomic_write_json(
        run_dir / "run_manifest.json",
        {
            "schema_version": "identity_stage2_update6_manifest_v1",
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "protected_checkpoint006_directories": [
                str(path) for path in protected_directories
            ],
            "output_directory": str(run_dir),
            "authorized_updates": [6],
            "update_7_authorized": False,
            "required_fresh_transitions": ROLLOUT_STEPS,
            "production_basis": IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            "M4_hash": EXPECTED_M4_HASH,
            "M4_schema": EXPECTED_M4_SCHEMA,
            "realized_gap_schema": EXPECTED_GAP_SCHEMA,
            "source_environment_semantic_hash": (
                EXPECTED_ENVIRONMENT_SEMANTIC_HASH
            ),
        },
    )
    atomic_write_json(run_dir / "source_checkpoint005_before.json", source_before)
    atomic_write_json(
        run_dir / "protected_checkpoint006_before.json", protected_before
    )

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
                "diagnostics/identity_stage2_update6.py",
                "diagnostics/identity_stage2_update6_reload_worker.py",
            ),
        )
        atomic_write_json(
            run_dir / "source_implementation_hashes.json", source_identity
        )
        paths005 = checkpoint_paths(SOURCE_CHECKPOINT)
        (
            policy,
            critic,
            env,
            policy_rng,
            rollout,
            metadata,
            state,
        ) = shared.independently_reload(
            paths005, config, encoder, contract
        )
        source_audit = audit_source_checkpoint(
            paths005,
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
            run_dir / "checkpoint_005_explicit_identity_audit.json",
            source_audit,
        )
        if not source_audit["all_checks_pass"]:
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("explicit checkpoint 005 provenance audit failed")
        if len(rollout) != 0:
            classification = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("checkpoint 005 contains reusable rollout entries")

        expected_provenance = transition_provenance(config, env)
        validate_transition_provenance(
            expected_provenance, expected_provenance
        )
        frozen, panel_manifest = prepare_frozen_panel(config, env)
        frozen_observations = build_frozen_observations(
            config,
            encoder,
            frozen,
            panel_manifest["ordered_state_ids"],
        )
        panel_manifest["observation_hashes"] = _snapshot_hash_manifest(
            frozen_observations
        )
        atomic_write_json(
            run_dir / "frozen_evaluation_panel.json", panel_manifest
        )
        frozen_before_learner = learner_observation_snapshot(
            policy, critic, frozen_observations
        )
        if not all(row["all_finite"] for row in frozen_before_learner):
            raise RuntimeError("nonfinite frozen pre-update learner diagnostics")
        atomic_write_json(
            run_dir / "frozen_learner_snapshot_before_update6.json",
            frozen_before_learner,
        )

        stage = "frozen_pre_update6"
        pre_started = time.perf_counter()
        pre_rows, pre_advisories, pre_phases, pre_actions = (
            evaluate_frozen_panel(
                config,
                encoder,
                policy,
                critic,
                frozen,
                panel_manifest["ordered_state_ids"],
                expected_provenance,
                recorder,
                stage_name="checkpoint_005_pre_update6",
                update_index=5,
                source_tree_hash=source_identity["source_tree_hash"],
            )
        )
        pre_seconds = time.perf_counter() - pre_started
        pre_runtime = phase_exclusive_runtime(
            phase_wall_seconds=pre_seconds,
            rows=pre_rows,
            phase="pre_update_frozen_evaluation",
        )
        atomic_write_json(
            run_dir / "frozen_checkpoint_005_pre_update6.json", pre_rows
        )
        write_csv(
            run_dir / "frozen_checkpoint_005_pre_update6.csv", pre_rows
        )
        pre_hashes = [row["observation_hash"] for row in pre_rows]
        expected_hashes = [
            row["observation_hash"] for row in frozen_observations
        ]
        if pre_hashes != expected_hashes:
            classification = "FAIL_IDENTITY_CONTRACT"
            raise RuntimeError("frozen pre-panel observation hashes changed")
        if not all(row["evaluation_valid"] for row in pre_rows):
            classification = "FAIL_IDENTITY_CONTRACT"
            raise RuntimeError("frozen pre-update identity evaluation failed")

        prior_hashes, prior_hash_sources = historical_transition_hashes()
        global_step = int(metadata["next_global_step"])
        episode_index = int(metadata["next_episode_index"])
        episode_step = int(metadata["next_slow_step_index"])
        current_mode = str(
            metadata.get("initial_placement_mode", "compact_left")
        )
        before_arrays = capture_parameter_arrays(policy, critic)
        before_state = capture_learner_state(
            policy, critic, config, rollout
        )
        before_optimizer_hashes = optimizer_state_hashes(policy, critic)
        source_policy_hash = before_state["actor_parameter_hash"]
        source_critic_hash = before_state["critic_parameter_hash"]

        stage = "update6_fresh_rollout"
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
                "schema_version": "identity_update6_failure_manifest_v1",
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
                    source="fresh_identity_update6_rollout",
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
                    update=UPDATE_INDEX,
                    transition=transition_index,
                    source="fresh_identity_update6_rollout",
                    global_step=global_step,
                    solver_advisory_records=solver_records,
                )
                hard_gate = shared.validate_collected_transition(
                    exported, interval_fairness, advisories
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
                        "source_checkpoint": str(
                            SOURCE_CHECKPOINT.resolve()
                        ),
                        "source_policy_hash": source_policy_hash,
                        "source_critic_hash": source_critic_hash,
                        "checkpoint_policy_version": 5,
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
                    / f"update_006_transition_{transition_index:03d}.pkl"
                )
                atomic_write_pickle(package_path, package)
                atomic_write_json(
                    package_path.with_suffix(".json"),
                    shared.compact_transition_package(
                        package, package_path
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
                        f"update_006_transition_{transition_index:03d}"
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
            fairness_rows.extend(interval_fairness)
            rollout_advisories.extend(advisories)
            rollout_phases.extend(phase_rows)
            rollout_actions.append(action_row)
            atomic_write_json(
                run_dir / "rollout_transitions_update_006.json",
                transition_rows,
            )
            write_csv(
                run_dir / "rollout_transitions_update_006.csv",
                transition_rows,
            )
            global_step += 1
            episode_step += 1
            if bool(transition["truncated"]):
                episode_index += 1
                episode_step = 0
        rollout_seconds = time.perf_counter() - rollout_started
        rollout_runtime = phase_exclusive_runtime(
            phase_wall_seconds=rollout_seconds,
            rows=transition_rows,
            phase="fresh_rollout",
        )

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
                "sampled_actions_exactly_four": (
                    len(transition_rows) == ROLLOUT_STEPS
                ),
                "rollout_entries_exactly_four": (
                    len(rollout) == ROLLOUT_STEPS
                ),
                "global_steps_exactly_20_through_23": (
                    [row["global_step"] for row in transition_rows]
                    == [20, 21, 22, 23]
                ),
                "discarded_actions_zero": discarded_actions == 0,
                "replacement_actions_zero": replacement_actions == 0,
                "reused_actions_zero": (
                    reused_actions == 0
                    and not prior_hashes.intersection(transition_hashes)
                ),
                "all_from_explicit_checkpoint005": all(
                    row["source_checkpoint"]
                    == str(SOURCE_CHECKPOINT.resolve())
                    for row in transition_rows
                ),
                "single_checkpoint_policy_version": {
                    row["checkpoint_policy_version"]
                    for row in transition_rows
                }
                == {5},
                "all_fast_intervals_identity_v8": all(
                    row["identity_v8_interval_gate"]["all_checks_pass"]
                    for row in transition_rows
                ),
                "no_transition_previously_consumed": (
                    before_state["rollout_total_consumed"] == 20
                    and rollout.total_consumed == 20
                ),
                "duration_semantics_preserved": all(
                    row["executed_duration"] == EXECUTED_DURATION
                    and row["duration_head_policy_gradient_masked"] is True
                    for row in transition_rows
                ),
            }
        )
        integrity["all_checks_pass"] = all(
            integrity["checks"].values()
        )
        atomic_write_json(
            run_dir / "on_policy_integrity_gate_update_006.json", integrity
        )
        if not integrity["all_checks_pass"]:
            classification = "FAIL_ON_POLICY_INTEGRITY"
            raise RuntimeError("Update 6 on-policy integrity gate failed")

        rollout_observation_rows = rollout_observations(
            rollout.transitions, config
        )
        rollout_before_learner = learner_observation_snapshot(
            policy, critic, rollout_observation_rows
        )
        if not all(row["all_finite"] for row in rollout_before_learner):
            raise RuntimeError("nonfinite rollout pre-update learner diagnostics")
        atomic_write_json(
            run_dir / "rollout_learner_snapshot_before_update6.json",
            rollout_before_learner,
        )

        stage = "update6_optimizer"
        optimizer_started = time.perf_counter()
        update = shared.update_critic_then_actor(
            policy, critic, rollout, contract
        )
        critic_steps_executed += 1
        actor_steps_executed += 1
        optimizer_seconds = time.perf_counter() - optimizer_started
        after_arrays = capture_parameter_arrays(policy, critic)
        after_state = capture_learner_state(
            policy, critic, config, rollout
        )
        after_optimizer_hashes = optimizer_state_hashes(policy, critic)
        gradient_rows = comprehensive_gradient_rows(UPDATE_INDEX, update)
        parameter_rows = enriched_parameter_rows(
            UPDATE_INDEX, before_arrays, after_arrays, update
        )
        grouped_deltas = grouped_parameter_deltas(
            before_arrays, after_arrays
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
                "exactly_one_actor_step_executed": (
                    actor_steps_executed == 1
                ),
                "exactly_one_critic_step_executed": (
                    critic_steps_executed == 1
                ),
                "position_trunk_gradient_nonzero": (
                    np.isfinite(
                        update.actor.position_trunk_gradient_norm
                    )
                    and update.actor.position_trunk_gradient_norm > 0.0
                ),
                "position_trunk_delta_nonzero": (
                    np.isfinite(position_delta) and position_delta > 0.0
                ),
                "all_group_relative_deltas_finite": all(
                    row["finite"] for row in grouped_deltas
                ),
                "rollout_consumed_count_24": (
                    rollout.total_consumed == 24 and len(rollout) == 0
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
        atomic_write_json(
            run_dir / "optimizer_update_006_audit.json", optimizer
        )
        write_csv(run_dir / "position_gradient_metrics.csv", gradient_rows)
        write_csv(run_dir / "parameter_change_metrics.csv", parameter_rows)
        write_csv(
            run_dir / "grouped_parameter_change_metrics.csv",
            grouped_deltas,
        )
        if not optimizer_gate["all_checks_pass"]:
            raise RuntimeError("Update 6 optimizer audit failed")

        rollout_after_learner = learner_observation_snapshot(
            policy, critic, rollout_observation_rows
        )
        frozen_after_learner = learner_observation_snapshot(
            policy, critic, frozen_observations
        )
        if not all(
            row["all_finite"]
            for row in [
                *rollout_after_learner,
                *frozen_after_learner,
            ]
        ):
            raise RuntimeError("nonfinite post-update learner diagnostics")
        rollout_diagnostics = exact_policy_and_critic_diagnostics(
            rollout_before_learner, rollout_after_learner
        )
        frozen_diagnostics = exact_policy_and_critic_diagnostics(
            frozen_before_learner, frozen_after_learner
        )
        if not (
            rollout_diagnostics["all_finite"]
            and frozen_diagnostics["all_finite"]
        ):
            raise RuntimeError("nonfinite KL or critic diagnostics")
        atomic_write_json(
            run_dir / "rollout_policy_kl_and_critic_diagnostics.json",
            rollout_diagnostics,
        )
        atomic_write_json(
            run_dir / "frozen_policy_kl_and_critic_diagnostics.json",
            frozen_diagnostics,
        )

        checkpoint_dir = run_dir / "checkpoint_006"
        validate_checkpoint_destination(
            checkpoint_dir, protected_directories
        )
        if checkpoint_dir.exists():
            raise FileExistsError("new checkpoint 006 destination exists")
        checkpoint_provenance = {
            "schema_version": "identity_stage2_update6_provenance_v1",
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
            "source_environment_semantic_hash": (
                EXPECTED_ENVIRONMENT_SEMANTIC_HASH
            ),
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
            "frozen_panel": panel_manifest,
            "protected_checkpoint006_directories": [
                str(path) for path in protected_directories
            ],
            "update_7_authorized": False,
        }
        stage = "checkpoint006_save"
        checkpoint_started = time.perf_counter()
        paths006 = save_continuous_checkpoint(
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
                "completed_update_count": 6,
                "execution_duration_overridden_for_smoke": True,
                "duration_head_policy_gradient_masked": True,
                "next_update_authorized": False,
                "update_7_authorized": False,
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
            paths006,
            source_identity,
        )
        expected_identity["frozen_panel"] = panel_manifest
        expected_identity["frozen_observations"] = frozen_observations
        expected_path = run_dir / "checkpoint_006_expected_identity.json"
        atomic_write_json(expected_path, expected_identity)

        stage = "checkpoint006_fresh_reload_and_post_panel"
        worker_output = (
            run_dir / "checkpoint_006_fresh_reload_and_post_panel.json"
        )
        worker_stdout = run_dir / "checkpoint_006_reload_worker.stdout.log"
        worker_stderr = run_dir / "checkpoint_006_reload_worker.stderr.log"
        worker_started = time.perf_counter()
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "diagnostics.identity_stage2_update6_reload_worker",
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
        worker_wall_seconds = time.perf_counter() - worker_started
        atomic_write_text(worker_stdout, completed.stdout)
        atomic_write_text(worker_stderr, completed.stderr)
        if completed.returncode != 0:
            raise RuntimeError(
                "fresh-process checkpoint 006 reload worker failed: "
                f"{completed.stderr[-2000:]}"
            )
        fresh_reload = json.loads(
            worker_output.read_text(encoding="utf-8")
        )
        if not fresh_reload.get("all_checks_pass", False):
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError(
                "fresh-process checkpoint 006 reload audit failed"
            )
        post_rows = fresh_reload["post_update_frozen_rows"]
        post_advisories = fresh_reload["post_update_advisories"]
        if not all(row["evaluation_valid"] for row in post_rows):
            raise RuntimeError("post-update frozen evaluation failed")
        if [row["observation_hash"] for row in post_rows] != expected_hashes:
            classification = "FAIL_IDENTITY_CONTRACT"
            raise RuntimeError("post-update frozen panel hashes changed")
        worker_timings = fresh_reload["timings"]
        post_runtime = phase_exclusive_runtime(
            phase_wall_seconds=float(
                worker_timings["post_evaluation_seconds"]
            ),
            rows=post_rows,
            phase="post_update_frozen_evaluation",
        )
        frozen_after_reload = fresh_reload[
            "post_update_frozen_observation_snapshots"
        ]
        frozen_reload_diagnostics = exact_policy_and_critic_diagnostics(
            frozen_before_learner, frozen_after_reload
        )
        if not frozen_reload_diagnostics["all_finite"]:
            raise RuntimeError(
                "reloaded frozen KL or critic diagnostics are nonfinite"
            )
        if canonical_learner_snapshot_hash(
            frozen_after_learner
        ) != canonical_learner_snapshot_hash(
            frozen_after_reload
        ):
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError(
                "parent and independently reloaded frozen learner outputs differ"
            )
        frozen_diagnostics = frozen_reload_diagnostics

        source_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
        if not fingerprints_match(source_before, source_after):
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("source checkpoint 005 changed")
        all_checkpoint006 = find_checkpoint006_directories()
        protected_after = protected_checkpoint_manifest(
            [
                path
                for path in all_checkpoint006
                if path.resolve() != checkpoint_dir.resolve()
            ]
        )
        if protected_after != protected_before:
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("protected checkpoint 006 artifact changed")
        if checkpoint_dir.resolve() not in {
            path.resolve() for path in all_checkpoint006
        }:
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            raise RuntimeError("new checkpoint 006 was not uniquely discoverable")

        all_advisories = [
            *pre_advisories,
            *rollout_advisories,
            *post_advisories,
        ]
        solver_audit = aggregate_solver_gate(
            pre_rows, transition_rows, post_rows, all_advisories
        )
        if not solver_audit["all_checks_pass"]:
            raise RuntimeError("aggregate solver/advisory audit failed")
        fairness_audit = shared.aggregate_fairness_audit(
            fairness_rows,
            transition_rows,
            [*pre_rows, *post_rows],
            [*pre_actions, *rollout_actions],
            [*pre_phases, *rollout_phases],
        )

        total_wall = time.perf_counter() - started
        physical = _sum_physical(
            pre_runtime, rollout_runtime, post_runtime
        )
        critic_update_seconds = float(
            update.critic.forward_backward_seconds
            + update.critic.optimizer_step_seconds
        )
        actor_update_seconds = float(
            update.actor.forward_backward_seconds
            + update.actor.optimizer_step_seconds
        )
        optimizer_inner = (
            float(update.gae_seconds)
            + critic_update_seconds
            + actor_update_seconds
        )
        if optimizer_inner > optimizer_seconds + 1.0e-6:
            classification = "FAIL_RUNTIME_ACCOUNTING"
            raise RuntimeError("optimizer exclusive timings exceed wall time")
        worker_reload = float(
            worker_timings["checkpoint_reload_seconds"]
        )
        worker_post = float(worker_timings["post_evaluation_seconds"])
        if worker_reload + worker_post > worker_wall_seconds + 1.0e-6:
            classification = "FAIL_RUNTIME_ACCOUNTING"
            raise RuntimeError("worker exclusive timings exceed wall time")
        evaluation_orchestration = float(
            pre_runtime["orchestration_seconds"]
            + post_runtime["orchestration_seconds"]
        )
        rollout_orchestration = float(
            rollout_runtime["orchestration_seconds"]
        )
        neural_forward = float(
            pre_runtime["neural_forward_seconds"]
            + rollout_runtime["neural_forward_seconds"]
            + post_runtime["neural_forward_seconds"]
        )
        outer_covered = (
            pre_seconds
            + rollout_seconds
            + optimizer_seconds
            + checkpoint_save_seconds
            + worker_wall_seconds
        )
        outside_phase = total_wall - outer_covered
        if outside_phase < -1.0e-6:
            classification = "FAIL_RUNTIME_ACCOUNTING"
            raise RuntimeError(
                "exclusive outer phase timings exceed total wall time"
            )
        serialization_audit = (
            max(outside_phase, 0.0)
            + max(optimizer_seconds - optimizer_inner, 0.0)
            + max(
                worker_wall_seconds - worker_reload - worker_post,
                0.0,
            )
        )
        components = {
            "evaluation_orchestration_seconds": evaluation_orchestration,
            "rollout_orchestration_seconds": rollout_orchestration,
            **physical,
            "serialization_audit_overhead_seconds": serialization_audit,
            "neural_forward_seconds": neural_forward,
            "gae_seconds": float(update.gae_seconds),
            "critic_update_seconds": critic_update_seconds,
            "actor_update_seconds": actor_update_seconds,
            "checkpoint_save_seconds": checkpoint_save_seconds,
            "checkpoint_reload_seconds": worker_reload,
        }
        runtime_accounting = reconcile_exclusive_runtime(
            total_wall, components
        )
        runtime_accounting["phase_ledgers"] = {
            "pre_evaluation": pre_runtime,
            "rollout": rollout_runtime,
            "post_evaluation": post_runtime,
        }
        runtime_accounting["inclusive_timers_seconds"] = {
            "pre_evaluation_wall": pre_seconds,
            "rollout_wall": rollout_seconds,
            "optimizer_wall": optimizer_seconds,
            "checkpoint_save_wall": checkpoint_save_seconds,
            "reload_worker_wall": worker_wall_seconds,
            "reload_worker_post_evaluation_wall": worker_post,
        }
        if not runtime_accounting["all_checks_pass"]:
            classification = "FAIL_RUNTIME_ACCOUNTING"
            raise RuntimeError("exclusive runtime accounting failed")

        classification = "PASS_IDENTITY_UPDATE6"
        stop_reason = (
            "four fresh transitions were consumed once; exactly one critic "
            "and actor step advanced counters to 6/6; checkpoint 006 reloaded "
            "in a fresh process; and the identical four-state panel passed"
        )
    except Exception as exc:
        if classification not in PRIMARY_CLASSIFICATIONS - {
            "PASS_IDENTITY_UPDATE6"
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
            "actor_steps_executed": actor_steps_executed,
            "critic_steps_executed": critic_steps_executed,
            "new_checkpoint_006_created": (
                checkpoint_dir is not None and checkpoint_dir.exists()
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
            stop_reason = "source checkpoint 005 fingerprint changed"
        try:
            current_checkpoint006 = find_checkpoint006_directories()
            protected_after = protected_checkpoint_manifest(
                [
                    path
                    for path in current_checkpoint006
                    if checkpoint_dir is None
                    or path.resolve() != checkpoint_dir.resolve()
                ]
            )
        except Exception as exc:
            protected_after = [
                {"fingerprint_error": f"{type(exc).__name__}: {exc}"}
            ]
        protected_unchanged = protected_before == protected_after
        if not protected_unchanged:
            classification = "FAIL_CHECKPOINT_PROVENANCE"
            stop_reason = "a protected checkpoint 006 fingerprint changed"
        if classification not in PRIMARY_CLASSIFICATIONS:
            classification = "FAIL_NUMERICAL_OR_SAFETY"
        post_rows = fresh_reload.get("post_update_frozen_rows", [])
        post_advisories = fresh_reload.get("post_update_advisories", [])
        if not solver_audit and (pre_rows or transition_rows or post_rows):
            solver_audit = aggregate_solver_gate(
                pre_rows,
                transition_rows,
                post_rows,
                [
                    *pre_advisories,
                    *rollout_advisories,
                    *post_advisories,
                ],
            )
        if not fairness_audit:
            fairness_audit = shared.aggregate_fairness_audit(
                fairness_rows,
                transition_rows,
                [*pre_rows, *post_rows],
                [*pre_actions, *rollout_actions],
                [*pre_phases, *rollout_phases],
            )
        summary = {
            "schema_version": "identity_stage2_layer1_update006_v1",
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            "primary_classification": classification,
            "stop_reason": stop_reason,
            "git_preflight": git_preflight,
            "source_commit": SOURCE_COMMIT,
            "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "source_checkpoint_audit": source_audit,
            "source_checkpoint_before": source_before,
            "source_checkpoint_after": source_after,
            "source_checkpoint_unchanged": source_unchanged,
            "protected_checkpoint006_before": protected_before,
            "protected_checkpoint006_after": protected_after,
            "protected_checkpoint006_unchanged": protected_unchanged,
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
            "pre_update_frozen_rows": pre_rows,
            "fresh_transition_count": len(transition_rows),
            "transition_rows": transition_rows,
            "on_policy_integrity": integrity,
            "fairness_audit": fairness_audit,
            "optimizer": optimizer,
            "rollout_policy_kl_and_critic_diagnostics": (
                rollout_diagnostics
            ),
            "frozen_policy_kl_and_critic_diagnostics": (
                frozen_diagnostics
            ),
            "actor_optimizer_steps_executed": actor_steps_executed,
            "critic_optimizer_steps_executed": critic_steps_executed,
            "new_checkpoint_006": (
                None if checkpoint_dir is None else str(checkpoint_dir)
            ),
            "checkpoint_006_fresh_reload": fresh_reload,
            "post_update_frozen_rows": post_rows,
            "solver_advisory_audit": solver_audit,
            "runtime_accounting": runtime_accounting,
            "failure": failure,
            "update_7_attempted": update7_attempted,
            "update_7_authorized": False,
            "convergence_claimed": False,
            "policy_improvement_claimed": False,
        }
        atomic_write_json(
            run_dir / "identity_stage2_update6_summary.json", summary
        )
        atomic_write_text(
            run_dir / "IDENTITY_STAGE2_UPDATE6_REPORT.md",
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
                    "source_checkpoint_unchanged": source_unchanged,
                    "protected_checkpoint006_unchanged": (
                        protected_unchanged
                    ),
                    "update_7_attempted": update7_attempted,
                    "run_dir": str(run_dir),
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        if classification != "PASS_IDENTITY_UPDATE6":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
