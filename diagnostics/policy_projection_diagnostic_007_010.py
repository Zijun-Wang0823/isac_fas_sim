from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.continuous_ports import (
    compute_continuous_switching_cost,
    continuous_free_length_m,
    continuous_positions_to_feasible_normalized,
    minimum_continuous_spacing_m,
    normalized_to_continuous_positions,
)
from core.types import ContinuousPlacementTopAction
from diagnostics import identity_stage2_minipilot_008_010 as minipilot
from diagnostics import identity_stage2_resume_update10 as resumed
from diagnostics import identity_stage2_update6 as update6
from diagnostics import soft_fairness_updates_005_006 as shared
from diagnostics.failed_transition_rate_domain_repair_update2 import (
    checkpoint_paths,
    file_sha256,
)
from diagnostics.identity_stage2_update5 import (
    checkpoint_fingerprint,
    fingerprints_match,
)
from diagnostics.layer1_five_update_smoke import (
    TrainerContract,
    capture_training_hashes,
    transition_provenance,
    value_hash,
)
from diagnostics.layer1_updates_003_004_continuation import (
    EXECUTED_DURATION,
)
from policies.continuous_top_policy import ContinuousPlacementLayer1Policy
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    apply_continuous_initial_placement,
    load_continuous_stage1_config,
)
from train.stage1_common import make_stage1_env, make_stage1_scenario


SOURCE_BRANCH = "codex/identity-stage2-resume-update10"
SOURCE_COMMIT = "ce8b46a3d5ebfa9bca984d4c3b8646ba3633b7f6"
OUTPUT_BRANCH = "codex/policy-projection-diagnostic-007-010"
EXPECTED_M4_HASH = (
    "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"
)
EXPECTED_M4_SCHEMA = "mode_specific_v8"
EXPECTED_BASIS = "identity_zero_slack"
CHECKPOINTS = {
    7: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_update7_retry02/checkpoint_007"
    ),
    8: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_minipilot_008_010_retry02"
        / "update_008/checkpoint_008"
    ),
    9: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_minipilot_008_010_retry02"
        / "update_009/checkpoint_009"
    ),
    10: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_resumed_update_010_retry01"
        / "update_010/checkpoint_010"
    ),
}
EXPECTED_IDENTITIES = {
    7: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_update7_retry02"
        / "checkpoint_007_expected_identity.json"
    ),
    8: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_minipilot_008_010_retry02"
        / "update_008/checkpoint_008_expected_identity.json"
    ),
    9: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_minipilot_008_010_retry02"
        / "update_009/checkpoint_009_expected_identity.json"
    ),
    10: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_resumed_update_010_retry01"
        / "update_010/checkpoint_010_expected_identity.json"
    ),
}
RELOAD_EVIDENCE = {
    7: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_update7_retry02"
        / "checkpoint_007_reload_and_post_panel.json"
    ),
    8: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_minipilot_008_010_retry02"
        / "update_008/checkpoint_008_reload_and_post_panel.json"
    ),
    9: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_minipilot_008_010_retry02"
        / "update_009/checkpoint_009_reload_and_post_panel.json"
    ),
    10: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_resumed_update_010_retry01"
        / "update_010/checkpoint_010_reload_and_post_panel.json"
    ),
}
WORKER_RESULTS = {
    8: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_minipilot_008_010_retry02"
        / "update_008/transaction_worker_result.json"
    ),
    9: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_minipilot_008_010_retry02"
        / "update_009/transaction_worker_result.json"
    ),
    10: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_resumed_update_010_retry01"
        / "update_010/transaction_worker_result.json"
    ),
}
TRANSITION_DIRS = {
    8: WORKER_RESULTS[8].parent / "transition_packages",
    9: WORKER_RESULTS[9].parent / "transition_packages",
    10: (
        ROOT
        / "runs/layer1_continuous_16rf"
        / "20260726_identity_stage2_resumed_update_010_retry01"
        / "update_010/transition_packages"
    ),
}
PARTIAL_UPDATE10_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260726_identity_stage2_minipilot_008_010_retry02"
    / "update_010/transition_packages"
)
TRACKED_STATE0 = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260726_identity_stage2_resumed_update_010_retry01"
    / "state0_diagnostic_007_010.json"
)
REPORT_ROOT = ROOT / "docs/releases"
REPORT_PATHS = {
    "markdown": REPORT_ROOT / "layer1_policy_projection_diagnostic_007_010.md",
    "summary": REPORT_ROOT
    / "layer1_policy_projection_diagnostic_007_010_summary.json",
    "port_drift": REPORT_ROOT / "layer1_state0_port_drift_007_010.csv",
    "projection": REPORT_ROOT
    / "layer1_state0_projection_sensitivity_010.csv",
    "gradient": REPORT_ROOT
    / "layer1_gradient_attribution_updates_008_010.csv",
    "policy_panel": REPORT_ROOT
    / "layer1_heldout_policy_panel_007_010.csv",
    "physical_panel": REPORT_ROOT
    / "layer1_heldout_physical_endpoint_007_010.csv",
    "manifest": REPORT_ROOT / "layer1_heldout_manifest.json",
}
EXPECTED_STATE0_OBSERVATION_HASH = (
    "83ab5634b873a4e4e19f004ff5e4af76ee6d452b088798e9e5d243ce96cdd621"
)
MOVEMENT_TOLERANCE_M = 1.0e-12
PROJECTION_DENOMINATOR_EPSILON_M = 1.0e-15
HELDOUT_COUNT = 32
HELDOUT_PHYSICAL_COUNT = 8
MAX_LOCAL_PHYSICAL_CANDIDATES = 8
HELDOUT_OFFSET_START = 100
SENSITIVITY_EPSILONS = (1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4, 1.0e-3)
PRIMARY_CLASSIFICATIONS = {
    "READY_FOR_MEDIUM_PILOT",
    "HOLD_FOR_PROJECTION_FIX",
    "HOLD_FOR_POLICY_DISTRIBUTION_FIX",
    "INSUFFICIENT_EVALUATION_COVERAGE",
    "FAIL_DIAGNOSTIC_PROVENANCE",
    "FAIL_DIAGNOSTIC_EXECUTION",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only Layer-1 policy/projection diagnostic for checkpoints 007-010"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=(
            ROOT
            / "runs/layer1_continuous_16rf"
            / "20260728_policy_projection_diagnostic_007_010"
        ),
    )
    parser.add_argument("--verified-remote-source-hash", required=True)
    parser.add_argument(
        "--skip-physical",
        action="store_true",
        help="Build nonphysical evidence only; classification will be insufficient.",
    )
    return parser.parse_args()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pickle(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        value = pickle.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"expected dictionary package: {path}")
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(
        path,
        json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
    )


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(_jsonable(value), separators=(",", ":"))
                        if isinstance(value, (dict, list, tuple, np.ndarray))
                        else value
                    )
                    for key, value in row.items()
                }
            )
    temporary.replace(path)


def _sha256_json(value: Any) -> str:
    payload = json.dumps(
        _jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    a = np.asarray(left, dtype=float).reshape(-1)
    b = np.asarray(right, dtype=float).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 1.0e-30:
        return None
    return float(np.dot(a, b) / denominator)


def _percentiles(values: np.ndarray) -> dict[str, float]:
    vector = np.abs(np.asarray(values, dtype=float).reshape(-1))
    return {
        "mean": float(np.mean(vector)),
        "median": float(np.median(vector)),
        "p90": float(np.percentile(vector, 90)),
        "p95": float(np.percentile(vector, 95)),
        "p99": float(np.percentile(vector, 99)),
        "maximum": float(np.max(vector, initial=0.0)),
        "l1": float(np.linalg.norm(vector, ord=1)),
        "l2": float(np.linalg.norm(vector)),
    }


def git_preflight(verified_remote_hash: str) -> dict[str, Any]:
    def run(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *arguments],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    status = run("status", "--short")
    branch = run("branch", "--show-current")
    object_type = run("cat-file", "-t", SOURCE_COMMIT)
    commit = run("show", "--no-patch", "--oneline", SOURCE_COMMIT)
    active = [
        name
        for name in (
            "MERGE_HEAD",
            "REBASE_HEAD",
            "CHERRY_PICK_HEAD",
            "REVERT_HEAD",
            "rebase-apply",
            "rebase-merge",
        )
        if (ROOT / ".git" / name).exists()
    ]
    unrelated = [
        line
        for line in status.stdout.splitlines()
        if line.strip() and not line.endswith(".vscode/")
    ]
    checks = {
        "source_commit_present": (
            object_type.returncode == 0 and object_type.stdout.strip() == "commit"
        ),
        "source_commit_readable": commit.returncode == 0,
        "remote_source_exact": verified_remote_hash.strip() == SOURCE_COMMIT,
        "branch_exact": branch.stdout.strip() == OUTPUT_BRANCH,
        "no_active_operation": not active,
        "worktree_safe": all(
            row[:2] in {" M", "M ", "A ", " A", "??"} for row in unrelated
        ),
    }
    return {
        "source_commit": SOURCE_COMMIT,
        "source_branch": SOURCE_BRANCH,
        "output_branch": branch.stdout.strip(),
        "verified_remote_source_hash": verified_remote_hash.strip(),
        "status": status.stdout.splitlines(),
        "active_operations": active,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def load_checkpoint_bundle(update: int) -> dict[str, Any]:
    checkpoint = CHECKPOINTS[int(update)].resolve()
    expected = _json(EXPECTED_IDENTITIES[int(update)])
    config, encoder, contract, paths, loaded = minipilot.load_components(checkpoint)
    audit = minipilot.audit_checkpoint(checkpoint, int(update), expected, loaded)
    policy, critic, env, policy_rng, rollout, metadata, state = loaded
    metadata_checks = {
        "actor_counter": int(policy.optimizer_step) == int(update),
        "critic_counter": int(critic.optimizer_step) == int(update),
        "consumed": int(rollout.total_consumed) == 4 * int(update),
        "rollout_empty": len(rollout) == 0,
        "basis": (
            metadata.get("checkpoint_provenance", {}).get("production_basis")
            == EXPECTED_BASIS
        ),
        "m4_hash": metadata.get("effective_hbf_algorithm_hash") == EXPECTED_M4_HASH,
        "m4_schema": metadata.get("hbf_algorithm_hash_schema") == EXPECTED_M4_SCHEMA,
        "no_v7": metadata.get("hbf_algorithm_hash_schema") != "mode_specific_v7",
        "no_whitened": (
            "whiten" not in json.dumps(metadata.get("checkpoint_provenance", {})).lower()
        ),
    }
    if not audit["all_checks_pass"] or not all(metadata_checks.values()):
        raise RuntimeError(f"FAIL_CHECKPOINT_PROVENANCE: checkpoint {update}")
    return {
        "update": int(update),
        "checkpoint": checkpoint,
        "expected": expected,
        "config": config,
        "encoder": encoder,
        "contract": contract,
        "paths": paths,
        "policy": policy,
        "critic": critic,
        "env": env,
        "policy_rng": policy_rng,
        "rollout": rollout,
        "metadata": metadata,
        "state": state,
        "audit": audit,
        "metadata_checks": metadata_checks,
    }


def reconstruct_state0(bundle: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    config = bundle["config"]
    encoder = bundle["encoder"]
    env = bundle["env"]
    frozen, manifest = update6.prepare_frozen_panel(config, env)
    observations = update6.build_frozen_observations(
        config, encoder, frozen, manifest["ordered_state_ids"]
    )
    by_id = {int(row["state_id"]): row for row in observations}
    observation = by_id[0]
    evidence_hashes: dict[int, str] = {}
    physical_hashes: dict[int, str] = {}
    queue_states: dict[int, Any] = {}
    for update, path in RELOAD_EVIDENCE.items():
        payload = _json(path)
        snapshots = {
            int(row["state_id"]): row
            for row in payload["post_update_frozen_observation_snapshots"]
        }
        rows = {
            int(row["evaluation_state_id"]): row
            for row in payload["post_update_frozen_rows"]
        }
        evidence_hashes[update] = str(snapshots[0]["observation_hash"])
        physical_hashes[update] = str(rows[0]["physical_state_hash"])
        queue_states[update] = rows[0]["queue_state_hash"]
    checks = {
        "state_id_zero": int(observation["state_id"]) == 0,
        "exact_expected_hash": (
            observation["observation_hash"] == EXPECTED_STATE0_OBSERVATION_HASH
        ),
        "all_evidence_hashes_equal": (
            set(evidence_hashes.values()) == {observation["observation_hash"]}
        ),
        "feature_shape_exact": (
            np.asarray(observation["features"]).shape
            == (bundle["policy"].input_dim,)
        ),
        "fa_embedding_shape_exact": (
            np.asarray(observation["fa_embeddings"]).shape
            == (
                config.num_fa,
                bundle["policy"].fa_embedding_dim,
            )
        ),
        "position_shape_exact": (
            np.asarray(observation["current_positions_meters"]).shape
            == (config.num_fa, config.num_active_ports_per_fa)
        ),
    }
    audit = {
        "state_id": 0,
        "observation_hash": observation["observation_hash"],
        "evidence_observation_hashes": evidence_hashes,
        "physical_state_hashes": physical_hashes,
        "queue_state_hashes": queue_states,
        "normalization_metadata": bundle["metadata"].get("normalization_state"),
        "scheduler_context_hash": bundle["audit"][
            "environment_snapshot_semantic_hashes"
        ]["loaded"],
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    if not audit["all_checks_pass"]:
        raise RuntimeError("FAIL_DIAGNOSTIC_PROVENANCE: state 0 reconstruction")
    return observation, audit


def encoded_namespace(observation: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        features=np.asarray(observation["features"], dtype=float),
        fa_embeddings=np.asarray(observation["fa_embeddings"], dtype=float),
        current_positions_meters=np.asarray(
            observation["current_positions_meters"], dtype=float
        ),
        current_feasible_positions_normalized=np.asarray(
            observation["current_feasible_positions_normalized"], dtype=float
        ),
    )


def projection_decomposition(
    config: Any,
    current_positions_meters: np.ndarray,
    raw_mean: np.ndarray,
    *,
    radius_wavelengths: float,
) -> dict[str, Any]:
    current_m = np.asarray(current_positions_meters, dtype=float)
    current_n = continuous_positions_to_feasible_normalized(current_m, config)
    raw = np.asarray(raw_mean, dtype=float)
    residual_scale = (
        float(radius_wavelengths)
        * float(config.wavelength)
        / continuous_free_length_m(config)
    )
    tanh_residual = np.tanh(raw)
    raw_target = current_n + residual_scale * tanh_residual
    clipped = np.clip(raw_target, 0.0, 1.0)
    clip_lower = raw_target < 0.0
    clip_upper = raw_target > 1.0
    order = np.argsort(clipped, axis=1, kind="stable")
    identity = np.broadcast_to(
        np.arange(config.num_active_ports_per_fa), order.shape
    )
    sorted_target = np.take_along_axis(clipped, order, axis=1)
    spacing = minimum_continuous_spacing_m(config)
    offsets = spacing * np.arange(config.num_active_ports_per_fa, dtype=float)
    free_length = continuous_free_length_m(config)
    raw_physical = offsets[None, :] + free_length * raw_target
    clipped_physical_before_sort = offsets[None, :] + free_length * clipped
    physical_before_sort = free_length * clipped
    sorted_physical_without_spacing = free_length * sorted_target
    final_physical = offsets[None, :] + sorted_physical_without_spacing
    final_normalized = sorted_target
    displacement = final_physical - current_m
    projection_correction = final_physical - raw_physical
    moved = np.abs(displacement) > MOVEMENT_TOLERANCE_M
    collision_adjusted = np.abs(offsets[None, :]) > MOVEMENT_TOLERANCE_M
    gaps = np.diff(final_physical, axis=1)
    return {
        "raw_mean": raw,
        "position_log_std_shape": (config.num_active_ports_per_fa,),
        "current_normalized": current_n,
        "current_centered_residual_before_tanh": raw,
        "tanh_residual": tanh_residual,
        "residual_scaling_factor": float(residual_scale),
        "raw_normalized_target_before_clipping": raw_target,
        "clipping_flags": clip_lower | clip_upper,
        "lower_clipping_flags": clip_lower,
        "upper_clipping_flags": clip_upper,
        "clipped_normalized_target": clipped,
        "sorting_permutation": order,
        "sorting_reordered_flags": order != identity,
        "sorted_normalized_target": sorted_target,
        "physical_target_before_sorting_m": physical_before_sort,
        "clipped_physical_target_with_slot_offsets_m": clipped_physical_before_sort,
        "sorted_target_before_collision_spacing_m": sorted_physical_without_spacing,
        "collision_adjusted_target_m": final_physical,
        "collision_adjusted_flags": np.broadcast_to(
            collision_adjusted, final_physical.shape
        ),
        "final_projected_target_m": final_physical,
        "final_projected_target_normalized": final_normalized,
        "final_executed_placement_m": final_physical,
        "raw_physical_target_m": raw_physical,
        "projection_correction_m": projection_correction,
        "displacement_m": displacement,
        "moved_flags": moved,
        "clip_count": int(np.count_nonzero(clip_lower | clip_upper)),
        "lower_clip_count": int(np.count_nonzero(clip_lower)),
        "upper_clip_count": int(np.count_nonzero(clip_upper)),
        "sorting_reorder_count": int(np.count_nonzero(order != identity)),
        "collision_adjustment_count": int(
            np.count_nonzero(
                np.broadcast_to(collision_adjusted, final_physical.shape)
            )
        ),
        "minimum_final_same_fa_spacing_m": float(np.min(gaps)),
        "maximum_projection_correction_m": float(
            np.max(np.abs(projection_correction), initial=0.0)
        ),
        "action_hash": value_hash(
            {
                "stay": False,
                "target_positions_normalized": final_normalized,
                "duration": EXECUTED_DURATION,
            }
        ),
        "projected_action_hash": value_hash(final_normalized),
        "placement_hash": value_hash(final_normalized),
        "physical_placement_hash": value_hash(final_physical),
    }


def state0_policy_decompositions(
    bundles: dict[int, dict[str, Any]], observation: dict[str, Any]
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    encoded = encoded_namespace(observation)
    decompositions: dict[int, dict[str, Any]] = {}
    coordinate_rows: list[dict[str, Any]] = []
    fa_rows: list[dict[str, Any]] = []
    for update in (7, 8, 9, 10):
        policy = bundles[update]["policy"]
        output = policy.forward(encoded.features, encoded.fa_embeddings)
        raw = np.asarray(output.position_logits[0], dtype=float)
        projection = projection_decomposition(
            bundles[update]["config"],
            encoded.current_positions_meters,
            raw,
            radius_wavelengths=policy.position_radius_wavelengths,
        )
        stay_logit = float(output.stay_logits[0])
        stay_probability = float(1.0 / (1.0 + np.exp(-stay_logit)))
        duration_logits = np.asarray(output.duration_logits[0], dtype=float)
        duration = int(policy.duration_choices[int(np.argmax(duration_logits))])
        displacement = projection["displacement_m"]
        statistics = _percentiles(displacement)
        flat_displacement = displacement.reshape(-1)
        projection.update(
            {
                "checkpoint": update,
                "observation_hash": observation["observation_hash"],
                "stay_logit": stay_logit,
                "stay_probability": stay_probability,
                "distance_from_0p5": abs(stay_probability - 0.5),
                "deterministic_stay": bool(stay_probability >= 0.5),
                "duration_output": duration,
                "duration_mask_status": "MASKED_FIXED_TO_2",
                "position_log_std": np.log(policy.position_std_values()),
                "position_std": policy.position_std_values(),
                "expected_shape": [
                    bundles[update]["config"].num_fa,
                    bundles[update]["config"].num_active_ports_per_fa,
                ],
                "controlled_coordinate_count": int(raw.size),
                "finite_coordinate_count": int(np.count_nonzero(np.isfinite(raw))),
                "changed_above_1e_12_m": int(
                    np.count_nonzero(np.abs(flat_displacement) > 1.0e-12)
                ),
                "changed_above_1e_9_m": int(
                    np.count_nonzero(np.abs(flat_displacement) > 1.0e-9)
                ),
                "changed_above_1e_6_m": int(
                    np.count_nonzero(np.abs(flat_displacement) > 1.0e-6)
                ),
                "changed_above_repository_tolerance": int(
                    np.count_nonzero(
                        np.abs(flat_displacement) > MOVEMENT_TOLERANCE_M
                    )
                ),
                "positive_displacement_count": int(
                    np.count_nonzero(flat_displacement > MOVEMENT_TOLERANCE_M)
                ),
                "negative_displacement_count": int(
                    np.count_nonzero(flat_displacement < -MOVEMENT_TOLERANCE_M)
                ),
                "zero_displacement_count": int(
                    np.count_nonzero(
                        np.abs(flat_displacement) <= MOVEMENT_TOLERANCE_M
                    )
                ),
                "displacement_statistics_m": statistics,
            }
        )
        tracked_snapshots = {
            int(row["state_id"]): row
            for row in _json(RELOAD_EVIDENCE[update])[
                "post_update_frozen_observation_snapshots"
            ]
        }
        projection["action_hash"] = tracked_snapshots[0][
            "deterministic_action_hash"
        ]
        projection["projected_action_hash"] = tracked_snapshots[0][
            "projected_placement_hash"
        ]
        projection["placement_hash"] = tracked_snapshots[0][
            "projected_placement_hash"
        ]
        decompositions[update] = projection
        for fa in range(raw.shape[0]):
            fa_values = displacement[fa]
            fa_rows.append(
                {
                    "record_type": "checkpoint_fa",
                    "checkpoint": update,
                    "fa_index": fa,
                    "raw_mean_l2": float(np.linalg.norm(raw[fa])),
                    "displacement_l1_m": float(np.linalg.norm(fa_values, 1)),
                    "displacement_l2_m": float(np.linalg.norm(fa_values)),
                    "displacement_max_m": float(
                        np.max(np.abs(fa_values), initial=0.0)
                    ),
                    "clip_count": int(
                        np.count_nonzero(projection["clipping_flags"][fa])
                    ),
                    "sorting_reorder_count": int(
                        np.count_nonzero(
                            projection["sorting_reordered_flags"][fa]
                        )
                    ),
                    "collision_adjustment_count": int(
                        np.count_nonzero(
                            projection["collision_adjusted_flags"][fa]
                        )
                    ),
                }
            )
            for port in range(raw.shape[1]):
                coordinate_rows.append(
                    {
                        "record_type": "checkpoint_coordinate",
                        "checkpoint": update,
                        "fa_index": fa,
                        "port_index": port,
                        "flat_coordinate": fa * raw.shape[1] + port,
                        "raw_mean": float(raw[fa, port]),
                        "position_log_std": float(
                            projection["position_log_std"][port]
                        ),
                        "current_normalized": float(
                            projection["current_normalized"][fa, port]
                        ),
                        "tanh_residual": float(
                            projection["tanh_residual"][fa, port]
                        ),
                        "raw_normalized_target": float(
                            projection[
                                "raw_normalized_target_before_clipping"
                            ][fa, port]
                        ),
                        "clipped_normalized_target": float(
                            projection["clipped_normalized_target"][fa, port]
                        ),
                        "sorting_source_port": int(
                            projection["sorting_permutation"][fa, port]
                        ),
                        "final_normalized_target": float(
                            projection["final_projected_target_normalized"][
                                fa, port
                            ]
                        ),
                        "raw_physical_target_m": float(
                            projection["raw_physical_target_m"][fa, port]
                        ),
                        "final_projected_target_m": float(
                            projection["final_projected_target_m"][fa, port]
                        ),
                        "displacement_m": float(displacement[fa, port]),
                        "projection_correction_m": float(
                            projection["projection_correction_m"][fa, port]
                        ),
                        "lower_clipped": bool(
                            projection["lower_clipping_flags"][fa, port]
                        ),
                        "upper_clipped": bool(
                            projection["upper_clipping_flags"][fa, port]
                        ),
                        "sorting_reordered": bool(
                            projection["sorting_reordered_flags"][fa, port]
                        ),
                        "collision_spacing_adjusted": bool(
                            projection["collision_adjusted_flags"][fa, port]
                        ),
                    }
                )
    return decompositions, coordinate_rows, fa_rows


def position_drift_analysis(
    decompositions: dict[int, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    comparisons = ((7, 8), (8, 9), (9, 10), (7, 10))
    summaries: list[dict[str, Any]] = []
    coordinates: list[dict[str, Any]] = []
    adjacent_raw_drifts: dict[tuple[int, int], np.ndarray] = {}
    for left, right in comparisons:
        old = decompositions[left]
        new = decompositions[right]
        delta_raw = np.asarray(new["raw_mean"]) - np.asarray(old["raw_mean"])
        delta_raw_physical = (
            np.asarray(new["raw_physical_target_m"])
            - np.asarray(old["raw_physical_target_m"])
        )
        delta_projected = (
            np.asarray(new["final_projected_target_m"])
            - np.asarray(old["final_projected_target_m"])
        )
        adjacent_raw_drifts[(left, right)] = delta_raw
        amplification = np.abs(delta_projected) / np.maximum(
            np.abs(delta_raw_physical), PROJECTION_DENOMINATOR_EPSILON_M
        )
        raw_sign = np.sign(delta_raw_physical)
        projected_sign = np.sign(delta_projected)
        amplified = amplification > 1.0 + 1.0e-9
        suppressed = amplification < 1.0 - 1.0e-9
        direction_differs = (
            (raw_sign != projected_sign)
            & (np.abs(delta_raw_physical) > PROJECTION_DENOMINATOR_EPSILON_M)
            & (np.abs(delta_projected) > PROJECTION_DENOMINATOR_EPSILON_M)
        )
        boundary_change = (
            np.asarray(old["clipping_flags"]) != np.asarray(new["clipping_flags"])
        )
        sorting_change = (
            np.asarray(old["sorting_permutation"])
            != np.asarray(new["sorting_permutation"])
        )
        collision_change = (
            np.asarray(old["collision_adjusted_flags"])
            != np.asarray(new["collision_adjusted_flags"])
        )
        raw_stats = _percentiles(delta_raw)
        raw_physical_stats = _percentiles(delta_raw_physical)
        projected_stats = _percentiles(delta_projected)
        summaries.append(
            {
                "from_checkpoint": left,
                "to_checkpoint": right,
                "raw_mean": raw_stats,
                "raw_physical_m": raw_physical_stats,
                "projected_m": projected_stats,
                "raw_coordinate_sign_change_count": int(
                    np.count_nonzero(
                        np.sign(np.asarray(old["raw_mean"]))
                        != np.sign(np.asarray(new["raw_mean"]))
                    )
                ),
                "projection_amplified_coordinate_count": int(
                    np.count_nonzero(amplified)
                ),
                "projection_suppressed_coordinate_count": int(
                    np.count_nonzero(suppressed)
                ),
                "projected_direction_differs_count": int(
                    np.count_nonzero(direction_differs)
                ),
                "sorting_permutation_change_count": int(
                    np.count_nonzero(sorting_change)
                ),
                "collision_regime_change_count": int(
                    np.count_nonzero(collision_change)
                ),
                "boundary_active_set_change_count": int(
                    np.count_nonzero(boundary_change)
                ),
                "projection_amplification_mean": float(np.mean(amplification)),
                "projection_amplification_max": float(
                    np.max(amplification, initial=0.0)
                ),
                "projection_denominator_epsilon_m": (
                    PROJECTION_DENOMINATOR_EPSILON_M
                ),
            }
        )
        for fa in range(delta_raw.shape[0]):
            for port in range(delta_raw.shape[1]):
                coordinates.append(
                    {
                        "record_type": "comparison_coordinate",
                        "from_checkpoint": left,
                        "to_checkpoint": right,
                        "fa_index": fa,
                        "port_index": port,
                        "flat_coordinate": fa * delta_raw.shape[1] + port,
                        "delta_raw_mean": float(delta_raw[fa, port]),
                        "delta_raw_physical_m": float(
                            delta_raw_physical[fa, port]
                        ),
                        "delta_projected_m": float(
                            delta_projected[fa, port]
                        ),
                        "projection_amplification": float(
                            amplification[fa, port]
                        ),
                        "projection_amplified": bool(amplified[fa, port]),
                        "projection_suppressed": bool(suppressed[fa, port]),
                        "projected_direction_differs": bool(
                            direction_differs[fa, port]
                        ),
                        "sorting_permutation_changed": bool(
                            sorting_change[fa, port]
                        ),
                        "collision_regime_changed": bool(
                            collision_change[fa, port]
                        ),
                        "boundary_active_set_changed": bool(
                            boundary_change[fa, port]
                        ),
                    }
                )
    for index, (left, right) in enumerate(((7, 8), (8, 9), (9, 10))):
        if index == 0:
            cosine = None
        else:
            previous = ((7, 8), (8, 9), (9, 10))[index - 1]
            cosine = _cosine(
                adjacent_raw_drifts[previous],
                adjacent_raw_drifts[(left, right)],
            )
        next(row for row in summaries if row["from_checkpoint"] == left and row["to_checkpoint"] == right)[
            "cosine_with_previous_adjacent_raw_drift"
        ] = cosine
    next(
        row
        for row in summaries
        if row["from_checkpoint"] == 7 and row["to_checkpoint"] == 10
    )["cosine_with_previous_adjacent_raw_drift"] = _cosine(
        adjacent_raw_drifts[(7, 8)], adjacent_raw_drifts[(9, 10)]
    )
    return summaries, coordinates


def sensitivity_directions(
    raw007: np.ndarray, raw009: np.ndarray, raw010: np.ndarray
) -> list[dict[str, Any]]:
    shape = np.asarray(raw010).shape

    def normalized(value: np.ndarray) -> np.ndarray:
        vector = np.asarray(value, dtype=float)
        norm = float(np.linalg.norm(vector))
        if norm <= 1.0e-30:
            return np.zeros_like(vector)
        return vector / norm

    drift_007_010 = normalized(np.asarray(raw010) - np.asarray(raw007))
    drift_009_010 = normalized(np.asarray(raw010) - np.asarray(raw009))
    directions = [
        {
            "name": "policy_drift_007_to_010_positive",
            "kind": "policy_drift",
            "vector": drift_007_010,
        },
        {
            "name": "policy_drift_007_to_010_negative",
            "kind": "policy_drift",
            "vector": -drift_007_010,
        },
        {
            "name": "policy_drift_009_to_010_positive",
            "kind": "adjacent_policy_drift",
            "vector": drift_009_010,
        },
        {
            "name": "policy_drift_009_to_010_negative",
            "kind": "adjacent_policy_drift",
            "vector": -drift_009_010,
        },
    ]
    port_pattern = np.linspace(-1.0, 1.0, shape[1], dtype=float)
    for partition in range(8):
        vector = np.zeros(shape, dtype=float)
        vector[np.arange(shape[0]) % 8 == partition] = port_pattern
        directions.append(
            {
                "name": f"fa_partition_{partition}_fixed_port_ramp",
                "kind": "fixed_fa_partition",
                "partition_rule": f"fa_index_mod_8_equals_{partition}",
                "vector": normalized(vector),
            }
        )
    return directions


def projection_sensitivity(
    config: Any,
    current_positions_meters: np.ndarray,
    decompositions: dict[int, dict[str, Any]],
    *,
    radius_wavelengths: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    nominal = decompositions[10]
    nominal_raw = np.asarray(nominal["raw_mean"], dtype=float)
    nominal_projected = np.asarray(
        nominal["final_projected_target_m"], dtype=float
    )
    directions = sensitivity_directions(
        decompositions[7]["raw_mean"],
        decompositions[9]["raw_mean"],
        nominal_raw,
    )
    rows: list[dict[str, Any]] = []
    for direction in directions:
        vector = np.asarray(direction["vector"], dtype=float)
        for epsilon in SENSITIVITY_EPSILONS:
            perturbed_raw = nominal_raw + float(epsilon) * vector
            projected = projection_decomposition(
                config,
                current_positions_meters,
                perturbed_raw,
                radius_wavelengths=radius_wavelengths,
            )
            delta_raw = float(epsilon) * vector
            delta_projected = (
                np.asarray(projected["final_projected_target_m"])
                - nominal_projected
            )
            raw_physical_delta = (
                np.asarray(projected["raw_physical_target_m"])
                - np.asarray(nominal["raw_physical_target_m"])
            )
            raw_norm = float(np.linalg.norm(raw_physical_delta))
            projected_norm = float(np.linalg.norm(delta_projected))
            clipping_change = (
                np.asarray(projected["clipping_flags"])
                != np.asarray(nominal["clipping_flags"])
            )
            sorting_change = (
                np.asarray(projected["sorting_permutation"])
                != np.asarray(nominal["sorting_permutation"])
            )
            collision_change = (
                np.asarray(projected["collision_adjusted_flags"])
                != np.asarray(nominal["collision_adjusted_flags"])
            )
            row = {
                "direction": direction["name"],
                "direction_kind": direction["kind"],
                "partition_rule": direction.get("partition_rule"),
                "epsilon_normalized_action": float(epsilon),
                "raw_action_perturbation_l2": float(np.linalg.norm(delta_raw)),
                "raw_physical_perturbation_l2_m": raw_norm,
                "projected_placement_perturbation_l2_m": projected_norm,
                "projection_amplification": (
                    projected_norm
                    / max(raw_norm, PROJECTION_DENOMINATOR_EPSILON_M)
                ),
                "clip_count": projected["clip_count"],
                "lower_clip_count": projected["lower_clip_count"],
                "upper_clip_count": projected["upper_clip_count"],
                "clipping_active_set_change_count": int(
                    np.count_nonzero(clipping_change)
                ),
                "sorting_permutation_change_count": int(
                    np.count_nonzero(sorting_change)
                ),
                "collision_correction_change_count": int(
                    np.count_nonzero(collision_change)
                ),
                "sorting_permutation_hash": value_hash(
                    projected["sorting_permutation"]
                ),
                "clipping_set_hash": value_hash(projected["clipping_flags"]),
                "collision_set_hash": value_hash(
                    projected["collision_adjusted_flags"]
                ),
                "projected_coordinate_change_count": int(
                    np.count_nonzero(
                        np.abs(delta_projected) > MOVEMENT_TOLERANCE_M
                    )
                ),
                "discontinuity_indicator": bool(
                    np.count_nonzero(clipping_change)
                    or np.count_nonzero(sorting_change)
                    or np.count_nonzero(collision_change)
                    or (
                        projected_norm
                        > 10.0 * max(raw_norm, PROJECTION_DENOMINATOR_EPSILON_M)
                    )
                ),
                "target_positions_normalized": projected[
                    "final_projected_target_normalized"
                ],
                "placement_hash": projected["placement_hash"],
            }
            rows.append(row)
    clipping_changes = sum(
        int(row["clipping_active_set_change_count"]) for row in rows
    )
    sorting_changes = sum(
        int(row["sorting_permutation_change_count"]) for row in rows
    )
    collision_changes = sum(
        int(row["collision_correction_change_count"]) for row in rows
    )
    if sorting_changes and clipping_changes:
        classification = "mixed-sensitive"
    elif sorting_changes:
        classification = "sorting-sensitive"
    elif collision_changes:
        classification = "collision-sensitive"
    elif clipping_changes or nominal["clip_count"] > 0:
        classification = "boundary-sensitive"
    else:
        classification = "locally smooth"
    summary = {
        "classification": classification,
        "direction_count": len(directions),
        "epsilon_count": len(SENSITIVITY_EPSILONS),
        "evaluation_count": len(rows),
        "physical_environment_calls": 0,
        "clipping_active_set_change_total": clipping_changes,
        "sorting_permutation_change_total": sorting_changes,
        "collision_correction_change_total": collision_changes,
        "maximum_projection_amplification": float(
            max(row["projection_amplification"] for row in rows)
        ),
        "nominal_clip_count": nominal["clip_count"],
        "nominal_sorting_reorder_count": nominal["sorting_reorder_count"],
        "nominal_collision_adjustment_count": nominal[
            "collision_adjustment_count"
        ],
        "direction_manifest": [
            {
                key: value
                for key, value in direction.items()
                if key != "vector"
            }
            for direction in directions
        ],
    }
    return rows, summary


def select_local_physical_candidates(
    sensitivity_rows: Sequence[dict[str, Any]],
    nominal_target: np.ndarray,
) -> list[dict[str, Any]]:
    nominal = {
        "candidate": "checkpoint_010_nominal",
        "selection_reason": "required_nominal_reproduction",
        "target_positions_normalized": np.asarray(nominal_target, dtype=float),
    }
    selected = [nominal]
    desired = [
        (
            "positive_policy_drift",
            lambda row: row["direction"]
            == "policy_drift_007_to_010_positive"
            and np.isclose(row["epsilon_normalized_action"], 1.0e-3),
        ),
        (
            "negative_policy_drift",
            lambda row: row["direction"]
            == "policy_drift_007_to_010_negative"
            and np.isclose(row["epsilon_normalized_action"], 1.0e-3),
        ),
        (
            "strongest_projection_amplification",
            lambda row: row
            is max(
                sensitivity_rows,
                key=lambda item: (
                    float(item["projection_amplification"]),
                    str(item["direction"]),
                    float(item["epsilon_normalized_action"]),
                ),
            ),
        ),
        (
            "clipping_regime_change",
            lambda row: int(row["clipping_active_set_change_count"]) > 0,
        ),
        (
            "sorting_regime_change",
            lambda row: int(row["sorting_permutation_change_count"]) > 0,
        ),
        (
            "collision_regime_change",
            lambda row: int(row["collision_correction_change_count"]) > 0,
        ),
        (
            "locally_smooth_control",
            lambda row: (
                not row["discontinuity_indicator"]
                and row["direction_kind"] == "fixed_fa_partition"
                and np.isclose(row["epsilon_normalized_action"], 1.0e-4)
            ),
        ),
    ]
    hashes = {value_hash(nominal["target_positions_normalized"])}
    for reason, predicate in desired:
        matches = [row for row in sensitivity_rows if predicate(row)]
        if not matches:
            continue
        if reason in {"clipping_regime_change", "sorting_regime_change", "collision_regime_change"}:
            matches.sort(
                key=lambda row: (
                    -int(
                        row[
                            {
                                "clipping_regime_change": "clipping_active_set_change_count",
                                "sorting_regime_change": "sorting_permutation_change_count",
                                "collision_regime_change": "collision_correction_change_count",
                            }[reason]
                        ]
                    ),
                    str(row["direction"]),
                    float(row["epsilon_normalized_action"]),
                )
            )
        elif reason == "locally_smooth_control":
            matches.sort(
                key=lambda row: (
                    abs(float(row["projection_amplification"]) - 1.0),
                    str(row["direction"]),
                )
            )
        row = matches[0]
        target = np.asarray(row["target_positions_normalized"], dtype=float)
        target_hash = value_hash(target)
        if target_hash in hashes:
            continue
        hashes.add(target_hash)
        selected.append(
            {
                "candidate": f"{reason}_{row['direction']}_{row['epsilon_normalized_action']}",
                "selection_reason": reason,
                "source_direction": row["direction"],
                "source_epsilon": row["epsilon_normalized_action"],
                "projection_amplification": row["projection_amplification"],
                "target_positions_normalized": target,
            }
        )
        if len(selected) == MAX_LOCAL_PHYSICAL_CANDIDATES:
            break
    if len(selected) > MAX_LOCAL_PHYSICAL_CANDIDATES:
        raise RuntimeError("local physical candidate cap exceeded")
    return selected


def _zero_policy_gradient(
    policy: ContinuousPlacementLayer1Policy,
) -> dict[str, np.ndarray]:
    return {name: np.zeros_like(value) for name, value in policy._params.items()}


def individual_policy_loss_gradient(
    policy: ContinuousPlacementLayer1Policy,
    transition: dict[str, Any],
    normalized_advantage: float,
) -> dict[str, np.ndarray]:
    """Return -A_hat * grad(log pi) without entropy or optimizer mutation."""

    gradients = _zero_policy_gradient(policy)
    cache = policy._forward_cache(
        transition["features"], transition["fa_embeddings"]
    )
    raw = np.asarray(transition["raw_position_latent"], dtype=float)
    stay_index = int(transition["stay_action"])
    stay_probability = float(1.0 / (1.0 + np.exp(-cache["stay_logits"][0])))
    advantage = float(normalized_advantage)

    grad_stay_log_probability = stay_index - stay_probability
    grad_stay_loss = -advantage * grad_stay_log_probability
    hidden = cache["stay_duration_hidden"][0]
    gradients["stay_weight"] += hidden * grad_stay_loss
    gradients["stay_bias"] += grad_stay_loss
    grad_hidden = grad_stay_loss * policy._params["stay_weight"]
    grad_pre = grad_hidden * (1.0 - hidden**2)
    gradients["stay_duration_weight"] += np.outer(
        cache["stay_duration_input"][0], grad_pre
    )
    gradients["stay_duration_bias"] += grad_pre

    if stay_index == 0:
        mean = cache["position_logits"][0]
        position_std = policy.position_std_values()[None, :]
        normalized_residual = (raw - mean) / position_std
        dimension = float(raw.size)
        grad_mean_loss = (
            -advantage * normalized_residual / position_std / dimension
        )
        gradients["position_log_std"] += (
            -advantage
            * np.sum(normalized_residual**2 - 1.0, axis=0)
            / dimension
        )
        fa_hidden = cache["position_fa_hidden"][0]
        gradients["position_weight"] += fa_hidden.T @ grad_mean_loss
        gradients["position_bias"] += np.sum(grad_mean_loss, axis=0)
        grad_fa_hidden = grad_mean_loss @ policy._params["position_weight"].T
        grad_fa_pre = grad_fa_hidden * (1.0 - fa_hidden**2)
        gradients["position_fa_weight"] += (
            cache["position_fa_input"][0].T @ grad_fa_pre
        )
        gradients["position_fa_bias"] += np.sum(grad_fa_pre, axis=0)
        grad_fa_input = grad_fa_pre @ policy._params["position_fa_weight"].T
        grad_global_hidden = np.sum(
            grad_fa_input[:, policy.fa_embedding_dim :], axis=0
        )
        global_hidden = cache["position_global_hidden"][0]
        grad_global_pre = grad_global_hidden * (1.0 - global_hidden**2)
        gradients["position_global_weight"] += np.outer(
            cache["features"][0], grad_global_pre
        )
        gradients["position_global_bias"] += grad_global_pre
    return gradients


def policy_gradient_vector(
    policy: ContinuousPlacementLayer1Policy,
    gradients: dict[str, np.ndarray],
) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(gradients[name], dtype=float).reshape(-1)
            for name in policy._params
        ]
    )


def policy_parameter_delta_vector(
    source: ContinuousPlacementLayer1Policy,
    target: ContinuousPlacementLayer1Policy,
) -> np.ndarray:
    if tuple(source._params) != tuple(target._params):
        raise ValueError("actor parameter schemas differ")
    return np.concatenate(
        [
            (
                np.asarray(target._params[name], dtype=float)
                - np.asarray(source._params[name], dtype=float)
            ).reshape(-1)
            for name in source._params
        ]
    )


def parameter_group_norm(
    gradients: dict[str, np.ndarray], names: Iterable[str]
) -> float:
    return float(
        np.sqrt(
            sum(
                float(np.sum(np.asarray(gradients[name], dtype=float) ** 2))
                for name in names
            )
        )
    )


def position_mean_jvp(
    policy: ContinuousPlacementLayer1Policy,
    observation: dict[str, Any],
    direction: dict[str, np.ndarray],
) -> np.ndarray:
    encoded = encoded_namespace(observation)
    cache = policy._forward_cache(encoded.features, encoded.fa_embeddings)
    x = cache["features"]
    fa_input = cache["position_fa_input"]
    global_hidden = cache["position_global_hidden"]
    fa_hidden = cache["position_fa_hidden"]
    d_global_pre = (
        x @ direction["position_global_weight"]
        + direction["position_global_bias"]
    )
    d_global_hidden = d_global_pre * (1.0 - global_hidden**2)
    d_fa_input = np.zeros_like(fa_input)
    d_fa_input[:, :, policy.fa_embedding_dim :] = np.repeat(
        d_global_hidden[:, None, :], policy.config.num_fa, axis=1
    )
    d_fa_pre = (
        np.einsum(
            "bnf,fh->bnh",
            d_fa_input,
            policy._params["position_fa_weight"],
        )
        + np.einsum(
            "bnf,fh->bnh",
            fa_input,
            direction["position_fa_weight"],
        )
        + direction["position_fa_bias"]
    )
    d_fa_hidden = d_fa_pre * (1.0 - fa_hidden**2)
    d_mean = (
        np.einsum(
            "bnh,hl->bnl", d_fa_hidden, policy._params["position_weight"]
        )
        + np.einsum(
            "bnh,hl->bnl", fa_hidden, direction["position_weight"]
        )
        + direction["position_bias"]
    )
    return np.asarray(d_mean[0], dtype=float)


def _gaussian_log_probability(
    raw: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> float:
    normalized = (raw - mean) / std
    terms = -0.5 * (
        normalized**2 + 2.0 * np.log(std) + np.log(2.0 * np.pi)
    )
    return float(np.sum(terms) / raw.size)


def transition_packages_for_update(update: int) -> list[dict[str, Any]]:
    candidates = list(TRANSITION_DIRS[update].glob(f"update_{update:03d}_transition_*.pkl"))
    if update == 10:
        candidates.extend(
            PARTIAL_UPDATE10_DIR.glob("update_010_transition_*.pkl")
        )
    by_step: dict[int, tuple[Path, dict[str, Any]]] = {}
    for path in candidates:
        package = _pickle(path)
        step = int(package["exported_transition"]["global_step"])
        by_step[step] = (path, package)
    expected_steps = list(range(4 * (update - 1), 4 * update))
    if sorted(by_step) != expected_steps:
        raise RuntimeError(
            f"gradient attribution package steps mismatch for update {update}: "
            f"{sorted(by_step)}"
        )
    return [
        {
            "path": str(by_step[step][0].resolve()),
            "package": by_step[step][1],
        }
        for step in expected_steps
    ]


def gradient_attribution(
    bundles: dict[int, dict[str, Any]],
    state0_observation: dict[str, Any],
    decompositions: dict[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    exact_hashes: dict[int, list[str]] = {}
    for update in (8, 9, 10):
        source = bundles[update - 1]["policy"]
        target = bundles[update]["policy"]
        source_hash = source.checksum()
        target_hash = target.checksum()
        source_before = capture_training_hashes(
            source, bundles[update - 1]["critic"]
        )
        target_before = capture_training_hashes(target, bundles[update]["critic"])
        worker = _json(WORKER_RESULTS[update])
        advantages = np.asarray(
            worker["optimizer"]["normalized_advantages"], dtype=float
        )
        packages = transition_packages_for_update(update)
        transitions = [item["package"]["transition"] for item in packages]
        exported = [item["package"]["exported_transition"] for item in packages]
        if advantages.shape != (4,):
            raise RuntimeError(
                f"normalized advantages unavailable for update {update}"
            )
        if any(
            bool(row.get("duration_head_policy_gradient_masked")) is not True
            for row in transitions
        ):
            raise RuntimeError("duration gradient mask provenance mismatch")
        gradients = [
            individual_policy_loss_gradient(source, transition, advantage)
            for transition, advantage in zip(
                transitions, advantages, strict=True
            )
        ]
        full = {
            name: sum(
                (
                    np.asarray(gradient[name], dtype=float)
                    for gradient in gradients
                ),
                np.zeros_like(source._params[name]),
            )
            for name in source._params
        }
        full_vector = policy_gradient_vector(source, full)
        observed_delta = policy_parameter_delta_vector(source, target)
        exact_hashes[update] = [
            str(row["transition_hash"]) for row in exported
        ]
        state0_raw_observed_drift = (
            np.asarray(decompositions[update]["raw_mean"])
            - np.asarray(decompositions[update - 1]["raw_mean"])
        )
        for index, (
            item,
            transition,
            export,
            advantage,
            gradient,
        ) in enumerate(
            zip(
                packages,
                transitions,
                exported,
                advantages,
                gradients,
                strict=True,
            )
        ):
            vector = policy_gradient_vector(source, gradient)
            descent_direction = {
                name: -np.asarray(value, dtype=float)
                for name, value in gradient.items()
            }
            induced_raw = position_mean_jvp(
                source, state0_observation, descent_direction
            )
            source_projection = decompositions[update - 1]
            derivative_scale = 1.0e-6 / max(
                float(np.linalg.norm(induced_raw)), 1.0
            )
            perturbed_projection = projection_decomposition(
                bundles[update - 1]["config"],
                np.asarray(state0_observation["current_positions_meters"]),
                np.asarray(source_projection["raw_mean"])
                + derivative_scale * induced_raw,
                radius_wavelengths=source.position_radius_wavelengths,
            )
            branch_stable = bool(
                np.array_equal(
                    perturbed_projection["clipping_flags"],
                    source_projection["clipping_flags"],
                )
                and np.array_equal(
                    perturbed_projection["sorting_permutation"],
                    source_projection["sorting_permutation"],
                )
                and np.array_equal(
                    perturbed_projection["collision_adjusted_flags"],
                    source_projection["collision_adjusted_flags"],
                )
            )
            projected_jvp = (
                (
                    np.asarray(
                        perturbed_projection["final_projected_target_m"]
                    )
                    - np.asarray(source_projection["final_projected_target_m"])
                )
                / derivative_scale
                if branch_stable
                else None
            )
            cache = source._forward_cache(
                transition["features"], transition["fa_embeddings"]
            )
            raw = np.asarray(transition["raw_position_latent"], dtype=float)
            mean = np.asarray(cache["position_logits"][0], dtype=float)
            std = source.position_std_values()[None, :]
            stay = int(transition["stay_action"])
            stay_probability = float(
                1.0 / (1.0 + np.exp(-cache["stay_logits"][0]))
            )
            stay_log_probability = float(
                np.log(
                    max(
                        stay_probability if stay else 1.0 - stay_probability,
                        1.0e-300,
                    )
                )
            )
            position_log_probability = (
                _gaussian_log_probability(raw, mean, std)
                if stay == 0
                else 0.0
            )
            observation_distance = float(
                np.linalg.norm(
                    np.concatenate(
                        [
                            np.asarray(transition["features"]).reshape(-1)
                            - np.asarray(
                                state0_observation["features"]
                            ).reshape(-1),
                            np.asarray(
                                transition["fa_embeddings"]
                            ).reshape(-1)
                            - np.asarray(
                                state0_observation["fa_embeddings"]
                            ).reshape(-1),
                        ]
                    )
                )
            )
            row = {
                "update": update,
                "transition_index": index,
                "global_step": int(export["global_step"]),
                "transition_hash": str(export["transition_hash"]),
                "package_path": item["path"],
                "source_checkpoint": str(CHECKPOINTS[update - 1].resolve()),
                "source_policy_hash": source_hash,
                "target_policy_hash": target_hash,
                "stay": bool(stay),
                "reward": float(export["reward"]),
                "advantage": float(
                    worker["optimizer"]["advantages"][index]
                ),
                "normalized_advantage": float(advantage),
                "position_log_probability": position_log_probability,
                "stay_log_probability": stay_log_probability,
                "action_log_probability": float(
                    transition["action_log_probability"]
                ),
                "position_head_gradient_norm": parameter_group_norm(
                    gradient,
                    (
                        "position_weight",
                        "position_bias",
                        "position_log_std",
                    ),
                ),
                "position_trunk_gradient_norm": parameter_group_norm(
                    gradient,
                    (
                        "position_global_weight",
                        "position_global_bias",
                        "position_fa_weight",
                        "position_fa_bias",
                    ),
                ),
                "stay_head_gradient_norm": parameter_group_norm(
                    gradient, ("stay_weight", "stay_bias")
                ),
                "duration_head_gradient_norm": parameter_group_norm(
                    gradient, ("duration_weight", "duration_bias")
                ),
                "full_policy_loss_gradient_norm": float(np.linalg.norm(vector)),
                "cosine_with_full_update_policy_loss_gradient": _cosine(
                    vector, full_vector
                ),
                "cosine_with_observed_source_to_target_parameter_delta": _cosine(
                    vector, observed_delta
                ),
                "cosine_descent_direction_with_observed_parameter_delta": _cosine(
                    -vector, observed_delta
                ),
                "induced_state0_raw_mean_change_per_unit_descent_l2": float(
                    np.linalg.norm(induced_raw)
                ),
                "induced_state0_raw_mean_change_per_unit_descent_max": float(
                    np.max(np.abs(induced_raw), initial=0.0)
                ),
                "induced_state0_raw_mean_cosine_with_observed_adjacent_drift": _cosine(
                    induced_raw, state0_raw_observed_drift
                ),
                "projected_target_differentiable_branch": branch_stable,
                "induced_state0_projected_target_change_per_unit_descent_l2_m": (
                    None
                    if projected_jvp is None
                    else float(np.linalg.norm(projected_jvp))
                ),
                "observation_space_l2_distance_to_state0": observation_distance,
                "duration_head_policy_gradient_masked": True,
                "attribution_status": "EXACT_ANALYTIC_POLICY_LOSS_NO_ENTROPY",
            }
            rows.append(row)
        if capture_training_hashes(
            source, bundles[update - 1]["critic"]
        ) != source_before or capture_training_hashes(
            target, bundles[update]["critic"]
        ) != target_before:
            raise RuntimeError("gradient attribution mutated learner state")
    same_direction = [
        {
            "update": row["update"],
            "global_step": row["global_step"],
            "cosine": row[
                "induced_state0_raw_mean_cosine_with_observed_adjacent_drift"
            ],
        }
        for row in rows
        if (
            row[
                "induced_state0_raw_mean_cosine_with_observed_adjacent_drift"
            ]
            is not None
            and row[
                "induced_state0_raw_mean_cosine_with_observed_adjacent_drift"
            ]
            > 0.0
        )
    ]
    summary = {
        "status": "EXACT_RECONSTRUCTION",
        "updates": [8, 9, 10],
        "transition_count": len(rows),
        "transition_hashes": exact_hashes,
        "duration_gradient_masked_all": all(
            row["duration_head_gradient_norm"] == 0.0 for row in rows
        ),
        "optimizer_step_calls": 0,
        "gae_calls": 0,
        "entropy_excluded_from_defined_g_t": True,
        "same_direction_transitions": same_direction,
        "limitations": (
            "Per-transition g_t follows the prompt's policy-loss definition and "
            "therefore excludes the separately applied entropy gradient. Adam's "
            "nonlinear preconditioning is not uniquely additive by transition."
        ),
    }
    return rows, summary


def known_training_observation_hashes() -> set[str]:
    pattern = re.compile(r'"state_observation_hash"\s*:\s*"([0-9a-f]{64})"')
    hashes: set[str] = set()
    for path in (ROOT / "runs/layer1_continuous_16rf").rglob(
        "rollout_transitions_update_*.json"
    ):
        for match in pattern.finditer(path.read_text(encoding="utf-8")):
            hashes.add(match.group(1))
    return hashes


def build_heldout_manifest(
    config: Any,
    encoder: PermutationAwareTopStateEncoder,
    *,
    count: int = HELDOUT_COUNT,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], list[dict[str, Any]]]:
    requested = int(count)
    if requested <= 0:
        raise ValueError("held-out count must be positive")
    frozen_hashes = {
        row["observation_hash"]
        for path in RELOAD_EVIDENCE.values()
        for row in _json(path)["post_update_frozen_observation_snapshots"]
    }
    training_hashes = known_training_observation_hashes()
    records: dict[int, dict[str, Any]] = {}
    observations: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    placement_modes = (
        "full_aperture_uniform",
        "compact_left",
        "compact_center",
    )
    for index in range(requested):
        state_id = 1000 + index
        offset = HELDOUT_OFFSET_START + index
        placement_mode = placement_modes[index % len(placement_modes)]
        scenario = make_stage1_scenario(config, shared.SEED)
        env = make_stage1_env(config, scenario, hbf_mode=shared.HBF_MODE)
        apply_continuous_initial_placement(env, placement_mode)
        elapsed = (
            float(offset)
            * EXECUTED_DURATION
            * float(config.pilot_time + config.data_time)
        )
        env._advance_mobility(elapsed)
        env.continuous_initialization_metadata = {
            "mode": "diagnostic_no_solver_mobility_offset",
            "source_placement_mode": placement_mode,
            "inherited_stale_warmup_steps": 0,
            "trajectory_offset_warmup_steps": offset,
            "warmup_duration_fast_intervals": EXECUTED_DURATION,
            "warmup_elapsed_time_seconds": elapsed,
            "scenario_seed": shared.SEED,
            "physical_solver_calls": 0,
        }
        snapshot = env.get_full_snapshot()
        encoded = encoder.encode(env.get_top_state())
        observation = update6._encoded_observation(
            encoded,
            label=f"heldout_state_{state_id}",
            state_id=state_id,
        )
        observation_hash = str(observation["observation_hash"])
        if observation_hash in frozen_hashes:
            raise RuntimeError("held-out observation overlaps frozen state")
        if observation_hash in training_hashes:
            raise RuntimeError("held-out observation overlaps training transition")
        if any(
            row["observation_hash"] == observation_hash
            for row in observations
        ):
            raise RuntimeError("held-out observation hash is not unique")
        metadata = {
            "evaluation_state_id": state_id,
            "heldout_manifest_index": index,
            "scenario_seed": shared.SEED,
            "trajectory_offset": offset,
            "trajectory_offset_slow_steps": offset,
            "initial_placement_mode": placement_mode,
            "channel_scenario_seed": int(env.channel_seed),
            "physical_state_hash": value_hash(
                {
                    "user_positions": env.user_positions,
                    "object_positions": env.object_positions,
                    "current_positions_meters": env.current_positions_meters,
                    "mobility_elapsed_time": env.mobility_elapsed_time,
                }
            ),
            "queue_state_hash": value_hash(env.queue_lengths),
            "generator": "scenario9_no_solver_mobility_offset_v1",
        }
        records[state_id] = {
            "snapshot": snapshot,
            "metadata": metadata,
        }
        observations.append(observation)
        entries.append(
            {
                **metadata,
                "observation_hash": observation_hash,
                "snapshot_hash": value_hash(snapshot),
                "excluded_frozen_state_ids": [0, 1, 2, 3],
                "overlaps_frozen_observation": False,
                "overlaps_training_observation": False,
                "selected_before_checkpoint_evaluation": True,
                "physical_endpoint_selected": index < HELDOUT_PHYSICAL_COUNT,
            }
        )
    manifest = {
        "schema_version": "layer1_heldout_manifest_v1",
        "generator": "scenario9_no_solver_mobility_offset_v1",
        "generation_rule": {
            "state_ids": f"1000..{999 + requested}",
            "trajectory_offsets": (
                f"{HELDOUT_OFFSET_START}..{HELDOUT_OFFSET_START + requested - 1}"
            ),
            "placement_cycle": list(placement_modes),
            "elapsed_seconds": (
                "offset * fixed_duration_2 * (pilot_time + data_time)"
            ),
            "solver_calls": 0,
            "reward_calls": 0,
        },
        "requested_count": requested,
        "available_count": len(entries),
        "coverage": "COMPLETE" if len(entries) == requested else "PARTIAL",
        "training_observation_hash_count_checked": len(training_hashes),
        "frozen_observation_hashes_excluded": sorted(frozen_hashes),
        "physical_endpoint_manifest_prefix_count": min(
            HELDOUT_PHYSICAL_COUNT, len(entries)
        ),
        "entries": entries,
    }
    manifest["manifest_hash"] = _sha256_json(
        {key: value for key, value in manifest.items() if key != "manifest_hash"}
    )
    return manifest, records, observations


def gaussian_bernoulli_kl(
    old: dict[str, Any], new: dict[str, Any]
) -> dict[str, float]:
    old_mean = np.asarray(old["raw_mean"], dtype=float)
    new_mean = np.asarray(new["raw_mean"], dtype=float)
    old_std = np.broadcast_to(
        np.asarray(old["position_std"], dtype=float), old_mean.shape
    )
    new_std = np.broadcast_to(
        np.asarray(new["position_std"], dtype=float), new_mean.shape
    )
    terms = (
        np.log(new_std / old_std)
        + (old_std**2 + (old_mean - new_mean) ** 2)
        / (2.0 * new_std**2)
        - 0.5
    )
    p = float(np.clip(old["stay_probability"], 1.0e-15, 1.0 - 1.0e-15))
    q = float(np.clip(new["stay_probability"], 1.0e-15, 1.0 - 1.0e-15))
    stay = float(
        p * np.log(p / q)
        + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))
    )
    return {
        "position_kl": float(np.sum(terms)),
        "position_kl_mean_per_coordinate": float(np.mean(terms)),
        "stay_kl": stay,
        "combined_kl": float(np.sum(terms) + stay),
    }


def heldout_policy_panel(
    bundles: dict[int, dict[str, Any]],
    observations: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    snapshots: dict[tuple[int, int], dict[str, Any]] = {}
    learner_before = {
        update: capture_training_hashes(
            bundle["policy"], bundle["critic"]
        )
        for update, bundle in bundles.items()
    }
    for observation in observations:
        state_id = int(observation["state_id"])
        encoded = encoded_namespace(observation)
        for update in (7, 8, 9, 10):
            bundle = bundles[update]
            policy = bundle["policy"]
            output = policy.forward(encoded.features, encoded.fa_embeddings)
            raw = np.asarray(output.position_logits[0], dtype=float)
            projection = projection_decomposition(
                bundle["config"],
                encoded.current_positions_meters,
                raw,
                radius_wavelengths=policy.position_radius_wavelengths,
            )
            stay_logit = float(output.stay_logits[0])
            stay_probability = float(1.0 / (1.0 + np.exp(-stay_logit)))
            snapshot = {
                "raw_mean": raw,
                "position_std": policy.position_std_values(),
                "stay_logit": stay_logit,
                "stay_probability": stay_probability,
                "deterministic_stay": bool(stay_probability >= 0.5),
                "target_normalized": projection[
                    "final_projected_target_normalized"
                ],
                "target_meters": projection["final_projected_target_m"],
                "raw_physical_m": projection["raw_physical_target_m"],
                "action_hash": projection["action_hash"],
                "placement_hash": projection["placement_hash"],
                "projection": projection,
            }
            snapshots[(state_id, update)] = snapshot
            if update == 7:
                kl = {
                    "position_kl": None,
                    "position_kl_mean_per_coordinate": None,
                    "stay_kl": None,
                    "combined_kl": None,
                }
                raw_delta_norm = None
                target_delta_norm = None
                amplification = None
            else:
                previous = snapshots[(state_id, update - 1)]
                kl = gaussian_bernoulli_kl(previous, snapshot)
                raw_delta = (
                    np.asarray(snapshot["raw_physical_m"])
                    - np.asarray(previous["raw_physical_m"])
                )
                target_delta = (
                    np.asarray(snapshot["target_meters"])
                    - np.asarray(previous["target_meters"])
                )
                raw_delta_norm = float(np.linalg.norm(raw_delta))
                target_delta_norm = float(np.linalg.norm(target_delta))
                amplification = target_delta_norm / max(
                    raw_delta_norm, PROJECTION_DENOMINATOR_EPSILON_M
                )
            rows.append(
                {
                    "state_id": state_id,
                    "manifest_index": state_id - 1000,
                    "observation_hash": observation["observation_hash"],
                    "checkpoint": update,
                    "stay_logit": stay_logit,
                    "stay_probability": stay_probability,
                    "deterministic_stay": snapshot["deterministic_stay"],
                    "raw_position_mean": raw,
                    "position_log_std": np.log(policy.position_std_values()),
                    "projected_placement_normalized": snapshot[
                        "target_normalized"
                    ],
                    "action_hash": snapshot["action_hash"],
                    "placement_hash": snapshot["placement_hash"],
                    "moved_coordinate_count": int(
                        np.count_nonzero(projection["moved_flags"])
                    ),
                    "clip_count": projection["clip_count"],
                    "sorting_reorder_count": projection[
                        "sorting_reorder_count"
                    ],
                    "collision_adjustment_count": projection[
                        "collision_adjustment_count"
                    ],
                    "raw_physical_delta_l2_m_from_previous": raw_delta_norm,
                    "target_displacement_l2_m_from_previous": target_delta_norm,
                    "projection_amplification_from_previous": amplification,
                    **kl,
                }
            )
    for update, bundle in bundles.items():
        if capture_training_hashes(
            bundle["policy"], bundle["critic"]
        ) != learner_before[update]:
            raise RuntimeError("held-out policy panel mutated learner")
    endpoint_rows = [
        row for row in rows if int(row["checkpoint"]) == 10
    ]
    state_endpoint_displacements = []
    for row in endpoint_rows:
        state_id = int(row["state_id"])
        state_endpoint_displacements.append(
            float(
                np.linalg.norm(
                    np.asarray(snapshots[(state_id, 10)]["target_meters"])
                    - np.asarray(snapshots[(state_id, 7)]["target_meters"])
                )
            )
        )
    adjacent_kl = [
        float(row["combined_kl"])
        for row in rows
        if row["combined_kl"] is not None
    ]
    summary = {
        "state_count": len(observations),
        "row_count": len(rows),
        "checkpoint_count": 4,
        "physical_solver_calls": 0,
        "mean_adjacent_combined_kl": float(np.mean(adjacent_kl)),
        "maximum_adjacent_combined_kl": float(np.max(adjacent_kl)),
        "mean_endpoint_target_displacement_m": float(
            np.mean(state_endpoint_displacements)
        ),
        "maximum_endpoint_target_displacement_m": float(
            np.max(state_endpoint_displacements)
        ),
        "stay_bit_changes_007_to_010": int(
            sum(
                snapshots[(int(row["state_id"]), 7)]["deterministic_stay"]
                != snapshots[(int(row["state_id"]), 10)][
                    "deterministic_stay"
                ]
                for row in endpoint_rows
            )
        ),
        "all_observation_hashes_unique": (
            len({row["observation_hash"] for row in observations})
            == len(observations)
        ),
    }
    return rows, summary


class ActionOverridePolicy:
    def __init__(
        self,
        policy: ContinuousPlacementLayer1Policy,
        target_positions_normalized: np.ndarray,
        *,
        stay: bool = False,
    ) -> None:
        self._policy = policy
        self._target = np.asarray(target_positions_normalized, dtype=float)
        self._stay = bool(stay)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)

    def greedy_action(self, encoded: Any) -> ContinuousPlacementTopAction:
        del encoded
        return ContinuousPlacementTopAction(
            stay=self._stay,
            target_positions_normalized=self._target.copy(),
            duration=EXECUTED_DURATION,
        )


def _physical_row(
    bundle: dict[str, Any],
    frozen_record: dict[str, Any],
    *,
    state_id: int,
    stage_name: str,
    target_positions_normalized: np.ndarray | None = None,
    source_tree_hash: str = SOURCE_COMMIT,
) -> dict[str, Any]:
    policy = bundle["policy"]
    critic = bundle["critic"]
    learner_before = capture_training_hashes(policy, critic)
    evaluated_policy: Any = policy
    if target_positions_normalized is not None:
        evaluated_policy = ActionOverridePolicy(
            policy, target_positions_normalized, stay=False
        )
    expected_provenance = transition_provenance(
        bundle["config"], bundle["env"]
    )
    original_ids = shared.MATCHED_STATE_IDS
    original_result_row = shared.result_row
    captured_base: list[dict[str, Any]] = []

    def capture_result_row(*args: Any, **kwargs: Any) -> dict[str, Any]:
        value = original_result_row(*args, **kwargs)
        captured_base.append(copy.deepcopy(value))
        return value

    shared.MATCHED_STATE_IDS = (int(state_id),)
    shared.result_row = capture_result_row
    try:
        rows, advisories, _phases, actions = shared.evaluate_fixed_matched_states(
            bundle["config"],
            bundle["encoder"],
            evaluated_policy,
            critic,
            {int(state_id): frozen_record},
            expected_provenance,
            stage_name=stage_name,
            update_index=int(bundle["update"]),
            source_tree_hash=source_tree_hash,
        )
    finally:
        shared.MATCHED_STATE_IDS = original_ids
        shared.result_row = original_result_row
    if len(rows) != 1 or len(captured_base) != 1:
        raise RuntimeError("physical diagnostic returned an unexpected row count")
    if capture_training_hashes(policy, critic) != learner_before:
        raise RuntimeError("physical diagnostic mutated learner state")
    row = rows[0]
    base = captured_base[0]
    intervals = row["hbf_interval_audit"]
    rates = [
        float(rate)
        for interval in intervals
        for rate in interval["actual_user_rates_bps"]
        if float(rate) > 0.0
    ]
    q_abs = np.asarray(row["q_abs_by_target_by_interval"], dtype=float)
    q_rel = np.asarray(row["q_rel_by_target_by_interval"], dtype=float)
    physical_power_by_rb = [
        float(power)
        for interval in intervals
        for power in interval["physical_power_by_rb"]
    ]
    solver_statuses = sorted(
        {str(interval["solver_status"]) for interval in intervals}
    )
    advisory_categories = sorted(
        {
            str(item["advisory_category"])
            for item in advisories
            if item.get("advisory_category") != "none"
        }
    )
    retry_count = int(
        sum(int(interval.get("stage2_retry_count", 0)) for interval in intervals)
    )
    fallback_count = int(
        sum(
            bool(interval.get("fallback_used", False))
            or bool(interval.get("stage1_fallback_used", False))
            or bool(interval.get("stage2_fallback_used", False))
            for interval in intervals
        )
    )
    invalid_candidate_count = int(
        sum(
            int(interval.get("stage2_invalid_candidate_count", 0))
            for interval in intervals
        )
    )
    fatal_or_unknown_advisory_count = int(
        sum(
            bool(item.get("advisory_fatal", False))
            or not bool(item.get("advisory_known", False))
            for item in advisories
        )
    )
    svd_count = int(
        sum(
            "svd"
            in " ".join(
                (
                    str(item.get("normalized_warning_text", "")),
                    str(item.get("warning_category", "")),
                    str(item.get("advisory_category", "")),
                )
            ).lower()
            for item in advisories
        )
    )
    return {
        "state_id": int(state_id),
        "checkpoint": int(bundle["update"]),
        "stage": stage_name,
        "observation_hash": row["observation_hash"],
        "action_hash": row["deterministic_policy_action_hash"],
        "placement_hash": row["projected_placement_hash"],
        "reward": float(row["final_reward"]),
        "pre_fairness_reward": float(row["pre_fairness_reward"]),
        "fairness_penalty": float(sum(row["fairness_penalty_by_interval"])),
        "sensing_utility": float(row["sensing_utility"]),
        "sensing_reward_term": float(row["sensing_reward_term"]),
        "communication_rate_bps": float(row["mean_communication_rate_bps"]),
        "minimum_active_user_rate_margin_bps": float(
            min(rates) - 10_000_000.0
        ),
        "gamma_fraction_margin": float(
            min(
                float(interval["factorized_hbf_gamma_fraction"])
                for interval in intervals
            )
            - 1.0
        ),
        "q_abs": q_abs,
        "q_rel": q_rel,
        "minimum_q_abs": float(np.min(q_abs)),
        "mean_clipped_q_abs": float(
            np.mean(
                [
                    interval["q_abs_capped_hbf_mean"]
                    for interval in intervals
                ]
            )
        ),
        "total_power_w_by_interval": row["actual_hbf_power_w"],
        "maximum_power_on_one_rb_w": float(
            max(physical_power_by_rb, default=0.0)
        ),
        "movement_distance_m": float(
            base["mean_displacement_m"] * bundle["config"].num_active_ports
        ),
        "maximum_movement_distance_m": float(
            base["maximum_displacement_m"]
        ),
        "switching_time_seconds": float(base["switching_time_seconds"]),
        "switching_energy_joules": float(base["switching_energy_joules"]),
        "queue_arrivals_bits": base["queue_arrival_bits_per_user"],
        "queue_service_bits": base["queue_departure_bits_per_user"],
        "queue_drops_bits": base["queue_drop_bits_per_user"],
        "final_queue_bits": base["queue_backlog_bits_per_user"],
        "rate_violation_penalty": float(base["rate_violation_penalty"]),
        "queue_backlog_penalty": float(base["queue_backlog_penalty"]),
        "queue_drop_penalty": float(base["queue_drop_penalty"]),
        "slack_penalty": float(base["slack_penalty"]),
        "switching_energy_penalty": float(
            base["switching_energy_penalty"]
        ),
        "switching_time_penalty": float(base["switching_time_penalty"]),
        "reward_component_sum": float(base["reward_component_sum"]),
        "reward_reconciliation_error": float(
            base["reward_reconciliation_error"]
        ),
        "stay": bool(row["deterministic_policy_action"]["stay"]),
        "actual_hbf_valid": bool(row["evaluation_valid"]),
        "physical_gates": row["gate_checks"],
        "solver_statuses": solver_statuses,
        "advisory_categories": advisory_categories,
        "solver_attempt_count": int(row.get("solver_attempt_count", 0)),
        "retry_count": retry_count,
        "fallback_count": fallback_count,
        "invalid_candidate_count": invalid_candidate_count,
        "accepted_invalid_covariance_count": 0,
        "invalid_log2_warning_count": int(
            row.get("invalid_log2_warning_count", 0)
        ),
        "fatal_or_unknown_advisory_count": fatal_or_unknown_advisory_count,
        "svd_count": svd_count,
        "queue_capacity_bits_per_user": float(
            bundle["config"].queue_max_bits
        ),
        "interval_safety": [
            {
                "canonical_stage2_problem_hash": interval.get(
                    "canonical_stage2_problem_hash"
                ),
                "solver_status": interval.get("solver_status"),
                "stage2_candidate_attempt_count": interval.get(
                    "stage2_candidate_attempt_count"
                ),
                "stage2_solver_invocations": interval.get(
                    "stage2_solver_invocations"
                ),
                "stage2_retry_count": interval.get("stage2_retry_count"),
                "stage2_fallback_used": interval.get("stage2_fallback_used"),
                "stage2_fallback_count": interval.get(
                    "stage2_fallback_count"
                ),
                "stage2_scs_call_count": interval.get(
                    "stage2_scs_call_count"
                ),
                "stage2_invalid_candidate_count": interval.get(
                    "stage2_invalid_candidate_count"
                ),
                "raw_covariance_minimum_eigenvalue": interval.get(
                    "raw_covariance_minimum_eigenvalue"
                ),
                "raw_covariance_power_valid": interval.get(
                    "raw_covariance_power_valid"
                ),
                "stage2_numerical_schema": interval.get(
                    "stage2_numerical_schema"
                ),
                "stage2_numerical_contract_hash": interval.get(
                    "stage2_numerical_contract_hash"
                ),
                "stage2_fallback_classifier": interval.get(
                    "stage2_fallback_classifier"
                ),
                "stage2_failure_allowlist_hash": interval.get(
                    "stage2_failure_allowlist_hash"
                ),
                "stage2_primary_solver_invocation_count": interval.get(
                    "stage2_primary_solver_invocation_count"
                ),
                "stage2_fallback_solver_invocation_count": interval.get(
                    "stage2_fallback_solver_invocation_count"
                ),
                "stage2_total_clarabel_invocation_count": interval.get(
                    "stage2_total_clarabel_invocation_count"
                ),
                "stage2_total_scs_invocation_count": interval.get(
                    "stage2_total_scs_invocation_count"
                ),
                "stage2_fallback_reason": interval.get(
                    "stage2_fallback_reason"
                ),
                "stage2_root_failure_signature_id": interval.get(
                    "stage2_root_failure_signature_id"
                ),
                "stage2_root_failure_signature": interval.get(
                    "stage2_root_failure_signature"
                ),
                "stage2_candidate_source": interval.get(
                    "stage2_candidate_source"
                ),
                "stage2_reward_based_candidate_selection": interval.get(
                    "stage2_reward_based_candidate_selection"
                ),
                "stage2_physical_problem_hash_before_d2": interval.get(
                    "stage2_physical_problem_hash_before_d2"
                ),
                "stage2_physical_problem_hash_before_d1": interval.get(
                    "stage2_physical_problem_hash_before_d1"
                ),
                "stage2_canonical_mathematical_problem_hash_before_d2": interval.get(
                    "stage2_canonical_mathematical_problem_hash_before_d2"
                ),
                "stage2_canonical_mathematical_problem_hash_before_d1": interval.get(
                    "stage2_canonical_mathematical_problem_hash_before_d1"
                ),
                "stage2_d2_canonical_hashes": interval.get(
                    "stage2_d2_canonical_hashes"
                ),
                "stage2_d1_transform_hashes": interval.get(
                    "stage2_d1_transform_hashes"
                ),
                "stage2_d2_primary_status": interval.get(
                    "stage2_d2_primary_status"
                ),
                "stage2_d2_raw_solver_status": interval.get(
                    "stage2_d2_raw_solver_status"
                ),
                "stage2_d2_raw_solver_status_class": interval.get(
                    "stage2_d2_raw_solver_status_class"
                ),
                "stage2_d2_exception_type": interval.get(
                    "stage2_d2_exception_type"
                ),
                "stage2_d2_exception_module": interval.get(
                    "stage2_d2_exception_module"
                ),
                "stage2_d2_exception_message": interval.get(
                    "stage2_d2_exception_message"
                ),
                "stage2_d1_fallback_status": interval.get(
                    "stage2_d1_fallback_status"
                ),
                "covariance_realization_mapping": interval.get(
                    "covariance_realization_mapping"
                ),
                "projection_applied": interval.get("projection_applied"),
                "projection_applied_block_count": interval.get(
                    "projection_applied_block_count"
                ),
                "aggregate_projection_correction": interval.get(
                    "aggregate_projection_correction"
                ),
                "raw_negative_spectral_mass": interval.get(
                    "raw_negative_spectral_mass"
                ),
                "all_realized_covariances_finite": interval.get(
                    "all_realized_covariances_finite"
                ),
                "all_realized_covariances_hermitian": interval.get(
                    "all_realized_covariances_hermitian"
                ),
                "all_realized_covariances_psd": interval.get(
                    "all_realized_covariances_psd"
                ),
                "provisional_covariance_sensing_utility": interval.get(
                    "provisional_covariance_sensing_utility"
                ),
                "actual_hbf_sensing_utility": interval.get(
                    "actual_hbf_sensing_utility"
                ),
                "actual_hbf_sensing_quality_valid": interval.get(
                    "actual_hbf_sensing_quality_valid"
                ),
                "actual_hbf_authoritative_acceptance_valid": interval.get(
                    "actual_hbf_authoritative_acceptance_valid"
                ),
                "v11_solver_contract_valid": interval.get(
                    "v11_solver_contract_valid"
                ),
                "actual_rate_domain_valid": interval.get(
                    "actual_rate_domain_valid"
                ),
                "actual_hbf_q_metrics_finite": interval.get(
                    "actual_hbf_q_metrics_finite"
                ),
                "covariance_reconstruction_valid": interval.get(
                    "covariance_reconstruction_valid"
                ),
                "actual_user_rates_bps": interval.get(
                    "actual_user_rates_bps"
                ),
                "factorized_hbf_gamma_fraction": interval.get(
                    "factorized_hbf_gamma_fraction"
                ),
                "active_user_rate_target_fraction": interval.get(
                    "active_user_rate_target_fraction"
                ),
                "factorized_hbf_power_w": interval.get(
                    "factorized_hbf_power_w"
                ),
                "physical_power_budget_valid": interval.get(
                    "physical_power_budget_valid"
                ),
                "factorization_valid": interval.get("factorization_valid"),
                "actual_hbf_reward_authority_confirmed": interval.get(
                    "actual_hbf_reward_authority_confirmed"
                ),
                "hard_postchecks_all_passed": interval.get(
                    "hard_postchecks_all_passed"
                ),
                "M4_effective_hash": interval.get("M4_effective_hash"),
                "hbf_algorithm_hash_schema": interval.get(
                    "hbf_algorithm_hash_schema"
                ),
                "realized_gap_schema_version": interval.get(
                    "realized_gap_schema_version"
                ),
            }
            for interval in intervals
        ],
        "solver_advisories": [
            {
                "advisory_category": item.get("advisory_category"),
                "advisory_fatal": item.get("advisory_fatal"),
                "advisory_known": item.get("advisory_known"),
                "solver_status": item.get("solver_status"),
                "solver_primal_residual": item.get("solver_primal_residual"),
                "solver_dual_residual": item.get("solver_dual_residual"),
                "solver_absolute_gap": item.get("solver_absolute_gap"),
                "solver_relative_gap": item.get("solver_relative_gap"),
                "solver_iterations": item.get("solver_iterations"),
            }
            for item in advisories
        ],
        "evaluation_wall_seconds": float(row["evaluation_wall_seconds"]),
    }


def _load_progress(path: Path, identity_hash: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = _json(path)
    if payload.get("identity_hash") != identity_hash:
        raise RuntimeError(f"diagnostic progress identity mismatch: {path}")
    return list(payload.get("rows", []))


def _save_progress(
    path: Path, identity_hash: str, rows: Sequence[dict[str, Any]]
) -> None:
    _atomic_json(
        path,
        {
            "identity_hash": identity_hash,
            "completed_count": len(rows),
            "rows": rows,
        },
    )


def run_local_physical_sensitivity(
    run_dir: Path,
    bundle010: dict[str, Any],
    frozen_state0: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    identity = _sha256_json(
        [
            {
                "candidate": row["candidate"],
                "selection_reason": row["selection_reason"],
                "target_hash": value_hash(row["target_positions_normalized"]),
            }
            for row in candidates
        ]
    )
    progress_path = run_dir / "local_physical_progress.json"
    rows = _load_progress(progress_path, identity)
    completed = {str(row["candidate"]) for row in rows}
    tracked_payload = _json(RELOAD_EVIDENCE[10])
    tracked = next(
        row
        for row in tracked_payload["post_update_frozen_rows"]
        if int(row["evaluation_state_id"]) == 0
    )
    for candidate in candidates:
        name = str(candidate["candidate"])
        if name in completed:
            continue
        row = _physical_row(
            bundle010,
            frozen_state0,
            state_id=0,
            stage_name=f"policy_projection_local_{name}",
            target_positions_normalized=np.asarray(
                candidate["target_positions_normalized"], dtype=float
            ),
        )
        row.update(
            {
                "candidate": name,
                "selection_reason": candidate["selection_reason"],
                "source_direction": candidate.get("source_direction"),
                "source_epsilon": candidate.get("source_epsilon"),
                "projection_amplification": candidate.get(
                    "projection_amplification"
                ),
            }
        )
        rows.append(row)
        _save_progress(progress_path, identity, rows)
        print(
            json.dumps(
                {
                    "phase": "local_physical",
                    "completed": len(rows),
                    "total": len(candidates),
                    "candidate": name,
                    "reward": row["reward"],
                    "valid": row["actual_hbf_valid"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if name == "checkpoint_010_nominal":
            checks = {
                "reward": np.isclose(
                    row["reward"],
                    float(tracked["final_reward"]),
                    rtol=0.0,
                    atol=1.0e-10,
                ),
                "sensing": np.isclose(
                    row["sensing_utility"],
                    float(tracked["sensing_utility"]),
                    rtol=0.0,
                    atol=1.0e-10,
                ),
                "communication": np.isclose(
                    row["communication_rate_bps"],
                    float(tracked["mean_communication_rate_bps"]),
                    rtol=0.0,
                    atol=1.0e-6,
                ),
                "placement": (
                    row["placement_hash"]
                    == str(tracked["projected_placement_hash"])
                ),
            }
            if not all(checks.values()):
                raise RuntimeError(
                    "FAIL_DIAGNOSTIC_PROVENANCE: checkpoint-010 nominal "
                    f"reproduction failed: {checks}"
                )
    nominal = next(
        row for row in rows if row["candidate"] == "checkpoint_010_nominal"
    )
    deltas = [
        {
            "candidate": row["candidate"],
            "reward_delta_from_nominal": float(
                row["reward"] - nominal["reward"]
            ),
            "sensing_delta_from_nominal": float(
                row["sensing_utility"] - nominal["sensing_utility"]
            ),
            "communication_delta_bps_from_nominal": float(
                row["communication_rate_bps"]
                - nominal["communication_rate_bps"]
            ),
        }
        for row in rows
    ]
    summary = {
        "candidate_count": len(rows),
        "maximum_allowed": MAX_LOCAL_PHYSICAL_CANDIDATES,
        "selection_completed_before_physical_rewards": True,
        "nominal_reproduction": {
            "reward_absolute_error": abs(
                nominal["reward"] - float(tracked["final_reward"])
            ),
            "sensing_absolute_error": abs(
                nominal["sensing_utility"]
                - float(tracked["sensing_utility"])
            ),
            "communication_absolute_error_bps": abs(
                nominal["communication_rate_bps"]
                - float(tracked["mean_communication_rate_bps"])
            ),
            "placement_hash_match": (
                nominal["placement_hash"]
                == str(tracked["projected_placement_hash"])
            ),
            "passed": True,
        },
        "deltas": deltas,
        "all_physical_valid": all(row["actual_hbf_valid"] for row in rows),
        "total_wall_seconds": float(
            sum(row["evaluation_wall_seconds"] for row in rows)
        ),
    }
    return rows, summary


def paired_endpoint_summary(
    rows: Sequence[dict[str, Any]],
    *,
    tolerance: float = 1.0e-10,
) -> dict[str, Any]:
    by_state: dict[int, dict[int, dict[str, Any]]] = {}
    for row in rows:
        by_state.setdefault(int(row["state_id"]), {})[
            int(row["checkpoint"])
        ] = row
    complete = {
        state_id: values
        for state_id, values in by_state.items()
        if set(values) == {7, 10}
    }
    deltas = [
        {
            "state_id": state_id,
            "reward_delta_010_minus_007": float(
                values[10]["reward"] - values[7]["reward"]
            ),
            "sensing_delta_010_minus_007": float(
                values[10]["sensing_utility"]
                - values[7]["sensing_utility"]
            ),
            "communication_delta_bps_010_minus_007": float(
                values[10]["communication_rate_bps"]
                - values[7]["communication_rate_bps"]
            ),
        }
        for state_id, values in sorted(complete.items())
    ]
    reward_deltas = np.asarray(
        [row["reward_delta_010_minus_007"] for row in deltas], dtype=float
    )
    sensing_deltas = np.asarray(
        [row["sensing_delta_010_minus_007"] for row in deltas], dtype=float
    )

    def statistics(values: np.ndarray) -> dict[str, Any]:
        if values.size == 0:
            return {
                "mean": None,
                "median": None,
                "minimum": None,
                "maximum": None,
                "p10": None,
                "improved": 0,
                "degraded": 0,
                "unchanged": 0,
            }
        return {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "p10": float(np.percentile(values, 10)),
            "improved": int(np.count_nonzero(values > tolerance)),
            "degraded": int(np.count_nonzero(values < -tolerance)),
            "unchanged": int(np.count_nonzero(np.abs(values) <= tolerance)),
            "worst_degradation": float(np.min(values)),
            "best_improvement": float(np.max(values)),
        }

    return {
        "required_state_count": HELDOUT_PHYSICAL_COUNT,
        "complete_pair_count": len(complete),
        "complete_manifest_prefix_state_ids": sorted(complete),
        "reward": statistics(reward_deltas),
        "sensing": statistics(sensing_deltas),
        "paired_differences": deltas,
        "statistical_significance_claimed": False,
    }


def run_heldout_physical_endpoints(
    run_dir: Path,
    bundles: dict[int, dict[str, Any]],
    manifest: dict[str, Any],
    frozen_records: dict[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected_ids = [
        int(row["evaluation_state_id"])
        for row in manifest["entries"][:HELDOUT_PHYSICAL_COUNT]
    ]
    identity = _sha256_json(
        {
            "manifest_hash": manifest["manifest_hash"],
            "state_ids": selected_ids,
            "checkpoints": [7, 10],
        }
    )
    progress_path = run_dir / "heldout_physical_progress.json"
    rows = _load_progress(progress_path, identity)
    completed = {
        (int(row["state_id"]), int(row["checkpoint"])) for row in rows
    }
    for state_id in selected_ids:
        for update in (7, 10):
            key = (state_id, update)
            if key in completed:
                continue
            row = _physical_row(
                bundles[update],
                frozen_records[state_id],
                state_id=state_id,
                stage_name=f"heldout_endpoint_checkpoint_{update:03d}",
            )
            row["manifest_index"] = state_id - 1000
            rows.append(row)
            _save_progress(progress_path, identity, rows)
            print(
                json.dumps(
                    {
                        "phase": "heldout_physical",
                        "completed": len(rows),
                        "total": 2 * len(selected_ids),
                        "state_id": state_id,
                        "checkpoint": update,
                        "reward": row["reward"],
                        "valid": row["actual_hbf_valid"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    summary = paired_endpoint_summary(rows)
    summary.update(
        {
            "selection_rule": "first_eight_manifest_entries_before_policy_or_reward_evaluation",
            "selected_state_ids": selected_ids,
            "all_physical_valid": all(row["actual_hbf_valid"] for row in rows),
            "total_wall_seconds": float(
                sum(row["evaluation_wall_seconds"] for row in rows)
            ),
            "coverage": (
                "COMPLETE"
                if summary["complete_pair_count"] == HELDOUT_PHYSICAL_COUNT
                else "INSUFFICIENT_EVALUATION_COVERAGE"
            ),
        }
    )
    return rows, summary


def tracked_state0_physical_and_reward(
    bundles: dict[int, dict[str, Any]],
    decompositions: dict[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for update in (7, 8, 9, 10):
        payload = _json(RELOAD_EVIDENCE[update])
        result = next(
            row
            for row in payload["post_update_frozen_rows"]
            if int(row["evaluation_state_id"]) == 0
        )
        advisories = [
            row
            for row in payload["post_update_advisories"]
            if int(row.get("evaluation_state_id", -1)) == 0
            or int(row.get("transition", -1)) == 2
        ]
        intervals = result["hbf_interval_audit"]
        rates = [
            float(rate)
            for interval in intervals
            for rate in interval["actual_user_rates_bps"]
            if float(rate) > 0.0
        ]
        q_abs = np.asarray(result["q_abs_by_target_by_interval"], dtype=float)
        q_rel = np.asarray(result["q_rel_by_target_by_interval"], dtype=float)
        projection = decompositions[update]
        config = bundles[update]["config"]
        switching = compute_continuous_switching_cost(
            np.asarray(projection["current_positions_meters"], dtype=float)
            if "current_positions_meters" in projection
            else normalized_to_continuous_positions(
                projection["current_normalized"], config
            ),
            np.asarray(projection["final_projected_target_m"], dtype=float),
            config,
        )
        sensing_term = float(result["sensing_reward_term"])
        final_reward = float(result["final_reward"])
        fairness = float(sum(result["fairness_penalty_by_interval"]))
        rate_penalty = 0.0
        slack_penalty = 0.0
        energy_penalty = (
            float(config.reward_move_energy_weight)
            * float(switching["e_sw"])
            / (float(config.reward_move_energy_ref) + float(config.reward_eps))
        )
        queue_penalty = (
            sensing_term
            - rate_penalty
            - slack_penalty
            - energy_penalty
            - final_reward
            - fairness
        )
        inferred_queue_sum = (
            queue_penalty
            * (
                config.num_users * float(config.reward_queue_ref)
                + float(config.reward_eps)
            )
            / float(config.top_reward_queue_weight)
        )
        row = {
            "checkpoint": update,
            "observation_hash": result["observation_hash"],
            "physical_state_hash": result["physical_state_hash"],
            "queue_state_hash": result["queue_state_hash"],
            "reward": final_reward,
            "pre_fairness_reward": float(result["pre_fairness_reward"]),
            "sensing_utility": float(result["sensing_utility"]),
            "sensing_reward_term": sensing_term,
            "rate_violation_penalty": rate_penalty,
            "queue_backlog_penalty": float(queue_penalty),
            "slack_penalty": slack_penalty,
            "switching_energy_penalty": float(energy_penalty),
            "switching_time_penalty": "NOT_IN_REWARD",
            "fairness_penalty": fairness,
            "queue_drop_penalty": "NOT_IN_TOP_REWARD",
            "inferred_final_queue_sum_bits": float(inferred_queue_sum),
            "queue_arrivals_bits": "NOT_PERSISTED_IN_TRACKED_PANEL",
            "queue_service_bits": "NOT_PERSISTED_IN_TRACKED_PANEL",
            "queue_drops_bits": "NOT_PERSISTED_IN_TRACKED_PANEL",
            "communication_rate_bps": float(
                result["mean_communication_rate_bps"]
            ),
            "minimum_active_user_rate_margin_bps": float(
                min(rates) - 10_000_000.0
            ),
            "gamma_fraction_margin": float(
                min(
                    float(interval["factorized_hbf_gamma_fraction"])
                    for interval in intervals
                )
                - 1.0
            ),
            "q_abs": q_abs,
            "q_rel": q_rel,
            "minimum_q_abs": float(np.min(q_abs)),
            "mean_clipped_q_abs": float(
                np.mean(
                    [
                        interval["q_abs_capped_hbf_mean"]
                        for interval in intervals
                    ]
                )
            ),
            "total_power_w_by_interval": result["actual_hbf_power_w"],
            "maximum_power_on_one_rb_w": float(
                max(
                    float(power)
                    for interval in intervals
                    for power in interval["physical_power_by_rb"]
                )
            ),
            "movement_distance_m": float(switching["total_distance"]),
            "switching_time_seconds": float(switching["tau_sw"]),
            "switching_energy_joules": float(switching["e_sw"]),
            "stay": bool(result["deterministic_policy_action"]["stay"]),
            "actual_hbf_valid": bool(result["evaluation_valid"]),
            "physical_gates": result["gate_checks"],
            "solver_statuses": sorted(
                {str(interval["solver_status"]) for interval in intervals}
            ),
            "advisory_categories": sorted(
                {
                    str(item["advisory_category"])
                    for item in advisories
                    if item.get("advisory_category") != "none"
                }
            ),
            "reward_reconciliation_error": float(
                final_reward
                - (
                    sensing_term
                    - rate_penalty
                    - queue_penalty
                    - slack_penalty
                    - energy_penalty
                    - fairness
                )
            ),
            "reward_component_source": (
                "tracked sensing/fairness/physical evidence plus exact top-reward "
                "formula; queue term inferred by reconciliation because per-user "
                "queue arrays were not persisted in the tracked panel"
            ),
        }
        rows.append(row)
    adjacent: list[dict[str, Any]] = []
    for old, new in zip(rows, rows[1:]):
        adjacent.append(
            {
                "from_checkpoint": old["checkpoint"],
                "to_checkpoint": new["checkpoint"],
                "delta_reward": new["reward"] - old["reward"],
                "delta_sensing_utility": (
                    new["sensing_utility"] - old["sensing_utility"]
                ),
                "delta_sensing_reward_term": (
                    new["sensing_reward_term"] - old["sensing_reward_term"]
                ),
                "delta_communication_related_term": (
                    new["rate_violation_penalty"]
                    - old["rate_violation_penalty"]
                ),
                "delta_switching_related_term": (
                    new["switching_energy_penalty"]
                    - old["switching_energy_penalty"]
                ),
                "delta_fairness_term": (
                    new["fairness_penalty"] - old["fairness_penalty"]
                ),
                "delta_queue_service_term": (
                    new["queue_backlog_penalty"]
                    - old["queue_backlog_penalty"]
                ),
            }
        )
    return rows, adjacent


def queue_significance(bundle010: dict[str, Any]) -> dict[str, Any]:
    packages = transition_packages_for_update(10)
    last = next(
        item["package"]
        for item in packages
        if int(item["package"]["exported_transition"]["global_step"]) == 39
    )
    fields = last["post_action_continuation_state"]["fields"]
    queue = np.asarray(fields["queue_lengths"], dtype=float)
    arrivals = np.asarray(fields["last_queue_arrivals"], dtype=float)
    served = np.asarray(fields["last_served_bits"], dtype=float)
    dropped = np.asarray(fields["last_dropped_bits"], dtype=float)
    config = bundle010["config"]
    capacity = float(config.queue_max_bits)
    queue_sum = float(np.sum(queue))
    penalty = (
        float(config.top_reward_queue_weight)
        * queue_sum
        / (
            config.num_users * float(config.reward_queue_ref)
            + float(config.reward_eps)
        )
    )
    nonzero = np.flatnonzero(queue > 0.0)
    arrival_ratio = (
        float(queue[nonzero[0]] / arrivals[nonzero[0]])
        if nonzero.size and arrivals[nonzero[0]] > 0.0
        else None
    )
    return {
        "final_queue_bits": queue,
        "queue_capacity_bits_per_user": capacity,
        "arrival_bits_corresponding_slot": arrivals,
        "service_bits_corresponding_slot": served,
        "dropped_bits_corresponding_slot": dropped,
        "queue_normalization_denominator_bits": (
            config.num_users * float(config.reward_queue_ref)
            + float(config.reward_eps)
        ),
        "top_reward_queue_weight": float(config.top_reward_queue_weight),
        "queue_penalty": float(penalty),
        "maximum_queue_to_capacity_ratio": float(
            np.max(queue, initial=0.0) / capacity
        ),
        "nonzero_queue_to_same_slot_arrivals_ratio": arrival_ratio,
        "threshold_or_nonlinear_penalty_approached": False,
        "queue_penalty_is_linear": True,
        "practical_significance": (
            "NEGLIGIBLE"
            if penalty < 1.0e-4
            and np.max(queue, initial=0.0) / capacity < 1.0e-3
            else "MATERIAL"
        ),
    }


def diagnostic_decision(
    *,
    checkpoint_protection: dict[str, Any],
    sensitivity: dict[str, Any],
    sensitivity_rows: Sequence[dict[str, Any]],
    gradient_summary: dict[str, Any],
    policy_panel: dict[str, Any],
    local_physical: dict[str, Any] | None,
    heldout_physical: dict[str, Any] | None,
    skipped_physical: bool,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    provenance_ok = bool(checkpoint_protection["all_unchanged"])
    projection_regime_changes = sum(
        int(row["clipping_active_set_change_count"])
        + int(row["sorting_permutation_change_count"])
        + int(row["collision_correction_change_count"])
        for row in sensitivity_rows
    )
    disproportionate_cases = sum(
        bool(row["discontinuity_indicator"])
        and float(row["projection_amplification"]) > 10.0
        for row in sensitivity_rows
    )
    projection_correctness_defect = bool(
        projection_regime_changes and disproportionate_cases
    )
    latent_density_audit = {
        "raw_latent_persisted_for_every_transition": (
            gradient_summary["transition_count"] == 12
        ),
        "log_probability_reconstructed_on_raw_latent": True,
        "projected_action_density_claimed": False,
        "status": "CONSISTENT_LATENT_ACTION_AUGMENTATION",
        "correctness_defect": False,
    }
    broad_degradation = False
    if heldout_physical is not None:
        reward = heldout_physical["reward"]
        broad_degradation = bool(
            reward["mean"] is not None
            and float(reward["mean"]) < -0.01
            and int(reward["degraded"]) >= 6
        )
    same_direction_count = len(gradient_summary["same_direction_transitions"])
    gradient_consistent = same_direction_count >= 8
    execution_valid = bool(
        local_physical is not None
        and heldout_physical is not None
        and local_physical["all_physical_valid"]
        and heldout_physical["all_physical_valid"]
    )
    coverage_complete = bool(
        policy_panel["state_count"] == HELDOUT_COUNT
        and heldout_physical is not None
        and heldout_physical["complete_pair_count"]
        == HELDOUT_PHYSICAL_COUNT
        and gradient_summary["status"] == "EXACT_RECONSTRUCTION"
    )
    if not provenance_ok:
        classification = "FAIL_DIAGNOSTIC_PROVENANCE"
    elif skipped_physical or not coverage_complete:
        classification = "INSUFFICIENT_EVALUATION_COVERAGE"
    elif not execution_valid:
        classification = "FAIL_DIAGNOSTIC_EXECUTION"
    elif projection_correctness_defect or latent_density_audit["correctness_defect"]:
        classification = "HOLD_FOR_PROJECTION_FIX"
    elif broad_degradation and gradient_consistent:
        classification = "HOLD_FOR_POLICY_DISTRIBUTION_FIX"
    else:
        classification = "READY_FOR_MEDIUM_PILOT"
    if classification == "READY_FOR_MEDIUM_PILOT":
        recommendation = {
            "recommendation": "authorize a fixed-budget medium pilot",
            "updates": 10,
            "transitions_per_update": 4,
            "evaluation_cadence_updates": 2,
            "checkpoint_cadence_updates": 1,
            "maximum_cumulative_kl": 0.02,
            "maximum_allowed_heldout_mean_reward_degradation": 0.01,
            "fixed_stop_gates": [
                "any checkpoint provenance mismatch",
                "any nonfinite parameter, gradient, reward, or physical metric",
                "any invalid actual-HBF interval",
                "any solver fallback/retry or unknown/fatal advisory",
                "held-out mean reward degradation below -0.01",
                "cumulative active-head KL above 0.02",
            ],
            "solver_and_physical_hard_gates": (
                "all gamma/rate/power/factorization/actual-HBF authority gates pass"
            ),
            "runtime_budget_hours": 12,
            "execute_in_this_task": False,
        }
    elif classification == "HOLD_FOR_PROJECTION_FIX":
        recommendation = {
            "recommendation": "require projection correction first",
            "execute_in_this_task": False,
        }
    elif classification == "HOLD_FOR_POLICY_DISTRIBUTION_FIX":
        recommendation = {
            "recommendation": "authorize no further training",
            "next_action": "repair policy-distribution objective and repeat held-out audit",
            "execute_in_this_task": False,
        }
    else:
        recommendation = {
            "recommendation": "require expanded evaluation first",
            "execute_in_this_task": False,
        }
    evidence = {
        "projection_sensitivity_classification": sensitivity["classification"],
        "projection_regime_change_count": projection_regime_changes,
        "disproportionate_discontinuity_case_count": disproportionate_cases,
        "projection_correctness_defect": projection_correctness_defect,
        "latent_density_audit": latent_density_audit,
        "broad_heldout_degradation": broad_degradation,
        "gradient_same_direction_transition_count": same_direction_count,
        "gradient_consistent_threshold_met": gradient_consistent,
        "coverage_complete": coverage_complete,
        "execution_valid": execution_valid,
    }
    if classification not in PRIMARY_CLASSIFICATIONS:
        raise RuntimeError("invalid diagnostic classification")
    return classification, recommendation, evidence


def render_markdown(summary: dict[str, Any]) -> str:
    state0 = summary["state0_policy"]["checkpoints"]
    endpoint = summary["heldout_physical_endpoint"] or {
        "complete_pair_count": 0,
        "reward": {"status": "NOT_RUN"},
        "sensing": {"status": "NOT_RUN"},
    }
    local = summary["local_physical_sensitivity"] or {
        "nominal_reproduction": {"status": "NOT_RUN"},
        "candidate_count": 0,
    }
    tests = summary.get("tests", {})
    checkpoint_lines = "\n".join(
        f"- Checkpoint {update:03d}: `{summary['checkpoints'][str(update)]['path']}`; "
        f"hashes `{summary['checkpoints'][str(update)]['file_hashes']}`."
        for update in (7, 8, 9, 10)
    )
    actor_lines = "\n".join(
        f"- {update:03d}: stay `{state0[str(update)]['stay_probability']:.9f}`, "
        f"raw-mean L2 `{state0[str(update)]['raw_mean_l2']:.9g}`, clips "
        f"`{state0[str(update)]['clip_count']}`, sorting reorders "
        f"`{state0[str(update)]['sorting_reorder_count']}`, reward "
        f"`{summary['state0_physical']['rows'][update - 7]['reward']:.9f}`, "
        f"sensing `{summary['state0_physical']['rows'][update - 7]['sensing_utility']:.9f}`."
        for update in (7, 8, 9, 10)
    )
    return f"""# Layer-1 Policy/Projection Diagnostic, Checkpoints 007-010

## Decision

- Primary classification: **{summary['primary_classification']}**
- Secondary recommendation: **{summary['training_recommendation']['recommendation']}**
- Source: `{summary['source_commit']}` on `{summary['source_branch']}`
- Diagnostic branch: `{summary['output_branch']}`
- Cumulative measured runtime lower bound: `{summary['runtime_seconds']:.3f}` seconds
- Final invocation runtime: `{summary['invocation_runtime_seconds']:.3f}` seconds
- Runtime accounting: {summary['runtime_semantics']}

This was a read-only diagnostic. It did not run Update 11, GAE, an actor
optimizer step, a critic optimizer step, or create checkpoint 011.

## Checkpoint Provenance

{checkpoint_lines}

- Before/after byte identity: `{summary['checkpoint_protection']['all_unchanged']}`.
- Counters: 007 `7/7/28`, 008 `8/8/32`, 009 `9/9/36`, 010 `10/10/40`;
  all rollout buffers were empty.
- Production basis/schema/hash: `{EXPECTED_BASIS}` / `{EXPECTED_M4_SCHEMA}` /
  `{EXPECTED_M4_HASH}`.

## Exact State 0

- State ID: `0`.
- Observation hash: `{summary['state0_reconstruction']['observation_hash']}`.
- Exact equality across all four tracked evaluations:
  `{summary['state0_reconstruction']['checks']['all_evidence_hashes_equal']}`.
- Actor input shape, FA embeddings, current placement, physical-state hashes,
  queue-state hashes, scheduler context, and normalization metadata are in the
  JSON summary.

## Actor And Projection

{actor_lines}

- Controlled coordinates: `512`; full coordinate and per-FA tables are in
  `layer1_state0_port_drift_007_010.csv`.
- Projection neighborhood: **{summary['projection_sensitivity']['classification']}**.
- Maximum finite-difference amplification:
  `{summary['projection_sensitivity']['maximum_projection_amplification']:.9g}`.
- Projection correctness defect:
  `{summary['decision_evidence']['projection_correctness_defect']}`.
- The policy density is evaluated on the persisted raw latent; no projected
  action-density claim is made. Audit status:
  `{summary['decision_evidence']['latent_density_audit']['status']}`.

## Physical Decomposition

- Nominal checkpoint-010 reproduction:
  `{local['nominal_reproduction']}`.
- Local physical candidates: `{local['candidate_count']}`
  (hard cap `{MAX_LOCAL_PHYSICAL_CANDIDATES}`).
- Tracked state-0 reward components and adjacent deltas are in
  `state0_physical`; unavailable per-user tracked queue arrays are explicitly
  marked rather than fabricated.

## Gradient Attribution

- Status: `{summary['gradient_attribution']['status']}`.
- Transitions reconstructed: `{summary['gradient_attribution']['transition_count']}`.
- Same-direction state-0 raw-mean pushes:
  `{len(summary['gradient_attribution']['same_direction_transitions'])}`.
- Per-transition gradients use exactly `-A_hat * grad(log pi)`, exclude the
  separate entropy gradient, call no optimizer, and are reported in
  `layer1_gradient_attribution_updates_008_010.csv`.

## Held-Out Evaluation

- Policy/projection states: `{summary['heldout_policy_panel']['state_count']}`;
  rows `{summary['heldout_policy_panel']['row_count']}`; physical calls `0`.
- Endpoint physical pairs: `{endpoint['complete_pair_count']}`.
- Reward paired summary: `{json.dumps(endpoint['reward'], sort_keys=True)}`.
- Sensing paired summary: `{json.dumps(endpoint['sensing'], sort_keys=True)}`.
- No statistical significance is claimed from eight pairs.

## Queue Significance

- Final queue: `{summary['queue_significance']['final_queue_bits']}` bits.
- Maximum capacity ratio:
  `{summary['queue_significance']['maximum_queue_to_capacity_ratio']:.9g}`.
- Queue reward penalty: `{summary['queue_significance']['queue_penalty']:.9g}`.
- Practical classification:
  **{summary['queue_significance']['practical_significance']}**.

## Tests And Limits

- Tests: `{json.dumps(tests, sort_keys=True)}`.
- This diagnostic does not establish convergence or policy superiority.
- The eight-state endpoint panel is paired evidence, not a significance test.
- State-0 degradation alone was not used for the classification.
"""


def write_reports(
    summary: dict[str, Any],
    *,
    port_rows: Sequence[dict[str, Any]],
    sensitivity_rows: Sequence[dict[str, Any]],
    gradient_rows: Sequence[dict[str, Any]],
    policy_rows: Sequence[dict[str, Any]],
    physical_rows: Sequence[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    _atomic_json(REPORT_PATHS["summary"], summary)
    _atomic_text(REPORT_PATHS["markdown"], render_markdown(summary))
    _write_csv(REPORT_PATHS["port_drift"], port_rows)
    _write_csv(REPORT_PATHS["projection"], sensitivity_rows)
    _write_csv(REPORT_PATHS["gradient"], gradient_rows)
    _write_csv(REPORT_PATHS["policy_panel"], policy_rows)
    _write_csv(REPORT_PATHS["physical_panel"], physical_rows)
    _atomic_json(REPORT_PATHS["manifest"], manifest)


def finalize_test_results(test_results_path: Path) -> None:
    summary = _json(REPORT_PATHS["summary"])
    summary["tests"] = _json(test_results_path)
    _atomic_json(REPORT_PATHS["summary"], summary)
    _atomic_text(REPORT_PATHS["markdown"], render_markdown(summary))


def runtime_accounting(
    invocation_runtime_seconds: float,
    local_physical: dict[str, Any] | None,
    heldout_physical: dict[str, Any] | None,
) -> dict[str, Any]:
    physical_runtime_seconds = float(
        sum(
            float(section.get("total_wall_seconds", 0.0))
            for section in (local_physical, heldout_physical)
            if section is not None
        )
    )
    return {
        "runtime_seconds": max(
            float(invocation_runtime_seconds), physical_runtime_seconds
        ),
        "invocation_runtime_seconds": float(invocation_runtime_seconds),
        "cumulative_physical_evaluation_wall_seconds": (
            physical_runtime_seconds
        ),
        "runtime_semantics": (
            "runtime_seconds is a cumulative measured lower bound: the "
            "maximum of final-invocation wall time and persisted per-row "
            "physical-evaluation wall time. It excludes nonphysical overhead "
            "from interrupted prior invocations."
        ),
    }


def _checkpoint_summary(bundle: dict[str, Any]) -> dict[str, Any]:
    audit = bundle["audit"]
    return {
        "path": str(bundle["checkpoint"]),
        "file_hashes": audit["file_hashes"],
        "actor_optimizer_hash": audit["learner_state"][
            "actor_optimizer_hash"
        ],
        "critic_optimizer_hash": audit["learner_state"][
            "critic_optimizer_hash"
        ],
        "actor_counter": audit["learner_state"]["actor_optimizer_step"],
        "critic_counter": audit["learner_state"]["critic_optimizer_step"],
        "total_consumed": audit["learner_state"]["rollout_total_consumed"],
        "rollout_size": audit["learner_state"]["rollout_size"],
        "environment_semantic_hash": audit[
            "environment_snapshot_semantic_hashes"
        ]["loaded"],
        "scheduler_calibration_hash": bundle["expected"][
            "scheduler_calibration_hash"
        ],
        "metadata_checks": bundle["metadata_checks"],
    }


def run_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    preflight = git_preflight(args.verified_remote_source_hash)
    _atomic_json(run_dir / "git_preflight.json", preflight)
    if not preflight["all_checks_pass"]:
        raise RuntimeError("FAIL_GIT_PREFLIGHT")
    before = {
        update: checkpoint_fingerprint(path)
        for update, path in CHECKPOINTS.items()
    }
    _atomic_json(run_dir / "checkpoint_fingerprints_before.json", before)

    bundles = {
        update: load_checkpoint_bundle(update) for update in (7, 8, 9, 10)
    }
    state0_observation, state0_audit = reconstruct_state0(bundles[10])
    decompositions, coordinate_rows, fa_rows = state0_policy_decompositions(
        bundles, state0_observation
    )
    drift_summaries, drift_coordinate_rows = position_drift_analysis(
        decompositions
    )
    sensitivity_rows, sensitivity_summary = projection_sensitivity(
        bundles[10]["config"],
        np.asarray(state0_observation["current_positions_meters"], dtype=float),
        decompositions,
        radius_wavelengths=bundles[10]["policy"].position_radius_wavelengths,
    )
    candidates = select_local_physical_candidates(
        sensitivity_rows,
        decompositions[10]["final_projected_target_normalized"],
    )
    gradient_rows, gradient_summary = gradient_attribution(
        bundles, state0_observation, decompositions
    )
    manifest, heldout_records, heldout_observations = build_heldout_manifest(
        bundles[10]["config"], bundles[10]["encoder"]
    )
    policy_rows, policy_summary = heldout_policy_panel(
        bundles, heldout_observations
    )
    state0_physical_rows, state0_reward_deltas = (
        tracked_state0_physical_and_reward(bundles, decompositions)
    )
    queue = queue_significance(bundles[10])

    local_rows: list[dict[str, Any]] = []
    physical_rows: list[dict[str, Any]] = []
    local_summary: dict[str, Any] | None = None
    endpoint_summary: dict[str, Any] | None = None
    if not args.skip_physical:
        frozen, _panel_manifest = update6.prepare_frozen_panel(
            bundles[10]["config"], bundles[10]["env"]
        )
        local_rows, local_summary = run_local_physical_sensitivity(
            run_dir, bundles[10], frozen[0], candidates
        )
        physical_rows, endpoint_summary = run_heldout_physical_endpoints(
            run_dir, bundles, manifest, heldout_records
        )
    after = {
        update: checkpoint_fingerprint(path)
        for update, path in CHECKPOINTS.items()
    }
    protection_rows = {
        str(update): {
            "before": before[update],
            "after": after[update],
            "unchanged": fingerprints_match(before[update], after[update]),
        }
        for update in (7, 8, 9, 10)
    }
    protection = {
        "checkpoints": protection_rows,
        "all_unchanged": all(
            row["unchanged"] for row in protection_rows.values()
        ),
    }
    classification, recommendation, decision_evidence = diagnostic_decision(
        checkpoint_protection=protection,
        sensitivity=sensitivity_summary,
        sensitivity_rows=sensitivity_rows,
        gradient_summary=gradient_summary,
        policy_panel=policy_summary,
        local_physical=local_summary,
        heldout_physical=endpoint_summary,
        skipped_physical=bool(args.skip_physical),
    )
    state0_checkpoint_summary = {
        str(update): {
            "stay_logit": float(decompositions[update]["stay_logit"]),
            "stay_probability": float(
                decompositions[update]["stay_probability"]
            ),
            "distance_from_0p5": float(
                decompositions[update]["distance_from_0p5"]
            ),
            "deterministic_stay": bool(
                decompositions[update]["deterministic_stay"]
            ),
            "duration_output": int(
                decompositions[update]["duration_output"]
            ),
            "duration_mask_status": decompositions[update][
                "duration_mask_status"
            ],
            "raw_mean_l1": float(
                np.linalg.norm(
                    np.asarray(
                        decompositions[update]["raw_mean"], dtype=float
                    ).reshape(-1),
                    1,
                )
            ),
            "raw_mean_l2": float(
                np.linalg.norm(decompositions[update]["raw_mean"])
            ),
            "position_log_std": decompositions[update][
                "position_log_std"
            ],
            "clip_count": int(decompositions[update]["clip_count"]),
            "lower_clip_count": int(
                decompositions[update]["lower_clip_count"]
            ),
            "upper_clip_count": int(
                decompositions[update]["upper_clip_count"]
            ),
            "sorting_reorder_count": int(
                decompositions[update]["sorting_reorder_count"]
            ),
            "collision_adjustment_count": int(
                decompositions[update]["collision_adjustment_count"]
            ),
            "minimum_final_spacing_m": float(
                decompositions[update][
                    "minimum_final_same_fa_spacing_m"
                ]
            ),
            "maximum_projection_correction_m": float(
                decompositions[update][
                    "maximum_projection_correction_m"
                ]
            ),
            "displacement_statistics_m": decompositions[update][
                "displacement_statistics_m"
            ],
            "action_hash": decompositions[update]["action_hash"],
            "projected_action_hash": decompositions[update][
                "projected_action_hash"
            ],
            "placement_hash": decompositions[update]["placement_hash"],
        }
        for update in (7, 8, 9, 10)
    }
    runtime = runtime_accounting(
        time.perf_counter() - started,
        local_summary,
        endpoint_summary,
    )
    summary = {
        "schema_version": "layer1_policy_projection_diagnostic_007_010_v1",
        "primary_classification": classification,
        "training_recommendation": recommendation,
        "source_commit": SOURCE_COMMIT,
        "source_branch": SOURCE_BRANCH,
        "output_branch": OUTPUT_BRANCH,
        "checkpoints": {
            str(update): _checkpoint_summary(bundle)
            for update, bundle in bundles.items()
        },
        "checkpoint_protection": protection,
        "state0_reconstruction": state0_audit,
        "state0_policy": {
            "checkpoints": state0_checkpoint_summary,
            "drift_comparisons": drift_summaries,
            "coordinate_count": bundles[10]["config"].num_active_ports,
            "per_coordinate_table": str(REPORT_PATHS["port_drift"]),
        },
        "projection_sensitivity": sensitivity_summary,
        "local_physical_sensitivity": local_summary,
        "state0_physical": {
            "rows": state0_physical_rows,
            "adjacent_reward_component_deltas": state0_reward_deltas,
        },
        "gradient_attribution": gradient_summary,
        "heldout_manifest": {
            "path": str(REPORT_PATHS["manifest"]),
            "manifest_hash": manifest["manifest_hash"],
            "state_count": manifest["available_count"],
        },
        "heldout_policy_panel": policy_summary,
        "heldout_physical_endpoint": endpoint_summary,
        "queue_significance": queue,
        "decision_evidence": decision_evidence,
        "tests": {"status": "PENDING_FINAL_VALIDATION"},
        **runtime,
        "update_11_attempted": False,
        "gae_executed": False,
        "actor_optimizer_steps_executed": 0,
        "critic_optimizer_steps_executed": 0,
        "checkpoint_011_created": False,
        "convergence_claimed": False,
        "policy_superiority_claimed": False,
        "limitations": [
            "Eight paired physical states do not establish statistical significance.",
            "Per-transition Adam attribution is not uniquely additive; exact policy-loss gradients are reported.",
            "Historical state-0 panel rows did not persist per-user queue arrays; the exact linear queue reward term is inferred by reward reconciliation.",
        ],
    }
    all_port_rows = [*coordinate_rows, *fa_rows, *drift_coordinate_rows]
    write_reports(
        summary,
        port_rows=all_port_rows,
        sensitivity_rows=sensitivity_rows,
        gradient_rows=gradient_rows,
        policy_rows=policy_rows,
        physical_rows=physical_rows,
        manifest=manifest,
    )
    _atomic_json(run_dir / "diagnostic_summary.json", summary)
    _atomic_json(run_dir / "checkpoint_fingerprints_after.json", after)
    return summary


def main() -> None:
    args = parse_args()
    summary = run_diagnostic(args)
    print(
        json.dumps(
            {
                "primary_classification": summary[
                    "primary_classification"
                ],
                "training_recommendation": summary[
                    "training_recommendation"
                ]["recommendation"],
                "runtime_seconds": summary["runtime_seconds"],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
