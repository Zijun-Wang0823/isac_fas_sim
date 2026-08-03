from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time
from typing import Any

import numpy as np

from core.types import ContinuousPlacementTopAction
from diagnostics.layer1_five_update_smoke import transition_provenance
from diagnostics.stage2_v11_migration import MIGRATION_DIR, _load_target
from solvers.hbf_communication_preservation import (
    resolve_hbf_algorithm_config,
    scaled_identity_v12_hbf_config,
)
from solvers.stage2_scaled_identity import Stage2ProductionRecorder
from train.stage1_common import heuristic_layer2_checksum
from train.train_continuous_layer1 import result_row


ROOT = Path(__file__).resolve().parents[1]
FAILED_PACKAGE = (
    ROOT
    / "runs/layer1_continuous_16rf/20260801_v11_actual_hbf_authority"
    / "update_012/failed_transitions/failure_000/full_replay_package.pkl"
)
EXPECTED_PACKAGE_HASH = (
    "e4049e059881a87ec0a6eebeec9f07b58fe092be724b39117ad269dae5e4d371"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def activate_v12(env: Any) -> None:
    mode = scaled_identity_v12_hbf_config()
    resolved, metadata = resolve_hbf_algorithm_config(
        mode,
        use_hbf=env.use_hbf,
        layer2_gap_input_mode=env.config.layer2_gap_input_mode,
        system_config=env.config,
        realized_gap_schema_version=env.realized_gap_schema_version,
    )
    env.hbf_preservation_config = resolved
    env.hbf_algorithm_metadata = metadata
    env.hbf_algorithm_hash = metadata["effective_hbf_algorithm_hash"]
    env.hbf_mode_source = metadata["hbf_mode_source"]
    env.canonical_hbf_algorithm_mode = metadata["canonical_hbf_algorithm_mode"]


def _canonical_forensic(record: dict[str, Any]) -> dict[str, Any]:
    matrix = record["unscaled_A"].tocsr()
    rhs = np.asarray(record["unscaled_b"], dtype=float)
    objective = np.asarray(record["unscaled_c"], dtype=float)
    row_norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    column_norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel())
    dims = record["cone_dims"]
    return {
        "shape": list(matrix.shape),
        "nnz": int(matrix.nnz),
        "cone_sizes": {
            "zero": int(dims.zero),
            "nonnegative": int(dims.nonneg),
            "soc": [int(value) for value in dims.soc],
            "psd": [int(value) for value in dims.psd],
            "exponential": int(dims.exp),
            "power3d": [float(value) for value in dims.p3d],
        },
        "A_coefficient_minimum": float(np.min(matrix.data, initial=0.0)),
        "A_coefficient_maximum": float(np.max(matrix.data, initial=0.0)),
        "b_minimum": float(np.min(rhs, initial=0.0)),
        "b_maximum": float(np.max(rhs, initial=0.0)),
        "c_minimum": float(np.min(objective, initial=0.0)),
        "c_maximum": float(np.max(objective, initial=0.0)),
        "row_norm_minimum": float(np.min(row_norm, initial=0.0)),
        "row_norm_maximum": float(np.max(row_norm, initial=0.0)),
        "column_norm_minimum": float(np.min(column_norm, initial=0.0)),
        "column_norm_maximum": float(np.max(column_norm, initial=0.0)),
        "condition_estimate": "not_computed_for_large_sparse_conic_matrix",
        "column_scale_minimum": float(np.min(record["column_scale"])),
        "column_scale_maximum": float(np.max(record["column_scale"])),
        "row_scale_minimum": float(np.min(record["row_scale"])),
        "row_scale_maximum": float(np.max(record["row_scale"])),
        "hashes": dict(record.get("solve_audit", {})),
    }


def run_exact_replay(output: Path) -> dict[str, Any]:
    package_hash = file_sha256(FAILED_PACKAGE)
    if package_hash != EXPECTED_PACKAGE_HASH:
        raise RuntimeError("failed replay package hash mismatch")
    with FAILED_PACKAGE.open("rb") as handle:
        package = pickle.load(handle)

    (
        config,
        _encoder,
        _contract,
        _paths,
        _policy,
        _critic,
        env,
        _policy_rng,
        _rollout,
        _metadata,
        _state,
    ) = _load_target(MIGRATION_DIR)
    env.restore_full_snapshot(package["pre_action_environment_snapshot"])
    activate_v12(env)
    action = ContinuousPlacementTopAction(
        stay=bool(package["sampled_stay"]),
        target_positions_normalized=np.asarray(package["position_action"], dtype=float),
        duration=int(package["sampled_duration"]),
    )
    action.validate(config)
    started = time.perf_counter()
    with Stage2ProductionRecorder() as recorder:
        result = env.step_top(action)
    wall_seconds = time.perf_counter() - started
    exported = result_row(
        env,
        result,
        int(package["episode_index"]),
        int(package["episode_step"]),
        int(package["global_step"]),
        action,
        heuristic_layer2_checksum(env.scheduler, env.config),
    )
    intervals = list(exported["hbf_interval_audit"])
    checks = {
        "package_hash_exact": package_hash == EXPECTED_PACKAGE_HASH,
        "two_intervals_recollected": len(intervals) == 2,
        "physical_hash_exact": bool(intervals)
        and intervals[-1].get("physical_state_hash")
        == "4fbcd0d109b7946aa40235bf6f90edd1ed298feae8ab8ef3f3f0815871476c20",
        "channel_hash_exact": bool(intervals)
        and intervals[-1].get("channel_hash")
        == "09ec024d5eec91ec5f64580dd963f7ffb074464da517f80bc2c9160b7e4d2d22",
        "schedule_hash_exact": bool(intervals)
        and intervals[-1].get("schedule_hash")
        == "c6ae10a78722422a402fbdb9b6135e3d7dba0c7f49b6f975955fb7c5919d4187",
        "one_d2_each_interval": bool(intervals)
        and all(row.get("stage2_primary_solver_invocation_count") == 1 for row in intervals),
        "approved_d1_once_on_failed_interval": len(intervals) == 2
        and intervals[0].get("stage2_fallback_solver_invocation_count") == 0
        and intervals[1].get("stage2_fallback_solver_invocation_count") == 1,
        "d1_is_only_fallback_source": len(intervals) == 2
        and intervals[1].get("stage2_candidate_source") == "D1",
        "approved_reason_exact": len(intervals) == 2
        and intervals[1].get("stage2_fallback_reason")
        == "APPROVED_PRE_CANDIDATE_SVD_PANIC",
        "problem_hash_immutable": len(intervals) == 2
        and intervals[1].get("stage2_physical_problem_hash_before_d2")
        == intervals[1].get("stage2_physical_problem_hash_before_d1"),
        "zero_scs": bool(intervals)
        and all(row.get("stage2_total_scs_invocation_count") == 0 for row in intervals),
        "actual_hbf_valid": bool(intervals)
        and all(
            row.get("factorization_valid") is True
            and row.get("physical_power_budget_valid") is True
            and np.isclose(float(row.get("factorized_hbf_gamma_fraction", np.nan)), 1.0)
            and np.isclose(float(row.get("active_user_rate_target_fraction", np.nan)), 1.0)
            and row.get("actual_hbf_sensing_quality_valid") is True
            and row.get("actual_hbf_authoritative_acceptance_valid") is True
            for row in intervals
        ),
        "reward_finite": np.isfinite(float(exported["reward"])),
        "dropped_bits_zero": bool(
            np.all(np.asarray(env.last_dropped_bits, dtype=float) == 0.0)
        ),
        "queue_finite": bool(
            np.all(np.isfinite(np.asarray(env.queue_lengths, dtype=float)))
        ),
    }
    payload = {
        "schema_version": "stage2_v12_exact_failed_chain_replay_v1",
        "source_checkpoint": str(MIGRATION_DIR.resolve()),
        "failed_package": str(FAILED_PACKAGE.resolve()),
        "failed_package_sha256": package_hash,
        "runtime": env._hbf_runtime_metadata(),
        "provenance": transition_provenance(config, env),
        "reward": float(exported["reward"]),
        "intervals": intervals,
        "canonical_forensics": [
            _canonical_forensic(record) for record in recorder.records
        ],
        "wall_seconds": wall_seconds,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = run_exact_replay(args.output.resolve())
    print(
        json.dumps(
            {
                "all_checks_pass": payload["all_checks_pass"],
                "reward": payload["reward"],
                "wall_seconds": payload["wall_seconds"],
            }
        )
    )
    if not payload["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
