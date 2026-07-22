from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager, redirect_stderr
import hashlib
import json
from pathlib import Path
import pickle
import time
from typing import Any, Iterator

import numpy as np

from core.types import ContinuousPlacementTopAction
from envs.protocol_env import _stable_array_hash
from diagnostics.broader_no_update_placement_audit import (
    CONFIG_PATH,
    M4_MODE,
    matched_predecision_hash,
    placement_catalog,
    scientific_preflight,
)
from train.continuous_stage1_common import (
    load_continuous_stage1_config,
    make_scenario9_offset_env,
)
from train.train_continuous_layer1 import (
    canonical_reward_breakdown,
    hbf_interval_audit_rows,
)


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exact failed M4 interval replay")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--interval-identity", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--snapshot-from", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    replay_interval(
        args.run_dir.resolve(),
        str(args.interval_identity),
        args.output_dir.resolve(),
        snapshot_from=(
            None if args.snapshot_from is None else args.snapshot_from.resolve()
        ),
    )


def replay_interval(
    run_dir: Path,
    requested_identity: str,
    output_dir: Path,
    *,
    snapshot_from: Path | None = None,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite replay output: {output_dir}")
    output_dir.mkdir(parents=True)
    started = time.perf_counter()
    source_record, source_interval = find_source_interval(
        run_dir / "progress_top_actions.jsonl", requested_identity
    )
    source_top = source_record["top_action"]
    offset = int(source_top["offset"])
    placement = str(source_top["placement_name"])
    target_fast_index = int(source_interval["fast_interval_index"])
    config = load_continuous_stage1_config(CONFIG_PATH, seed=20202)
    preflight = scientific_preflight(config)
    catalog, placement_definitions = placement_catalog(config)
    stay = ContinuousPlacementTopAction(
        stay=True,
        target_positions_normalized=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=float
        ),
        duration=2,
    )
    env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=M4_MODE,
        trajectory_warmup_duration=2,
        initial_placement_mode="full_aperture_uniform",
        stale_warmup_steps=0,
    )
    if snapshot_from is None:
        for _ in range(offset):
            env.step_top(stay)
        snapshot = env.get_full_snapshot()
        snapshot_source = "deterministic_seed_20202_trajectory_reconstruction"
        reconstructed_matched_hash = historical_matched_predecision_hash(snapshot)
    else:
        snapshot = pickle.loads(snapshot_from.read_bytes())
        env.restore_full_snapshot(snapshot)
        snapshot_source = str(snapshot_from)
        source_manifest_path = snapshot_from.parent / "replay_manifest.json"
        if not source_manifest_path.exists():
            raise RuntimeError(
                "reused snapshot requires its successful replay manifest"
            )
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_manifest.get("saved_predecision_snapshot_sha256") != file_sha256(
            snapshot_from
        ):
            raise RuntimeError("reused snapshot SHA-256 differs from its manifest")
        reconstructed_matched_hash = str(
            source_manifest["reconstructed_matched_predecision_state_hash"]
        )
    expected_matched_hash = str(source_top["matched_predecision_state_hash"])
    matched_hash_equal = reconstructed_matched_hash == expected_matched_hash
    if offset == 0 and not matched_hash_equal:
        raise RuntimeError(
            "reconstructed predecision snapshot does not match the historical audit"
        )
    saved_snapshot_path = output_dir / "predecision_snapshot.pkl"
    saved_snapshot_path.write_bytes(
        pickle.dumps(snapshot, protocol=5)
    )

    env.restore_full_snapshot(snapshot)
    env.current_positions_meters = catalog[placement].copy()
    env.continuous_initialization_metadata = {
        "mode": "exact_failed_interval_replay",
        "source_placement_mode": placement,
        "trajectory_offset_warmup_steps": offset,
        "warmup_duration_fast_intervals": 2,
        "scenario_seed": 20202,
    }
    pre_hbf_assertion: dict[str, Any] = {}

    def assert_before_hbf(context: dict[str, Any]) -> None:
        fast_index = int(context["fast_interval_index"])
        if fast_index != target_fast_index:
            return
        payload = interval_identity_payload(
            placement_mode=placement,
            trajectory_offset=offset,
            episode_index=int(source_interval["episode_index"]),
            slow_step_index=int(source_interval["slow_step_index"]),
            global_step=int(source_interval["global_step"]),
            fast_interval_index=fast_index,
            physical_state_hash=str(context["physical_state_hash"]),
        )
        reconstructed_identity = interval_identity(payload)
        pre_hbf_assertion.update(
            {
                "payload": payload,
                "reconstructed_interval_identity": reconstructed_identity,
                "reconstructed_placement_hash": str(context["placement_hash"]),
                "reconstructed_channel_hash": _stable_array_hash(
                    context["channel"].h, context["channel"].a
                ),
                "reconstructed_schedule_hash": _stable_array_hash(
                    context["schedule"].M_c.astype(np.int8),
                    context["schedule"].M_s.astype(np.int8),
                ),
                "asserted_before_hbf_solve": True,
            }
        )
        if payload["physical_state_hash"] != source_interval["physical_state_hash"]:
            raise RuntimeError("replay physical state differs before HBF solve")
        if reconstructed_identity != requested_identity:
            raise RuntimeError("replay interval identity differs before HBF solve")
        for key, expected_key in (
            ("reconstructed_placement_hash", "placement_hash"),
            ("reconstructed_channel_hash", "channel_hash"),
            ("reconstructed_schedule_hash", "schedule_hash"),
        ):
            if pre_hbf_assertion[key] != source_interval[expected_key]:
                raise RuntimeError(
                    f"replay {expected_key} differs before HBF solve"
                )

    env._diagnostic_pre_hbf_hook = assert_before_hbf
    stderr_path = output_dir / "solver_stderr.txt"
    with capture_process_stderr(stderr_path):
        result = env.step_top(stay)
    if not pre_hbf_assertion.get("asserted_before_hbf_solve"):
        raise RuntimeError("target interval was not asserted before HBF solve")
    reward = canonical_reward_breakdown(env, result)
    replay_rows = hbf_interval_audit_rows(
        env,
        result,
        reward,
        episode_index=int(source_interval["episode_index"]),
        slow_step_index=int(source_interval["slow_step_index"]),
        global_step=int(source_interval["global_step"]),
    )
    replay_interval_row = replay_rows[target_fast_index]
    assert_replay_hashes(source_interval, replay_interval_row, requested_identity)
    record = env.last_fast_records[target_fast_index]
    hbf_result = record["realized_gap"].hbf_result
    audit = dict(hbf_result.audit or {})
    raw_diagnostics = raw_covariance_diagnostics(audit, config)
    factor_diagnostics = factorization_diagnostics(hbf_result, audit, config)
    np.savez_compressed(output_dir / "raw_covariance_diagnostics.npz", **raw_diagnostics)
    np.savez_compressed(
        output_dir / "factorization_diagnostics.npz", **factor_diagnostics
    )
    solver_trace = solver_trace_from_audit(audit, stderr_path)
    write_json(output_dir / "solver_trace.json", solver_trace)
    replay_result = {
        "schema_version": "failed_hbf_interval_replay_result_v1",
        "requested_interval_identity": requested_identity,
        "identity_asserted_before_hbf_solve": True,
        "reconstructed_interval_identity": replay_interval_row["interval_identity"],
        "historical_interval": selected_interval_fields(source_interval),
        "replayed_interval": selected_interval_fields(replay_interval_row),
        "historical_top_action_valid": bool(source_top["all_fast_valid"]),
        "replayed_top_action_reward": float(result.reward),
        "solver_trace_summary": solver_trace,
        "first_failed_invariant": first_failed_invariant(audit),
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(output_dir / "replay_result.json", replay_result)
    manifest = {
        "schema_version": "failed_hbf_interval_replay_manifest_v1",
        "source_run_dir": str(run_dir),
        "source_progress_file": str(run_dir / "progress_top_actions.jsonl"),
        "snapshot_source": snapshot_source,
        "saved_predecision_snapshot": str(output_dir / "predecision_snapshot.pkl"),
        "saved_predecision_snapshot_sha256": file_sha256(saved_snapshot_path),
        "expected_matched_predecision_state_hash": expected_matched_hash,
        "reconstructed_matched_predecision_state_hash": reconstructed_matched_hash,
        "historical_process_local_matched_hash_equal": matched_hash_equal,
        "matched_hash_cross_process_limitation": (
            ""
            if matched_hash_equal
            else "historical pickle hash includes solver runtime/result diagnostics; exact physical, placement, channel, and schedule hashes are asserted before HBF"
        ),
        "pre_hbf_identity_assertion": pre_hbf_assertion,
        "offset": offset,
        "placement_name": placement,
        "placement_definition": placement_definitions[placement],
        "fast_interval_index": target_fast_index,
        "scenario_seed": 20202,
        "duration": 2,
        "policy_updates": 0,
        "preflight": preflight,
    }
    write_json(output_dir / "replay_manifest.json", manifest)
    print(json.dumps(jsonable(replay_result), indent=2, sort_keys=True), flush=True)
    return replay_result


def find_source_interval(path: Path, identity: str) -> tuple[dict[str, Any], dict[str, Any]]:
    matches = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        for interval in record["fast_intervals"]:
            if interval["interval_identity"] == identity:
                matches.append((record, interval))
    if len(matches) != 1:
        raise ValueError(f"expected one source interval, found {len(matches)}")
    return matches[0]


def historical_matched_predecision_hash(snapshot: dict[str, Any]) -> str:
    """Reproduce the historical hash after diagnostics-only audit expansion."""

    normalized = copy.deepcopy(snapshot)
    remove_keys_recursive(
        normalized,
        {"raw_covariance_sinr", "raw_covariance_rate_per_user_bps"},
    )
    return matched_predecision_hash(normalized)


def remove_keys_recursive(value: Any, keys: set[str]) -> None:
    if isinstance(value, dict):
        for key in tuple(value):
            if key in keys:
                value.pop(key)
            else:
                remove_keys_recursive(value[key], keys)
    elif isinstance(value, (list, tuple)):
        for item in value:
            remove_keys_recursive(item, keys)


def interval_identity_payload(
    *,
    placement_mode: str,
    trajectory_offset: int,
    episode_index: int,
    slow_step_index: int,
    global_step: int,
    fast_interval_index: int,
    physical_state_hash: str,
) -> dict[str, Any]:
    return {
        "placement_mode": str(placement_mode),
        "trajectory_offset": int(trajectory_offset),
        "episode_index": int(episode_index),
        "slow_step_index": int(slow_step_index),
        "global_step": int(global_step),
        "fast_interval_index": int(fast_interval_index),
        "physical_state_hash": str(physical_state_hash),
    }


def interval_identity(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()


def assert_replay_hashes(
    source: dict[str, Any], replay: dict[str, Any], requested_identity: str
) -> None:
    expected = {
        "interval_identity": requested_identity,
        "physical_state_hash": source["physical_state_hash"],
        "channel_hash": source["channel_hash"],
        "schedule_hash": source["schedule_hash"],
        "placement_hash": source["placement_hash"],
        "M4_effective_hash": source["M4_effective_hash"],
        "hbf_algorithm_hash_schema": source["hbf_algorithm_hash_schema"],
    }
    actual = {key: replay[key] for key in expected}
    if actual != expected:
        raise RuntimeError(f"exact replay hash mismatch: {actual} != {expected}")


def raw_covariance_diagnostics(audit: dict[str, Any], config) -> dict[str, Any]:
    C = np.asarray(audit["full_covariance_C_BB"], dtype=complex)
    S = np.asarray(audit["full_covariance_S_BB"], dtype=complex)
    gram = np.asarray(audit["fixed_analog_gram_by_rb"], dtype=complex)
    blocks = []
    labels = []
    for b in range(config.num_rb):
        for k in range(config.num_users):
            labels.append((b, 0, k))
            blocks.append(C[k, b])
        labels.append((b, 1, -1))
        blocks.append(S[b])
    hermitian_residual = []
    minimum_before = []
    minimum_after = []
    negative_mass = []
    condition = []
    rank = []
    maximum_entry = []
    minimum_nonzero = []
    for raw in blocks:
        hermitian = 0.5 * (raw + raw.conjugate().T)
        eigenvalues = np.linalg.eigvalsh(hermitian)
        clipped = np.maximum(eigenvalues, 0.0)
        scale = max(float(np.max(clipped, initial=0.0)), np.finfo(float).eps)
        positive = clipped[clipped > np.finfo(float).eps * raw.shape[0] * scale]
        hermitian_residual.append(float(np.linalg.norm(raw - raw.conjugate().T, "fro")))
        minimum_before.append(float(np.min(eigenvalues, initial=0.0)))
        minimum_after.append(float(np.min(clipped, initial=0.0)))
        negative_mass.append(float(np.sum(np.abs(eigenvalues[eigenvalues < 0.0]))))
        condition.append(float(np.max(positive) / np.min(positive)) if positive.size else np.inf)
        rank.append(int(positive.size))
        maximum_entry.append(float(np.max(np.abs(raw), initial=0.0)))
        minimum_nonzero.append(float(np.min(positive)) if positive.size else 0.0)
    power_by_rb = np.asarray(
        [
            sum(float(np.real(np.trace(gram[b] @ C[k, b]))) for k in range(config.num_users))
            + float(np.real(np.trace(gram[b] @ S[b])))
            for b in range(config.num_rb)
        ]
    )
    return {
        "C_BB": C,
        "S_BB": S,
        "block_labels_rb_kind_index": np.asarray(labels, dtype=np.int64),
        "minimum_eigenvalue_before_projection": np.asarray(minimum_before),
        "minimum_eigenvalue_after_projection": np.asarray(minimum_after),
        "negative_eigenvalue_mass": np.asarray(negative_mass),
        "hermitian_residual": np.asarray(hermitian_residual),
        "covariance_factorization_rank": np.asarray(rank),
        "covariance_condition_number": np.asarray(condition),
        "maximum_covariance_entry_magnitude": np.asarray(maximum_entry),
        "minimum_nonzero_covariance_eigenvalue": np.asarray(minimum_nonzero),
        "raw_physical_power_by_rb": power_by_rb,
        "raw_physical_power": np.asarray(audit.get("solved_exact_power_w")),
        "power_budget_margin": np.asarray(
            audit.get("raw_covariance_physical_budget_margin_w")
        ),
        "gamma_by_scheduled_pair": np.asarray(audit.get("raw_covariance_gamma_margin_w")),
        "rate_by_active_user": np.asarray(
            audit.get(
                "raw_covariance_rate_per_user_bps",
                audit.get("raw_stage2_candidate_rate_per_user_bps"),
            )
        ),
        "maximum_constraint_violation": np.asarray(
            max(
                -float(
                    np.min(
                        np.asarray(
                            audit.get("normalized_constraint_margin", [0.0]),
                            dtype=float,
                        )
                    )
                ),
                0.0,
            )
        ),
    }


def factorization_diagnostics(hbf_result, audit: dict[str, Any], config) -> dict[str, Any]:
    rows = list(audit.get("factorization_rows", []))
    target_power = np.zeros(config.num_rb)
    for row in rows:
        target_power[int(row["rb"])] += float(row["original_digital_trace"])
    reconstruction = np.asarray(hbf_result.W_hbf, dtype=complex)
    factor_power = np.sum(np.abs(reconstruction) ** 2, axis=(1, 2)).real
    digital = np.asarray(hbf_result.F_BB, dtype=complex)
    return {
        "F_RF_by_rb": np.asarray(hbf_result.F_RF_by_rb, dtype=complex),
        "F_BB": digital,
        "W_hbf": reconstruction,
        "target_covariance_power_by_rb_digital_trace": target_power,
        "factorized_covariance_power_by_rb": factor_power,
        "relative_covariance_reconstruction_error": np.asarray(
            [row["relative_covariance_reconstruction_error"] for row in rows]
        ),
        "rf_factor_norm_by_rb": np.linalg.norm(hbf_result.F_RF_by_rb, axis=(1, 2)),
        "bb_factor_norm_by_rb": np.linalg.norm(digital, axis=(1, 2)),
        "digital_factor_condition_number_by_rb": np.asarray(
            [np.linalg.cond(digital[b]) if digital[b].size else np.inf for b in range(config.num_rb)]
        ),
        "retained_eigenmodes_by_block": np.asarray(
            [row["retained_rank"] for row in rows], dtype=np.int64
        ),
        "power_rescaling_factor": np.asarray(audit.get("reconciliation_factor", 1.0)),
        "repair_attempted": np.asarray(True),
        "repair_iterations": np.asarray(audit.get("stage2_solver_iterations", -1)),
        "repair_power_before": np.asarray(audit.get("solved_exact_power_w")),
        "repair_power_after": np.asarray(audit.get("post_factorization_exact_power_w")),
        "gamma_after_repair": np.asarray(audit.get("factorized_hbf_gamma_fraction")),
        "rate_after_repair": np.asarray(audit.get("actual_rate_bps")),
        "power_margin_after_repair": np.asarray(
            audit.get("factorized_hbf_physical_budget_margin_w")
        ),
    }


def solver_trace_from_audit(audit: dict[str, Any], stderr_path: Path) -> dict[str, Any]:
    extra = audit.get("stage2_extra_stats") or audit.get("stage2_solver_stats") or {}
    return {
        "primary_solver_name": audit.get("primary_stage2_solver"),
        "primary_solver_status": audit.get("primary_stage2_status"),
        "primary_solver_exception": audit.get("primary_exception_message"),
        "primary_solver_exception_type": audit.get("primary_exception_type"),
        "primary_solver_runtime": audit.get("primary_stage2_solve_time_seconds"),
        "primary_solver_iterations": audit.get("primary_num_iters"),
        "primary_primal_residual": nested_number(audit.get("primary_extra_stats"), "res_pri"),
        "primary_dual_residual": nested_number(audit.get("primary_extra_stats"), "res_dual"),
        "primary_gap": nested_number(audit.get("primary_extra_stats"), "gap"),
        "primary_objective": audit.get("primary_objective_value"),
        "primary_tau": audit.get("sensing_normalized_minimum"),
        "primary_normalized_q_by_object": audit.get("sensing_normalized_raw_by_object"),
        "fallback_solver_name": audit.get("fallback_solver"),
        "fallback_solver_status": audit.get("fallback_status"),
        "fallback_solver_runtime": audit.get("stage2_solve_time_seconds"),
        "fallback_solver_iterations": audit.get("stage2_solver_iterations"),
        "fallback_primal_residual": nested_number(extra, "res_pri"),
        "fallback_dual_residual": nested_number(extra, "res_dual"),
        "fallback_gap": nested_number(extra, "gap"),
        "fallback_objective": audit.get("stage2_objective_value"),
        "fallback_tau": audit.get("sensing_normalized_minimum"),
        "fallback_normalized_q_by_object": audit.get("sensing_normalized_raw_by_object"),
        "fallback_returned": audit.get("fallback_status") in {"optimal", "optimal_inaccurate"},
        "fallback_passed_all_postchecks": bool(
            audit.get("raw_covariance_power_valid")
            and audit.get("post_factorization_power_valid")
            and audit.get("post_factorization_constraint_valid")
            and audit.get("factorization_valid")
            and audit.get("factorized_hbf_gamma_fraction") == 1.0
            and audit.get("active_user_rate_target_fraction") == 1.0
        ),
        "stderr_file": str(stderr_path),
        "stderr_text": stderr_path.read_text(encoding="utf-8", errors="replace"),
    }


def first_failed_invariant(audit: dict[str, Any]) -> str:
    checks = (
        ("fallback_raw_covariance", audit.get("raw_covariance_power_valid")),
        ("psd_projection", audit.get("psd_projection_valid")),
        ("covariance_eig_factorization", audit.get("factorization_valid")),
        ("analog_digital_reconstruction", audit.get("post_factorization_constraint_valid")),
        ("physical_power_normalization", audit.get("post_factorization_power_valid")),
        ("communication_repair_gamma", audit.get("factorized_hbf_gamma_fraction") == 1.0),
        ("final_actual_hbf_postcheck", audit.get("final_status") in {"full_covariance_optimal", "full_covariance_optimal_inaccurate"}),
    )
    return next((name for name, valid in checks if valid is not True), "none")


def selected_interval_fields(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "offset", "placement_name", "fast_interval_index", "interval_identity",
        "physical_state_hash", "channel_hash", "schedule_hash", "placement_hash",
        "solver_status", "full_covariance_stage1_status", "full_covariance_stage2_status",
        "fallback_used", "factorized_hbf_gamma_fraction",
        "active_user_rate_target_fraction", "raw_covariance_power_valid",
        "post_factorization_power_valid", "factorization_valid",
        "sensing_utility_hbf", "fast_reward", "M4_effective_hash",
        "hbf_algorithm_hash_schema",
    )
    return {key: row.get(key) for key in keys}


def nested_number(value: Any, key: str) -> float | None:
    if isinstance(value, dict):
        if key in value:
            try:
                return float(value[key])
            except (TypeError, ValueError):
                return None
        for item in value.values():
            found = nested_number(item, key)
            if found is not None:
                return found
    if isinstance(value, (list, tuple)):
        for item in value:
            found = nested_number(item, key)
            if found is not None:
                return found
    return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def capture_process_stderr(path: Path) -> Iterator[None]:
    with path.open("w", encoding="utf-8") as handle:
        with redirect_stderr(handle):
            yield


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(jsonable(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    main()
