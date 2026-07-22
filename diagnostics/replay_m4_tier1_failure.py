from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from diagnostics.continuous_user_rate_feasibility_audit import (
    ForcedUserRBCountScheduler,
)
from diagnostics.fd_hbf_rate_decomposition_diagnostic import (
    EXPECTED_CONFIG_HASH,
    SavedPairingReplayScheduler,
    _build_legacy_snapshot,
    _json_list,
    _legacy_scheduler_configs,
    _read_csv,
    _select_tier1,
    _stay_action,
    _validate_saved_assignments,
)
from diagnostics.qos_aware_hbf_diagnostic import (
    SOURCE,
    _ordered_tier1,
)
from policies.csi_aware_scheduler import QueueAwareOrthogonalJointScheduler
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers.covariance_factor import factorize_fd_covariances_compact
from solvers.hbf_communication_preservation import (
    effective_hbf_algorithm_hash,
    hbf_mode_config,
)
from solvers.hbf_full_covariance import factorize_full_covariances
from solvers.hbf_hardware import build_available_array_view
from train.continuous_stage1_common import (
    SCENARIO9_SEED,
    load_continuous_stage1_config,
)
from train.stage1_common import config_hash, make_stage1_scenario


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_ROOT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260716_m4_completion_retry2"
    / "tier1"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260716_m4_numerical_fix_replays"
)
M3_MODE = "fixed_direction_rank_one_communication_repair"
M4_MODE = "fixed_analog_full_covariance_sensing_first"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay one deterministic M4 Tier-1 failure interval"
    )
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--source-csv", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--list-failures", action="store_true")
    parser.add_argument("--case-id")
    parser.add_argument("--case-index", type=int)
    parser.add_argument("--placement")
    parser.add_argument("--offset", type=int)
    parser.add_argument("--interval-index", type=int)
    parser.add_argument("--selected-user", type=int)
    parser.add_argument("--stored-case-identity")
    parser.add_argument("--dry-run", action="store_true")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--run-stage1-only", action="store_true")
    stages.add_argument("--run-stage2", action="store_true")
    stages.add_argument("--run-factorization-only", action="store_true")
    parser.add_argument("--verbose-solver", action="store_true")
    parser.add_argument("--debug-solver", choices=("CLARABEL", "SCS"))
    parser.add_argument("--allow-algorithm-hash-change", action="store_true")
    parser.add_argument("--duration", type=int, default=2)
    parser.add_argument("--trajectory-warmup-duration", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = _read_json(args.artifact_root / "m4_tier1_failure_manifest.json")
    entries = list(manifest["entries"])
    if args.list_failures:
        _print_failure_table(entries)
        return
    entry = _select_entry(entries, args)
    output_dir = args.output_dir / entry["replay_case_id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    result = replay_entry(
        entry,
        artifact_root=args.artifact_root,
        source_csv=args.source_csv,
        output_dir=output_dir,
        duration=int(args.duration),
        warmup_duration=int(args.trajectory_warmup_duration),
        dry_run=bool(args.dry_run),
        run_stage1_only=bool(args.run_stage1_only),
        run_stage2=bool(args.run_stage2),
        run_factorization_only=bool(args.run_factorization_only),
        verbose_solver=bool(args.verbose_solver),
        allow_algorithm_hash_change=bool(args.allow_algorithm_hash_change),
        debug_solver=args.debug_solver,
    )
    output_path = output_dir / "replay_result.json"
    _write_json(output_path, result)
    print(output_path)
    print(json.dumps(result["outcome"], indent=2, sort_keys=True))


def replay_entry(
    entry: dict[str, Any],
    *,
    artifact_root: Path,
    source_csv: Path,
    output_dir: Path,
    duration: int,
    warmup_duration: int,
    dry_run: bool,
    run_stage1_only: bool,
    run_stage2: bool,
    run_factorization_only: bool,
    verbose_solver: bool,
    allow_algorithm_hash_change: bool,
    debug_solver: str | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    config = load_continuous_stage1_config(seed=SCENARIO9_SEED)
    physical_hash = config_hash(config)
    if physical_hash != EXPECTED_CONFIG_HASH:
        raise RuntimeError("continuous physical config hash changed")
    records = _read_json(artifact_root / "hbf_mode_comparison_full.json")
    saved_record = records[int(entry["case_index"])]
    saved_interval = saved_record["modes"][M4_MODE]["intervals"][
        int(entry["interval_index"])
    ]
    source_rows = _ordered_tier1(_select_tier1(_read_csv(source_csv)))
    source = source_rows[int(entry["case_index"])]
    _validate_case_identity(entry["case_identity"], source)

    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    env, snapshot, snapshot_hash = _build_legacy_snapshot(
        config,
        scenario,
        str(source["placement_mode"]),
        int(source["trajectory_offset"]),
        warmup_duration,
    )
    saved_snapshot_pickle_hash = str(saved_record["current_snapshot_pickle_hash"])
    snapshot_pickle_hash_match = snapshot_hash == saved_snapshot_pickle_hash
    scheduler_config, qos_config = _legacy_scheduler_configs()
    base = QueueAwareOrthogonalJointScheduler(
        config,
        scheduler_config=scheduler_config,
        qos_config=qos_config,
    )
    env.scheduler = base
    env.restore_full_snapshot(snapshot)
    forced = ForcedUserRBCountScheduler(
        config,
        int(source["user_index"]),
        int(source["assigned_rb_count"]),
        base_state=env.scheduler.state_dict(),
        scheduler_config=scheduler_config,
        qos_config=qos_config,
    )
    env.scheduler = SavedPairingReplayScheduler(
        forced,
        target_user=int(source["user_index"]),
        expected_target_rb_by_interval=_json_list(
            source["assigned_rb_indices_by_interval"]
        ),
        sensing_object_by_interval=_json_list(
            source["sensing_pair_assignments_by_interval"]
        ),
    )
    env.step_top(_stay_action(config, duration))
    _validate_saved_assignments(env.last_fast_records, source, config)
    interval_index = int(entry["interval_index"])
    record = env.last_fast_records[interval_index]
    factors = factorize_fd_covariances_compact(record["fd_result"], config)
    sensing_weights = np.ones((config.num_objects, config.num_rb), dtype=float)
    view = build_available_array_view(
        config,
        continuous_positions_meters=env.current_positions_meters,
    )
    m3_config = hbf_mode_config(M3_MODE)
    m4_config = hbf_mode_config(M4_MODE)
    if verbose_solver or debug_solver is not None:
        m4_config = replace(
            m4_config,
            full_covariance_solver_verbose=bool(verbose_solver),
            repair_solver=(m4_config.repair_solver if debug_solver is None else debug_solver),
        )
    m3_gap = realized_hbf_gap_and_metrics(
        record["channel"],
        record["fd_result"],
        record["schedule"],
        config,
        available_array_view=view,
        hbf_preservation_config=m3_config,
        qos_target_bps=env.frozen_qos_target_bps,
        gamma_min=env.gamma_min,
        sensing_weights=sensing_weights,
    )
    m3_audit = m3_gap.hbf_result.audit or {}
    reconstructed_hashes = {
        "physical_hash": physical_hash,
        "placement_hash": _arrays_hash([env.current_positions_meters]),
        "channel_hash": _arrays_hash(
            [record["channel"].h, record["channel"].a]
        ),
        "schedule_hash": _arrays_hash(
            [record["schedule"].M_c, record["schedule"].M_s]
        ),
        "fd_covariance_hash": _fd_result_hash(record["fd_result"]),
        "compact_factor_hash": _arrays_hash([factors.W_fd]),
        "F_RF_by_rb_hash": _array_hash(m3_gap.hbf_result.F_RF_by_rb),
        "sensing_weight_hash": _array_hash(sensing_weights),
        "hbf_algorithm_hash": effective_hbf_algorithm_hash(
            m4_config,
            system_config=config,
            realized_gap_schema_version="v2",
        ),
    }
    historical_expected = {
        "physical_hash": EXPECTED_CONFIG_HASH,
        "F_RF_by_rb_hash": str(saved_interval["F_RF_sha256"]),
        "sensing_weight_hash": str(saved_interval["sensing_weight_sha256"]),
        "hbf_algorithm_hash": str(saved_interval["algorithm_hash"]),
    }
    strict_historical_expected = dict(historical_expected)
    if allow_algorithm_hash_change:
        strict_historical_expected.pop("hbf_algorithm_hash")
    _require_hash_matches(strict_historical_expected, reconstructed_hashes)
    sidecar_path = output_dir / "reconstructed_input_hashes.json"
    if sidecar_path.exists():
        sidecar_hashes = {
            key: value
            for key, value in _read_json(sidecar_path).items()
            if key != "snapshot_hash"
            and not (allow_algorithm_hash_change and key == "hbf_algorithm_hash")
        }
        _require_hash_matches(sidecar_hashes, reconstructed_hashes)
        hash_source = "matched_existing_replay_sidecar"
    else:
        _write_json(sidecar_path, reconstructed_hashes)
        hash_source = "captured_missing_retry2_hashes_before_m4_solve"

    requested_stage = (
        "stage1_only"
        if run_stage1_only
        else "stage2"
        if run_stage2
        else "factorization_only"
        if run_factorization_only
        else "full"
    )
    base_result = {
        "schema_version": "m4_tier1_single_case_replay_v1",
        "replay_case_id": entry["replay_case_id"],
        "case_identity": entry["case_identity"],
        "requested_stage": requested_stage,
        "historical_expected_hashes": historical_expected,
        "reconstructed_hashes": reconstructed_hashes,
        "hash_validation_source": hash_source,
        "algorithm_hash_change_explicitly_allowed": allow_algorithm_hash_change,
        "algorithm_hash_changed": (
            reconstructed_hashes["hbf_algorithm_hash"]
            != historical_expected["hbf_algorithm_hash"]
        ),
        "debug_solver_override": debug_solver,
        "snapshot_pickle_hash_provenance": {
            "saved": saved_snapshot_pickle_hash,
            "reconstructed": snapshot_hash,
            "match": snapshot_pickle_hash_match,
            "scientific_gate": False,
            "reason": (
                "snapshot pickle includes runtime metadata that changed after retry2; "
                "semantic physical/input hashes are the replay gates"
            ),
        },
        "old_outcome": {
            "hbf_status": saved_interval["hbf_status"],
            "stage1_status": saved_interval["full_covariance_stage1_status"],
            "stage2_status": saved_interval["full_covariance_stage2_status"],
            "final_status": saved_interval["full_covariance_final_status"],
        },
    }
    if dry_run:
        return {
            **base_result,
            "outcome": {
                "status": "dry_run_hashes_valid",
                "runtime_seconds": time.perf_counter() - started,
            },
        }

    m4_gap = realized_hbf_gap_and_metrics(
        record["channel"],
        record["fd_result"],
        record["schedule"],
        config,
        available_array_view=view,
        hbf_preservation_config=m4_config,
        qos_target_bps=env.frozen_qos_target_bps,
        gamma_min=env.gamma_min,
        sensing_weights=sensing_weights,
    )
    hbf = m4_gap.hbf_result
    audit = hbf.audit or {}
    if run_factorization_only:
        C_BB = np.asarray(audit.get("full_covariance_C_BB"), dtype=complex)
        S_BB = np.asarray(audit.get("full_covariance_S_BB"), dtype=complex)
        if C_BB.ndim != 4 or S_BB.ndim != 3:
            raise RuntimeError("factorization-only replay requires solved M4 covariances")
        factorized = factorize_full_covariances(
            np.asarray(audit["F_RF_by_rb"], dtype=complex),
            C_BB,
            S_BB,
            record["schedule"],
            absolute_tolerance=m4_config.full_covariance_absolute_eigenvalue_tolerance,
            relative_tolerance=m4_config.full_covariance_relative_eigenvalue_tolerance,
        )
        factorization_audit = factorized[-1]
    else:
        factorization_audit = {
            key: audit.get(key)
            for key in (
                "global_psd_projection_relative_error",
                "global_covariance_reconstruction_relative_error",
                "maximum_functional_desired_power_relative_error",
                "maximum_functional_interference_relative_error",
                "maximum_functional_gamma_margin_relative_error",
                "functional_sensing_utility_relative_error",
                "factorization_valid",
                "psd_projection_valid",
            )
            if key in audit
        }
    outcome = {
        "hbf_status": hbf.status,
        "stage1_status": audit.get("full_covariance_stage1_status"),
        "stage2_status": audit.get("full_covariance_stage2_status"),
        "final_status": audit.get("full_covariance_final_status"),
        "failure_reason": audit.get("failure_reason", ""),
        "exception_type": audit.get("exception_type", ""),
        "exception_message": audit.get("exception_message", ""),
        "traceback": audit.get("traceback", ""),
        "selected_solver": audit.get(
            "selected_stage2_solver",
            audit.get("selected_solver", m4_config.repair_solver),
        ),
        "solver_options": audit.get(
            "stage2_solver_options", audit.get("solver_options", {})
        ),
        "fallback_used": audit.get("fallback_used", False),
        "m3_certificate_valid": audit.get("m3_certificate_valid"),
        "post_factorization_status": audit.get("post_factorization_status"),
        "post_gamma_status": audit.get("post_gamma_status"),
        "post_power_status": audit.get("post_power_status"),
        "raw_covariance_power_valid": audit.get("raw_covariance_power_valid"),
        "physical_power_budget_valid": audit.get("physical_power_budget_valid"),
        "covariance_factor_power_consistency_valid": audit.get(
            "covariance_factor_power_consistency_valid"
        ),
        "raw_covariance_gamma_fraction": audit.get(
            "raw_covariance_gamma_fraction"
        ),
        "factorized_hbf_gamma_fraction": audit.get(
            "factorized_hbf_gamma_fraction"
        ),
        "factorization_audit": factorization_audit,
        "runtime_seconds": time.perf_counter() - started,
    }
    return {**base_result, "outcome": outcome, "audit": audit}


def _select_entry(entries: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    selected = entries
    filters = {
        "case_id": args.case_id,
        "case_index": args.case_index,
        "placement": args.placement,
        "offset": args.offset,
        "interval_index": args.interval_index,
        "selected_user": args.selected_user,
        "stored_case_identity": args.stored_case_identity,
    }
    if not any(value is not None for value in filters.values()):
        raise ValueError("select one replay with --case-id or explicit selection keys")
    if args.case_id is not None:
        selected = [e for e in selected if e["replay_case_id"] == args.case_id]
    if args.case_index is not None:
        selected = [e for e in selected if int(e["case_index"]) == args.case_index]
    if args.placement is not None:
        selected = [
            e for e in selected if e["case_identity"]["placement_mode"] == args.placement
        ]
    if args.offset is not None:
        selected = [
            e for e in selected if int(e["case_identity"]["trajectory_offset"]) == args.offset
        ]
    if args.interval_index is not None:
        selected = [e for e in selected if int(e["interval_index"]) == args.interval_index]
    if args.selected_user is not None:
        selected = [
            e for e in selected if int(e["case_identity"]["user_index"]) == args.selected_user
        ]
    if args.stored_case_identity is not None:
        selected = [
            e
            for e in selected
            if e["case_identity"]["snapshot_identity"] == args.stored_case_identity
        ]
    if len(selected) != 1:
        raise ValueError(f"selection must identify exactly one interval; matched {len(selected)}")
    return selected[0]


def _print_failure_table(entries: list[dict[str, Any]]) -> None:
    for entry in entries:
        case = entry["case_identity"]
        print(
            entry["replay_case_id"],
            f"placement={case['placement_mode']}",
            f"offset={case['trajectory_offset']}",
            f"user={case['user_index']}",
            f"interval={entry['interval_index']}",
            f"stage2={entry['stage2_status']}",
            f"final={entry['prior_m4_final_status']}",
        )


def _validate_case_identity(expected: dict[str, Any], source: dict[str, Any]) -> None:
    fields = (
        "placement_mode",
        "trajectory_offset",
        "user_index",
        "assigned_rb_count",
        "snapshot_identity",
    )
    for field in fields:
        if str(expected[field]) != str(source[field]):
            raise RuntimeError(
                f"case identity mismatch for {field}: "
                f"saved={expected[field]!r} reconstructed={source[field]!r}"
            )


def _require_hash_matches(expected: dict[str, str], actual: dict[str, str]) -> None:
    mismatches = {
        key: {"saved": value, "reconstructed": actual.get(key, "")}
        for key, value in expected.items()
        if value and str(value) != str(actual.get(key, ""))
    }
    if mismatches:
        raise RuntimeError(f"replay hash mismatch: {json.dumps(mismatches, sort_keys=True)}")


def _fd_result_hash(fd_result: Any) -> str:
    values: list[np.ndarray] = [np.asarray(fd_result.xi)]
    if fd_result.C is not None:
        values.append(np.asarray(fd_result.C))
    if fd_result.S is not None:
        values.append(np.asarray(fd_result.S))
    if fd_result.C_tilde is not None:
        values.extend(np.asarray(value) for rb in fd_result.C_tilde for value in rb)
    if fd_result.S_tilde is not None:
        values.extend(np.asarray(value) for value in fd_result.S_tilde)
    return _arrays_hash(values)


def _array_hash(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def _arrays_hash(values: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for value in values:
        array = np.ascontiguousarray(value)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_jsonable) + "\n",
        encoding="utf-8",
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, Path):
        return str(value)
    return value


if __name__ == "__main__":
    main()
