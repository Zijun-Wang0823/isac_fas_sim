from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np

from core.metrics import compute_fast_reward
from core.queue_ledger import apply_queue_interval, offered_service_bits
from core.sensing_objective import FixedSensingReference
from diagnostics import identity_stage2_minipilot_008_010 as engine
from diagnostics.stage2_basis_stability import load_case
from diagnostics.stage2_step47_psd_analysis import analyze_fallback_psd
from diagnostics.stage2_v9_fasttrack import SOURCE_CHECKPOINT
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers.hbf_communication_preservation import scaled_identity_v11_hbf_config
from solvers.hbf_full_covariance import _realize_owned_covariances_psd
from solvers.stage2_scaled_identity import (
    Stage2ProductionRecorder,
    reconstruct_scaled_identity_bundle,
)
from train.continuous_stage1_common import make_scenario9_offset_env


ROOT = Path(__file__).resolve().parents[1]
SOURCE_BUNDLE_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260801_v9_scaled_identity_fasttrack_retry01"
    / "prospective_bundles"
)
THREE_CASE_IDS = (
    "V9_FROZEN_3_I0",
    "V9_HELDOUT_1000_I1",
    "V9_HELDOUT_1003_I0",
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260801_v11_actual_hbf_authority"
)
STEP47_FORENSIC_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260729_stage2_step47_svd_forensic"
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(_jsonable(value), sort_keys=True)
                        if isinstance(value, (dict, list, tuple, np.ndarray))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(value: Any) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _fixed_reference(payload: Any) -> FixedSensingReference | None:
    if payload is None or isinstance(payload, FixedSensingReference):
        return payload
    return FixedSensingReference(
        geometry=str(payload["sensing_fixed_reference_geometry"]),
        analog_mode=str(payload["sensing_fixed_reference_analog_mode"]),
        reference_hash=str(payload["sensing_fixed_reference_hash"]),
        efficiency_by_object_rb=np.asarray(
            payload["sensing_fixed_reference_efficiency_by_object_rb"],
            dtype=float,
        ),
        reference_by_object=np.asarray(
            payload["sensing_fixed_reference_by_object"], dtype=float
        ),
        schedule_hash=str(payload["sensing_fixed_reference_schedule_hash"]),
        valid=bool(payload["sensing_fixed_reference_base_valid"]),
        status=str(payload["sensing_fixed_reference_status"]),
    )


def _negative_mass(audit: dict[str, Any]) -> float:
    return float(
        sum(
            float(row["raw_negative_spectral_mass"])
            for row in audit["realization_diagnostics_by_block"]
        )
    )


def _queue_and_reward(record: dict[str, Any], metric: Any, env: Any) -> dict[str, Any]:
    source = record["queue_ledger"]
    service = offered_service_bits(metric.rate_per_user, env.config.data_time)
    ledger = apply_queue_interval(
        queue_before=np.asarray(source.queue_before, dtype=float),
        arrivals_before_service=np.asarray(
            source.arrivals_before_service, dtype=float
        ),
        arrivals_after_service=np.asarray(
            source.arrivals_after_service, dtype=float
        ),
        offered_service=service,
        queue_max_bits=env.config.queue_max_bits,
        backend="HBF",
        phase=str(source.phase),
        interval_index=int(source.interval_index),
    )
    reward, breakdown = compute_fast_reward(
        metric,
        rate_min=env.frozen_qos_target_bps,
        queue_lengths=ledger.queue_after,
        fd_result=None,
        schedule=record["schedule"],
        config=env.config,
        qos_epsilon_bps=env.qos_config.epsilon_bps,
    )
    return {
        "queue_before_bits": ledger.queue_before,
        "arrivals_bits": (
            ledger.arrivals_before_service + ledger.arrivals_after_service
        ),
        "offered_service_bits": ledger.offered_service,
        "actual_served_bits": ledger.actual_served,
        "queue_after_bits": ledger.queue_after,
        "dropped_bits_by_user": ledger.dropped_bits,
        "dropped_bits": float(np.sum(ledger.dropped_bits)),
        "queue_finite": bool(np.all(np.isfinite(ledger.queue_after))),
        "queue_overflow": bool(
            np.any(ledger.queue_after > env.config.queue_max_bits)
        ),
        "queue_conservation_pass": bool(ledger.conservation_pass),
        "final_reward": float(reward),
        "final_reward_finite": bool(np.isfinite(reward)),
        "final_reward_breakdown": breakdown,
    }


def replay_bundle(
    bundle_path: Path,
    *,
    config: Any,
    env: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    with bundle_path.open("rb") as handle:
        bundle = pickle.load(handle)
    case_id = str(bundle["case_id"])
    record = bundle["physical_record"]
    source_reconstruction = reconstruct_scaled_identity_bundle(
        bundle["direct_stage2"]
    )
    if not source_reconstruction["all_checks_pass"]:
        raise RuntimeError(f"{case_id}: immutable direct bundle failed reconstruction")

    with Stage2ProductionRecorder() as recorder:
        realized = realized_hbf_gap_and_metrics(
            record["channel"],
            record["fd_result"],
            record["schedule"],
            config,
            available_array_view=record["available_array_view"],
            hbf_preservation_config=scaled_identity_v11_hbf_config(),
            qos_target_bps=env.frozen_qos_target_bps,
            gamma_min=env.gamma_min,
            sensing_weights=np.ones(
                (config.num_objects, config.num_rb), dtype=float
            ),
            fixed_sensing_reference=_fixed_reference(
                record["fixed_sensing_reference"]
            ),
        )
    if len(recorder.records) != 1:
        raise RuntimeError(f"{case_id}: expected one Stage-2 solve")
    direct = recorder.records[0]
    reconstruction = reconstruct_scaled_identity_bundle(direct)
    audit = realized.hbf_result.audit or {}
    source_audit = record["realized_gap"].hbf_result.audit or {}
    source_C = np.asarray(source_audit["full_covariance_C_BB"], dtype=complex)
    source_S = np.asarray(source_audit["full_covariance_S_BB"], dtype=complex)
    provisional_C = np.asarray(
        audit["provisional_covariance_C_BB"], dtype=complex
    )
    provisional_S = np.asarray(
        audit["provisional_covariance_S_BB"], dtype=complex
    )
    canonical_hashes_match = bool(
        source_reconstruction["hashes"] == reconstruction["hashes"]
    )
    raw_C_hash_match = _array_sha256(source_C) == _array_sha256(provisional_C)
    raw_S_hash_match = _array_sha256(source_S) == _array_sha256(provisional_S)
    queue = _queue_and_reward(record, realized.hbf_metric, env)
    cycle = bundle.get("cycle_result")
    switching_time = float(0.0 if cycle is None else cycle.tau_sw)
    switching_energy = float(0.0 if cycle is None else cycle.e_sw)
    authoritative = bool(
        audit.get("actual_hbf_authoritative_acceptance_valid", False)
        and queue["queue_finite"]
        and not queue["queue_overflow"]
        and queue["dropped_bits"] == 0.0
        and queue["queue_conservation_pass"]
        and queue["final_reward_finite"]
        and np.isfinite(switching_time)
        and np.isfinite(switching_energy)
    )
    row = {
        "case_id": case_id,
        "source_bundle_path": str(bundle_path.resolve()),
        "source_bundle_file_sha256": _file_sha256(bundle_path),
        "source_bundle_hash": bundle["bundle_hash"],
        "source_observation_hash": bundle["observation_hash"],
        "source_action_hash": bundle["action_hash"],
        "source_channel_hash": record["channel_hash"],
        "source_schedule_hash": record["schedule_hash"],
        "source_direct_reconstruction_passed": source_reconstruction[
            "all_checks_pass"
        ],
        "v11_direct_reconstruction_passed": reconstruction["all_checks_pass"],
        "canonical_hashes_match": canonical_hashes_match,
        "canonical_hashes": reconstruction["hashes"],
        "raw_communication_hash": _array_sha256(provisional_C),
        "raw_sensing_hash": _array_sha256(provisional_S),
        "raw_communication_hash_match": raw_C_hash_match,
        "raw_sensing_hash_match": raw_S_hash_match,
        "raw_minimum_eigenvalue": audit[
            "raw_stage2_candidate_minimum_eigenvalue"
        ],
        "raw_negative_spectral_mass": _negative_mass(audit),
        "projection_applied": audit["projection_applied"],
        "projection_applied_block_count": audit[
            "projection_applied_block_count"
        ],
        "aggregate_projection_correction": audit[
            "aggregate_frobenius_correction"
        ],
        "aggregate_relative_projection_correction": audit[
            "aggregate_relative_frobenius_correction"
        ],
        "total_trace_correction": audit["total_trace_correction"],
        "total_power_correction_w": audit[
            "realized_covariance_power_correction_w"
        ],
        "provisional_power_w": audit["provisional_covariance_power_w"],
        "realized_power_w": audit["realized_covariance_power_w"],
        "provisional_sensing": audit[
            "provisional_covariance_sensing_utility"
        ],
        "realized_covariance_sensing": audit[
            "realized_covariance_sensing_utility"
        ],
        "actual_hbf_sensing": audit["actual_hbf_sensing_utility"],
        "sensing_quality_tolerance": audit[
            "actual_hbf_sensing_quality_tolerance"
        ],
        "sensing_quality_margin": audit[
            "actual_hbf_sensing_quality_margin"
        ],
        "sensing_quality_valid": audit[
            "actual_hbf_sensing_quality_valid"
        ],
        "provisional_rates_bps": audit[
            "provisional_covariance_rate_per_user_bps"
        ],
        "realized_covariance_rates_bps": audit[
            "realized_covariance_rate_per_user_bps"
        ],
        "actual_hbf_rates_bps": audit["actual_rate_bps"],
        "actual_hbf_power_w": audit["post_factorization_exact_power_w"],
        "actual_hbf_gamma_fraction": audit["factorized_hbf_gamma_fraction"],
        "actual_hbf_active_rate_fraction": audit[
            "active_user_rate_target_fraction"
        ],
        "actual_hbf_rate_domain_valid": audit[
            "actual_hbf_rate_domain_valid"
        ],
        "q_abs": audit.get("q_abs_hbf_by_object"),
        "q_rel": audit.get("q_rel_hbf_by_object"),
        "relative_fairness_satisfied": audit.get(
            "relative_fairness_satisfied"
        ),
        "fairness_deficit": audit.get("fairness_deficit"),
        "factorization_valid": audit["factorization_valid"],
        "actual_hbf_status": audit["actual_hbf_status"],
        "actual_hbf_valid": audit[
            "actual_hbf_authoritative_acceptance_valid"
        ],
        "solver_invocations": direct["solve_audit"][
            "stage2_solver_invocations"
        ],
        "retry_count": direct["solve_audit"]["stage2_retry_count"],
        "fallback_count": direct["solve_audit"]["stage2_fallback_count"],
        "scs_call_count": direct["solve_audit"]["stage2_scs_call_count"],
        "solver_contract_valid": audit["v11_solver_contract_valid"],
        "switching_time_s": switching_time,
        "switching_energy_j": switching_energy,
        **queue,
        "authoritative_acceptance_passed": authoritative,
    }
    package = {
        "schema_version": "stage2_v11_exact_bundle_replay_v1",
        "case_id": case_id,
        "source_bundle_file_sha256": row["source_bundle_file_sha256"],
        "source_bundle_hash": bundle["bundle_hash"],
        "source_direct_stage2": bundle["direct_stage2"],
        "v11_direct_stage2": direct,
        "source_raw_communication": source_C,
        "source_raw_sensing": source_S,
        "v11_provisional_communication": provisional_C,
        "v11_provisional_sensing": provisional_S,
        "v11_realized_gap": realized,
        "result": row,
        "never_training": True,
    }
    return row, package


def run_three_case_gate(run_dir: Path) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    config, *_ = engine.load_components(SOURCE_CHECKPOINT)
    env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=scaled_identity_v11_hbf_config(),
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
    )
    rows: list[dict[str, Any]] = []
    for case_id in THREE_CASE_IDS:
        row, package = replay_bundle(
            SOURCE_BUNDLE_DIR / f"{case_id}.pkl",
            config=config,
            env=env,
        )
        rows.append(row)
        package_path = run_dir / "three_case_packages" / f"{case_id}.pkl"
        package_path.parent.mkdir(parents=True, exist_ok=True)
        with package_path.open("wb") as handle:
            pickle.dump(package, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            json.dumps(
                {
                    "case_id": case_id,
                    "passed": row["authoritative_acceptance_passed"],
                    "status": row["actual_hbf_status"],
                }
            ),
            flush=True,
        )
        if not row["authoritative_acceptance_passed"]:
            break
    summary = {
        "schema_version": "stage2_v11_three_case_final_effect_v1",
        "planned": len(THREE_CASE_IDS),
        "completed": len(rows),
        "passed": sum(
            bool(row["authoritative_acceptance_passed"]) for row in rows
        ),
        "all_three_passed": bool(
            len(rows) == len(THREE_CASE_IDS)
            and all(row["authoritative_acceptance_passed"] for row in rows)
        ),
        "rows": rows,
    }
    _write_json(run_dir / "three_case_final_effect_summary.json", summary)
    _write_csv(run_dir / "three_case_final_effect.csv", rows)
    return summary


def run_material_negative_control(run_dir: Path) -> dict[str, Any]:
    manifest_path = STEP47_FORENSIC_DIR / "working_manifest.json"
    covariance_path = STEP47_FORENSIC_DIR / "D4.covariance.npz"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    case = load_case(manifest["cases"][0])
    with np.load(covariance_path) as stored:
        raw_C = np.asarray(stored["C_BB"], dtype=complex)
        raw_S = np.asarray(stored["S_BB"], dtype=complex)
    schedule = case["schedule"]
    communication = [
        {
            int(k): raw_C[int(k), b]
            for k in np.flatnonzero(schedule.M_c[b])
        }
        for b in range(case["config"].num_rb)
    ]
    sensing = [raw_S[b] for b in range(case["config"].num_rb)]
    realized_C_by_rb, realized_S, realization = _realize_owned_covariances_psd(
        communication_by_rb=communication,
        sensing_by_rb=sensing,
        preservation=case["hbf_preservation_config"],
    )
    realized_C = np.zeros_like(raw_C)
    for b, row in enumerate(realized_C_by_rb):
        for k, matrix in row.items():
            realized_C[int(k), b] = matrix
    rows, historical = analyze_fallback_psd(manifest_path, covariance_path)
    factorization = historical["nearest_psd"]["factorization"]
    rejection_reasons = []
    if float(factorization.get("actual_hbf_gamma_fraction", 0.0)) < 1.0:
        rejection_reasons.append("actual_hbf_gamma_fraction_below_one")
    if float(factorization.get("actual_hbf_active_rate_fraction", 0.0)) < 1.0:
        rejection_reasons.append("actual_hbf_active_rate_fraction_below_one")
    if not bool(factorization.get("factorization_valid", False)):
        rejection_reasons.append("factorization_invalid")
    if not bool(factorization.get("actual_hbf_hard_valid", False)):
        rejection_reasons.append("actual_hbf_authority_invalid")
    summary = {
        "schema_version": "stage2_v11_material_negative_control_v1",
        "source_manifest": str(manifest_path.resolve()),
        "source_manifest_sha256": _file_sha256(manifest_path),
        "source_covariance": str(covariance_path.resolve()),
        "source_covariance_sha256": _file_sha256(covariance_path),
        "source_raw_communication_hash": _array_sha256(raw_C),
        "source_raw_sensing_hash": _array_sha256(raw_S),
        "raw_minimum_eigenvalue": historical["global_minimum"][
            "minimum_eigenvalue"
        ],
        "raw_negative_spectral_mass": historical[
            "total_negative_spectral_mass"
        ],
        "realization_mapping": realization["covariance_realization_mapping"],
        "projection_applied": realization["projection_applied"],
        "projection_applied_block_count": realization[
            "projection_applied_block_count"
        ],
        "aggregate_projection_correction": realization[
            "aggregate_frobenius_correction"
        ],
        "aggregate_relative_projection_correction": realization[
            "aggregate_relative_frobenius_correction"
        ],
        "total_trace_correction": realization["total_trace_correction"],
        "realized_communication_hash": _array_sha256(realized_C),
        "realized_sensing_hash": _array_sha256(np.asarray(realized_S)),
        "all_realized_covariances_psd": realization[
            "all_realized_covariances_psd"
        ],
        "historical_nearest_psd_factorization": factorization,
        "historical_projection_correction": historical["nearest_psd"][
            "absolute_frobenius_correction"
        ],
        "rejection_reasons": rejection_reasons,
        "rejected_by_raw_psd": False,
        "rejected_by_final_actual_hbf": bool(rejection_reasons),
        "negative_control_passed": bool(
            rejection_reasons
            and not factorization.get("actual_hbf_hard_valid", False)
        ),
        "owned_block_rows": rows,
    }
    _write_json(run_dir / "material_negative_control.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    summary = run_three_case_gate(run_dir)
    if not summary["all_three_passed"]:
        raise SystemExit("FAIL_V11_THREE_CASE_FINAL_EFFECT")
    negative = run_material_negative_control(run_dir)
    if not negative["negative_control_passed"]:
        raise SystemExit("FAIL_V11_NEGATIVE_CONTROL_SEMANTICS")


if __name__ == "__main__":
    main()
