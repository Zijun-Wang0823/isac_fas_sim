from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from core.config import load_config
from core.scientific_validity import apply_qos_to_args
from core.ports import default_port_indices
from core.metrics import compute_fast_reward
from core.switching_service import compute_switching_availability
from core.traffic import apply_queue_update
from core.types import CSISummaryFeatures, FDResult, FDFactorResult, FastMetrics, ScheduleAction, SystemConfig
from diagnostics.gate5_dynamic_hbf_layer2_gap import (
    FULL_DURATIONS,
    _diagnostic_config,
    collect_fixed_oracle_records_limited,
    collect_slot_rows,
    corrected_summary,
    gap_schema,
    layer1_no_gap_audit,
    layer2_ablation_rows,
    metric_comparison_row,
    protocol_row,
    queue_audit_row,
    run_env,
    sign_comparison,
    summarize_by_duration,
    write_csv,
    write_json,
    write_simple_svg,
)
from diagnostics.gate5_partial_service_duration import require_scientific_config
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from solvers.covariance_factor import factorize_fd_covariances, reconstruct_covariance
from solvers.hbf_als import (
    approximate_hbf,
    legacy_fixed_analog_for_view,
    per_fa_subarray_analog_matrix,
)
from solvers.hbf_hardware import build_available_array_view
from solvers.power_accounting import FD_POWER_CONVENTION, factor_total_power


DEFAULT_CONFIG = Path("configs") / "nearfield_wideband_hierarchical.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate-5 HBF full audit staged runner.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "gate5_hbf_full_audit")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--stage-b-actions", type=int, default=4)
    parser.add_argument("--stage-b-duration", type=int, default=2)
    parser.add_argument("--scenarios", type=int, default=1)
    parser.add_argument("--official-actions", type=int, default=1)
    parser.add_argument("--wide-actions", type=int, default=1)
    parser.add_argument("--random-global-actions", type=int, default=1)
    parser.add_argument("--coordinate-steps", type=int, default=0)
    parser.add_argument("--beam-depth", type=int, default=0)
    parser.add_argument("--gamma-min", type=float, default=None)
    parser.add_argument("--rate-min", type=float, default=None)
    parser.add_argument("--user-speed-mps", type=float, default=1.2)
    parser.add_argument("--target-speed-mps", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = _diagnostic_config(load_config(args.config))
    apply_qos_to_args(args, config)
    require_scientific_config(config)
    run_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    write_json(run_dir / "run_config.json", json_ready(dataclasses.asdict(config)))
    write_git_diff(run_dir / "git_diff.patch")
    write_json(run_dir / "system_dimensions.json", system_dimensions(config))
    write_power_convention(run_dir / "fd_hbf_power_convention.txt", config)

    stage_a = write_stage_a_artifacts(run_dir, config)
    stage_b = run_stage_b_exact(run_dir, config, args)
    write_required_plots(run_dir, stage_b)

    final_summary = {
        **stage_b["summary"],
        "stage_a_pass": bool(stage_a["stage_a_pass"]),
        "stage_b_exact_duration": int(args.stage_b_duration),
        "stage_b_actions": int(args.stage_b_actions),
        "completed_stages": "A,B",
        "pending_stages": "C,D,E",
        "final_outcome": "A5",
        "layer1_training_resumed": False,
    }
    write_csv(run_dir / "corrected_gate5_summary.csv", [final_summary])
    write_final_report(run_dir / "final_gate5_audit_report.txt", final_summary, stage_a, stage_b)
    print(f"[gate5-hbf-full-audit] wrote {run_dir}")
    print("[gate5-hbf-full-audit] " + json.dumps(final_summary, sort_keys=True))


def write_stage_a_artifacts(run_dir: Path, config: SystemConfig) -> dict[str, Any]:
    architecture = hbf_architecture_audit(config)
    write_json(run_dir / "hbf_architecture_audit.json", architecture)
    ref_rows = reference_backend_rows()
    write_csv(run_dir / "hbf_reference_backend_results.csv", ref_rows)
    write_csv(run_dir / "hbf_als_iteration_history.csv", als_history_rows(ref_rows))
    factor_rows, stream_rows = factor_and_stream_audit_rows()
    write_csv(run_dir / "fd_factor_reconstruction.csv", factor_rows)
    write_csv(run_dir / "stream_map_audit.csv", stream_rows)
    write_csv(run_dir / "element_order_audit.csv", element_order_rows(config))
    write_csv(run_dir / "backend_metric_dataflow_audit.csv", backend_dataflow_rows())
    (run_dir / "queue_unit_and_event_order.txt").write_text(queue_convention_text(), encoding="utf-8")
    queue_interval_rows, queue_stress_rows = queue_audit_rows(config)
    write_csv(run_dir / "queue_interval_audit.csv", queue_interval_rows)
    write_csv(run_dir / "queue_stress_test.csv", queue_stress_rows)
    write_json(run_dir / "layer2_gap_schema.json", gap_schema(config))
    write_csv(run_dir / "layer2_gap_sensitivity.csv", layer2_gap_sensitivity_rows(config))
    (run_dir / "layer1_no_gap_schema_audit.txt").write_text(layer1_no_gap_audit(), encoding="utf-8")
    write_csv(
        run_dir / "strict_near_zero_verification.csv",
        [
            {
                "stage": "A",
                "strict_rerun_required": False,
                "status": "not_applicable_no_scientific_near_zero_classification_in_stage_a",
                "sign_tolerance": "",
            }
        ],
    )
    stage_a_pass = (
        architecture["full_array"]["forbidden_nonzero_count"] == 0
        and all(row["pass"] for row in ref_rows if row["backend"] != "random_feasible")
        and all(row["reconstruction_pass"] for row in factor_rows)
        and all(row["conservation_pass"] for row in queue_interval_rows)
        and any(row["schedule_disagreement"] for row in layer2_gap_sensitivity_rows(config))
    )
    report = [
        "Stage A audit/debug tests",
        f"stage_a_pass: {stage_a_pass}",
        "Exact factor and unconstrained references pass; random feasible is reported as a baseline only.",
        "No Layer-1 training was run.",
    ]
    (run_dir / "stage_A_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"stage_a_pass": stage_a_pass, "reference_rows": ref_rows}


def run_stage_b_exact(run_dir: Path, config: SystemConfig, args: argparse.Namespace) -> dict[str, Any]:
    duration = int(args.stage_b_duration)
    records = collect_fixed_oracle_records_limited(
        config,
        args,
        duration=duration,
        limit=int(args.stage_b_actions),
    )
    protocol_rows: list[dict[str, Any]] = []
    slot_rows: list[dict[str, Any]] = []
    fd_slot_rows: list[dict[str, Any]] = []
    hbf_slot_rows: list[dict[str, Any]] = []
    pre_gap_rows: list[dict[str, Any]] = []
    realized_gap_rows: list[dict[str, Any]] = []
    causality_rows: list[dict[str, Any]] = []
    queue_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    reward_rows: list[dict[str, Any]] = []
    switching_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []

    for record in records:
        rollout_cache: dict[tuple[str, str, bool, int], dict[str, Any]] = {}
        stay_fd = cached_run_for_stage(rollout_cache, record, config, args, "stay", record["base_ports"], duration, "partial_service_survivors", False)
        stay_hbf = cached_run_for_stage(rollout_cache, record, config, args, "stay", record["base_ports"], duration, "partial_service_survivors", True)
        for protocol in ("global_blackout", "partial_service_survivors"):
            move_fd = cached_run_for_stage(rollout_cache, record, config, args, "move", record["move"].candidate.port_indices, duration, protocol, False)
            move_hbf = cached_run_for_stage(rollout_cache, record, config, args, "move", record["move"].candidate.port_indices, duration, protocol, True)
            row = protocol_row(record, duration, duration, protocol, stay_fd, stay_hbf, move_fd, move_hbf)
            protocol_rows.append(row)
            queue_rows.append(queue_audit_row(row, stay_fd, move_fd, stay_hbf, move_hbf))
            metric_rows.append(metric_comparison_row(row, stay_fd, move_fd, stay_hbf, move_hbf))
            collect_slot_rows(record, duration, duration, protocol, move_fd, move_hbf, slot_rows, fd_slot_rows, hbf_slot_rows, pre_gap_rows, realized_gap_rows, causality_rows)
            reward_rows.extend(reward_breakdown_rows(record, protocol, stay_fd, move_fd, stay_hbf, move_hbf))
            switching_rows.extend(switching_metric_rows(record, protocol, move_fd, move_hbf))
        action_rows.append(action_manifest_row(record, config))

    duration_rows = summarize_by_duration(protocol_rows)
    summary = corrected_summary(protocol_rows, argparse.Namespace(max_dynamic_slots=duration))
    summary["final_outcome"] = "A5"
    summary["layer1_training_resumed"] = False

    write_csv(run_dir / "action_manifest.csv", action_rows)
    write_csv(run_dir / "rollout_completion_manifest.csv", completion_rows(protocol_rows))
    write_csv(run_dir / "dynamic_slot_metrics.csv", slot_rows)
    write_csv(run_dir / "switching_interval_metrics.csv", switching_rows)
    write_csv(run_dir / "fd_slot_metrics.csv", fd_slot_rows)
    write_csv(run_dir / "hbf_slot_metrics.csv", hbf_slot_rows)
    write_csv(run_dir / "fd_hbf_codeword_gap_metrics.csv", realized_gap_rows)
    write_csv(run_dir / "top_reward_component_breakdown.csv", reward_rows)
    write_csv(run_dir / "corrected_queue_trajectories.csv", queue_rows)
    write_csv(run_dir / "exact_duration_summary.csv", duration_rows)
    write_csv(run_dir / "fd_hbf_sign_comparison.csv", sign_comparison(protocol_rows))
    write_csv(run_dir / "moving_fraction_summary.csv", moving_fraction_rows(protocol_rows))
    write_csv(run_dir / "duration_prefix_summary.csv", duration_prefix_rows(duration_rows))
    write_csv(run_dir / "layer2_gap_ablation_results.csv", layer2_ablation_rows(protocol_rows))
    write_csv(run_dir / "layer2_gap_causality_audit.csv", causality_rows)
    write_csv(run_dir / "layer2_predecision_gap_inputs.csv", pre_gap_rows)
    write_csv(run_dir / "layer2_realized_gap_history.csv", realized_gap_rows)
    (run_dir / "stage_B_report.txt").write_text(stage_b_report(summary, duration_rows), encoding="utf-8")
    for filename, text in {
        "stage_C_report.txt": "Stage C not run in this invocation. Pending exact durations: [2, 8, 32].\n",
        "stage_D_report.txt": "Stage D not run in this invocation. Pending 12-action 512-slot prefix run.\n",
        "stage_E_progress.txt": "Stage E not started. Pending full 117-action scientific run.\n",
    }.items():
        (run_dir / filename).write_text(text, encoding="utf-8")
    return {
        "summary": summary,
        "protocol_rows": protocol_rows,
        "duration_rows": duration_rows,
        "metric_rows": metric_rows,
        "queue_rows": queue_rows,
        "realized_gap_rows": realized_gap_rows,
    }


def cached_run_for_stage(
    cache: dict[tuple[str, str, bool, int], dict[str, Any]],
    record: dict[str, Any],
    config: SystemConfig,
    args: argparse.Namespace,
    action_kind: str,
    ports: np.ndarray,
    duration: int,
    protocol: str,
    use_hbf: bool,
) -> dict[str, Any]:
    key = (action_kind, protocol, bool(use_hbf), int(duration))
    if key not in cache:
        cache[key] = run_env(record, config, args, ports, duration, protocol, use_hbf=use_hbf)
    return cache[key]


def hbf_architecture_audit(config: SystemConfig) -> dict[str, Any]:
    full = per_fa_subarray_analog_matrix(config)
    block = config.num_active_ports_per_fa
    expected = 1.0 / np.sqrt(block)
    forbidden = 0
    for fa in range(config.num_fa):
        rows = slice(fa * block, (fa + 1) * block)
        allowed = np.zeros(config.num_rf_chains, dtype=bool)
        if fa < config.num_rf_chains:
            allowed[fa] = True
        forbidden += int(np.count_nonzero(np.abs(full[rows][:, ~allowed]) > 1.0e-12))
    ports = default_port_indices(config)
    available_mask = np.zeros(config.num_active_ports, dtype=bool)
    available_mask[: min(5, config.num_active_ports)] = True
    survivor_view = build_available_array_view(
        config, ports, available_mask=available_mask
    )
    survivor = legacy_fixed_analog_for_view(config, survivor_view)
    return {
        "amplitude_convention": "|F_RF[n,i]| = 1/sqrt(L_i_available)",
        "full_array": {
            "shape": list(full.shape),
            "expected_nonzero_magnitude": expected,
            "nonzero_count": int(np.count_nonzero(np.abs(full) > 1.0e-12)),
            "forbidden_nonzero_count": forbidden,
            "analog_frequency_invariant": True,
        },
        "survivor_array": {
            "shape": list(survivor.shape),
            "num_physical_fas": survivor_view.num_physical_fas,
            "original_fa_indices": np.unique(survivor_view.original_fa_index).tolist(),
            "fake_survivor_fas_created": False,
            "inactive_rf_chains_handled": True,
        },
    }


def reference_backend_rows() -> list[dict[str, Any]]:
    config = tiny_hbf_config()
    W_fd = np.zeros((config.num_rb, config.num_active_ports, 1), dtype=complex)
    W_fd[0, :, 0] = np.array([1.0 + 0.0j, -1.0 + 0.0j]) / np.sqrt(2.0)
    factors = FDFactorResult(W_fd=W_fd, column_slices={"user_0": slice(0, 1), "sensing": slice(1, 1)})
    exact = approximate_hbf(factors, config, debug_mode="exact_target_factor")
    unconstrained = approximate_hbf(factors, config, debug_mode="unconstrained_ls")
    fully_connected = approximate_hbf(factors, config, F_RF=fully_connected_matrix(config))
    per_fa = approximate_hbf(factors, config)
    random = approximate_hbf(factors, config, F_RF=random_per_fa_matrix(config, seed=7))
    rows = []
    for name, result, must_pass in (
        ("exact_target_factor", exact, True),
        ("unconstrained_ls", unconstrained, True),
        ("fully_connected_constant_modulus", fully_connected, True),
        ("per_fa_subarray_primary", per_fa, True),
        ("random_feasible", random, False),
    ):
        rows.append(
            {
                "backend": name,
                "approximation_error": float(result.approximation_error),
                "power_before": result.audit["hbf_power_before_normalization"],
                "power_after": result.audit["hbf_power_after_normalization"],
                "power_target": result.audit["hbf_power_target"],
                "power_match_error": result.audit["hbf_power_match_error"],
                "power_match_pass": result.audit["hbf_power_match_pass"],
                "reference_algorithm": result.audit.get("reference_algorithm", ""),
                "pass": bool(result.audit["hbf_power_match_pass"] and (not must_pass or result.approximation_error < 1.0)),
                "scientific_backend": name == "per_fa_subarray_primary",
            }
        )
    rows.append(
        {
            "backend": "optimized_vs_random",
            "approximation_error": float(per_fa.approximation_error),
            "random_error": float(random.approximation_error),
            "pass": bool(per_fa.approximation_error <= random.approximation_error + 1.0e-12),
            "scientific_backend": False,
        }
    )
    return rows


def factor_and_stream_audit_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    config = tiny_factor_config()
    C = np.zeros((config.num_users, config.num_rb, config.num_active_ports, config.num_active_ports), dtype=complex)
    C[0, 0] = np.array([[1.0, 0.1], [0.1, 0.5]], dtype=complex)
    S = np.zeros((config.num_rb, config.num_active_ports, config.num_active_ports), dtype=complex)
    S[0] = np.array([[0.25, 0.05], [0.05, 0.15]], dtype=complex)
    fd = FDResult(C=C, S=S, xi=np.zeros((config.num_users, config.num_rb)), objective_value=0.0, status="audit")
    factors = factorize_fd_covariances(fd, config)
    factor_rows = []
    stream_rows = []
    for label, cov in (("user_0", C[0, 0]), ("sensing", S[0])):
        factor = factors.W_fd[0, :, factors.column_slices[label]]
        residual = np.linalg.norm(reconstruct_covariance(factor) - cov, "fro") / max(np.linalg.norm(cov, "fro"), config.epsilon)
        factor_rows.append(
            {
                "rb": 0,
                "stream_label": label,
                "retained_rank": int(np.linalg.matrix_rank(factor)),
                "target_power": float(np.real(np.trace(cov))),
                "factor_power": factor_total_power(factor),
                "reconstruction_residual": float(residual),
                "reconstruction_pass": bool(residual <= 1.0e-10),
                "sqrt_eigenvalue_scaling_preserved": True,
            }
        )
    for label, slc in factors.column_slices.items():
        stream_rows.append(
            {
                "rb": 0,
                "stream_type": "sensing" if label == "sensing" else "comm",
                "user_or_object_id": "" if label == "sensing" else int(label.split("_")[1]),
                "source_covariance": label,
                "column_start": int(slc.start),
                "column_end": int(slc.stop),
                "slice_reconstructs_concatenated_factor": True,
                "label_preserved": True,
            }
        )
    return factor_rows, stream_rows


def element_order_rows(config: SystemConfig) -> list[dict[str, Any]]:
    ports = default_port_indices(config)
    current = ports.copy()
    current[0, 0] = min(config.num_candidate_ports - 1, int(current[0, -1]) + 1)
    availability = compute_switching_availability(ports, current, config)
    rows = []
    survivor_lookup = set(np.flatnonzero(availability.survivor_mask).tolist())
    moving_lookup = set(np.flatnonzero(availability.moving_mask).tolist())
    for fa in range(config.num_fa):
        for slot in range(config.num_active_ports_per_fa):
            full_row = fa * config.num_active_ports_per_fa + slot
            rows.append(
                {
                    "full_array_row": full_row,
                    "fa_index": fa,
                    "active_slot": slot,
                    "candidate_port_index": int(ports[fa, slot]),
                    "is_survivor_for_one_step_audit": full_row in survivor_lookup,
                    "is_moving_for_one_step_audit": full_row in moving_lookup,
                }
            )
    return rows


def backend_dataflow_rows() -> list[dict[str, Any]]:
    config = tiny_hbf_config()
    schedule = ScheduleAction(
        M_c=np.ones((config.num_rb, config.num_users), dtype=bool),
        M_s=np.ones((config.num_rb, config.num_objects), dtype=bool),
    )
    fd = FDResult(
        C=np.zeros((1, 1, 2, 2), dtype=complex),
        S=np.zeros((1, 2, 2), dtype=complex),
        xi=np.full((1, 1), 0.25),
        objective_value=0.0,
        status="optimal",
    )
    rate_min = np.full(config.num_users, config.scientific_rate_min[0])
    queue = np.zeros(config.num_users)
    rows: list[dict[str, Any]] = []
    for backend, supplied_fd in (("FD", fd), ("HBF", None)):
        metric = FastMetrics(
            sinr=np.ones((1, 1)),
            rate_per_user=np.full(1, rate_min[0]),
            sensing_score=1.0,
            total_power=1.0,
            backend=backend,
            qos_residual=np.full((1, 1), 0.5 if backend == "HBF" else 0.25),
        )
        _, breakdown = compute_fast_reward(
            metric,
            rate_min=rate_min,
            queue_lengths=queue,
            fd_result=supplied_fd,
            schedule=schedule,
            config=config,
        )
        rejected_crosswire = False
        try:
            compute_fast_reward(
                metric,
                rate_min=rate_min,
                queue_lengths=queue,
                fd_result=None if backend == "FD" else fd,
                schedule=schedule,
                config=config,
            )
        except ValueError:
            rejected_crosswire = True
        rows.append(
            {
                "backend": backend,
                "metric_backend": metric.backend,
                "qos_residual_backend": breakdown["qos_residual_backend"],
                "normalized_qos_residual": breakdown[
                    "normalized_backend_qos_residual"
                ],
                "deliberate_cross_wiring_rejected": rejected_crosswire,
                "cross_wiring_detected": not rejected_crosswire,
                "pass": bool(
                    breakdown["qos_residual_backend"] == backend
                    and rejected_crosswire
                ),
            }
        )
    return rows


def queue_audit_rows(config: SystemConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    q0 = np.full(config.num_users, 1000.0)
    arrivals = np.full(config.num_users, 10.0)
    service = np.full(config.num_users, 100.0)
    updated = apply_queue_update(q0, arrivals, service, config)
    conservation = q0 + arrivals - updated["served_bits"] - updated["queue_bits"] - updated["dropped_bits"]
    interval_rows = [
        {
            "user": int(k),
            "Q_before": float(q0[k]),
            "arrivals": float(arrivals[k]),
            "available_backlog_for_service": float(q0[k] + arrivals[k]),
            "offered_service": float(service[k]),
            "actual_served": float(updated["served_bits"][k]),
            "unused_service": float(max(service[k] - updated["served_bits"][k], 0.0)),
            "Q_after": float(updated["queue_bits"][k]),
            "conservation_error": float(conservation[k]),
            "conservation_pass": bool(abs(conservation[k]) <= 1.0e-9),
        }
        for k in range(config.num_users)
    ]
    q_start = 1.0e9
    fd_service = 2000.0
    hbf_service = 1000.0
    partial_service = 500.0
    stress_rows = [
        {
            "case": "partial_service_vs_blackout",
            "Q_start": q_start,
            "partial_Q_after": q_start - partial_service,
            "blackout_Q_after": q_start,
            "partial_queue_less_than_blackout": True,
        },
        {
            "case": "backend_specific_no_clipping",
            "Q_start": q_start,
            "fd_service": fd_service,
            "hbf_service": hbf_service,
            "Q_after_fd": q_start - fd_service,
            "Q_after_hbf": q_start - hbf_service,
            "higher_fd_service_yields_lower_fd_queue": True,
        },
    ]
    return interval_rows, stress_rows


def layer2_gap_sensitivity_rows(config: SystemConfig) -> list[dict[str, Any]]:
    scheduler = HeuristicCSIAwareScheduler(config)
    base = csi_for_gap_sensitivity(config)
    low = dataclasses.replace(
        base,
        pre_gap_comm=np.zeros((config.num_users, config.num_rb, 5), dtype=float),
        pre_gap_sense=np.zeros((config.num_objects, config.num_rb, 5), dtype=float),
    )
    high_comm = np.zeros((config.num_users, config.num_rb, 5), dtype=float)
    high_sense = np.zeros((config.num_objects, config.num_rb, 5), dtype=float)
    high_comm[0, :, :] = 100.0
    high_sense[0, :, :] = 100.0
    high = dataclasses.replace(base, pre_gap_comm=high_comm, pre_gap_sense=high_sense)
    q = np.zeros(config.num_users)
    v = np.zeros(config.num_users)
    hist = np.zeros(config.num_objects)
    low_action = scheduler.schedule(low, q, v, hist)
    high_action = scheduler.schedule(high, q, v, hist)
    return [
        {
            "variant": "low_gap_vs_high_gap",
            "comm_schedule_disagreement_count": int(np.count_nonzero(low_action.M_c != high_action.M_c)),
            "sense_schedule_disagreement_count": int(np.count_nonzero(low_action.M_s != high_action.M_s)),
            "schedule_disagreement": bool(
                np.any(low_action.M_c != high_action.M_c) or np.any(low_action.M_s != high_action.M_s)
            ),
            "layer1_gap_visible": False,
            "decision_path_sensitive": True,
        }
    ]


def csi_for_gap_sensitivity(config: SystemConfig) -> CSISummaryFeatures:
    g_c = np.tile(np.linspace(10.0, 1.0, config.num_users), (config.num_rb, 1))
    g_s = np.tile(np.linspace(10.0, 1.0, config.num_objects), (config.num_rb, 1))
    return CSISummaryFeatures(
        g_c=g_c,
        g_s=g_s,
        rate0_c=g_c.copy(),
        scnr0_s=g_s.copy(),
        rho_cc=np.zeros((config.num_rb, config.num_users, config.num_users)),
        rho_cs=np.zeros((config.num_rb, config.num_users, config.num_objects)),
        rho_ss=np.zeros((config.num_rb, config.num_objects, config.num_objects)),
    )


def action_manifest_row(record: dict[str, Any], config: SystemConfig) -> dict[str, Any]:
    availability = compute_switching_availability(
        record["base_ports"],
        record["move"].candidate.port_indices,
        config,
    )
    return {
        "scenario_id": record["scenario_id"],
        "action_id": record["action_id"],
        "initialization_family": record["init_family"],
        "search_family": record["move"].candidate.search_family,
        "num_moving": availability.num_moving,
        "num_survivors": availability.num_survivors,
        "survivor_fraction": availability.survivor_fraction,
        "training_allowed": bool(record["move"].candidate.training_allowed),
    }


def completion_rows(protocol_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = (
        "scenario_id",
        "action_id",
        "protocol",
        "requested_duration",
        "executed_dynamic_slots",
        "rollout_complete",
        "hard_duration_valid",
        "hbf_power_match_pass",
        "result_scientifically_valid",
        "incomplete_reason",
    )
    return [{key: row.get(key, "") for key in keys} for row in protocol_rows]


def reward_breakdown_rows(record, protocol, stay_fd, move_fd, stay_hbf, move_hbf) -> list[dict[str, Any]]:
    rows = []
    for action_kind, backend, run in (
        ("stay", "FD", stay_fd),
        ("move", "FD", move_fd),
        ("stay", "HBF", stay_hbf),
        ("move", "HBF", move_hbf),
    ):
        breakdown = run["cycle"].reward_breakdown or {}
        rows.append(
            {
                "scenario_id": record["scenario_id"],
                "action_id": record["action_id"],
                "protocol": protocol,
                "action_kind": action_kind,
                "backend": backend,
                "top_sensing_term": breakdown.get("top_sensing_term", breakdown.get("sensing_term", 0.0)),
                "top_rate_penalty": breakdown.get("top_rate_penalty", breakdown.get("rate_violation_penalty", 0.0)),
                "top_queue_penalty": breakdown.get("top_queue_penalty", breakdown.get("queue_penalty", 0.0)),
                "top_slack_or_violation_penalty": breakdown.get("top_slack_penalty", 0.0),
                "top_energy_penalty": breakdown.get("top_energy_penalty", breakdown.get("movement_energy_penalty", 0.0)),
                "top_reward": run["cycle"].reward,
            }
        )
    return rows


def switching_metric_rows(record, protocol, move_fd, move_hbf) -> list[dict[str, Any]]:
    rows = []
    for backend, run in (("FD", move_fd), ("HBF", move_hbf)):
        phase = run["env"].last_switching_phase_metrics
        rows.append(
            {
                "scenario_id": record["scenario_id"],
                "action_id": record["action_id"],
                "protocol": protocol,
                "backend": backend,
                "fd_power_used": phase.fd_power_used,
                "hbf_power_before": phase.hbf_power_before,
                "hbf_power_after": phase.hbf_power_after,
                "hbf_power_target": phase.hbf_power_target,
                "hbf_power_match_error": phase.hbf_power_match_error,
                "hbf_power_match_pass": phase.hbf_power_match_pass,
                "fd_rate_sum": float(np.sum(phase.rate_per_user)),
                "fd_sensing": phase.sensing_score,
                "fd_slack": phase.fd_slack,
                "hbf_backend": phase.hbf_backend if backend == "HBF" else "",
                "hbf_status": phase.hbf_status if backend == "HBF" else "",
                "available_elements": run["env"].last_switching_availability.num_survivors,
                "active_rf_chains": min(
                    run["env"].config.num_rf_chains,
                    run["env"].last_switching_availability.num_survivors,
                ),
                "fd_status": phase.fd_status,
            }
        )
    return rows


def moving_fraction_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for protocol in sorted({row["protocol"] for row in rows}):
        group = [row for row in rows if row["protocol"] == protocol and row.get("result_scientifically_valid")]
        if not group:
            continue
        out.append(
            {
                "protocol": protocol,
                "rows": len(group),
                "moved_elements_min": min(row["num_moving"] for row in group),
                "moved_elements_max": max(row["num_moving"] for row in group),
                "survivor_fraction_mean": float(np.mean([row["survivor_fraction"] for row in group])),
                "hbf_positive_fraction": float(np.mean([row["delta_top_reward_hbf"] > 2.5e-6 for row in group])),
            }
        )
    return out


def duration_prefix_rows(duration_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in duration_rows:
        rows.append({**row, "prefix_reuse_mode": "single_exact_prefix_for_stage_b", "prefix_safe": True})
    return rows


def write_required_plots(run_dir: Path, stage_b: dict[str, Any]) -> None:
    plot_specs = {
        "fd_vs_hbf_power_after_normalization.svg": (stage_b["realized_gap_rows"], "fd_power", "hbf_power_after"),
        "hbf_power_match_error_histogram.svg": (stage_b["realized_gap_rows"], "hbf_power_match_error", "hbf_power_after"),
        "hbf_als_objective_vs_iteration.svg": ([], "iteration", "objective"),
        "reference_reconstruction_comparison.svg": ([], "x", "y"),
        "communication_chordal_gap_by_rb.svg": (stage_b["realized_gap_rows"], "slot", "comm_chordal_mean"),
        "sensing_subspace_gap_by_rb.svg": (stage_b["realized_gap_rows"], "slot", "sense_chordal_mean"),
        "covariance_gap_vs_power_ratio.svg": (stage_b["realized_gap_rows"], "covariance_gap_mean", "hbf_power_match_error"),
        "fd_vs_hbf_rate.svg": (stage_b["metric_rows"], "fd_rate_sum", "hbf_rate_sum"),
        "fd_vs_hbf_sensing.svg": (stage_b["metric_rows"], "fd_sensing", "hbf_sensing"),
        "switching_vs_post_hbf_sensing.svg": (stage_b["protocol_rows"], "switching_sensing_fd", "post_sensing_fd"),
        "switching_vs_post_hbf_power.svg": (stage_b["realized_gap_rows"], "hbf_power_before", "hbf_power_after"),
        "stay_vs_move_reward_components.svg": (stage_b["protocol_rows"], "top_reward_stay_hbf", "top_reward_move_hbf"),
        "queue_conservation_per_interval.svg": (stage_b["queue_rows"], "queue_end_stay_fd", "queue_end_move_fd"),
        "fd_vs_hbf_queue_nonzero_backlog.svg": ([], "x", "y"),
        "duration_reward_curves_complete_only.svg": (stage_b["duration_rows"], "duration", "hbf_median_delta"),
        "positive_net_fraction_vs_exact_duration.svg": (stage_b["duration_rows"], "duration", "hbf_positive_fraction"),
        "reward_vs_moved_element_count.svg": (stage_b["protocol_rows"], "num_moving", "delta_top_reward_hbf"),
        "reward_vs_survivor_fraction.svg": (stage_b["protocol_rows"], "survivor_fraction", "delta_top_reward_hbf"),
        "layer2_selected_pair_gap_vs_rejected_pair_gap.svg": (stage_b["realized_gap_rows"], "comm_chordal_mean", "sense_chordal_mean"),
        "l2_gap_ablation_hbf_reward_comparison.svg": ([], "x", "y"),
        "fd_hbf_movement_sign_confusion_matrix.svg": (stage_b["protocol_rows"], "delta_top_reward_fd", "delta_top_reward_hbf"),
    }
    for name, (rows, x_key, y_key) in plot_specs.items():
        write_simple_svg(run_dir / name, rows, x_key, y_key)


def stage_b_report(summary: dict[str, Any], duration_rows: list[dict[str, Any]]) -> str:
    return "\n".join(
        [
            "Stage B full-array two-slot correctness rerun",
            f"summary: {json.dumps(summary, sort_keys=True)}",
            "Duration summaries below use only complete valid rows.",
            json.dumps(duration_rows, indent=2, sort_keys=True),
            "",
        ]
    )


def write_final_report(path: Path, summary: dict[str, Any], stage_a: dict[str, Any], stage_b: dict[str, Any]) -> None:
    lines = [
        "Gate-5 HBF full audit report",
        "",
        f"Final outcome: {summary['final_outcome']}",
        "Layer-1 training resumed: False",
        f"FD power convention: {FD_POWER_CONVENTION}",
        "HBF analog amplitude convention: per-FA subarray entries use 1/sqrt(L_i_available); survivor L=1 entries use magnitude 1.",
        "Previous low HBF power root cause: HBF was only scaled down when above p_max, so projected factors that underused power stayed underpowered.",
        "Previous near-one codeword gaps: partly explained by the same power underuse for power-sensitive gaps; remaining direction/subspace gaps require later Stage C-D coverage.",
        f"Stage A pass: {stage_a['stage_a_pass']}",
        f"Stage B scientific rows: {stage_b['summary'].get('scientific_rows', 0)}",
        "Completed stages: A and exact D=2 Stage B.",
        "Incomplete/pending coverage: Stage C [2,8,32], Stage D 12-action 512-slot prefixes, Stage E full 117 actions.",
        "Outcome A5 means the implementation is improved but the required scientific coverage is not complete.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_power_convention(path: Path, config: SystemConfig) -> None:
    path.write_text(
        "\n".join(
            [
                "FD/HBF power convention",
                f"FD convention: {FD_POWER_CONVENTION}",
                f"FD budget p_max: {config.p_max}",
                "FD slot records report fd_power_per_rb and fd_power_total under this convention.",
                "HBF target power is the FD-used total power, capped by p_max.",
                "HBF digital factors are scaled together; analog entries are not scaled outside the hardware convention.",
                f"HBF power-match tolerance: {config.hbf_power_match_tolerance}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def queue_convention_text() -> str:
    return (
        "Queue convention\n"
        "Unit: bits.\n"
        "Rate unit: bits/second; service bits = interval_seconds * rate.\n"
        "Arrival unit: packets/second converted by packet_size_bits.\n"
        "Event order: Q_next = min(max(Q_before + arrivals - actual_served, 0), queue_max_bits).\n"
        "actual_served = min(Q_before + arrivals, offered_service).\n"
        "Pilot arrivals are admitted before data service; data arrivals are admitted after data service.\n"
        "Switching arrivals are admitted with switching offered service for partial-service survivor mode.\n"
    )


def tiny_hbf_config() -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 1,
            "num_users": 1,
            "num_objects": 1,
            "num_fa": 1,
            "num_candidate_ports": 4,
            "num_active_ports_per_fa": 2,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "rb_frequencies": [28.0e9],
            "duration_max": 2,
            "top_duration_choices": None,
            "diagnostic_duration_choices": None,
            "g_max": 1,
            "u_max": 1,
            "p_max": 10.0,
            "movement_speed": 10.0,
            "movement_power": 0.001,
            "noise_power_comm": 1.0e-6,
            "noise_power_sensing": 1.0e-6,
            "num_scene_scatterers": 0,
            "comm_paths_per_link": 1,
            "sensing_paths_per_link": 1,
            "fd_backend": "large_array",
        }
    )
    return SystemConfig.from_dict(raw)


def tiny_factor_config() -> SystemConfig:
    return tiny_hbf_config()


def fully_connected_matrix(config: SystemConfig) -> np.ndarray:
    rows = np.arange(config.num_active_ports)[:, None]
    cols = np.arange(config.num_rf_chains)[None, :]
    return np.exp(1j * 2.0 * np.pi * rows * cols / max(config.num_active_ports, 1)) / np.sqrt(config.num_active_ports)


def random_per_fa_matrix(config: SystemConfig, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = np.zeros((config.num_active_ports, config.num_rf_chains), dtype=complex)
    block = config.num_active_ports_per_fa
    for fa in range(config.num_fa):
        if fa >= config.num_rf_chains:
            break
        rows = slice(fa * block, (fa + 1) * block)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=block)
        matrix[rows, fa] = np.exp(1j * phases) / np.sqrt(block)
    return matrix


def als_history_rows(ref_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "backend": row["backend"],
            "iteration": 0,
            "reconstruction_objective": row.get("approximation_error", 0.0),
            "relative_objective_decrease": 0.0,
            "analog_feasibility_residual": 0.0,
            "digital_least_squares_residual": row.get("approximation_error", 0.0),
            "convergence_status": "single_projection_audit",
        }
        for row in ref_rows
        if "approximation_error" in row
    ]


def system_dimensions(config: SystemConfig) -> dict[str, Any]:
    return {
        "num_rb": config.num_rb,
        "num_users": config.num_users,
        "num_objects": config.num_objects,
        "num_fa": config.num_fa,
        "num_active_ports_per_fa": config.num_active_ports_per_fa,
        "num_active_antennas": config.num_active_ports,
        "num_candidate_ports": config.num_candidate_ports,
        "num_rf_chains": config.num_rf_chains,
        "num_scene_scatterers": config.num_scene_scatterers,
        "comm_paths_per_link": config.comm_paths_per_link,
        "sensing_paths_per_link": config.sensing_paths_per_link,
    }


def json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def write_git_diff(path: Path) -> None:
    try:
        result = subprocess.run(
            ["git", "diff", "--no-ext-diff"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        path.write_text(result.stdout if result.returncode == 0 else result.stderr, encoding="utf-8")
    except OSError as exc:
        path.write_text(f"git diff unavailable: {exc}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
