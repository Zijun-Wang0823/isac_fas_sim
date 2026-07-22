from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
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
    _stay_action,
    _validate_saved_assignments,
)
from policies.csi_aware_scheduler import QueueAwareOrthogonalJointScheduler
from core.metrics import compute_fast_reward
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers.covariance_factor import factorize_fd_covariances_compact
from solvers.hbf_als import approximate_hbf
from solvers.hbf_analog_refinement import (
    A0_MODE,
    A1_MODE,
    A2_MODE,
    AnalogDesignConfig,
    analog_algorithm_hash,
    classify_analog_loss,
    compute_analog_subspace_metrics,
)
from solvers.hbf_analog_optimizer import fit_analog_candidate
from solvers.hbf_analog_selection import (
    communication_feasibility_screen,
    select_metric_based_candidate,
    select_oracle_candidate,
    selector_regret,
)
from solvers.hbf_communication_preservation import (
    default_qos_aware_hbf_config,
    full_covariance_sensing_first_hbf_config,
    hbf_mode_config,
)
from solvers.hbf_hardware import (
    HBFAnalogParameters,
    HBFHardwareConfig,
    build_available_array_view,
)
from solvers.power_accounting import target_power_for_hbf
from diagnostics.qos_aware_hbf_diagnostic import _stage2_solver_metadata
from train.continuous_stage1_common import (
    SCENARIO9_SEED,
    load_continuous_stage1_config,
)
from train.stage1_common import config_hash, make_stage1_scenario


ROOT = Path(__file__).resolve().parents[1]
BASELINE_TIER1 = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260716_m4_numerical_fix_tier1"
    / "tier1"
)
SOURCE_CSV = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260715_rate_decomposition_and_calibration"
    / "power_consistent_user_rate_feasibility_results.csv"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260718_m4_analog_refinement"
    / "diagnostics"
)
M3_MODE = "fixed_direction_rank_one_communication_repair"
M4_MODE = "fixed_analog_full_covariance_sensing_first"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grouped-TTD analog-subspace refinement diagnostic"
    )
    parser.add_argument("--baseline-tier1", type=Path, default=BASELINE_TIER1)
    parser.add_argument("--source-csv", type=Path, default=SOURCE_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--stage",
        choices=("manifest", "a0_diagnostics", "screen"),
        default="manifest",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "manifest":
        output = args.output_dir / "analog_subspace_low_retention_manifest.json"
        write_low_retention_manifest(args.baseline_tier1, args.source_csv, output)
        print(output)
    elif args.stage == "a0_diagnostics":
        outputs = run_a0_subspace_diagnostics(
            args.baseline_tier1, args.source_csv, args.output_dir
        )
        for output in outputs:
            print(output)
    elif args.stage == "screen":
        output = run_declared_candidate_screening(
            args.baseline_tier1, args.source_csv, args.output_dir.parent
        )
        print(output)


def write_low_retention_manifest(
    baseline_tier1: Path,
    source_csv: Path,
    output_path: Path,
) -> dict[str, Any]:
    full_path = baseline_tier1 / "hbf_mode_comparison_full.json"
    records = json.loads(full_path.read_text(encoding="utf-8"))
    with source_csv.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    manifest = build_low_retention_manifest(records, source_rows)
    manifest["source_artifacts"] = {
        "baseline_tier1": str(baseline_tier1),
        "full_json": str(full_path),
        "full_json_sha256": _file_hash(full_path),
        "source_csv": str(source_csv),
        "source_csv_sha256": _file_hash(source_csv),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(_jsonable(manifest), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return manifest


def run_a0_subspace_diagnostics(
    baseline_tier1: Path,
    source_csv: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    started = time.perf_counter()
    full_path = baseline_tier1 / "hbf_mode_comparison_full.json"
    records = json.loads(full_path.read_text(encoding="utf-8"))
    with source_csv.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    source_by_key = {_source_key(row): row for row in source_rows}
    config = load_continuous_stage1_config(seed=SCENARIO9_SEED)
    if config_hash(config) != EXPECTED_CONFIG_HASH:
        raise RuntimeError("continuous physical config hash changed")
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    snapshots: dict[tuple[str, int], tuple[Any, dict[str, Any], str]] = {}
    a0_algorithm = AnalogDesignConfig(
        mode=A0_MODE,
        analog_iteration_count=config.hbf_max_iterations,
        random_seed=config.random_seed,
    )
    preservation = hbf_mode_config("channel_aware")
    entries: list[dict[str, Any]] = []

    for case_index, baseline_record in enumerate(records):
        case = baseline_record["case"]
        source = source_by_key[_case_key(case)]
        snapshot_key = (case["placement_mode"], int(case["trajectory_offset"]))
        if snapshot_key not in snapshots:
            snapshots[snapshot_key] = _build_legacy_snapshot(
                config,
                scenario,
                snapshot_key[0],
                snapshot_key[1],
                2,
            )
        env, snapshot, current_hash = snapshots[snapshot_key]
        legacy_scheduler, legacy_qos = _legacy_scheduler_configs()
        base = QueueAwareOrthogonalJointScheduler(
            config,
            scheduler_config=legacy_scheduler,
            qos_config=legacy_qos,
        )
        env.scheduler = base
        env.restore_full_snapshot(snapshot)
        forced = ForcedUserRBCountScheduler(
            config,
            int(source["user_index"]),
            int(source["assigned_rb_count"]),
            base_state=env.scheduler.state_dict(),
            scheduler_config=legacy_scheduler,
            qos_config=legacy_qos,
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
        env.step_top(_stay_action(config, 2))
        _validate_saved_assignments(env.last_fast_records, source, config)
        view = build_available_array_view(
            config,
            continuous_positions_meters=env.current_positions_meters,
        )
        baseline_m4 = baseline_record["modes"][M4_MODE]["intervals"]
        for interval_index, record in enumerate(env.last_fast_records):
            gap = realized_hbf_gap_and_metrics(
                record["channel"],
                record["fd_result"],
                record["schedule"],
                config,
                available_array_view=view,
                hbf_preservation_config=preservation,
                qos_target_bps=env.frozen_qos_target_bps,
                gamma_min=env.gamma_min,
                sensing_weights=np.ones(
                    (config.num_objects, config.num_rb), dtype=float
                ),
            )
            hbf = gap.hbf_result
            baseline_interval = baseline_m4[interval_index]
            legacy_tensor_hash = hashlib.sha256(
                np.ascontiguousarray(hbf.F_RF_by_rb).view(np.uint8)
            ).hexdigest()
            expected_hash = str(baseline_interval["m4_analog_hash"])
            if legacy_tensor_hash != expected_hash:
                raise AssertionError(
                    "A0 analog state does not reproduce baseline M4 analog hash: "
                    f"case={_case_key(case)}, interval={interval_index}, "
                    f"expected={expected_hash}, actual={legacy_tensor_hash}"
                )
            metrics = compute_analog_subspace_metrics(
                hbf.F_RF_by_rb,
                record["channel"],
                record["fd_result"],
                record["schedule"],
                sensing_weights=np.ones(
                    (config.num_objects, config.num_rb), dtype=float
                ),
                pseudoinverse_rcond=a0_algorithm.pseudoinverse_rcond,
                epsilon=a0_algorithm.epsilon,
            )
            metrics.pop("projectors")
            classification = classify_analog_loss(
                metrics,
                fd_sensing=float(baseline_interval["fd_upper_sensing_utility"]),
                m4_raw_sensing=float(
                    baseline_interval["raw_covariance_sensing_utility"]
                ),
                m4_factorized_sensing=float(
                    baseline_interval["factorized_hbf_sensing_utility"]
                ),
                total_power_w=float(config.p_max),
            )
            users_by_rb = np.argmax(record["schedule"].M_c, axis=1)
            objects_by_rb = np.argmax(record["schedule"].M_s, axis=1)
            entries.append(
                {
                    "case_index": int(case_index),
                    "case_identity": {**case, "interval": int(interval_index)},
                    "snapshot_pickle_hash": current_hash,
                    "schedule_user_per_rb": users_by_rb,
                    "sensing_object_per_rb": objects_by_rb,
                    "m4_over_fd_sensing": float(
                        baseline_interval["sensing_utility"]
                        / max(
                            float(baseline_interval["fd_upper_sensing_utility"]),
                            1.0e-15,
                        )
                    ),
                    "fd_sensing_utility": float(
                        baseline_interval["fd_upper_sensing_utility"]
                    ),
                    "m4_raw_sensing_utility": float(
                        baseline_interval["raw_covariance_sensing_utility"]
                    ),
                    "m4_factorized_sensing_utility": float(
                        baseline_interval["factorized_hbf_sensing_utility"]
                    ),
                    "a0_baseline_analog_hash": legacy_tensor_hash,
                    "a0_baseline_analog_hash_match": True,
                    "analog_hash_metadata": {
                        key: value
                        for key, value in (hbf.audit or {}).items()
                        if key
                        in {
                            "analog_algorithm_mode",
                            "analog_algorithm_hash",
                            "analog_physical_state_hash",
                            "phase_rad_hash",
                            "delay_s_hash",
                            "group_to_rf_hash",
                            "F_RF_by_rb_hash",
                        }
                    },
                    "subspace_metrics": metrics,
                    "root_cause": classification,
                }
            )
        print(
            f"A0 diagnostics {case_index + 1}/{len(records)} "
            f"{_case_key(case)}",
            flush=True,
        )

    low_entries = [row for row in entries if row["m4_over_fd_sensing"] < 0.70]
    cause_counts: dict[str, int] = {}
    for row in low_entries:
        cause = str(row["root_cause"]["dominant_loss"])
        cause_counts[cause] = cause_counts.get(cause, 0) + 1
    full_report = {
        "schema_version": "a0_analog_subspace_diagnostics_v1",
        "analog_algorithm_mode": A0_MODE,
        "physical_config_hash": config_hash(config),
        "baseline_full_json_sha256": _file_hash(full_path),
        "interval_count": len(entries),
        "all_baseline_analog_hashes_match": all(
            row["a0_baseline_analog_hash_match"] for row in entries
        ),
        "runtime_seconds": float(time.perf_counter() - started),
        "intervals": entries,
    }
    root_report = {
        "schema_version": "a0_low_retention_root_cause_report_v1",
        "low_case_threshold": 0.70,
        "low_interval_count": len(low_entries),
        "dominant_loss_counts": cause_counts,
        "classification_is_diagnostic_not_global_optimality": True,
        "intervals": low_entries,
    }
    full_output = output_dir / "a0_analog_subspace_diagnostics.json"
    root_output = output_dir / "a0_low_retention_root_cause_report.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    full_output.write_text(
        json.dumps(_jsonable(full_report), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    root_output.write_text(
        json.dumps(_jsonable(root_report), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return full_output, root_output


def run_declared_candidate_screening(
    baseline_tier1: Path,
    source_csv: Path,
    run_root: Path,
) -> Path:
    screening_dir = run_root / "screening"
    diagnostics_dir = run_root / "diagnostics"
    grid_path = screening_dir / "declared_search_grid.json"
    selection_path = screening_dir / "selection_rule.json"
    manifest_path = diagnostics_dir / "analog_subspace_low_retention_manifest.json"
    a0_path = diagnostics_dir / "a0_analog_subspace_diagnostics.json"
    for required in (grid_path, selection_path, manifest_path, a0_path):
        if not required.exists():
            raise FileNotFoundError(required)
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    selection_rule = json.loads(selection_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    a0_report = json.loads(a0_path.read_text(encoding="utf-8"))
    baseline_records = json.loads(
        (baseline_tier1 / "hbf_mode_comparison_full.json").read_text(
            encoding="utf-8"
        )
    )
    with source_csv.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    source_by_key = {_source_key(row): row for row in source_rows}
    baseline_by_key = {
        _case_key(record["case"]): record for record in baseline_records
    }
    a0_by_identity = {
        _diagnostic_identity_key(row["case_identity"]): row
        for row in a0_report["intervals"]
    }
    screening_rows = [
        row for row in manifest["intervals"] if row["screening_selected"]
    ]
    if len(screening_rows) != grid["screening_set_rule"]["expected_interval_count"]:
        raise AssertionError("declared screening set size changed")

    config = load_continuous_stage1_config(seed=SCENARIO9_SEED)
    if config_hash(config) != EXPECTED_CONFIG_HASH:
        raise RuntimeError("continuous physical config hash changed")
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    hardware = HBFHardwareConfig.from_system_config(config)
    common = dict(grid["fixed_common_parameters"])
    progress_path = screening_dir / "candidate_results_progress.json"
    progress = (
        json.loads(progress_path.read_text(encoding="utf-8"))
        if progress_path.exists()
        else {
            "schema_version": "analog_candidate_screening_progress_v1",
            "grid_sha256": _file_hash(grid_path),
            "selection_rule_sha256": _file_hash(selection_path),
            "results": [],
        }
    )
    if progress["grid_sha256"] != _file_hash(grid_path):
        raise RuntimeError("declared grid changed after screening began")
    completed = {
        (row["identity_key"], row["candidate_id"]): row
        for row in progress["results"]
    }
    replay_cache: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    snapshot_cache: dict[tuple[str, int], tuple[Any, dict[str, Any], str]] = {}
    total_jobs = len(screening_rows) * len(grid["candidates"])
    finished_jobs = len(completed)

    for manifest_row in screening_rows:
        case = manifest_row["case_identity"]
        case_key = _case_key(case)
        if case_key not in replay_cache:
            source = source_by_key[case_key]
            snapshot_key = (case["placement_mode"], int(case["trajectory_offset"]))
            if snapshot_key not in snapshot_cache:
                snapshot_cache[snapshot_key] = _build_legacy_snapshot(
                    config,
                    scenario,
                    snapshot_key[0],
                    snapshot_key[1],
                    2,
                )
            env, snapshot, current_hash = snapshot_cache[snapshot_key]
            legacy_scheduler, legacy_qos = _legacy_scheduler_configs()
            base = QueueAwareOrthogonalJointScheduler(
                config,
                scheduler_config=legacy_scheduler,
                qos_config=legacy_qos,
            )
            env.scheduler = base
            env.restore_full_snapshot(snapshot)
            forced = ForcedUserRBCountScheduler(
                config,
                int(source["user_index"]),
                int(source["assigned_rb_count"]),
                base_state=env.scheduler.state_dict(),
                scheduler_config=legacy_scheduler,
                qos_config=legacy_qos,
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
            env.step_top(_stay_action(config, 2))
            _validate_saved_assignments(env.last_fast_records, source, config)
            replay_cache[case_key] = {
                "records": list(env.last_fast_records),
                "view": build_available_array_view(
                    config,
                    continuous_positions_meters=env.current_positions_meters,
                ),
                "qos_target_bps": np.asarray(
                    env.frozen_qos_target_bps, dtype=float
                ).copy(),
                "gamma_min": float(env.gamma_min),
                "qos_epsilon_bps": float(env.qos_config.epsilon_bps),
                "snapshot_pickle_hash": current_hash,
            }
        replay = replay_cache[case_key]
        interval_index = int(case["interval"])
        record = replay["records"][interval_index]
        view = replay["view"]
        baseline_interval = baseline_by_key[case_key]["modes"][M4_MODE][
            "intervals"
        ][interval_index]
        factors = factorize_fd_covariances_compact(record["fd_result"], config)
        power_target = target_power_for_hbf(record["fd_result"], config)
        sensing_weights = np.ones(
            (config.num_objects, config.num_rb), dtype=float
        )
        identity_key = _diagnostic_identity_string(case)
        a0_gap = realized_hbf_gap_and_metrics(
            record["channel"],
            record["fd_result"],
            record["schedule"],
            config,
            available_array_view=view,
            hbf_preservation_config=hbf_mode_config("channel_aware"),
            qos_target_bps=replay["qos_target_bps"],
            gamma_min=replay["gamma_min"],
            sensing_weights=sensing_weights,
        )
        a0_hbf = a0_gap.hbf_result
        a0_legacy_hash = hashlib.sha256(
            np.ascontiguousarray(a0_hbf.F_RF_by_rb).view(np.uint8)
        ).hexdigest()
        if a0_legacy_hash != str(baseline_interval["m4_analog_hash"]):
            raise AssertionError("screening A0 warm start differs from baseline")
        a0_parameters = HBFAnalogParameters(
            a0_hbf.phase_rad, a0_hbf.delay_s, a0_hbf.group_to_rf
        )

        for candidate_payload in grid["candidates"]:
            candidate_id = str(candidate_payload["candidate_id"])
            if (identity_key, candidate_id) in completed:
                continue
            candidate_started = time.perf_counter()
            design = _design_config_from_declared_grid(
                common, candidate_payload
            )
            fit = fit_analog_candidate(
                record["fd_result"],
                record["channel"],
                record["schedule"],
                config.rb_frequencies,
                config.carrier_frequency,
                hardware,
                view,
                design,
                sensing_weights=sensing_weights,
                warm_start=a0_parameters,
            )
            metrics = compute_analog_subspace_metrics(
                fit.F_RF_by_rb,
                record["channel"],
                record["fd_result"],
                record["schedule"],
                sensing_weights=sensing_weights,
                pseudoinverse_rcond=design.pseudoinverse_rcond,
                epsilon=design.epsilon,
            )
            metrics_without_projector = dict(metrics)
            metrics_without_projector.pop("projectors")
            objective_key = "a1_total" if design.mode == A1_MODE else "a2_total"
            pre_m4_metrics = _selector_metrics(
                metrics,
                float(fit.objective_components[objective_key]) / config.num_rb,
            )
            m3 = approximate_hbf(
                factors,
                config,
                target_power=power_target,
                available_array_view=view,
                hardware_config=hardware,
                preservation_config=default_qos_aware_hbf_config(),
                schedule=record["schedule"],
                channel=record["channel"],
                qos_target_bps=replay["qos_target_bps"],
                gamma_min=replay["gamma_min"],
                sensing_weights=sensing_weights,
                fd_upper_sensing_utility=float(
                    baseline_interval["fd_upper_sensing_utility"]
                ),
                fd_upper_comparable=bool(
                    baseline_interval["fd_upper_comparable"]
                ),
                analog_design_config=design,
                fixed_analog_parameters=fit.parameters,
            )
            screen = communication_feasibility_screen(
                m3,
                metrics,
                maximum_gram_condition_number=1.0e12,
                catastrophic_comm_projection_threshold=float(
                    selection_rule[
                        "catastrophic_communication_projection_threshold"
                    ]
                ),
            )
            m4_record: dict[str, Any]
            if screen["accepted"]:
                m4_started = time.perf_counter()
                m4_config = full_covariance_sensing_first_hbf_config()
                m4 = approximate_hbf(
                    factors,
                    config,
                    target_power=power_target,
                    available_array_view=view,
                    hardware_config=hardware,
                    preservation_config=m4_config,
                    schedule=record["schedule"],
                    channel=record["channel"],
                    qos_target_bps=replay["qos_target_bps"],
                    gamma_min=replay["gamma_min"],
                    sensing_weights=sensing_weights,
                    fd_upper_sensing_utility=float(
                        baseline_interval["fd_upper_sensing_utility"]
                    ),
                    fd_upper_comparable=bool(
                        baseline_interval["fd_upper_comparable"]
                    ),
                    analog_design_config=design,
                    fixed_analog_parameters=fit.parameters,
                )
                gap = realized_hbf_gap_and_metrics(
                    record["channel"],
                    record["fd_result"],
                    record["schedule"],
                    config,
                    available_array_view=view,
                    hbf_result=m4,
                    hbf_preservation_config=m4_config,
                    qos_target_bps=replay["qos_target_bps"],
                    gamma_min=replay["gamma_min"],
                    sensing_weights=sensing_weights,
                )
                reward, reward_breakdown = compute_fast_reward(
                    gap.hbf_metric,
                    rate_min=replay["qos_target_bps"],
                    queue_lengths=record["queue_ledger"].queue_after,
                    fd_result=None,
                    schedule=record["schedule"],
                    config=config,
                    qos_epsilon_bps=replay["qos_epsilon_bps"],
                )
                m4_audit = m4.audit or {}
                solver_metadata = _stage2_solver_metadata(m4_audit, m4_config)
                factorized_gamma = float(
                    m4_audit.get("factorized_hbf_gamma_fraction", 0.0)
                )
                rate_target_fraction = float(
                    m4_audit.get("active_user_rate_target_fraction", 0.0)
                )
                all_final_gates = bool(
                    m4.status == "ok"
                    and factorized_gamma == 1.0
                    and rate_target_fraction == 1.0
                    and m4_audit.get("m3_certificate_valid", False)
                    and m4_audit.get("physical_power_budget_valid", False)
                    and m4_audit.get(
                        "covariance_factor_power_consistency_valid", False
                    )
                    and m4_audit.get("factorization_valid", False)
                    and np.isfinite(gap.hbf_metric.sensing_score)
                )
                m4_record = {
                    "status": m4.status,
                    "full_covariance_final_status": m4_audit.get(
                        "full_covariance_final_status"
                    ),
                    "all_final_gates_pass": all_final_gates,
                    "sensing_utility": float(gap.hbf_metric.sensing_score),
                    "fd_sensing_utility": float(
                        baseline_interval["fd_upper_sensing_utility"]
                    ),
                    "m4_over_fd_sensing": float(
                        gap.hbf_metric.sensing_score
                        / max(
                            float(baseline_interval["fd_upper_sensing_utility"]),
                            1.0e-15,
                        )
                    ),
                    "rate_per_user_bps": gap.hbf_metric.rate_per_user,
                    "selected_user_rate_bps": float(
                        gap.hbf_metric.rate_per_user[int(case["user_index"])]
                    ),
                    "factorized_gamma_fraction": factorized_gamma,
                    "active_user_rate_target_fraction": rate_target_fraction,
                    "m3_certificate_valid": bool(
                        m4_audit.get("m3_certificate_valid", False)
                    ),
                    "physical_power_budget_valid": bool(
                        m4_audit.get("physical_power_budget_valid", False)
                    ),
                    "covariance_factor_power_consistency_valid": bool(
                        m4_audit.get(
                            "covariance_factor_power_consistency_valid", False
                        )
                    ),
                    "reward": float(reward),
                    "reward_breakdown": reward_breakdown,
                    "reward_reconciliation_error": float(
                        reward - float(reward_breakdown["fast_reward"])
                    ),
                    "runtime_seconds": float(time.perf_counter() - m4_started),
                    "solver_metadata": solver_metadata,
                    "analog_hash_metadata": {
                        key: m4_audit.get(key)
                        for key in (
                            "analog_algorithm_mode",
                            "analog_algorithm_hash",
                            "analog_physical_state_hash",
                            "phase_rad_hash",
                            "delay_s_hash",
                            "group_to_rf_hash",
                            "F_RF_by_rb_hash",
                        )
                    },
                }
            else:
                m4_record = {
                    "status": "not_run_pre_m4_screen_rejected",
                    "all_final_gates_pass": False,
                    "sensing_utility": None,
                    "m4_over_fd_sensing": None,
                    "runtime_seconds": 0.0,
                    "solver_metadata": {},
                }
            result = {
                "identity_key": identity_key,
                "case_identity": case,
                "screening_flags": {
                    "below_0_70": manifest_row["below_0_70"],
                    "below_0_75": manifest_row["below_0_75"],
                    "best_three_control": manifest_row["best_three_control"],
                    "median_control": manifest_row["median_control"],
                },
                "candidate_id": candidate_id,
                "analog_design_config": asdict(design),
                "analog_algorithm_hash": analog_algorithm_hash(design),
                "fit_objective_components": fit.objective_components,
                "fit_audit": fit.audit,
                "pre_m4_metrics": pre_m4_metrics,
                "subspace_metrics": metrics_without_projector,
                "screen": screen,
                "m3": {
                    "status": m3.status,
                    "repair_status": (m3.audit or {}).get("repair_status"),
                    "physical_power_valid": bool(
                        (m3.audit or {}).get("hbf_power_budget_pass", False)
                    ),
                    "gamma_satisfaction_fraction": screen[
                        "m3_gamma_satisfaction_fraction"
                    ],
                },
                "m4": m4_record,
                "total_runtime_seconds": float(
                    time.perf_counter() - candidate_started
                ),
            }
            progress["results"].append(result)
            completed[(identity_key, candidate_id)] = result
            finished_jobs += 1
            progress["completed_jobs"] = finished_jobs
            progress["total_jobs"] = total_jobs
            progress_path.write_text(
                json.dumps(
                    _jsonable(progress), indent=2, sort_keys=True, allow_nan=False
                ),
                encoding="utf-8",
            )
            print(
                f"screen {finished_jobs}/{total_jobs} {identity_key} {candidate_id} "
                f"accepted={screen['accepted']} m4={m4_record['status']}",
                flush=True,
            )

    final = _finalize_screening_report(
        progress["results"],
        screening_rows,
        a0_by_identity,
        baseline_by_key,
        grid,
        selection_rule,
        config,
    )
    output_path = screening_dir / "candidate_results.json"
    output_path.write_text(
        json.dumps(_jsonable(final), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return output_path


def _design_config_from_declared_grid(
    common: dict[str, Any], candidate: dict[str, Any]
) -> AnalogDesignConfig:
    values = {
        key: value
        for key, value in {**common, **candidate}.items()
        if key
        in {
            "mode",
            "alpha_comm",
            "alpha_sense",
            "lambda_projection_sense",
            "lambda_projection_comm",
            "lambda_softmin",
            "beta",
            "analog_iteration_count",
            "robust_reweight_iterations",
            "random_seed",
            "pseudoinverse_rcond",
            "covariance_eigenvalue_absolute_tolerance",
            "covariance_eigenvalue_relative_tolerance",
            "epsilon",
            "hardware_regularization",
        }
    }
    return AnalogDesignConfig(**values)


def _selector_metrics(
    metrics: dict[str, Any], normalized_objective: float
) -> dict[str, float]:
    aggregate = metrics["aggregate"]
    return {
        "normalized_analog_objective": float(normalized_objective),
        "rho_sense_p10": float(aggregate["rho_sense"]["p10"]),
        "rho_comm_p10": float(aggregate["rho_comm"]["p10"]),
        "eta_sense_cov_p10": float(aggregate["eta_sense_cov"]["p10"]),
        "eta_comm_cov_p10": float(aggregate["eta_comm_cov"]["p10"]),
        "rho_lambda_sense_p10": float(
            aggregate["rho_lambda_sense"]["p10"]
        ),
    }


def _finalize_screening_report(
    evaluated_results: list[dict[str, Any]],
    screening_rows: list[dict[str, Any]],
    a0_by_identity: dict[tuple[Any, ...], dict[str, Any]],
    baseline_by_key: dict[tuple[Any, ...], dict[str, Any]],
    grid: dict[str, Any],
    selection_rule: dict[str, Any],
    config: Any,
) -> dict[str, Any]:
    evaluated_by_key = {
        (row["identity_key"], row["candidate_id"]): row
        for row in evaluated_results
    }
    candidate_ids = ["A0_current"] + [
        str(row["candidate_id"]) for row in grid["candidates"]
    ]
    points = []
    for manifest_row in screening_rows:
        case = manifest_row["case_identity"]
        identity_key = _diagnostic_identity_string(case)
        a0_entry = a0_by_identity[_diagnostic_identity_key(case)]
        baseline_interval = baseline_by_key[_case_key(case)]["modes"][M4_MODE][
            "intervals"
        ][int(case["interval"])]
        a0_metrics = a0_entry["subspace_metrics"]
        a0_candidate = {
            "identity_key": identity_key,
            "case_identity": case,
            "candidate_id": "A0_current",
            "analog_algorithm_hash": a0_entry["analog_hash_metadata"].get(
                "analog_algorithm_hash"
            ),
            "pre_m4_metrics": _selector_metrics(
                a0_metrics,
                1.0
                - float(a0_metrics["aggregate"]["eta_total_cov"]["mean"]),
            ),
            "screen": {
                "accepted": True,
                "rejection_reasons": [],
                "source": "verified_baseline_18_of_18_m3_certificate",
            },
            "m4": {
                "status": baseline_interval["hbf_status"],
                "all_final_gates_pass": bool(
                    baseline_interval["hbf_status"] == "ok"
                    and baseline_interval["factorized_hbf_gamma_fraction"] == 1.0
                    and baseline_interval["active_user_rate_target_satisfied"]
                    and baseline_interval["m3_certificate_valid"]
                    and baseline_interval["physical_power_budget_valid"]
                    and baseline_interval[
                        "covariance_factor_power_consistency_valid"
                    ]
                ),
                "sensing_utility": float(baseline_interval["sensing_utility"]),
                "fd_sensing_utility": float(
                    baseline_interval["fd_upper_sensing_utility"]
                ),
                "m4_over_fd_sensing": float(
                    baseline_interval["sensing_utility"]
                    / max(
                        float(baseline_interval["fd_upper_sensing_utility"]),
                        1.0e-15,
                    )
                ),
                "selected_user_rate_bps": float(
                    baseline_interval["hbf_rate_bps"]
                ),
                "factorized_gamma_fraction": float(
                    baseline_interval["factorized_hbf_gamma_fraction"]
                ),
                "reward": float(baseline_interval["fast_reward"]),
                "runtime_seconds": 0.0,
                "solver_metadata": {
                    "selected_stage2_solver": None,
                    "fallback_used": None,
                    "provenance": "not_exported_in_baseline",
                },
            },
            "total_runtime_seconds": 0.0,
        }
        candidates = [a0_candidate]
        for candidate in grid["candidates"]:
            key = (identity_key, str(candidate["candidate_id"]))
            if key not in evaluated_by_key:
                raise AssertionError(f"screening candidate is incomplete: {key}")
            candidates.append(evaluated_by_key[key])
        oracle = select_oracle_candidate(candidates)
        metric_input = [
            {
                "candidate_id": row["candidate_id"],
                "screen": row["screen"],
                "pre_m4_metrics": row["pre_m4_metrics"],
            }
            for row in candidates
        ]
        metric = select_metric_based_candidate(metric_input)
        points.append(
            {
                "identity_key": identity_key,
                "case_identity": case,
                "screening_flags": {
                    "below_0_70": manifest_row["below_0_70"],
                    "below_0_75": manifest_row["below_0_75"],
                    "best_three_control": manifest_row["best_three_control"],
                    "median_control": manifest_row["median_control"],
                },
                "candidates": candidates,
                "oracle_selector": oracle,
                "metric_selector": metric,
                "selector_regret": selector_regret(oracle, metric, candidates),
            }
        )

    aggregate_by_candidate: dict[str, Any] = {}
    for candidate_id in candidate_ids:
        rows = [
            next(
                candidate
                for candidate in point["candidates"]
                if candidate["candidate_id"] == candidate_id
            )
            for point in points
        ]
        valid_m4 = [
            row
            for row in rows
            if row["m4"].get("m4_over_fd_sensing") is not None
        ]
        ratios = np.asarray(
            [row["m4"]["m4_over_fd_sensing"] for row in valid_m4], dtype=float
        )
        rewards = np.asarray(
            [row["m4"]["reward"] for row in valid_m4], dtype=float
        )
        controls = [
            (point, row)
            for point, row in zip(points, rows)
            if not point["screening_flags"]["below_0_75"]
        ]
        control_regression_valid = all(
            float(row["m4"].get("sensing_utility", -np.inf))
            + 1.0e-6
            * max(
                float(
                    next(
                        candidate
                        for candidate in point["candidates"]
                        if candidate["candidate_id"] == "A0_current"
                    )["m4"]["sensing_utility"]
                ),
                1.0,
            )
            >= float(
                next(
                    candidate
                    for candidate in point["candidates"]
                    if candidate["candidate_id"] == "A0_current"
                )["m4"]["sensing_utility"]
            )
            for point, row in controls
        )
        aggregate_by_candidate[candidate_id] = {
            "screening_point_count": len(rows),
            "pre_m4_screen_accept_count": int(
                sum(row["screen"].get("accepted", False) for row in rows)
            ),
            "m4_evaluated_count": len(valid_m4),
            "all_final_gates_pass": bool(
                len(valid_m4) == len(rows)
                and all(row["m4"]["all_final_gates_pass"] for row in rows)
            ),
            "m4_over_fd_sensing_mean": (
                float(np.mean(ratios)) if ratios.size else None
            ),
            "m4_over_fd_sensing_median": (
                float(np.median(ratios)) if ratios.size else None
            ),
            "m4_over_fd_sensing_p10": (
                float(np.quantile(ratios, 0.10)) if ratios.size else None
            ),
            "m4_over_fd_sensing_minimum": (
                float(np.min(ratios)) if ratios.size else None
            ),
            "mean_reward": float(np.mean(rewards)) if rewards.size else None,
            "strong_control_no_regression": bool(control_regression_valid),
            "runtime_seconds": float(
                sum(row.get("total_runtime_seconds", 0.0) for row in rows)
            ),
        }

    non_a0 = [
        (candidate_id, aggregate_by_candidate[candidate_id])
        for candidate_id in candidate_ids
        if candidate_id != "A0_current"
    ]
    hard_valid = [
        (candidate_id, summary)
        for candidate_id, summary in non_a0
        if summary["all_final_gates_pass"]
        and summary["strong_control_no_regression"]
    ]
    target_valid = [
        (candidate_id, summary)
        for candidate_id, summary in hard_valid
        if summary["m4_over_fd_sensing_p10"] >= 0.70
    ]
    selectable = target_valid if target_valid else hard_valid
    if selectable:
        selected_id, selected_summary = min(
            selectable,
            key=lambda value: (
                -value[1]["m4_over_fd_sensing_p10"],
                -value[1]["m4_over_fd_sensing_minimum"],
                -value[1]["mean_reward"],
                value[1]["runtime_seconds"],
                value[0],
            ),
        )
        recommendation = {
            "status": "target_met" if target_valid else "target_not_met",
            "selected_candidate_id": selected_id,
            "selected_summary": selected_summary,
            "a3_required": not bool(target_valid),
        }
    else:
        recommendation = {
            "status": "no_hard_valid_a1_a2_candidate",
            "selected_candidate_id": None,
            "a3_required": True,
        }
    frozen_candidate_id = recommendation.get("selected_candidate_id")
    if frozen_candidate_id is not None:
        for point in points:
            candidates = point["candidates"]
            metric_input = [
                {
                    "candidate_id": row["candidate_id"],
                    "screen": row["screen"],
                    "pre_m4_metrics": row["pre_m4_metrics"],
                }
                for row in candidates
            ]
            point["unfrozen_metric_selector_diagnostic"] = point[
                "metric_selector"
            ]
            point["metric_selector"] = select_metric_based_candidate(
                metric_input,
                frozen_candidate_id=str(frozen_candidate_id),
            )
            point["selector_regret"] = selector_regret(
                point["oracle_selector"],
                point["metric_selector"],
                candidates,
            )
        selection_rule = dict(selection_rule)
        selection_rule["metric_based_candidate_selector"] = {
            **selection_rule["metric_based_candidate_selector"],
            "selection_policy_after_screening": (
                "frozen_configuration_with_pre_m4_feasibility"
            ),
            "frozen_candidate_id": str(frozen_candidate_id),
            "fallback_when_frozen_candidate_fails_pre_m4_screen": (
                "weighted_pre_m4_metric_score"
            ),
        }
    return {
        "schema_version": "declared_analog_candidate_screening_v1",
        "physical_config_hash": config_hash(config),
        "declared_grid": grid,
        "selection_rule": selection_rule,
        "screening_point_count": len(points),
        "points": points,
        "aggregate_by_candidate": aggregate_by_candidate,
        "configuration_recommendation": recommendation,
    }


def _diagnostic_identity_key(identity: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(identity["placement_mode"]),
        int(identity["trajectory_offset"]),
        int(identity["user_index"]),
        int(identity["assigned_rb_count"]),
        int(identity["interval"]),
    )


def _diagnostic_identity_string(identity: dict[str, Any]) -> str:
    return "|".join(str(value) for value in _diagnostic_identity_key(identity))


def build_low_retention_manifest(
    records: list[dict[str, Any]],
    source_rows: list[dict[str, str]],
) -> dict[str, Any]:
    source_by_key = {_source_key(row): row for row in source_rows}
    intervals: list[dict[str, Any]] = []
    for record in records:
        case = record["case"]
        source = source_by_key[_case_key(case)]
        assigned_by_interval = json.loads(source["assigned_rb_indices_by_interval"])
        sensing_by_interval = json.loads(
            source["sensing_pair_assignments_by_interval"]
        )
        m3_intervals = record["modes"][M3_MODE]["intervals"]
        m4_intervals = record["modes"][M4_MODE]["intervals"]
        if len(m3_intervals) != len(m4_intervals):
            raise ValueError("paired M3/M4 interval count mismatch")
        for interval_index, (m3, m4) in enumerate(zip(m3_intervals, m4_intervals)):
            fd_sensing = float(m4["fd_upper_sensing_utility"])
            m3_sensing = float(m3["sensing_utility"])
            m4_sensing = float(m4["sensing_utility"])
            intervals.append(
                {
                    "case_identity": {
                        **case,
                        "interval": int(interval_index),
                    },
                    "placement": case["placement_mode"],
                    "offset": int(case["trajectory_offset"]),
                    "selected_user": int(case["user_index"]),
                    "schedule": {
                        "selected_user_rb_indices": [
                            int(value)
                            for value in assigned_by_interval[interval_index]
                        ],
                        "full_schedule_provenance": (
                            "deterministic replay required; not exported in baseline JSON"
                        ),
                    },
                    "sensing_object_per_rb": [
                        int(value) for value in sensing_by_interval[interval_index]
                    ],
                    "fd_sensing_utility": fd_sensing,
                    "m3_sensing_utility": m3_sensing,
                    "m4_sensing_utility": m4_sensing,
                    "m4_over_fd_sensing": m4_sensing / max(fd_sensing, 1.0e-15),
                    "m4_over_m3_sensing": m4_sensing / max(m3_sensing, 1.0e-15),
                    "reward": float(m4["fast_reward"]),
                    "rate_bps": float(m4["hbf_rate_bps"]),
                    "gamma_fraction": float(m4["factorized_hbf_gamma_fraction"]),
                    "m4_analog_hash": str(m4["m4_analog_hash"]),
                    "selected_stage2_solver": m4.get("selected_stage2_solver"),
                    "fallback_used": m4.get("fallback_used"),
                    "solver_metadata_provenance": (
                        "baseline_export"
                        if "selected_stage2_solver" in m4 and "fallback_used" in m4
                        else "not_exported_in_baseline"
                    ),
                }
            )

    intervals.sort(key=lambda row: (row["m4_over_fd_sensing"], _identity_key(row)))
    ratios = np.asarray([row["m4_over_fd_sensing"] for row in intervals], dtype=float)
    median_value = float(np.median(ratios))
    median_index = min(
        range(len(intervals)),
        key=lambda index: (abs(ratios[index] - median_value), index),
    )
    best_indices = set(range(max(len(intervals) - 3, 0), len(intervals)))
    for index, row in enumerate(intervals):
        row["below_0_70"] = bool(row["m4_over_fd_sensing"] < 0.70)
        row["below_0_75"] = bool(row["m4_over_fd_sensing"] < 0.75)
        row["best_three_control"] = index in best_indices
        row["median_control"] = index == median_index
        row["screening_selected"] = bool(
            row["below_0_75"]
            or row["best_three_control"]
            or row["median_control"]
        )

    return {
        "schema_version": "analog_subspace_low_retention_manifest_v1",
        "sort_key": "m4_over_fd_sensing_ascending",
        "case_selection_changed": False,
        "interval_count": len(intervals),
        "below_0_70_count": int(sum(row["below_0_70"] for row in intervals)),
        "below_0_75_count": int(sum(row["below_0_75"] for row in intervals)),
        "best_control_count": int(sum(row["best_three_control"] for row in intervals)),
        "median_ratio": median_value,
        "screening_interval_count": int(
            sum(row["screening_selected"] for row in intervals)
        ),
        "intervals": intervals,
    }


def _case_key(case: dict[str, Any]) -> tuple[str, int, int, int]:
    return (
        str(case["placement_mode"]),
        int(case["trajectory_offset"]),
        int(case["user_index"]),
        int(case["assigned_rb_count"]),
    )


def _source_key(row: dict[str, str]) -> tuple[str, int, int, int]:
    return (
        str(row["placement_mode"]),
        int(row["trajectory_offset"]),
        int(row["user_index"]),
        int(row["assigned_rb_count"]),
    )


def _identity_key(row: dict[str, Any]) -> tuple[Any, ...]:
    identity = row["case_identity"]
    return (
        identity["placement_mode"],
        identity["trajectory_offset"],
        identity["user_index"],
        identity["assigned_rb_count"],
        identity["interval"],
    )


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


if __name__ == "__main__":
    main()
