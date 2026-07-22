from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import yaml

from core.metrics import compute_fast_reward, compute_service_capacity_metrics
from core.queue_ledger import apply_queue_interval, offered_service_bits
from core.rate_decomposition import compute_five_stage_rate_decomposition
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
    _select_tier2,
    _stay_action,
    _validate_saved_assignments,
)
from policies.csi_aware_scheduler import QueueAwareOrthogonalJointScheduler
from solvers.covariance_factor import factorize_fd_covariances_compact
from solvers.hbf_communication_preservation import (
    HBFCommunicationPreservationConfig,
    effective_hbf_algorithm_hash,
    hbf_mode_config,
)
from solvers.hbf_hardware import build_available_array_view
from solvers.hbf_analog_optimizer import AnalogFitResult, fit_analog_candidate
from solvers.hbf_analog_refinement import AnalogDesignConfig, analog_algorithm_hash
from solvers.hbf_als import approximate_hbf
from solvers.hbf_hardware import HBFAnalogParameters, HBFHardwareConfig
from solvers.power_accounting import target_power_for_hbf
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from train.continuous_stage1_common import (
    SCENARIO9_SEED,
    load_continuous_stage1_config,
)
from train.stage1_common import config_hash, make_stage1_scenario


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260715_rate_decomposition_and_calibration"
    / "power_consistent_user_rate_feasibility_results.csv"
)
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260715_qos_aware_hbf_repair"
)
FINAL_TIER1_MANIFEST = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260719_m4_stage1_final_tier1"
    / "tier1"
    / "case_selection_manifest.json"
)
WEAK_CASES = {
    ("compact_center", 0, 5),
    ("compact_center", 1, 0),
    ("compact_left", 0, 0),
    ("full_aperture_uniform", 0, 2),
    ("full_aperture_uniform", 1, 0),
    ("full_aperture_uniform", 1, 2),
}
AUDIT_SCHEMA_VERSION = "m4_continuous_audit_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QoS-aware grouped-TTD HBF diagnostic")
    parser.add_argument("--tier", choices=("tier1", "tier2"), default="tier1")
    parser.add_argument(
        "--modes",
        default=(
            "legacy_unweighted,stream_normalized,channel_aware,"
            "fixed_direction_rank_one_communication_repair,"
            "fixed_analog_full_covariance_sensing_first"
        ),
    )
    parser.add_argument("--source-csv", type=Path, default=SOURCE)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--duration", type=int, default=2)
    parser.add_argument("--trajectory-warmup-duration", type=int, default=2)
    parser.add_argument(
        "--analog-config",
        type=Path,
        default=None,
        help="Frozen A1/A2 analog configuration YAML",
    )
    parser.add_argument(
        "--tier1-manifest",
        type=Path,
        default=FINAL_TIER1_MANIFEST,
        help="Authoritative Tier-1 manifest excluded from held-out Tier-2",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_continuous_stage1_config(seed=SCENARIO9_SEED)
    if config_hash(config) != EXPECTED_CONFIG_HASH:
        raise RuntimeError("continuous physical config hash changed")
    requested_modes = tuple(value.strip() for value in args.modes.split(",") if value.strip())
    unknown = set(requested_modes) - set(mode_configs())
    if unknown:
        raise ValueError(f"unknown HBF modes: {sorted(unknown)}")
    output_dir = args.run_dir / args.tier
    analog_design_config = (
        None
        if args.analog_config is None
        else _load_frozen_analog_config(args.analog_config)
    )
    excluded_case_keys = (
        _manifest_keys_from_path(args.tier1_manifest)
        if args.tier == "tier2"
        else None
    )
    run_hbf_comparison(
        args.source_csv,
        output_dir,
        tier=args.tier,
        modes=requested_modes,
        config=config,
        duration=int(args.duration),
        warmup_duration=int(args.trajectory_warmup_duration),
        analog_design_config=analog_design_config,
        excluded_case_keys=excluded_case_keys,
    )


def mode_configs() -> dict[str, HBFCommunicationPreservationConfig]:
    names = (
        "legacy_unweighted",
        "stream_normalized",
        "channel_aware",
        "fixed_direction_rank_one_communication_repair",
        "fixed_analog_full_covariance_sensing_first",
    )
    return {name: hbf_mode_config(name) for name in names}


def run_hbf_comparison(
    source_path: Path,
    output_dir: Path,
    *,
    tier: str,
    modes: tuple[str, ...],
    config,
    duration: int,
    warmup_duration: int,
    analog_design_config: AnalogDesignConfig | None = None,
    selected_case_keys: set[tuple[str, int, int, int]] | None = None,
    excluded_case_keys: set[tuple[str, int, int, int]] | None = None,
) -> dict[str, Any]:
    source_rows = _read_csv(source_path)
    selected = (
        _select_tier1(source_rows)
        if tier == "tier1"
        else _select_tier2(
            source_rows,
            excluded_case_keys=excluded_case_keys,
        )
    )
    if selected_case_keys is not None:
        selected = [
            row
            for row in selected
            if _manifest_key(row) in selected_case_keys
        ]
        observed_keys = {_manifest_key(row) for row in selected}
        if observed_keys != selected_case_keys:
            missing = sorted(selected_case_keys - observed_keys)
            raise ValueError(f"selected Tier cases were not found: {missing}")
    if tier == "tier1":
        selected = _ordered_tier1(selected)
        weak_count = sum(_is_weak(row) for row in selected)
        strong_count = len(selected) - weak_count
        if selected_case_keys is None and (weak_count != 6 or strong_count < 3):
            raise AssertionError("Tier-1 manifest must contain six weak and three strong cases")
    elif len(selected) != 36:
        raise AssertionError("Tier-2 must contain exactly 36 reference-max rows")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = [_manifest_row(row) for row in selected]
    tier2_manifest = _tier2_manifest_document(manifest) if tier == "tier2" else None
    frozen_tier2_manifest_path = output_dir / "tier2_case_selection_manifest.json"
    if tier2_manifest is not None and frozen_tier2_manifest_path.exists():
        frozen_tier2_manifest = json.loads(
            frozen_tier2_manifest_path.read_text(encoding="utf-8")
        )
        if frozen_tier2_manifest != tier2_manifest:
            raise RuntimeError("frozen Tier-2 manifest changed before resume")
    _write_json(output_dir / "case_selection_manifest.json", manifest)
    if tier == "tier2":
        _write_json(frozen_tier2_manifest_path, tier2_manifest)
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    snapshots: dict[tuple[str, int], tuple[Any, dict[str, Any], str]] = {}
    point_rows: list[dict[str, Any]] = []
    full_records: list[dict[str, Any]] = []
    intervals_by_mode: dict[str, list[dict[str, Any]]] = {
        mode: [] for mode in modes
    }
    configs = mode_configs()
    progress_path = output_dir / "progress.json"
    guard = _execution_guard(
        tier2_manifest if tier2_manifest is not None else manifest,
        config,
        configs,
        modes=modes,
        duration=duration,
        warmup_duration=warmup_duration,
        analog_design_config=analog_design_config,
    )
    previous_elapsed_seconds = 0.0
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("schema_version") == "hbf_comparison_durable_progress_v2":
            if progress.get("execution_guard") != guard:
                raise RuntimeError("durable progress execution guard mismatch")
            full_records = list(progress.get("completed_records", []))
            completed_keys = [_manifest_key(record["case"]) for record in full_records]
            expected_keys = [_manifest_key(row) for row in selected[: len(full_records)]]
            if completed_keys != expected_keys:
                raise RuntimeError("durable progress case order mismatch")
            for record in full_records:
                for mode in modes:
                    payload = record["modes"][mode]
                    point_rows.append(payload["summary"])
                    intervals_by_mode[mode].extend(payload["intervals"])
            previous_elapsed_seconds = float(
                progress.get("elapsed_seconds_total", 0.0)
            )
        elif tier == "tier2":
            raise RuntimeError(
                "legacy non-durable Tier-2 progress must be archived before resume"
            )
    started = time.perf_counter()

    completed_count = len(full_records)
    for point_index, source in enumerate(
        selected[completed_count:], start=completed_count
    ):
        key = (source["placement_mode"], int(source["trajectory_offset"]))
        if key not in snapshots:
            snapshots[key] = _build_legacy_snapshot(
                config, scenario, key[0], key[1], warmup_duration
            )
        env, snapshot, current_hash = snapshots[key]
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
        point_started = time.perf_counter()
        env.step_top(_stay_action(config, duration))
        _validate_saved_assignments(env.last_fast_records, source, config)
        view = build_available_array_view(
            config,
            continuous_positions_meters=env.current_positions_meters,
        )
        sensing_weights = np.ones(
            (config.num_objects, config.num_rb), dtype=float
        )
        frozen_analog_fits = None
        if analog_design_config is not None:
            frozen_analog_fits = []
            for record in env.last_fast_records:
                analog_started = time.perf_counter()
                analog_fit = _fit_frozen_analog_for_interval(
                    record,
                    config,
                    view,
                    analog_design_config,
                    qos_target_bps=env.frozen_qos_target_bps,
                    gamma_min=env.gamma_min,
                    sensing_weights=sensing_weights,
                )
                analog_fit.audit["analog_design_time_seconds"] = float(
                    time.perf_counter() - analog_started
                )
                frozen_analog_fits.append(analog_fit)
        per_mode: dict[str, Any] = {}
        for mode in modes:
            mode_started = time.perf_counter()
            interval_rows = []
            mode_queue = np.asarray(
                env.last_fast_records[0]["queue_ledger"].queue_before,
                dtype=float,
            ).copy()
            for interval, record in enumerate(env.last_fast_records):
                interval_started = time.perf_counter()
                factors = factorize_fd_covariances_compact(record["fd_result"], config)
                analog_fit = (
                    None
                    if frozen_analog_fits is None
                    else frozen_analog_fits[interval]
                )
                gap = realized_hbf_gap_and_metrics(
                    record["channel"],
                    record["fd_result"],
                    record["schedule"],
                    config,
                    available_array_view=view,
                    hbf_preservation_config=configs[mode],
                    qos_target_bps=env.frozen_qos_target_bps,
                    gamma_min=env.gamma_min,
                    sensing_weights=sensing_weights,
                    analog_design_config=analog_design_config,
                    fixed_analog_parameters=(
                        None if analog_fit is None else analog_fit.parameters
                    ),
                )
                hbf_result = gap.hbf_result
                if analog_fit is not None:
                    hbf_result.audit["analog_fit_objective_components"] = (
                        analog_fit.objective_components
                    )
                    hbf_result.audit["analog_fit_audit"] = analog_fit.audit
                    hbf_result.audit["analog_design_time_seconds"] = float(
                        analog_fit.audit["analog_design_time_seconds"]
                    )
                decomposition = compute_five_stage_rate_decomposition(
                    record["channel"],
                    record["schedule"],
                    record["fd_result"],
                    config,
                    compact_factor=factors,
                    hbf_result=hbf_result,
                    final_hbf_metric=gap.hbf_metric,
                    gamma_min=env.gamma_min,
                    qos_target_bps=env.frozen_qos_target_bps,
                )
                source_ledger = record["queue_ledger"]
                alternative_ledger = apply_queue_interval(
                    queue_before=mode_queue,
                    arrivals_before_service=source_ledger.arrivals_before_service,
                    arrivals_after_service=source_ledger.arrivals_after_service,
                    offered_service=offered_service_bits(
                        gap.hbf_metric.rate_per_user, config.data_time
                    ),
                    queue_max_bits=config.queue_max_bits,
                    backend="HBF",
                    phase="data",
                    interval_index=interval,
                )
                mode_queue = alternative_ledger.queue_after.copy()
                service_metrics = compute_service_capacity_metrics(
                    gap.hbf_metric.rate_per_user,
                    env.frozen_qos_target_bps,
                    alternative_ledger.actual_served,
                    alternative_ledger.queue_before
                    + alternative_ledger.arrivals_before_service,
                    config.data_time,
                )
                fast_reward, fast_reward_breakdown = compute_fast_reward(
                    gap.hbf_metric,
                    rate_min=env.frozen_qos_target_bps,
                    queue_lengths=alternative_ledger.queue_after,
                    fd_result=None,
                    schedule=record["schedule"],
                    config=config,
                    qos_epsilon_bps=env.qos_config.epsilon_bps,
                )
                interval_row = _interval_result(
                        interval,
                        source,
                        record,
                        gap,
                        decomposition,
                        hbf_result,
                        configs[mode],
                        config,
                        alternative_ledger,
                        service_metrics,
                        fast_reward,
                        fast_reward_breakdown,
                        env.frozen_qos_target_bps,
                    )
                interval_row.update(
                    _interval_input_hashes(
                        record,
                        factors,
                        env.current_positions_meters,
                        config,
                        source=source,
                        interval=interval,
                    )
                )
                interval_row["interval_runtime_seconds"] = float(
                    time.perf_counter() - interval_started
                )
                interval_rows.append(interval_row)
            summary = _mode_summary(
                source,
                mode,
                configs[mode],
                interval_rows,
                time.perf_counter() - mode_started,
            )
            point_rows.append(summary)
            intervals_by_mode[mode].extend(interval_rows)
            per_mode[mode] = {
                "summary": summary,
                "intervals": interval_rows,
            }
        full_records.append(
            {
                "case": _manifest_row(source),
                "current_snapshot_pickle_hash": current_hash,
                "modes": per_mode,
            }
        )
        elapsed_total = previous_elapsed_seconds + time.perf_counter() - started
        _write_json(
            progress_path,
            {
                "schema_version": "hbf_comparison_durable_progress_v2",
                "execution_guard": guard,
                "completed_cases": point_index + 1,
                "total_cases": len(selected),
                "modes": list(modes),
                "latest": full_records[-1],
                "completed_records": full_records,
                "elapsed_last_case_seconds": time.perf_counter() - point_started,
                "elapsed_seconds_total": elapsed_total,
            },
        )

    aggregate = _aggregate(
        point_rows,
        tier,
        modes,
        config,
        previous_elapsed_seconds + time.perf_counter() - started,
        intervals_by_mode=intervals_by_mode,
    )
    _write_csv(output_dir / "hbf_mode_comparison_points.csv", point_rows)
    _write_json(output_dir / "hbf_mode_comparison_full.json", full_records)
    _write_json(output_dir / "hbf_mode_comparison_summary.json", aggregate)
    return aggregate


def _load_frozen_analog_config(path: Path) -> AnalogDesignConfig:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("frozen analog configuration must be a mapping")
    values = payload.get("analog_design_config", payload)
    if not isinstance(values, dict):
        raise ValueError("analog_design_config must be a mapping")
    return AnalogDesignConfig(**values)


def _fit_frozen_analog_for_interval(
    record: dict[str, Any],
    config,
    view,
    design_config: AnalogDesignConfig,
    *,
    qos_target_bps: np.ndarray,
    gamma_min: float,
    sensing_weights: np.ndarray,
) -> AnalogFitResult:
    factors = factorize_fd_covariances_compact(record["fd_result"], config)
    hardware = HBFHardwareConfig.from_system_config(config)
    target_power = target_power_for_hbf(record["fd_result"], config)
    a0 = approximate_hbf(
        factors,
        config,
        target_power=target_power,
        available_array_view=view,
        hardware_config=hardware,
        preservation_config=hbf_mode_config("channel_aware"),
        schedule=record["schedule"],
        channel=record["channel"],
        qos_target_bps=qos_target_bps,
        gamma_min=gamma_min,
        sensing_weights=sensing_weights,
    )
    warm_start = HBFAnalogParameters(
        np.asarray(a0.phase_rad, dtype=float),
        np.asarray(a0.delay_s, dtype=float),
        np.asarray(a0.group_to_rf, dtype=int),
    )
    return fit_analog_candidate(
        record["fd_result"],
        record["channel"],
        record["schedule"],
        config.rb_frequencies,
        config.carrier_frequency,
        hardware,
        view,
        design_config,
        sensing_weights=sensing_weights,
        warm_start=warm_start,
    )


def _interval_result(
    interval,
    source,
    record,
    gap,
    decomposition,
    hbf_result,
    algorithm,
    config,
    queue_ledger,
    service_metrics,
    fast_reward,
    fast_reward_breakdown,
    target_rate_bps,
) -> dict[str, Any]:
    user = int(source["user_index"])
    selected = np.flatnonzero(record["schedule"].M_c[:, user])
    scheduled_pairs = np.argwhere(record["schedule"].M_c)
    gamma_ok = [
        bool(gap.hbf_metric.sinr[int(b), int(k)] + 1.0e-12 >= config.scientific_gamma_min)
        for b, k in scheduled_pairs
    ]
    reoptimized = decomposition.metric_semantics.startswith("reoptimized")
    desired = (
        decomposition.reoptimized_desired_gain_over_compact_fd[selected, user]
        if reoptimized
        else decomposition.desired_gain_retention_vs_compact[selected, user]
    )
    sensing_ratio = decomposition.sensing_interference_ratio_vs_compact[selected, user]
    beam = decomposition.beam_cosine_similarity[selected, user]
    audit = hbf_result.audit or {}
    solver_metadata = {
        **_stage1_solver_metadata(audit, algorithm),
        **_stage2_solver_metadata(audit, algorithm),
    }
    gamma_evaluation_status = str(
        audit.get("gamma_evaluation_status", "evaluated")
    )
    rate_evaluation_status = str(
        audit.get("rate_evaluation_status", "evaluated")
    )
    power_evaluation_status = str(
        audit.get("power_evaluation_status", "evaluated")
    )
    sensing_evaluation_status = str(
        audit.get("sensing_evaluation_status", "evaluated")
    )
    factorization_evaluation_status = str(
        audit.get("factorization_evaluation_status", "evaluated")
    )
    gamma_was_evaluated = gamma_evaluation_status != "not_run"
    rate_was_evaluated = rate_evaluation_status != "not_run"
    sensing_was_evaluated = sensing_evaluation_status != "not_run"
    power_rows = audit.get("post_repair_power_breakdown") or audit.get(
        "pre_repair_power_breakdown"
    )
    per_rb_power = (
        np.sum(np.abs(hbf_result.W_hbf) ** 2, axis=(1, 2)).tolist()
        if power_rows is None
        else list(power_rows.get("per_rb_power_w", []))
    )
    interval_identity = "|".join(
        str(value)
        for value in (
            source["placement_mode"],
            int(source["trajectory_offset"]),
            int(source["user_index"]),
            int(source["assigned_rb_count"]),
            int(interval),
        )
    )
    return {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "interval_identity": interval_identity,
        "placement_mode": str(source["placement_mode"]),
        "trajectory_offset": int(source["trajectory_offset"]),
        "user_index": user,
        "assigned_rb_count": int(source["assigned_rb_count"]),
        "interval": int(interval),
        "compact_fd_rate_bps": float(
            np.sum(decomposition.user_rates_bps["compact_fd"][user])
        ),
        "hbf_rate_bps": float(gap.hbf_metric.rate_per_user[user]),
        "hbf_over_compact": float(
            gap.hbf_metric.rate_per_user[user]
            / max(decomposition.user_rates_bps["compact_fd"][user], 1.0)
        ),
        "metric_semantics": decomposition.metric_semantics,
        "hbf_algorithm_mode": decomposition.hbf_algorithm_mode,
        "reoptimized_hbf_rate_over_compact_fd_rate": (
            float(
                gap.hbf_metric.rate_per_user[user]
                / max(decomposition.user_rates_bps["compact_fd"][user], 1.0)
            )
            if reoptimized
            else None
        ),
        "reoptimized_desired_gain_over_compact_fd": (
            _finite_min(desired) if reoptimized else None
        ),
        "covariance_distance_vs_compact": (
            _finite_max(decomposition.covariance_distance_vs_compact)
            if reoptimized
            else None
        ),
        "sensing_utility_over_compact_fd": (
            decomposition.sensing_utility_over_compact_fd
            if reoptimized
            else None
        ),
        "minimum_desired_gain_retention": _finite_min(desired),
        "maximum_sensing_interference_ratio": _finite_max(sensing_ratio),
        "minimum_beam_cosine_similarity": _finite_min(beam),
        "gamma_satisfied_count": (
            int(sum(gamma_ok)) if gamma_was_evaluated else None
        ),
        "scheduled_pair_count": len(gamma_ok),
        "gamma_satisfaction_fraction": (
            (float(np.mean(gamma_ok)) if gamma_ok else 1.0)
            if gamma_was_evaluated
            else None
        ),
        "active_user_rate_target_satisfied": (
            bool(
                gap.hbf_metric.rate_per_user[user]
                >= float(target_rate_bps[user])
            )
            if rate_was_evaluated
            else None
        ),
        "active_user_rate_target_fraction": _nullable_float(
            audit.get(
                "active_user_rate_target_fraction",
                1.0 if rate_was_evaluated else None,
            )
        ),
        "actual_rate_bps": np.asarray(gap.hbf_metric.rate_per_user),
        "target_rate_bps": np.asarray(target_rate_bps),
        "sensing_utility": (
            float(gap.hbf_metric.sensing_score)
            if sensing_was_evaluated
            else None
        ),
        "failure_aware_sensing_utility": (
            float(gap.hbf_metric.sensing_score)
            if sensing_was_evaluated
            else 0.0
        ),
        "sensing_objective_mode": str(
            audit.get("sensing_objective_mode", config.sensing_objective_mode)
        ),
        "sensing_objective_schema_version": str(
            audit.get("sensing_objective_schema_version", "")
        ),
        "sensing_min_weight": _nullable_float(
            audit.get("sensing_min_weight", config.sensing_min_weight)
        ),
        "sensing_mean_weight": _nullable_float(
            audit.get("sensing_mean_weight", config.sensing_mean_weight)
        ),
        "sensing_reference_epsilon": _nullable_float(
            audit.get(
                "sensing_reference_epsilon",
                config.sensing_reference_epsilon,
            )
        ),
        "sensing_required_object_coverage_valid": _nullable_bool(
            audit.get("sensing_required_object_coverage_valid")
        ),
        "sensing_reference_valid": _nullable_bool(
            audit.get("sensing_reference_valid")
        ),
        "sensing_reference_reuse_match": _nullable_bool(
            audit.get("sensing_reference_reuse_match")
        ),
        "sensing_reference_power_w": _nullable_float(
            audit.get("sensing_reference_power_w")
        ),
        "required_sensing_object_indices": audit.get(
            "required_sensing_object_indices", []
        ),
        "assigned_sensing_rb_count_by_object": audit.get(
            "assigned_sensing_rb_count_by_object", []
        ),
        "sensing_illumination_raw_by_object": audit.get(
            "sensing_illumination_raw_by_object", []
        ),
        "sensing_illumination_hbf_by_object": audit.get(
            "sensing_illumination_hbf_by_object", []
        ),
        "sensing_reference_by_object": audit.get(
            "sensing_reference_by_object", []
        ),
        "sensing_normalized_raw_by_object": audit.get(
            "sensing_normalized_raw_by_object", []
        ),
        "sensing_normalized_hbf_by_object": audit.get(
            "sensing_normalized_hbf_by_object", []
        ),
        "sensing_normalized_raw_min": _nullable_float(
            audit.get("sensing_normalized_raw_min")
        ),
        "sensing_normalized_raw_mean": _nullable_float(
            audit.get("sensing_normalized_raw_mean")
        ),
        "sensing_normalized_hbf_min": _nullable_float(
            audit.get("sensing_normalized_hbf_min")
        ),
        "sensing_normalized_hbf_mean": _nullable_float(
            audit.get("sensing_normalized_hbf_mean")
        ),
        "sensing_utility_raw": _nullable_float(
            audit.get("sensing_utility_raw")
        ),
        "sensing_utility_hbf": _nullable_float(
            audit.get("sensing_utility_hbf", gap.hbf_metric.sensing_score)
        ),
        "sensing_weighted_sum_raw_baseline": _nullable_float(
            audit.get("sensing_weighted_sum_raw_baseline")
        ),
        "sensing_weighted_sum_hbf_baseline": _nullable_float(
            audit.get("sensing_weighted_sum_hbf_baseline")
        ),
        "sensing_weighted_sum_baseline_semantics": str(
            audit.get(
                "sensing_weighted_sum_baseline_semantics",
                "sum_only_baseline",
            )
        ),
        "worst_sensing_object_raw": audit.get("worst_sensing_object_raw"),
        "worst_sensing_object_hbf": audit.get("worst_sensing_object_hbf"),
        "sensing_metric_raw_valid": _nullable_bool(
            audit.get("sensing_metric_raw_valid")
        ),
        "sensing_metric_hbf_valid": _nullable_bool(
            audit.get("sensing_metric_hbf_valid")
        ),
        "sensing_reward_authority": str(
            audit.get("sensing_reward_authority", "")
        ),
        "legacy_weighted_sum_sensing_calibration_compatible": bool(
            audit.get(
                "legacy_weighted_sum_sensing_calibration_compatible",
                False,
            )
        ),
        "legacy_weighted_sum_sensing_calibration_status": str(
            audit.get(
                "legacy_weighted_sum_sensing_calibration_status",
                "unknown",
            )
        ),
        "sensing_stage2_scalar_epigraph_variable_count": int(
            audit.get("sensing_stage2_scalar_epigraph_variable_count", 0)
        ),
        "sensing_stage2_object_constraint_count": int(
            audit.get("sensing_stage2_object_constraint_count", 0)
        ),
        "sensing_stage2_psd_cone_dimensions_changed": bool(
            audit.get("sensing_stage2_psd_cone_dimensions_changed", False)
        ),
        "sensing_stage2_sdp_solve_count": int(
            audit.get("sensing_stage2_sdp_solve_count", 0)
        ),
        "total_power_w": float(gap.hbf_metric.total_power),
        "total_power_relative_error": float(
            abs(gap.hbf_metric.total_power - config.p_max) / config.p_max
        ),
        "per_rb_power_w": per_rb_power,
        "per_rb_power_finite": bool(
            per_rb_power and np.all(np.isfinite(per_rb_power))
        ),
        "hbf_status": hbf_result.status,
        "repair_status": str(audit.get("repair_status", "not_requested")),
        "repair_solver_status": str(
            audit.get("repair_solver_status", "not_requested")
        ),
        "repair_maximum_normalized_slack": float(
            audit.get("repair_maximum_normalized_slack", 0.0)
        ),
        "repair_objective_value": float(
            audit.get("repair_objective_value", 0.0)
        ),
        "pre_repair_power_breakdown": audit.get(
            "pre_repair_power_breakdown"
        ),
        "post_repair_power_breakdown": audit.get(
            "post_repair_power_breakdown"
        ),
        "stream_metrics": audit.get("hbf_stream_table", []),
        "hbf_algorithm_config": audit.get("hbf_algorithm_config", {}),
        "hardware_valid": bool(audit.get("hbf_hardware_feasibility_pass", False)),
        "power_valid": _nullable_bool(
            audit.get(
                "all_final_power_checks_valid",
                audit.get(
                    "hbf_power_budget_pass", audit.get("hbf_power_match_pass", False)
                ),
            )
        ),
        "power_valid_deprecated": _nullable_bool(
            audit.get(
                "all_final_power_checks_valid",
                audit.get(
                    "hbf_power_budget_pass", audit.get("hbf_power_match_pass", False)
                ),
            )
        ),
        "raw_covariance_power_valid": _nullable_bool(
            audit.get("raw_covariance_power_valid", True)
        ),
        "physical_power_budget_valid": _nullable_bool(
            audit.get(
                "physical_power_budget_valid",
                audit.get("hbf_power_budget_pass", False),
            )
        ),
        "covariance_factor_power_consistency_valid": _nullable_bool(
            audit.get("covariance_factor_power_consistency_valid", True)
        ),
        "power_accounting_finite": _nullable_bool(
            audit.get("power_accounting_finite", True)
        ),
        "all_final_power_checks_valid": _nullable_bool(
            audit.get(
                "all_final_power_checks_valid",
                audit.get("hbf_power_budget_pass", False),
            )
        ),
        "raw_covariance_gamma_fraction": _nullable_float(
            audit.get("raw_covariance_gamma_fraction", 1.0)
        ),
        "factorized_hbf_gamma_fraction": _nullable_float(
            audit.get(
                "factorized_hbf_gamma_fraction",
                audit.get("scheduled_gamma_constraint_satisfaction_fraction", 1.0),
            )
        ),
        "raw_covariance_sensing_utility": _nullable_float(
            audit.get("raw_covariance_sensing_utility", gap.hbf_metric.sensing_score)
        ),
        "factorized_hbf_sensing_utility": _nullable_float(
            audit.get("factorized_hbf_sensing_utility", gap.hbf_metric.sensing_score)
        ),
        "gamma_evaluation_status": gamma_evaluation_status,
        "rate_evaluation_status": rate_evaluation_status,
        "power_evaluation_status": power_evaluation_status,
        "sensing_evaluation_status": sensing_evaluation_status,
        "factorization_evaluation_status": factorization_evaluation_status,
        "rate_target_margin_bps": np.asarray(
            audit.get(
                "rate_target_margin_bps",
                gap.hbf_metric.rate_per_user - np.asarray(target_rate_bps),
            )
        ),
        "full_covariance_stage1_status": str(
            audit.get("full_covariance_stage1_status", "not_applicable")
        ),
        "full_covariance_stage2_status": str(
            audit.get("full_covariance_stage2_status", "not_applicable")
        ),
        "full_covariance_final_status": str(
            audit.get("full_covariance_final_status", "not_applicable")
        ),
        "post_factorization_status": str(
            audit.get("post_factorization_status", "not_applicable")
        ),
        "post_gamma_status": str(audit.get("post_gamma_status", "not_applicable")),
        "post_rate_target_status": str(
            audit.get("post_rate_target_status", "not_applicable")
        ),
        "post_power_status": str(audit.get("post_power_status", "not_applicable")),
        **solver_metadata,
        **_continuous_postcheck_metadata(
            audit,
            record["schedule"],
            target_user=user,
        ),
        "maximum_normalized_slack": float(
            audit.get("maximum_normalized_slack", 0.0)
        ),
        "maximum_physical_slack_w": float(
            audit.get("maximum_physical_slack_w", 0.0)
        ),
        "m3_certificate_valid": bool(audit.get("m3_certificate_valid", False)),
        "m3_certificate_sensing_utility": float(
            audit.get("m3_certificate_sensing_utility", np.nan)
        ),
        "m3_sensing_lower_bound_valid": bool(
            audit.get("m3_sensing_lower_bound_valid", False)
        ),
        "fd_upper_comparable": bool(audit.get("fd_upper_comparable", False)),
        "fd_upper_sensing_utility": float(
            audit.get("fd_upper_sensing_utility", np.nan)
        ),
        "fd_upper_sensing_valid": bool(audit.get("fd_upper_sensing_valid", False)),
        "m3_analog_hash": str(audit.get("m3_analog_hash", "")),
        "m4_analog_hash": str(audit.get("m4_analog_hash", "")),
        "analog_hash_match": bool(audit.get("analog_hash_match", False)),
        "communication_covariance_rank": audit.get(
            "communication_covariance_rank", []
        ),
        "sensing_covariance_rank": audit.get("sensing_covariance_rank", []),
        "F_RF_sha256": str(audit.get("fixed_analog_tensor_sha256", "")),
        "analog_algorithm_mode": str(audit.get("analog_algorithm_mode", "")),
        "analog_algorithm_hash": str(audit.get("analog_algorithm_hash", "")),
        "analog_fit_objective_components": audit.get(
            "analog_fit_objective_components"
        ),
        "analog_subspace_metrics": (
            (audit.get("analog_fit_audit") or {}).get(
                "analog_subspace_metrics"
            )
        ),
        "analog_physical_state_hash": str(
            audit.get("analog_physical_state_hash", "")
        ),
        "phase_rad_hash": str(audit.get("phase_rad_hash", "")),
        "delay_s_hash": str(audit.get("delay_s_hash", "")),
        "group_to_rf_hash": str(audit.get("group_to_rf_hash", "")),
        "F_RF_by_rb_hash": str(audit.get("F_RF_by_rb_hash", "")),
        "sensing_weight_sha256": str(audit.get("sensing_weight_sha256", "")),
        "algorithm_hash": str(
            audit.get(
                "effective_hbf_algorithm_hash",
                effective_hbf_algorithm_hash(
                    algorithm,
                    system_config=config,
                    realized_gap_schema_version=("v2" if reoptimized else "v1"),
                ),
            )
        ),
        "queue_before_bits": queue_ledger.queue_before,
        "arrivals_before_service_bits": queue_ledger.arrivals_before_service,
        "available_queue_bits": (
            queue_ledger.queue_before + queue_ledger.arrivals_before_service
        ),
        "actual_departure_bits": queue_ledger.actual_served,
        "queue_after_bits": queue_ledger.queue_after,
        "queue_conservation_pass": bool(queue_ledger.conservation_pass),
        "service_capacity_metrics": service_metrics,
        "fast_reward": float(fast_reward),
        "fast_reward_breakdown": fast_reward_breakdown,
        "fast_reward_reconciliation_error": float(
            fast_reward - float(fast_reward_breakdown["fast_reward"])
        ),
    }


def _certificate_metadata(
    audit: dict[str, Any], *, applicable: bool
) -> dict[str, Any]:
    fields = (
        "maximum_required_zeta_m3",
        "total_required_zeta_m3",
        "minimum_normalized_m3_gamma_margin",
        "maximum_normalized_m3_gamma_deficit",
        "certificate_zero_slack_tolerance",
        "certificate_total_zero_slack_tolerance",
        "maximum_required_gamma_power_deficit_w",
        "total_required_gamma_power_deficit_w",
    )
    output = {
        name: _nullable_float(audit.get(name)) if applicable else None
        for name in fields
    }
    output.update(
        {
            "certificate_semantics": (
                audit.get("certificate_semantics") if applicable else None
            ),
            "certificate_exact_zero": (
                _nullable_bool(audit.get("certificate_exact_zero"))
                if applicable
                else None
            ),
            "certificate_numerical_zero": (
                _nullable_bool(audit.get("certificate_numerical_zero"))
                if applicable
                else None
            ),
        }
    )
    return output


def _stage1_solver_metadata(
    audit: dict[str, Any],
    algorithm: HBFCommunicationPreservationConfig,
) -> dict[str, Any]:
    applicable = any(
        key in audit
        for key in (
            "stage1_selected_solver",
            "primary_stage1_solver",
            "full_covariance_stage1_status",
        )
    )
    if not applicable:
        return {
            "stage1_selected_solver": None,
            "primary_stage1_solver": None,
            "primary_stage1_status": "not_applicable",
            "primary_stage1_exception_type": None,
            "primary_stage1_exception_message": None,
            "primary_stage1_traceback": None,
            "primary_stage1_solver_options": {},
            "primary_stage1_solve_time": None,
            "primary_stage1_num_iters": None,
            "primary_stage1_solver_stats": None,
            "primary_stage1_extra_stats": None,
            "stage1_fallback_solver": None,
            "stage1_fallback_used": False,
            "stage1_fallback_status": "not_applicable",
            "stage1_fallback_solver_options": {},
            "stage1_fallback_solve_time": None,
            "stage1_fallback_num_iters": None,
            "stage1_fallback_solver_stats": None,
            "stage1_fallback_exception_type": None,
            "stage1_fallback_exception_message": None,
            "stage1_fallback_traceback": None,
            "stage1_certificate_bypass": False,
            **_certificate_metadata(audit, applicable=False),
            **_solver_residual_metadata(None, prefix="stage1"),
        }
    selected_solver = audit.get("stage1_selected_solver")
    primary_solver = audit.get("primary_stage1_solver")
    fallback_solver = audit.get("stage1_fallback_solver")
    selected_stats = audit.get(
        "stage1_fallback_solver_stats"
        if bool(audit.get("stage1_fallback_used", False))
        else "primary_stage1_solver_stats"
    )
    return {
        "stage1_selected_solver": (
            None if selected_solver is None else str(selected_solver)
        ),
        "primary_stage1_solver": (
            None if primary_solver is None else str(primary_solver)
        ),
        "primary_stage1_status": str(
            audit.get("primary_stage1_status", "unknown")
        ),
        "primary_stage1_exception_type": audit.get(
            "primary_stage1_exception_type"
        ),
        "primary_stage1_exception_message": audit.get(
            "primary_stage1_exception_message"
        ),
        "primary_stage1_traceback": audit.get("primary_stage1_traceback"),
        "primary_stage1_solver_options": dict(
            audit.get("primary_stage1_solver_options", {})
        ),
        "primary_stage1_solve_time": _nullable_float(
            audit.get("primary_stage1_solve_time")
        ),
        "primary_stage1_num_iters": _nullable_int(
            audit.get("primary_stage1_num_iters")
        ),
        "primary_stage1_solver_stats": audit.get(
            "primary_stage1_solver_stats"
        ),
        "primary_stage1_extra_stats": audit.get("primary_stage1_extra_stats"),
        "stage1_fallback_solver": (
            None if fallback_solver is None else str(fallback_solver)
        ),
        "stage1_fallback_used": bool(
            audit.get("stage1_fallback_used", False)
        ),
        "stage1_fallback_status": str(
            audit.get("stage1_fallback_status", "not_used")
        ),
        "stage1_fallback_solver_options": dict(
            audit.get("stage1_fallback_solver_options", {})
        ),
        "stage1_fallback_solve_time": _nullable_float(
            audit.get("stage1_fallback_solve_time")
        ),
        "stage1_fallback_num_iters": _nullable_int(
            audit.get("stage1_fallback_num_iters")
        ),
        "stage1_fallback_solver_stats": audit.get(
            "stage1_fallback_solver_stats"
        ),
        "stage1_fallback_exception_type": audit.get(
            "stage1_fallback_exception_type"
        ),
        "stage1_fallback_exception_message": audit.get(
            "stage1_fallback_exception_message"
        ),
        "stage1_fallback_traceback": audit.get("stage1_fallback_traceback"),
        "stage1_certificate_bypass": bool(
            audit.get("stage1_certificate_bypass", False)
        ),
        **_certificate_metadata(audit, applicable=True),
        **_solver_residual_metadata(selected_stats, prefix="stage1"),
    }


def _stage2_solver_metadata(
    audit: dict[str, Any],
    algorithm: HBFCommunicationPreservationConfig,
) -> dict[str, Any]:
    applicable = any(
        key in audit
        for key in (
            "selected_stage2_solver",
            "stage2_solver_status",
            "full_covariance_stage2_status",
        )
    )
    if not applicable:
        return {
            "selected_stage2_solver": None,
            "primary_stage2_solver": None,
            "primary_stage2_status": "not_applicable",
            "fallback_solver": None,
            "fallback_used": False,
            "fallback_status": "not_applicable",
            "stage2_solver_options": {},
            "stage2_solve_time": None,
            "stage2_num_iters": None,
            **_solver_residual_metadata(None, prefix="stage2"),
        }

    fallback_used = bool(audit.get("fallback_used", False))
    selected_solver = audit.get("selected_stage2_solver")
    primary_solver = audit.get("primary_stage2_solver")
    if primary_solver is None:
        primary_solver = getattr(algorithm, "repair_solver", None)
    if selected_solver is None:
        selected_solver = primary_solver
    primary_status = audit.get("primary_stage2_status")
    if primary_status is None:
        primary_status = (
            "exception"
            if fallback_used
            else audit.get(
                "full_covariance_stage2_status",
                audit.get("stage2_solver_status", "unknown"),
            )
        )
    fallback_status = audit.get("fallback_status")
    if fallback_status is None:
        fallback_status = (
            audit.get(
                "full_covariance_stage2_status",
                audit.get("stage2_solver_status", "unknown"),
            )
            if fallback_used
            else "not_used"
        )
    solve_time = audit.get(
        "stage2_solve_time", audit.get("stage2_solve_time_seconds")
    )
    num_iters = audit.get(
        "stage2_num_iters", audit.get("stage2_solver_iterations")
    )
    return {
        "selected_stage2_solver": (
            None if selected_solver is None else str(selected_solver)
        ),
        "primary_stage2_solver": (
            None if primary_solver is None else str(primary_solver)
        ),
        "primary_stage2_status": str(primary_status),
        "fallback_solver": (
            None
            if audit.get(
                "fallback_solver",
                getattr(algorithm, "full_covariance_fallback_solver", None),
            )
            is None
            else str(
                audit.get(
                    "fallback_solver",
                    getattr(algorithm, "full_covariance_fallback_solver", None),
                )
            )
        ),
        "fallback_used": fallback_used,
        "fallback_status": str(fallback_status),
        "stage2_solver_options": dict(audit.get("stage2_solver_options", {})),
        "stage2_solve_time": (
            None if solve_time is None else float(solve_time)
        ),
        "stage2_num_iters": None if num_iters is None else int(num_iters),
        **_solver_residual_metadata(
            audit.get("stage2_solver_stats"), prefix="stage2"
        ),
    }


def _solver_metadata_summary(intervals: list[dict[str, Any]]) -> dict[str, Any]:
    stage1_selected_counts = Counter(
        str(row["stage1_selected_solver"])
        for row in intervals
        if row.get("stage1_selected_solver")
        not in {None, "", "not_run", "not_applicable"}
    )
    stage1_primary_status_counts = Counter(
        str(row["primary_stage1_status"])
        for row in intervals
        if row.get("primary_stage1_status")
        not in {None, "", "not_run", "not_applicable"}
    )
    stage1_fallback_rows = [
        row for row in intervals if bool(row.get("stage1_fallback_used", False))
    ]
    stage1_fallback_success = sum(
        str(row.get("stage1_fallback_status", "")).lower()
        in {"optimal", "optimal_inaccurate"}
        for row in stage1_fallback_rows
    )
    selected_counts = Counter(
        str(row["selected_stage2_solver"])
        for row in intervals
        if row.get("selected_stage2_solver")
        not in {None, "", "not_run", "not_applicable"}
    )
    primary_status_counts = Counter(
        str(row["primary_stage2_status"])
        for row in intervals
        if row.get("primary_stage2_status") not in {None, "", "not_applicable"}
    )
    fallback_rows = [row for row in intervals if bool(row.get("fallback_used", False))]
    fallback_success = sum(
        str(row.get("fallback_status", "")).lower()
        in {"optimal", "optimal_inaccurate"}
        for row in fallback_rows
    )
    solve_times = [
        float(row["stage2_solve_time"])
        for row in intervals
        if row.get("stage2_solve_time") is not None
        and np.isfinite(float(row["stage2_solve_time"]))
    ]
    iterations = [
        float(row["stage2_num_iters"])
        for row in intervals
        if row.get("stage2_num_iters") is not None
        and np.isfinite(float(row["stage2_num_iters"]))
    ]
    stage1_solve_times = [
        float(row["primary_stage1_solve_time"])
        for row in intervals
        if row.get("primary_stage1_solve_time") is not None
        and np.isfinite(float(row["primary_stage1_solve_time"]))
    ]
    stage1_iterations = [
        float(row["primary_stage1_num_iters"])
        for row in intervals
        if row.get("primary_stage1_num_iters") is not None
        and np.isfinite(float(row["primary_stage1_num_iters"]))
    ]
    return {
        "stage1_selected_solver_counts": dict(
            sorted(stage1_selected_counts.items())
        ),
        "primary_stage1_status_counts": dict(
            sorted(stage1_primary_status_counts.items())
        ),
        "stage1_certificate_bypass_count": int(
            sum(bool(row.get("stage1_certificate_bypass", False)) for row in intervals)
        ),
        "stage1_fallback_usage_count": len(stage1_fallback_rows),
        "stage1_fallback_success_count": int(stage1_fallback_success),
        "stage1_fallback_failure_count": int(
            len(stage1_fallback_rows) - stage1_fallback_success
        ),
        "selected_stage2_solver_counts": dict(sorted(selected_counts.items())),
        "primary_stage2_status_counts": dict(sorted(primary_status_counts.items())),
        "fallback_usage_count": len(fallback_rows),
        "fallback_success_count": int(fallback_success),
        "fallback_failure_count": int(len(fallback_rows) - fallback_success),
        **_distribution_summary(stage1_solve_times, "stage1_solve_time"),
        **_distribution_summary(stage1_iterations, "stage1_num_iters"),
        **_distribution_summary(solve_times, "stage2_solve_time"),
        **_distribution_summary(iterations, "stage2_num_iters"),
    }


def _distribution_summary(values: list[float], prefix: str) -> dict[str, Any]:
    if not values:
        return {
            f"{prefix}_mean": None,
            f"{prefix}_median": None,
            f"{prefix}_p90": None,
            f"{prefix}_max": None,
        }
    array = np.asarray(values, dtype=float)
    return {
        f"{prefix}_mean": float(np.mean(array)),
        f"{prefix}_median": float(np.median(array)),
        f"{prefix}_p90": float(np.quantile(array, 0.90)),
        f"{prefix}_max": float(np.max(array)),
    }


def _merge_solver_metadata_summaries(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stage1_selected_counts: Counter[str] = Counter()
    stage1_primary_status_counts: Counter[str] = Counter()
    selected_counts: Counter[str] = Counter()
    primary_status_counts: Counter[str] = Counter()
    for row in rows:
        stage1_selected_counts.update(row.get("stage1_selected_solver_counts", {}))
        stage1_primary_status_counts.update(
            row.get("primary_stage1_status_counts", {})
        )
        selected_counts.update(row.get("selected_stage2_solver_counts", {}))
        primary_status_counts.update(row.get("primary_stage2_status_counts", {}))
    result = {
        "stage1_selected_solver_counts": dict(
            sorted(stage1_selected_counts.items())
        ),
        "primary_stage1_status_counts": dict(
            sorted(stage1_primary_status_counts.items())
        ),
        "stage1_certificate_bypass_count": int(
            sum(row.get("stage1_certificate_bypass_count", 0) for row in rows)
        ),
        "stage1_fallback_usage_count": int(
            sum(row.get("stage1_fallback_usage_count", 0) for row in rows)
        ),
        "stage1_fallback_success_count": int(
            sum(row.get("stage1_fallback_success_count", 0) for row in rows)
        ),
        "stage1_fallback_failure_count": int(
            sum(row.get("stage1_fallback_failure_count", 0) for row in rows)
        ),
        "selected_stage2_solver_counts": dict(sorted(selected_counts.items())),
        "primary_stage2_status_counts": dict(sorted(primary_status_counts.items())),
        "fallback_usage_count": int(
            sum(row.get("fallback_usage_count", 0) for row in rows)
        ),
        "fallback_success_count": int(
            sum(row.get("fallback_success_count", 0) for row in rows)
        ),
        "fallback_failure_count": int(
            sum(row.get("fallback_failure_count", 0) for row in rows)
        ),
    }
    for prefix in (
        "stage1_solve_time",
        "stage1_num_iters",
        "stage2_solve_time",
        "stage2_num_iters",
    ):
        values = [
            float(row[f"{prefix}_mean"])
            for row in rows
            if row.get(f"{prefix}_mean") is not None
        ]
        result.update(_distribution_summary(values, prefix))
    return result


def _mode_summary(source, mode, algorithm, intervals, runtime_seconds):
    rate = float(np.mean([row["hbf_rate_bps"] for row in intervals]))
    compact = float(np.mean([row["compact_fd_rate_bps"] for row in intervals]))
    successful_evaluations = [
        bool(
            row.get("hbf_status") == "ok"
            and row.get("factorization_evaluation_status", "evaluated")
            != "not_run"
            and row.get("sensing_evaluation_status", "evaluated") != "not_run"
        )
        for row in intervals
    ]
    sensing_statistics = _failure_aware_valid_only_statistics(
        [row.get("factorized_hbf_sensing_utility") for row in intervals],
        successful_evaluations,
        failure_value=0.0,
    )
    reward_statistics = _failure_aware_valid_only_statistics(
        [row.get("fast_reward") for row in intervals],
        successful_evaluations,
        failure_value=0.0,
    )
    gamma_statistics = _failure_aware_valid_only_statistics(
        [row.get("gamma_satisfaction_fraction") for row in intervals],
        [
            bool(valid and row.get("gamma_evaluation_status") != "not_run")
            for valid, row in zip(successful_evaluations, intervals)
        ],
        failure_value=0.0,
    )
    raw_gamma_statistics = _failure_aware_valid_only_statistics(
        [row.get("raw_covariance_gamma_fraction") for row in intervals],
        [
            bool(valid and row.get("raw_covariance_gamma_fraction") is not None)
            for valid, row in zip(successful_evaluations, intervals)
        ],
        failure_value=0.0,
    )
    factorized_gamma_statistics = _failure_aware_valid_only_statistics(
        [row.get("factorized_hbf_gamma_fraction") for row in intervals],
        [
            bool(
                valid and row.get("factorized_hbf_gamma_fraction") is not None
            )
            for valid, row in zip(successful_evaluations, intervals)
        ],
        failure_value=0.0,
    )
    return {
        **_manifest_row(source),
        "mode": mode,
        "algorithm_hash": intervals[0]["algorithm_hash"],
        "compact_fd_rate_bps": compact,
        "hbf_rate_bps": rate,
        "hbf_over_compact": rate / max(compact, 1.0),
        "minimum_desired_gain_retention": min(
            row["minimum_desired_gain_retention"] for row in intervals
        ),
        "maximum_sensing_interference_ratio": max(
            row["maximum_sensing_interference_ratio"] for row in intervals
        ),
        "minimum_beam_cosine_similarity": min(
            row["minimum_beam_cosine_similarity"] for row in intervals
        ),
        "gamma_satisfaction_fraction": gamma_statistics["failure_aware_mean"],
        "active_user_rate_target_satisfaction_fraction": float(
            np.mean(
                [
                    row.get("active_user_rate_target_satisfied") is True
                    for row in intervals
                ]
            )
        ),
        "mean_sensing_utility": sensing_statistics["failure_aware_mean"],
        "maximum_total_power_relative_error": max(
            row["total_power_relative_error"] for row in intervals
        ),
        "per_rb_power_all_finite": all(row["per_rb_power_finite"] for row in intervals),
        "hbf_statuses": [row["hbf_status"] for row in intervals],
        "repair_statuses": [row["repair_status"] for row in intervals],
        "repair_solver_statuses": [row["repair_solver_status"] for row in intervals],
        "maximum_repair_normalized_slack": max(
            row["repair_maximum_normalized_slack"] for row in intervals
        ),
        "hardware_valid": all(row["hardware_valid"] is True for row in intervals),
        "power_valid": all(row["power_valid"] is True for row in intervals),
        "all_raw_covariance_physical_power_budget_valid": all(
            row["raw_covariance_power_valid"] is True for row in intervals
        ),
        "all_physical_power_budget_valid": all(
            row["physical_power_budget_valid"] is True for row in intervals
        ),
        "all_covariance_factor_power_consistency_valid": all(
            row["covariance_factor_power_consistency_valid"] is True
            for row in intervals
        ),
        "all_power_accounting_finite": all(
            row["power_accounting_finite"] is True for row in intervals
        ),
        "all_final_power_checks_valid": all(
            row["all_final_power_checks_valid"] is True for row in intervals
        ),
        "raw_covariance_gamma_fraction": raw_gamma_statistics[
            "failure_aware_mean"
        ],
        "factorized_hbf_gamma_fraction": factorized_gamma_statistics[
            "failure_aware_mean"
        ],
        "mean_fast_reward": reward_statistics["failure_aware_mean"],
        "aggregate_metric": "factorized_hbf_sensing_utility",
        **sensing_statistics,
        "sensing_statistics": sensing_statistics,
        "reward_statistics": reward_statistics,
        "gamma_statistics": gamma_statistics,
        "raw_covariance_gamma_statistics": raw_gamma_statistics,
        "factorized_hbf_gamma_statistics": factorized_gamma_statistics,
        "maximum_fast_reward_reconciliation_error": float(
            max(abs(row["fast_reward_reconciliation_error"]) for row in intervals)
        ),
        "queue_conservation_pass": all(
            row["queue_conservation_pass"] for row in intervals
        ),
        "aggregate_departure_bits": float(
            sum(
                row["service_capacity_metrics"]["aggregate_departure_bits"]
                for row in intervals
            )
        ),
        "aggregate_wasted_service_capacity_bps": float(
            np.mean(
                [
                    row["service_capacity_metrics"][
                        "aggregate_wasted_service_capacity_bps"
                    ]
                    for row in intervals
                ]
            )
        ),
        "m3_certificate_all_valid": all(
            row["m3_certificate_valid"] for row in intervals
        ),
        "m3_sensing_lower_bound_all_valid": all(
            row["m3_sensing_lower_bound_valid"] for row in intervals
        ),
        "fd_upper_all_valid_when_comparable": all(
            (not row["fd_upper_comparable"]) or row["fd_upper_sensing_valid"]
            for row in intervals
        ),
        "analog_hash_match_all": all(row["analog_hash_match"] for row in intervals),
        "F_RF_hashes": [row["F_RF_sha256"] for row in intervals],
        "full_covariance_final_statuses": [
            row["full_covariance_final_status"] for row in intervals
        ],
        "critical_margin_summary": _critical_margin_summary(intervals),
        **_solver_metadata_summary(intervals),
        "runtime_seconds": float(runtime_seconds),
    }


def _aggregate(
    rows,
    tier,
    modes,
    config,
    runtime_seconds,
    *,
    intervals_by_mode=None,
):
    by_mode = {}
    for mode in modes:
        values = [row for row in rows if row["mode"] == mode]
        retention = np.asarray([row["hbf_over_compact"] for row in values])
        eligible = [row for row in values if row["compact_fd_rate_bps"] >= 10.0e6]
        interval_values = (
            list(intervals_by_mode.get(mode, []))
            if intervals_by_mode is not None
            else []
        )
        by_mode[mode] = {
            "algorithm_hash": values[0]["algorithm_hash"],
            "point_count": len(values),
            "mean_compact_fd_rate_bps": float(
                np.mean([row["compact_fd_rate_bps"] for row in values])
            ),
            "mean_hbf_rate_bps": float(np.mean([row["hbf_rate_bps"] for row in values])),
            "median_hbf_over_compact": float(np.median(retention)),
            "p10_hbf_over_compact": float(np.quantile(retention, 0.10)),
            "minimum_desired_gain_retention": min(
                row["minimum_desired_gain_retention"] for row in values
            ),
            "eligible_rate_below_1mbps_count": sum(
                row["hbf_rate_bps"] < 1.0e6 for row in eligible
            ),
            "gamma_satisfaction_fraction": float(
                np.mean([row["gamma_satisfaction_fraction"] for row in values])
            ),
            "mean_sensing_utility": float(
                np.mean([row["mean_sensing_utility"] for row in values])
            ),
            "all_hardware_valid": all(row["hardware_valid"] for row in values),
            "all_power_valid": all(row["power_valid"] for row in values),
            "all_raw_covariance_physical_power_budget_valid": all(
                row["all_raw_covariance_physical_power_budget_valid"]
                for row in values
            ),
            "all_physical_power_budget_valid": all(
                row["all_physical_power_budget_valid"] for row in values
            ),
            "all_covariance_factor_power_consistency_valid": all(
                row["all_covariance_factor_power_consistency_valid"]
                for row in values
            ),
            "all_power_accounting_finite": all(
                row["all_power_accounting_finite"] for row in values
            ),
            "all_final_power_checks_valid": all(
                row["all_final_power_checks_valid"] for row in values
            ),
            "critical_margin_summary": _critical_margin_summary(
                interval_values
            ),
            **(
                _solver_metadata_summary(interval_values)
                if interval_values
                else _merge_solver_metadata_summaries(values)
            ),
        }
    return {
        "schema_version": "canonical_m0_m4_hbf_mode_comparison_v4",
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "tier": tier,
        "physical_config_hash": config_hash(config),
        "case_count": len(rows) // len(modes),
        "modes": list(modes),
        "runtime_seconds": float(runtime_seconds),
        "by_mode": by_mode,
        "readiness_thresholds": {
            "minimum_rate_bps": 1.0e6,
            "minimum_desired_gain_retention": 1.0e-2,
            "median_rate_retention": 0.7,
            "p10_rate_retention": 0.3,
            "gamma_satisfaction": 0.95,
        },
    }


def _ordered_tier1(rows):
    return sorted(rows, key=lambda row: (not _is_weak(row), _manifest_key(row)))


def _is_weak(row) -> bool:
    return (
        row["placement_mode"],
        int(row["trajectory_offset"]),
        int(row["user_index"]),
    ) in WEAK_CASES


def _manifest_key(row):
    return (
        row["placement_mode"],
        int(row["trajectory_offset"]),
        int(row["user_index"]),
        int(row["assigned_rb_count"]),
    )


def _manifest_row(row):
    tier2_source = row.get("tier2_selection_source")
    result = {
        "snapshot_identity": row["snapshot_identity"],
        "placement_mode": row["placement_mode"],
        "trajectory_offset": int(row["trajectory_offset"]),
        "user_index": int(row["user_index"]),
        "assigned_rb_count": int(row["assigned_rb_count"]),
        "case_class": (
            "held_out" if tier2_source else (
                "weak" if _is_weak(row) else "strong_control"
            )
        ),
        "selection_source": (
            str(tier2_source)
            if tier2_source
            else "predetermined completed Tier-1 manifest"
        ),
    }
    if tier2_source:
        identity = "|".join(str(value) for value in _manifest_key(row))
        schedule_payload = {
            "assigned_rb_indices_by_interval": _json_list(
                row["assigned_rb_indices_by_interval"]
            ),
            "sensing_pair_assignments_by_interval": _json_list(
                row["sensing_pair_assignments_by_interval"]
            ),
        }
        schedule_hash = hashlib.sha256(
            json.dumps(
                schedule_payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        placement_hash = str(row.get("proxy_replay_geometry_hash", ""))
        state_hash = str(row["snapshot_identity"])
        result.update(
            {
                "case_identity": identity,
                "scenario_seed": int(SCENARIO9_SEED),
                "state_hash": state_hash,
                "placement_hash": placement_hash,
                "source_channel_hash": None,
                "source_channel_hash_availability": False,
                "schedule_hash": schedule_hash,
                "combined_source_case_hash": _strings_sha256(
                    [identity, state_hash, placement_hash, schedule_hash]
                ),
                "tier2_replacement_reason": str(
                    row.get("tier2_replacement_reason", "")
                ),
                "tier2_replaced_reference_key": str(
                    row.get("tier2_replaced_reference_key", "")
                ),
            }
        )
    return result


def _manifest_keys_from_path(path: Path) -> set[tuple[str, int, int, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("cases", []) if isinstance(payload, dict) else payload
    return {_manifest_key(row) for row in rows}


def _tier2_manifest_document(manifest: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": "frozen_heldout_tier2_manifest_v1",
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "declared_case_count": len(manifest),
        "declared_interval_count": 2 * len(manifest),
        "seed_list": sorted({int(row["scenario_seed"]) for row in manifest}),
        "placement_list": sorted({str(row["placement_mode"]) for row in manifest}),
        "offset_list": sorted({int(row["trajectory_offset"]) for row in manifest}),
        "user_selection_list": sorted({int(row["user_index"]) for row in manifest}),
        "state_hashes": sorted({str(row["state_hash"]) for row in manifest}),
        "placement_hashes": sorted(
            {str(row["placement_hash"]) for row in manifest}
        ),
        "schedule_hashes": sorted({str(row["schedule_hash"]) for row in manifest}),
        "source_channel_hash_availability": False,
        "source_channel_hash_unavailable_reason": (
            "source feasibility CSV records snapshot state but not interval channel hashes; "
            "actual channel hashes are persisted per interval by the frozen execution"
        ),
        "cases": manifest,
    }


def _interval_input_hashes(
    record,
    factors,
    positions,
    config,
    *,
    source=None,
    interval=None,
) -> dict[str, str]:
    fd_result = record["fd_result"]
    fd_values = [np.asarray(fd_result.xi)]
    for value in (fd_result.C, fd_result.S):
        if value is not None:
            fd_values.append(np.asarray(value))
    if fd_result.C_tilde is not None:
        fd_values.extend(
            np.asarray(value) for rb in fd_result.C_tilde for value in rb
        )
    if fd_result.S_tilde is not None:
        fd_values.extend(np.asarray(value) for value in fd_result.S_tilde)
    channel = record["channel"]
    channel_values = [channel.h, channel.a]
    channel_values.extend(
        value
        for value in (getattr(channel, "H", None), getattr(channel, "A", None))
        if value is not None
    )
    hashes = {
        "physical_hash": config_hash(config),
        "geometry_hash": _arrays_sha256([np.asarray(positions)]),
        "placement_hash": _arrays_sha256([np.asarray(positions)]),
        "channel_hash": _arrays_sha256(channel_values),
        "schedule_hash": _arrays_sha256(
            [record["schedule"].M_c, record["schedule"].M_s]
        ),
        "fd_covariance_hash": _arrays_sha256(fd_values),
        "compact_factor_hash": _arrays_sha256([factors.W_fd]),
    }
    hashes["physical_state_hash"] = _strings_sha256(
        [hashes["physical_hash"], hashes["geometry_hash"], hashes["channel_hash"]]
    )
    identity_values = []
    if source is not None:
        identity_values.extend(str(value) for value in _manifest_key(source))
    if interval is not None:
        identity_values.append(str(int(interval)))
    hashes["combined_case_hash"] = _strings_sha256(
        [
            *identity_values,
            hashes["physical_state_hash"],
            hashes["placement_hash"],
            hashes["channel_hash"],
            hashes["schedule_hash"],
        ]
    )
    return hashes


def _arrays_sha256(values: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for value in values:
        array = np.ascontiguousarray(value)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _execution_guard(
    manifest: Any,
    config,
    configs: dict[str, HBFCommunicationPreservationConfig],
    *,
    modes: tuple[str, ...],
    duration: int,
    warmup_duration: int,
    analog_design_config: AnalogDesignConfig | None,
) -> dict[str, Any]:
    manifest_bytes = json.dumps(
        _jsonable(manifest), indent=2, sort_keys=True, allow_nan=False
    ).encode("utf-8")
    return {
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "physical_config_hash": config_hash(config),
        "mode_algorithm_hashes": {
            mode: effective_hbf_algorithm_hash(
                configs[mode],
                system_config=config,
                realized_gap_schema_version="v2",
            )
            for mode in modes
        },
        "analog_algorithm_hash": (
            None
            if analog_design_config is None
            else analog_algorithm_hash(analog_design_config)
        ),
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "duration": int(duration),
        "warmup_duration": int(warmup_duration),
    }


def _strings_sha256(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _finite_min(values) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.min(finite)) if finite.size else 0.0


def _finite_max(values) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.max(finite)) if finite.size else 0.0


def _solver_residual_metadata(
    solver_stats: Any, *, prefix: str
) -> dict[str, Any]:
    payload = solver_stats if isinstance(solver_stats, dict) else {}
    extra = payload.get("extra_stats")
    sources = [payload]
    if isinstance(extra, dict):
        sources.append(extra)
        if isinstance(extra.get("info"), dict):
            sources.append(extra["info"])

    def find(names: tuple[str, ...]) -> float | None:
        for source in sources:
            for name in names:
                if name in source:
                    return _nullable_float(source[name])
        return None

    primal = find(("res_pri", "primal_residual", "residual_primal"))
    dual = find(("res_dual", "dual_residual", "residual_dual"))
    gap = find(("gap", "duality_gap", "rel_gap"))
    return {
        f"{prefix}_primal_residual": primal,
        f"{prefix}_dual_residual": dual,
        f"{prefix}_gap": gap,
        f"{prefix}_residual_availability": bool(
            primal is not None and dual is not None and gap is not None
        ),
    }


def _continuous_postcheck_metadata(
    audit: dict[str, Any], schedule, *, target_user: int
) -> dict[str, Any]:
    scheduled = np.asarray(schedule.M_c, dtype=bool)
    pair_coordinates = np.argwhere(scheduled)

    def pair_values(name: str) -> np.ndarray:
        value = audit.get(name)
        if value is None:
            return np.asarray([], dtype=float)
        array = np.asarray(value, dtype=float)
        expected = (scheduled.shape[1], scheduled.shape[0])
        if array.shape != expected:
            return np.asarray([], dtype=float)
        return array.T[scheduled]

    raw_margin = pair_values("raw_covariance_gamma_margin_w")
    factor_margin = pair_values("factorized_hbf_gamma_margin_w")
    pair_scale = pair_values("pair_scale_w")
    def normalized_margin(margin: np.ndarray) -> np.ndarray:
        if margin.shape != pair_scale.shape:
            return np.asarray([], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return margin / pair_scale

    raw_normalized = normalized_margin(raw_margin)
    factor_normalized = normalized_margin(factor_margin)

    finite_factor_indices = np.flatnonzero(np.isfinite(factor_normalized))
    if finite_factor_indices.size:
        local_index = int(
            finite_factor_indices[
                np.argmin(factor_normalized[finite_factor_indices])
            ]
        )
        worst_rb, worst_user = pair_coordinates[local_index]
    else:
        worst_rb = worst_user = None

    actual_rate = np.asarray(audit.get("actual_rate_bps", []), dtype=float)
    target_rate = np.asarray(audit.get("target_rate_bps", []), dtype=float)
    active_users = np.flatnonzero(np.any(scheduled, axis=0))
    rate_margin = (
        actual_rate - target_rate
        if actual_rate.shape == target_rate.shape and actual_rate.ndim == 1
        else np.asarray([], dtype=float)
    )
    finite_active_users = [
        int(user)
        for user in active_users
        if user < rate_margin.size and np.isfinite(rate_margin[user])
    ]
    worst_rate_user = (
        min(finite_active_users, key=lambda user: float(rate_margin[user]))
        if finite_active_users
        else None
    )

    factor_rows = audit.get("factorization_rows", [])
    factor_rows = factor_rows if isinstance(factor_rows, list) else []
    raw_eigenvalues = [
        _nullable_float(row.get("minimum_eigenvalue"))
        for row in factor_rows
        if isinstance(row, dict)
    ]
    projected_eigenvalues = [
        _nullable_float(value)
        for row in factor_rows
        if isinstance(row, dict)
        for value in row.get("eigenvalues_after_psd_clipping_descending", [])
    ]
    psd_absolute_errors = [
        _nullable_float(row.get("psd_projection_absolute_error"))
        for row in factor_rows
        if isinstance(row, dict)
    ]
    psd_relative_errors = [
        _nullable_float(row.get("psd_projection_relative_error"))
        for row in factor_rows
        if isinstance(row, dict)
    ]

    def finite_minimum(values: Any) -> float | None:
        finite = [float(value) for value in values if value is not None]
        return min(finite) if finite else None

    def finite_maximum(values: Any) -> float | None:
        finite = [float(value) for value in values if value is not None]
        return max(finite) if finite else None

    selected_actual = (
        _nullable_float(actual_rate[target_user])
        if target_user < actual_rate.size
        else None
    )
    selected_target = (
        _nullable_float(target_rate[target_user])
        if target_user < target_rate.size
        else None
    )
    return {
        "minimum_raw_covariance_gamma_margin": finite_minimum(
            [_nullable_float(value) for value in raw_margin]
        ),
        "minimum_raw_covariance_normalized_gamma_margin": finite_minimum(
            [_nullable_float(value) for value in raw_normalized]
        ),
        "minimum_factorized_hbf_gamma_margin": finite_minimum(
            [_nullable_float(value) for value in factor_margin]
        ),
        "minimum_factorized_hbf_normalized_gamma_margin": finite_minimum(
            [_nullable_float(value) for value in factor_normalized]
        ),
        "worst_gamma_pair_user": (
            None if worst_user is None else int(worst_user)
        ),
        "worst_gamma_pair_rb": None if worst_rb is None else int(worst_rb),
        "minimum_user_rate_margin_bps": (
            None
            if worst_rate_user is None
            else float(rate_margin[worst_rate_user])
        ),
        "worst_rate_user": worst_rate_user,
        "actual_selected_user_rate_bps": selected_actual,
        "target_selected_user_rate_bps": selected_target,
        "raw_covariance_power_budget_margin_w": _nullable_float(
            audit.get("raw_covariance_physical_budget_margin_w")
        ),
        "factorized_power_budget_margin_w": _nullable_float(
            audit.get("factorized_hbf_physical_budget_margin_w")
        ),
        "covariance_factor_power_difference_w": _nullable_float(
            audit.get("covariance_factor_power_absolute_difference_w")
        ),
        "covariance_factor_power_relative_difference": _nullable_float(
            audit.get("covariance_factor_power_relative_difference")
        ),
        "applied_power_consistency_tolerance_w": _nullable_float(
            audit.get("power_consistency_tolerance_w")
        ),
        "raw_covariance_power_w": _nullable_float(
            audit.get("raw_covariance_power_w")
        ),
        "factorized_hbf_power_w": _nullable_float(
            audit.get("factorized_hbf_power_w")
        ),
        "minimum_raw_covariance_eigenvalue": finite_minimum(raw_eigenvalues),
        "minimum_psd_projected_eigenvalue": finite_minimum(
            projected_eigenvalues
        ),
        "maximum_psd_projection_absolute_error": finite_maximum(
            psd_absolute_errors
        ),
        "maximum_psd_projection_relative_error": finite_maximum(
            psd_relative_errors
        ),
        "global_factorization_relative_error": _nullable_float(
            audit.get("global_covariance_reconstruction_relative_error")
        ),
        "maximum_functional_desired_power_error": _nullable_float(
            audit.get("maximum_functional_desired_power_relative_error")
        ),
        "maximum_functional_interference_error": _nullable_float(
            audit.get("maximum_functional_interference_relative_error")
        ),
        "maximum_functional_sensing_error": _nullable_float(
            audit.get("functional_sensing_utility_relative_error")
        ),
        "maximum_functional_power_error": _nullable_float(
            audit.get("covariance_factor_power_relative_difference")
        ),
        "analog_design_time_seconds": _nullable_float(
            audit.get("analog_design_time_seconds")
        ),
    }


def _critical_margin_summary(
    intervals: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    fields = {
        "minimum_raw_covariance_gamma_margin": "minimum",
        "minimum_raw_covariance_normalized_gamma_margin": "minimum",
        "minimum_factorized_hbf_gamma_margin": "minimum",
        "minimum_factorized_hbf_normalized_gamma_margin": "minimum",
        "minimum_user_rate_margin_bps": "minimum",
        "raw_covariance_power_budget_margin_w": "minimum",
        "factorized_power_budget_margin_w": "minimum",
        "minimum_raw_covariance_eigenvalue": "minimum",
        "maximum_psd_projection_absolute_error": "maximum",
        "maximum_psd_projection_relative_error": "maximum",
        "global_factorization_relative_error": "maximum",
        "maximum_functional_desired_power_error": "maximum",
        "maximum_functional_interference_error": "maximum",
        "maximum_functional_sensing_error": "maximum",
        "maximum_functional_power_error": "maximum",
    }
    summary: dict[str, dict[str, Any]] = {}
    for field, direction in fields.items():
        observed = [
            (str(row.get("interval_identity", "")), _nullable_float(row.get(field)))
            for row in intervals
        ]
        observed = [(identity, value) for identity, value in observed if value is not None]
        if not observed:
            summary[field] = {
                "count": 0,
                "minimum": None,
                "median": None,
                "p10": None,
                "p90": None,
                "maximum": None,
                "worst_interval_identity": None,
            }
            continue
        values = np.asarray([value for _, value in observed], dtype=float)
        worst_index = int(np.argmin(values) if direction == "minimum" else np.argmax(values))
        summary[field] = {
            "count": int(values.size),
            "minimum": float(np.min(values)),
            "median": float(np.median(values)),
            "p10": float(np.quantile(values, 0.10, method="linear")),
            "p90": float(np.quantile(values, 0.90, method="linear")),
            "maximum": float(np.max(values)),
            "worst_interval_identity": observed[worst_index][0],
        }
    return summary


def _nullable_bool(value: Any) -> bool | None:
    return None if value is None else bool(value)


def _nullable_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _nullable_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _failure_aware_valid_only_statistics(
    values: list[Any],
    status_success_mask: list[bool],
    *,
    failure_value: float,
) -> dict[str, Any]:
    if len(values) != len(status_success_mask):
        raise ValueError("values and status_success_mask must have equal length")
    valid_values: list[float] = []
    failure_aware_values: list[float] = []
    finite_metric_count = 0
    status_success_count = int(sum(bool(value) for value in status_success_mask))
    for value, status_success in zip(values, status_success_mask):
        finite_value = _nullable_float(value)
        finite_metric_count += int(finite_value is not None)
        is_valid = bool(status_success and finite_value is not None)
        if is_valid:
            valid_values.append(float(finite_value))
            failure_aware_values.append(float(finite_value))
        else:
            failure_aware_values.append(float(failure_value))

    def summarize(array: list[float], prefix: str) -> dict[str, Any]:
        if not array:
            return {
                f"{prefix}_mean": None,
                f"{prefix}_median": None,
                f"{prefix}_p10": None,
                f"{prefix}_minimum": None,
            }
        values_array = np.asarray(array, dtype=float)
        return {
            f"{prefix}_mean": float(np.mean(values_array)),
            f"{prefix}_median": float(np.median(values_array)),
            f"{prefix}_p10": float(
                np.quantile(values_array, 0.10, method="linear")
            ),
            f"{prefix}_minimum": float(np.min(values_array)),
        }

    total_count = len(values)
    valid_count = len(valid_values)
    return {
        "status_success_count": status_success_count,
        "status_success_fraction": (
            float(status_success_count / total_count) if total_count else 0.0
        ),
        "finite_metric_count": int(finite_metric_count),
        "finite_metric_fraction": (
            float(finite_metric_count / total_count) if total_count else 0.0
        ),
        "valid_metric_count": int(valid_count),
        "valid_metric_fraction": (
            float(valid_count / total_count) if total_count else 0.0
        ),
        "success_fraction": (
            float(valid_count / total_count) if total_count else 0.0
        ),
        "failure_count": int(total_count - valid_count),
        **summarize(failure_aware_values, "failure_aware"),
        "valid_only_count": int(valid_count),
        **summarize(valid_values, "valid_only"),
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, separators=(",", ":"))
                    if isinstance(value, (list, dict))
                    else value
                    for key, value in row.items()
                }
            )


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


if __name__ == "__main__":
    main()
