from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from core.config import load_config
from core.metrics import aggregate_cycle_metrics, compute_fast_reward, compute_top_reward
from core.sensing_objective import (
    NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
    WEIGHTED_SUM_ILLUMINATION,
)
from core.types import ChannelBatch, FDResult, HBFResult, ScheduleAction, SystemConfig
from solvers.codeword_gap import realized_hbf_gap_and_metrics
from solvers.hbf_communication_preservation import (
    FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE,
    effective_hbf_algorithm_hash,
    full_covariance_sensing_first_hbf_config,
)
from solvers.hbf_full_covariance import (
    FullCovarianceDigitalResult,
    solve_fixed_analog_full_covariance_sensing_first,
)
from train.stage1_common import config_hash


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    normalized_config = _config(NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION)
    weighted_config = _config(WEIGHTED_SUM_ILLUMINATION)
    analog, channel, schedule = _case(normalized_config)
    weights = np.ones(
        (normalized_config.num_objects, normalized_config.num_rb), dtype=float
    )
    preservation = full_covariance_sensing_first_hbf_config()

    old_started = time.perf_counter()
    old_result = solve_fixed_analog_full_covariance_sensing_first(
        analog,
        channel.h,
        channel.a,
        schedule,
        weighted_config,
        weighted_config.p_max,
        preservation,
        sensing_weights=weights,
    )
    old_runtime = time.perf_counter() - old_started

    new_started = time.perf_counter()
    new_result = solve_fixed_analog_full_covariance_sensing_first(
        analog,
        channel.h,
        channel.a,
        schedule,
        normalized_config,
        normalized_config.p_max,
        preservation,
        sensing_weights=weights,
    )
    new_runtime = time.perf_counter() - new_started

    deployment = _hbf_result(new_result, analog)
    fd_result = _fd_result(new_result, analog, normalized_config)
    gap = realized_hbf_gap_and_metrics(
        channel,
        fd_result,
        schedule,
        normalized_config,
        hbf_result=deployment,
        hbf_preservation_config=preservation,
        sensing_weights=weights,
    )
    fast_reward, fast_breakdown = compute_fast_reward(
        gap.hbf_metric,
        rate_min=np.zeros(normalized_config.num_users),
        queue_lengths=np.zeros(normalized_config.num_users),
        fd_result=None,
        schedule=schedule,
        config=normalized_config,
    )
    cycle = aggregate_cycle_metrics(
        [gap.hbf_metric],
        duration=1,
        tau_sw=0.0,
        e_sw=0.0,
        config=normalized_config,
    )
    top_reward, top_breakdown = compute_top_reward(
        cycle,
        rate_min=np.zeros(normalized_config.num_users),
        queue_lengths=np.zeros(normalized_config.num_users),
        config=normalized_config,
    )
    audit = gap.hbf_result.audit or {}
    payload = {
        "case_identity": "tiny_deterministic_1user_4object_4rb_2antenna_2rf",
        "smoke_physical_config_hash": config_hash(normalized_config),
        "old_m4_effective_hash": effective_hbf_algorithm_hash(
            preservation,
            system_config=weighted_config,
            realized_gap_schema_version="v2",
        ),
        "new_m4_effective_hash": effective_hbf_algorithm_hash(
            preservation,
            system_config=normalized_config,
            realized_gap_schema_version="v2",
        ),
        "old_mode": weighted_config.sensing_objective_mode,
        "new_mode": normalized_config.sensing_objective_mode,
        "assigned_sensing_rb_count_by_object": audit.get(
            "assigned_sensing_rb_count_by_object"
        ),
        "required_sensing_object_indices": audit.get(
            "required_sensing_object_indices"
        ),
        "sensing_reference_by_object": audit.get(
            "sensing_reference_by_object"
        ),
        "sensing_reference_valid": audit.get("sensing_reference_valid"),
        "sensing_reference_reuse_match": audit.get(
            "sensing_reference_reuse_match"
        ),
        "sensing_reference_power_w": audit.get("sensing_reference_power_w"),
        "sensing_required_object_coverage_valid": audit.get(
            "sensing_required_object_coverage_valid"
        ),
        "sensing_illumination_raw_by_object": audit.get(
            "sensing_illumination_raw_by_object"
        ),
        "sensing_normalized_raw_by_object": audit.get(
            "sensing_normalized_raw_by_object"
        ),
        "sensing_normalized_raw_min": audit.get(
            "sensing_normalized_raw_min"
        ),
        "sensing_normalized_raw_mean": audit.get(
            "sensing_normalized_raw_mean"
        ),
        "sensing_utility_raw": audit.get("sensing_utility_raw"),
        "sensing_illumination_hbf_by_object": audit.get(
            "sensing_illumination_hbf_by_object"
        ),
        "sensing_normalized_hbf_by_object": audit.get(
            "sensing_normalized_hbf_by_object"
        ),
        "sensing_normalized_hbf_min": audit.get(
            "sensing_normalized_hbf_min"
        ),
        "sensing_normalized_hbf_mean": audit.get(
            "sensing_normalized_hbf_mean"
        ),
        "sensing_utility_hbf": audit.get("sensing_utility_hbf"),
        "worst_sensing_object_raw": audit.get("worst_sensing_object_raw"),
        "worst_sensing_object_hbf": audit.get("worst_sensing_object_hbf"),
        "sensing_reward_authority": audit.get("sensing_reward_authority"),
        "legacy_weighted_sum_sensing_calibration_status": audit.get(
            "legacy_weighted_sum_sensing_calibration_status"
        ),
        "old_total_m4_runtime_seconds": old_runtime,
        "new_total_m4_runtime_seconds": new_runtime,
        "old_stage2_runtime_seconds": old_result.audit.get(
            "stage2_solve_time"
        ),
        "new_stage2_runtime_seconds": new_result.audit.get(
            "stage2_solve_time"
        ),
        "old_solver_status": old_result.status,
        "new_solver_status": new_result.status,
        "stage1_status": audit.get("full_covariance_stage1_status"),
        "stage2_status": audit.get("full_covariance_stage2_status"),
        "gamma_status": audit.get("post_gamma_status"),
        "rate_status": audit.get("post_rate_target_status"),
        "power_status": audit.get("post_power_status"),
        "factorization_status": audit.get("post_factorization_status"),
        "raw_covariance_gamma_fraction": audit.get(
            "raw_covariance_gamma_fraction"
        ),
        "factorized_hbf_gamma_fraction": audit.get(
            "factorized_hbf_gamma_fraction"
        ),
        "physical_power_budget_valid": audit.get(
            "physical_power_budget_valid"
        ),
        "sensing_stage2_scalar_epigraph_variable_count": audit.get(
            "sensing_stage2_scalar_epigraph_variable_count"
        ),
        "sensing_stage2_object_constraint_count": audit.get(
            "sensing_stage2_object_constraint_count"
        ),
        "sensing_stage2_psd_cone_dimensions_changed": audit.get(
            "sensing_stage2_psd_cone_dimensions_changed"
        ),
        "sensing_stage2_sdp_solve_count": audit.get(
            "sensing_stage2_sdp_solve_count"
        ),
        "old_sensing_stage2_scalar_epigraph_variable_count": 0,
        "old_sensing_stage2_object_constraint_count": 0,
        "old_sensing_stage2_psd_cone_dimensions_changed": False,
        "old_sensing_stage2_sdp_solve_count": 1,
        "fast_metric_sensing_score": gap.hbf_metric.sensing_score,
        "fast_reward": fast_reward,
        "fast_sensing_term": fast_breakdown["fast_sensing_term"],
        "top_reward": top_reward,
        "top_sensing_term": top_breakdown["sensing_term"],
        "cycle_sensing_avg": cycle.sensing_avg,
        "all_exported_values_finite_or_null": True,
    }
    finite_payload = _json_value(payload)
    payload["all_exported_values_finite_or_null"] = _all_finite(finite_payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(_json_value(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_json_value(payload), indent=2, sort_keys=True))


def _config(mode: str) -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 4,
            "num_users": 1,
            "num_objects": 4,
            "num_fa": 2,
            "num_candidate_ports": 4,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "hbf_num_rf_chains": 2,
            "hbf_architecture": "optimized_ps",
            "hbf_fas_per_cluster": 1,
            "hbf_rf_chains_per_cluster": 1,
            "hbf_elements_per_ttd": 1,
            "hbf_ttd_enabled": False,
            "hbf_max_iterations": 2,
            "hbf_num_initializations": 1,
            "rb_frequencies": [28.0e9, 28.1e9, 28.2e9, 28.3e9],
            "g_max": 1,
            "u_max": 1,
            "noise_power_comm": [1.0e-3],
            "noise_power_sensing": [1.0e-3] * 4,
            "scientific_gamma_min": 0.05,
            "scientific_rate_min": [1.0],
            "traffic_arrival_lambda": [0.0],
            "initial_queue_bits": [0.0],
            "p_max": 1.0,
            "sensing_objective_mode": mode,
            "sensing_min_weight": 1.0,
            "sensing_mean_weight": 0.05,
            "sensing_reference_epsilon": 1.0e-12,
            "sensing_require_all_objects": True,
        }
    )
    return SystemConfig.from_dict(raw)


def _case(config: SystemConfig) -> tuple[np.ndarray, ChannelBatch, ScheduleAction]:
    analog = np.repeat(
        np.array([[[2.0, 0.0], [0.0, 1.0]]], dtype=complex),
        config.num_rb,
        axis=0,
    )
    communication = np.repeat(
        np.array([[[1.0, 0.2]]], dtype=complex), config.num_rb, axis=1
    )
    sensing = np.zeros(
        (config.num_objects, config.num_rb, config.num_active_ports),
        dtype=complex,
    )
    directions = np.array(
        [[1.0, 0.15], [0.8, 0.6], [0.45, 0.9], [0.1, 1.0]],
        dtype=complex,
    )
    for u in range(config.num_objects):
        sensing[u, :, :] = directions[u]
    schedule = ScheduleAction(
        M_c=np.ones((config.num_rb, config.num_users), dtype=bool),
        M_s=np.eye(config.num_rb, config.num_objects, dtype=bool),
    )
    schedule.validate(config)
    return analog, ChannelBatch(h=communication, a=sensing), schedule


def _hbf_result(
    result: FullCovarianceDigitalResult, analog: np.ndarray
) -> HBFResult:
    audit = {
        **result.audit,
        "hbf_algorithm_mode": (
            FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE
        ),
        "hbf_power_before_normalization": float(
            np.sum(np.abs(result.reconstruction) ** 2)
        ),
        "hbf_normalization_factor": 1.0,
        "zero_target_power": False,
    }
    return HBFResult(
        F_RF=analog[0],
        F_BB=result.digital_by_rb,
        W_hbf=result.reconstruction,
        column_slices=result.column_slices,
        approximation_error=0.0,
        audit=audit,
        F_RF_by_rb=analog,
        stream_map=result.stream_map,
        status=result.status,
    )


def _fd_result(
    result: FullCovarianceDigitalResult,
    analog: np.ndarray,
    config: SystemConfig,
) -> FDResult:
    C = np.zeros(
        (
            config.num_users,
            config.num_rb,
            config.num_active_ports,
            config.num_active_ports,
        ),
        dtype=complex,
    )
    S = np.zeros(
        (config.num_rb, config.num_active_ports, config.num_active_ports),
        dtype=complex,
    )
    for b in range(config.num_rb):
        F = analog[b]
        for k in range(config.num_users):
            C[k, b] = F @ result.C_BB[k, b] @ F.conjugate().T
        S[b] = F @ result.S_BB[b] @ F.conjugate().T
    return FDResult(
        C=C,
        S=S,
        xi=result.xi,
        objective_value=result.objective_value,
        status="optimal",
    )


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def _all_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(_all_finite(item) for item in value)
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return bool(np.isfinite(value))
    return False


if __name__ == "__main__":
    main()
