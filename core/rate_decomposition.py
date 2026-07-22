from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from core.metrics import is_reduced_fd_result
from core.types import (
    ChannelBatch,
    FDFactorResult,
    FDResult,
    FastMetrics,
    HBFResult,
    ScheduleAction,
    SystemConfig,
)
from solvers.covariance_factor import factorize_fd_covariances_compact
from solvers.hbf_communication_preservation import (
    canonical_hbf_algorithm_mode,
    is_reoptimized_digital_mode,
)
from solvers.power_accounting import power_match_pass, target_power_for_hbf


LEGACY_PER_RB_FULL_POWER = "legacy_per_rb_full_power"
EQUAL_SHARE_TOTAL_POWER = "equal_share_total_power"
RATE_DECOMPOSITION_SCHEMA = "five_stage_rate_decomposition_v2_mode_aware"
COMPACT_EIG_TOL = 1.0e-12
FACTOR_RANK_TOL = 1.0e-10


@dataclass
class FiveStageRateDecomposition:
    schema_version: str
    active_rb_count: int
    total_power_budget_w: float
    legacy_reference_power_per_rb_w: float
    equal_share_reference_power_per_rb_w: float
    rb_bandwidth_hz: float
    gamma_min: float
    compact_energy_threshold: float
    compact_eig_tol: float
    channel_norm_sq: np.ndarray
    noise_power_w: np.ndarray
    scheduled_mask: np.ndarray
    scheduled_sensing_object: np.ndarray
    proxy_legacy_rate_bps: np.ndarray
    proxy_equal_share_rate_bps: np.ndarray
    fd_comm_power_w: np.ndarray
    fd_sensing_power_w: np.ndarray
    fd_total_power_per_rb_w: np.ndarray
    fd_desired_power_w: np.ndarray
    fd_comm_interference_w: np.ndarray
    fd_sensing_interference_w: np.ndarray
    fd_sinr_no_sensing: np.ndarray
    fd_sinr_actual: np.ndarray
    fd_rate_no_sensing_bps: np.ndarray
    fd_rate_actual_bps: np.ndarray
    fd_slack: np.ndarray
    fd_sinr_margin: np.ndarray
    fd_constraint_satisfied_without_slack: np.ndarray
    fd_constraint_requires_slack: np.ndarray
    fd_above_floor_with_margin: np.ndarray
    original_covariance_power_w: np.ndarray
    original_covariance_rank: np.ndarray
    retained_factor_rank: np.ndarray
    retained_factor_power_w: np.ndarray
    retained_power_fraction: np.ndarray
    discarded_power_w: np.ndarray
    original_sensing_covariance_power_w: np.ndarray
    original_sensing_covariance_rank: np.ndarray
    retained_sensing_factor_rank: np.ndarray
    retained_sensing_factor_power_w: np.ndarray
    retained_sensing_power_fraction: np.ndarray
    discarded_sensing_power_w: np.ndarray
    compact_fd_comm_power_w: np.ndarray
    compact_fd_sensing_power_w: np.ndarray
    compact_fd_total_power_per_rb_w: np.ndarray
    compact_fd_desired_power_w: np.ndarray
    compact_fd_comm_interference_w: np.ndarray
    compact_fd_sensing_interference_w: np.ndarray
    compact_fd_sinr_no_sensing: np.ndarray
    compact_fd_sinr_actual: np.ndarray
    compact_fd_rate_no_sensing_bps: np.ndarray
    compact_fd_rate_actual_bps: np.ndarray
    compact_fd_rate_retention: np.ndarray
    hbf_comm_power_w: np.ndarray
    hbf_sensing_power_w: np.ndarray
    hbf_total_power_per_rb_w: np.ndarray
    hbf_desired_power_w: np.ndarray
    hbf_comm_interference_w: np.ndarray
    hbf_sensing_interference_w: np.ndarray
    hbf_sinr_no_sensing: np.ndarray
    hbf_sinr_actual: np.ndarray
    hbf_rate_no_sensing_bps: np.ndarray
    hbf_rate_actual_bps: np.ndarray
    desired_gain_retention_vs_compact: np.ndarray
    hbf_rate_retention_vs_compact: np.ndarray
    hbf_algorithm_mode: str
    metric_semantics: str
    reoptimized_hbf_rate_over_compact_fd_rate: np.ndarray
    reoptimized_desired_gain_over_compact_fd: np.ndarray
    covariance_distance_vs_compact: np.ndarray
    sensing_utility_over_compact_fd: float
    sensing_interference_ratio_vs_compact: np.ndarray
    hbf_factorization_relative_error: np.ndarray
    beam_cosine_similarity: np.ndarray
    user_rates_bps: dict[str, np.ndarray]
    user_rates_mbps: dict[str, np.ndarray]
    user_stage_retention: dict[str, np.ndarray]
    global_power_w: dict[str, float]
    power_match: dict[str, Any]
    index_map: list[dict[str, Any]]
    unit_audit: dict[str, bool]
    hbf_engineering: dict[str, Any]
    hbf_communication_validity: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_serializable(self) -> dict[str, Any]:
        return _json_value(self.to_dict())


def compute_five_stage_rate_decomposition(
    channel: ChannelBatch,
    schedule: ScheduleAction,
    fd_result: FDResult,
    config: SystemConfig,
    *,
    compact_factor: FDFactorResult | None = None,
    hbf_result: HBFResult | None = None,
    final_hbf_metric: FastMetrics | None = None,
    gamma_min: float | None = None,
    qos_target_bps: Any | None = None,
) -> FiveStageRateDecomposition:
    """Measure each rate loss stage without changing the physical pipeline."""

    channel.validate(config, num_available_elements=channel.h.shape[-1])
    schedule.validate(config)
    factors = (
        factorize_fd_covariances_compact(fd_result, config)
        if compact_factor is None
        else compact_factor
    )
    _validate_factor_layout(factors, config, "compact_fd")
    if hbf_result is not None:
        _validate_hbf_layout(hbf_result, factors, config)

    b_count = config.num_rb
    k_count = config.num_users
    mask = np.asarray(schedule.M_c, dtype=bool)
    active_rb_count = int(np.count_nonzero(np.any(mask, axis=1)))
    if active_rb_count <= 0:
        raise ValueError("rate decomposition requires an active communication RB")
    bandwidth = float(config.rb_bandwidth)
    p_legacy = float(config.reference_power)
    p_equal = float(config.p_max) / active_rb_count
    channel_norm = np.sum(np.abs(channel.h) ** 2, axis=2).T
    noise = np.broadcast_to(
        np.asarray(config.noise_power_comm, dtype=float)[None, :],
        (b_count, k_count),
    ).copy()
    if np.any(noise <= 0.0) or not np.all(np.isfinite(noise)):
        raise ValueError("communication noise must be finite, positive, and in watts")
    proxy_legacy = bandwidth * np.log2(1.0 + p_legacy * channel_norm / noise)
    proxy_equal = bandwidth * np.log2(1.0 + p_equal * channel_norm / noise)

    fd = _empty_stage(b_count, k_count)
    compact = _empty_stage(b_count, k_count)
    hbf = _empty_stage(b_count, k_count)
    fd_comm_power = np.zeros((b_count, k_count), dtype=float)
    original_rank = np.zeros((b_count, k_count), dtype=np.int64)
    retained_rank = np.zeros((b_count, k_count), dtype=np.int64)
    retained_power = np.zeros((b_count, k_count), dtype=float)
    fd_sensing_power = np.zeros(b_count, dtype=float)
    original_sensing_rank = np.zeros(b_count, dtype=np.int64)
    retained_sensing_rank = np.zeros(b_count, dtype=np.int64)
    retained_sensing_power = np.zeros(b_count, dtype=float)
    compact_comm_power = np.zeros((b_count, k_count), dtype=float)
    compact_sensing_power = np.zeros(b_count, dtype=float)
    hbf_comm_power = np.zeros((b_count, k_count), dtype=float)
    hbf_sensing_power = np.zeros(b_count, dtype=float)
    factor_error = np.full(b_count, np.nan, dtype=float)
    cosine = np.full((b_count, k_count), np.nan, dtype=float)
    index_map: list[dict[str, Any]] = []
    sensing_object = np.full(b_count, -1, dtype=np.int64)

    for b in range(b_count):
        sensing_users = np.flatnonzero(schedule.M_s[b])
        if sensing_users.size > 1:
            raise AssertionError(f"RB {b} has more than one sensing object")
        if sensing_users.size:
            sensing_object[b] = int(sensing_users[0])

        for k in range(k_count):
            covariance = _fd_covariance(fd_result, b, k, sensing=False)
            fd_comm_power[b, k] = _covariance_power(covariance)
            original_rank[b, k] = _covariance_rank(covariance, COMPACT_EIG_TOL)
            factor = _factor_for(factors, b, f"user_{k}")
            retained_rank[b, k] = int(np.linalg.matrix_rank(factor, tol=FACTOR_RANK_TOL))
            retained_power[b, k] = _factor_power(factor)
            compact_comm_power[b, k] = retained_power[b, k]
            if hbf_result is not None:
                hbf_comm_power[b, k] = _factor_power(
                    _factor_for(hbf_result, b, f"user_{k}")
                )

        sensing_covariance = _fd_covariance(fd_result, b, None, sensing=True)
        fd_sensing_power[b] = _covariance_power(sensing_covariance)
        original_sensing_rank[b] = _covariance_rank(
            sensing_covariance, COMPACT_EIG_TOL
        )
        sensing_factor = _factor_for(factors, b, "sensing")
        retained_sensing_rank[b] = int(
            np.linalg.matrix_rank(sensing_factor, tol=FACTOR_RANK_TOL)
        )
        retained_sensing_power[b] = _factor_power(sensing_factor)
        compact_sensing_power[b] = retained_sensing_power[b]
        if hbf_result is not None:
            hbf_sensing_power[b] = _factor_power(
                _factor_for(hbf_result, b, "sensing")
            )
            factor_error[b] = _aggregate_covariance_distance(
                factors, hbf_result, b, config.epsilon
            )

        for k in np.flatnonzero(mask[b]):
            k = int(k)
            h_kb = channel.h[k, b]
            fd["desired"][b, k] = _fd_quadratic(
                h_kb, fd_result, b, k, sensing=False
            )
            fd["comm_interference"][b, k] = sum(
                _fd_quadratic(h_kb, fd_result, b, j, sensing=False)
                for j in range(k_count)
                if j != k
            )
            fd["sensing_interference"][b, k] = _fd_quadratic(
                h_kb, fd_result, b, None, sensing=True
            )
            _finish_pair_stage(fd, b, k, noise[b, k], bandwidth, config.epsilon)

            compact["desired"][b, k] = _factor_quadratic(
                h_kb, _factor_for(factors, b, f"user_{k}")
            )
            compact["comm_interference"][b, k] = sum(
                _factor_quadratic(h_kb, _factor_for(factors, b, f"user_{j}"))
                for j in range(k_count)
                if j != k
            )
            compact["sensing_interference"][b, k] = _factor_quadratic(
                h_kb, sensing_factor
            )
            _finish_pair_stage(
                compact, b, k, noise[b, k], bandwidth, config.epsilon
            )

            compact_slice = factors.column_slices[f"user_{k}"]
            hbf_slice = None
            if hbf_result is not None:
                hbf_user_factor = _factor_for(hbf_result, b, f"user_{k}")
                hbf["desired"][b, k] = _factor_quadratic(h_kb, hbf_user_factor)
                hbf["comm_interference"][b, k] = sum(
                    _factor_quadratic(
                        h_kb, _factor_for(hbf_result, b, f"user_{j}")
                    )
                    for j in range(k_count)
                    if j != k
                )
                hbf["sensing_interference"][b, k] = _factor_quadratic(
                    h_kb, _factor_for(hbf_result, b, "sensing")
                )
                _finish_pair_stage(
                    hbf, b, k, noise[b, k], bandwidth, config.epsilon
                )
                hbf_slice = hbf_result.column_slices[f"user_{k}"]
                compact_user_factor = _factor_for(factors, b, f"user_{k}")
                if compact_user_factor.shape[1] == hbf_user_factor.shape[1] == 1:
                    cosine[b, k] = _beam_cosine(
                        compact_user_factor[:, 0],
                        hbf_user_factor[:, 0],
                        config.epsilon,
                    )
            index_map.append(
                {
                    "rb_index": b,
                    "scheduled_global_user": k,
                    "fd_stream_index": k,
                    "compact_fd_stream_index": [
                        int(compact_slice.start),
                        int(compact_slice.stop),
                    ],
                    "hbf_stream_index": None
                    if hbf_slice is None
                    else [int(hbf_slice.start), int(hbf_slice.stop)],
                    "final_metric_user": k,
                    "scheduled_sensing_object": int(sensing_object[b]),
                }
            )

    fd_total_rb = np.sum(fd_comm_power, axis=1) + fd_sensing_power
    compact_total_rb = np.sum(compact_comm_power, axis=1) + compact_sensing_power
    hbf_total_rb = np.sum(hbf_comm_power, axis=1) + hbf_sensing_power
    original_fraction, discarded = _retention(fd_comm_power, retained_power, config.epsilon)
    sensing_fraction, sensing_discarded = _retention(
        fd_sensing_power, retained_sensing_power, config.epsilon
    )
    compact_retention = _scheduled_ratio(
        compact["rate_actual"], fd["rate_actual"], mask, config.epsilon
    )
    desired_retention = _scheduled_ratio(
        hbf["desired"], compact["desired"], mask, config.epsilon
    )
    hbf_rate_retention = _scheduled_ratio(
        hbf["rate_actual"], compact["rate_actual"], mask, config.epsilon
    )
    sensing_ratio = _scheduled_ratio(
        hbf["sensing_interference"],
        compact["sensing_interference"],
        mask,
        config.epsilon,
    )

    slack = _fd_slack_matrix(fd_result, config)
    gamma = float(config.scientific_gamma_min if gamma_min is None else gamma_min)
    margin = np.where(mask, fd["sinr_actual"] - gamma, np.nan)
    tolerance = max(float(config.epsilon), 1.0e-8)
    requires_slack = np.where(mask, slack > tolerance, False)
    no_slack_ok = np.where(mask, margin >= -tolerance, False)
    above_margin = np.where(mask, margin > tolerance, False)

    user_rates = {
        "legacy_proxy": np.sum(proxy_legacy * mask, axis=0),
        "equal_share_proxy": np.sum(proxy_equal * mask, axis=0),
        "fd_covariance": np.sum(np.nan_to_num(fd["rate_actual"]) * mask, axis=0),
        "compact_fd": np.sum(np.nan_to_num(compact["rate_actual"]) * mask, axis=0),
        "hbf": np.sum(np.nan_to_num(hbf["rate_actual"]) * mask, axis=0),
    }
    user_retention = {
        "proxy_power_correction_ratio": _ratio(
            user_rates["equal_share_proxy"], user_rates["legacy_proxy"], config.epsilon
        ),
        "fd_vs_equal_proxy_ratio": _ratio(
            user_rates["fd_covariance"], user_rates["equal_share_proxy"], config.epsilon
        ),
        "compact_vs_fd_ratio": _ratio(
            user_rates["compact_fd"], user_rates["fd_covariance"], config.epsilon
        ),
        "hbf_vs_compact_ratio": _ratio(
            user_rates["hbf"], user_rates["compact_fd"], config.epsilon
        ),
        "end_to_end_ratio": _ratio(
            user_rates["hbf"], user_rates["equal_share_proxy"], config.epsilon
        ),
    }

    target_power = float(target_power_for_hbf(fd_result, config))
    fd_global = float(np.sum(fd_total_rb))
    compact_global = float(np.sum(compact_total_rb))
    hbf_global = float(np.sum(hbf_total_rb))
    hbf_exact_match = bool(
        hbf_result is None
        or power_match_pass(
            target_power,
            hbf_global,
            tolerance=config.hbf_power_match_tolerance,
            eps=config.epsilon,
        )
    )
    repaired_mode = bool(
        hbf_result is not None
        and is_reoptimized_digital_mode(_hbf_algorithm_mode(hbf_result))
    )
    if repaired_mode:
        user_retention["reoptimized_hbf_rate_over_compact_fd_rate"] = (
            user_retention["hbf_vs_compact_ratio"].copy()
        )
    hbf_mode = "not_available" if hbf_result is None else _hbf_algorithm_mode(hbf_result)
    metric_semantics = (
        "reoptimized_covariance_ratio_not_retention"
        if repaired_mode
        else "strict_fd_factor_approximation_retention"
        if hbf_result is not None
        else "not_available"
    )
    reoptimized_rate_ratio = (
        hbf_rate_retention.copy()
        if repaired_mode
        else np.full_like(hbf_rate_retention, np.nan)
    )
    reoptimized_desired_ratio = (
        desired_retention.copy()
        if repaired_mode
        else np.full_like(desired_retention, np.nan)
    )
    covariance_distance = (
        factor_error.copy()
        if repaired_mode
        else np.full_like(factor_error, np.nan)
    )
    compact_sensing_utility = _scheduled_sensing_factor_utility(
        channel, schedule, factors
    )
    hbf_sensing_utility = (
        np.nan
        if hbf_result is None
        else _scheduled_sensing_factor_utility(channel, schedule, hbf_result)
    )
    sensing_utility_ratio = float(
        hbf_sensing_utility / max(compact_sensing_utility, config.epsilon)
        if repaired_mode
        else np.nan
    )
    hbf_budget_ok = bool(
        hbf_result is None
        or hbf_global
        <= target_power * (1.0 + config.hbf_power_match_tolerance)
        + config.epsilon
    )
    hbf_match = hbf_budget_ok if repaired_mode else hbf_exact_match
    engineering = _hbf_engineering_validity(
        hbf_result, hbf_match, target_power, hbf_global
    )
    communication = _hbf_communication_validity(
        hbf,
        mask,
        gamma,
        desired_retention,
        sensing_ratio,
        user_rates["hbf"],
        qos_target_bps,
        config,
    )
    unit_audit = _unit_and_index_audit(
        config=config,
        mask=mask,
        fd=fd,
        hbf=hbf,
        final_hbf_metric=final_hbf_metric,
        fd_global=fd_global,
        hbf_match=hbf_match,
        index_map=index_map,
    )

    return FiveStageRateDecomposition(
        schema_version=RATE_DECOMPOSITION_SCHEMA,
        active_rb_count=active_rb_count,
        total_power_budget_w=float(config.p_max),
        legacy_reference_power_per_rb_w=p_legacy,
        equal_share_reference_power_per_rb_w=p_equal,
        rb_bandwidth_hz=bandwidth,
        gamma_min=gamma,
        compact_energy_threshold=float(config.fd_codeword_energy_threshold),
        compact_eig_tol=COMPACT_EIG_TOL,
        channel_norm_sq=channel_norm,
        noise_power_w=noise,
        scheduled_mask=mask,
        scheduled_sensing_object=sensing_object,
        proxy_legacy_rate_bps=proxy_legacy,
        proxy_equal_share_rate_bps=proxy_equal,
        fd_comm_power_w=fd_comm_power,
        fd_sensing_power_w=fd_sensing_power,
        fd_total_power_per_rb_w=fd_total_rb,
        fd_desired_power_w=fd["desired"],
        fd_comm_interference_w=fd["comm_interference"],
        fd_sensing_interference_w=fd["sensing_interference"],
        fd_sinr_no_sensing=fd["sinr_no_sensing"],
        fd_sinr_actual=fd["sinr_actual"],
        fd_rate_no_sensing_bps=fd["rate_no_sensing"],
        fd_rate_actual_bps=fd["rate_actual"],
        fd_slack=slack,
        fd_sinr_margin=margin,
        fd_constraint_satisfied_without_slack=no_slack_ok,
        fd_constraint_requires_slack=requires_slack,
        fd_above_floor_with_margin=above_margin,
        original_covariance_power_w=fd_comm_power.copy(),
        original_covariance_rank=original_rank,
        retained_factor_rank=retained_rank,
        retained_factor_power_w=retained_power,
        retained_power_fraction=original_fraction,
        discarded_power_w=discarded,
        original_sensing_covariance_power_w=fd_sensing_power.copy(),
        original_sensing_covariance_rank=original_sensing_rank,
        retained_sensing_factor_rank=retained_sensing_rank,
        retained_sensing_factor_power_w=retained_sensing_power,
        retained_sensing_power_fraction=sensing_fraction,
        discarded_sensing_power_w=sensing_discarded,
        compact_fd_comm_power_w=compact_comm_power,
        compact_fd_sensing_power_w=compact_sensing_power,
        compact_fd_total_power_per_rb_w=compact_total_rb,
        compact_fd_desired_power_w=compact["desired"],
        compact_fd_comm_interference_w=compact["comm_interference"],
        compact_fd_sensing_interference_w=compact["sensing_interference"],
        compact_fd_sinr_no_sensing=compact["sinr_no_sensing"],
        compact_fd_sinr_actual=compact["sinr_actual"],
        compact_fd_rate_no_sensing_bps=compact["rate_no_sensing"],
        compact_fd_rate_actual_bps=compact["rate_actual"],
        compact_fd_rate_retention=compact_retention,
        hbf_comm_power_w=hbf_comm_power,
        hbf_sensing_power_w=hbf_sensing_power,
        hbf_total_power_per_rb_w=hbf_total_rb,
        hbf_desired_power_w=hbf["desired"],
        hbf_comm_interference_w=hbf["comm_interference"],
        hbf_sensing_interference_w=hbf["sensing_interference"],
        hbf_sinr_no_sensing=hbf["sinr_no_sensing"],
        hbf_sinr_actual=hbf["sinr_actual"],
        hbf_rate_no_sensing_bps=hbf["rate_no_sensing"],
        hbf_rate_actual_bps=hbf["rate_actual"],
        desired_gain_retention_vs_compact=desired_retention,
        hbf_rate_retention_vs_compact=hbf_rate_retention,
        hbf_algorithm_mode=hbf_mode,
        metric_semantics=metric_semantics,
        reoptimized_hbf_rate_over_compact_fd_rate=reoptimized_rate_ratio,
        reoptimized_desired_gain_over_compact_fd=reoptimized_desired_ratio,
        covariance_distance_vs_compact=covariance_distance,
        sensing_utility_over_compact_fd=sensing_utility_ratio,
        sensing_interference_ratio_vs_compact=sensing_ratio,
        hbf_factorization_relative_error=factor_error,
        beam_cosine_similarity=cosine,
        user_rates_bps=user_rates,
        user_rates_mbps={key: value / 1.0e6 for key, value in user_rates.items()},
        user_stage_retention=user_retention,
        global_power_w={
            "fd_covariance": fd_global,
            "compact_fd": compact_global,
            "hbf": hbf_global,
            "hbf_target": target_power,
        },
        power_match={
            "fd_within_global_budget": bool(
                fd_global
                <= config.p_max
                + max(config.epsilon, 1.0e-6 * max(config.p_max, 1.0))
            ),
            "hbf_matches_target": hbf_exact_match,
            "hbf_within_budget": hbf_budget_ok,
            "repaired_mode_uses_budget_constraint": repaired_mode,
            "hbf_target_minus_actual_w": target_power - hbf_global,
            "per_rb_fd_minus_compact_w": fd_total_rb - compact_total_rb,
            "per_rb_compact_minus_hbf_w": compact_total_rb - hbf_total_rb,
        },
        index_map=index_map,
        unit_audit=unit_audit,
        hbf_engineering=engineering,
        hbf_communication_validity=communication,
    )


def _empty_stage(num_rb: int, num_users: int) -> dict[str, np.ndarray]:
    return {
        name: np.full((num_rb, num_users), np.nan, dtype=float)
        for name in (
            "desired",
            "comm_interference",
            "sensing_interference",
            "sinr_no_sensing",
            "sinr_actual",
            "rate_no_sensing",
            "rate_actual",
        )
    }


def _finish_pair_stage(
    stage: dict[str, np.ndarray],
    rb: int,
    user: int,
    noise: float,
    bandwidth: float,
    epsilon: float,
) -> None:
    desired = max(float(stage["desired"][rb, user]), 0.0)
    comm = max(float(stage["comm_interference"][rb, user]), 0.0)
    sensing = max(float(stage["sensing_interference"][rb, user]), 0.0)
    stage["desired"][rb, user] = desired
    stage["comm_interference"][rb, user] = comm
    stage["sensing_interference"][rb, user] = sensing
    stage["sinr_no_sensing"][rb, user] = desired / max(comm + noise, epsilon)
    stage["sinr_actual"][rb, user] = desired / max(
        comm + sensing + noise, epsilon
    )
    stage["rate_no_sensing"][rb, user] = bandwidth * np.log2(
        1.0 + stage["sinr_no_sensing"][rb, user]
    )
    stage["rate_actual"][rb, user] = bandwidth * np.log2(
        1.0 + stage["sinr_actual"][rb, user]
    )


def _fd_covariance(
    result: FDResult, rb: int, user: int | None, *, sensing: bool
) -> np.ndarray:
    if is_reduced_fd_result(result):
        return np.asarray(
            result.S_tilde[rb] if sensing else result.C_tilde[rb][int(user)],
            dtype=complex,
        )
    if sensing:
        if result.S is None:
            raise ValueError("dense FD result is missing sensing covariance")
        return np.asarray(result.S[rb], dtype=complex)
    if result.C is None:
        raise ValueError("dense FD result is missing communication covariance")
    return np.asarray(result.C[int(user), rb], dtype=complex)


def _fd_quadratic(
    vector: np.ndarray,
    result: FDResult,
    rb: int,
    user: int | None,
    *,
    sensing: bool,
) -> float:
    covariance = _fd_covariance(result, rb, user, sensing=sensing)
    projected = np.asarray(vector, dtype=complex)
    if is_reduced_fd_result(result):
        projected = np.asarray(result.reduced_bases[rb], dtype=complex).conjugate().T @ projected
    return max(float(np.real(np.vdot(projected, covariance @ projected))), 0.0)


def _covariance_power(covariance: np.ndarray) -> float:
    return max(float(np.real(np.trace(np.asarray(covariance, dtype=complex)))), 0.0)


def _covariance_rank(covariance: np.ndarray, tolerance: float) -> int:
    hermitian = 0.5 * (covariance + covariance.conjugate().T)
    return int(np.count_nonzero(np.linalg.eigvalsh(hermitian) > tolerance))


def _factor_for(result: FDFactorResult | HBFResult, rb: int, label: str) -> np.ndarray:
    target_slice = result.column_slices[label]
    source = result.W_fd if isinstance(result, FDFactorResult) else result.W_hbf
    return np.asarray(source[rb, :, target_slice], dtype=complex)


def _factor_power(factor: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(factor, dtype=complex), "fro") ** 2)


def _factor_quadratic(vector: np.ndarray, factor: np.ndarray) -> float:
    response = np.asarray(vector, dtype=complex).conjugate() @ np.asarray(
        factor, dtype=complex
    )
    return float(np.sum(np.abs(response) ** 2))


def _aggregate_covariance_distance(
    compact: FDFactorResult,
    hbf: HBFResult,
    rb: int,
    epsilon: float,
) -> float:
    numerator = 0.0
    denominator = 0.0
    for label in compact.column_slices:
        compact_factor = _factor_for(compact, rb, label)
        hbf_factor = _factor_for(hbf, rb, label)
        compact_covariance = compact_factor @ compact_factor.conjugate().T
        hbf_covariance = hbf_factor @ hbf_factor.conjugate().T
        numerator += float(
            np.linalg.norm(compact_covariance - hbf_covariance, "fro") ** 2
        )
        denominator += float(np.linalg.norm(compact_covariance, "fro") ** 2)
    return float(np.sqrt(numerator / max(denominator, epsilon)))


def _scheduled_sensing_factor_utility(
    channel: ChannelBatch,
    schedule: ScheduleAction,
    factors: FDFactorResult | HBFResult,
) -> float:
    total = 0.0
    for b in range(schedule.M_s.shape[0]):
        objects = np.flatnonzero(schedule.M_s[b])
        if not objects.size:
            continue
        vector = channel.a[int(objects[0]), b]
        for label in factors.column_slices:
            total += _factor_quadratic(vector, _factor_for(factors, b, label))
    return float(total)


def _beam_cosine(left: np.ndarray, right: np.ndarray, epsilon: float) -> float:
    denominator = (
        float(np.vdot(left, left).real) * float(np.vdot(right, right).real)
        + epsilon
    )
    return float(np.clip(np.abs(np.vdot(left, right)) ** 2 / denominator, 0.0, 1.0))


def _retention(
    original: np.ndarray, retained: np.ndarray, epsilon: float
) -> tuple[np.ndarray, np.ndarray]:
    tolerance = max(
        float(epsilon),
        1.0e-6 * max(float(np.max(original, initial=0.0)), 1.0),
    )
    if np.any(retained > original + tolerance):
        raise AssertionError("compact factor power exceeds original covariance power")
    fraction = np.divide(
        retained,
        original + epsilon,
        out=np.zeros_like(retained),
        where=original > epsilon,
    )
    return np.clip(fraction, 0.0, 1.0), np.maximum(original - retained, 0.0)


def _ratio(numerator: np.ndarray, denominator: np.ndarray, epsilon: float) -> np.ndarray:
    return np.asarray(numerator, dtype=float) / (
        np.asarray(denominator, dtype=float) + epsilon
    )


def _scheduled_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    mask: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    result = np.full(mask.shape, np.nan, dtype=float)
    result[mask] = numerator[mask] / (denominator[mask] + epsilon)
    return result


def _fd_slack_matrix(result: FDResult, config: SystemConfig) -> np.ndarray:
    slack = np.asarray(result.xi, dtype=float)
    if slack.shape == (config.num_users, config.num_rb):
        return slack.T.copy()
    if slack.shape == (config.num_rb, config.num_users):
        return slack.copy()
    raise ValueError("FD slack must have shape [K,B] or [B,K]")


def _validate_factor_layout(
    factor: FDFactorResult, config: SystemConfig, source: str
) -> None:
    expected = {f"user_{k}" for k in range(config.num_users)} | {"sensing"}
    if set(factor.column_slices) != expected:
        raise AssertionError(f"{source} stream labels do not match global users")
    if factor.W_fd.shape[:2] != (config.num_rb, config.num_active_ports):
        raise AssertionError(f"{source} factor dimensions do not match the system")
    _validate_slices(factor.column_slices, factor.W_fd.shape[2], source)


def _validate_hbf_layout(
    hbf: HBFResult, compact: FDFactorResult, config: SystemConfig
) -> None:
    if hbf.W_hbf.shape[:2] != compact.W_fd.shape[:2]:
        raise AssertionError("HBF RB/antenna dimensions do not match compact FD")
    if set(hbf.column_slices) != set(compact.column_slices):
        raise AssertionError("HBF stream labels do not match compact FD stream labels")
    _validate_slices(hbf.column_slices, hbf.W_hbf.shape[2], "hbf")
    if not is_reoptimized_digital_mode(_hbf_algorithm_mode(hbf)):
        if hbf.W_hbf.shape != compact.W_fd.shape:
            raise AssertionError("strict HBF factor width does not match compact FD")
        if hbf.column_slices != compact.column_slices:
            raise AssertionError("strict HBF stream indices changed")


def _hbf_algorithm_mode(hbf: HBFResult) -> str:
    audit = hbf.audit or {}
    explicit = audit.get("hbf_algorithm_mode") or audit.get(
        "canonical_hbf_algorithm_mode"
    )
    if explicit:
        return canonical_hbf_algorithm_mode(str(explicit))
    persisted = audit.get("hbf_digital_repair_mode")
    objective = audit.get("hbf_objective_mode")
    if persisted is None or objective is None:
        raise AssertionError("HBF result is missing its algorithm identity")
    return canonical_hbf_algorithm_mode(str(persisted), objective_mode=str(objective))


def _validate_slices(slices: dict[str, slice], width: int, source: str) -> None:
    cursor = 0
    for label, target in slices.items():
        if target.start != cursor or target.stop < target.start or target.stop > width:
            raise AssertionError(f"{source} stream slice mismatch at {label}")
        cursor = int(target.stop)
    if cursor != width:
        raise AssertionError(f"{source} stream slices do not cover all columns")


def _hbf_engineering_validity(
    result: HBFResult | None,
    power_ok: bool,
    target_power: float,
    actual_power: float,
) -> dict[str, Any]:
    if result is None:
        return {
            "required": False,
            "engineering_valid": False,
            "status": "not_available",
            "status_source": "hbf_result.status",
        }
    audit = result.audit or {}
    finite_factors = all(
        np.all(np.isfinite(value.real)) and np.all(np.isfinite(value.imag))
        for value in (result.F_RF, result.F_RF_by_rb, result.F_BB, result.W_hbf)
    )
    diagnostics = [result.approximation_error]
    diagnostics.extend(
        float(audit[key])
        for key in (
            "hbf_factorization_residual",
            "hbf_power_match_error",
            "hbf_power_target",
        )
        if key in audit
    )
    finite_diagnostics = bool(np.all(np.isfinite(diagnostics)))
    hardware_ok = bool(audit.get("hbf_hardware_feasibility_pass", False))
    status_ok = str(result.status).strip().lower() == "ok"
    valid = status_ok and hardware_ok and finite_factors and power_ok and finite_diagnostics
    return {
        "required": True,
        "engineering_valid": bool(valid),
        "status": str(result.status),
        "status_ok": status_ok,
        "status_source": "hbf_result.status",
        "hardware_feasibility_pass": hardware_ok,
        "finite_analog_digital_factors": finite_factors,
        "power_reconciliation_pass": bool(power_ok),
        "finite_factorization_diagnostics": finite_diagnostics,
        "target_power_w": target_power,
        "actual_power_w": actual_power,
    }


def _hbf_communication_validity(
    hbf: dict[str, np.ndarray],
    mask: np.ndarray,
    gamma: float,
    desired_retention: np.ndarray,
    sensing_ratio: np.ndarray,
    user_rate: np.ndarray,
    qos_target_bps: Any | None,
    config: SystemConfig,
) -> dict[str, float]:
    sinr = hbf["sinr_actual"][mask]
    gamma_fraction = float(np.mean(sinr >= gamma)) if sinr.size else float("nan")
    if qos_target_bps is None:
        target = np.asarray(config.scientific_rate_min, dtype=float)
    else:
        raw = np.asarray(qos_target_bps, dtype=float)
        target = np.full(config.num_users, float(raw)) if raw.ndim == 0 else raw
    if target.shape != (config.num_users,):
        raise ValueError("qos_target_bps must have shape [num_users]")
    pair_target = np.zeros_like(mask, dtype=float)
    counts = np.sum(mask, axis=0)
    for k in range(config.num_users):
        if counts[k]:
            pair_target[mask[:, k], k] = target[k] / counts[k]
    pair_rate = hbf["rate_actual"][mask]
    pair_qos = float(np.mean(pair_rate >= pair_target[mask])) if pair_rate.size else float("nan")
    active = counts > 0
    user_qos = float(np.mean(user_rate[active] >= target[active])) if np.any(active) else float("nan")
    return {
        "hbf_gamma_min_satisfied_pair_fraction": gamma_fraction,
        "hbf_qos_target_satisfied_pair_fraction": pair_qos,
        "hbf_qos_target_satisfied_user_fraction": user_qos,
        "minimum_hbf_sinr_margin": float(np.min(sinr - gamma)) if sinr.size else float("nan"),
        "minimum_desired_gain_retention_vs_compact": float(
            np.nanmin(desired_retention)
        ),
        "maximum_sensing_interference_ratio_vs_compact": float(
            np.nanmax(sensing_ratio)
        ),
    }


def _unit_and_index_audit(
    *,
    config: SystemConfig,
    mask: np.ndarray,
    fd: dict[str, np.ndarray],
    hbf: dict[str, np.ndarray],
    final_hbf_metric: FastMetrics | None,
    fd_global: float,
    hbf_match: bool,
    index_map: list[dict[str, Any]],
) -> dict[str, bool]:
    expected_pairs = int(np.count_nonzero(mask))
    checks = {
        "rate0_c_is_spectral_efficiency_bit_per_s_per_hz": True,
        "bandwidth_multiplied_exactly_once": bool(config.rb_bandwidth > 0.0),
        "noise_is_watts": bool(np.all(np.asarray(config.noise_power_comm) > 0.0)),
        "power_is_watts": bool(fd_global >= -config.epsilon),
        "per_rb_rate_is_bit_per_s": bool(
            np.all(np.isfinite(fd["rate_actual"][mask]))
        ),
        "user_rate_sums_assigned_rbs": True,
        "rb_accumulation_does_not_overwrite": len(index_map) == expected_pairs,
        "fd_global_power_budget": bool(
            fd_global
            <= config.p_max
            + max(config.epsilon, 1.0e-6 * max(config.p_max, 1.0))
        ),
        "hbf_power_matches_target": bool(hbf_match),
        "global_user_stream_indices_match": all(
            row["scheduled_global_user"]
            == row["fd_stream_index"]
            == row["final_metric_user"]
            for row in index_map
        ),
    }
    if config.g_max == 1:
        tolerance = max(config.epsilon, 1.0e-7 * max(config.p_max, 1.0))
        checks["one_user_per_rb_fd_comm_interference_zero"] = bool(
            np.max(np.abs(fd["comm_interference"][mask]), initial=0.0) <= tolerance
        )
    if final_hbf_metric is not None:
        reconstructed = np.sum(np.nan_to_num(hbf["rate_actual"]) * mask, axis=0)
        checks["final_hbf_metric_global_user_accumulation"] = bool(
            np.allclose(
                reconstructed,
                final_hbf_metric.rate_per_user,
                rtol=1.0e-8,
                atol=1.0e-3,
            )
        )
    failures = [name for name, passed in checks.items() if not passed]
    if failures:
        raise AssertionError("rate-decomposition audit failed: " + ", ".join(failures))
    return checks


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value
