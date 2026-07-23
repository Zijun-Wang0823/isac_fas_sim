from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from core.ports import default_port_indices
from core.rate_domain import evaluate_rate_domain
from core.sensing_objective import (
    FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    FixedSensingReference,
    NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
    build_sensing_objective_context,
    sensing_metrics_from_pair_illumination,
)
from core.types import (
    CSISummaryFeatures,
    ChannelBatch,
    FDFactorResult,
    FDResult,
    FastMetrics,
    HBFResult,
    ScheduleAction,
    SystemConfig,
)
from policies.feature_extractors import extract_csi_summary_features
from solvers.covariance_factor import factorize_fd_covariances_compact
from solvers.hbf_communication_preservation import (
    HBFCommunicationPreservationConfig,
    canonical_hbf_algorithm_mode,
    is_reoptimized_digital_mode,
)
from solvers.hbf_als import approximate_hbf
from solvers.hbf_analog_refinement import AnalogDesignConfig
from solvers.hbf_hardware import (
    AvailableArrayView,
    HBFAnalogParameters,
    build_available_array_view,
)
from solvers.hbf_full_covariance import evaluate_factor_performance
from solvers.fd_sdp import _gamma_matrix, _sensing_weights
from solvers.power_accounting import (
    factor_total_power,
    power_match_error,
    power_match_pass,
    target_power_for_hbf,
)


GAP_FEATURE_NAMES = (
    "chordal",
    "phase_aligned_euclidean",
    "projection_residual",
    "intended_gain_ratio",
    "gain_loss_db_normalized",
    "gain_loss_clipped",
)
COVARIANCE_REALIZED_GAP_FEATURE_NAMES = (
    "mean_communication_covariance_gap",
    "maximum_communication_covariance_gap",
    "mean_sensing_covariance_gap",
    "maximum_sensing_covariance_gap",
    "mean_normalized_one_sided_desired_gain_loss",
    "mean_normalized_communication_sensing_validity_loss",
)
STRICT_REALIZED_GAP_SCHEMA_NAME = "historical_factor_space_realized_gap"
STRICT_REALIZED_GAP_SCHEMA_VERSION = "v1"
REOPTIMIZED_REALIZED_GAP_SCHEMA_NAME = "covariance_semantic_realized_gap"
REOPTIMIZED_REALIZED_GAP_SCHEMA_VERSION = "v2"


@dataclass
class PreDecisionGap:
    pre_gap_comm: np.ndarray
    pre_gap_sense: np.ndarray
    rb_summary: np.ndarray
    feature_names: tuple[str, ...] = GAP_FEATURE_NAMES


@dataclass
class RealizedGap:
    rb_summary: np.ndarray
    rows: list[dict[str, Any]]
    hbf_metric: FastMetrics
    fd_power: float
    hbf_power_before: float
    hbf_power_after: float
    hbf_normalization_factor: float
    hbf_power_target: float
    hbf_power_match_error: float
    hbf_power_match_pass: bool
    hbf_zero_target_power: bool
    hbf_result: HBFResult
    realized_gap_schema_name: str
    realized_gap_schema_version: str
    realized_gap_feature_names: tuple[str, ...]


def attach_gap_features(
    csi: CSISummaryFeatures,
    gap: PreDecisionGap,
    *,
    previous_realized_gap_summary: np.ndarray | None = None,
) -> CSISummaryFeatures:
    return CSISummaryFeatures(
        g_c=csi.g_c,
        g_s=csi.g_s,
        rate0_c=csi.rate0_c,
        scnr0_s=csi.scnr0_s,
        rho_cc=csi.rho_cc,
        rho_cs=csi.rho_cs,
        rho_ss=csi.rho_ss,
        pre_gap_comm=gap.pre_gap_comm,
        pre_gap_sense=gap.pre_gap_sense,
        previous_realized_gap_summary=previous_realized_gap_summary,
    )


def compute_predecision_gap(
    channel: ChannelBatch,
    config: SystemConfig,
    *,
    available_array_view: AvailableArrayView | None = None,
) -> PreDecisionGap:
    n_available = int(channel.h.shape[-1])
    channel.validate(config, num_available_elements=n_available)
    view = (
        build_available_array_view(config, default_port_indices(config))
        if available_array_view is None
        else available_array_view
    )
    if view.num_available_elements != n_available:
        raise ValueError("available_array_view does not match the channel rows")
    num_links = config.num_users + config.num_objects
    reference = np.zeros((config.num_rb, n_available, num_links), dtype=complex)
    for b in range(config.num_rb):
        for k in range(config.num_users):
            reference[b, :, k] = _unit(channel.h[k, b])
        for u in range(config.num_objects):
            reference[b, :, config.num_users + u] = _unit(channel.a[u, b])
    slices = {
        **{f"user_{k}": slice(k, k + 1) for k in range(config.num_users)},
        "sensing": slice(config.num_users, num_links),
    }
    projected = approximate_hbf(
        FDFactorResult(W_fd=reference, column_slices=slices),
        config,
        normalize_power=False,
        available_array_view=view,
    ).W_hbf
    comm = np.zeros((config.num_users, config.num_rb, len(GAP_FEATURE_NAMES)), dtype=float)
    sense = np.zeros((config.num_objects, config.num_rb, len(GAP_FEATURE_NAMES)), dtype=float)
    for k in range(config.num_users):
        for b in range(config.num_rb):
            ref = reference[b, :, k]
            hbf = projected[b, :, k]
            comm[k, b] = _rank_one_feature_vector(ref, hbf, channel.h[k, b], config.epsilon)
    for u in range(config.num_objects):
        for b in range(config.num_rb):
            column = config.num_users + u
            ref = reference[b, :, column]
            hbf = projected[b, :, column]
            sense[u, b] = _rank_one_feature_vector(ref, hbf, channel.a[u, b], config.epsilon)
    rb_summary = _rb_gap_summary(comm, sense)
    return PreDecisionGap(pre_gap_comm=comm, pre_gap_sense=sense, rb_summary=rb_summary)


def csi_with_predecision_gap(
    channel: ChannelBatch,
    config: SystemConfig,
    *,
    previous_realized_gap_summary: np.ndarray | None = None,
    available_array_view: AvailableArrayView | None = None,
) -> tuple[CSISummaryFeatures, PreDecisionGap]:
    csi = extract_csi_summary_features(
        channel.h,
        channel.a,
        config.noise_power_comm,
        config.noise_power_sensing,
        config.reference_power,
        config.epsilon,
    )
    gap = compute_predecision_gap(
        channel, config, available_array_view=available_array_view
    )
    if config.layer2_gap_input_mode == "disabled":
        return csi, gap
    previous = (
        previous_realized_gap_summary
        if config.layer2_gap_input_mode == "predecision_and_history"
        else None
    )
    return attach_gap_features(csi, gap, previous_realized_gap_summary=previous), gap


def realized_hbf_gap_and_metrics(
    channel: ChannelBatch,
    fd_result: FDResult,
    schedule: ScheduleAction,
    config: SystemConfig,
    *,
    available_array_view: AvailableArrayView | None = None,
    hbf_result: HBFResult | None = None,
    hbf_preservation_config: HBFCommunicationPreservationConfig | None = None,
    qos_target_bps: np.ndarray | None = None,
    gamma_min: float | None = None,
    sensing_weights: np.ndarray | None = None,
    analog_design_config: AnalogDesignConfig | None = None,
    fixed_analog_parameters: HBFAnalogParameters | None = None,
    fixed_sensing_reference: FixedSensingReference | None = None,
) -> RealizedGap:
    n_available = int(channel.h.shape[-1])
    channel.validate(config, num_available_elements=n_available)
    schedule.validate(config)
    view = (
        build_available_array_view(config, default_port_indices(config))
        if available_array_view is None
        else available_array_view
    )
    factors = factorize_fd_covariances_compact(fd_result, config)
    target_power = target_power_for_hbf(fd_result, config)
    preservation = (
        HBFCommunicationPreservationConfig()
        if hbf_preservation_config is None
        else hbf_preservation_config
    )
    resolved_gamma = _gamma_matrix(
        config.scientific_gamma_min if gamma_min is None else gamma_min, config
    )
    resolved_sensing_weights = _sensing_weights(sensing_weights, config)
    fd_reference_metrics = evaluate_factor_performance(
        factors.W_fd,
        factors.column_slices,
        channel.h,
        channel.a,
        schedule,
        config,
        resolved_gamma,
        resolved_sensing_weights,
    )
    fd_status_accepted = str(fd_result.status).strip().lower() in set(
        config.accepted_fd_statuses
    )
    fd_maximum_slack_w = float(np.max(np.asarray(fd_result.xi), initial=0.0))
    fd_slack_comparable = bool(fd_maximum_slack_w <= 1.0e-8)
    normalized_sensing_objective = bool(
        config.sensing_objective_mode
        in {
            NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
            FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
        }
    )
    fd_upper_comparable = bool(
        fd_status_accepted
        and fd_slack_comparable
        and not normalized_sensing_objective
    )
    fd_upper_reason = (
        ""
        if fd_upper_comparable
        else "sensing_objective_semantics_mismatch"
        if normalized_sensing_objective
        else "fd_status_not_accepted"
        if not fd_status_accepted
        else "fd_slack_exceeds_comparison_tolerance"
    )
    deployment_hbf = (
        approximate_hbf(
            factors,
            config,
            target_power=target_power,
            available_array_view=view,
            preservation_config=preservation,
            schedule=schedule,
            channel=channel,
            qos_target_bps=qos_target_bps,
            gamma_min=gamma_min,
            sensing_weights=resolved_sensing_weights,
            fd_upper_sensing_utility=float(
                fd_reference_metrics["sensing_utility"]
            ),
            fd_upper_comparable=fd_upper_comparable,
            fd_upper_noncomparable_reason=fd_upper_reason,
            analog_design_config=analog_design_config,
            fixed_analog_parameters=fixed_analog_parameters,
            fixed_sensing_reference=fixed_sensing_reference,
        )
        if hbf_result is None
        else hbf_result
    )
    _validate_hbf_factor_layout(deployment_hbf, factors, config)
    sensing_reference_power = float(
        (deployment_hbf.audit or {}).get("power_budget_w", target_power)
    )
    sensing_context = build_sensing_objective_context(
        np.asarray(deployment_hbf.F_RF_by_rb, dtype=complex),
        channel.a,
        schedule,
        resolved_sensing_weights,
        sensing_reference_power,
        config,
        fixed_reference=fixed_sensing_reference,
    )
    stored_references = (deployment_hbf.audit or {}).get(
        "sensing_reference_by_object"
    )
    sensing_reference_reuse_match = True
    if (
        config.sensing_objective_mode
        in {
            NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
            FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
        }
        and stored_references is not None
    ):
        stored_reference_values = np.asarray(stored_references, dtype=float)
        sensing_reference_reuse_match = bool(
            stored_reference_values.shape
            == sensing_context.reference_by_object.shape
            and np.allclose(
                stored_reference_values,
                sensing_context.reference_by_object,
                rtol=1.0e-12,
                atol=0.0,
            )
        )
        if not sensing_reference_reuse_match:
            raise ValueError(
                "factorized-HBF sensing references do not match the solver references"
            )
    comm_fd: dict[tuple[int, int], np.ndarray] = {}
    comm_hbf: dict[tuple[int, int], np.ndarray] = {}
    sense_fd: dict[int, np.ndarray] = {}
    sense_hbf: dict[int, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    fd_power = 0.0
    hbf_power_before = float(
        (deployment_hbf.audit or {}).get(
            "hbf_power_before_normalization", factor_total_power(deployment_hbf.W_hbf)
        )
    )

    for b in range(config.num_rb):
        for k in np.flatnonzero(schedule.M_c[b]):
            fd_slice = factors.column_slices[f"user_{int(k)}"]
            hbf_slice = deployment_hbf.column_slices[f"user_{int(k)}"]
            fd_factor = factors.W_fd[b, :, fd_slice]
            hbf_factor = deployment_hbf.W_hbf[b, :, hbf_slice]
            comm_fd[(int(b), int(k))] = fd_factor
            comm_hbf[(int(b), int(k))] = hbf_factor
            fd_power += _factor_power(fd_factor)
        if np.any(schedule.M_s[b]):
            fd_slice = factors.column_slices["sensing"]
            hbf_slice = deployment_hbf.column_slices["sensing"]
            fd_factor = factors.W_fd[b, :, fd_slice]
            hbf_factor = deployment_hbf.W_hbf[b, :, hbf_slice]
            sense_fd[int(b)] = fd_factor
            sense_hbf[int(b)] = hbf_factor
            fd_power += _factor_power(fd_factor)

    fd_power_exact = target_power_for_hbf(fd_result, config)
    fd_power = float(fd_power_exact)
    audit = deployment_hbf.audit or {}
    raw_scale = audit.get("hbf_normalization_factor", 1.0)
    scale = 1.0 if raw_scale is None else float(raw_scale)
    zero_target_power = bool(audit.get("zero_target_power", fd_power_exact <= config.epsilon))
    hbf_power_after = factor_total_power(deployment_hbf.W_hbf)
    match_error = power_match_error(fd_power_exact, hbf_power_after, config.epsilon)
    match_pass = power_match_pass(
        fd_power_exact,
        hbf_power_after,
        tolerance=config.hbf_power_match_tolerance,
        eps=config.epsilon,
    )
    algorithm_mode = _audit_algorithm_mode(audit)
    repaired_mode = is_reoptimized_digital_mode(algorithm_mode)
    budget_pass = bool(
        np.isfinite(hbf_power_after)
        and hbf_power_after
        <= fd_power_exact * (1.0 + config.hbf_power_match_tolerance)
        + config.epsilon
    )
    accepted_power = budget_pass if repaired_mode else match_pass
    active_gamma = config.scientific_gamma_min if gamma_min is None else float(gamma_min)

    actual_metric_started = time.perf_counter()
    desired_by_pair = np.zeros((config.num_rb, config.num_users), dtype=float)
    comm_interference_by_pair = np.zeros_like(desired_by_pair)
    sensing_interference_by_pair = np.zeros_like(desired_by_pair)
    hbf_qos_residual = np.zeros((config.num_users, config.num_rb), dtype=float)
    for b in range(config.num_rb):
        for k in np.flatnonzero(schedule.M_c[b]):
            h = channel.h[int(k), b]
            desired = _channel_factor_gain(h, comm_hbf.get((int(b), int(k))))
            inter_user = sum(
                _channel_factor_gain(h, factor)
                for (bb, kk), factor in comm_hbf.items()
                if bb == int(b) and kk != int(k)
            )
            sensing_interference = _channel_factor_gain(h, sense_hbf.get(int(b)))
            interference_noise = inter_user + sensing_interference + config.noise_power_comm[int(k)]
            desired_by_pair[b, int(k)] = desired
            comm_interference_by_pair[b, int(k)] = inter_user
            sensing_interference_by_pair[b, int(k)] = sensing_interference
            hbf_qos_residual[int(k), b] = max(
                active_gamma * interference_noise - desired,
                0.0,
            )
    rate_domain = evaluate_rate_domain(
        desired_by_pair,
        comm_interference_by_pair,
        sensing_interference_by_pair,
        np.asarray(config.noise_power_comm, dtype=float),
        np.asarray(schedule.M_c, dtype=bool),
        float(config.rb_bandwidth),
    )
    sinr = rate_domain.sinr
    rate_per_user = rate_domain.rate_per_user_bps
    pair_illumination = np.zeros(
        (config.num_objects, config.num_rb), dtype=float
    )
    for b in range(config.num_rb):
        total_factors = [
            factor for (bb, _), factor in comm_hbf.items() if bb == int(b)
        ]
        if int(b) in sense_hbf:
            total_factors.append(sense_hbf[int(b)])
        for u in np.flatnonzero(schedule.M_s[b]):
            pair_illumination[int(u), b] = sum(
                _channel_factor_gain(channel.a[int(u), b], factor)
                for factor in total_factors
            )
    sensing_metrics = sensing_metrics_from_pair_illumination(
        pair_illumination, sensing_context
    )
    actual_hbf_metric_available = bool(
        audit.get(
            "actual_hbf_metric_available",
            str(deployment_hbf.status) == "ok",
        )
        and rate_domain.valid
    )
    actual_hbf_reward_authority_confirmed = bool(
        actual_hbf_metric_available
        and str(deployment_hbf.status) == "ok"
        and sensing_metrics.get("sensing_metric_valid", False)
        and sensing_metrics.get("sensing_utility") is not None
        and np.isfinite(float(sensing_metrics["sensing_utility"]))
    )
    sensing_score = (
        sensing_metrics["sensing_utility"]
        if actual_hbf_metric_available
        else 0.0
    )
    if sensing_score is None:
        sensing_score = 0.0
    hbf_metric = FastMetrics(
        sinr=sinr,
        rate_per_user=rate_per_user,
        sensing_score=float(sensing_score),
        total_power=float(hbf_power_after),
        backend="HBF",
        qos_residual=hbf_qos_residual,
        active_users=np.any(schedule.M_c, axis=0),
        sensing_score_valid=actual_hbf_reward_authority_confirmed,
    )
    audit["actual_hbf_metric_seconds"] = float(
        audit.get("actual_hbf_metric_seconds", 0.0)
        + time.perf_counter()
        - actual_metric_started
    )

    covariance_semantics = is_reoptimized_digital_mode(algorithm_mode)
    for (b, k), fd_factor in comm_fd.items():
        hbf_factor = comm_hbf[(b, k)]
        gap_values = (
            covariance_semantic_gap(
                fd_factor,
                hbf_factor,
                channel.h[k, b],
                validity_loss=max(active_gamma - sinr[b, k], 0.0)
                / max(active_gamma, config.epsilon),
                eps=config.epsilon,
            )
            if covariance_semantics
            else factor_gap_dict(
                fd_factor, hbf_factor, channel.h[k, b], config.epsilon
            )
        )
        rows.append(
            {
                "kind": "comm",
                "rb": b,
                "index": k,
                **gap_values,
            }
        )
    for b, fd_factor in sense_fd.items():
        hbf_factor = sense_hbf[b]
        for u in np.flatnonzero(schedule.M_s[b]):
            gap_values = (
                covariance_semantic_gap(
                    fd_factor,
                    hbf_factor,
                    channel.a[int(u), b],
                    validity_loss=None,
                    eps=config.epsilon,
                )
                if covariance_semantics
                else factor_gap_dict(
                    fd_factor,
                    hbf_factor,
                    channel.a[int(u), b],
                    config.epsilon,
                )
            )
            rows.append(
                {
                    "kind": "sense",
                    "rb": b,
                    "index": int(u),
                    **gap_values,
                }
            )
    schema_name = (
        REOPTIMIZED_REALIZED_GAP_SCHEMA_NAME
        if covariance_semantics
        else STRICT_REALIZED_GAP_SCHEMA_NAME
    )
    schema_version = (
        REOPTIMIZED_REALIZED_GAP_SCHEMA_VERSION
        if covariance_semantics
        else STRICT_REALIZED_GAP_SCHEMA_VERSION
    )
    feature_names = (
        COVARIANCE_REALIZED_GAP_FEATURE_NAMES
        if covariance_semantics
        else GAP_FEATURE_NAMES
    )
    rb_summary = realized_rows_to_rb_summary(
        rows, config, covariance_semantics=covariance_semantics
    )
    inherited_rate_domain_seconds = float(
        deployment_hbf.audit.get("rate_domain_checks_seconds", 0.0)
    )
    deployment_hbf.audit.update(
        {
            **sensing_context.audit(),
            "sensing_illumination_hbf_by_object": (
                sensing_metrics["sensing_illumination_by_object"]
                if actual_hbf_metric_available
                else None
            ),
            "sensing_normalized_hbf_by_object": (
                sensing_metrics["sensing_normalized_by_object"]
                if actual_hbf_metric_available
                else None
            ),
            "sensing_normalized_hbf_min": (
                sensing_metrics["sensing_normalized_min"]
                if actual_hbf_metric_available
                else None
            ),
            "sensing_normalized_hbf_mean": (
                sensing_metrics["sensing_normalized_mean"]
                if actual_hbf_metric_available
                else None
            ),
            "sensing_q_abs_hbf_by_object": (
                sensing_metrics.get("q_abs_by_object")
                if actual_hbf_metric_available
                else None
            ),
            "sensing_q_abs_hbf_min": (
                sensing_metrics.get("q_abs_min")
                if actual_hbf_metric_available
                else None
            ),
            "sensing_q_abs_hbf_mean": (
                sensing_metrics.get("q_abs_mean")
                if actual_hbf_metric_available
                else None
            ),
            "sensing_q_rel_hbf_by_object": (
                sensing_metrics.get("q_rel_by_object")
                if actual_hbf_metric_available
                else None
            ),
            "sensing_relative_fairness_ratio_hbf": (
                sensing_metrics.get("relative_fairness_ratio")
                if actual_hbf_metric_available
                else None
            ),
            "sensing_relative_fairness_satisfied_hbf": (
                sensing_metrics.get("relative_fairness_satisfied_by_object")
                if actual_hbf_metric_available
                else None
            ),
            "relative_fairness_target": (
                sensing_metrics.get("relative_fairness_target")
                if actual_hbf_metric_available
                else None
            ),
            "q_rel_by_object": (
                sensing_metrics.get("q_rel_by_object")
                if actual_hbf_metric_available
                else None
            ),
            "q_rel_mean": (
                sensing_metrics.get("q_rel_mean")
                if actual_hbf_metric_available
                else None
            ),
            "relative_fairness_required_by_object": (
                sensing_metrics.get("relative_fairness_required_by_object")
                if actual_hbf_metric_available
                else None
            ),
            "relative_fairness_margin_by_object": (
                sensing_metrics.get("relative_fairness_margin_by_object")
                if actual_hbf_metric_available
                else None
            ),
            "minimum_relative_fairness_margin": (
                sensing_metrics.get("minimum_relative_fairness_margin")
                if actual_hbf_metric_available
                else None
            ),
            "first_failed_relative_fairness_object": (
                sensing_metrics.get("first_failed_relative_fairness_object")
                if actual_hbf_metric_available
                else None
            ),
            "relative_fairness_satisfied": (
                sensing_metrics.get("relative_fairness_satisfied")
                if actual_hbf_metric_available
                else None
            ),
            "fairness_deficit": (
                sensing_metrics.get("fairness_deficit")
                if actual_hbf_metric_available
                else None
            ),
            "lambda_fair": (
                sensing_metrics.get("lambda_fair")
                if actual_hbf_metric_available
                else None
            ),
            "fairness_penalty": (
                sensing_metrics.get("fairness_penalty")
                if actual_hbf_metric_available
                else None
            ),
            "base_sensing_utility_before_fairness_penalty": (
                sensing_metrics.get(
                    "base_sensing_utility_before_fairness_penalty"
                )
                if actual_hbf_metric_available
                else None
            ),
            "penalized_sensing_utility_after_fairness_penalty": (
                sensing_metrics.get(
                    "penalized_sensing_utility_after_fairness_penalty"
                )
                if actual_hbf_metric_available
                else None
            ),
            "relative_fairness_is_fatal": False,
            "sensing_absolute_floor_slack_hbf_by_object": (
                sensing_metrics.get("absolute_floor_slack_by_object")
                if actual_hbf_metric_available
                else None
            ),
            "sensing_absolute_floor_total_slack_hbf": (
                sensing_metrics.get("absolute_floor_total_slack")
                if actual_hbf_metric_available
                else None
            ),
            "sensing_utility_hbf": (
                sensing_metrics["sensing_utility"]
                if actual_hbf_metric_available
                else None
            ),
            "sensing_weighted_sum_hbf_baseline": (
                sensing_metrics["weighted_sum_illumination"]
                if actual_hbf_metric_available
                else None
            ),
            "sensing_weighted_sum_baseline_semantics": "sum_only_baseline",
            "worst_sensing_object_hbf": (
                sensing_metrics["worst_sensing_object"]
                if actual_hbf_metric_available
                else None
            ),
            "sensing_metric_hbf_valid": bool(
                actual_hbf_metric_available
                and sensing_metrics["sensing_metric_valid"]
            ),
            "raw_metric_not_used_as_reward": True,
            "actual_hbf_metric_available": actual_hbf_metric_available,
            "actual_hbf_reward_authority_confirmed": (
                actual_hbf_reward_authority_confirmed
            ),
            "sensing_reward_authority": (
                "realized_factorized_hbf"
                if actual_hbf_reward_authority_confirmed
                else "not_available_before_factorization"
            ),
            "sensing_reference_reuse_match": sensing_reference_reuse_match,
            "sensing_reference_power_w": sensing_reference_power,
            "realized_gap_schema_name": schema_name,
            "realized_gap_schema_version": schema_version,
            "realized_gap_feature_names": list(feature_names),
            **rate_domain.audit(),
            "rate_domain_checks_seconds": float(
                inherited_rate_domain_seconds + rate_domain.runtime_seconds
            ),
        }
    )
    return RealizedGap(
        rb_summary=rb_summary,
        rows=rows,
        hbf_metric=hbf_metric,
        fd_power=float(fd_power),
        hbf_power_before=float(hbf_power_before),
        hbf_power_after=float(hbf_power_after),
        hbf_normalization_factor=float(scale),
        hbf_power_target=float(fd_power_exact),
        hbf_power_match_error=float(match_error),
        hbf_power_match_pass=bool(accepted_power),
        hbf_zero_target_power=bool(zero_target_power),
        hbf_result=deployment_hbf,
        realized_gap_schema_name=schema_name,
        realized_gap_schema_version=schema_version,
        realized_gap_feature_names=feature_names,
    )


def _validate_hbf_factor_layout(
    hbf_result: HBFResult,
    fd_factors: FDFactorResult,
    config: SystemConfig,
) -> None:
    expected_labels = set(fd_factors.column_slices)
    if set(hbf_result.column_slices) != expected_labels:
        raise ValueError("deployment HBF stream labels do not match the FD target")
    if hbf_result.W_hbf.shape[:2] != fd_factors.W_fd.shape[:2]:
        raise ValueError("deployment HBF RB/antenna dimensions do not match the FD target")
    _validate_column_slices(
        hbf_result.column_slices, hbf_result.W_hbf.shape[2], "deployment HBF"
    )
    algorithm_mode = _audit_algorithm_mode(hbf_result.audit or {})
    if not is_reoptimized_digital_mode(algorithm_mode):
        if hbf_result.W_hbf.shape != fd_factors.W_fd.shape:
            raise ValueError("strict-approximation HBF factor width changed")
        if hbf_result.column_slices != fd_factors.column_slices:
            raise ValueError("strict-approximation HBF column slices changed")


def _validate_column_slices(
    slices: dict[str, slice], width: int, source: str
) -> None:
    cursor = 0
    for label, target in slices.items():
        if (
            target.start != cursor
            or target.stop < target.start
            or target.stop > width
        ):
            raise ValueError(f"{source} has an invalid or overlapping slice at {label}")
        cursor = int(target.stop)
    if cursor != width:
        raise ValueError(f"{source} slices do not cover the factor tensor")


def _audit_algorithm_mode(audit: dict[str, Any]) -> str:
    explicit = audit.get("hbf_algorithm_mode") or audit.get(
        "canonical_hbf_algorithm_mode"
    )
    if explicit:
        return canonical_hbf_algorithm_mode(str(explicit))
    persisted = audit.get("hbf_digital_repair_mode")
    objective = audit.get("hbf_objective_mode")
    if persisted is None or objective is None:
        raise ValueError("HBF audit is missing its explicit algorithm identity")
    return canonical_hbf_algorithm_mode(str(persisted), objective_mode=str(objective))


def retained_fd_factor(
    fd_result: FDResult,
    config: SystemConfig,
    rb_index: int,
    kind: str,
    user_index: int | None,
) -> np.ndarray:
    if fd_result.reduced_bases is not None and fd_result.C_tilde is not None:
        basis = np.asarray(fd_result.reduced_bases[rb_index], dtype=complex)
        if kind == "comm":
            cov = np.asarray(fd_result.C_tilde[rb_index][int(user_index)], dtype=complex)
        else:
            cov = np.asarray(fd_result.S_tilde[rb_index], dtype=complex)
        return basis @ _retained_factor_from_covariance(
            cov, config.fd_codeword_energy_threshold, config.epsilon
        )
    if kind == "comm":
        cov = np.asarray(fd_result.C[int(user_index), rb_index], dtype=complex)
    else:
        cov = np.asarray(fd_result.S[rb_index], dtype=complex)
    return _retained_factor_from_covariance(
        cov, config.fd_codeword_energy_threshold, config.epsilon
    )


def project_to_hbf(fd_factor: np.ndarray, F_RF: np.ndarray) -> np.ndarray:
    target = np.asarray(fd_factor, dtype=complex)
    if target.ndim == 1:
        target = target[:, None]
    gram = F_RF.conjugate().T @ F_RF
    rhs = F_RF.conjugate().T @ target
    coeff = np.linalg.pinv(gram, rcond=1.0e-10) @ rhs
    return F_RF @ coeff


def factor_gap_dict(
    fd_factor: np.ndarray,
    hbf_factor: np.ndarray,
    channel_vector: np.ndarray,
    eps: float,
) -> dict[str, Any]:
    fd_matrix = np.asarray(fd_factor, dtype=complex)
    hbf_matrix = np.asarray(hbf_factor, dtype=complex)
    fd = _first_nonzero_column(fd_matrix)
    hbf = _first_nonzero_column(hbf_matrix)
    rank_features = phase_invariant_rank_one_gap(fd, hbf, channel_vector, eps)
    rank_features["covariance_gap"] = covariance_factor_gap(fd_matrix, hbf_matrix, eps)
    rank_features["subspace_gap"] = subspace_gap(fd_matrix, hbf_matrix, eps)
    rank_features["procrustes_factor_error"] = procrustes_factor_error(fd_matrix, hbf_matrix, eps)
    rank_fd = int(np.linalg.matrix_rank(fd_matrix, tol=1.0e-10))
    rank_hbf = int(np.linalg.matrix_rank(hbf_matrix, tol=1.0e-10))
    rank_features["retained_rank_fd"] = float(rank_fd)
    rank_features["retained_rank_hbf"] = float(rank_hbf)
    rank_features["primary_gap_kind"] = (
        "rank_one_chordal" if max(rank_fd, rank_hbf) <= 1 else "high_rank_subspace"
    )
    rank_features["primary_gap_cost"] = (
        rank_features["chordal"]
        if max(rank_fd, rank_hbf) <= 1
        else rank_features["subspace_gap"]
    )
    return rank_features


def covariance_semantic_gap(
    fd_factor: np.ndarray,
    hbf_factor: np.ndarray,
    channel_vector: np.ndarray,
    *,
    validity_loss: float | None,
    eps: float,
) -> dict[str, float | str]:
    fd = np.asarray(fd_factor, dtype=complex)
    hbf = np.asarray(hbf_factor, dtype=complex)
    if fd.ndim == 1:
        fd = fd[:, None]
    if hbf.ndim == 1:
        hbf = hbf[:, None]
    C_fd = fd @ fd.conjugate().T
    C_hbf = hbf @ hbf.conjugate().T
    raw_gap = float(
        np.linalg.norm(C_fd - C_hbf, "fro")
        / max(float(np.linalg.norm(C_fd, "fro")), eps)
    )
    normalized_gap = raw_gap / (1.0 + raw_gap)
    fd_gain = _channel_factor_gain(channel_vector, fd)
    hbf_gain = _channel_factor_gain(channel_vector, hbf)
    desired_loss = float(
        np.clip(max(fd_gain - hbf_gain, 0.0) / max(fd_gain, eps), 0.0, 1.0)
    )
    normalized_validity = (
        desired_loss
        if validity_loss is None
        else float(np.clip(validity_loss, 0.0, 1.0))
    )
    return {
        "covariance_gap": normalized_gap,
        "covariance_gap_raw": raw_gap,
        "normalized_one_sided_desired_gain_loss": desired_loss,
        "normalized_validity_loss": normalized_validity,
        "fd_realized_gain": fd_gain,
        "hbf_realized_gain": hbf_gain,
        "primary_gap_kind": "covariance_semantic",
        "primary_gap_cost": normalized_gap,
    }


def phase_invariant_rank_one_gap(
    w_fd: np.ndarray,
    w_hbf: np.ndarray,
    channel_vector: np.ndarray | None = None,
    eps: float = 1.0e-12,
) -> dict[str, float]:
    fd = np.asarray(w_fd, dtype=complex).reshape(-1)
    hbf = np.asarray(w_hbf, dtype=complex).reshape(-1)
    inner = np.vdot(fd, hbf)
    denom = max(float(np.linalg.norm(fd) ** 2 * np.linalg.norm(hbf) ** 2), eps)
    chordal = 1.0 - float(np.abs(inner) ** 2 / denom)
    phase = np.angle(inner) if np.abs(inner) > eps else 0.0
    aligned = np.exp(-1j * phase) * hbf
    euclidean = float(np.linalg.norm(fd - aligned) / max(np.linalg.norm(fd), eps))
    projected = hbf
    projection = float(
        np.linalg.norm(fd - projected) ** 2 / max(np.linalg.norm(fd) ** 2, eps)
    )
    gain_ratio = 0.0
    if channel_vector is not None:
        h = np.asarray(channel_vector, dtype=complex).reshape(-1)
        fd_gain = float(np.abs(np.vdot(h, fd)) ** 2)
        hbf_gain = float(np.abs(np.vdot(h, hbf)) ** 2)
        gain_ratio = hbf_gain / max(fd_gain, eps)
    gain_loss_db = float(np.clip(-10.0 * np.log10(max(gain_ratio, eps)), 0.0, 60.0))
    clipped_flag = bool(gain_loss_db >= 60.0 - 1.0e-12)
    return {
        "chordal": float(np.clip(chordal, 0.0, 1.0)),
        "phase_aligned_euclidean": euclidean,
        "projection_residual": projection,
        "intended_gain_ratio": float(max(gain_ratio, 0.0)),
        "gain_loss_db": gain_loss_db,
        "gain_loss_db_normalized": gain_loss_db / 60.0,
        "gain_loss_clipped": float(clipped_flag),
    }


def procrustes_factor_error(
    fd_factor: np.ndarray, hbf_factor: np.ndarray, eps: float = 1.0e-12
) -> float:
    A = np.asarray(fd_factor, dtype=complex)
    B = np.asarray(hbf_factor, dtype=complex)
    if A.ndim == 1:
        A = A[:, None]
    if B.ndim == 1:
        B = B[:, None]
    width = max(A.shape[1], B.shape[1])
    A_pad = np.pad(A, ((0, 0), (0, width - A.shape[1])))
    B_pad = np.pad(B, ((0, 0), (0, width - B.shape[1])))
    left, _, right_h = np.linalg.svd(B_pad.conjugate().T @ A_pad, full_matrices=False)
    unitary = left @ right_h
    return float(
        np.linalg.norm(A_pad - B_pad @ unitary)
        / max(float(np.linalg.norm(A_pad)), eps)
    )


def covariance_factor_gap(fd_factor: np.ndarray, hbf_factor: np.ndarray, eps: float) -> float:
    A = np.asarray(fd_factor, dtype=complex)
    B = np.asarray(hbf_factor, dtype=complex)
    if A.ndim == 1:
        A = A[:, None]
    if B.ndim == 1:
        B = B[:, None]
    aa = np.linalg.norm(A.conjugate().T @ A, "fro") ** 2
    bb = np.linalg.norm(B.conjugate().T @ B, "fro") ** 2
    ab = np.linalg.norm(A.conjugate().T @ B, "fro") ** 2
    numerator = np.sqrt(max(float(aa + bb - 2.0 * ab), 0.0))
    denominator = np.sqrt(max(float(aa), eps))
    return float(numerator / denominator)


def subspace_gap(fd_factor: np.ndarray, hbf_factor: np.ndarray, eps: float = 1.0e-12) -> float:
    Qf = _orthonormal_basis(fd_factor)
    Qh = _orthonormal_basis(hbf_factor)
    if Qf.shape[1] == 0 and Qh.shape[1] == 0:
        return 0.0
    overlap = np.linalg.norm(Qf.conjugate().T @ Qh, "fro") ** 2
    value = max(float(Qf.shape[1] + Qh.shape[1] - 2.0 * overlap), 0.0)
    if value <= 1.0e-12:
        return 0.0
    rank = max(Qf.shape[1], Qh.shape[1], 1)
    return float(np.sqrt(value) / (np.sqrt(2.0 * rank) + eps))


def realized_rows_to_rb_summary(
    rows: list[dict[str, Any]],
    config: SystemConfig,
    *,
    covariance_semantics: bool = False,
) -> np.ndarray:
    out = np.zeros((config.num_rb, 6), dtype=float)
    for b in range(config.num_rb):
        rb_rows = [row for row in rows if int(row["rb"]) == b]
        if not rb_rows:
            continue
        comm = [row for row in rb_rows if row["kind"] == "comm"]
        sense = [row for row in rb_rows if row["kind"] == "sense"]
        if covariance_semantics:
            out[b, 0] = (
                float(np.mean([row["covariance_gap"] for row in comm]))
                if comm
                else 0.0
            )
            out[b, 1] = (
                float(np.max([row["covariance_gap"] for row in comm]))
                if comm
                else 0.0
            )
            out[b, 2] = (
                float(np.mean([row["covariance_gap"] for row in sense]))
                if sense
                else 0.0
            )
            out[b, 3] = (
                float(np.max([row["covariance_gap"] for row in sense]))
                if sense
                else 0.0
            )
            out[b, 4] = float(
                np.mean(
                    [row["normalized_one_sided_desired_gain_loss"] for row in rb_rows]
                )
            )
            out[b, 5] = float(
                np.mean([row["normalized_validity_loss"] for row in rb_rows])
            )
        else:
            out[b, 0] = float(np.mean([row["chordal"] for row in comm])) if comm else 0.0
            out[b, 1] = float(np.max([row["chordal"] for row in comm])) if comm else 0.0
            out[b, 2] = float(np.mean([row["chordal"] for row in sense])) if sense else 0.0
            out[b, 3] = float(np.max([row["chordal"] for row in sense])) if sense else 0.0
            out[b, 4] = float(np.mean([row["gain_loss_db_normalized"] for row in rb_rows]))
            out[b, 5] = float(np.mean([row["covariance_gap"] for row in rb_rows]))
    return out


def _rb_gap_summary(comm: np.ndarray, sense: np.ndarray) -> np.ndarray:
    num_rb = comm.shape[1]
    out = np.zeros((num_rb, 6), dtype=float)
    for b in range(num_rb):
        out[b, 0] = float(np.mean(comm[:, b, 0])) if comm.shape[0] else 0.0
        out[b, 1] = float(np.max(comm[:, b, 0], initial=0.0))
        out[b, 2] = float(np.mean(sense[:, b, 0])) if sense.shape[0] else 0.0
        out[b, 3] = float(np.max(sense[:, b, 0], initial=0.0))
        all_loss = np.concatenate([comm[:, b, 4], sense[:, b, 4]])
        out[b, 4] = float(np.mean(all_loss)) if all_loss.size else 0.0
        all_proj = np.concatenate([comm[:, b, 2], sense[:, b, 2]])
        out[b, 5] = float(np.mean(all_proj)) if all_proj.size else 0.0
    return out


def _rank_one_feature_vector(
    fd: np.ndarray, hbf: np.ndarray, channel_vector: np.ndarray, eps: float
) -> np.ndarray:
    values = phase_invariant_rank_one_gap(fd, hbf, channel_vector, eps)
    return np.asarray([values[name] for name in GAP_FEATURE_NAMES], dtype=float)


def _retained_factor_from_covariance(covariance: np.ndarray, threshold: float, eps: float) -> np.ndarray:
    cov = 0.5 * (np.asarray(covariance, dtype=complex) + np.asarray(covariance, dtype=complex).conjugate().T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    total = float(np.sum(eigvals))
    if total <= eps:
        return np.zeros((cov.shape[0], 1), dtype=complex)
    cumulative = np.cumsum(eigvals) / total
    rank = int(np.searchsorted(cumulative, float(threshold), side="left") + 1)
    rank = max(1, min(rank, eigvals.size))
    return eigvecs[:, :rank] * np.sqrt(eigvals[:rank])[None, :]


def _first_nonzero_column(factor: np.ndarray) -> np.ndarray:
    matrix = np.asarray(factor, dtype=complex)
    if matrix.ndim == 1:
        return matrix
    norms = np.linalg.norm(matrix, axis=0)
    if not norms.size:
        return np.zeros(matrix.shape[0], dtype=complex)
    return matrix[:, int(np.argmax(norms))]


def _orthonormal_basis(factor: np.ndarray) -> np.ndarray:
    matrix = np.asarray(factor, dtype=complex)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.size == 0:
        return np.zeros((matrix.shape[0], 0), dtype=complex)
    keep = np.linalg.norm(matrix, axis=0) > 1.0e-12
    if not np.any(keep):
        return np.zeros((matrix.shape[0], 0), dtype=complex)
    q, r = np.linalg.qr(matrix[:, keep], mode="reduced")
    rank = int(np.sum(np.abs(np.diag(r)) > 1.0e-10))
    return q[:, :rank]


def _channel_factor_gain(channel_vector: np.ndarray, factor: np.ndarray | None) -> float:
    if factor is None:
        return 0.0
    matrix = np.asarray(factor, dtype=complex)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    projections = np.asarray(channel_vector, dtype=complex).conjugate() @ matrix
    return float(np.sum(np.abs(projections) ** 2))


def _factor_power(factor: np.ndarray | None) -> float:
    if factor is None:
        return 0.0
    return float(np.linalg.norm(factor, "fro") ** 2)


def _unit(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=complex)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not np.isfinite(norm):
        return np.zeros_like(arr)
    return arr / norm
