from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from core.config import load_config
from core.sensing_objective import (
    FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION,
    build_fixed_sensing_reference,
    build_sensing_objective_context,
    sensing_metrics_from_pair_illumination,
)
from core.types import ScheduleAction
from solvers.hbf_communication_preservation import (
    effective_hbf_algorithm_hash,
    full_covariance_sensing_first_hbf_config,
    hbf_algorithm_metadata,
)
from solvers.hbf_full_covariance import (
    _raw_candidate_hard_postcheck_failures,
    _raw_stage2_candidate_postcheck,
    _stage2_candidate_requires_recovery,
    evaluate_factor_performance,
    evaluate_full_covariance_performance,
    exact_rf_covariance_power,
    factorize_full_covariances,
)
from train.continuous_stage1_common import _continuous_reward_contract
from train.stage1_common import config_hash


def _config(**overrides):
    values = {
        "sensing_objective_mode": (
            FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION
        ),
        "sensing_require_all_objects": True,
        "sensing_absolute_floor_enabled": False,
        "sensing_absolute_floor": None,
    }
    values.update(overrides)
    return dataclasses.replace(load_config(), **values)


def _case():
    config = _config()
    communication = np.zeros(
        (config.num_rb, config.num_users), dtype=bool
    )
    sensing_schedule = np.zeros(
        (config.num_rb, config.num_objects), dtype=bool
    )
    communication[:, 0] = True
    sensing_schedule[
        np.arange(config.num_rb),
        np.arange(config.num_rb) % config.num_objects,
    ] = True
    schedule = ScheduleAction(M_c=communication, M_s=sensing_schedule)
    analog = np.repeat(
        np.eye(
            config.num_active_ports,
            config.num_rf_chains,
            dtype=complex,
        )[None],
        config.num_rb,
        axis=0,
    )
    sensing = np.zeros(
        (
            config.num_objects,
            config.num_rb,
            config.num_active_ports,
        ),
        dtype=complex,
    )
    for u in range(config.num_objects):
        sensing[u, :, u] = 1.0
    weights = np.ones((config.num_objects, config.num_rb), dtype=float)
    fixed = build_fixed_sensing_reference(
        analog,
        sensing,
        config,
        state_hash="soft-fairness-test",
        schedule=schedule,
        sensing_weights=weights,
        total_power=1.0,
    )
    context = build_sensing_objective_context(
        analog,
        sensing,
        schedule,
        weights,
        1.0,
        config,
        fixed_reference=fixed,
    )
    return config, schedule, analog, sensing, weights, context


def _pair_for_relative_quality(context, quality):
    pair = np.zeros_like(context.assignment_mask, dtype=float)
    for u, value in enumerate(np.asarray(quality, dtype=float)):
        assigned = np.flatnonzero(context.assignment_mask[u])
        pair[u, int(assigned[0])] = value * (
            context.current_reference_by_object[u]
            + context.reference_epsilon
        )
    return pair


def test_fairness_satisfied_has_bitwise_zero_penalty_and_unchanged_utility():
    _, _, _, _, _, context = _case()
    metrics = sensing_metrics_from_pair_illumination(
        _pair_for_relative_quality(context, [0.5, 0.5]),
        context,
    )

    assert metrics["relative_fairness_satisfied"] is True
    assert metrics["fairness_deficit"] == 0.0
    assert metrics["fairness_penalty"] == 0.0
    assert metrics["sensing_utility"] == (
        metrics["base_sensing_utility_before_fairness_penalty"]
    )
    assert metrics["sensing_utility"] == (
        metrics["penalized_sensing_utility_after_fairness_penalty"]
    )


def test_severe_finite_fairness_miss_is_bounded_and_nonnull():
    _, _, _, _, _, context = _case()
    metrics = sensing_metrics_from_pair_illumination(
        _pair_for_relative_quality(context, [1.0, 0.0]),
        context,
    )

    assert metrics["relative_fairness_satisfied"] is False
    assert metrics["first_failed_relative_fairness_object"] == 1
    assert metrics["fairness_deficit"] == pytest.approx(1.0)
    assert metrics["fairness_penalty"] == pytest.approx(0.05)
    assert metrics["sensing_utility"] is not None
    assert np.isfinite(metrics["sensing_utility"])
    assert metrics["relative_fairness_is_fatal"] is False


def test_nonfinite_relative_quality_is_a_fatal_metric_failure():
    _, _, _, _, _, context = _case()
    bad_reference = context.current_reference_by_object.copy()
    bad_reference[0] = np.nan
    invalid_context = dataclasses.replace(
        context, current_reference_by_object=bad_reference
    )

    metrics = sensing_metrics_from_pair_illumination(
        _pair_for_relative_quality(context, [0.5, 0.5]),
        invalid_context,
    )

    assert metrics["relative_fairness_diagnostics_finite"] is False
    assert metrics["fairness_deficit"] is None
    assert metrics["fairness_penalty"] is None
    assert metrics["sensing_utility"] is None
    assert metrics["sensing_metric_valid"] is False


def _fairness_miss_candidate():
    config, schedule, analog, sensing, weights, context = _case()
    r_count = config.num_rf_chains
    C = np.zeros(
        (
            config.num_users,
            config.num_rb,
            r_count,
            r_count,
        ),
        dtype=complex,
    )
    S = np.zeros(
        (config.num_rb, r_count, r_count), dtype=complex
    )
    allocations = (0.1, 0.9)
    for u, value in enumerate(allocations):
        rb = int(np.flatnonzero(schedule.M_s[:, u])[0])
        S[rb, u, u] = value
    effective_comm = np.zeros(
        (config.num_users, config.num_rb, r_count), dtype=complex
    )
    effective_sensing = sensing[..., :r_count]
    gamma = np.zeros((config.num_users, config.num_rb), dtype=float)
    raw_metrics = evaluate_full_covariance_performance(
        C,
        S,
        effective_comm,
        effective_sensing,
        schedule,
        config,
        gamma,
        weights,
        sensing_context=context,
    )
    gram = np.repeat(
        np.eye(r_count, dtype=complex)[None],
        config.num_rb,
        axis=0,
    )
    power = exact_rf_covariance_power(C, S, gram)
    preservation = full_covariance_sensing_first_hbf_config()
    postcheck = _raw_stage2_candidate_postcheck(
        C_BB=C,
        S_BB=S,
        raw_metrics=raw_metrics,
        design_metrics=raw_metrics,
        schedule=schedule,
        config=config,
        gamma=gamma,
        gamma_design=gamma,
        rate_target_bps=np.zeros(config.num_users),
        zeta_value=np.zeros_like(gamma),
        pair_scale_w=np.ones_like(gamma),
        total_slack_lock=0.0,
        pairwise_slack_locks=np.zeros_like(gamma),
        pairwise_locks_enabled=True,
        raw_power_audit={
            "raw_covariance_power_valid": True,
            "raw_covariance_power_w": power,
        },
        preservation=preservation,
        gram_by_rb=gram,
        effective_sensing=effective_sensing,
        sensing_weights=weights,
    )
    return (
        config,
        schedule,
        analog,
        sensing,
        weights,
        C,
        S,
        postcheck,
        preservation,
        context,
    )


def test_fairness_only_miss_remains_valid_and_reaches_factorization_metrics():
    (
        config,
        schedule,
        analog,
        sensing,
        weights,
        C,
        S,
        postcheck,
        preservation,
        context,
    ) = _fairness_miss_candidate()

    assert postcheck["raw_stage2_candidate_postcheck_checks"][
        "relative_fairness"
    ] is False
    assert postcheck["hard_postchecks_all_passed"] is True
    assert postcheck["raw_stage2_candidate_passed_all_postchecks"] is True
    assert postcheck["raw_stage2_candidate_postcheck_failures"] == []
    assert not _stage2_candidate_requires_recovery({"passed": True})

    _, reconstruction, slices, _, factor_audit = factorize_full_covariances(
        analog,
        C,
        S,
        schedule,
        absolute_tolerance=(
            preservation.full_covariance_positive_eigenvalue_absolute_tolerance
        ),
        relative_tolerance=(
            preservation.full_covariance_positive_eigenvalue_relative_tolerance
        ),
        negative_absolute_tolerance=(
            preservation.full_covariance_negative_eigenvalue_absolute_tolerance
        ),
        negative_relative_tolerance=(
            preservation.full_covariance_negative_eigenvalue_relative_tolerance
        ),
    )
    factor_metrics = evaluate_factor_performance(
        reconstruction,
        slices,
        np.zeros(
            (
                config.num_users,
                config.num_rb,
                config.num_active_ports,
            ),
            dtype=complex,
        ),
        sensing,
        schedule,
        config,
        np.zeros((config.num_users, config.num_rb)),
        weights,
        sensing_context=context,
    )

    assert factor_audit["global_covariance_reconstruction_relative_error"] <= (
        preservation.full_covariance_global_reconstruction_tolerance
    )
    assert factor_metrics["relative_fairness_satisfied"] is False
    assert 0.0 < factor_metrics["fairness_deficit"] <= 1.0
    assert 0.0 < factor_metrics["fairness_penalty"] <= 0.05
    assert factor_metrics["sensing_metric_valid"] is True
    assert np.isfinite(factor_metrics["sensing_utility"])


@pytest.mark.parametrize(
    "failed_check",
    [
        "finite",
        "psd_within_tolerance",
        "physical_power",
        "scheduled_pair_gamma",
        "active_user_rate_targets",
        "relative_sensing_finite",
    ],
)
def test_every_hard_candidate_failure_remains_fatal(failed_check):
    *_, postcheck, _, _ = _fairness_miss_candidate()
    checks = dict(postcheck["raw_stage2_candidate_postcheck_checks"])
    checks[failed_check] = False
    hard_checks, failures = _raw_candidate_hard_postcheck_failures(checks)

    assert hard_checks[failed_check] is False
    assert failed_check in failures
    assert failures
    assert _stage2_candidate_requires_recovery({"passed": False})


def test_reward_and_m4_schema_metadata_round_trip():
    config = _config()
    contract = _continuous_reward_contract(config)
    m4 = full_covariance_sensing_first_hbf_config()
    metadata = hbf_algorithm_metadata(
        m4, system_config=config, realized_gap_schema_version="v2"
    )
    serialized = json.loads(
        json.dumps(
            {
                "config_hash": config_hash(config),
                "reward_contract": contract,
                "sensing_schema": (
                    FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION
                ),
                "M4": metadata,
            },
            sort_keys=True,
        )
    )

    assert serialized["reward_contract"] == contract
    assert "nonfatal_relative_fairness" in serialized["sensing_schema"]
    assert serialized["M4"]["hbf_algorithm_hash_schema"] == "mode_specific_v7"
    assert serialized["M4"]["effective_hbf_algorithm_hash"] == (
        effective_hbf_algorithm_hash(
            m4, system_config=config, realized_gap_schema_version="v2"
        )
    )
