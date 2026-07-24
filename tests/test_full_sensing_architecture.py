import dataclasses
from pathlib import Path

import cvxpy as cp
import numpy as np
import pytest

from core.config import load_config
from core.metrics import aggregate_cycle_metrics, compute_top_reward
from core.sensing_objective import (
    FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
    build_fixed_sensing_reference,
    build_sensing_objective_context,
    sensing_metrics_from_pair_illumination,
)
from core.types import CycleResult, FastMetrics, ScheduleAction
from solvers.hbf_analog_refinement import (
    FROZEN_A2_ANALOG_ALGORITHM_HASH,
    analog_algorithm_hash,
    frozen_a2_analog_design_config,
)
from solvers.hbf_communication_preservation import (
    default_qos_aware_hbf_config,
    effective_hbf_algorithm_hash,
    full_covariance_sensing_first_hbf_config,
)
from solvers.hbf_full_covariance import (
    _candidate_recovery_plan,
    _failed_result,
    _power_illumination_decomposition,
    evaluate_factor_performance,
    evaluate_full_covariance_performance,
)
from train.stage1_common import config_hash


PHYSICAL_HASH = "0504ebdef5e57e2a4f22e964ccc4371ac817de76d11bf79dc9ae8d8512b2232d"
M3_HASH = "c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3"
A2_HASH = "50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9"
NEW_M4_HASH = "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"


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


def _schedule(config):
    communication = np.zeros(
        (config.num_rb, config.num_users), dtype=bool
    )
    sensing = np.zeros(
        (config.num_rb, config.num_objects), dtype=bool
    )
    communication[:, 0] = True
    sensing[
        np.arange(config.num_rb),
        np.arange(config.num_rb) % config.num_objects,
    ] = True
    return ScheduleAction(M_c=communication, M_s=sensing)


def _canonical_case(config):
    schedule = _schedule(config)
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
        (config.num_objects, config.num_rb, config.num_active_ports),
        dtype=complex,
    )
    for object_index in range(config.num_objects):
        sensing[
            object_index,
            :,
            object_index % config.num_active_ports,
        ] = 1.0 + object_index
    weights = np.ones((config.num_objects, config.num_rb), dtype=float)
    fixed = build_fixed_sensing_reference(
        analog,
        sensing,
        config,
        state_hash="state-a",
        schedule=schedule,
        sensing_weights=weights,
        total_power=1.0,
    )
    return schedule, analog, sensing, weights, fixed


def test_fixed_reference_is_placement_independent_and_state_hashed():
    config = _config()
    schedule, analog, sensing, weights, fixed = _canonical_case(config)
    candidate_b = analog.copy()
    candidate_b[:, [0, 1]] = candidate_b[:, [1, 0]]
    context_a = build_sensing_objective_context(
        analog, sensing, schedule, weights, 1.0, config,
        fixed_reference=fixed,
    )
    context_b = build_sensing_objective_context(
        candidate_b, sensing, schedule, weights, 1.0, config,
        fixed_reference=fixed,
    )
    changed_state = build_fixed_sensing_reference(
        analog,
        sensing,
        config,
        state_hash="state-b",
        schedule=schedule,
        sensing_weights=weights,
        total_power=1.0,
    )

    assert context_a.fixed_reference_hash == context_b.fixed_reference_hash
    np.testing.assert_allclose(
        context_a.fixed_reference_by_object,
        context_b.fixed_reference_by_object,
    )
    assert changed_state.reference_hash != fixed.reference_hash


def test_absolute_quality_changes_with_placement_and_not_one_over_u():
    config = _config()
    schedule, analog, sensing, weights, fixed = _canonical_case(config)
    context = build_sensing_objective_context(
        analog, sensing, schedule, weights, 1.0, config,
        fixed_reference=fixed,
    )
    pair_a = np.where(context.assignment_mask, 0.2, 0.0)
    pair_b = np.where(context.assignment_mask, 0.8, 0.0)
    metrics_a = sensing_metrics_from_pair_illumination(pair_a, context)
    metrics_b = sensing_metrics_from_pair_illumination(pair_b, context)

    assert metrics_b["q_abs_min"] > metrics_a["q_abs_min"]
    assert metrics_b["sensing_utility"] > metrics_a["sensing_utility"]
    assert metrics_b["q_abs_min"] != pytest.approx(1.0 / config.num_objects)


def test_relative_fairness_constraint_is_affine_and_enforced():
    config = _config(sensing_relative_fairness_ratio=0.95)
    schedule, analog, sensing, weights, fixed = _canonical_case(config)
    context = build_sensing_objective_context(
        analog, sensing, schedule, weights, 1.0, config,
        fixed_reference=fixed,
    )
    illumination = cp.Variable(config.num_objects, nonneg=True)
    relative = cp.hstack(
        [
            illumination[u] / context.current_reference_by_object[u]
            for u in context.required_object_indices
        ]
    )
    relative_mean = cp.sum(relative) / config.num_objects
    constraints = [
        relative[u]
        >= context.relative_fairness_ratio * relative_mean
        for u in range(config.num_objects)
    ]
    constraints.append(cp.sum(illumination) == 1.0)
    problem = cp.Problem(cp.Maximize(illumination[0]), constraints)
    problem.solve(solver="CLARABEL")

    assert all(constraint.expr.is_affine() for constraint in constraints)
    relative_value = np.asarray(relative.value, dtype=float)
    assert np.min(relative_value) + 1.0e-7 >= 0.95 * np.mean(relative_value)


def test_historical_self_normalized_mode_remains_executable():
    config = _config(
        sensing_objective_mode=NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION
    )
    schedule, analog, sensing, weights, _ = _canonical_case(config)
    context = build_sensing_objective_context(
        analog, sensing, schedule, weights, 1.0, config
    )
    metrics = sensing_metrics_from_pair_illumination(
        np.where(context.assignment_mask, 0.5, 0.0), context
    )

    assert context.valid
    assert metrics["sensing_metric_valid"]
    assert metrics["sensing_normalized_min"] is not None


def test_floor_utility_and_disabled_semantics_share_one_formula():
    floor_config = _config(
        sensing_absolute_floor_enabled=True,
        sensing_absolute_floor=0.4,
        sensing_absolute_floor_penalty_weight=1.0,
    )
    schedule, analog, sensing, weights, fixed = _canonical_case(floor_config)
    context = build_sensing_objective_context(
        analog, sensing, schedule, weights, 1.0, floor_config,
        fixed_reference=fixed,
    )
    desired_q = np.asarray([0.3, 0.5])
    pair = np.zeros_like(context.assignment_mask, dtype=float)
    for u in context.required_object_indices:
        assigned = np.flatnonzero(context.assignment_mask[u])
        pair[u, assigned[0]] = (
            desired_q[u] * context.fixed_reference_by_object[u]
        )
    metrics = sensing_metrics_from_pair_illumination(pair, context)

    np.testing.assert_allclose(
        [value for value in metrics["absolute_floor_slack_by_object"]],
        [0.1, 0.0],
        atol=1.0e-10,
    )
    assert metrics[
        "base_sensing_utility_before_fairness_penalty"
    ] == pytest.approx(
        0.3 + 0.05 * 0.4 - 0.1
    )
    assert metrics["sensing_utility"] == pytest.approx(
        metrics["base_sensing_utility_before_fairness_penalty"]
        - metrics["fairness_penalty"]
    )

    disabled = dataclasses.replace(
        floor_config,
        sensing_absolute_floor_enabled=False,
        sensing_absolute_floor=None,
    )
    disabled_context = build_sensing_objective_context(
        analog, sensing, schedule, weights, 1.0, disabled,
        fixed_reference=fixed,
    )
    disabled_metrics = sensing_metrics_from_pair_illumination(
        pair, disabled_context
    )
    assert disabled_metrics["absolute_floor_total_slack"] == 0.0
    assert disabled_metrics[
        "base_sensing_utility_before_fairness_penalty"
    ] == pytest.approx(
        0.3 + 0.05 * 0.4
    )
    assert disabled_metrics["sensing_utility"] == pytest.approx(
        disabled_metrics["base_sensing_utility_before_fairness_penalty"]
        - disabled_metrics["fairness_penalty"]
    )


def test_candidate_recovery_plan_orders_cold_retry_before_fallback():
    preservation = full_covariance_sensing_first_hbf_config()
    assert _candidate_recovery_plan(
        preservation, fallback_available=True
    ) == (
        "primary",
        "cold_primary_candidate_retry",
        "fallback_after_candidate_postcheck_failure",
    )
    no_fallback = dataclasses.replace(
        preservation, m4_postcheck_failed_candidate_use_fallback=False
    )
    assert _candidate_recovery_plan(
        no_fallback, fallback_available=True
    ) == ("primary", "cold_primary_candidate_retry")


def test_unavailable_hbf_metrics_and_failed_top_action_are_null():
    config = _config()
    failed = _failed_result(config, status="factorization_failed", audit={})
    assert failed.audit["sensing_utility_hbf"] is None
    assert failed.audit["q_abs_hbf_by_object"] is None
    assert failed.audit["q_rel_hbf_by_object"] is None
    assert not failed.audit["actual_hbf_metric_available"]
    assert not failed.audit["actual_hbf_reward_authority_confirmed"]

    valid_metric = FastMetrics(
        sinr=np.zeros((config.num_rb, config.num_users)),
        rate_per_user=np.zeros(config.num_users),
        sensing_score=0.8,
        total_power=0.0,
        backend="HBF",
        sensing_score_valid=True,
    )
    failed_metric = dataclasses.replace(
        valid_metric, sensing_score=0.0, sensing_score_valid=False
    )
    cycle = aggregate_cycle_metrics(
        [valid_metric, failed_metric],
        duration=2,
        tau_sw=0.0,
        e_sw=0.0,
        config=config,
    )
    assert cycle.mean_valid_fast_interval_sensing_utility == pytest.approx(0.8)
    assert cycle.top_action_sensing_utility is None
    assert not cycle.top_action_valid


def test_communication_reward_terms_do_not_change_with_sensing_mode():
    config = _config()
    historical = dataclasses.replace(
        config,
        sensing_objective_mode=NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
    )
    cycle = CycleResult(
        reward=0.0,
        duration=1,
        tau_sw=0.1,
        e_sw=0.2,
        cycle_time=1.1,
        rate_avg=np.asarray([0.5e6, 0.0]),
        sensing_avg=0.4,
        energy_total=0.5,
        fast_metrics=[],
        active_users=np.asarray([True, False]),
    )
    _, new_breakdown = compute_top_reward(
        cycle,
        rate_min=np.asarray([1.0e6, 1.0e6]),
        queue_lengths=np.asarray([100.0, 200.0]),
        config=config,
    )
    _, old_breakdown = compute_top_reward(
        cycle,
        rate_min=np.asarray([1.0e6, 1.0e6]),
        queue_lengths=np.asarray([100.0, 200.0]),
        config=historical,
    )
    for key in (
        "rate_violation_penalty",
        "queue_penalty",
        "movement_time_penalty",
        "movement_energy_penalty",
    ):
        assert new_breakdown[key] == pytest.approx(old_breakdown[key])


def test_power_and_illumination_decompositions_reconcile():
    config = load_config()
    schedule = _schedule(config)
    C = np.zeros(
        (
            config.num_users,
            config.num_rb,
            config.num_rf_chains,
            config.num_rf_chains,
        ),
        dtype=complex,
    )
    S = np.zeros(
        (config.num_rb, config.num_rf_chains, config.num_rf_chains),
        dtype=complex,
    )
    reconstruction = np.zeros(
        (config.num_rb, config.num_active_ports, 3), dtype=complex
    )
    for b in range(config.num_rb):
        C[0, b, 0, 0] = 0.1
        C[1, b, 1, 1] = 0.2
        S[b, 2, 2] = 0.3
        reconstruction[b, 0, 0] = np.sqrt(0.1)
        reconstruction[b, 1, 1] = np.sqrt(0.2)
        reconstruction[b, 2, 2] = np.sqrt(0.3)
    slices = {
        "user_0": slice(0, 1),
        "user_1": slice(1, 2),
        "sensing": slice(2, 3),
    }
    sensing = np.zeros(
        (config.num_objects, config.num_rb, config.num_active_ports),
        dtype=complex,
    )
    sensing[0, :, [0, 2]] = 1.0
    sensing[1, :, [1, 2]] = 1.0
    effective_sensing = sensing[..., : config.num_rf_chains]
    communication = np.zeros(
        (config.num_users, config.num_rb, config.num_active_ports),
        dtype=complex,
    )
    weights = np.ones((config.num_objects, config.num_rb))
    gamma = np.zeros((config.num_users, config.num_rb))
    raw_metrics = evaluate_full_covariance_performance(
        C,
        S,
        communication[..., : config.num_rf_chains],
        effective_sensing,
        schedule,
        config,
        gamma,
        weights,
    )
    hbf_metrics = evaluate_factor_performance(
        reconstruction,
        slices,
        communication,
        sensing,
        schedule,
        config,
        gamma,
        weights,
    )
    audit = _power_illumination_decomposition(
        C_BB=C,
        S_BB=S,
        gram_by_rb=np.repeat(
            np.eye(config.num_rf_chains, dtype=complex)[None],
            config.num_rb,
            axis=0,
        ),
        effective_sensing=effective_sensing,
        reconstruction=reconstruction,
        slices=slices,
        sensing_channels=sensing,
        schedule=schedule,
        weights=weights,
        raw_metrics=raw_metrics,
        hbf_metrics=hbf_metrics,
        config=config,
    )

    assert audit["raw_power_decomposition_reconciled"]
    assert audit["hbf_power_decomposition_reconciled"]
    assert audit["raw_illumination_decomposition_reconciled"]
    assert audit["hbf_illumination_decomposition_reconciled"]


def test_hash_provenance_preserves_physical_m3_and_a2():
    config = load_config(
        Path("configs/nearfield_wideband_training_continuous_16rf.yaml")
    )
    m4 = full_covariance_sensing_first_hbf_config()
    assert config_hash(config) == PHYSICAL_HASH
    assert default_qos_aware_hbf_config().normalized_hash == M3_HASH
    assert analog_algorithm_hash(frozen_a2_analog_design_config()) == A2_HASH
    assert FROZEN_A2_ANALOG_ALGORITHM_HASH == A2_HASH
    assert effective_hbf_algorithm_hash(
        m4, system_config=config, realized_gap_schema_version="v2"
    ) == NEW_M4_HASH
