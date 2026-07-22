import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.types import CSISummaryFeatures, ScheduleAction, SystemConfig
from policies.csi_aware_scheduler import (
    HeuristicCSIAwareScheduler,
    QueueAwareOrthogonalJointScheduler,
    compute_comm_sensing_correlation,
    compute_queue_relief,
    default_heuristic_scheduler,
    jain_fairness,
)
from policies.feature_extractors import extract_csi_summary_features
from train.continuous_stage1_common import load_continuous_stage1_config


def make_config(**overrides):
    raw = dataclasses.asdict(load_config())
    raw["movement_speed"] = 0.08
    raw["movement_power"] = 0.01
    raw["noise_power_comm"] = 1.0e-9
    raw["noise_power_sensing"] = 1.0e-9
    raw.update(overrides)
    if "num_rb" in overrides:
        raw["rb_frequencies"] = [
            28.0e9 + 1.0e6 * idx for idx in range(overrides["num_rb"])
        ]
    return SystemConfig.from_dict(raw)


def blank_features(config):
    return CSISummaryFeatures(
        g_c=np.zeros((config.num_rb, config.num_users)),
        g_s=np.zeros((config.num_rb, config.num_objects)),
        rate0_c=np.zeros((config.num_rb, config.num_users)),
        scnr0_s=np.zeros((config.num_rb, config.num_objects)),
        rho_cc=np.zeros((config.num_rb, config.num_users, config.num_users)),
        rho_cs=np.zeros((config.num_rb, config.num_users, config.num_objects)),
        rho_ss=np.zeros((config.num_rb, config.num_objects, config.num_objects)),
    )


def test_feature_shapes_are_correct():
    config = load_config()
    h = np.ones((config.num_users, config.num_rb, config.num_active_ports), dtype=complex)
    a = np.ones(
        (config.num_objects, config.num_rb, config.num_active_ports), dtype=complex
    )

    features = extract_csi_summary_features(
        h,
        a,
        config.noise_power_comm,
        config.noise_power_sensing,
        config.reference_power,
        config.epsilon,
    )

    features.validate(config)
    assert features.g_c.shape == (config.num_rb, config.num_users)
    assert features.rho_cs.shape == (
        config.num_rb,
        config.num_users,
        config.num_objects,
    )


def test_features_have_no_nan_or_inf_and_zero_self_correlations():
    config = load_config()
    rng = np.random.default_rng(3)
    h = rng.normal(size=(config.num_users, config.num_rb, config.num_active_ports)) + (
        1j * rng.normal(size=(config.num_users, config.num_rb, config.num_active_ports))
    )
    a = rng.normal(size=(config.num_objects, config.num_rb, config.num_active_ports)) + (
        1j * rng.normal(
            size=(config.num_objects, config.num_rb, config.num_active_ports)
        )
    )

    features = extract_csi_summary_features(
        h,
        a,
        config.noise_power_comm,
        config.noise_power_sensing,
        config.reference_power,
        config.epsilon,
    )

    for value in dataclasses.astuple(features):
        if value is None:
            continue
        assert np.all(np.isfinite(value))
    for b in range(config.num_rb):
        np.testing.assert_allclose(np.diag(features.rho_cc[b]), 0.0)
        np.testing.assert_allclose(np.diag(features.rho_ss[b]), 0.0)


def test_scheduler_masks_have_shapes_and_respect_caps():
    config = load_config()
    features = blank_features(config)
    features.rate0_c[:] = 1.0
    features.scnr0_s[:] = 1.0
    scheduler = HeuristicCSIAwareScheduler(config)

    action = scheduler.schedule(
        features,
        q_buf=np.ones(config.num_users),
        rate_violation=np.zeros(config.num_users),
        sensing_history=np.zeros(config.num_objects),
    )

    assert action.M_c.shape == (config.num_rb, config.num_users)
    assert action.M_s.shape == (config.num_rb, config.num_objects)
    assert np.all(np.sum(action.M_c, axis=1) <= config.g_max)
    assert np.all(np.sum(action.M_s, axis=1) <= config.u_max)


def test_stronger_controlled_user_channel_is_selected():
    config = make_config(num_rb=1, num_users=2, num_objects=1, g_max=1, u_max=1)
    features = blank_features(config)
    features.rate0_c[0] = [1.0, 5.0]
    features.scnr0_s[0, 0] = 1.0

    action = HeuristicCSIAwareScheduler(config).schedule(
        features,
        q_buf=np.zeros(config.num_users),
        rate_violation=np.zeros(config.num_users),
        sensing_history=np.zeros(config.num_objects),
    )

    assert action.M_c[0, 1]
    assert not action.M_c[0, 0]


def test_correlated_users_are_penalized_when_alternative_exists():
    config = make_config(num_rb=1, num_users=3, num_objects=1, g_max=2, u_max=1)
    features = blank_features(config)
    features.rate0_c[0] = [10.0, 9.0, 8.0]
    features.scnr0_s[0, 0] = 1.0
    features.rho_cc[0, 0, 1] = 0.95
    features.rho_cc[0, 1, 0] = 0.95

    action = HeuristicCSIAwareScheduler(config).schedule(
        features,
        q_buf=np.zeros(config.num_users),
        rate_violation=np.zeros(config.num_users),
        sensing_history=np.zeros(config.num_objects),
    )

    assert action.M_c[0, 0]
    assert action.M_c[0, 2]
    assert not action.M_c[0, 1]


def test_communication_sensing_compatible_object_receives_higher_score():
    config = make_config(num_rb=1, num_users=1, num_objects=2, g_max=1, u_max=1)
    features = blank_features(config)
    features.rate0_c[0, 0] = 5.0
    features.scnr0_s[0] = [2.0, 2.0]
    features.rho_cs[0, 0, 0] = 0.95
    features.rho_cs[0, 0, 1] = 0.05

    action = HeuristicCSIAwareScheduler(config).schedule(
        features,
        q_buf=np.zeros(config.num_users),
        rate_violation=np.zeros(config.num_users),
        sensing_history=np.zeros(config.num_objects),
    )

    assert action.M_s[0, 1]
    assert not action.M_s[0, 0]


def test_joint_scheduler_assigns_every_rb_with_fixed_coverage_and_caps():
    config = load_continuous_stage1_config()
    features = blank_features(config)
    features.rate0_c[:] = 1.0
    features.scnr0_s[:] = 1.0
    scheduler = QueueAwareOrthogonalJointScheduler(config)
    action = scheduler.schedule(
        features,
        q_buf=np.arange(1, config.num_users + 1) * 10_000.0,
        rate_violation=np.zeros(config.num_users),
        sensing_history=np.zeros(config.num_objects),
    )
    user_counts = np.sum(action.M_c, axis=0)
    object_counts = np.sum(action.M_s, axis=0)
    np.testing.assert_array_equal(np.sum(action.M_c, axis=1), 1)
    np.testing.assert_array_equal(np.sum(action.M_s, axis=1), 1)
    assert np.all((user_counts >= 1) & (user_counts <= 4))
    assert np.all((object_counts >= 1) & (object_counts <= 5))
    np.testing.assert_array_equal(
        scheduler.last_diagnostics.per_user_rb_counts, user_counts
    )
    np.testing.assert_array_equal(
        scheduler.last_diagnostics.per_object_rb_counts, object_counts
    )


def test_queue_relief_increases_with_backlog_and_decreases_after_service():
    predicted = np.asarray([[100.0, 100.0]])
    initial = compute_queue_relief(np.asarray([50.0, 300.0]), predicted, 300.0)
    after = compute_queue_relief(np.asarray([0.0, 200.0]), predicted, 300.0)
    assert initial[0, 1] > initial[0, 0]
    assert after[0, 0] < initial[0, 0]
    assert after[0, 1] == initial[0, 1]


def test_joint_scheduler_allocates_more_rbs_to_larger_residual_queue():
    config = load_continuous_stage1_config()
    features = blank_features(config)
    features.rate0_c[:] = 1.0
    features.scnr0_s[:] = 1.0
    queues = np.asarray([1.0e6, 1.0e3, 1.0e3, 1.0e3, 1.0e3, 1.0e3])
    scheduler = QueueAwareOrthogonalJointScheduler(config)
    action = scheduler.schedule(
        features, queues, np.zeros(6), np.zeros(4)
    )
    counts = np.sum(action.M_c, axis=0)
    assert counts[0] == 4
    assert counts[0] > np.min(counts[1:])
    assert scheduler.last_diagnostics.queue_remaining_bits[0] < queues[0]


def test_joint_pair_selection_prefers_lower_correlation_under_equal_utility():
    config = make_config(
        num_rb=2,
        num_users=1,
        num_objects=2,
        g_max=1,
        u_max=1,
        traffic_arrival_lambda=1.0,
    )
    features = blank_features(config)
    features.rate0_c[:] = 1.0
    features.scnr0_s[:] = 1.0
    features.rho_cs[:] = 0.9
    features.rho_cs[0, 0, 0] = 0.1
    features.rho_cs[1, 0, 1] = 0.1
    scheduler = QueueAwareOrthogonalJointScheduler(config)
    action = scheduler.schedule(features, np.ones(1), np.zeros(1), np.zeros(2))
    assert action.M_s[0, 0]
    assert action.M_s[1, 1]
    np.testing.assert_allclose(scheduler.last_diagnostics.selected_rho_cs, 0.1)


def test_correlation_normalization_and_threshold_relaxation_are_deterministic():
    config = make_config(
        num_rb=4,
        num_users=2,
        num_objects=2,
        g_max=1,
        u_max=1,
        traffic_arrival_lambda=1.0,
    )
    features = blank_features(config)
    features.rate0_c[:] = 1.0
    features.scnr0_s[:] = 1.0
    features.rho_cs[:] = 0.8
    rho = compute_comm_sensing_correlation(features, config)
    assert np.all((rho >= 0.0) & (rho <= 1.0))
    outcomes = []
    for _ in range(2):
        scheduler = QueueAwareOrthogonalJointScheduler(config)
        action = scheduler.schedule(
            features, np.ones(2), np.zeros(2), np.zeros(2)
        )
        outcomes.append(
            (
                action.M_c.copy(),
                action.M_s.copy(),
                scheduler.last_diagnostics.active_correlation_threshold,
                scheduler.last_diagnostics.threshold_relaxation_count,
                scheduler.last_diagnostics.pairs_admitted_after_relaxation,
            )
        )
    np.testing.assert_array_equal(outcomes[0][0], outcomes[1][0])
    np.testing.assert_array_equal(outcomes[0][1], outcomes[1][1])
    assert outcomes[0][2:] == outcomes[1][2:]
    assert outcomes[0][2] == 0.9
    assert outcomes[0][3] == 2
    assert outcomes[0][4] == config.num_rb


def test_local_improvement_and_selected_correlation_diagnostics_reconcile():
    config = load_continuous_stage1_config()
    rng = np.random.default_rng(123)
    features = blank_features(config)
    features.rate0_c[:] = rng.uniform(0.1, 4.0, features.rate0_c.shape)
    features.scnr0_s[:] = rng.uniform(0.1, 4.0, features.scnr0_s.shape)
    features.rho_cs[:] = rng.uniform(0.0, 0.45, features.rho_cs.shape)
    scheduler = QueueAwareOrthogonalJointScheduler(config)
    action = scheduler.schedule(
        features, np.linspace(1.0e4, 8.0e5, 6), np.zeros(6), np.zeros(4)
    )
    diagnostics = scheduler.last_diagnostics
    selected_users = np.argmax(action.M_c, axis=1)
    selected_objects = np.argmax(action.M_s, axis=1)
    expected_rho = features.rho_cs[
        np.arange(config.num_rb), selected_users, selected_objects
    ]
    np.testing.assert_allclose(diagnostics.selected_rho_cs, expected_rho)
    assert (
        diagnostics.objective_after_local_improvement
        >= diagnostics.objective_before_local_improvement - 1.0e-12
    )
    assert diagnostics.selected_joint_score.shape == (config.num_rb,)
    assert diagnostics.rho_cs_quantiles.shape == (6,)


def test_joint_scheduler_state_resume_reproduces_next_assignment():
    config = load_continuous_stage1_config()
    features = blank_features(config)
    features.rate0_c[:] = np.linspace(0.5, 1.5, config.num_users)
    features.scnr0_s[:] = np.linspace(0.5, 1.5, config.num_objects)
    first = QueueAwareOrthogonalJointScheduler(config)
    schedule = first.schedule(
        features, np.arange(1, 7) * 20_000.0, np.zeros(6), np.zeros(4)
    )
    first.observe_outcome(
        schedule,
        actual_hbf_rate=np.arange(1, 7) * 1.0e6,
        actual_served_bits=np.arange(1, 7) * 1000.0,
        active_rate_violation=np.arange(6) * 10.0,
    )
    state = first.state_dict()
    restored = QueueAwareOrthogonalJointScheduler(config)
    restored.load_state_dict(state)
    expected = first.schedule(
        features, np.arange(1, 7) * 30_000.0, np.arange(6), np.arange(4)
    )
    actual = restored.schedule(
        features, np.arange(1, 7) * 30_000.0, np.arange(6), np.arange(4)
    )
    np.testing.assert_array_equal(actual.M_c, expected.M_c)
    np.testing.assert_array_equal(actual.M_s, expected.M_s)
    np.testing.assert_array_equal(
        restored.last_diagnostics.selected_joint_score,
        first.last_diagnostics.selected_joint_score,
    )


def test_joint_scheduler_service_and_sensing_age_use_explicit_outcome():
    config = make_config(
        num_rb=1,
        num_users=2,
        num_objects=2,
        g_max=1,
        u_max=1,
        traffic_arrival_lambda=1.0,
    )
    scheduler = QueueAwareOrthogonalJointScheduler(config)
    action = ScheduleAction(
        M_c=np.asarray([[True, False]]),
        M_s=np.asarray([[False, True]]),
    )
    scheduler.observe_outcome(
        action,
        actual_hbf_rate=np.asarray([2.0, 0.0]),
        actual_served_bits=np.asarray([1.0, 0.0]),
        active_rate_violation=np.zeros(2),
    )
    np.testing.assert_array_equal(scheduler.communication_service_age, [0.0, 1.0])
    np.testing.assert_array_equal(scheduler.sensing_service_age, [1.0, 0.0])


def test_scheduler_default_selection_preserves_legacy_discrete_path():
    discrete = load_config("configs/nearfield_wideband_training_32rf.yaml")
    continuous = load_continuous_stage1_config()
    assert type(default_heuristic_scheduler(discrete)) is HeuristicCSIAwareScheduler
    assert (
        type(default_heuristic_scheduler(continuous))
        is QueueAwareOrthogonalJointScheduler
    )


def test_jain_fairness_matches_definition():
    assert jain_fairness([1.0, 1.0, 1.0]) == pytest.approx(1.0)
    assert jain_fairness([1.0, 0.0]) == pytest.approx(0.5)
