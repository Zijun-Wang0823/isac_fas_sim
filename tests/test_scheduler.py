import dataclasses

import numpy as np

from core.config import load_config
from core.types import CSISummaryFeatures, SystemConfig
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.feature_extractors import extract_csi_summary_features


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
