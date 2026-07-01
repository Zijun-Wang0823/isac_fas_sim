import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.types import CSISummaryFeatures, SystemConfig
from envs.protocol_env import ProtocolEnv
from policies.neural_scheduler import NeuralScheduler
from policies.top_port_manager import DiscreteTopPortManager, top_state_to_tensor


def make_config(**overrides):
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 2,
            "num_users": 2,
            "num_objects": 1,
            "num_fa": 2,
            "num_candidate_ports": 5,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "rb_frequencies": [28.0e9, 28.001e9],
            "duration_min": 1,
            "duration_max": 3,
            "g_max": 1,
            "u_max": 1,
            "movement_speed": 0.08,
            "movement_power": 0.01,
            "noise_power_comm": 1.0e-3,
            "noise_power_sensing": 1.0e-3,
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def blank_csi(config):
    return CSISummaryFeatures(
        g_c=np.ones((config.num_rb, config.num_users)),
        g_s=np.ones((config.num_rb, config.num_objects)),
        rate0_c=np.ones((config.num_rb, config.num_users)),
        scnr0_s=np.ones((config.num_rb, config.num_objects)),
        rho_cc=np.zeros((config.num_rb, config.num_users, config.num_users)),
        rho_cs=np.zeros((config.num_rb, config.num_users, config.num_objects)),
        rho_ss=np.zeros((config.num_rb, config.num_objects, config.num_objects)),
    )


def test_top_manager_outputs_discrete_port_and_duration_logits():
    config = make_config()
    env = ProtocolEnv(config=config)
    features = top_state_to_tensor(env.get_top_state(), config)
    policy = DiscreteTopPortManager(config, input_dim=features.size)

    output = policy(features)

    assert output.port_logits.shape == (
        config.num_fa,
        config.num_active_ports_per_fa,
        config.num_candidate_ports,
    )
    assert output.duration_logits.shape == (
        config.duration_max - config.duration_min + 1,
    )


def test_top_state_encoder_includes_queue_lengths():
    config = make_config(queue_max_bits=100.0)
    env = ProtocolEnv(config=config)
    empty = top_state_to_tensor(env.get_top_state(), config)
    env.queue_lengths = np.array([40.0, 80.0])
    congested = top_state_to_tensor(env.get_top_state(), config)

    assert congested.size == empty.size
    assert not np.allclose(congested, empty)
    np.testing.assert_allclose(congested[-4:-2], [0.4, 0.8])


def test_top_manager_applies_masks_and_returns_valid_greedy_action():
    config = make_config()
    env = ProtocolEnv(config=config)
    features = top_state_to_tensor(env.get_top_state(), config)
    policy = DiscreteTopPortManager(config, input_dim=features.size)
    port_mask = np.ones(
        (config.num_fa, config.num_active_ports_per_fa, config.num_candidate_ports),
        dtype=bool,
    )
    port_mask[0, 0, 0] = False
    duration_mask = np.array([False, True, True])

    output = policy(features, port_mask=port_mask, duration_mask=duration_mask)
    action = policy.greedy_action(output)

    assert np.isneginf(output.port_logits[0, 0, 0])
    assert np.isneginf(output.duration_logits[0])
    action.validate(config)


def test_top_manager_returns_unique_ports_for_multi_active_fa():
    config = make_config(
        num_fa=2,
        num_candidate_ports=6,
        num_active_ports_per_fa=2,
        num_active_ports=4,
        num_rf_chains=4,
    )
    env = ProtocolEnv(config=config)
    features = top_state_to_tensor(env.get_top_state(), config)
    policy = DiscreteTopPortManager(config, input_dim=features.size, random_seed=3)
    output = policy(features)

    greedy = policy.greedy_action(output)
    sampled = policy.sample_action(output, np.random.default_rng(4))

    greedy.validate(config)
    sampled.validate(config)
    for row in greedy.port_indices:
        assert np.unique(row).size == config.num_active_ports_per_fa
    for row in sampled.port_indices:
        assert np.unique(row).size == config.num_active_ports_per_fa


def test_top_state_encoder_rejects_selected_placement_csi_keys():
    config = make_config()
    env = ProtocolEnv(config=config)
    state = env.get_top_state()
    state["h"] = np.zeros((config.num_users, config.num_rb, config.num_active_ports))

    with pytest.raises(ValueError, match="CSI"):
        top_state_to_tensor(state, config)


def test_neural_scheduler_outputs_logits_and_decodes_caps():
    config = make_config()
    csi = blank_csi(config)
    scheduler = NeuralScheduler(config)

    logits_c, logits_s = scheduler(
        csi,
        q_buf=np.zeros(config.num_users),
        rate_violation=np.zeros(config.num_users),
        sensing_history=np.zeros(config.num_objects),
    )
    action = scheduler.decode(logits_c, logits_s)

    assert logits_c.shape == (config.num_rb, config.num_users)
    assert logits_s.shape == (config.num_rb, config.num_objects)
    assert np.all(np.sum(action.M_c, axis=1) <= config.g_max)
    assert np.all(np.sum(action.M_s, axis=1) <= config.u_max)


def test_neural_scheduler_save_and_load_roundtrip(tmp_path):
    config = make_config()
    csi = blank_csi(config)
    scheduler = NeuralScheduler(config, hidden_dim=8, random_seed=5)
    logits_before = scheduler(
        csi,
        q_buf=np.array([1.0, 2.0]),
        rate_violation=np.zeros(config.num_users),
        sensing_history=np.zeros(config.num_objects),
    )
    path = tmp_path / "scheduler.npz"

    scheduler.save(str(path))
    restored = NeuralScheduler.from_file(config, str(path))
    logits_after = restored(
        csi,
        q_buf=np.array([1.0, 2.0]),
        rate_violation=np.zeros(config.num_users),
        sensing_history=np.zeros(config.num_objects),
    )

    np.testing.assert_allclose(logits_after[0], logits_before[0])
    np.testing.assert_allclose(logits_after[1], logits_before[1])
