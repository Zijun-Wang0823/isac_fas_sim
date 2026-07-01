from types import SimpleNamespace

import numpy as np

from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from train.train_full_model import build_training_config, make_env, sample_scenario


def args(**overrides):
    values = {
        "num_rb": 1,
        "num_candidate_ports": 7,
        "active_ports_per_fa": 2,
        "num_rf_chains": 4,
        "duration_max": 2,
        "p_max": 2.0,
        "traffic_arrival_lambda": 200.0,
        "packet_size_bits": 12000.0,
        "queue_max_bits": 1.0e6,
        "reward_lambda_rate": 1.0e-7,
        "reward_lambda_queue": 0.02,
        "reward_lambda_switch_power": 0.01,
        "reward_lambda_switch_delay": 0.01,
        "seed": 11,
        "gamma_min": 0.01,
        "rate_min": 2.0e5,
        "solver_max_iters": 25,
        "use_hbf": True,
        "scatterers_per_link": 2,
        "initial_queue_load_max": 0.25,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_training_config_supports_multi_active_ports_and_queue_penalty():
    config = build_training_config(args())

    assert config.num_active_ports_per_fa == 2
    assert config.num_active_ports == config.num_fa * 2
    assert config.reward_lambda_rate == 1.0e-7
    assert config.reward_lambda_queue > 0.0


def test_sample_scenario_includes_scatterers_queue_and_seed():
    config = build_training_config(args())
    scenario = sample_scenario(
        config,
        np.random.default_rng(3),
        scatterers_per_link=2,
        initial_queue_load_max=0.25,
    )

    assert scenario["scatterer_positions_comm"].shape == (config.num_users, 2, 3)
    assert scenario["scatterer_positions_sensing"].shape == (
        config.num_objects,
        2,
        3,
    )
    assert scenario["initial_queue_bits"].shape == (config.num_users,)
    assert np.all(scenario["initial_queue_bits"] >= 0.0)
    assert np.max(scenario["initial_queue_bits"]) <= 0.25 * config.queue_max_bits
    assert isinstance(scenario["channel_seed"], int)


def test_make_env_propagates_hbf_flag_and_initial_queue():
    parsed = args()
    config = build_training_config(parsed)
    scenario = sample_scenario(
        config,
        np.random.default_rng(4),
        scatterers_per_link=1,
        initial_queue_load_max=0.10,
    )
    scheduler = HeuristicCSIAwareScheduler(config)

    env = make_env(config, parsed, scheduler, scenario)

    assert env.use_hbf is True
    np.testing.assert_allclose(env.queue_lengths, scenario["initial_queue_bits"])
    assert env.scatterer_positions_comm.shape == (config.num_users, 1, 3)
