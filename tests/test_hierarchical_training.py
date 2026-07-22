from types import SimpleNamespace

import numpy as np

from envs.protocol_env import ProtocolEnv
from core.types import TopAction
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.neural_scheduler import NeuralScheduler
from policies.top_port_manager import DiscreteTopPortManager, top_state_to_tensor
from train.train_full_model import build_training_config, make_env, sample_scenario
from train.train_hierarchical import joint_rollout_step


def args(**overrides):
    values = {
        "num_rb": 1,
        "num_users": 2,
        "num_objects": 1,
        "num_fa": 3,
        "num_candidate_ports": 4,
        "active_ports_per_fa": 1,
        "num_rf_chains": 3,
        "duration_max": 2,
        "g_max": 1,
        "u_max": 1,
        "fa_length_lambda": 2.0,
        "port_movement_speed": 1.0,
        "port_movement_power": 0.01,
        "p_max": 2.0,
        "traffic_arrival_lambda": 100.0,
        "packet_size_bits": 12000.0,
        "queue_max_bits": 1.0e6,
        "reward_lambda_rate": 1.0e-7,
        "reward_lambda_queue": 0.02,
        "reward_lambda_switch_power": 0.01,
        "reward_lambda_switch_delay": 0.01,
        "seed": 19,
        "gamma_min": 0.01,
        "rate_min": 2.0e5,
        "solver_max_iters": 25,
        "fd_backend": "large_array",
        "use_hbf": False,
        "scatterers_per_link": 0,
        "initial_queue_load_max": 0.0,
        "user_speed_mps": 0.0,
        "target_speed_mps": 0.0,
        "hidden_dim": 8,
        "top_lr": 0.001,
        "scheduler_lr": 0.001,
        "value_lr": 0.001,
        "scheduler_entropy": 0.001,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_protocol_env_records_fast_rewards_per_duration():
    parsed = args()
    config = build_training_config(parsed)
    scenario = sample_scenario(config, np.random.default_rng(20), scatterers_per_link=0)
    scheduler = NeuralScheduler(config, hidden_dim=8, random_seed=21, stochastic=True)
    env = make_env(config, parsed, scheduler, scenario)

    result = env.step_top(TopAction(env.previous_indices.copy(), config.duration_max))

    assert len(env.last_fast_records) == result.duration
    assert len(env.last_fast_records) == config.duration_max
    assert all(np.isfinite(record["fast_reward"]) for record in env.last_fast_records)
    assert "movement_cost" not in env.last_fast_records[0]["fast_reward_breakdown"]


def test_joint_rollout_produces_d_fast_rewards_and_one_top_reward():
    parsed = args()
    config = build_training_config(parsed)
    rng = np.random.default_rng(22)
    scenario = sample_scenario(config, rng, scatterers_per_link=0)
    probe = ProtocolEnv(config=config)
    features = top_state_to_tensor(probe.get_top_state(), config)
    top_policy = DiscreteTopPortManager(
        config, input_dim=features.size, hidden_dim=8, random_seed=23
    )
    scheduler = NeuralScheduler(config, hidden_dim=8, random_seed=24, stochastic=True)
    teacher = HeuristicCSIAwareScheduler(config)

    row, baseline = joint_rollout_step(
        config,
        parsed,
        top_policy,
        scheduler,
        teacher,
        scenario,
        rng,
        top_baseline=0.0,
        update_top=True,
        update_scheduler=True,
    )

    assert row["fast_reward_count"] == row["duration"]
    assert row["fast_reward_count"] >= 1
    assert np.isfinite(row["top_reward"])
    assert np.isfinite(row["fast_reward"])
    assert np.isfinite(baseline)
