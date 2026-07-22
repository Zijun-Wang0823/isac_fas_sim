import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.ports import compute_switching_cost
from core.types import SystemConfig, TopAction
from envs.protocol_env import ProtocolEnv
from solvers.hbf_communication_preservation import (
    FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
)


def make_config(**overrides):
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 1,
            "num_users": 2,
            "num_objects": 1,
            "num_fa": 2,
            "num_candidate_ports": 8,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "rb_frequencies": [28.0e9],
            "duration_max": 3,
            "top_duration_choices": None,
            "diagnostic_duration_choices": None,
            "g_max": 2,
            "u_max": 1,
            "p_max": 2.0,
            "movement_speed": 0.08,
            "movement_power": 0.01,
            "noise_power_comm": 1.0e-3,
            "noise_power_sensing": 1.0e-3,
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def action(config, indices, duration=1):
    return TopAction(np.asarray(indices, dtype=int), duration=duration)


def test_hbf_execution_requires_explicit_or_saved_mode():
    config = make_config()
    with pytest.raises(ValueError, match="explicit hbf_mode"):
        ProtocolEnv(config=config, use_hbf=True)


def test_history_gap_execution_requires_mode_even_when_hbf_output_is_disabled():
    config = make_config(layer2_gap_input_mode="predecision_and_history")
    with pytest.raises(ValueError, match="explicit hbf_mode"):
        ProtocolEnv(config=config, use_hbf=False)


def test_disabled_hbf_execution_has_no_active_hash():
    env = ProtocolEnv(config=make_config(), use_hbf=False)
    assert env.hbf_execution_required is False
    assert env.hbf_algorithm_hash == ""
    assert env.canonical_hbf_algorithm_mode == "disabled"


def test_conflicting_explicit_and_restored_modes_fail_loudly():
    with pytest.raises(ValueError, match="conflicts with saved snapshot mode"):
        ProtocolEnv(
            config=make_config(),
            use_hbf=True,
            hbf_algorithm_mode="legacy_unweighted",
            restored_hbf_metadata={
                "persisted_hbf_mode": FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
            },
        )


def test_historical_qos_repair_alias_restores_without_rewriting_source_mode():
    old_hash = "b39f075b1a641015a11d85c6b7bebf28f1f3d3b733c6886432bb1486481f5b10"
    env = ProtocolEnv(
        config=make_config(),
        use_hbf=True,
        restored_hbf_metadata={
            "persisted_hbf_mode": "qos_repair",
            "normalized_hbf_algorithm_hash": old_hash,
            "legacy_source_hash": old_hash,
        },
    )
    assert env.canonical_hbf_algorithm_mode == (
        FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE
    )
    assert env.hbf_algorithm_metadata["persisted_hbf_mode"] == "qos_repair"
    assert env.hbf_mode_source == "restored_snapshot"


def test_step_top_returns_finite_reward():
    config = make_config()
    env = ProtocolEnv(config=config, gamma_min=0.01)

    result = env.step_top(action(config, [[0], [0]], duration=1))

    assert np.isfinite(result.reward)
    assert np.all(np.isfinite(result.rate_avg))
    assert np.isfinite(result.sensing_avg)


def test_duration_controls_number_of_fast_transmissions():
    config = make_config()
    env = ProtocolEnv(config=config, gamma_min=0.01)

    result = env.step_top(action(config, [[0], [0]], duration=3))

    assert len(result.fast_metrics) == 3


def test_switching_cost_occurs_once_per_slow_epoch():
    config = make_config()
    env = ProtocolEnv(config=config, gamma_min=0.01)
    previous = np.array([[0], [0]])
    current = np.array([[3], [0]])
    env.previous_indices = previous.copy()

    result = env.step_top(action(config, current, duration=3))
    expected = compute_switching_cost(previous, current, config)

    assert result.e_sw == expected["e_sw"]
    assert result.tau_sw == expected["tau_sw"]


def test_movement_is_penalized_in_reward_for_same_selected_ports():
    config = make_config()
    current = np.array([[2], [0]])
    no_move = ProtocolEnv(config=config, gamma_min=0.01)
    moved = ProtocolEnv(config=config, gamma_min=0.01)
    no_move.previous_indices = current.copy()
    moved.previous_indices = np.array([[0], [0]])

    no_move_result = no_move.step_top(action(config, current, duration=1))
    moved_result = moved.step_top(action(config, current, duration=1))

    assert moved_result.reward < no_move_result.reward


def test_larger_duration_amortizes_switching_delay():
    config = make_config()
    current = np.array([[3], [0]])
    short_env = ProtocolEnv(config=config, gamma_min=0.01)
    long_env = ProtocolEnv(config=config, gamma_min=0.01)

    short_result = short_env.step_top(action(config, current, duration=1))
    long_result = long_env.step_top(action(config, current, duration=3))

    assert long_result.tau_sw == short_result.tau_sw
    assert long_result.reward > short_result.reward


def test_active_metrics_remain_independent_of_switching_delay():
    config = make_config()
    current = np.array([[2], [0]])
    no_move = ProtocolEnv(config=config, gamma_min=0.01)
    moved = ProtocolEnv(config=config, gamma_min=0.01)
    no_move.previous_indices = current.copy()
    moved.previous_indices = np.array([[0], [0]])

    no_move_result = no_move.step_top(action(config, current, duration=1))
    moved_result = moved.step_top(action(config, current, duration=1))

    np.testing.assert_allclose(
        no_move_result.fast_metrics[0].rate_per_user,
        moved_result.fast_metrics[0].rate_per_user,
        rtol=1.0e-4,
        atol=1.0e-4,
    )
    assert no_move_result.tau_sw < moved_result.tau_sw


def test_top_state_contains_no_selected_placement_csi():
    config = make_config()
    env = ProtocolEnv(config=config, gamma_min=0.01)

    state = env.get_top_state()

    assert "h" not in state
    assert "a" not in state
    assert "H" not in state
    assert "A" not in state


def test_reset_uses_valid_default_ports_for_multi_active_fa():
    config = make_config(
        num_candidate_ports=8,
        num_active_ports_per_fa=2,
        num_active_ports=4,
        num_rf_chains=4,
    )
    env = ProtocolEnv(config=config, gamma_min=0.01)

    for row in env.previous_indices:
        assert np.unique(row).size == config.num_active_ports_per_fa


def test_poisson_queue_arrivals_drive_scheduler_queue_input():
    config = make_config(
        traffic_arrival_lambda=1.0e6,
        packet_size_bits=1.0,
        queue_max_bits=1.0e9,
        initial_queue_bits=0.0,
    )
    env = ProtocolEnv(config=config, gamma_min=0.01)

    result = env.step_top(action(config, [[0], [0]], duration=1))

    assert np.sum(result.queue_arrivals) > 0.0
    assert result.queue_lengths.shape == (config.num_users,)
    assert result.served_bits.shape == (config.num_users,)
    assert np.all(result.queue_lengths >= 0.0)
    assert not np.allclose(env.last_fast_records[0]["q_buf"], np.ones(config.num_users))


def test_user_and_target_positions_move_over_protocol_time():
    config = make_config(traffic_arrival_lambda=0.0)
    user_positions = np.array([[30.0, 0.0, 1.2], [42.0, 1.5, 1.4]])
    object_positions = np.array([[60.0, -2.0, 1.0]])
    user_velocities = np.array([[1.0, 0.5, 0.0], [-0.2, 0.1, 0.0]])
    object_velocities = np.array([[0.3, -0.4, 0.0]])
    env = ProtocolEnv(
        config=config,
        user_positions=user_positions,
        object_positions=object_positions,
        user_velocities=user_velocities,
        object_velocities=object_velocities,
        gamma_min=0.01,
        fd_backend="large_array",
    )

    result = env.step_top(action(config, [[0], [0]], duration=2))

    expected_time = 2 * (config.pilot_time + config.data_time)
    assert result.tau_sw == 0.0
    assert np.isclose(env.mobility_elapsed_time, expected_time)
    np.testing.assert_allclose(
        env.user_positions, user_positions + expected_time * user_velocities
    )
    np.testing.assert_allclose(
        env.object_positions, object_positions + expected_time * object_velocities
    )
