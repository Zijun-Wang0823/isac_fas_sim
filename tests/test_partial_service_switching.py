import dataclasses

import numpy as np
import pytest

from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.config import load_config
from core.ports import default_port_indices, index_to_coordinate
from core.switching_service import (
    compute_switching_availability,
    compute_top_reward_from_wallclock_metrics,
    compute_wallclock_cycle_metrics,
    duration_validity_metrics,
    zero_switching_phase_metrics,
)
from core.types import FastMetrics, SwitchingPhaseMetrics, SystemConfig, TopAction
from envs.protocol_env import ProtocolEnv
from policies.top_port_manager import DiscreteTopPortManager, top_state_to_tensor
from solvers.hbf_hardware import build_available_array_view


FULL_CONFIG = "configs/nearfield_wideband_hierarchical.yaml"


def small_config(**overrides):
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
            "duration_min": 1,
            "duration_max": 3,
            "top_duration_choices": None,
            "diagnostic_duration_choices": None,
            "g_max": 1,
            "u_max": 1,
            "p_max": 2.0,
            "movement_speed": 10.0,
            "movement_power": 0.001,
            "noise_power_comm": 1.0e-6,
            "noise_power_sensing": 1.0e-6,
            "traffic_arrival_lambda": 0.0,
            "initial_queue_bits": 0.0,
            "num_scene_scatterers": 0,
            "comm_paths_per_link": 1,
            "sensing_paths_per_link": 1,
            "fd_backend": "large_array",
            "switching_service_mode": "partial_service_survivors",
            "top_reward_from_raw_wallclock_metrics": True,
            "reward_move_energy_weight": 0.0,
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def test_full_config_moving_16_elements_leaves_1008_survivors():
    config = load_config(FULL_CONFIG)
    previous = default_port_indices(config)
    current = previous.copy()
    current[:2] = np.arange(16, 24, dtype=np.int64)

    availability = compute_switching_availability(previous, current, config)

    assert availability.num_moving == 16
    assert availability.num_survivors == 1008
    assert np.isclose(availability.survivor_fraction, 1008 / 1024)
    assert availability.switching_time > 0.0
    assert availability.switching_energy > 0.0


def test_stay_action_has_full_survivors_and_zero_switching_cost():
    config = load_config(FULL_CONFIG)
    ports = default_port_indices(config)

    availability = compute_switching_availability(ports, ports, config)

    assert availability.num_survivors == config.num_active_ports
    assert availability.num_moving == 0
    assert availability.switching_time == 0.0
    assert availability.switching_energy == 0.0


def test_permuted_same_active_set_is_all_survivors():
    config = small_config(
        num_fa=1,
        num_active_ports_per_fa=4,
        num_active_ports=4,
        num_rf_chains=4,
    )
    previous = np.array([[0, 2, 4, 7]])
    current = np.array([[7, 4, 2, 0]])

    availability = compute_switching_availability(previous, current, config)

    assert availability.num_survivors == 4
    assert availability.num_moving == 0
    assert availability.switching_time == 0.0


def test_survivor_channel_excludes_moving_elements():
    config = small_config(num_users=1, num_objects=1, g_max=1)
    previous = np.array([[0], [0]])
    current = np.array([[5], [0]])

    availability = compute_switching_availability(previous, current, config)
    full_view = build_available_array_view(config, previous)
    survivor_view = build_available_array_view(
        config,
        previous,
        available_mask=availability.survivor_mask,
        full_element_to_group=full_view.ttd_group_index,
    )
    channel = generate_wideband_nearfield_channel(
        survivor_view.coordinates,
        np.array([[20.0, 0.0, 1.0]]),
        np.array([[25.0, 1.0, 1.5]]),
        config,
        available_array_view=survivor_view,
    )

    previous_coords = index_to_coordinate(previous, config)
    np.testing.assert_allclose(availability.survivor_coordinates, previous_coords[[1]])
    assert availability.num_survivors == 1
    assert availability.num_moving == 1
    assert channel.h.shape[-1] == 1
    assert channel.a.shape[-1] == 1


def test_global_blackout_keeps_switching_phase_service_zero():
    config = small_config(switching_service_mode="global_blackout")
    env = ProtocolEnv(config=config, gamma_min=None, fd_backend="large_array")
    current = np.array([[5], [0]])

    result = env.step_top(TopAction(current, duration=1))

    assert result.tau_sw > 0.0
    assert env.last_switching_phase_metrics.fd_status == "not_solved_no_service"
    np.testing.assert_allclose(
        env.last_wallclock_metrics.switching_service,
        np.zeros(config.num_users),
    )
    assert env.last_wallclock_metrics.switching_sensing == 0.0


def test_partial_service_survivors_provide_switching_phase_service():
    config = small_config(num_users=1, num_objects=1, g_max=1)
    env = ProtocolEnv(config=config, gamma_min=None, fd_backend="large_array")
    current = np.array([[5], [0]])

    result = env.step_top(TopAction(current, duration=1))

    assert result.tau_sw > 0.0
    assert env.last_switching_availability.num_survivors == 1
    assert env.last_switching_phase_metrics.fd_status == "large_array_power_optimized"
    assert float(np.sum(env.last_wallclock_metrics.switching_service)) > 0.0
    assert env.last_wallclock_metrics.switching_sensing > 0.0


def test_partial_switching_service_reduces_queue_backlog_against_blackout():
    common = {
        "num_users": 1,
        "num_objects": 1,
        "g_max": 1,
        "initial_queue_bits": 1.0e9,
        "queue_max_bits": 2.0e9,
        "traffic_arrival_lambda": 0.0,
    }
    blackout_config = small_config(**common, switching_service_mode="global_blackout")
    partial_config = small_config(**common, switching_service_mode="partial_service_survivors")
    current = np.array([[5], [0]])
    blackout = ProtocolEnv(config=blackout_config, gamma_min=None, fd_backend="large_array")
    partial = ProtocolEnv(config=partial_config, gamma_min=None, fd_backend="large_array")

    blackout_result = blackout.step_top(TopAction(current, duration=1))
    partial_result = partial.step_top(TopAction(current, duration=1))

    assert float(np.sum(partial.last_wallclock_metrics.switching_service)) > 0.0
    assert float(np.sum(partial_result.queue_lengths)) < float(np.sum(blackout_result.queue_lengths))


def test_wallclock_metrics_and_reward_use_raw_service_accounting():
    config = small_config(
        data_time=1.0,
        pilot_time=0.5,
        reward_move_energy_weight=0.0,
        top_reward_sensing_weight=1.0,
        top_reward_rate_weight=0.0,
        top_reward_queue_weight=0.0,
        top_reward_slack_weight=1.0,
        top_sensing_ref=1.0,
        top_slack_ref=1.0,
    )
    phase = SwitchingPhaseMetrics(
        rate_per_user=np.array([100.0, 50.0]),
        sensing_score=10.0,
        fd_slack=2.0,
        schedule=None,
        fd_status="unit",
        service_duration=0.2,
        data_duty_factor=0.5,
    )
    post = FastMetrics(
        sinr=np.zeros((config.num_rb, config.num_users)),
        rate_per_user=np.array([200.0, 100.0]),
        sensing_score=20.0,
        total_power=0.0,
    )

    wall = compute_wallclock_cycle_metrics(
        switching_phase=phase,
        post_metrics=[post, post],
        post_qos_residuals=[1.0, 1.0],
        duration=2,
        tau_sw=0.2,
        queue_start=np.zeros(config.num_users),
        rate_min=np.zeros(config.num_users),
        config=config,
    )
    reward, breakdown = compute_top_reward_from_wallclock_metrics(
        wall,
        switching_energy=0.0,
        config=config,
    )

    np.testing.assert_allclose(wall.switching_service, [10.0, 5.0])
    np.testing.assert_allclose(wall.post_service, [400.0, 200.0])
    assert np.isclose(wall.cycle_duration, 3.2)
    assert np.isclose(wall.wallclock_sensing, 41.0 / 3.2)
    assert np.isclose(wall.slack_wallclock, 2.2 / 2.1)
    assert np.isclose(reward, breakdown["top_sensing_term"] - breakdown["top_slack_penalty"])


def test_normalized_wallclock_reward_does_not_reapply_weighted_sum_reference():
    config = small_config(
        data_time=1.0,
        pilot_time=0.5,
        reward_move_energy_weight=0.0,
        top_reward_sensing_weight=1.0,
        top_reward_rate_weight=0.0,
        top_reward_queue_weight=0.0,
        top_reward_slack_weight=0.0,
        top_sensing_ref=100.0,
        sensing_objective_mode="normalized_object_min_mean_illumination",
    )
    post = FastMetrics(
        sinr=np.zeros((config.num_rb, config.num_users)),
        rate_per_user=np.zeros(config.num_users),
        sensing_score=0.25,
        total_power=0.0,
    )
    wall = compute_wallclock_cycle_metrics(
        switching_phase=zero_switching_phase_metrics(config, 0.0),
        post_metrics=[post],
        post_qos_residuals=[0.0],
        duration=1,
        tau_sw=0.0,
        queue_start=np.zeros(config.num_users),
        rate_min=np.zeros(config.num_users),
        config=config,
    )

    reward, breakdown = compute_top_reward_from_wallclock_metrics(
        wall,
        switching_energy=0.0,
        config=config,
    )

    assert breakdown["top_sensing_term"] == pytest.approx(
        wall.wallclock_sensing
    )
    assert reward == pytest.approx(wall.wallclock_sensing)


def test_all_moving_elements_have_no_survivor_service():
    config = small_config(num_fa=2, num_active_ports_per_fa=1, num_active_ports=2)
    previous = np.array([[0], [0]])
    current = np.array([[5], [5]])

    availability = compute_switching_availability(previous, current, config)
    phase = zero_switching_phase_metrics(config, availability.switching_time)

    assert availability.num_survivors == 0
    assert availability.num_moving == 2
    np.testing.assert_allclose(phase.rate_per_user, np.zeros(config.num_users))
    assert phase.sensing_score == 0.0


def test_make_before_break_without_spares_is_rejected():
    with pytest.raises(ValueError, match="make_before_break requires"):
        small_config(
            switching_service_mode="make_before_break",
            make_before_break_enabled=True,
            temporary_extra_active_ports_per_fa=0,
        )


def test_top_manager_uses_explicit_duration_choices_and_reports_mask():
    config = small_config(top_duration_choices=[1, 3], diagnostic_duration_choices=[1, 3])
    env = ProtocolEnv(config=config, gamma_min=None, fd_backend="large_array")
    features = top_state_to_tensor(env.get_top_state(), config)
    policy = DiscreteTopPortManager(config, input_dim=features.size, random_seed=3)
    output = policy(features, duration_mask=np.array([False, True]))

    greedy = policy.greedy_action_with_info(output)
    sampled = policy.sample_action_with_info(output, np.random.default_rng(4))

    assert output.duration_logits.shape == (2,)
    assert greedy["duration_value"] == 3
    assert sampled["duration_value"] == 3
    np.testing.assert_array_equal(greedy["duration_valid_mask"], [False, True])
    greedy["action"].validate(config)
    sampled["action"].validate(config)


def test_duration_validity_keeps_correlation_and_displacement_diagnostic_only():
    config = small_config(
        data_time=1.0,
        pilot_time=0.0 + 1.0e-6,
        duration_channel_corr_min=0.8,
        duration_max_displacement_range_fraction=0.05,
    )
    users = np.array([[100.0, 0.0, 1.0], [110.0, 0.0, 1.0]])
    objects = np.array([[120.0, 0.0, 1.0]])
    slow_velocity = np.zeros((config.num_users, 3))
    fast_velocity = np.full((config.num_users, 3), [20.0, 0.0, 0.0])
    object_velocity = np.zeros((config.num_objects, 3))

    valid = duration_validity_metrics(
        duration=1,
        tau_sw=0.0,
        user_positions=users,
        object_positions=objects,
        user_velocities=slow_velocity,
        object_velocities=object_velocity,
        comm_channel_correlation=0.95,
        sensing_channel_correlation=0.95,
        config=config,
    )
    diagnostic = duration_validity_metrics(
        duration=512,
        tau_sw=0.0,
        user_positions=users,
        object_positions=objects,
        user_velocities=fast_velocity,
        object_velocities=object_velocity,
        comm_channel_correlation=0.5,
        sensing_channel_correlation=0.95,
        config=config,
    )

    assert valid.is_valid
    assert diagnostic.is_valid
    assert diagnostic.invalidity_reason == ""
    assert diagnostic.comm_channel_correlation == 0.5
    assert diagnostic.displacement_range_fraction > 0.05
