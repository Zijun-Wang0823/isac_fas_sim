import dataclasses

import numpy as np

from core.config import load_config
from core.metrics import (
    aggregate_cycle_metrics,
    compute_fast_reward,
    compute_top_reward,
    evaluate_fast_metrics,
)
from core.types import ChannelBatch, CycleResult, FDResult, ScheduleAction, SystemConfig
from solvers.covariance_factor import (
    factorize_fd_covariances,
    reconstruct_covariance,
)


def make_config(**overrides):
    raw = dataclasses.asdict(load_config())
    raw["movement_speed"] = 0.08
    raw["movement_power"] = 0.01
    raw["noise_power_comm"] = 1.0e-3
    raw["noise_power_sensing"] = 1.0e-3
    raw.update(overrides)
    if "num_rb" in overrides:
        raw["rb_frequencies"] = [
            28.0e9 + 1.0e6 * idx for idx in range(overrides["num_rb"])
        ]
    return SystemConfig.from_dict(raw)


def small_fd_case():
    config = make_config(
        num_rb=1,
        num_users=2,
        num_objects=1,
        num_fa=2,
        num_active_ports_per_fa=1,
        num_active_ports=2,
        num_rf_chains=2,
        g_max=2,
        u_max=1,
        p_max=10.0,
    )
    C = np.zeros((2, 1, 2, 2), dtype=complex)
    C[0, 0] = np.array([[1.0, 0.2], [0.2, 0.5]], dtype=complex)
    C[1, 0] = np.array([[0.4, 0.0], [0.0, 0.1]], dtype=complex)
    S = np.zeros((1, 2, 2), dtype=complex)
    S[0] = np.array([[0.3, 0.1], [0.1, 0.2]], dtype=complex)
    fd_result = FDResult(
        C=C,
        S=S,
        xi=np.zeros((2, 1)),
        objective_value=0.0,
        status="optimal",
    )
    h = np.array([[[1.0 + 0j, 0.0 + 0j]], [[0.0 + 0j, 1.0 + 0j]]])
    a = np.array([[[1.0 + 0j, 1.0 + 0j]]]) / np.sqrt(2.0)
    H = np.zeros((2, 1, 2, 2), dtype=complex)
    A = np.zeros((1, 1, 2, 2), dtype=complex)
    for k in range(2):
        H[k, 0] = np.outer(h[k, 0], np.conjugate(h[k, 0]))
    A[0, 0] = np.eye(2, dtype=complex)
    channel = ChannelBatch(h=h, a=a, H=H, A=A)
    schedule = ScheduleAction(M_c=np.array([[True, True]]), M_s=np.array([[True]]))
    return config, channel, schedule, fd_result


def reward_cycle(
    config: SystemConfig,
    *,
    sensing_avg: float = 1.0,
    rate_avg: float = 1.0,
    queue_bits: float = 0.0,
    tau_sw: float = 0.0,
    e_sw: float = 0.0,
    cycle_time: float | None = None,
) -> tuple[CycleResult, np.ndarray, np.ndarray]:
    cycle = CycleResult(
        reward=0.0,
        duration=1,
        tau_sw=tau_sw,
        e_sw=e_sw,
        cycle_time=config.pilot_time + config.data_time
        if cycle_time is None
        else cycle_time,
        rate_avg=np.full(config.num_users, rate_avg, dtype=float),
        sensing_avg=sensing_avg,
        energy_total=0.0,
        fast_metrics=[],
    )
    rate_min = np.full(config.num_users, rate_avg, dtype=float)
    queue_lengths = np.full(config.num_users, queue_bits, dtype=float)
    return cycle, rate_min, queue_lengths


def test_factorization_reconstructs_covariances():
    config, _, _, fd_result = small_fd_case()

    factors = factorize_fd_covariances(fd_result, config)

    for k in range(config.num_users):
        user_factor = factors.W_fd[0, :, factors.column_slices[f"user_{k}"]]
        np.testing.assert_allclose(
            reconstruct_covariance(user_factor), fd_result.C[k, 0], atol=1.0e-8
        )
    sensing_factor = factors.W_fd[0, :, factors.column_slices["sensing"]]
    np.testing.assert_allclose(
        reconstruct_covariance(sensing_factor), fd_result.S[0], atol=1.0e-8
    )


def test_active_rate_is_unchanged_when_switching_delay_changes():
    config, channel, schedule, fd_result = small_fd_case()

    fast = evaluate_fast_metrics(channel, fd_result, schedule, config)
    short = aggregate_cycle_metrics(
        [fast], duration=1, tau_sw=0.0, e_sw=0.0, config=config
    )
    long = aggregate_cycle_metrics(
        [fast], duration=1, tau_sw=1.0, e_sw=0.0, config=config
    )

    np.testing.assert_allclose(
        short.fast_metrics[0].rate_per_user, long.fast_metrics[0].rate_per_user
    )


def test_wall_clock_average_rate_decreases_when_switching_delay_increases():
    config, channel, schedule, fd_result = small_fd_case()
    fast = evaluate_fast_metrics(channel, fd_result, schedule, config)

    short = aggregate_cycle_metrics(
        [fast], duration=1, tau_sw=0.0, e_sw=0.0, config=config
    )
    long = aggregate_cycle_metrics(
        [fast], duration=1, tau_sw=1.0, e_sw=0.0, config=config
    )

    assert np.all(long.rate_avg < short.rate_avg)


def test_top_reward_decreases_with_movement_energy_penalty():
    config = make_config(
        reward_move_energy_weight=0.5,
        reward_move_energy_ref=1.0,
        reward_move_time_weight=0.0,
    )
    low_energy, rate_min, queue_lengths = reward_cycle(config, e_sw=0.1)
    high_energy, _, _ = reward_cycle(config, e_sw=0.4)

    low_reward, low_breakdown = compute_top_reward(
        low_energy, rate_min=rate_min, queue_lengths=queue_lengths, config=config
    )
    high_reward, high_breakdown = compute_top_reward(
        high_energy, rate_min=rate_min, queue_lengths=queue_lengths, config=config
    )

    assert high_reward < low_reward
    assert high_breakdown["movement_energy_penalty"] > low_breakdown[
        "movement_energy_penalty"
    ]


def test_top_reward_decreases_with_explicit_movement_time_penalty():
    config = make_config(reward_move_time_weight=0.5, reward_move_energy_weight=0.0)
    short_switch, rate_min, queue_lengths = reward_cycle(
        config, tau_sw=0.1, cycle_time=2.0
    )
    long_switch, _, _ = reward_cycle(config, tau_sw=0.5, cycle_time=2.0)

    short_reward, short_breakdown = compute_top_reward(
        short_switch, rate_min=rate_min, queue_lengths=queue_lengths, config=config
    )
    long_reward, long_breakdown = compute_top_reward(
        long_switch, rate_min=rate_min, queue_lengths=queue_lengths, config=config
    )

    assert long_reward < short_reward
    assert long_breakdown["movement_time_penalty"] > short_breakdown[
        "movement_time_penalty"
    ]


def test_top_reward_has_no_explicit_time_penalty_when_weight_is_zero():
    config = make_config(reward_move_time_weight=0.0, reward_move_energy_weight=0.0)
    short_switch, rate_min, queue_lengths = reward_cycle(
        config, tau_sw=0.1, cycle_time=2.0
    )
    long_switch, _, _ = reward_cycle(config, tau_sw=0.5, cycle_time=2.0)

    short_reward, short_breakdown = compute_top_reward(
        short_switch, rate_min=rate_min, queue_lengths=queue_lengths, config=config
    )
    long_reward, long_breakdown = compute_top_reward(
        long_switch, rate_min=rate_min, queue_lengths=queue_lengths, config=config
    )

    assert long_reward == short_reward
    assert short_breakdown["movement_time_penalty"] == 0.0
    assert long_breakdown["movement_time_penalty"] == 0.0


def test_fast_reward_increases_with_sensing_score():
    config, channel, schedule, fd_result = small_fd_case()
    fast = evaluate_fast_metrics(channel, fd_result, schedule, config)
    low = dataclasses.replace(fast, sensing_score=0.5)
    high = dataclasses.replace(fast, sensing_score=2.0)
    rate_min = np.zeros(config.num_users)
    queues = np.zeros(config.num_users)

    low_reward, _ = compute_fast_reward(
        low,
        rate_min=rate_min,
        queue_lengths=queues,
        fd_result=fd_result,
        schedule=schedule,
        config=config,
    )
    high_reward, _ = compute_fast_reward(
        high,
        rate_min=rate_min,
        queue_lengths=queues,
        fd_result=fd_result,
        schedule=schedule,
        config=config,
    )

    assert high_reward > low_reward


def test_fast_reward_decreases_with_rate_violation_and_slack():
    config, channel, schedule, fd_result = small_fd_case()
    fast = evaluate_fast_metrics(channel, fd_result, schedule, config)
    high_rate = dataclasses.replace(fast, rate_per_user=np.full(config.num_users, 2.0))
    low_rate = dataclasses.replace(fast, rate_per_user=np.zeros(config.num_users))
    rate_min = np.ones(config.num_users)
    queues = np.zeros(config.num_users)

    high_reward, _ = compute_fast_reward(
        high_rate,
        rate_min=rate_min,
        queue_lengths=queues,
        fd_result=fd_result,
        schedule=schedule,
        config=config,
    )
    low_reward, _ = compute_fast_reward(
        low_rate,
        rate_min=rate_min,
        queue_lengths=queues,
        fd_result=fd_result,
        schedule=schedule,
        config=config,
    )
    slacky_fd = dataclasses.replace(fd_result, xi=np.ones_like(fd_result.xi))
    slack_reward, breakdown = compute_fast_reward(
        high_rate,
        rate_min=rate_min,
        queue_lengths=queues,
        fd_result=slacky_fd,
        schedule=schedule,
        config=config,
    )

    assert low_reward < high_reward
    assert slack_reward < high_reward
    assert breakdown["fast_slack_penalty"] > 0.0


def test_fast_reward_is_independent_of_movement_variables():
    config, channel, schedule, fd_result = small_fd_case()
    fast = evaluate_fast_metrics(channel, fd_result, schedule, config)
    rate_min = np.zeros(config.num_users)
    queues = np.zeros(config.num_users)
    reward, breakdown = compute_fast_reward(
        fast,
        rate_min=rate_min,
        queue_lengths=queues,
        fd_result=fd_result,
        schedule=schedule,
        config=config,
    )

    assert np.isfinite(reward)
    assert "movement_cost" not in breakdown
    assert "tau_sw" not in breakdown
    assert "e_sw" not in breakdown


def test_sensing_score_includes_communication_covariance():
    config, channel, schedule, fd_result = small_fd_case()
    fd_result.S[:] = 0.0

    fast = evaluate_fast_metrics(channel, fd_result, schedule, config)

    total_covariance = fd_result.C[0, 0] + fd_result.C[1, 0]
    expected = np.real(np.vdot(channel.a[0, 0], total_covariance @ channel.a[0, 0]))
    assert fast.sensing_score == expected


def test_column_slices_reconstruct_communication_and_sensing_separately():
    config, _, _, fd_result = small_fd_case()

    factors = factorize_fd_covariances(fd_result, config)
    user_0 = factors.W_fd[0, :, factors.column_slices["user_0"]]
    user_1 = factors.W_fd[0, :, factors.column_slices["user_1"]]
    sensing = factors.W_fd[0, :, factors.column_slices["sensing"]]

    np.testing.assert_allclose(reconstruct_covariance(user_0), fd_result.C[0, 0])
    np.testing.assert_allclose(reconstruct_covariance(user_1), fd_result.C[1, 0])
    np.testing.assert_allclose(reconstruct_covariance(sensing), fd_result.S[0])
