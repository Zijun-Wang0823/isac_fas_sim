import dataclasses

import numpy as np

from core.config import load_config
from core.metrics import aggregate_cycle_metrics, evaluate_fast_metrics
from core.types import ChannelBatch, FDResult, ScheduleAction, SystemConfig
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


def test_sensing_score_includes_communication_covariance():
    config, channel, schedule, fd_result = small_fd_case()
    fd_result.S[:] = 0.0

    fast = evaluate_fast_metrics(channel, fd_result, schedule, config)

    expected = np.real(np.trace(fd_result.C[0, 0] + fd_result.C[1, 0]))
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
