import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.metrics import evaluate_fast_metrics
from core.types import ChannelBatch, ScheduleAction, SystemConfig
from solvers.fd_large_array import solve_fd_large_array


def make_config(**overrides):
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 2,
            "num_users": 3,
            "num_objects": 2,
            "num_fa": 8,
            "num_candidate_ports": 8,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 8,
            "num_rf_chains": 4,
            "rb_frequencies": [28.0e9, 28.001e9],
            "g_max": 2,
            "u_max": 1,
            "p_max": 5.0,
            "movement_speed": 0.08,
            "movement_power": 0.01,
            "noise_power_comm": 1.0e-3,
            "noise_power_sensing": 1.0e-3,
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def random_channel(config):
    rng = np.random.default_rng(7)
    h = rng.normal(size=(config.num_users, config.num_rb, config.num_active_ports))
    h = h + 1j * rng.normal(size=h.shape)
    a = rng.normal(size=(config.num_objects, config.num_rb, config.num_active_ports))
    a = a + 1j * rng.normal(size=a.shape)
    H = np.zeros(
        (
            config.num_users,
            config.num_rb,
            config.num_active_ports,
            config.num_active_ports,
        ),
        dtype=complex,
    )
    A = np.zeros(
        (
            config.num_objects,
            config.num_rb,
            config.num_active_ports,
            config.num_active_ports,
        ),
        dtype=complex,
    )
    for k in range(config.num_users):
        for b in range(config.num_rb):
            H[k, b] = np.outer(h[k, b], h[k, b].conjugate())
    for u in range(config.num_objects):
        for b in range(config.num_rb):
            A[u, b] = np.outer(a[u, b], a[u, b].conjugate())
    return ChannelBatch(h=h, a=a, H=H, A=A)


def test_large_array_solver_returns_psd_covariances_and_metrics():
    config = make_config()
    channel = random_channel(config)
    schedule = ScheduleAction(
        M_c=np.array([[True, True, False], [False, True, True]]),
        M_s=np.array([[True, False], [False, True]]),
    )

    result = solve_fd_large_array(channel, schedule, config, gamma_min=0.01)
    metrics = evaluate_fast_metrics(channel, result, schedule, config)

    assert result.status == "large_array_power_optimized"
    assert result.C.shape == (
        config.num_users,
        config.num_rb,
        config.num_active_ports,
        config.num_active_ports,
    )
    assert result.S.shape == (
        config.num_rb,
        config.num_active_ports,
        config.num_active_ports,
    )
    total_power = float(
        np.real(
            np.sum([np.trace(result.S[b]) for b in range(config.num_rb)])
            + np.sum(
                [
                    np.trace(result.C[k, b])
                    for k in range(config.num_users)
                    for b in range(config.num_rb)
                ]
            )
        )
    )
    assert total_power <= config.p_max + 1.0e-9
    assert np.isfinite(metrics.sensing_score)
    assert np.all(np.isfinite(metrics.rate_per_user))
    for matrix in list(result.S) + list(
        result.C.reshape(-1, config.num_active_ports, config.num_active_ports)
    ):
        np.testing.assert_allclose(matrix, matrix.conjugate().T, atol=1.0e-10)
        assert np.min(np.linalg.eigvalsh(matrix)) >= -1.0e-10


def test_large_array_solver_optimizes_power_instead_of_fixed_split():
    config = make_config(
        num_rb=1,
        num_users=1,
        num_objects=1,
        num_fa=2,
        num_active_ports=2,
        num_rf_chains=2,
        p_max=4.0,
        rb_frequencies=[28.0e9],
        g_max=1,
        u_max=1,
    )
    h = np.array([[[1.0 + 0.0j, 0.0 + 0.0j]]])
    a = np.array([[[0.0 + 0.0j, 10.0 + 0.0j]]])
    channel = ChannelBatch(
        h=h,
        a=a,
        H=np.array([[np.outer(h[0, 0], h[0, 0].conjugate())]]),
        A=np.array([[np.outer(a[0, 0], a[0, 0].conjugate())]]),
    )
    schedule = ScheduleAction(
        M_c=np.array([[True]]),
        M_s=np.array([[True]]),
    )

    result = solve_fd_large_array(channel, schedule, config, gamma_min=0.0)

    comm_power = float(np.real(np.trace(result.C[0, 0])))
    sensing_power = float(np.real(np.trace(result.S[0])))
    assert comm_power <= 1.0e-8
    assert sensing_power == pytest.approx(config.p_max)
