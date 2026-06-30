import dataclasses

import numpy as np

from core.config import load_config
from core.metrics import evaluate_fast_metrics
from core.types import ChannelBatch, FDResult, ScheduleAction, SystemConfig, TopAction
from envs.protocol_env import ProtocolEnv
from solvers.covariance_factor import factorize_fd_covariances
from solvers.hbf_als import approximate_hbf, hbf_to_fd_result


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
            "duration_max": 2,
            "g_max": 2,
            "u_max": 1,
            "p_max": 10.0,
            "movement_speed": 0.08,
            "movement_power": 0.01,
            "noise_power_comm": 1.0e-3,
            "noise_power_sensing": 1.0e-3,
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def fd_case(config):
    C = np.zeros((2, 1, 2, 2), dtype=complex)
    C[0, 0] = np.array([[1.0, 0.2], [0.2, 0.5]], dtype=complex)
    C[1, 0] = np.array([[0.4, 0.0], [0.0, 0.1]], dtype=complex)
    S = np.zeros((1, 2, 2), dtype=complex)
    S[0] = np.array([[0.3, 0.1], [0.1, 0.2]], dtype=complex)
    return FDResult(C=C, S=S, xi=np.zeros((2, 1)), objective_value=0.0, status="ok")


def channel_and_schedule(config):
    h = np.array([[[1.0 + 0j, 0.0 + 0j]], [[0.0 + 0j, 1.0 + 0j]]])
    a = np.array([[[1.0 + 0j, 1.0 + 0j]]]) / np.sqrt(2.0)
    H = np.zeros((2, 1, 2, 2), dtype=complex)
    A = np.zeros((1, 1, 2, 2), dtype=complex)
    for k in range(2):
        H[k, 0] = np.outer(h[k, 0], np.conjugate(h[k, 0]))
    A[0, 0] = np.eye(2, dtype=complex)
    channel = ChannelBatch(h=h, a=a, H=H, A=A)
    schedule = ScheduleAction(M_c=np.array([[True, True]]), M_s=np.array([[True]]))
    return channel, schedule


def test_hbf_output_shapes_match_fd_factors():
    config = make_config()
    factors = factorize_fd_covariances(fd_case(config), config)

    hbf = approximate_hbf(factors, config)

    assert hbf.F_RF.shape == (config.num_active_ports, config.num_rf_chains)
    assert hbf.F_BB.shape == (
        config.num_rb,
        config.num_rf_chains,
        factors.W_fd.shape[2],
    )
    assert hbf.W_hbf.shape == factors.W_fd.shape
    assert hbf.column_slices == factors.column_slices


def test_hbf_power_constraint_is_satisfied():
    config = make_config(p_max=0.5)
    factors = factorize_fd_covariances(fd_case(config), config)

    hbf = approximate_hbf(factors, config)

    power = sum(np.linalg.norm(hbf.W_hbf[b], "fro") ** 2 for b in range(config.num_rb))
    assert power <= config.p_max + 1.0e-9


def test_hbf_approximation_error_is_finite():
    config = make_config()
    factors = factorize_fd_covariances(fd_case(config), config)

    hbf = approximate_hbf(factors, config)

    assert np.isfinite(hbf.approximation_error)
    assert hbf.approximation_error >= 0.0


def test_metrics_work_with_hbf_factors():
    config = make_config()
    factors = factorize_fd_covariances(fd_case(config), config)
    hbf = approximate_hbf(factors, config)
    hbf_fd = hbf_to_fd_result(hbf, config)
    channel, schedule = channel_and_schedule(config)

    metrics = evaluate_fast_metrics(channel, hbf_fd, schedule, config)

    assert np.all(np.isfinite(metrics.rate_per_user))
    assert np.isfinite(metrics.sensing_score)


def test_protocol_environment_runs_with_hbf_enabled():
    config = make_config(p_max=2.0)
    env = ProtocolEnv(config=config, gamma_min=0.01, use_hbf=True)
    action = TopAction(
        port_indices=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=int
        ),
        duration=1,
    )

    result = env.step_top(action)

    assert np.isfinite(result.reward)
    assert env.last_hbf_result is not None
