import dataclasses
import inspect

import numpy as np

import solvers.fd_sdp as fd_sdp
from core.config import load_config
from core.types import ChannelBatch, ScheduleAction, SystemConfig
from solvers.fd_sdp import (
    communication_sinr_terms,
    sensing_illumination_value,
    solve_fd_sdp,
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


def small_problem():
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
        p_max=4.0,
    )
    h = np.array([[[1.0 + 0.0j, 0.2 + 0.0j]], [[0.2 + 0.0j, 1.0 + 0.0j]]])
    a = np.array([[[1.0 + 0.0j, 1.0 + 0.0j]]]) / np.sqrt(2.0)
    H = np.zeros((config.num_users, config.num_rb, 2, 2), dtype=complex)
    A = np.zeros((config.num_objects, config.num_rb, 2, 2), dtype=complex)
    for k in range(config.num_users):
        H[k, 0] = np.outer(h[k, 0], np.conjugate(h[k, 0]))
    A[0, 0] = np.outer(a[0, 0], np.conjugate(a[0, 0]))
    channel = ChannelBatch(h=h, a=a, H=H, A=A)
    schedule = ScheduleAction(
        M_c=np.array([[True, True]]),
        M_s=np.array([[True]]),
    )
    return config, channel, schedule


def test_small_problem_solves():
    config, channel, schedule = small_problem()

    result = solve_fd_sdp(
        channel,
        schedule,
        config,
        gamma_min=0.05,
        solver_kwargs={"eps": 1.0e-4, "max_iters": 5_000},
    )

    assert result.status in {"optimal", "optimal_inaccurate"}
    assert np.isfinite(result.objective_value)


def test_solution_matrices_are_hermitian_and_psd():
    config, channel, schedule = small_problem()

    result = solve_fd_sdp(
        channel,
        schedule,
        config,
        gamma_min=0.05,
        solver_kwargs={"eps": 1.0e-4, "max_iters": 5_000},
    )

    matrices = list(result.S)
    matrices.extend(result.C.reshape(-1, config.num_active_ports, config.num_active_ports))
    for matrix in matrices:
        np.testing.assert_allclose(matrix, matrix.conjugate().T, atol=1.0e-6)
        eigvals = np.linalg.eigvalsh(matrix)
        assert np.min(eigvals) >= -1.0e-4


def test_power_constraint_is_satisfied():
    config, channel, schedule = small_problem()

    result = solve_fd_sdp(
        channel,
        schedule,
        config,
        gamma_min=0.05,
        solver_kwargs={"eps": 1.0e-4, "max_iters": 5_000},
    )

    total_power = np.real(
        sum(np.trace(result.S[b]) for b in range(config.num_rb))
        + sum(
            np.trace(result.C[k, b])
            for k in range(config.num_users)
            for b in range(config.num_rb)
        )
    )
    assert total_power <= config.p_max + 1.0e-3


def test_sinr_denominator_includes_inter_user_and_sensing_interference():
    H = np.eye(2, dtype=complex)
    C_all = np.array(
        [
            np.diag([1.0, 0.0]),
            np.diag([2.0, 0.0]),
        ],
        dtype=complex,
    )
    S = np.diag([3.0, 0.0]).astype(complex)

    terms = communication_sinr_terms(H, C_all, S, noise_power=0.5, user_index=0)

    assert terms["desired"] == 1.0
    assert terms["inter_user"] == 2.0
    assert terms["sensing"] == 3.0
    assert terms["denominator"] == 5.5


def test_sensing_objective_uses_total_covariance():
    A = np.eye(2, dtype=complex)
    C_all = np.array(
        [
            np.diag([1.0, 0.0]),
            np.diag([0.0, 2.0]),
        ],
        dtype=complex,
    )
    S = np.diag([3.0, 4.0]).astype(complex)

    value = sensing_illumination_value(A, C_all, S)

    assert value == 10.0


def test_solver_source_has_real_wrapped_traces_and_no_protocol_terms():
    source = inspect.getsource(fd_sdp)

    assert "cp.real(cp.trace" in source
    for forbidden in ("tau_sw", "E_sw", "eta_wall", "eta_eff", "cycle_time"):
        assert forbidden not in source
    for forbidden in ("mu_P", "transmit_power_penalty", "reward_move"):
        assert forbidden not in source
