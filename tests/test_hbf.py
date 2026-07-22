import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.metrics import evaluate_fast_metrics
from core.types import ChannelBatch, FDResult, FDFactorResult, ScheduleAction, SystemConfig, TopAction
from envs.protocol_env import ProtocolEnv
from solvers.covariance_factor import factorize_fd_covariances
from solvers.codeword_gap import (
    compute_predecision_gap,
    phase_invariant_rank_one_gap,
    subspace_gap,
)
from solvers.hbf_als import approximate_hbf, hbf_to_fd_result, per_fa_subarray_analog_matrix
from solvers.hbf_communication_preservation import HBFCommunicationPreservationConfig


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
            "top_duration_choices": None,
            "diagnostic_duration_choices": None,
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


def test_full_array_hbf_uses_per_fa_subarray_connectivity():
    config = load_config("configs/nearfield_wideband_hierarchical.yaml")

    F_RF = per_fa_subarray_analog_matrix(config)

    assert F_RF.shape == (1024, 128)
    for fa in range(config.num_fa):
        block = F_RF[
            fa * config.num_active_ports_per_fa : (fa + 1) * config.num_active_ports_per_fa
        ]
        nonzero_cols = np.flatnonzero(np.any(np.abs(block) > 0.0, axis=0))
        np.testing.assert_array_equal(nonzero_cols, [fa])
        np.testing.assert_allclose(
            np.abs(block[:, fa]),
            np.full(config.num_active_ports_per_fa, 1.0 / np.sqrt(config.num_active_ports_per_fa)),
        )
    assert np.count_nonzero(np.abs(F_RF) > 0.0) == config.num_active_ports


def test_hbf_power_constraint_is_satisfied():
    config = make_config(p_max=0.5)
    factors = factorize_fd_covariances(fd_case(config), config)

    hbf = approximate_hbf(factors, config)

    power = sum(np.linalg.norm(hbf.W_hbf[b], "fro") ** 2 for b in range(config.num_rb))
    assert power <= config.p_max + 1.0e-9
    assert hbf.audit["hbf_power_after_normalization"] <= config.p_max + 1.0e-9
    assert hbf.audit["hbf_power_target"] == pytest.approx(config.p_max)
    assert hbf.audit["hbf_power_match_pass"] is True


def test_hbf_scales_up_to_match_fd_used_power_when_projection_underuses_power():
    config = make_config(
        num_users=1,
        num_objects=1,
        num_fa=1,
        num_active_ports_per_fa=2,
        num_active_ports=2,
        num_rf_chains=1,
        g_max=1,
        p_max=10.0,
    )
    W_fd = np.zeros((config.num_rb, config.num_active_ports, 1), dtype=complex)
    W_fd[0, :, 0] = np.array([1.0, 0.0])
    factors = FDFactorResult(W_fd=W_fd, column_slices={"user_0": slice(0, 1), "sensing": slice(1, 1)})

    hbf = approximate_hbf(factors, config)

    assert hbf.audit["hbf_power_before_normalization"] == pytest.approx(0.5)
    assert hbf.audit["hbf_power_target"] == pytest.approx(1.0)
    assert hbf.audit["hbf_power_after_normalization"] == pytest.approx(1.0)
    assert hbf.audit["hbf_power_match_error"] <= config.hbf_power_match_tolerance


def test_exact_target_factor_reference_matches_fd_factor():
    config = make_config(num_users=1, num_objects=1, g_max=1, p_max=10.0)
    W_fd = np.zeros((config.num_rb, config.num_active_ports, 1), dtype=complex)
    W_fd[0, :, 0] = np.array([1.0 + 1.0j, -0.5j])
    factors = FDFactorResult(W_fd=W_fd, column_slices={"user_0": slice(0, 1), "sensing": slice(1, 1)})

    hbf = approximate_hbf(factors, config, debug_mode="exact_target_factor")

    np.testing.assert_allclose(hbf.W_hbf, W_fd)
    assert hbf.approximation_error < 1.0e-12
    assert hbf.audit["hbf_debug_mode"] == "exact_target_factor"
    assert hbf.audit["hbf_power_match_pass"] is True


def test_zero_fd_target_power_does_not_amplify_hbf_noise():
    config = make_config(p_max=10.0)
    W_fd = np.zeros((config.num_rb, config.num_active_ports, 2), dtype=complex)
    factors = FDFactorResult(W_fd=W_fd, column_slices={"user_0": slice(0, 1), "user_1": slice(1, 2), "sensing": slice(2, 2)})

    hbf = approximate_hbf(factors, config)

    assert hbf.audit["zero_target_power"] is True
    assert hbf.audit["hbf_power_after_normalization"] == pytest.approx(0.0)
    assert hbf.audit["hbf_power_match_pass"] is True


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
    env = ProtocolEnv(
        config=config,
        gamma_min=0.01,
        use_hbf=True,
        hbf_preservation_config=HBFCommunicationPreservationConfig(),
    )
    action = TopAction(
        port_indices=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=int
        ),
        duration=1,
    )

    result = env.step_top(action)

    assert np.isfinite(result.reward)
    assert env.last_hbf_result is not None


def test_rank_one_gap_is_common_phase_invariant_and_orthogonal_gap_is_one():
    w = np.array([1.0 + 0.0j, 1.0j])
    same = np.exp(1j * 0.7) * w
    orthogonal = np.array([1.0 + 0.0j, 1.0j]) * np.array([1.0, -1.0])

    same_gap = phase_invariant_rank_one_gap(w, same)
    orthogonal_gap = phase_invariant_rank_one_gap(w, orthogonal)

    assert same_gap["chordal"] < 1.0e-12
    assert same_gap["phase_aligned_euclidean"] < 1.0e-12
    assert np.isclose(orthogonal_gap["chordal"], 1.0)


def test_subspace_gap_is_permutation_and_unitary_invariant():
    rng = np.random.default_rng(4)
    basis, _ = np.linalg.qr(rng.normal(size=(8, 3)))
    permuted = basis[:, [2, 0, 1]]
    unitary, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotated = basis @ unitary

    assert subspace_gap(basis, permuted) < 1.0e-7
    assert subspace_gap(basis, rotated) < 1.0e-7


def test_predecision_gap_shapes_and_layer1_state_excludes_gap():
    config = make_config(num_users=2, num_objects=1, num_rb=2, rb_frequencies=[28.0e9, 28.1e9])
    channel, _ = channel_and_schedule(config)
    channel.h = np.repeat(channel.h, 2, axis=1)
    channel.a = np.repeat(channel.a, 2, axis=1)
    channel.H = None
    channel.A = None
    env = ProtocolEnv(config=config)

    gap = compute_predecision_gap(channel, config)
    top_state = env.get_top_state()

    assert gap.pre_gap_comm.shape == (config.num_users, config.num_rb, 6)
    assert gap.pre_gap_sense.shape == (config.num_objects, config.num_rb, 6)
    assert not any("gap" in key.lower() or "codeword" in key.lower() for key in top_state)
