import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.rate_decomposition import compute_five_stage_rate_decomposition
from core.types import ChannelBatch, FDResult, HBFResult, ScheduleAction, SystemConfig
from solvers.codeword_gap import (
    REOPTIMIZED_REALIZED_GAP_SCHEMA_NAME,
    covariance_semantic_gap,
    realized_hbf_gap_and_metrics,
)
from solvers.covariance_factor import factorize_fd_covariances_compact


def _case():
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 2,
            "rb_frequencies": [28.0e9, 28.1e9],
            "num_users": 2,
            "num_objects": 1,
            "num_fa": 2,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "g_max": 1,
            "u_max": 1,
            "p_max": 1.0,
            "reference_power": 1.0,
            "noise_power_comm": [0.1, 0.2],
            "noise_power_sensing": 0.1,
            "scientific_rate_min": [1.0, 1.0],
        }
    )
    config = SystemConfig.from_dict(raw)
    h = np.array(
        [
            [[1.0, 0.0], [0.4, 0.1]],
            [[0.1, 0.2], [0.0, 2.0]],
        ],
        dtype=complex,
    )
    a = np.array([[[1.0, 1.0], [1.0, -1.0]]], dtype=complex) / np.sqrt(2.0)
    H = np.einsum("kbi,kbj->kbij", h, h.conjugate())
    A = np.einsum("ubi,ubj->ubij", a, a.conjugate())
    channel = ChannelBatch(h=h, a=a, H=H, A=A)
    schedule = ScheduleAction(
        M_c=np.array([[True, False], [False, True]]),
        M_s=np.ones((2, 1), dtype=bool),
    )
    C = np.zeros((2, 2, 2, 2), dtype=complex)
    C[0, 0] = np.diag([0.30, 0.0])
    C[1, 1] = np.diag([0.0, 0.40])
    S = np.zeros((2, 2, 2), dtype=complex)
    S[0] = 0.10 * np.ones((2, 2), dtype=complex) / 2.0
    S[1] = 0.20 * np.array([[1.0, -1.0], [-1.0, 1.0]]) / 2.0
    fd_result = FDResult(
        C=C,
        S=S,
        xi=np.array([[0.03, 0.0], [0.0, 0.04]]),
        objective_value=1.0,
        status="optimal",
    )
    compact = factorize_fd_covariances_compact(fd_result, config)
    width = compact.W_fd.shape[2]
    analog = np.eye(2, dtype=complex)
    hbf = HBFResult(
        F_RF=analog,
        F_RF_by_rb=np.repeat(analog[None, :, :], 2, axis=0),
        F_BB=compact.W_fd.copy(),
        W_hbf=compact.W_fd.copy(),
        column_slices=dict(compact.column_slices),
        approximation_error=0.0,
        audit={
            "hbf_power_match_pass": True,
            "hbf_hardware_feasibility_pass": True,
            "hbf_factorization_residual": 0.0,
            "hbf_power_match_error": 0.0,
            "hbf_power_target": 1.0,
            "hbf_algorithm_mode": "legacy_unweighted",
            "hbf_objective_mode": "legacy_unweighted_frobenius",
            "hbf_digital_repair_mode": "none",
        },
        status="ok",
    )
    assert hbf.F_BB.shape == (2, 2, width)
    realized = realized_hbf_gap_and_metrics(
        channel, fd_result, schedule, config, hbf_result=hbf
    )
    return config, channel, schedule, fd_result, compact, hbf, realized


def test_five_stage_decomposition_reconstructs_fd_compact_and_hbf_rates():
    config, channel, schedule, fd_result, compact, hbf, realized = _case()

    result = compute_five_stage_rate_decomposition(
        channel,
        schedule,
        fd_result,
        config,
        compact_factor=compact,
        hbf_result=hbf,
        final_hbf_metric=realized.hbf_metric,
        gamma_min=0.5,
        qos_target_bps=np.full(2, 1.0e12),
    )

    expected_desired = np.real(
        channel.h[0, 0].conjugate() @ fd_result.C[0, 0] @ channel.h[0, 0]
    )
    expected_sensing = np.real(
        channel.h[0, 0].conjugate() @ fd_result.S[0] @ channel.h[0, 0]
    )
    assert result.fd_desired_power_w[0, 0] == pytest.approx(expected_desired)
    assert result.fd_sensing_interference_w[0, 0] == pytest.approx(expected_sensing)
    assert result.fd_comm_interference_w[0, 0] == pytest.approx(0.0)
    assert result.fd_slack[0, 0] == pytest.approx(0.03)
    assert result.fd_sinr_margin[0, 0] == pytest.approx(
        result.fd_sinr_actual[0, 0] - 0.5
    )
    np.testing.assert_allclose(
        result.fd_total_power_per_rb_w,
        np.array([0.40, 0.60]),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        result.compact_fd_rate_actual_bps,
        result.fd_rate_actual_bps,
        equal_nan=True,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        result.hbf_rate_actual_bps,
        result.compact_fd_rate_actual_bps,
        equal_nan=True,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        result.user_rates_bps["hbf"],
        realized.hbf_metric.rate_per_user,
        rtol=1.0e-12,
        atol=1.0e-6,
    )
    assert np.all(result.retained_factor_rank[[0, 1], [0, 1]] == 1)
    assert np.all((result.retained_power_fraction >= 0.0))
    assert np.all((result.retained_power_fraction <= 1.0))
    assert np.nanmin(result.beam_cosine_similarity) == pytest.approx(1.0)
    assert np.all(np.isfinite(result.hbf_factorization_relative_error))
    assert result.global_power_w["fd_covariance"] == pytest.approx(1.0)
    assert result.global_power_w["hbf"] == pytest.approx(1.0)
    assert result.hbf_engineering["engineering_valid"] is True
    assert (
        result.hbf_communication_validity[
            "hbf_qos_target_satisfied_user_fraction"
        ]
        == 0.0
    )
    assert all(result.unit_audit.values())


def test_equal_share_proxy_uses_total_power_over_active_rb_count_once():
    config, channel, schedule, fd_result, compact, hbf, realized = _case()
    result = compute_five_stage_rate_decomposition(
        channel,
        schedule,
        fd_result,
        config,
        compact_factor=compact,
        hbf_result=hbf,
        final_hbf_metric=realized.hbf_metric,
    )

    expected = config.rb_bandwidth * np.log2(
        1.0
        + (config.p_max / 2.0)
        * result.channel_norm_sq
        / result.noise_power_w
    )
    np.testing.assert_allclose(result.proxy_equal_share_rate_bps, expected)
    np.testing.assert_allclose(
        result.user_rates_bps["equal_share_proxy"],
        np.sum(expected * schedule.M_c, axis=0),
    )


def test_hbf_stream_index_mismatch_fails_loudly():
    config, channel, schedule, fd_result, compact, hbf, _ = _case()
    hbf.column_slices = {
        "user_0": compact.column_slices["user_1"],
        "user_1": compact.column_slices["user_0"],
        "sensing": compact.column_slices["sensing"],
    }

    with pytest.raises(AssertionError, match="stream slice mismatch"):
        compute_five_stage_rate_decomposition(
            channel,
            schedule,
            fd_result,
            config,
            compact_factor=compact,
            hbf_result=hbf,
        )


def test_reoptimized_hbf_uses_independent_wider_slices():
    config, channel, schedule, fd_result, compact, _, _ = _case()
    slices = {
        "user_0": slice(0, 1),
        "user_1": slice(1, 2),
        "sensing": slice(2, 4),
    }
    W = np.zeros((2, 2, 4), dtype=complex)
    W[:, :, 0] = compact.W_fd[:, :, compact.column_slices["user_0"].start]
    W[:, :, 1] = compact.W_fd[:, :, compact.column_slices["user_1"].start]
    W[:, :, 2] = compact.W_fd[:, :, compact.column_slices["sensing"].start]
    analog = np.eye(2, dtype=complex)
    hbf = HBFResult(
        F_RF=analog,
        F_RF_by_rb=np.repeat(analog[None], 2, axis=0),
        F_BB=W.copy(),
        W_hbf=W,
        column_slices=slices,
        approximation_error=0.0,
        audit={
            "hbf_power_budget_pass": True,
            "hbf_hardware_feasibility_pass": True,
            "hbf_factorization_residual": 0.0,
            "hbf_power_match_error": 0.0,
            "hbf_power_target": 1.0,
            "hbf_algorithm_mode": "fixed_analog_full_covariance_sensing_first",
            "hbf_objective_mode": "channel_aware",
            "hbf_digital_repair_mode": (
                "fixed_analog_full_covariance_sensing_first"
            ),
        },
        status="ok",
    )
    realized = realized_hbf_gap_and_metrics(
        channel, fd_result, schedule, config, hbf_result=hbf
    )
    decomposition = compute_five_stage_rate_decomposition(
        channel,
        schedule,
        fd_result,
        config,
        compact_factor=compact,
        hbf_result=hbf,
        final_hbf_metric=realized.hbf_metric,
    )
    np.testing.assert_allclose(
        decomposition.user_rates_bps["hbf"],
        decomposition.user_rates_bps["compact_fd"],
    )
    assert hbf.W_hbf.shape[2] != compact.W_fd.shape[2]
    assert realized.realized_gap_schema_name == REOPTIMIZED_REALIZED_GAP_SCHEMA_NAME


def test_covariance_gap_is_invariant_to_rotation_permutation_and_zero_padding():
    fd = np.array([[1.0, 0.0], [0.0, 0.5]], dtype=complex)
    candidate = np.array([[0.8, 0.0], [0.0, 0.4]], dtype=complex)
    unitary = np.array([[1.0, 1.0], [-1.0, 1.0]], dtype=complex) / np.sqrt(2.0)
    variants = (
        candidate,
        candidate[:, ::-1],
        candidate @ unitary,
        np.pad(candidate, ((0, 0), (0, 2))),
    )
    values = [
        covariance_semantic_gap(
            fd,
            variant,
            np.array([1.0, 0.3], dtype=complex),
            validity_loss=0.2,
            eps=1.0e-12,
        )
        for variant in variants
    ]
    for key in (
        "covariance_gap",
        "normalized_one_sided_desired_gain_loss",
        "normalized_validity_loss",
        "hbf_realized_gain",
    ):
        np.testing.assert_allclose([row[key] for row in values], values[0][key])


def test_reoptimized_hbf_overlapping_or_missing_slices_fail_loudly():
    config, channel, schedule, fd_result, compact, hbf, _ = _case()
    hbf.audit["hbf_algorithm_mode"] = "fixed_analog_full_covariance_sensing_first"
    hbf.audit["hbf_digital_repair_mode"] = (
        "fixed_analog_full_covariance_sensing_first"
    )
    hbf.column_slices = {
        "user_0": slice(0, 1),
        "user_1": slice(0, 2),
        "sensing": slice(2, 3),
    }
    with pytest.raises(AssertionError, match="slice mismatch"):
        compute_five_stage_rate_decomposition(
            channel,
            schedule,
            fd_result,
            config,
            compact_factor=compact,
            hbf_result=hbf,
        )
