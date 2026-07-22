import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.types import FDFactorResult, ScheduleAction, SystemConfig
from solvers.hbf_communication_preservation import (
    CHANNEL_AWARE_HBF_OBJECTIVE,
    FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
    HBFCommunicationPreservationConfig,
    STREAM_NORMALIZED_HBF_OBJECTIVE,
    build_hbf_stream_table,
    default_qos_aware_hbf_config,
    digital_preservation_least_squares,
    evaluate_hbf_stream_performance,
    evaluate_preservation_objective,
    fixed_analog_digital_qos_repair,
    stream_column_weights,
    validate_hbf_stream_table,
)
from solvers.hbf_grouped_ttd import digital_least_squares


def small_config(**overrides) -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 1,
            "num_users": 1,
            "num_objects": 1,
            "num_fa": 2,
            "num_candidate_ports": 4,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "rb_frequencies": [28.0e9],
            "g_max": 1,
            "u_max": 1,
            "noise_power_comm": 1.0e-3,
            "noise_power_sensing": 1.0e-3,
            "scientific_gamma_min": 0.1,
            "scientific_rate_min": 1.0e6,
            "traffic_arrival_lambda": [0.0],
            "initial_queue_bits": [0.0],
            "hbf_architecture": "optimized_ps",
            "hbf_fas_per_cluster": 1,
            "hbf_rf_chains_per_cluster": 1,
            "hbf_num_rf_chains": 2,
            "hbf_elements_per_ttd": 2,
            "hbf_ttd_enabled": False,
            "p_max": 1.0,
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def factors(comm: np.ndarray, sensing: np.ndarray) -> FDFactorResult:
    communication = np.asarray(comm, dtype=complex).reshape(1, 2, 1)
    sensing_factor = np.asarray(sensing, dtype=complex).reshape(1, 2, 1)
    W = np.concatenate((communication, sensing_factor), axis=2)
    return FDFactorResult(
        W_fd=W,
        column_slices={"user_0": slice(0, 1), "sensing": slice(1, 2)},
        stream_map=[
            {
                "rb": 0,
                "stream_type": "communication",
                "user_or_object_id": 0,
                "source_covariance": "C[0,0]",
                "retained_rank": 1,
                "column_start": 0,
                "column_end": 1,
                "target_power": float(np.linalg.norm(communication) ** 2),
            },
            {
                "rb": 0,
                "stream_type": "sensing",
                "user_or_object_id": -1,
                "source_covariance": "S[0]",
                "retained_rank": 1,
                "column_start": 1,
                "column_end": 2,
                "target_power": float(np.linalg.norm(sensing_factor) ** 2),
            },
        ],
    )


def active_schedule() -> ScheduleAction:
    return ScheduleAction(
        M_c=np.ones((1, 1), dtype=bool),
        M_s=np.ones((1, 1), dtype=bool),
    )


def test_stream_table_is_explicit_and_maps_global_user_and_sensing_object():
    config = small_config()
    fd = factors([1.0, 0.0], [0.0, 1.0])
    preservation = HBFCommunicationPreservationConfig(
        objective_mode=STREAM_NORMALIZED_HBF_OBJECTIVE
    )
    table = build_hbf_stream_table(fd, active_schedule(), config, preservation)

    assert table[0]["stream_index"] == 0
    assert table[0]["stream_type"] == "communication"
    assert table[0]["global_user_index"] == 0
    assert table[0]["compact_factor_column_range"] == [0, 1]
    assert table[0]["scheduled"] is True
    assert table[0]["qos_target_bps"] == pytest.approx(1.0e6)
    assert table[1]["stream_type"] == "sensing"
    assert table[1]["sensing_object_index"] == 0
    np.testing.assert_array_equal(
        stream_column_weights(table, fd.W_fd.shape).shape, (1, 2)
    )


def test_stream_order_mismatch_fails_loudly():
    config = small_config()
    fd = factors([1.0, 0.0], [0.0, 1.0])
    preservation = HBFCommunicationPreservationConfig(
        objective_mode=STREAM_NORMALIZED_HBF_OBJECTIVE
    )
    table = build_hbf_stream_table(fd, active_schedule(), config, preservation)
    table[0]["compact_factor_column_range"] = [1, 2]
    with pytest.raises(ValueError, match="column mapping"):
        validate_hbf_stream_table(table, fd, config)


def test_stream_normalized_error_is_scale_invariant_and_low_power_is_weighted():
    config = small_config()
    preservation = HBFCommunicationPreservationConfig(
        objective_mode=STREAM_NORMALIZED_HBF_OBJECTIVE,
        epsilon_stream=1.0e-30,
        stream_weight_max=1.0e30,
    )
    fd = factors([1.0e-4, 0.0], [0.0, 1.0])
    table = build_hbf_stream_table(fd, active_schedule(), config, preservation)
    reconstructed = 0.5 * fd.W_fd
    objective, rows = evaluate_preservation_objective(
        fd.W_fd, reconstructed, table, preservation
    )

    scaled = factors([3.0e-4, 0.0], [0.0, 3.0])
    scaled_table = build_hbf_stream_table(
        scaled, active_schedule(), config, preservation
    )
    scaled_objective, _ = evaluate_preservation_objective(
        scaled.W_fd, 0.5 * scaled.W_fd, scaled_table, preservation
    )
    assert objective == pytest.approx(scaled_objective, rel=1.0e-10)
    assert rows[0]["stream_weight"] > 0.0
    assert rows[0]["relative_stream_error"] == pytest.approx(0.25)


def test_stream_weight_clipping_and_sensing_weight_are_explicit():
    config = small_config()
    preservation = HBFCommunicationPreservationConfig(
        objective_mode=STREAM_NORMALIZED_HBF_OBJECTIVE,
        alpha_sensing=0.25,
        stream_weight_min=0.5,
        stream_weight_max=10.0,
    )
    table = build_hbf_stream_table(
        factors([1.0e-12, 0.0], [0.0, 100.0]),
        active_schedule(),
        config,
        preservation,
    )
    assert table[0]["stream_weight"] == pytest.approx(10.0)
    assert table[1]["stream_weight"] == pytest.approx(0.5)
    assert preservation.lambda_interference == 0.0


def test_channel_space_error_tracks_desired_gain_not_nullspace_error():
    config = small_config()
    preservation = HBFCommunicationPreservationConfig(
        objective_mode=CHANNEL_AWARE_HBF_OBJECTIVE,
        lambda_channel=2.0,
    )
    fd = factors([1.0, 0.0], [0.0, 1.0])
    table = build_hbf_stream_table(fd, active_schedule(), config, preservation)
    channels = np.asarray([[[1.0, 0.0]]], dtype=complex)
    same_gain = fd.W_fd.copy()
    same_gain[0, 1, 0] = 4.0
    _, same_rows = evaluate_preservation_objective(
        fd.W_fd,
        same_gain,
        table,
        preservation,
        communication_channels=channels,
    )
    destroyed = same_gain.copy()
    destroyed[0, 0, 0] = 0.0
    _, destroyed_rows = evaluate_preservation_objective(
        fd.W_fd,
        destroyed,
        table,
        preservation,
        communication_channels=channels,
    )
    assert same_rows[0]["normalized_channel_error"] == pytest.approx(0.0)
    assert destroyed_rows[0]["normalized_channel_error"] > 0.99


def test_legacy_digital_least_squares_value_is_unchanged():
    rng = np.random.default_rng(7)
    analog = rng.normal(size=(2, 5, 3)) + 1j * rng.normal(size=(2, 5, 3))
    target = rng.normal(size=(2, 5, 4)) + 1j * rng.normal(size=(2, 5, 4))
    digital, reconstruction, objective = digital_least_squares(analog, target)

    expected_digital = np.stack(
        [np.linalg.lstsq(analog[b], target[b], rcond=1.0e-10)[0] for b in range(2)]
    )
    expected = np.einsum("bnr,brs->bns", analog, expected_digital)
    np.testing.assert_allclose(digital, expected_digital)
    np.testing.assert_allclose(reconstruction, expected)
    assert objective == pytest.approx(float(np.linalg.norm(target - expected) ** 2))


def test_legacy_objective_with_explicit_stream_table_remains_unweighted():
    config = small_config()
    fd = factors([1.0e-3, 0.0], [0.0, 2.0])
    preservation = HBFCommunicationPreservationConfig()
    table = build_hbf_stream_table(fd, active_schedule(), config, preservation)

    objective, rows = evaluate_preservation_objective(
        fd.W_fd, np.zeros_like(fd.W_fd), table, preservation
    )

    assert objective == pytest.approx(float(np.linalg.norm(fd.W_fd) ** 2))
    assert len(rows) == 2


def test_stream_performance_reconstructs_final_sinr_rate_and_sensing_utility():
    config = small_config()
    fd = factors([np.sqrt(0.2), 0.0], [0.0, np.sqrt(0.1)])
    preservation = HBFCommunicationPreservationConfig(
        objective_mode=CHANNEL_AWARE_HBF_OBJECTIVE
    )
    table = build_hbf_stream_table(fd, active_schedule(), config, preservation)
    communication = np.asarray([[[2.0, 0.0]]], dtype=complex)
    sensing = np.asarray([[[0.0, 3.0]]], dtype=complex)

    audit = evaluate_hbf_stream_performance(
        fd.W_fd,
        table,
        communication,
        sensing,
        config.noise_power_comm,
        config.rb_bandwidth,
    )

    expected_sinr = 0.8 / config.noise_power_comm[0]
    assert audit["sinr"][0] == pytest.approx(expected_sinr)
    assert audit["rate_per_user_bps"][0] == pytest.approx(
        config.rb_bandwidth * np.log2(1.0 + expected_sinr)
    )
    assert audit["sensing_utility"] == pytest.approx(0.9)
    assert audit["gamma_satisfaction_fraction"] == pytest.approx(1.0)


def test_weighted_digital_fit_preserves_low_power_communication_gain():
    config = small_config()
    fd = factors([1.0e-4, 0.0], [0.0, 1.0])
    preservation = HBFCommunicationPreservationConfig(
        objective_mode=CHANNEL_AWARE_HBF_OBJECTIVE,
        lambda_channel=10.0,
        stream_weight_max=1.0e12,
    )
    table = build_hbf_stream_table(fd, active_schedule(), config, preservation)
    analog = np.asarray([[[1.0], [1.0]]], dtype=complex) / np.sqrt(2.0)
    channel = np.asarray([[[10000.0, 0.0]]], dtype=complex)
    _, weighted, _, rows = digital_preservation_least_squares(
        analog, fd.W_fd, table, preservation, channel
    )
    _, legacy, _ = digital_least_squares(analog, fd.W_fd)
    weighted_gain = abs(channel[0, 0].conjugate() @ weighted[0, :, 0]) ** 2
    legacy_gain = abs(channel[0, 0].conjugate() @ legacy[0, :, 0]) ** 2
    assert weighted_gain >= legacy_gain
    assert rows[0]["hbf_channel_gain"] == pytest.approx(weighted_gain)


def test_fixed_analog_qos_repair_is_psd_and_uses_nonunitary_power_expression():
    config = small_config()
    fd = factors([1.0e-3, 0.0], [0.0, 0.5])
    preservation = HBFCommunicationPreservationConfig(
        objective_mode=CHANNEL_AWARE_HBF_OBJECTIVE,
        digital_repair_mode="qos_repair",
        repair_tolerance=1.0e-5,
    )
    table = build_hbf_stream_table(fd, active_schedule(), config, preservation)
    analog = np.asarray([[[2.0, 0.0], [0.0, 0.5]]], dtype=complex)
    fitted = np.asarray([[[5.0e-4, 0.0], [0.0, 1.0]]], dtype=complex)
    communication = np.asarray([[[1.0, 0.0]]], dtype=complex)
    sensing = np.asarray([[[0.0, 1.0]]], dtype=complex)
    repair = fixed_analog_digital_qos_repair(
        analog,
        fitted,
        fd,
        table,
        communication,
        sensing,
        config.noise_power_comm,
        1.0,
        preservation,
    )

    assert repair.solver_status in {"optimal", "optimal_inaccurate"}
    assert repair.status == "ok"
    C = repair.digital_by_rb[0, :, 0:1] @ repair.digital_by_rb[0, :, 0:1].conjugate().T
    assert np.min(np.linalg.eigvalsh(C)) >= -1.0e-12
    realized_power = float(np.linalg.norm(repair.reconstruction) ** 2)
    assert realized_power == pytest.approx(
        repair.audit["exact_fixed_analog_total_power_expression_w"], rel=1.0e-9
    )
    assert repair.audit["power_budget_pass"] is True
    assert np.max(repair.normalized_slack) <= preservation.repair_tolerance
    resumed_config = HBFCommunicationPreservationConfig(
        **dataclasses.asdict(preservation)
    )
    resumed = fixed_analog_digital_qos_repair(
        analog,
        fitted,
        fd,
        table,
        communication,
        sensing,
        config.noise_power_comm,
        1.0,
        resumed_config,
    )
    assert resumed_config.normalized_hash == preservation.normalized_hash
    np.testing.assert_allclose(resumed.digital_by_rb, repair.digital_by_rb, rtol=1.0e-7)


def test_fixed_analog_infeasibility_is_explicit_and_never_falls_back():
    config = small_config()
    fd = factors([1.0e-3, 0.0], [0.0, 0.5])
    preservation = HBFCommunicationPreservationConfig(
        objective_mode=CHANNEL_AWARE_HBF_OBJECTIVE,
        digital_repair_mode="qos_repair",
        repair_tolerance=1.0e-9,
    )
    table = build_hbf_stream_table(fd, active_schedule(), config, preservation)
    analog = np.eye(2, dtype=complex)[None, :, :]
    fitted = fd.W_fd.copy()
    repair = fixed_analog_digital_qos_repair(
        analog,
        fitted,
        fd,
        table,
        np.asarray([[[1.0, 0.0]]], dtype=complex),
        np.asarray([[[0.0, 1.0]]], dtype=complex),
        config.noise_power_comm,
        0.0,
        preservation,
    )
    assert repair.status == "fixed_analog_qos_infeasible"
    assert repair.audit["no_silent_fallback"] is True
    assert not np.allclose(repair.digital_by_rb, fitted)


def test_algorithm_hash_changes_only_with_algorithm_configuration():
    legacy = HBFCommunicationPreservationConfig()
    same = HBFCommunicationPreservationConfig()
    channel = HBFCommunicationPreservationConfig(
        objective_mode=CHANNEL_AWARE_HBF_OBJECTIVE
    )
    assert legacy.normalized_hash == same.normalized_hash
    assert legacy.normalized_hash != channel.normalized_hash
    assert "hbf_objective_mode" not in dataclasses.asdict(small_config())


def test_measured_deployment_mode_has_separate_stable_algorithm_hash():
    deployment = default_qos_aware_hbf_config()

    assert deployment.objective_mode == CHANNEL_AWARE_HBF_OBJECTIVE
    assert deployment.digital_repair_mode == (
        FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE
    )
    assert deployment.lambda_interference == 0.0
    assert (
        deployment.normalized_hash
        == "c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3"
    )
