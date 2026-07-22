import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.ports import index_to_coordinate
from core.types import FDFactorResult, SystemConfig
from solvers.hbf_grouped_ttd import (
    build_analog_tensor,
    digital_least_squares,
    quantize_delays,
    quantize_phases,
    solve_hbf_from_fd_target,
)
from solvers.hbf_hardware import (
    HBFAnalogParameters,
    HBFHardwareConfig,
    build_available_array_view,
    default_group_to_rf_assignment,
)
from solvers.hbf_als import approximate_hbf


def grouped_config(**overrides) -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 3,
            "num_users": 1,
            "num_objects": 1,
            "num_fa": 4,
            "num_candidate_ports": 16,
            "num_active_ports_per_fa": 4,
            "num_active_ports": 16,
            "num_rf_chains": 4,
            "rb_frequencies": [27.0e9, 28.0e9, 29.0e9],
            "g_max": 1,
            "u_max": 1,
            "movement_speed": 10.0,
            "movement_power": 0.001,
            "noise_power_comm": 1.0e-6,
            "noise_power_sensing": 1.0e-6,
            "hbf_architecture": "grouped_ttd",
            "hbf_fas_per_cluster": 2,
            "hbf_rf_chains_per_cluster": 2,
            "hbf_num_rf_chains": 4,
            "hbf_elements_per_ttd": 2,
            "hbf_ttd_enabled": True,
            "hbf_ttd_max_delay_s": 2.0e-9,
            "hbf_ttd_resolution_s": 25.0e-12,
            "hbf_phase_resolution_bits": 0,
            "hbf_max_iterations": 4,
            "hbf_num_initializations": 2,
            "hbf_assignment_update_period": 1,
            "p_max": 5.0,
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def placement(config: SystemConfig) -> np.ndarray:
    return np.tile(np.array([0, 3, 9, 15], dtype=np.int64), (config.num_fa, 1))


def test_full_scientific_dimensions_and_ttd_counts():
    config = grouped_config(
        num_rb=24,
        num_fa=128,
        num_candidate_ports=96,
        num_active_ports_per_fa=8,
        num_active_ports=1024,
        num_rf_chains=64,
        hbf_fas_per_cluster=4,
        hbf_rf_chains_per_cluster=2,
        hbf_num_rf_chains=64,
        rb_frequencies=np.linspace(26.85e9, 29.15e9, 24),
    )
    q2 = HBFHardwareConfig.from_system_config(config)
    q4 = HBFHardwareConfig.from_system_config(
        grouped_config(
            num_rb=24,
            num_fa=128,
            num_candidate_ports=96,
            num_active_ports_per_fa=8,
            num_active_ports=1024,
            num_rf_chains=64,
            hbf_fas_per_cluster=4,
            hbf_rf_chains_per_cluster=2,
            hbf_num_rf_chains=64,
            hbf_elements_per_ttd=4,
            rb_frequencies=np.linspace(26.85e9, 29.15e9, 24),
        )
    )

    assert config.num_fa == 128
    assert config.num_active_ports == 128 * 8 == 1024
    assert q2.num_rf_chains == 64
    assert q2.total_ttd_full_array == 512
    assert q4.total_ttd_full_array == 256


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"hbf_fas_per_cluster": 3}, "hbf_fas_per_cluster"),
        ({"hbf_elements_per_ttd": 4, "num_active_ports_per_fa": 6, "num_active_ports": 24}, "hbf_elements_per_ttd"),
        ({"hbf_num_rf_chains": 3}, "RF-chain"),
        ({"hbf_ttd_max_delay_s": 0.0}, "hbf_ttd_max_delay_s"),
        ({"hbf_ttd_resolution_s": 0.0}, "hbf_ttd_resolution_s"),
    ],
)
def test_grouped_hardware_config_rejects_invalid_values(overrides, message):
    with pytest.raises(ValueError, match=message):
        grouped_config(**overrides)


def test_sorted_grouping_preserves_fa_identity_and_is_permutation_invariant():
    config = grouped_config()
    ports = placement(config)
    coords = index_to_coordinate(ports, config)
    full = build_available_array_view(config, ports, coordinates=coords)
    permutation = np.array([3, 1, 0, 2, 7, 5, 4, 6, 11, 9, 8, 10, 15, 13, 12, 14])
    permuted = build_available_array_view(
        config,
        ports,
        coordinates=coords[permutation],
        original_fa_index=full.original_fa_index[permutation],
        branch_index=full.branch_index[permutation],
        candidate_port_index=full.candidate_port_index[permutation],
        full_array_flat_index=full.full_array_flat_index[permutation],
    )

    assert full.num_available_elements == 16
    np.testing.assert_array_equal(full.original_fa_index, np.repeat(np.arange(4), 4))
    for group in np.unique(full.ttd_group_index):
        rows = np.flatnonzero(full.ttd_group_index == group)
        assert rows.size == 2
        assert np.unique(full.original_fa_index[rows]).size == 1
        selected = np.sort(full.candidate_port_index[rows])
        assert tuple(selected) in {(0, 3), (9, 15)}
    by_flat = dict(zip(permuted.full_array_flat_index, permuted.ttd_group_index))
    np.testing.assert_array_equal(
        [by_flat[i] for i in full.full_array_flat_index], full.ttd_group_index
    )


def test_assignment_and_analog_tensor_obey_cluster_and_physical_phase_rules():
    config = grouped_config()
    hardware = HBFHardwareConfig.from_system_config(config)
    view = build_available_array_view(config, placement(config))
    assignment = default_group_to_rf_assignment(view, hardware)
    phases = np.linspace(0.0, 1.0, view.num_available_elements)
    delays = np.zeros(hardware.total_ttd_full_array)
    delays[int(view.ttd_group_index[0])] = 100.0e-12
    params = HBFAnalogParameters(
        phase_rad=phases,
        delay_s=delays,
        group_to_rf=assignment,
    )

    analog = build_analog_tensor(
        params, hardware, view, config.rb_frequencies, config.carrier_frequency
    )

    assert analog.shape == (3, 16, 4)
    for row, group in enumerate(view.ttd_group_index):
        chain = assignment[group]
        assert chain in view.allowed_rf_chain_indices[row]
        assert np.count_nonzero(np.abs(analog[:, row, :]) > 0.0, axis=1).tolist() == [1, 1, 1]
    for b in range(config.num_rb):
        for chain in range(hardware.num_rf_chains):
            norm = np.linalg.norm(analog[b, :, chain])
            if norm > 0.0:
                assert norm == pytest.approx(1.0)
    row = 0
    chain = assignment[view.ttd_group_index[row]]
    measured = np.unwrap(np.angle(analog[:, row, chain]))
    expected = -2.0 * np.pi * (config.rb_frequencies - config.carrier_frequency) * 100.0e-12
    np.testing.assert_allclose(measured - measured[1], expected - expected[1], atol=1.0e-12)


def test_delay_and_phase_quantization_are_exact():
    np.testing.assert_allclose(
        quantize_delays(np.array([12.0e-12, 38.0e-12]), 25.0e-12, 2.0e-9),
        [0.0, 50.0e-12],
    )
    step = 2.0 * np.pi / 8.0
    quantized = quantize_phases(np.array([0.49 * step, 1.51 * step]), 3)
    np.testing.assert_allclose(quantized, [0.0, 2.0 * step])


def test_grouped_ttd_solver_has_monotone_iteration_history_and_matches_power():
    config = grouped_config(hbf_phase_resolution_bits=4)
    view = build_available_array_view(config, placement(config))
    rng = np.random.default_rng(11)
    target = rng.normal(size=(3, 16, 3)) + 1j * rng.normal(size=(3, 16, 3))
    target *= np.sqrt(2.0 / np.linalg.norm(target) ** 2)
    factors = FDFactorResult(
        W_fd=target,
        column_slices={"user_0": slice(0, 2), "sensing": slice(2, 3)},
    )

    result = solve_hbf_from_fd_target(
        factors,
        config.rb_frequencies,
        config.carrier_frequency,
        HBFHardwareConfig.from_system_config(config),
        view,
        target_power=2.0,
    )

    history = result.iteration_history
    assert len(history) >= 2
    objectives = np.array([record.reconstruction_objective for record in history])
    assert np.all(np.diff(objectives) <= 1.0e-8)
    assert result.F_RF_by_rb.shape == (3, 16, 4)
    assert result.audit["hbf_power_match_pass"] is True
    assert result.audit["hbf_power_after_normalization"] == pytest.approx(2.0)
    assert np.all(result.delay_s >= 0.0)
    assert np.all(result.delay_s <= config.hbf_ttd_max_delay_s)
    assert result.status == "ok"
    assert result.audit["hbf_hardware_feasibility_pass"] is True


def test_exact_and_unconstrained_reference_backends_are_independent():
    config = grouped_config(
        num_fa=1,
        num_active_ports=4,
        num_rf_chains=4,
        hbf_fas_per_cluster=1,
        hbf_rf_chains_per_cluster=1,
        hbf_num_rf_chains=4,
        hbf_architecture="fully_connected_upper_bound",
        hbf_ttd_enabled=False,
    )
    view = build_available_array_view(config, placement(config))
    rng = np.random.default_rng(91)
    target = rng.normal(size=(3, 4, 2)) + 1j * rng.normal(size=(3, 4, 2))
    target *= np.sqrt(2.0 / np.linalg.norm(target) ** 2)
    factors = FDFactorResult(
        W_fd=target,
        column_slices={"user_0": slice(0, 1), "sensing": slice(1, 2)},
    )

    exact = approximate_hbf(
        factors, config, debug_mode="exact_target_factor", available_array_view=view
    )
    unconstrained = approximate_hbf(
        factors, config, debug_mode="unconstrained_ls", available_array_view=view
    )

    assert exact.audit["reference_algorithm"] == "direct_identity_pass_through_no_ls"
    assert unconstrained.audit["reference_algorithm"] == "independent_unitary_dft_least_squares"
    assert not np.allclose(exact.F_RF, unconstrained.F_RF)
    np.testing.assert_allclose(exact.W_hbf, target, atol=1.0e-10)
    np.testing.assert_allclose(unconstrained.W_hbf, target, atol=1.0e-10)


def test_digital_ls_uses_each_current_rb_analog_matrix():
    analog = np.zeros((2, 2, 1), dtype=complex)
    analog[0, :, 0] = [1.0, 0.0]
    analog[1, :, 0] = [0.0, 1.0]
    target = np.zeros((2, 2, 1), dtype=complex)
    target[0, :, 0] = [2.0, 0.0]
    target[1, :, 0] = [0.0, 3.0]

    digital, reconstruction, objective = digital_least_squares(analog, target)

    np.testing.assert_allclose(digital[:, 0, 0], [2.0, 3.0])
    np.testing.assert_allclose(reconstruction, target)
    assert objective < 1.0e-12


def test_optimized_ps_is_no_worse_than_legacy_fixed_phases():
    config = grouped_config(hbf_architecture="optimized_ps", hbf_ttd_enabled=False)
    view = build_available_array_view(config, placement(config))
    rng = np.random.default_rng(23)
    target = rng.normal(size=(3, 16, 2)) + 1j * rng.normal(size=(3, 16, 2))
    target /= np.linalg.norm(target)
    factors = FDFactorResult(
        W_fd=target,
        column_slices={"user_0": slice(0, 1), "sensing": slice(1, 2)},
    )
    legacy_config = grouped_config(
        hbf_architecture="legacy_fixed_ps",
        hbf_ttd_enabled=False,
        hbf_num_rf_chains=4,
    )

    legacy = approximate_hbf(
        factors, legacy_config, available_array_view=view, target_power=1.0
    )
    optimized = approximate_hbf(
        factors, config, available_array_view=view, target_power=1.0
    )

    assert optimized.approximation_error <= legacy.approximation_error + 1.0e-10


def test_grouped_ttd_reduces_wideband_edge_loss_for_physical_delay_target():
    ttd_config = grouped_config(
        num_fa=2,
        num_active_ports=8,
        num_rf_chains=2,
        hbf_fas_per_cluster=1,
        hbf_rf_chains_per_cluster=1,
        hbf_num_rf_chains=2,
        hbf_num_initializations=3,
        hbf_max_iterations=5,
    )
    ports = placement(ttd_config)
    view = build_available_array_view(ttd_config, ports)
    hardware = HBFHardwareConfig.from_system_config(ttd_config)
    assignment = default_group_to_rf_assignment(view, hardware)
    delays = np.zeros(hardware.total_ttd_full_array)
    delays[view.active_ttd_groups] = np.array([0.0, 0.2e-9, 0.4e-9, 0.6e-9])
    parameters = HBFAnalogParameters(
        phase_rad=np.linspace(0.0, 1.5, view.num_available_elements),
        delay_s=delays,
        group_to_rf=assignment,
    )
    physical_analog = build_analog_tensor(
        parameters,
        hardware,
        view,
        ttd_config.rb_frequencies,
        ttd_config.carrier_frequency,
    )
    digital = np.ones((3, 2, 1), dtype=complex)
    target = np.einsum("bnr,brs->bns", physical_analog, digital)
    factors = FDFactorResult(
        W_fd=target,
        column_slices={"user_0": slice(0, 1), "sensing": slice(1, 1)},
    )
    ps_config = grouped_config(
        num_fa=2,
        num_active_ports=8,
        num_rf_chains=2,
        hbf_fas_per_cluster=1,
        hbf_rf_chains_per_cluster=1,
        hbf_num_rf_chains=2,
        hbf_architecture="optimized_ps",
        hbf_ttd_enabled=False,
        hbf_num_initializations=3,
        hbf_max_iterations=5,
    )

    ps_view = build_available_array_view(ps_config, ports)
    ps = approximate_hbf(factors, ps_config, available_array_view=ps_view)
    ttd = approximate_hbf(factors, ttd_config, available_array_view=view)
    edge_ps = np.mean(
        [np.linalg.norm(target[b] - ps.W_hbf[b]) ** 2 for b in (0, 2)]
    )
    edge_ttd = np.mean(
        [np.linalg.norm(target[b] - ttd.W_hbf[b]) ** 2 for b in (0, 2)]
    )

    assert edge_ttd < 0.25 * edge_ps
    assert ttd.audit["hbf_initialization_objectives"][ttd.audit["hbf_initialization_selected"]] <= min(
        value
        for name, value in ttd.audit["hbf_initialization_objectives"].items()
        if name.startswith("random_feasible")
    ) + 1.0e-10
