import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.ports import (
    candidate_spacing,
    compute_matching_movement,
    compute_switching_cost,
    index_to_coordinate,
    repair_or_raise_invalid_ports,
    validate_port_indices,
)
from core.timing import compute_cycle_time
from core.types import SystemConfig


def make_config(**overrides):
    raw = dataclasses.asdict(load_config())
    raw["movement_speed"] = 0.08
    raw["movement_power"] = 0.01
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def test_identical_ports_have_zero_energy_and_delay():
    config = load_config()
    ports = np.zeros((config.num_fa, config.num_active_ports_per_fa), dtype=int)

    cost = compute_switching_cost(ports, ports, config)

    assert cost["e_sw"] == pytest.approx(0.0)
    assert cost["tau_sw"] == pytest.approx(0.0)
    assert cost["total_distance"] == pytest.approx(0.0)


def test_single_port_movement_distance_is_index_difference_times_spacing():
    config = make_config(
        num_fa=1,
        num_active_ports_per_fa=1,
        num_active_ports=1,
        num_rf_chains=1,
    )
    previous = np.array([[1]])
    current = np.array([[4]])

    movement = compute_matching_movement(previous, current, config)

    assert movement["total_distance"] == pytest.approx(3 * candidate_spacing(config))


def test_index_to_coordinate_uses_zero_based_candidate_offsets():
    config = make_config(
        num_fa=1,
        num_active_ports_per_fa=1,
        num_active_ports=1,
        num_rf_chains=1,
    )

    coords = index_to_coordinate(np.array([[3]]), config)

    assert coords.shape == (1, 3)
    assert coords[0, 0] == pytest.approx(3 * candidate_spacing(config))
    assert coords[0, 1] == pytest.approx(0.0)


def test_multi_port_matching_is_permutation_invariant():
    config = make_config(
        num_fa=1,
        num_active_ports_per_fa=2,
        num_active_ports=2,
        num_rf_chains=2,
    )
    previous = np.array([[0, 4]])
    current = np.array([[4, 0]])

    movement = compute_matching_movement(previous, current, config)

    assert movement["total_distance"] == pytest.approx(0.0)
    np.testing.assert_array_equal(
        repair_or_raise_invalid_ports(current, config), np.array([[0, 4]])
    )


def test_repeated_port_indices_are_invalid():
    config = make_config(
        num_fa=1,
        num_active_ports_per_fa=2,
        num_active_ports=2,
        num_rf_chains=2,
    )

    with pytest.raises(ValueError, match="repeated"):
        validate_port_indices(np.array([[2, 2]]), config)


def test_out_of_range_port_indices_are_invalid():
    config = load_config()
    bad_ports = np.zeros((config.num_fa, config.num_active_ports_per_fa), dtype=int)
    bad_ports[0, 0] = config.num_candidate_ports

    with pytest.raises(ValueError, match="out-of-range"):
        validate_port_indices(bad_ports, config)


def test_positive_movement_gives_finite_positive_energy_and_delay():
    config = load_config()
    previous = np.zeros((config.num_fa, config.num_active_ports_per_fa), dtype=int)
    current = previous.copy()
    current[0, 0] = 2

    cost = compute_switching_cost(previous, current, config)

    assert np.isfinite(cost["e_sw"])
    assert np.isfinite(cost["tau_sw"])
    assert cost["e_sw"] > 0
    assert cost["tau_sw"] > 0


def test_switching_cost_reports_fas_movement_energy_per_fa():
    config = make_config(
        num_fa=2,
        num_active_ports_per_fa=1,
        num_active_ports=2,
        num_rf_chains=2,
        movement_speed=[0.5, 1.0],
        movement_power=[0.2, 0.4],
    )
    previous = np.array([[0], [0]])
    current = np.array([[2], [4]])
    spacing = candidate_spacing(config)

    cost = compute_switching_cost(previous, current, config)

    np.testing.assert_allclose(
        cost["time_per_fa"],
        np.array([2 * spacing / 0.5, 4 * spacing / 1.0]),
    )
    np.testing.assert_allclose(
        cost["energy_per_fa"],
        np.array([(0.2 / 0.5) * 2 * spacing, (0.4 / 1.0) * 4 * spacing]),
    )
    assert cost["moved_fa_count"] == 2
    assert cost["tau_sw"] == pytest.approx(np.max(cost["time_per_fa"]))
    assert cost["e_sw"] == pytest.approx(np.sum(cost["energy_per_fa"]))


def test_cycle_time_keeps_switching_delay_at_protocol_level():
    config = load_config()

    cycle_time = compute_cycle_time(config.duration_min, tau_sw=0.25, config=config)

    assert cycle_time == pytest.approx(
        0.25 + config.duration_min * (config.pilot_time + config.data_time)
    )
