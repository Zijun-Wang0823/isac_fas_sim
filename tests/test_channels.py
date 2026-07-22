import dataclasses

import numpy as np

from channels.geometry import scalar_spherical_response, spherical_response
from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.config import load_config
from core.ports import index_to_coordinate
from core.types import SystemConfig


def positions():
    users = np.array(
        [
            [8.0, 1.0, 0.5],
            [11.0, -1.5, 0.7],
        ]
    )
    objects = np.array(
        [
            [16.0, 2.0, 0.2],
            [19.0, -2.5, 1.0],
        ]
    )
    return users, objects


def default_ports(config):
    return index_to_coordinate(
        np.zeros((config.num_fa, config.num_active_ports_per_fa), dtype=int),
        config,
    )


def config_with_path_gain_mode(mode: str) -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    raw["path_gain_mode"] = mode
    return SystemConfig.from_dict(raw)


def test_channel_shapes_match_channel_batch_contract():
    config = load_config()
    users, objects = positions()

    channel = generate_wideband_nearfield_channel(
        default_ports(config), users, objects, config
    )

    assert channel.h.shape == (config.num_users, config.num_rb, config.num_active_ports)
    assert channel.a.shape == (
        config.num_objects,
        config.num_rb,
        config.num_active_ports,
    )
    assert channel.H.shape == (
        config.num_users,
        config.num_rb,
        config.num_active_ports,
        config.num_active_ports,
    )
    assert channel.A.shape == (
        config.num_objects,
        config.num_rb,
        config.num_active_ports,
        config.num_active_ports,
    )


def test_gram_matrices_equal_outer_products():
    config = load_config()
    users, objects = positions()

    channel = generate_wideband_nearfield_channel(
        default_ports(config), users, objects, config
    )

    for k in range(config.num_users):
        for b in range(config.num_rb):
            np.testing.assert_allclose(
                channel.H[k, b],
                np.outer(channel.h[k, b], np.conjugate(channel.h[k, b])),
            )
    for u in range(config.num_objects):
        for b in range(config.num_rb):
            np.testing.assert_allclose(
                channel.A[u, b],
                np.outer(channel.a[u, b], np.conjugate(channel.a[u, b])),
            )


def test_changing_ports_changes_selected_placement_csi():
    config = load_config()
    users, objects = positions()
    previous_indices = np.zeros(
        (config.num_fa, config.num_active_ports_per_fa), dtype=int
    )
    current_indices = previous_indices.copy()
    current_indices[0, 0] = 3

    first = generate_wideband_nearfield_channel(
        index_to_coordinate(previous_indices, config), users, objects, config
    )
    second = generate_wideband_nearfield_channel(
        index_to_coordinate(current_indices, config), users, objects, config
    )

    assert not np.allclose(first.h, second.h)
    assert not np.allclose(first.a, second.a)


def test_changing_user_position_changes_communication_csi():
    config = load_config()
    users, objects = positions()
    shifted_users = users.copy()
    shifted_users[0, 0] += 1.25

    first = generate_wideband_nearfield_channel(
        default_ports(config), users, objects, config
    )
    second = generate_wideband_nearfield_channel(
        default_ports(config), shifted_users, objects, config
    )

    assert not np.allclose(first.h[0], second.h[0])
    np.testing.assert_allclose(first.h[1], second.h[1])


def test_nonzero_delay_spread_creates_rb_dependent_csi():
    config = load_config()
    users, objects = positions()
    comm_scatterers = np.array(
        [
            [[5.0, 4.0, 0.0], [7.0, -3.0, 1.0]],
            [[6.0, -4.0, 0.5], [9.0, 2.5, 1.5]],
        ]
    )
    sensing_scatterers = np.array(
        [
            [[10.0, 4.0, 1.0]],
            [[13.0, -3.0, 0.0]],
        ]
    )

    channel = generate_wideband_nearfield_channel(
        default_ports(config),
        users,
        objects,
        config,
        scatterer_positions_comm=comm_scatterers,
        scatterer_positions_sensing=sensing_scatterers,
        random_seed=42,
    )

    assert not np.allclose(channel.h[:, 0, :], channel.h[:, 1, :])
    assert not np.allclose(channel.a[:, 0, :], channel.a[:, 1, :])


def test_fixed_seed_reproducibly_generates_identical_csi():
    config = load_config()
    users, objects = positions()
    comm_scatterers = np.array(
        [
            [[5.0, 4.0, 0.0]],
            [[6.0, -4.0, 0.5]],
        ]
    )

    first = generate_wideband_nearfield_channel(
        default_ports(config),
        users,
        objects,
        config,
        scatterer_positions_comm=comm_scatterers,
        random_seed=7,
    )
    second = generate_wideband_nearfield_channel(
        default_ports(config),
        users,
        objects,
        config,
        scatterer_positions_comm=comm_scatterers,
        random_seed=7,
    )

    np.testing.assert_allclose(first.h, second.h)
    np.testing.assert_allclose(first.H, second.H)


def test_default_deterministic_path_gains_ignore_seed():
    config = load_config()
    assert config.path_gain_mode == "deterministic"
    users, objects = positions()
    comm_scatterers = np.array(
        [
            [[5.0, 4.0, 0.0]],
            [[6.0, -4.0, 0.5]],
        ]
    )

    first = generate_wideband_nearfield_channel(
        default_ports(config),
        users,
        objects,
        config,
        scatterer_positions_comm=comm_scatterers,
        random_seed=7,
    )
    second = generate_wideband_nearfield_channel(
        default_ports(config),
        users,
        objects,
        config,
        scatterer_positions_comm=comm_scatterers,
        random_seed=99,
    )

    np.testing.assert_allclose(first.h, second.h)


def test_random_path_gains_change_with_seed():
    config = config_with_path_gain_mode("random")
    users, objects = positions()
    comm_scatterers = np.array(
        [
            [[5.0, 4.0, 0.0]],
            [[6.0, -4.0, 0.5]],
        ]
    )

    first = generate_wideband_nearfield_channel(
        default_ports(config),
        users,
        objects,
        config,
        scatterer_positions_comm=comm_scatterers,
        random_seed=7,
    )
    second = generate_wideband_nearfield_channel(
        default_ports(config),
        users,
        objects,
        config,
        scatterer_positions_comm=comm_scatterers,
        random_seed=99,
    )

    assert not np.allclose(first.h, second.h)


def test_scatterer_path_uses_single_physical_bounce_phase():
    config = load_config()
    ports = default_ports(config)
    users, objects = positions()
    scatterer = np.array([5.0, 4.0, 0.0])
    comm_scatterers = np.array(
        [
            [scatterer],
            [[6.0, -4.0, 0.5]],
        ]
    )

    los_only = generate_wideband_nearfield_channel(ports, users, objects, config)
    with_scatterer = generate_wideband_nearfield_channel(
        ports,
        users,
        objects,
        config,
        scatterer_positions_comm=comm_scatterers,
        random_seed=7,
    )

    frequency = float(config.rb_frequencies[0])
    expected_scatterer_term = (
        0.25
        * spherical_response(ports, scatterer, frequency)
        * scalar_spherical_response(scatterer, users[0], frequency)
    )

    np.testing.assert_allclose(
        with_scatterer.h[0, 0] - los_only.h[0, 0],
        expected_scatterer_term,
    )


def test_channel_outputs_have_no_nan_or_inf():
    config = load_config()
    users, objects = positions()

    channel = generate_wideband_nearfield_channel(
        default_ports(config), users, objects, config
    )

    for value in (channel.h, channel.a, channel.H, channel.A):
        assert np.all(np.isfinite(value))
