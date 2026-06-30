from __future__ import annotations

from typing import Any

import numpy as np

from core.types import ChannelBatch, SystemConfig

from .geometry import (
    LIGHT_SPEED,
    as_position_matrix,
    bs_reference_for_dimension,
    distance,
    gram_from_vector,
    scalar_spherical_response,
    spherical_response,
)


def _optional_scatterers(
    name: str, scatterers: Any | None, first_dim: int, position_dim: int
) -> np.ndarray | None:
    if scatterers is None:
        return None
    arr = np.asarray(scatterers, dtype=float)
    if arr.ndim != 3 or arr.shape[0] != first_dim or arr.shape[2] != position_dim:
        raise ValueError(
            f"{name} must have shape [{first_dim}, num_paths, {position_dim}]"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite coordinates")
    return arr


def _scatterer_gains(
    rng: np.random.Generator, num_paths: int, scale: float
) -> np.ndarray:
    if num_paths == 0:
        return np.zeros(0, dtype=complex)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=num_paths)
    return (scale / np.sqrt(num_paths)) * np.exp(1j * phases)


def _path_channel(
    port_coordinates: np.ndarray,
    receiver_position: np.ndarray,
    frequency: float,
    bs_reference: np.ndarray,
    scatterer_positions: np.ndarray | None,
    scatterer_gains: np.ndarray,
) -> np.ndarray:
    los_delay = distance(receiver_position, bs_reference) / LIGHT_SPEED
    channel = np.exp(-1j * 2.0 * np.pi * frequency * los_delay) * spherical_response(
        port_coordinates, receiver_position, frequency
    )

    if scatterer_positions is None:
        return channel

    for scatterer, gain in zip(scatterer_positions, scatterer_gains):
        path_length = distance(scatterer, bs_reference) + distance(
            receiver_position, scatterer
        )
        path_delay = path_length / LIGHT_SPEED
        port_to_scatterer = spherical_response(port_coordinates, scatterer, frequency)
        scatterer_to_receiver = scalar_spherical_response(
            scatterer, receiver_position, frequency
        )
        channel = channel + (
            gain
            * np.exp(-1j * 2.0 * np.pi * frequency * path_delay)
            * port_to_scatterer
            * scatterer_to_receiver
        )
    return channel


def generate_wideband_nearfield_channel(
    port_coordinates: Any,
    user_positions: Any,
    object_positions: Any,
    config: SystemConfig,
    *,
    scatterer_positions_comm: Any | None = None,
    scatterer_positions_sensing: Any | None = None,
    random_seed: int | None = None,
) -> ChannelBatch:
    ports = as_position_matrix(
        "port_coordinates", port_coordinates, expected_rows=config.num_active_ports
    )
    users = as_position_matrix(
        "user_positions", user_positions, expected_rows=config.num_users
    )
    objects = as_position_matrix(
        "object_positions", object_positions, expected_rows=config.num_objects
    )
    if users.shape[1] != ports.shape[1] or objects.shape[1] != ports.shape[1]:
        raise ValueError("position dimensions must match port coordinate dimension")

    comm_scatterers = _optional_scatterers(
        "scatterer_positions_comm",
        scatterer_positions_comm,
        config.num_users,
        ports.shape[1],
    )
    sensing_scatterers = _optional_scatterers(
        "scatterer_positions_sensing",
        scatterer_positions_sensing,
        config.num_objects,
        ports.shape[1],
    )

    seed = config.random_seed if random_seed is None else int(random_seed)
    rng = np.random.default_rng(seed)
    comm_gains = [
        _scatterer_gains(rng, 0 if comm_scatterers is None else comm_scatterers.shape[1], 0.25)
        for _ in range(config.num_users)
    ]
    sensing_gains = [
        _scatterer_gains(
            rng, 0 if sensing_scatterers is None else sensing_scatterers.shape[1], 0.20
        )
        for _ in range(config.num_objects)
    ]

    n_a = config.num_active_ports
    h = np.zeros((config.num_users, config.num_rb, n_a), dtype=complex)
    a = np.zeros((config.num_objects, config.num_rb, n_a), dtype=complex)
    H = np.zeros((config.num_users, config.num_rb, n_a, n_a), dtype=complex)
    A = np.zeros((config.num_objects, config.num_rb, n_a, n_a), dtype=complex)
    bs_reference = bs_reference_for_dimension(ports.shape[1])

    for b, frequency in enumerate(config.rb_frequencies):
        for k in range(config.num_users):
            h[k, b] = _path_channel(
                ports,
                users[k],
                float(frequency),
                bs_reference,
                None if comm_scatterers is None else comm_scatterers[k],
                comm_gains[k],
            )
            H[k, b] = gram_from_vector(h[k, b])

        for u in range(config.num_objects):
            a[u, b] = _path_channel(
                ports,
                objects[u],
                float(frequency),
                bs_reference,
                None if sensing_scatterers is None else sensing_scatterers[u],
                sensing_gains[u],
            )
            A[u, b] = gram_from_vector(a[u, b])

    batch = ChannelBatch(h=h, a=a, H=H, A=A)
    batch.validate(config)
    return batch
