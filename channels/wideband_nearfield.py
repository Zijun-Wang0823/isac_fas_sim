from __future__ import annotations

from typing import Any

import numpy as np

from core.types import ChannelBatch, SystemConfig

from .geometry import (
    as_position_matrix,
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
    rng: np.random.Generator, num_paths: int, scale: float, mode: str
) -> np.ndarray:
    if num_paths == 0:
        return np.zeros(0, dtype=complex)
    amplitude = scale / np.sqrt(num_paths)
    if mode == "deterministic":
        return np.full(num_paths, amplitude, dtype=complex)
    if mode != "random":
        raise ValueError(
            "path_gain_mode must be either 'deterministic' or 'random'"
        )
    phases = rng.uniform(0.0, 2.0 * np.pi, size=num_paths)
    return amplitude * np.exp(1j * phases)


def _optional_gains(
    name: str, gains: Any | None, first_dim: int, num_paths: int
) -> np.ndarray | None:
    if gains is None:
        return None
    arr = np.asarray(gains, dtype=complex)
    if arr.shape != (first_dim, num_paths):
        raise ValueError(f"{name} must have shape [{first_dim}, {num_paths}]")
    if not np.all(np.isfinite(arr.real)) or not np.all(np.isfinite(arr.imag)):
        raise ValueError(f"{name} must contain finite complex values")
    return arr


def _path_channel(
    port_coordinates: np.ndarray,
    receiver_position: np.ndarray,
    frequency: float,
    scatterer_positions: np.ndarray | None,
    scatterer_gains: np.ndarray,
) -> np.ndarray:
    channel = spherical_response(port_coordinates, receiver_position, frequency)

    if scatterer_positions is None:
        return channel

    for scatterer, gain in zip(scatterer_positions, scatterer_gains):
        port_to_scatterer = spherical_response(port_coordinates, scatterer, frequency)
        scatterer_to_receiver = scalar_spherical_response(
            scatterer, receiver_position, frequency
        )
        channel = channel + gain * port_to_scatterer * scatterer_to_receiver
    return channel


def generate_wideband_nearfield_channel(
    port_coordinates: Any,
    user_positions: Any,
    object_positions: Any,
    config: SystemConfig,
    *,
    scatterer_positions_comm: Any | None = None,
    scatterer_positions_sensing: Any | None = None,
    scatterer_gains_comm: Any | None = None,
    scatterer_gains_sensing: Any | None = None,
    random_seed: int | None = None,
    materialize_gram_matrices: bool | None = None,
    available_array_view: Any | None = None,
) -> ChannelBatch:
    num_available = (
        config.num_active_ports
        if available_array_view is None
        else int(available_array_view.num_available_elements)
    )
    ports = as_position_matrix(
        "port_coordinates", port_coordinates, expected_rows=num_available
    )
    if available_array_view is not None:
        if int(available_array_view.num_physical_fas) != config.num_fa:
            raise ValueError("available array view must preserve the physical num_fa")
        if not np.allclose(ports, np.asarray(available_array_view.coordinates, dtype=float)):
            raise ValueError("port_coordinates must match available_array_view coordinates")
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
    comm_num_paths = 0 if comm_scatterers is None else comm_scatterers.shape[1]
    sensing_num_paths = 0 if sensing_scatterers is None else sensing_scatterers.shape[1]
    comm_gain_matrix = _optional_gains(
        "scatterer_gains_comm",
        scatterer_gains_comm,
        config.num_users,
        comm_num_paths,
    )
    sensing_gain_matrix = _optional_gains(
        "scatterer_gains_sensing",
        scatterer_gains_sensing,
        config.num_objects,
        sensing_num_paths,
    )

    seed = config.random_seed if random_seed is None else int(random_seed)
    rng = np.random.default_rng(seed)
    path_gain_mode = config.path_gain_mode
    if comm_gain_matrix is None:
        comm_gains = [
            _scatterer_gains(rng, comm_num_paths, 0.25, path_gain_mode)
            for _ in range(config.num_users)
        ]
    else:
        comm_gains = [comm_gain_matrix[k] for k in range(config.num_users)]
    if sensing_gain_matrix is None:
        sensing_gains = [
            _scatterer_gains(rng, sensing_num_paths, 0.20, path_gain_mode)
            for _ in range(config.num_objects)
        ]
    else:
        sensing_gains = [sensing_gain_matrix[u] for u in range(config.num_objects)]

    n_a = num_available
    h = np.zeros((config.num_users, config.num_rb, n_a), dtype=complex)
    a = np.zeros((config.num_objects, config.num_rb, n_a), dtype=complex)
    if materialize_gram_matrices is None:
        materialize_gram_matrices = n_a <= config.dense_gram_max_active_ports
    H = (
        np.zeros((config.num_users, config.num_rb, n_a, n_a), dtype=complex)
        if materialize_gram_matrices
        else None
    )
    A = (
        np.zeros((config.num_objects, config.num_rb, n_a, n_a), dtype=complex)
        if materialize_gram_matrices
        else None
    )

    for b, frequency in enumerate(config.rb_frequencies):
        for k in range(config.num_users):
            h[k, b] = _path_channel(
                ports,
                users[k],
                float(frequency),
                None if comm_scatterers is None else comm_scatterers[k],
                comm_gains[k],
            )
            if H is not None:
                H[k, b] = gram_from_vector(h[k, b])

        for u in range(config.num_objects):
            a[u, b] = _path_channel(
                ports,
                objects[u],
                float(frequency),
                None if sensing_scatterers is None else sensing_scatterers[u],
                sensing_gains[u],
            )
            if A is not None:
                A[u, b] = gram_from_vector(a[u, b])

    batch = ChannelBatch(h=h, a=a, H=H, A=A)
    batch.validate(config, num_available_elements=n_a)
    return batch
