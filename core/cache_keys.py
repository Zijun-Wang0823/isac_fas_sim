from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .ports import repair_or_raise_invalid_ports
from .types import SystemConfig


def array_digest(value: Any, *, decimals: int | None = None) -> str:
    arr = np.asarray(value)
    if decimals is not None and np.issubdtype(arr.dtype, np.floating):
        arr = np.round(arr.astype(float), decimals=decimals)
    contiguous = np.ascontiguousarray(arr)
    hasher = hashlib.sha256()
    hasher.update(str(contiguous.dtype).encode("ascii"))
    hasher.update(str(contiguous.shape).encode("ascii"))
    hasher.update(contiguous.view(np.uint8))
    return hasher.hexdigest()


def canonical_port_hash(port_indices: Any, config: SystemConfig) -> str:
    canonical = repair_or_raise_invalid_ports(port_indices, config)
    return array_digest(canonical)


def active_coordinate_hash(port_coordinates: Any) -> str:
    return array_digest(np.asarray(port_coordinates, dtype=float), decimals=15)


def channel_cache_key(
    *,
    port_indices: Any,
    user_positions: Any,
    object_positions: Any,
    scene_scatterer_positions: Any | None,
    scene_scatterer_coefficients: Any | None,
    comm_scatterer_indices: Any | None,
    sensing_scatterer_indices: Any | None,
    config: SystemConfig,
) -> str:
    hasher = hashlib.sha256()
    pieces = [
        canonical_port_hash(port_indices, config),
        array_digest(np.asarray(user_positions, dtype=float), decimals=15),
        array_digest(np.asarray(object_positions, dtype=float), decimals=15),
        "none"
        if scene_scatterer_positions is None
        else array_digest(np.asarray(scene_scatterer_positions, dtype=float), decimals=15),
        "none"
        if scene_scatterer_coefficients is None
        else array_digest(np.asarray(scene_scatterer_coefficients, dtype=complex)),
        "none"
        if comm_scatterer_indices is None
        else array_digest(np.asarray(comm_scatterer_indices, dtype=np.int64)),
        "none"
        if sensing_scatterer_indices is None
        else array_digest(np.asarray(sensing_scatterer_indices, dtype=np.int64)),
        array_digest(np.asarray(config.rb_frequencies, dtype=float), decimals=3),
        str(config.path_gain_mode),
        str(config.switching_service_mode),
        str(config.switching_phase_scheduler_mode),
        str(bool(config.switching_phase_use_survivor_array)),
        str(config.num_active_ports),
        str(config.num_fa),
        str(config.num_active_ports_per_fa),
        str(config.num_candidate_ports),
        str(config.fd_backend),
        str(config.reduced_fd_max_dimension),
    ]
    for piece in pieces:
        hasher.update(piece.encode("ascii"))
    return hasher.hexdigest()
