from __future__ import annotations

from typing import Any

import numpy as np


LIGHT_SPEED = 299_792_458.0
D_MIN_CHANNEL = 1.0e-3


def as_position_matrix(
    name: str, positions: Any, expected_rows: int | None = None
) -> np.ndarray:
    arr = np.asarray(positions, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D position matrix")
    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise ValueError(f"{name} must have {expected_rows} rows")
    if arr.shape[1] < 1:
        raise ValueError(f"{name} must include at least one coordinate dimension")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite coordinates")
    return arr


def bs_reference_for_dimension(dimension: int) -> np.ndarray:
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    return np.zeros(dimension, dtype=float)


def distance(point_a: np.ndarray, point_b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(point_a, dtype=float) - point_b))


def spherical_response(
    port_coordinates: np.ndarray,
    position: np.ndarray,
    frequency: float,
    *,
    light_speed: float = LIGHT_SPEED,
    d_min_channel: float = D_MIN_CHANNEL,
) -> np.ndarray:
    ports = as_position_matrix("port_coordinates", port_coordinates)
    point = np.asarray(position, dtype=float)
    if point.shape != (ports.shape[1],):
        raise ValueError("position dimension must match port_coordinates")
    distances = np.linalg.norm(ports - point[None, :], axis=1)
    safe_distances = np.maximum(distances, d_min_channel)
    phase = np.exp(-1j * 2.0 * np.pi * float(frequency) * distances / light_speed)
    return phase / safe_distances


def scalar_spherical_response(
    start: np.ndarray,
    end: np.ndarray,
    frequency: float,
    *,
    light_speed: float = LIGHT_SPEED,
    d_min_channel: float = D_MIN_CHANNEL,
) -> complex:
    segment_length = distance(start, end)
    safe_length = max(segment_length, d_min_channel)
    phase = np.exp(-1j * 2.0 * np.pi * float(frequency) * segment_length / light_speed)
    return complex(phase / safe_length)


def gram_from_vector(vector: np.ndarray) -> np.ndarray:
    vec = np.asarray(vector, dtype=complex)
    return np.outer(vec, np.conjugate(vec))
