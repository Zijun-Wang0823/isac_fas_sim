from __future__ import annotations

from typing import Any

import numpy as np

from .types import SystemConfig


def sample_poisson_arrivals(
    arrival_lambda: Any,
    interval_seconds: float,
    packet_size_bits: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if interval_seconds < 0 or not np.isfinite(interval_seconds):
        raise ValueError("interval_seconds must be finite and nonnegative")
    rates = np.asarray(arrival_lambda, dtype=float)
    if np.any(rates < 0) or not np.all(np.isfinite(rates)):
        raise ValueError("arrival_lambda must be finite and nonnegative")
    packets = rng.poisson(rates * float(interval_seconds))
    return packets.astype(float) * float(packet_size_bits)


def apply_queue_update(
    queue_bits: Any,
    arrivals_bits: Any,
    service_capacity_bits: Any,
    config: SystemConfig,
) -> dict[str, np.ndarray]:
    queue = np.asarray(queue_bits, dtype=float)
    arrivals = np.asarray(arrivals_bits, dtype=float)
    service_capacity = np.asarray(service_capacity_bits, dtype=float)
    expected_shape = (config.num_users,)
    for name, value in {
        "queue_bits": queue,
        "arrivals_bits": arrivals,
        "service_capacity_bits": service_capacity,
    }.items():
        if value.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}")
        if np.any(value < 0) or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite and nonnegative")

    available = queue + arrivals
    served = np.minimum(available, service_capacity)
    next_queue_unclipped = np.maximum(available - served, 0.0)
    next_queue = np.minimum(next_queue_unclipped, config.queue_max_bits)
    dropped = np.maximum(next_queue_unclipped - config.queue_max_bits, 0.0)
    return {
        "queue_bits": next_queue,
        "served_bits": served,
        "dropped_bits": dropped,
    }
