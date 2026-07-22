from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QueueLedger:
    queue_before: np.ndarray
    arrivals_before_service: np.ndarray
    arrivals_after_service: np.ndarray
    offered_service: np.ndarray
    actual_served: np.ndarray
    unused_service: np.ndarray
    dropped_bits: np.ndarray
    queue_after: np.ndarray
    backend: str
    phase: str
    interval_index: int
    conservation_residual: np.ndarray
    conservation_pass: bool


def offered_service_bits(
    rate_per_user: np.ndarray, effective_data_time: float
) -> np.ndarray:
    """Convert the full backend aggregate rate to offered queue service."""

    rates = np.asarray(rate_per_user, dtype=float)
    duration = float(effective_data_time)
    if rates.ndim != 1 or not np.all(np.isfinite(rates)):
        raise ValueError("rate_per_user must be a finite vector")
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError("effective_data_time must be finite and nonnegative")
    return duration * np.maximum(rates, 0.0)


def apply_queue_interval(
    *,
    queue_before: np.ndarray,
    arrivals_before_service: np.ndarray,
    arrivals_after_service: np.ndarray,
    offered_service: np.ndarray,
    queue_max_bits: float,
    backend: str,
    phase: str,
    interval_index: int,
) -> QueueLedger:
    before = np.asarray(queue_before, dtype=float)
    arrivals_before = np.asarray(arrivals_before_service, dtype=float)
    arrivals_after = np.asarray(arrivals_after_service, dtype=float)
    offered = np.maximum(np.asarray(offered_service, dtype=float), 0.0)
    for name, value in (
        ("arrivals_before_service", arrivals_before),
        ("arrivals_after_service", arrivals_after),
        ("offered_service", offered),
    ):
        if value.shape != before.shape:
            raise ValueError(f"{name} shape mismatch")
    available = np.maximum(before + arrivals_before, 0.0)
    actual = np.minimum(available, offered)
    unused = np.maximum(offered - actual, 0.0)
    unclipped = np.maximum(available - actual, 0.0) + arrivals_after
    after = np.minimum(unclipped, float(queue_max_bits))
    dropped = np.maximum(unclipped - after, 0.0)
    residual = before + arrivals_before + arrivals_after - actual - dropped - after
    tolerance = 1.0e-8 * np.maximum(1.0, np.abs(before) + arrivals_before + arrivals_after)
    return QueueLedger(
        queue_before=before,
        arrivals_before_service=arrivals_before,
        arrivals_after_service=arrivals_after,
        offered_service=offered,
        actual_served=actual,
        unused_service=unused,
        dropped_bits=dropped,
        queue_after=after,
        backend=str(backend).upper(),
        phase=str(phase),
        interval_index=int(interval_index),
        conservation_residual=residual,
        conservation_pass=bool(np.all(np.abs(residual) <= tolerance)),
    )
