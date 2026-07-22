from __future__ import annotations

from itertools import permutations
from typing import Any

import numpy as np

from .types import SystemConfig

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover - exercised only without scipy installed.
    linear_sum_assignment = None


def candidate_spacing(config: SystemConfig) -> float:
    if config.num_candidate_ports <= 1:
        raise ValueError("num_candidate_ports must be greater than 1")
    return config.fa_length_lambda * config.wavelength / (
        config.num_candidate_ports - 1
    )


def default_port_indices(config: SystemConfig) -> np.ndarray:
    row = np.arange(config.num_active_ports_per_fa, dtype=np.int64)
    return np.tile(row, (config.num_fa, 1))


def random_port_indices(
    config: SystemConfig, rng: np.random.Generator
) -> np.ndarray:
    indices = np.zeros(
        (config.num_fa, config.num_active_ports_per_fa), dtype=np.int64
    )
    for fa_idx in range(config.num_fa):
        indices[fa_idx] = rng.choice(
            config.num_candidate_ports,
            size=config.num_active_ports_per_fa,
            replace=False,
        )
    return np.sort(indices, axis=1)


def validate_port_indices(port_indices: Any, config: SystemConfig) -> None:
    arr = np.asarray(port_indices)
    expected_shape = (config.num_fa, config.num_active_ports_per_fa)
    if arr.shape != expected_shape:
        raise ValueError(f"port_indices must have shape {expected_shape}, got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.all(np.equal(arr, np.round(arr))):
            raise ValueError("port_indices must contain integer candidate indices")
    int_arr = arr.astype(np.int64)
    if np.any(int_arr < 0) or np.any(int_arr >= config.num_candidate_ports):
        raise ValueError("port_indices contain out-of-range candidate indices")
    for fa_idx, row in enumerate(int_arr):
        if np.unique(row).size != row.size:
            raise ValueError(f"port_indices for FA {fa_idx} contain repeated indices")


def repair_or_raise_invalid_ports(port_indices: Any, config: SystemConfig) -> np.ndarray:
    validate_port_indices(port_indices, config)
    return np.sort(np.asarray(port_indices, dtype=np.int64), axis=1)


def index_to_coordinate(port_indices: Any, config: SystemConfig) -> np.ndarray:
    indices = repair_or_raise_invalid_ports(port_indices, config)
    spacing = candidate_spacing(config)
    coords = np.zeros((config.num_active_ports, 3), dtype=float)
    row = 0
    for fa_idx in range(config.num_fa):
        fa_y = fa_idx * config.fa_spacing_wavelengths * config.wavelength
        for active_idx in range(config.num_active_ports_per_fa):
            coords[row] = [indices[fa_idx, active_idx] * spacing, fa_y, 0.0]
            row += 1
    return coords


def _minimum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if linear_sum_assignment is not None:
        rows, cols = linear_sum_assignment(cost)
        return rows.astype(np.int64), cols.astype(np.int64)

    best_cols: tuple[int, ...] | None = None
    best_cost = np.inf
    for cols in permutations(range(cost.shape[1])):
        total_cost = float(sum(cost[row, col] for row, col in enumerate(cols)))
        if total_cost < best_cost:
            best_cost = total_cost
            best_cols = cols
    if best_cols is None:
        raise RuntimeError("failed to compute assignment")
    return np.arange(cost.shape[0], dtype=np.int64), np.asarray(best_cols, dtype=np.int64)


def compute_matching_movement(
    previous_indices: Any, current_indices: Any, config: SystemConfig
) -> dict[str, Any]:
    previous = repair_or_raise_invalid_ports(previous_indices, config)
    current = repair_or_raise_invalid_ports(current_indices, config)
    spacing = candidate_spacing(config)

    sum_distance = np.zeros(config.num_fa, dtype=float)
    max_distance = np.zeros(config.num_fa, dtype=float)
    assignments: list[np.ndarray] = []

    for fa_idx in range(config.num_fa):
        prev = previous[fa_idx]
        curr = current[fa_idx]
        cost = np.abs(prev[:, None] - curr[None, :]).astype(float) * spacing
        rows, cols = _minimum_assignment(cost)
        matched_distances = cost[rows, cols]
        sum_distance[fa_idx] = float(np.sum(matched_distances))
        max_distance[fa_idx] = float(np.max(matched_distances, initial=0.0))
        assignments.append(np.column_stack([rows, cols]))

    return {
        "sum_distance_per_fa": sum_distance,
        "max_distance_per_fa": max_distance,
        "total_distance": float(np.sum(sum_distance)),
        "max_distance": float(np.max(max_distance, initial=0.0)),
        "assignments": assignments,
    }


def compute_switching_cost(
    previous_indices: Any, current_indices: Any, config: SystemConfig
) -> dict[str, Any]:
    """Compute protocol-level FAS switching cost from matched port movement.

    The formulation treats movement speed and movement power as per-FA actuator
    parameters. The realized delay and energy are not fixed constants: they are
    induced by the FAS port displacement after minimum-movement matching.
    """
    movement = compute_matching_movement(previous_indices, current_indices, config)
    sum_distance = movement["sum_distance_per_fa"]
    max_distance = movement["max_distance_per_fa"]

    time_per_fa = max_distance / config.movement_speed
    energy_per_fa = (config.movement_power / config.movement_speed) * sum_distance
    e_sw = float(np.sum(energy_per_fa))
    tau_sw = float(np.max(time_per_fa, initial=0.0))
    moved_active_per_fa = np.zeros(config.num_fa, dtype=np.int64)
    spacing = candidate_spacing(config)
    for fa_idx, assignment in enumerate(movement["assignments"]):
        previous = repair_or_raise_invalid_ports(previous_indices, config)[fa_idx]
        current = repair_or_raise_invalid_ports(current_indices, config)[fa_idx]
        if assignment.size == 0:
            continue
        matched_steps = np.abs(
            previous[assignment[:, 0]] - current[assignment[:, 1]]
        )
        moved_active_per_fa[fa_idx] = int(np.count_nonzero(matched_steps > 0))
    moved_active_port_count = int(np.sum(moved_active_per_fa))

    return {
        **movement,
        "time_per_fa": time_per_fa,
        "energy_per_fa": energy_per_fa,
        "moved_fa_count": int(np.count_nonzero(sum_distance > 0.0)),
        "moved_fa_fraction": float(
            np.count_nonzero(sum_distance > 0.0) / max(config.num_fa, 1)
        ),
        "moved_active_ports_per_fa": moved_active_per_fa,
        "moved_active_port_count": moved_active_port_count,
        "moved_active_port_fraction": float(
            moved_active_port_count / max(config.num_active_ports, 1)
        ),
        "move_distance_sum": float(np.sum(sum_distance)),
        "move_distance_max": float(np.max(max_distance, initial=0.0)),
        "candidate_spacing": float(spacing),
        "e_sw": e_sw,
        "tau_sw": tau_sw,
    }
