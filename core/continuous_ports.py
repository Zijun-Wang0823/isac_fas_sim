from __future__ import annotations

from typing import Any

import numpy as np

from .types import SwitchingAvailability, SwitchingElementTrajectory, SystemConfig


def default_continuous_positions(config: SystemConfig) -> np.ndarray:
    _require_continuous_mode(config)
    track = continuous_track_length_m(config)
    row = np.linspace(0.0, track, config.num_active_ports_per_fa, dtype=float)
    positions = np.tile(row, (config.num_fa, 1))
    validate_continuous_positions(positions, config)
    return positions


def normalized_to_continuous_positions(
    normalized_positions: Any, config: SystemConfig
) -> np.ndarray:
    _require_continuous_mode(config)
    values = np.asarray(normalized_positions, dtype=float)
    expected = (config.num_fa, config.num_active_ports_per_fa)
    if values.shape != expected:
        raise ValueError(
            f"normalized continuous positions must have shape {expected}, got {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("normalized continuous positions must be finite")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("normalized continuous positions must lie in [0, 1]")
    ordered = np.sort(values, axis=1)
    spacing = minimum_continuous_spacing_m(config)
    free_length = continuous_free_length_m(config)
    offsets = spacing * np.arange(config.num_active_ports_per_fa, dtype=float)
    positions = offsets[None, :] + free_length * ordered
    validate_continuous_positions(positions, config)
    return positions


def continuous_positions_to_feasible_normalized(
    positions_meters: Any, config: SystemConfig
) -> np.ndarray:
    """Invert the minimum-spacing map without an unstable inverse sigmoid."""

    positions = validate_continuous_positions(positions_meters, config)
    spacing = minimum_continuous_spacing_m(config)
    offsets = spacing * np.arange(config.num_active_ports_per_fa, dtype=float)
    normalized = (positions - offsets[None, :]) / continuous_free_length_m(config)
    tolerance = max(config.epsilon, 1.0e-12)
    if np.any(normalized < -tolerance) or np.any(normalized > 1.0 + tolerance):
        raise ValueError("continuous feasible coordinates lie outside [0, 1]")
    normalized = np.clip(normalized, 0.0, 1.0)
    if np.any(np.diff(normalized, axis=1) < -tolerance):
        raise ValueError("continuous feasible coordinates must be ordered")
    return normalized


def current_centered_residual_target(
    current_positions_meters: Any,
    residual_latent: Any,
    config: SystemConfig,
    *,
    radius_wavelengths: float,
) -> np.ndarray:
    """Map a bounded residual latent to ordered absolute-placement coordinates."""

    current = continuous_positions_to_feasible_normalized(
        current_positions_meters, config
    )
    residual = np.asarray(residual_latent, dtype=float)
    if residual.shape != current.shape:
        raise ValueError("continuous residual latent has an invalid shape")
    if not np.all(np.isfinite(residual)):
        raise ValueError("continuous residual latent must be finite")
    radius = float(radius_wavelengths)
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("position exploration radius must be finite and nonnegative")
    radius_normalized = (
        radius * config.wavelength / continuous_free_length_m(config)
    )
    target = np.clip(current + radius_normalized * np.tanh(residual), 0.0, 1.0)
    target = np.sort(target, axis=1)
    validate_continuous_positions(
        normalized_to_continuous_positions(target, config), config
    )
    return target


def continuous_action_projection_diagnostics(
    current_positions_meters: Any,
    raw_position_residual: Any,
    executed_target_normalized: Any,
    config: SystemConfig,
    *,
    radius_wavelengths: float,
) -> dict[str, Any]:
    """Describe residual projection without mixing latent and physical coordinates."""

    current = continuous_positions_to_feasible_normalized(
        current_positions_meters, config
    )
    raw = np.asarray(raw_position_residual, dtype=float)
    target = np.asarray(executed_target_normalized, dtype=float)
    if raw.shape != current.shape or target.shape != current.shape:
        raise ValueError("continuous projection diagnostics received invalid shapes")
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(target)):
        raise ValueError("continuous projection diagnostics require finite values")
    radius = float(radius_wavelengths)
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("position exploration radius must be finite and nonnegative")
    raw_target_normalized = current + (
        radius * config.wavelength / continuous_free_length_m(config)
    ) * np.tanh(raw)
    clipped = np.clip(raw_target_normalized, 0.0, 1.0)
    order = np.argsort(clipped, axis=1, kind="stable")
    identity = np.broadcast_to(
        np.arange(config.num_active_ports_per_fa), order.shape
    )
    sorted_clipped = np.take_along_axis(clipped, order, axis=1)
    tolerance = max(float(config.epsilon), 1.0e-12)
    projected_positions = normalized_to_continuous_positions(target, config)
    current_positions = validate_continuous_positions(
        current_positions_meters, config
    )
    displacement = np.abs(projected_positions - current_positions)
    return {
        "raw_position_residual_norm": float(np.linalg.norm(raw)),
        "physical_target_displacement_l2_m": float(
            np.linalg.norm(displacement)
        ),
        "mean_element_displacement_m": float(np.mean(displacement)),
        "max_element_displacement_m": float(
            np.max(displacement, initial=0.0)
        ),
        "num_track_clips": int(
            np.count_nonzero(
                np.abs(raw_target_normalized - clipped) > tolerance
            )
        ),
        "num_spacing_adjustments": int(
            np.count_nonzero(np.abs(sorted_clipped - clipped) > tolerance)
        ),
        "num_sort_reorders": int(np.count_nonzero(order != identity)),
        "action_projection_changed": bool(
            not np.allclose(
                target,
                raw_target_normalized,
                rtol=0.0,
                atol=tolerance,
            )
        ),
    }


def continuous_positions_to_coordinates(
    positions_meters: Any, config: SystemConfig
) -> np.ndarray:
    positions = validate_continuous_positions(positions_meters, config)
    fa_axis = np.repeat(
        np.arange(config.num_fa, dtype=float)
        * config.fa_spacing_wavelengths
        * config.wavelength,
        config.num_active_ports_per_fa,
    )
    coordinates = np.zeros((config.num_active_ports, 3), dtype=float)
    coordinates[:, 0] = positions.reshape(-1)
    coordinates[:, 1] = fa_axis
    return coordinates


def validate_continuous_positions(
    positions_meters: Any, config: SystemConfig
) -> np.ndarray:
    _require_continuous_mode(config)
    positions = np.asarray(positions_meters, dtype=float)
    expected = (config.num_fa, config.num_active_ports_per_fa)
    if positions.shape != expected:
        raise ValueError(
            f"continuous positions must have shape {expected}, got {positions.shape}"
        )
    if not np.all(np.isfinite(positions)):
        raise ValueError("continuous positions must be finite")
    tolerance = max(config.epsilon, 1.0e-12 * config.wavelength)
    track = continuous_track_length_m(config)
    if np.any(positions < -tolerance) or np.any(positions > track + tolerance):
        raise ValueError("continuous positions lie outside the FA track")
    gaps = np.diff(positions, axis=1)
    minimum = minimum_continuous_spacing_m(config)
    if np.any(gaps < minimum - tolerance):
        raise ValueError("continuous positions violate minimum element spacing")
    if np.any(gaps <= 0.0):
        raise ValueError("continuous positions must be strictly ordered within each FA")
    return positions.copy()


def compute_continuous_switching_cost(
    previous_positions: Any, target_positions: Any, config: SystemConfig
) -> dict[str, Any]:
    previous = validate_continuous_positions(previous_positions, config)
    target = validate_continuous_positions(target_positions, config)
    displacement = np.abs(target - previous)
    max_distance = np.max(displacement, axis=1, initial=0.0)
    sum_distance = np.sum(displacement, axis=1)
    time_per_fa = max_distance / config.movement_speed
    energy_per_fa = config.movement_power * time_per_fa
    moved = displacement > max(config.epsilon, 1.0e-12 * config.wavelength)
    moved_active_per_fa = np.count_nonzero(moved, axis=1).astype(np.int64)
    moved_active_count = int(np.sum(moved_active_per_fa))
    moved_fa_count = int(np.count_nonzero(moved_active_per_fa))
    return {
        "displacement_meters": displacement,
        "sum_distance_per_fa": sum_distance,
        "max_distance_per_fa": max_distance,
        "total_distance": float(np.sum(sum_distance)),
        "max_distance": float(np.max(max_distance, initial=0.0)),
        "time_per_fa": time_per_fa,
        "energy_per_fa": energy_per_fa,
        "moved_fa_count": moved_fa_count,
        "moved_fa_fraction": float(moved_fa_count / max(config.num_fa, 1)),
        "moved_active_ports_per_fa": moved_active_per_fa,
        "moved_active_port_count": moved_active_count,
        "moved_active_port_fraction": float(
            moved_active_count / max(config.num_active_ports, 1)
        ),
        "move_distance_sum": float(np.sum(sum_distance)),
        "move_distance_max": float(np.max(max_distance, initial=0.0)),
        "candidate_spacing": None,
        "e_sw": float(np.sum(energy_per_fa)),
        "tau_sw": float(np.max(time_per_fa, initial=0.0)),
    }


def compute_continuous_switching_availability(
    previous_positions: Any, target_positions: Any, config: SystemConfig
) -> SwitchingAvailability:
    previous = validate_continuous_positions(previous_positions, config)
    target = validate_continuous_positions(target_positions, config)
    switching = compute_continuous_switching_cost(previous, target, config)
    displacement = switching["displacement_meters"]
    moving = displacement > max(config.epsilon, 1.0e-12 * config.wavelength)
    moving_mask = moving.reshape(-1)
    survivor_mask = ~moving_mask
    previous_coordinates = continuous_positions_to_coordinates(previous, config)
    post_coordinates = continuous_positions_to_coordinates(target, config)
    trajectories: list[SwitchingElementTrajectory] = []
    for fa_index in range(config.num_fa):
        for slot_index in range(config.num_active_ports_per_fa):
            flat_index = (
                fa_index * config.num_active_ports_per_fa + slot_index
            )
            distance = float(displacement[fa_index, slot_index])
            trajectories.append(
                SwitchingElementTrajectory(
                    fa_index=fa_index,
                    previous_slot=slot_index,
                    current_slot=slot_index,
                    previous_index=slot_index,
                    current_index=slot_index,
                    previous_flat_index=flat_index,
                    current_flat_index=flat_index,
                    movement_distance=distance,
                    completion_time=distance / float(config.movement_speed[fa_index]),
                )
            )
    return SwitchingAvailability(
        survivor_mask=survivor_mask,
        moving_mask=moving_mask,
        survivor_coordinates=previous_coordinates[survivor_mask],
        post_coordinates=post_coordinates,
        trajectories=trajectories,
        switching_time=float(switching["tau_sw"]),
        switching_energy=float(switching["e_sw"]),
    )


def continuous_track_length_m(config: SystemConfig) -> float:
    return float(config.fa_length_lambda * config.wavelength)


def continuous_free_length_m(config: SystemConfig) -> float:
    free_length = continuous_track_length_m(config) - (
        config.num_active_ports_per_fa - 1
    ) * minimum_continuous_spacing_m(config)
    if free_length <= 0.0:
        raise ValueError("continuous track has no free length after minimum spacing")
    return float(free_length)


def minimum_continuous_spacing_m(config: SystemConfig) -> float:
    return float(config.minimum_port_spacing_wavelengths * config.wavelength)


def _require_continuous_mode(config: SystemConfig) -> None:
    if config.port_position_mode != "continuous":
        raise ValueError("continuous position helper requires continuous port mode")
