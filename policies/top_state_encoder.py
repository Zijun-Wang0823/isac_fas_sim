from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from core.continuous_ports import (
    continuous_positions_to_feasible_normalized,
    continuous_track_length_m,
    validate_continuous_positions,
)
from core.ports import repair_or_raise_invalid_ports
from core.types import SystemConfig
from policies.top_port_manager import FORBIDDEN_TOP_STATE_KEYS


@dataclass
class EncodedTopState:
    features: np.ndarray
    user_summary: np.ndarray
    target_summary: np.ndarray
    scatterer_summary: np.ndarray
    fa_port_summary: np.ndarray
    fa_embeddings: np.ndarray
    current_positions_meters: np.ndarray | None
    current_feasible_positions_normalized: np.ndarray | None


class PermutationAwareTopStateEncoder:
    """Deterministic set-summary encoder for the large Layer-1 state.

    This is intentionally lightweight NumPy feature extraction rather than a
    trainable network. It gives the policy a scalable, permutation-aware input:
    user, target, scatterer, per-FA unordered port-set, and global histories are
    summarized separately before concatenation.
    """

    def __init__(self, config: SystemConfig) -> None:
        self.config = config

    def encode(self, state: dict[str, Any]) -> EncodedTopState:
        _assert_no_layer2_fields(state)

        user_features = _entity_features(
            state["user_positions"],
            state.get("user_velocities"),
            self.config.num_users,
            range_min=self.config.user_range_min_m,
            range_max=self.config.user_range_max_m,
            config=self.config,
            speed_ref=self.config.user_speed_max_mps,
        )
        target_features = _entity_features(
            state["object_positions"],
            state.get("object_velocities"),
            self.config.num_objects,
            range_min=self.config.object_range_min_m,
            range_max=self.config.object_range_max_m,
            config=self.config,
            speed_ref=self.config.target_speed_max_mps,
        )
        scatterer_features = _scatterer_features(state, self.config)
        if self.config.port_position_mode == "continuous":
            current_positions = validate_continuous_positions(
                state["current_positions_meters"], self.config
            )
            current_feasible = continuous_positions_to_feasible_normalized(
                current_positions, self.config
            )
            fa_embeddings = continuous_position_embeddings(
                current_positions, self.config
            )
        else:
            current_positions = None
            current_feasible = None
            fa_embeddings = port_set_embeddings(
                state["previous_port_indices"], self.config
            )

        user_summary = _summary(user_features)
        target_summary = _summary(target_features)
        scatterer_summary = _summary(scatterer_features)
        fa_port_summary = _summary(fa_embeddings)
        history = _history_features(state, self.config)
        features = np.concatenate(
            [
                user_summary,
                target_summary,
                scatterer_summary,
                fa_port_summary,
                history,
            ]
        ).astype(np.float32)
        return EncodedTopState(
            features=features,
            user_summary=user_summary.astype(np.float32),
            target_summary=target_summary.astype(np.float32),
            scatterer_summary=scatterer_summary.astype(np.float32),
            fa_port_summary=fa_port_summary.astype(np.float32),
            fa_embeddings=fa_embeddings.astype(np.float32),
            current_positions_meters=(
                None if current_positions is None else current_positions.copy()
            ),
            current_feasible_positions_normalized=(
                None if current_feasible is None else current_feasible.copy()
            ),
        )


def encode_top_state_setwise(state: dict[str, Any], config: SystemConfig) -> np.ndarray:
    return PermutationAwareTopStateEncoder(config).encode(state).features


def port_set_embeddings(port_indices: Any, config: SystemConfig) -> np.ndarray:
    ports = repair_or_raise_invalid_ports(port_indices, config)
    normalized = ports.astype(float) / max(config.num_candidate_ports - 1, 1)
    gaps = np.diff(normalized, axis=1)
    if gaps.shape[1] == 0:
        gap_mean = np.zeros((config.num_fa, 1), dtype=float)
        gap_std = np.zeros((config.num_fa, 1), dtype=float)
    else:
        gap_mean = np.mean(gaps, axis=1, keepdims=True)
        gap_std = np.std(gaps, axis=1, keepdims=True)
    fa_axis = (
        np.arange(config.num_fa, dtype=float)[:, None]
        / max(config.num_fa - 1, 1)
    )
    return np.concatenate(
        [
            np.mean(normalized, axis=1, keepdims=True),
            np.std(normalized, axis=1, keepdims=True),
            np.min(normalized, axis=1, keepdims=True),
            np.max(normalized, axis=1, keepdims=True),
            gap_mean,
            gap_std,
            fa_axis,
        ],
        axis=1,
    )


def continuous_position_embeddings(
    positions_meters: Any, config: SystemConfig
) -> np.ndarray:
    positions = validate_continuous_positions(positions_meters, config)
    normalized = positions / max(continuous_track_length_m(config), config.epsilon)
    gaps = np.diff(normalized, axis=1)
    if gaps.shape[1] == 0:
        gap_mean = np.zeros((config.num_fa, 1), dtype=float)
        gap_std = np.zeros((config.num_fa, 1), dtype=float)
    else:
        gap_mean = np.mean(gaps, axis=1, keepdims=True)
        gap_std = np.std(gaps, axis=1, keepdims=True)
    fa_axis = np.arange(config.num_fa, dtype=float)[:, None] / max(
        config.num_fa - 1, 1
    )
    return np.concatenate(
        [
            np.mean(normalized, axis=1, keepdims=True),
            np.std(normalized, axis=1, keepdims=True),
            np.min(normalized, axis=1, keepdims=True),
            np.max(normalized, axis=1, keepdims=True),
            gap_mean,
            gap_std,
            fa_axis,
            normalized,
            gaps,
        ],
        axis=1,
    )


def _entity_features(
    positions: Any,
    velocities: Any | None,
    expected_rows: int,
    *,
    range_min: float,
    range_max: float,
    config: SystemConfig,
    speed_ref: float,
) -> np.ndarray:
    pos = np.asarray(positions, dtype=float)
    if pos.shape != (expected_rows, 3):
        raise ValueError("entity positions have an invalid shape")
    if velocities is None:
        vel = np.zeros_like(pos)
    else:
        vel = np.asarray(velocities, dtype=float)
        if vel.shape != pos.shape:
            raise ValueError("entity velocities have an invalid shape")
    normalized_pos = _normalize_positions(
        pos, range_min=range_min, range_max=range_max, config=config
    )
    normalized_vel = np.clip(vel / max(float(speed_ref), config.epsilon), -1.0, 1.0)
    ranges = np.linalg.norm(normalized_pos, axis=1, keepdims=True) / np.sqrt(3.0)
    speeds = np.linalg.norm(normalized_vel, axis=1, keepdims=True) / np.sqrt(3.0)
    return np.concatenate([normalized_pos, normalized_vel, ranges, speeds], axis=1)


def _scatterer_features(state: dict[str, Any], config: SystemConfig) -> np.ndarray:
    positions = np.asarray(
        state.get("scene_scatterer_positions", np.zeros((0, 3))),
        dtype=float,
    )
    if positions.size == 0:
        return np.zeros((1, 6), dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("scene_scatterer_positions must have shape [J, 3]")
    real = np.asarray(
        state.get("scene_scatterer_coefficients_real", np.zeros(positions.shape[0])),
        dtype=float,
    )
    imag = np.asarray(
        state.get("scene_scatterer_coefficients_imag", np.zeros(positions.shape[0])),
        dtype=float,
    )
    if real.shape != (positions.shape[0],) or imag.shape != (positions.shape[0],):
        raise ValueError("scatterer coefficient features have invalid shape")
    magnitude = np.sqrt(real**2 + imag**2)
    coefficient_ref = max(float(np.max(magnitude, initial=0.0)), config.epsilon)
    normalized_positions = _normalize_positions(
        positions,
        range_min=min(config.user_range_min_m, config.object_range_min_m),
        range_max=max(config.user_range_max_m, config.object_range_max_m),
        config=config,
    )
    return np.column_stack(
        [
            normalized_positions,
            np.clip(real / coefficient_ref, -1.0, 1.0),
            np.clip(imag / coefficient_ref, -1.0, 1.0),
            np.clip(magnitude / coefficient_ref, 0.0, 1.0),
        ]
    )


def _summary(features: np.ndarray) -> np.ndarray:
    arr = np.asarray(features, dtype=float)
    if arr.ndim != 2:
        raise ValueError("features must be 2D")
    return np.concatenate(
        [
            np.mean(arr, axis=0),
            np.std(arr, axis=0),
            np.min(arr, axis=0),
            np.max(arr, axis=0),
        ]
    )


def _history_features(state: dict[str, Any], config: SystemConfig) -> np.ndarray:
    queue = np.clip(
        np.asarray(state["queue_lengths"], dtype=float)
        / max(config.queue_max_bits, config.epsilon),
        0.0,
        1.0,
    )
    rate_ref = np.maximum(config.scientific_rate_min, config.epsilon)
    rate = np.clip(np.asarray(state["rate_history"], dtype=float) / rate_ref, 0.0, 4.0)
    violation = np.clip(
        np.asarray(state["violation_history"], dtype=float) / rate_ref, 0.0, 4.0
    )
    sensing = np.asarray(state["sensing_schedule_count_history"], dtype=float)
    sensing_total = float(np.sum(np.maximum(sensing, 0.0)))
    sensing = (
        np.zeros_like(sensing)
        if sensing_total <= config.epsilon
        else np.maximum(sensing, 0.0) / sensing_total
    )
    switching_time_ref, switching_energy_ref = switching_normalization_references(config)
    scalars = np.asarray(
        [
            np.clip(
                float(state.get("e_sw_previous", 0.0)) / switching_energy_ref,
                0.0,
                1.0,
            ),
            np.clip(
                float(state.get("tau_sw_previous", 0.0)) / switching_time_ref,
                0.0,
                1.0,
            ),
            float(state.get("duration_previous", config.duration_min))
            / max(config.duration_max, 1),
        ],
        dtype=float,
    )
    return np.concatenate(
        [
            _summary(queue[:, None]),
            _summary(rate[:, None]),
            _summary(violation[:, None]),
            _summary(sensing[:, None]),
            scalars,
        ]
    )


def switching_normalization_references(config: SystemConfig) -> tuple[float, float]:
    track_length_m = float(config.fa_length_lambda * config.wavelength)
    minimum_speed = max(float(np.min(config.movement_speed)), config.epsilon)
    switching_time_ref = max(track_length_m / minimum_speed, config.epsilon)
    actuator_multiplier = (
        1.0
        if config.port_position_mode == "continuous"
        else float(config.num_active_ports_per_fa)
    )
    switching_energy_ref = max(
        float(
            np.sum(config.movement_power / config.movement_speed)
            * actuator_multiplier
            * track_length_m
        ),
        config.epsilon,
    )
    return switching_time_ref, switching_energy_ref


def top_observation_normalization_schema(config: SystemConfig) -> dict[str, Any]:
    switching_time_ref, switching_energy_ref = switching_normalization_references(config)
    schema = {
        "version": "layer1_physical_normalization_v1",
        "position_bounds": {
            "user_x_m": [config.user_range_min_m, config.user_range_max_m],
            "object_x_m": [config.object_range_min_m, config.object_range_max_m],
            "cross_range_m": [config.cross_range_min_m, config.cross_range_max_m],
            "height_m": [config.height_min_m, config.height_max_m],
        },
        "velocity_refs_mps": {
            "user": config.user_speed_max_mps,
            "target": config.target_speed_max_mps,
        },
        "rate_divisor_bps": config.scientific_rate_min.tolist(),
        "rate_clip": [0.0, 4.0],
        "violation_clip": [0.0, 4.0],
        "sensing_history": "nonnegative count divided by total count",
        "queue_divisor_bits": config.queue_max_bits,
        "switching_time_ref_s": switching_time_ref,
        "switching_energy_ref_j": switching_energy_ref,
        "duration_divisor": config.duration_max,
        "test_statistics_fitted": False,
    }
    if config.port_position_mode == "continuous":
        schema.update(
            {
                "version": "layer1_continuous_exact_placement_normalization_v2",
                "port_position_mode": "continuous",
                "position_divisor_m": continuous_track_length_m(config),
                "exact_ordered_positions_per_fa": config.num_active_ports_per_fa,
                "exact_ordered_gaps_per_fa": max(
                    config.num_active_ports_per_fa - 1, 0
                ),
                "minimum_spacing_m": (
                    config.minimum_port_spacing_wavelengths * config.wavelength
                ),
            }
        )
    else:
        schema["port_index_divisor"] = config.num_candidate_ports - 1
    return schema


def _normalize_positions(
    positions: np.ndarray,
    *,
    range_min: float,
    range_max: float,
    config: SystemConfig,
) -> np.ndarray:
    lower = np.asarray(
        [range_min, config.cross_range_min_m, config.height_min_m], dtype=float
    )
    upper = np.asarray(
        [range_max, config.cross_range_max_m, config.height_max_m], dtype=float
    )
    return np.clip((positions - lower) / np.maximum(upper - lower, config.epsilon), 0.0, 1.0)


def _assert_no_layer2_fields(state: dict[str, Any]) -> None:
    forbidden = FORBIDDEN_TOP_STATE_KEYS.intersection(state)
    forbidden.update(
        key
        for key in state
        if any(
            token in key.lower()
            for token in ("csi", "channel", "gap", "codeword", "ttd", "rf_chain")
        )
    )
    if forbidden:
        raise ValueError(f"top state contains Layer-2/selected-placement fields: {forbidden}")
