from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields
from typing import Any

import numpy as np


LIGHT_SPEED = 299_792_458.0


def _array(value: Any, dtype: np.dtype | type) -> np.ndarray:
    return np.asarray(value, dtype=dtype)


def _require_shape(name: str, value: np.ndarray, shape: tuple[int, ...]) -> None:
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}")


def _broadcast_vector(name: str, value: Any, length: int) -> np.ndarray:
    arr = _array(value, float)
    if arr.ndim == 0:
        arr = np.full(length, float(arr))
    elif arr.ndim == 1 and arr.shape != (length,) and arr.size > 0:
        if np.allclose(arr, arr[0]):
            arr = np.full(length, float(arr[0]))
    _require_shape(name, arr, (length,))
    return arr


def _broadcast_sensing_noise(value: Any, num_objects: int, num_rb: int) -> np.ndarray:
    arr = _array(value, float)
    if arr.ndim == 0:
        arr = np.full((num_objects, num_rb), float(arr))
    elif arr.ndim == 1 and arr.shape == (num_objects,):
        arr = np.repeat(arr[:, None], num_rb, axis=1)
    _require_shape("noise_power_sensing", arr, (num_objects, num_rb))
    return arr


def _duration_choices(value: Any, duration_min: int, duration_max: int) -> tuple[int, ...]:
    if value is None:
        choices = tuple(range(int(duration_min), int(duration_max) + 1))
    else:
        arr = np.asarray(value, dtype=np.int64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("duration choices must be a nonempty 1D array")
        choices = tuple(int(x) for x in arr)
    if any(choice <= 0 for choice in choices):
        raise ValueError("duration choices must be positive")
    if len(set(choices)) != len(choices):
        raise ValueError("duration choices must be unique")
    return tuple(sorted(choices))


def _ensure_finite(name: str, value: np.ndarray) -> None:
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must contain only finite values")


def _require_valid_port_indices(
    name: str, value: np.ndarray, config: "SystemConfig"
) -> None:
    if np.any(value < 0) or np.any(value >= config.num_candidate_ports):
        raise ValueError(f"{name} contains out-of-range candidate indices")
    for fa_idx, row in enumerate(value):
        if np.unique(row).size != row.size:
            raise ValueError(f"{name} for FA {fa_idx} contains repeated indices")


@dataclass(frozen=True)
class SystemConfig:
    num_rb: int
    num_users: int
    num_objects: int
    num_fa: int
    num_candidate_ports: int
    num_active_ports_per_fa: int
    num_active_ports: int
    num_rf_chains: int
    rb_frequencies: np.ndarray
    rb_bandwidth: float
    p_max: float
    duration_min: int
    duration_max: int
    fa_length_lambda: float
    wavelength: float
    movement_speed: np.ndarray
    movement_power: np.ndarray
    data_time: float
    pilot_time: float
    noise_power_comm: np.ndarray
    noise_power_sensing: np.ndarray
    g_max: int
    u_max: int
    reference_power: float
    reward_lambda_rate: float
    reward_lambda_switch_power: float
    reward_lambda_switch_delay: float
    epsilon: float
    random_seed: int = 1
    traffic_arrival_lambda: Any = 0.0
    packet_size_bits: float = 12000.0
    queue_max_bits: float = 1.0e7
    initial_queue_bits: Any = 0.0
    reward_lambda_queue: float = 0.02
    port_position_mode: str = "discrete"
    minimum_port_spacing_wavelengths: float = 0.0
    path_gain_mode: str = "deterministic"
    reward_sensing_weight: float = 1.0
    reward_rate_weight: float = 5.0
    reward_queue_weight: float = 0.1
    reward_move_time_weight: float = 0.0
    reward_move_energy_weight: float = 0.1
    reward_sensing_ref: float = 1.0
    reward_queue_ref: Any = None
    reward_move_energy_ref: float = 1.0
    reward_eps: float = 1.0e-9
    top_explore_move_prob_initial: float = 0.5
    top_explore_move_prob_final: float = 0.05
    top_explore_decay: float = 0.995
    top_explore_warmup_steps: int = 1000
    top_entropy_weight_initial: float = 0.01
    top_entropy_weight_final: float = 0.001
    top_entropy_decay: float = 0.995
    top_use_stay_baseline_advantage: bool = True
    top_allow_stay_as_winner_after_warmup: bool = True
    fast_reward_sensing_weight: float = 1.0
    fast_reward_rate_weight: float = 5.0
    fast_reward_queue_weight: float = 0.1
    fast_reward_slack_weight: float = 1.0
    fast_reward_sensing_ref: float = 1.0
    fast_reward_slack_ref: float = 1.0
    fast_reward_eps: float = 1.0e-9
    sensing_objective_mode: str = "weighted_sum_illumination"
    sensing_min_weight: float = 1.0
    sensing_mean_weight: float = 0.05
    sensing_reference_epsilon: float = 1.0e-12
    sensing_require_all_objects: bool = False
    sensing_fixed_reference_geometry: str = "full_aperture_uniform"
    sensing_fixed_reference_analog_mode: str = "frozen_a2"
    sensing_fixed_reference_epsilon: float = 1.0e-12
    sensing_absolute_min_weight: float = 1.0
    sensing_absolute_mean_weight: float = 0.05
    sensing_absolute_secondary_cap: float = 1.0
    sensing_relative_fairness_ratio: float = 0.95
    sensing_relative_fairness_penalty_weight: float = 0.05
    sensing_absolute_floor_enabled: bool = True
    sensing_absolute_floor: float | None = None
    sensing_absolute_floor_lock_tolerance: float = 1.0e-8
    sensing_absolute_floor_penalty_weight: float = 1.0
    carrier_frequency: float | None = None
    total_bandwidth: float | None = None
    fa_spacing_wavelengths: float = 1.0
    num_scene_scatterers: int = 0
    comm_paths_per_link: int = 1
    sensing_paths_per_link: int = 1
    user_range_min_m: float = 8.0
    user_range_max_m: float = 80.0
    object_range_min_m: float = 6.0
    object_range_max_m: float = 65.0
    cross_range_min_m: float = -25.0
    cross_range_max_m: float = 25.0
    height_min_m: float = 1.0
    height_max_m: float = 5.0
    user_speed_max_mps: float = 1.2
    target_speed_max_mps: float = 0.5
    max_moved_fas_per_epoch: int = 32
    max_moved_active_ports_per_fa: int = 4
    top_move_deltas: Any = (-8, -4, -2, -1, 1, 2, 4, 8)
    fd_backend: str = "sdp"
    reduced_fd_max_dimension: int = 24
    reduced_fd_solver: str = "CLARABEL"
    reduced_fd_warm_start: bool = True
    reduced_fd_allow_power_lp_fallback: bool = False
    dense_gram_max_active_ports: int = 256
    switching_service_mode: str = "global_blackout"
    switching_phase_scheduler_mode: str = "current_layer2_policy"
    switching_phase_data_fraction: Any = None
    switching_phase_reoptimize_fd: bool = True
    switching_phase_use_survivor_array: bool = True
    progressive_activation_enabled: bool = False
    make_before_break_enabled: bool = False
    temporary_extra_active_ports_per_fa: int = 0
    top_reward_from_raw_wallclock_metrics: bool = False
    top_reward_sensing_weight: Any = None
    top_reward_rate_weight: Any = None
    top_reward_queue_weight: Any = None
    top_reward_slack_weight: float = 1.0
    top_sensing_ref: Any = None
    top_slack_ref: float = 1.0
    top_duration_choices: Any = None
    diagnostic_duration_choices: Any = None
    duration_channel_corr_min: float = 0.80
    duration_max_displacement_range_fraction: float = 0.05
    duration_validity_mode: str = "hard_system_constraints_only"
    hbf_architecture: str = "per_fa_subarray"
    hbf_fas_per_cluster: int = 1
    hbf_rf_chains_per_cluster: int = 1
    hbf_num_rf_chains: int | None = None
    hbf_elements_per_ttd: int = 2
    hbf_ttd_enabled: bool = False
    hbf_ttd_grouping: str = "sorted_physical_position"
    hbf_group_to_rf_assignment: str = "dynamic_objective_minimizing"
    hbf_phase_shifter_per_element: bool = True
    hbf_ttd_max_delay_s: float = 2.0e-9
    hbf_ttd_resolution_s: float = 25.0e-12
    hbf_phase_resolution_bits: int = 0
    hbf_max_iterations: int = 12
    hbf_convergence_tolerance: float = 1.0e-6
    hbf_num_initializations: int = 3
    hbf_assignment_update_period: int = 1
    hbf_allow_empty_rf_chains: bool = False
    hbf_power_match_tolerance: float = 1.0e-5
    fd_codeword_energy_threshold: float = 0.99
    layer2_gap_input_mode: str = "predecision"
    layer2_gap_feature_version: str = "fd_hbf_gap_v1"
    scientific_gamma_min: float = 0.02
    scientific_rate_min: Any = 1.0e6
    experiment_mode: str = "scientific"
    accepted_fd_statuses: Any = ("optimal", "optimal_inaccurate", "large_array_power_optimized")
    gain_loss_db_max: float = 60.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SystemConfig":
        field_map = {field.name: field for field in fields(cls)}
        raw = dict(data)
        aliases = {
            "reward_rate_weight": "reward_lambda_rate",
            "reward_queue_weight": "reward_lambda_queue",
            "reward_move_time_weight": "reward_lambda_switch_delay",
            "reward_move_energy_weight": "reward_lambda_switch_power",
            "fa_length_lambda": "fas_track_length_wavelengths",
            "g_max": "max_comm_users_per_rb",
            "u_max": "max_sensing_objects_per_rb",
            "top_explore_move_prob_initial": "top_move_explore_initial",
            "top_explore_move_prob_final": "top_move_explore_final",
        }
        for canonical, legacy in aliases.items():
            if canonical not in raw and legacy in raw:
                raw[canonical] = raw[legacy]
            if legacy not in raw and canonical in raw:
                raw[legacy] = raw[canonical]
        if "wavelength" not in raw and raw.get("carrier_frequency") is not None:
            raw["wavelength"] = LIGHT_SPEED / float(raw["carrier_frequency"])
        if "rb_bandwidth" not in raw and raw.get("total_bandwidth") is not None:
            raw["rb_bandwidth"] = float(raw["total_bandwidth"]) / int(raw["num_rb"])
        if "rb_frequencies" not in raw and {
            "carrier_frequency",
            "total_bandwidth",
            "num_rb",
        }.issubset(raw):
            num_rb = int(raw["num_rb"])
            carrier = float(raw["carrier_frequency"])
            bandwidth = float(raw["total_bandwidth"])
            raw["rb_frequencies"] = [
                carrier + (b - (num_rb - 1) / 2.0) * bandwidth / num_rb
                for b in range(num_rb)
            ]
        required = {
            name
            for name, field in field_map.items()
            if field.default is MISSING and field.default_factory is MISSING
        }
        missing = sorted(required.difference(raw))
        if missing:
            raise ValueError(f"Missing required config fields: {missing}")
        kwargs = {name: raw[name] for name in field_map if name in raw}
        return cls(**kwargs)

    def __post_init__(self) -> None:
        port_position_mode = str(self.port_position_mode).strip().lower()
        if port_position_mode not in {"discrete", "continuous"}:
            raise ValueError("port_position_mode must be discrete or continuous")
        object.__setattr__(self, "port_position_mode", port_position_mode)
        sensing_objective_mode = str(self.sensing_objective_mode).strip().lower()
        if sensing_objective_mode not in {
            "weighted_sum_illumination",
            "normalized_object_min_mean_illumination",
            "fixed_reference_fair_absolute_illumination",
        }:
            raise ValueError("unknown sensing_objective_mode")
        object.__setattr__(self, "sensing_objective_mode", sensing_objective_mode)
        object.__setattr__(
            self, "sensing_require_all_objects", bool(self.sensing_require_all_objects)
        )
        fixed_geometry = str(self.sensing_fixed_reference_geometry).strip().lower()
        if fixed_geometry != "full_aperture_uniform":
            raise ValueError(
                "sensing_fixed_reference_geometry must be full_aperture_uniform"
            )
        object.__setattr__(
            self, "sensing_fixed_reference_geometry", fixed_geometry
        )
        fixed_analog = str(self.sensing_fixed_reference_analog_mode).strip().lower()
        if fixed_analog != "frozen_a2":
            raise ValueError(
                "sensing_fixed_reference_analog_mode must be frozen_a2"
            )
        object.__setattr__(
            self, "sensing_fixed_reference_analog_mode", fixed_analog
        )
        object.__setattr__(
            self,
            "sensing_absolute_floor_enabled",
            bool(self.sensing_absolute_floor_enabled),
        )

        positive_ints = {
            "num_rb": self.num_rb,
            "num_users": self.num_users,
            "num_objects": self.num_objects,
            "num_fa": self.num_fa,
            "num_active_ports_per_fa": self.num_active_ports_per_fa,
            "num_active_ports": self.num_active_ports,
            "num_rf_chains": self.num_rf_chains,
            "duration_min": self.duration_min,
            "duration_max": self.duration_max,
            "g_max": self.g_max,
            "u_max": self.u_max,
            "comm_paths_per_link": self.comm_paths_per_link,
            "sensing_paths_per_link": self.sensing_paths_per_link,
            "max_moved_fas_per_epoch": self.max_moved_fas_per_epoch,
            "max_moved_active_ports_per_fa": self.max_moved_active_ports_per_fa,
            "reduced_fd_max_dimension": self.reduced_fd_max_dimension,
            "dense_gram_max_active_ports": self.dense_gram_max_active_ports,
        }
        for name, value in positive_ints.items():
            if int(value) != value or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        if int(self.num_candidate_ports) != self.num_candidate_ports:
            raise ValueError("num_candidate_ports must be an integer")
        if port_position_mode == "discrete" and int(self.num_candidate_ports) <= 0:
            raise ValueError("num_candidate_ports must be positive in discrete mode")
        if port_position_mode == "continuous" and int(self.num_candidate_ports) != 0:
            raise ValueError("continuous mode requires num_candidate_ports = 0")
        object.__setattr__(self, "num_candidate_ports", int(self.num_candidate_ports))
        if int(self.num_scene_scatterers) != self.num_scene_scatterers:
            raise ValueError("num_scene_scatterers must be an integer")
        if int(self.num_scene_scatterers) < 0:
            raise ValueError("num_scene_scatterers must be nonnegative")
        object.__setattr__(self, "num_scene_scatterers", int(self.num_scene_scatterers))

        expected_active_ports = self.num_fa * self.num_active_ports_per_fa
        if self.num_active_ports != expected_active_ports:
            raise ValueError(
                "num_active_ports must equal num_fa * num_active_ports_per_fa"
            )
        if (
            port_position_mode == "discrete"
            and self.num_active_ports_per_fa > self.num_candidate_ports
        ):
            raise ValueError(
                "num_active_ports_per_fa cannot exceed num_candidate_ports"
            )
        if self.duration_min > self.duration_max:
            raise ValueError("duration_min must be <= duration_max")
        if self.g_max > self.num_users:
            raise ValueError("g_max cannot exceed num_users")
        if self.u_max > self.num_objects:
            raise ValueError("u_max cannot exceed num_objects")
        if self.num_rf_chains > self.num_active_ports:
            raise ValueError("num_rf_chains cannot exceed num_active_ports")
        object.__setattr__(
            self,
            "max_moved_fas_per_epoch",
            min(self.max_moved_fas_per_epoch, self.num_fa),
        )
        object.__setattr__(
            self,
            "max_moved_active_ports_per_fa",
            min(self.max_moved_active_ports_per_fa, self.num_active_ports_per_fa),
        )
        object.__setattr__(
            self,
            "reduced_fd_max_dimension",
            min(self.reduced_fd_max_dimension, self.num_active_ports),
        )

        rb_frequencies = _array(self.rb_frequencies, float)
        _require_shape("rb_frequencies", rb_frequencies, (self.num_rb,))
        if self.num_rb > 1 and np.unique(rb_frequencies).size != self.num_rb:
            raise ValueError("rb_frequencies must be distinct")
        movement_speed = _broadcast_vector(
            "movement_speed", self.movement_speed, self.num_fa
        )
        movement_power = _broadcast_vector(
            "movement_power", self.movement_power, self.num_fa
        )
        noise_power_comm = _broadcast_vector(
            "noise_power_comm", self.noise_power_comm, self.num_users
        )
        noise_power_sensing = _broadcast_sensing_noise(
            self.noise_power_sensing, self.num_objects, self.num_rb
        )
        traffic_arrival_lambda = _broadcast_vector(
            "traffic_arrival_lambda", self.traffic_arrival_lambda, self.num_users
        )
        initial_queue_bits = _broadcast_vector(
            "initial_queue_bits", self.initial_queue_bits, self.num_users
        )

        numeric_arrays = {
            "rb_frequencies": rb_frequencies,
            "movement_speed": movement_speed,
            "movement_power": movement_power,
            "noise_power_comm": noise_power_comm,
            "noise_power_sensing": noise_power_sensing,
            "traffic_arrival_lambda": traffic_arrival_lambda,
            "initial_queue_bits": initial_queue_bits,
        }
        for name, arr in numeric_arrays.items():
            _ensure_finite(name, arr)
        for name, arr in {
            "movement_speed": movement_speed,
            "noise_power_comm": noise_power_comm,
            "noise_power_sensing": noise_power_sensing,
        }.items():
            if np.any(arr <= 0):
                raise ValueError(f"{name} must be positive")
        if np.any(movement_power < 0):
            raise ValueError("movement_power must be nonnegative")
        if np.any(traffic_arrival_lambda < 0):
            raise ValueError("traffic_arrival_lambda must be nonnegative")
        if np.any(initial_queue_bits < 0):
            raise ValueError("initial_queue_bits must be nonnegative")

        positive_scalars = {
            "rb_bandwidth": self.rb_bandwidth,
            "p_max": self.p_max,
            "fa_length_lambda": self.fa_length_lambda,
            "wavelength": self.wavelength,
            "fa_spacing_wavelengths": self.fa_spacing_wavelengths,
            "data_time": self.data_time,
            "pilot_time": self.pilot_time,
            "reference_power": self.reference_power,
            "epsilon": self.epsilon,
            "packet_size_bits": self.packet_size_bits,
            "queue_max_bits": self.queue_max_bits,
            "reward_sensing_ref": self.reward_sensing_ref,
            "reward_move_energy_ref": self.reward_move_energy_ref,
            "reward_eps": self.reward_eps,
            "fast_reward_sensing_ref": self.fast_reward_sensing_ref,
            "fast_reward_slack_ref": self.fast_reward_slack_ref,
            "fast_reward_eps": self.fast_reward_eps,
            "sensing_reference_epsilon": self.sensing_reference_epsilon,
            "sensing_fixed_reference_epsilon": (
                self.sensing_fixed_reference_epsilon
            ),
            "sensing_absolute_floor_lock_tolerance": (
                self.sensing_absolute_floor_lock_tolerance
            ),
            "sensing_absolute_secondary_cap": (
                self.sensing_absolute_secondary_cap
            ),
            "user_speed_max_mps": self.user_speed_max_mps,
            "target_speed_max_mps": self.target_speed_max_mps,
        }
        for name, value in positive_scalars.items():
            if not np.isfinite(value) or float(value) <= 0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, float(value))
        minimum_spacing = float(self.minimum_port_spacing_wavelengths)
        if not np.isfinite(minimum_spacing) or minimum_spacing < 0.0:
            raise ValueError(
                "minimum_port_spacing_wavelengths must be finite and nonnegative"
            )
        if port_position_mode == "continuous":
            if minimum_spacing <= 0.0:
                raise ValueError(
                    "continuous mode requires positive minimum_port_spacing_wavelengths"
                )
            required_track = (
                self.num_active_ports_per_fa - 1
            ) * minimum_spacing
            if self.fa_length_lambda + self.epsilon < required_track:
                raise ValueError(
                    "continuous track is too short for the required minimum spacing"
                )
        object.__setattr__(
            self, "minimum_port_spacing_wavelengths", minimum_spacing
        )
        if self.carrier_frequency is None:
            object.__setattr__(self, "carrier_frequency", float(np.mean(rb_frequencies)))
        else:
            value = float(self.carrier_frequency)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError("carrier_frequency must be positive and finite")
            object.__setattr__(self, "carrier_frequency", value)
        if self.total_bandwidth is None:
            if self.num_rb > 1:
                inferred_spacing = float(np.mean(np.diff(np.sort(rb_frequencies))))
                object.__setattr__(self, "total_bandwidth", inferred_spacing * self.num_rb)
            else:
                object.__setattr__(self, "total_bandwidth", float(self.rb_bandwidth))
        else:
            value = float(self.total_bandwidth)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError("total_bandwidth must be positive and finite")
            object.__setattr__(self, "total_bandwidth", value)

        reward_queue_ref = (
            self.queue_max_bits if self.reward_queue_ref is None else self.reward_queue_ref
        )
        if not np.isfinite(reward_queue_ref) or float(reward_queue_ref) <= 0:
            raise ValueError("reward_queue_ref must be positive and finite")
        object.__setattr__(self, "reward_queue_ref", float(reward_queue_ref))

        for name in (
            "reward_lambda_rate",
            "reward_lambda_switch_power",
            "reward_lambda_switch_delay",
            "reward_lambda_queue",
            "reward_sensing_weight",
            "reward_rate_weight",
            "reward_queue_weight",
            "reward_move_time_weight",
            "reward_move_energy_weight",
            "fast_reward_sensing_weight",
            "fast_reward_rate_weight",
            "fast_reward_queue_weight",
            "fast_reward_slack_weight",
            "top_reward_slack_weight",
            "sensing_min_weight",
            "sensing_mean_weight",
            "sensing_absolute_min_weight",
            "sensing_absolute_mean_weight",
            "sensing_absolute_floor_penalty_weight",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        if self.sensing_min_weight + self.sensing_mean_weight <= 0.0:
            raise ValueError("at least one sensing objective weight must be positive")
        if (
            self.sensing_absolute_min_weight
            + self.sensing_absolute_mean_weight
            <= 0.0
        ):
            raise ValueError(
                "at least one absolute sensing objective weight must be positive"
            )
        secondary_cap = float(self.sensing_absolute_secondary_cap)
        if not np.isfinite(secondary_cap) or secondary_cap <= 0.0:
            raise ValueError(
                "sensing_absolute_secondary_cap must be positive and finite"
            )
        object.__setattr__(
            self, "sensing_absolute_secondary_cap", secondary_cap
        )
        fairness = float(self.sensing_relative_fairness_ratio)
        if not np.isfinite(fairness) or fairness <= 0.0 or fairness > 1.0:
            raise ValueError(
                "sensing_relative_fairness_ratio must lie in (0, 1]"
            )
        object.__setattr__(self, "sensing_relative_fairness_ratio", fairness)
        fairness_penalty = float(
            self.sensing_relative_fairness_penalty_weight
        )
        if (
            not np.isfinite(fairness_penalty)
            or fairness_penalty != 0.05
        ):
            raise ValueError(
                "sensing_relative_fairness_penalty_weight must equal 0.05"
            )
        object.__setattr__(
            self,
            "sensing_relative_fairness_penalty_weight",
            fairness_penalty,
        )
        floor = self.sensing_absolute_floor
        if floor is not None:
            floor = float(floor)
            if not np.isfinite(floor) or floor < 0.0:
                raise ValueError(
                    "sensing_absolute_floor must be finite and nonnegative"
                )
        object.__setattr__(self, "sensing_absolute_floor", floor)

        for name, default in {
            "top_reward_sensing_weight": self.reward_sensing_weight,
            "top_reward_rate_weight": self.reward_rate_weight,
            "top_reward_queue_weight": self.reward_queue_weight,
            "top_sensing_ref": self.reward_sensing_ref,
        }.items():
            value = default if getattr(self, name) is None else getattr(self, name)
            value = float(value)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            if name.endswith("_ref") and value <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        top_slack_ref = float(self.top_slack_ref)
        if not np.isfinite(top_slack_ref) or top_slack_ref <= 0.0:
            raise ValueError("top_slack_ref must be positive and finite")
        object.__setattr__(self, "top_slack_ref", top_slack_ref)

        for name in (
            "top_explore_move_prob_initial",
            "top_explore_move_prob_final",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
            object.__setattr__(self, name, value)
        for name in ("top_explore_decay", "top_entropy_decay"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
            object.__setattr__(self, name, value)
        for name in ("top_entropy_weight_initial", "top_entropy_weight_final"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        if int(self.top_explore_warmup_steps) != self.top_explore_warmup_steps:
            raise ValueError("top_explore_warmup_steps must be an integer")
        if int(self.top_explore_warmup_steps) < 0:
            raise ValueError("top_explore_warmup_steps must be nonnegative")
        object.__setattr__(
            self, "top_explore_warmup_steps", int(self.top_explore_warmup_steps)
        )
        object.__setattr__(
            self,
            "top_use_stay_baseline_advantage",
            bool(self.top_use_stay_baseline_advantage),
        )
        object.__setattr__(
            self,
            "top_allow_stay_as_winner_after_warmup",
            bool(self.top_allow_stay_as_winner_after_warmup),
        )

        object.__setattr__(self, "rb_frequencies", rb_frequencies)
        object.__setattr__(self, "movement_speed", movement_speed)
        object.__setattr__(self, "movement_power", movement_power)
        object.__setattr__(self, "noise_power_comm", noise_power_comm)
        object.__setattr__(self, "noise_power_sensing", noise_power_sensing)
        object.__setattr__(self, "traffic_arrival_lambda", traffic_arrival_lambda)
        object.__setattr__(self, "initial_queue_bits", initial_queue_bits)
        object.__setattr__(self, "random_seed", int(self.random_seed))
        path_gain_mode = str(self.path_gain_mode).strip().lower()
        if path_gain_mode not in {"deterministic", "random"}:
            raise ValueError(
                "path_gain_mode must be either 'deterministic' or 'random'"
            )
        object.__setattr__(self, "path_gain_mode", path_gain_mode)
        fd_backend = str(self.fd_backend).strip().lower()
        if fd_backend not in {"sdp", "large_array", "large_array_reduced_sdp"}:
            raise ValueError(
                "fd_backend must be 'sdp', 'large_array', or 'large_array_reduced_sdp'"
            )
        object.__setattr__(self, "fd_backend", fd_backend)
        switching_service_mode = str(self.switching_service_mode).strip().lower()
        valid_switching_modes = {
            "global_blackout",
            "partial_service_survivors",
            "progressive_activation",
            "make_before_break",
        }
        if switching_service_mode not in valid_switching_modes:
            raise ValueError(
                "switching_service_mode must be one of "
                f"{sorted(valid_switching_modes)}"
            )
        object.__setattr__(self, "switching_service_mode", switching_service_mode)
        object.__setattr__(
            self,
            "progressive_activation_enabled",
            bool(self.progressive_activation_enabled),
        )
        object.__setattr__(
            self,
            "make_before_break_enabled",
            bool(self.make_before_break_enabled),
        )
        if switching_service_mode == "progressive_activation" and not self.progressive_activation_enabled:
            raise ValueError(
                "progressive_activation mode requires progressive_activation_enabled"
            )
        if int(self.temporary_extra_active_ports_per_fa) != self.temporary_extra_active_ports_per_fa:
            raise ValueError("temporary_extra_active_ports_per_fa must be an integer")
        if int(self.temporary_extra_active_ports_per_fa) < 0:
            raise ValueError("temporary_extra_active_ports_per_fa must be nonnegative")
        object.__setattr__(
            self,
            "temporary_extra_active_ports_per_fa",
            int(self.temporary_extra_active_ports_per_fa),
        )
        if switching_service_mode == "make_before_break":
            if not self.make_before_break_enabled:
                raise ValueError("make_before_break mode requires make_before_break_enabled")
            if self.temporary_extra_active_ports_per_fa <= 0:
                raise ValueError(
                    "make_before_break requires temporary_extra_active_ports_per_fa > 0"
                )
        scheduler_mode = str(self.switching_phase_scheduler_mode).strip().lower()
        if scheduler_mode not in {
            "current_layer2_policy",
            "fixed_reference_schedule",
            "adaptive_latest_csi",
            "fixed_initial_schedule",
        }:
            raise ValueError(
                "switching_phase_scheduler_mode must select adaptive latest CSI "
                "or a fixed initial/reference schedule"
            )
        object.__setattr__(self, "switching_phase_scheduler_mode", scheduler_mode)
        if self.switching_phase_data_fraction is None:
            switching_phase_data_fraction = self.data_time / (
                self.pilot_time + self.data_time
            )
        else:
            switching_phase_data_fraction = float(self.switching_phase_data_fraction)
        if (
            not np.isfinite(switching_phase_data_fraction)
            or switching_phase_data_fraction < 0.0
            or switching_phase_data_fraction > 1.0
        ):
            raise ValueError("switching_phase_data_fraction must be in [0, 1]")
        object.__setattr__(
            self,
            "switching_phase_data_fraction",
            float(switching_phase_data_fraction),
        )
        object.__setattr__(
            self,
            "switching_phase_reoptimize_fd",
            bool(self.switching_phase_reoptimize_fd),
        )
        object.__setattr__(
            self,
            "switching_phase_use_survivor_array",
            bool(self.switching_phase_use_survivor_array),
        )
        object.__setattr__(
            self,
            "top_reward_from_raw_wallclock_metrics",
            bool(self.top_reward_from_raw_wallclock_metrics),
        )
        top_duration_choices = _duration_choices(
            self.top_duration_choices, self.duration_min, self.duration_max
        )
        if (
            min(top_duration_choices) < self.duration_min
            or max(top_duration_choices) > self.duration_max
        ):
            raise ValueError(
                "top_duration_choices must lie within duration_min and duration_max"
            )
        diagnostic_duration_choices = _duration_choices(
            self.diagnostic_duration_choices,
            self.duration_min,
            max(self.duration_max, max(top_duration_choices)),
        )
        if not set(top_duration_choices).issubset(set(diagnostic_duration_choices)):
            diagnostic_duration_choices = tuple(
                sorted(set(diagnostic_duration_choices).union(top_duration_choices))
            )
        object.__setattr__(self, "top_duration_choices", top_duration_choices)
        object.__setattr__(
            self,
            "diagnostic_duration_choices",
            diagnostic_duration_choices,
        )
        for name in (
            "duration_channel_corr_min",
            "duration_max_displacement_range_fraction",
            "fd_codeword_energy_threshold",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
            object.__setattr__(self, name, value)
        duration_validity_mode = str(self.duration_validity_mode).strip().lower()
        if duration_validity_mode != "hard_system_constraints_only":
            raise ValueError("duration_validity_mode must be hard_system_constraints_only")
        object.__setattr__(self, "duration_validity_mode", duration_validity_mode)
        hbf_architecture = str(self.hbf_architecture).strip().lower()
        allowed_hbf_architectures = {
            "per_fa_subarray",
            "legacy_fixed_ps",
            "optimized_ps",
            "grouped_ttd",
            "fully_connected_upper_bound",
        }
        if hbf_architecture not in allowed_hbf_architectures:
            raise ValueError(
                "hbf_architecture must be legacy_fixed_ps, optimized_ps, "
                "grouped_ttd, fully_connected_upper_bound, or the deprecated "
                "per_fa_subarray alias"
            )
        object.__setattr__(self, "hbf_architecture", hbf_architecture)
        for name in (
            "hbf_fas_per_cluster",
            "hbf_rf_chains_per_cluster",
            "hbf_elements_per_ttd",
            "hbf_max_iterations",
            "hbf_num_initializations",
            "hbf_assignment_update_period",
        ):
            value = getattr(self, name)
            if int(value) != value or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        phase_bits = int(self.hbf_phase_resolution_bits)
        if phase_bits != self.hbf_phase_resolution_bits or phase_bits < 0:
            raise ValueError("hbf_phase_resolution_bits must be a nonnegative integer")
        object.__setattr__(self, "hbf_phase_resolution_bits", phase_bits)
        if self.num_fa % self.hbf_fas_per_cluster != 0:
            raise ValueError("hbf_fas_per_cluster must divide num_fa")
        if self.hbf_rf_chains_per_cluster > self.hbf_fas_per_cluster and hbf_architecture != "fully_connected_upper_bound":
            raise ValueError(
                "hbf_rf_chains_per_cluster cannot exceed hbf_fas_per_cluster "
                "for a primary partially connected architecture"
            )
        derived_rf = (
            self.num_fa // self.hbf_fas_per_cluster
        ) * self.hbf_rf_chains_per_cluster
        canonical_rf = self.num_rf_chains if self.hbf_num_rf_chains is None else int(self.hbf_num_rf_chains)
        if hbf_architecture in {"optimized_ps", "grouped_ttd"}:
            if canonical_rf != derived_rf or self.num_rf_chains != derived_rf:
                raise ValueError(
                    "RF-chain fields conflict with architecture-derived count: "
                    f"expected {derived_rf}"
                )
        elif self.hbf_num_rf_chains is not None and canonical_rf != self.num_rf_chains:
            raise ValueError("legacy and canonical RF-chain fields conflict")
        object.__setattr__(
            self,
            "hbf_num_rf_chains",
            canonical_rf
            if hbf_architecture in {"optimized_ps", "grouped_ttd"}
            or self.hbf_num_rf_chains is not None
            else None,
        )
        ttd_enabled = bool(self.hbf_ttd_enabled or hbf_architecture == "grouped_ttd")
        object.__setattr__(self, "hbf_ttd_enabled", ttd_enabled)
        if ttd_enabled:
            if self.hbf_elements_per_ttd not in {2, 4}:
                raise ValueError("hbf_elements_per_ttd must be 2 or 4")
            if self.num_active_ports_per_fa % self.hbf_elements_per_ttd != 0:
                raise ValueError(
                    "hbf_elements_per_ttd must divide num_active_ports_per_fa"
                )
        grouping = str(self.hbf_ttd_grouping).strip().lower()
        if grouping not in {"sorted_physical_position", "delay_similarity"}:
            raise ValueError(
                "hbf_ttd_grouping must be sorted_physical_position or delay_similarity"
            )
        object.__setattr__(self, "hbf_ttd_grouping", grouping)
        assignment = str(self.hbf_group_to_rf_assignment).strip().lower()
        if assignment not in {"fixed_round_robin", "dynamic_objective_minimizing"}:
            raise ValueError(
                "hbf_group_to_rf_assignment must be fixed_round_robin or "
                "dynamic_objective_minimizing"
            )
        object.__setattr__(self, "hbf_group_to_rf_assignment", assignment)
        object.__setattr__(
            self, "hbf_phase_shifter_per_element", bool(self.hbf_phase_shifter_per_element)
        )
        if not self.hbf_phase_shifter_per_element and hbf_architecture in {"optimized_ps", "grouped_ttd"}:
            raise ValueError("optimized HBF requires one phase shifter per available element")
        for name in (
            "hbf_ttd_max_delay_s",
            "hbf_ttd_resolution_s",
            "hbf_convergence_tolerance",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, value)
        if self.hbf_ttd_resolution_s > self.hbf_ttd_max_delay_s:
            raise ValueError("hbf_ttd_resolution_s cannot exceed hbf_ttd_max_delay_s")
        object.__setattr__(self, "hbf_allow_empty_rf_chains", bool(self.hbf_allow_empty_rf_chains))
        hbf_power_match_tolerance = float(self.hbf_power_match_tolerance)
        if not np.isfinite(hbf_power_match_tolerance) or hbf_power_match_tolerance <= 0.0:
            raise ValueError("hbf_power_match_tolerance must be positive and finite")
        object.__setattr__(
            self,
            "hbf_power_match_tolerance",
            hbf_power_match_tolerance,
        )
        layer2_gap_input_mode = str(self.layer2_gap_input_mode).strip().lower()
        if layer2_gap_input_mode not in {"disabled", "predecision", "predecision_and_history"}:
            raise ValueError(
                "layer2_gap_input_mode must be disabled, predecision, or predecision_and_history"
            )
        object.__setattr__(self, "layer2_gap_input_mode", layer2_gap_input_mode)
        object.__setattr__(
            self,
            "layer2_gap_feature_version",
            str(self.layer2_gap_feature_version),
        )
        scientific_gamma = float(self.scientific_gamma_min)
        if not np.isfinite(scientific_gamma) or scientific_gamma < 0.0:
            raise ValueError("scientific_gamma_min must be nonnegative and finite")
        object.__setattr__(self, "scientific_gamma_min", scientific_gamma)
        scientific_rate = _broadcast_vector(
            "scientific_rate_min", self.scientific_rate_min, self.num_users
        )
        if np.any(scientific_rate < 0.0) or not np.all(np.isfinite(scientific_rate)):
            raise ValueError("scientific_rate_min must be nonnegative and finite")
        object.__setattr__(self, "scientific_rate_min", scientific_rate)
        experiment_mode = str(self.experiment_mode).strip().lower()
        if experiment_mode not in {"scientific", "no_qos_ablation"}:
            raise ValueError("experiment_mode must be scientific or no_qos_ablation")
        if experiment_mode == "scientific" and (
            scientific_gamma <= 0.0 or np.any(scientific_rate <= 0.0)
        ):
            raise ValueError("scientific mode requires positive configured QoS values")
        object.__setattr__(self, "experiment_mode", experiment_mode)
        statuses = tuple(str(value).strip().lower() for value in self.accepted_fd_statuses)
        if not statuses or any(not value for value in statuses):
            raise ValueError("accepted_fd_statuses must be nonempty")
        object.__setattr__(self, "accepted_fd_statuses", statuses)
        gain_loss_db_max = float(self.gain_loss_db_max)
        if not np.isfinite(gain_loss_db_max) or gain_loss_db_max <= 0.0:
            raise ValueError("gain_loss_db_max must be positive and finite")
        object.__setattr__(self, "gain_loss_db_max", gain_loss_db_max)
        deltas = np.asarray(self.top_move_deltas, dtype=np.int64)
        if deltas.ndim != 1:
            raise ValueError("top_move_deltas must be a 1D array")
        if port_position_mode == "discrete" and (
            deltas.size == 0 or np.any(deltas == 0)
        ):
            raise ValueError(
                "top_move_deltas must be a nonempty 1D array without zero"
            )
        if port_position_mode == "continuous" and deltas.size != 0:
            raise ValueError("continuous mode requires top_move_deltas to be empty")
        object.__setattr__(self, "top_move_deltas", tuple(int(x) for x in deltas))
        object.__setattr__(self, "reduced_fd_solver", str(self.reduced_fd_solver))
        object.__setattr__(self, "reduced_fd_warm_start", bool(self.reduced_fd_warm_start))
        object.__setattr__(
            self,
            "reduced_fd_allow_power_lp_fallback",
            bool(self.reduced_fd_allow_power_lp_fallback),
        )


@dataclass
class TopAction:
    port_indices: np.ndarray
    duration: int

    def __post_init__(self) -> None:
        self.port_indices = _array(self.port_indices, np.int64)
        self.duration = int(self.duration)

    def validate(self, config: SystemConfig) -> None:
        if config.port_position_mode != "discrete":
            raise ValueError("TopAction is only valid in discrete port mode")
        _require_shape(
            "TopAction.port_indices",
            self.port_indices,
            (config.num_fa, config.num_active_ports_per_fa),
        )
        _require_valid_port_indices("TopAction.port_indices", self.port_indices, config)
        if int(self.duration) not in set(config.top_duration_choices):
            raise ValueError(
                "TopAction.duration must be one of "
                f"{list(config.top_duration_choices)}"
            )


@dataclass
class ContinuousPlacementTopAction:
    stay: bool
    target_positions_normalized: np.ndarray
    duration: int

    def __post_init__(self) -> None:
        self.stay = bool(self.stay)
        self.target_positions_normalized = _array(
            self.target_positions_normalized, float
        )
        self.duration = int(self.duration)

    def validate(self, config: SystemConfig) -> None:
        if config.port_position_mode != "continuous":
            raise ValueError(
                "ContinuousPlacementTopAction requires continuous port mode"
            )
        _require_shape(
            "ContinuousPlacementTopAction.target_positions_normalized",
            self.target_positions_normalized,
            (config.num_fa, config.num_active_ports_per_fa),
        )
        _ensure_finite(
            "ContinuousPlacementTopAction.target_positions_normalized",
            self.target_positions_normalized,
        )
        if np.any(self.target_positions_normalized < 0.0) or np.any(
            self.target_positions_normalized > 1.0
        ):
            raise ValueError("normalized continuous positions must lie in [0, 1]")
        if self.duration not in set(config.top_duration_choices):
            raise ValueError(
                "ContinuousPlacementTopAction.duration must be one of "
                f"{list(config.top_duration_choices)}"
            )


@dataclass
class PortConfig:
    port_indices: np.ndarray
    port_coordinates: np.ndarray

    def __post_init__(self) -> None:
        self.port_indices = _array(self.port_indices, np.int64)
        self.port_coordinates = _array(self.port_coordinates, float)

    def validate(self, config: SystemConfig) -> None:
        _require_shape(
            "PortConfig.port_indices",
            self.port_indices,
            (config.num_fa, config.num_active_ports_per_fa),
        )
        _require_valid_port_indices("PortConfig.port_indices", self.port_indices, config)
        if self.port_coordinates.ndim != 2:
            raise ValueError("PortConfig.port_coordinates must be a 2D array")
        if self.port_coordinates.shape[0] != config.num_active_ports:
            raise ValueError(
                "PortConfig.port_coordinates first dimension must equal "
                "num_active_ports"
            )


@dataclass
class ChannelBatch:
    h: np.ndarray
    a: np.ndarray
    H: np.ndarray | None = None
    A: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.h = _array(self.h, complex)
        self.a = _array(self.a, complex)
        self.H = None if self.H is None else _array(self.H, complex)
        self.A = None if self.A is None else _array(self.A, complex)

    def validate(
        self, config: SystemConfig, num_available_elements: int | None = None
    ) -> None:
        n_a = (
            config.num_active_ports
            if num_available_elements is None
            else int(num_available_elements)
        )
        if n_a < 0:
            raise ValueError("num_available_elements must be nonnegative")
        _require_shape("h", self.h, (config.num_users, config.num_rb, n_a))
        _require_shape("a", self.a, (config.num_objects, config.num_rb, n_a))
        if self.H is not None:
            _require_shape("H", self.H, (config.num_users, config.num_rb, n_a, n_a))
        if self.A is not None:
            _require_shape("A", self.A, (config.num_objects, config.num_rb, n_a, n_a))


@dataclass
class CSISummaryFeatures:
    g_c: np.ndarray
    g_s: np.ndarray
    rate0_c: np.ndarray
    scnr0_s: np.ndarray
    rho_cc: np.ndarray
    rho_cs: np.ndarray
    rho_ss: np.ndarray
    pre_gap_comm: np.ndarray | None = None
    pre_gap_sense: np.ndarray | None = None
    previous_realized_gap_summary: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name in (
            "g_c",
            "g_s",
            "rate0_c",
            "scnr0_s",
            "rho_cc",
            "rho_cs",
            "rho_ss",
        ):
            setattr(self, name, _array(getattr(self, name), float))
        self.pre_gap_comm = (
            None if self.pre_gap_comm is None else _array(self.pre_gap_comm, float)
        )
        self.pre_gap_sense = (
            None if self.pre_gap_sense is None else _array(self.pre_gap_sense, float)
        )
        self.previous_realized_gap_summary = (
            None
            if self.previous_realized_gap_summary is None
            else _array(self.previous_realized_gap_summary, float)
        )

    def validate(self, config: SystemConfig) -> None:
        b, k, u = config.num_rb, config.num_users, config.num_objects
        expected_shapes = {
            "g_c": (b, k),
            "g_s": (b, u),
            "rate0_c": (b, k),
            "scnr0_s": (b, u),
            "rho_cc": (b, k, k),
            "rho_cs": (b, k, u),
            "rho_ss": (b, u, u),
        }
        for name, shape in expected_shapes.items():
            value = getattr(self, name)
            _require_shape(name, value, shape)
            _ensure_finite(name, value)
        if self.pre_gap_comm is not None:
            if self.pre_gap_comm.ndim != 3 or self.pre_gap_comm.shape[:2] != (k, b):
                raise ValueError("pre_gap_comm must have shape [num_users, num_rb, F]")
            _ensure_finite("pre_gap_comm", self.pre_gap_comm)
        if self.pre_gap_sense is not None:
            if self.pre_gap_sense.ndim != 3 or self.pre_gap_sense.shape[:2] != (u, b):
                raise ValueError("pre_gap_sense must have shape [num_objects, num_rb, F]")
            _ensure_finite("pre_gap_sense", self.pre_gap_sense)
        if self.previous_realized_gap_summary is not None:
            if self.previous_realized_gap_summary.ndim != 2 or self.previous_realized_gap_summary.shape[0] != b:
                raise ValueError("previous_realized_gap_summary must have shape [num_rb, F]")
            _ensure_finite(
                "previous_realized_gap_summary", self.previous_realized_gap_summary
            )


@dataclass
class ScheduleAction:
    M_c: np.ndarray
    M_s: np.ndarray

    def __post_init__(self) -> None:
        self.M_c = _array(self.M_c, bool)
        self.M_s = _array(self.M_s, bool)

    def validate(self, config: SystemConfig) -> None:
        _require_shape("M_c", self.M_c, (config.num_rb, config.num_users))
        _require_shape("M_s", self.M_s, (config.num_rb, config.num_objects))
        if np.any(np.sum(self.M_c, axis=1) > config.g_max):
            raise ValueError("M_c schedules more than g_max users on an RB")
        if np.any(np.sum(self.M_s, axis=1) > config.u_max):
            raise ValueError("M_s schedules more than u_max objects on an RB")
        if config.sensing_require_all_objects and np.any(
            np.sum(self.M_s, axis=0) < 1
        ):
            raise ValueError("M_s must cover every required sensing object")


@dataclass
class FDResult:
    C: Any
    S: Any
    xi: np.ndarray
    objective_value: float
    status: str
    audit: dict[str, Any] | None = None
    reduced_bases: list[np.ndarray] | None = None
    C_tilde: Any | None = None
    S_tilde: Any | None = None

    def __post_init__(self) -> None:
        self.C = None if self.C is None else _array(self.C, complex)
        self.S = None if self.S is None else _array(self.S, complex)
        self.xi = _array(self.xi, float)
        self.objective_value = float(self.objective_value)
        if self.audit is not None:
            self.audit = dict(self.audit)


@dataclass
class FDFactorResult:
    W_fd: np.ndarray
    column_slices: dict[str, slice]
    stream_map: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.W_fd = _array(self.W_fd, complex)
        self.stream_map = [dict(value) for value in self.stream_map]


@dataclass
class HBFIterationRecord:
    iteration: int
    reconstruction_objective: float
    relative_objective_decrease: float = 0.0
    phase_change_norm: float = 0.0
    delay_change_norm: float = 0.0
    assignment_changes: int = 0
    digital_ls_residual: float = 0.0
    analog_feasibility_residual: float = 0.0
    power_before_normalization: float = 0.0
    power_after_normalization: float = 0.0
    convergence_status: str = "iterating"
    initialization: str = ""

    def __post_init__(self) -> None:
        self.iteration = int(self.iteration)
        self.assignment_changes = int(self.assignment_changes)
        for name in (
            "reconstruction_objective",
            "relative_objective_decrease",
            "phase_change_norm",
            "delay_change_norm",
            "digital_ls_residual",
            "analog_feasibility_residual",
            "power_before_normalization",
            "power_after_normalization",
        ):
            setattr(self, name, float(getattr(self, name)))


@dataclass
class HBFResult:
    F_RF: np.ndarray
    F_BB: np.ndarray
    W_hbf: np.ndarray
    column_slices: dict[str, slice]
    approximation_error: float
    audit: dict[str, Any] | None = None
    F_RF_by_rb: np.ndarray | None = None
    phase_rad: np.ndarray | None = None
    delay_s: np.ndarray | None = None
    delay_indices: np.ndarray | None = None
    group_to_rf: np.ndarray | None = None
    element_to_group: np.ndarray | None = None
    element_to_fa: np.ndarray | None = None
    element_to_cluster: np.ndarray | None = None
    iteration_history: list[HBFIterationRecord] = field(default_factory=list)
    stream_map: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"

    def __post_init__(self) -> None:
        self.F_RF = _array(self.F_RF, complex)
        self.F_BB = _array(self.F_BB, complex)
        self.W_hbf = _array(self.W_hbf, complex)
        self.approximation_error = float(self.approximation_error)
        if self.F_RF_by_rb is None:
            self.F_RF_by_rb = np.repeat(self.F_RF[None, :, :], self.F_BB.shape[0], axis=0)
        else:
            self.F_RF_by_rb = _array(self.F_RF_by_rb, complex)
        expected_analog_shape = (self.F_BB.shape[0], self.F_RF.shape[0], self.F_RF.shape[1])
        _require_shape("F_RF_by_rb", self.F_RF_by_rb, expected_analog_shape)
        _require_shape(
            "F_BB",
            self.F_BB,
            (self.F_RF_by_rb.shape[0], self.F_RF_by_rb.shape[2], self.W_hbf.shape[2]),
        )
        _require_shape(
            "W_hbf",
            self.W_hbf,
            (self.F_RF_by_rb.shape[0], self.F_RF_by_rb.shape[1], self.W_hbf.shape[2]),
        )
        n_rows = self.W_hbf.shape[1]
        self.phase_rad = np.zeros(n_rows) if self.phase_rad is None else _array(self.phase_rad, float)
        _require_shape("phase_rad", self.phase_rad, (n_rows,))
        self.delay_s = np.zeros(0) if self.delay_s is None else _array(self.delay_s, float)
        self.delay_indices = (
            None if self.delay_indices is None else _array(self.delay_indices, np.int64)
        )
        self.group_to_rf = (
            np.zeros(0, dtype=np.int64)
            if self.group_to_rf is None
            else _array(self.group_to_rf, np.int64)
        )
        self.element_to_group = (
            np.full(n_rows, -1, dtype=np.int64)
            if self.element_to_group is None
            else _array(self.element_to_group, np.int64)
        )
        self.element_to_fa = (
            np.full(n_rows, -1, dtype=np.int64)
            if self.element_to_fa is None
            else _array(self.element_to_fa, np.int64)
        )
        self.element_to_cluster = (
            np.full(n_rows, -1, dtype=np.int64)
            if self.element_to_cluster is None
            else _array(self.element_to_cluster, np.int64)
        )
        for name in ("element_to_group", "element_to_fa", "element_to_cluster"):
            _require_shape(name, getattr(self, name), (n_rows,))
        self.iteration_history = list(self.iteration_history)
        self.stream_map = [dict(value) for value in self.stream_map]
        self.status = str(self.status)
        if self.audit is not None:
            self.audit = dict(self.audit)


@dataclass
class FastMetrics:
    sinr: np.ndarray
    rate_per_user: np.ndarray
    sensing_score: float
    total_power: float
    backend: str = "FD"
    qos_residual: np.ndarray | None = None
    active_users: np.ndarray | None = None
    sensing_score_valid: bool = True

    def __post_init__(self) -> None:
        self.sinr = _array(self.sinr, float)
        self.rate_per_user = _array(self.rate_per_user, float)
        self.sensing_score = float(self.sensing_score)
        self.total_power = float(self.total_power)
        self.backend = str(self.backend).strip().upper()
        self.sensing_score_valid = bool(self.sensing_score_valid)
        if self.backend not in {"FD", "HBF"}:
            raise ValueError("FastMetrics.backend must be FD or HBF")
        self.qos_residual = (
            np.zeros_like(self.sinr)
            if self.qos_residual is None
            else _array(self.qos_residual, float)
        )
        if self.qos_residual.shape == self.sinr.T.shape:
            self.qos_residual = self.qos_residual.T
        _require_shape("FastMetrics.qos_residual", self.qos_residual, self.sinr.shape)
        self.active_users = (
            self.rate_per_user > 0.0
            if self.active_users is None
            else _array(self.active_users, bool)
        )
        _require_shape(
            "FastMetrics.active_users", self.active_users, self.rate_per_user.shape
        )


@dataclass
class CycleResult:
    reward: float
    duration: int
    tau_sw: float
    e_sw: float
    cycle_time: float
    rate_avg: np.ndarray
    sensing_avg: float
    energy_total: float
    fast_metrics: list[FastMetrics]
    queue_lengths: np.ndarray | None = None
    queue_arrivals: np.ndarray | None = None
    served_bits: np.ndarray | None = None
    dropped_bits: np.ndarray | None = None
    reward_breakdown: dict[str, float] | None = None
    active_users: np.ndarray | None = None
    mean_valid_fast_interval_sensing_utility: float | None = None
    top_action_sensing_utility: float | None = None
    top_action_sensing_utility_valid: bool = True
    top_action_valid: bool = True

    def __post_init__(self) -> None:
        self.reward = float(self.reward)
        self.duration = int(self.duration)
        self.tau_sw = float(self.tau_sw)
        self.e_sw = float(self.e_sw)
        self.cycle_time = float(self.cycle_time)
        self.rate_avg = _array(self.rate_avg, float)
        self.sensing_avg = float(self.sensing_avg)
        self.energy_total = float(self.energy_total)
        self.mean_valid_fast_interval_sensing_utility = (
            None
            if self.mean_valid_fast_interval_sensing_utility is None
            else float(self.mean_valid_fast_interval_sensing_utility)
        )
        self.top_action_sensing_utility = (
            None
            if self.top_action_sensing_utility is None
            else float(self.top_action_sensing_utility)
        )
        self.top_action_sensing_utility_valid = bool(
            self.top_action_sensing_utility_valid
        )
        self.top_action_valid = bool(self.top_action_valid)
        self.queue_lengths = (
            None if self.queue_lengths is None else _array(self.queue_lengths, float)
        )
        self.queue_arrivals = (
            None if self.queue_arrivals is None else _array(self.queue_arrivals, float)
        )
        self.served_bits = (
            None if self.served_bits is None else _array(self.served_bits, float)
        )
        self.dropped_bits = (
            None if self.dropped_bits is None else _array(self.dropped_bits, float)
        )
        self.active_users = (
            self.rate_avg > 0.0
            if self.active_users is None
            else _array(self.active_users, bool)
        )
        _require_shape("CycleResult.active_users", self.active_users, self.rate_avg.shape)
        if self.reward_breakdown is not None:
            self.reward_breakdown = {
                str(key): float(value) for key, value in self.reward_breakdown.items()
            }


@dataclass
class SwitchingElementTrajectory:
    fa_index: int
    previous_slot: int
    current_slot: int
    previous_index: int
    current_index: int
    previous_flat_index: int
    current_flat_index: int
    movement_distance: float
    completion_time: float


@dataclass
class SwitchingAvailability:
    survivor_mask: np.ndarray
    moving_mask: np.ndarray
    survivor_coordinates: np.ndarray
    post_coordinates: np.ndarray
    trajectories: list[SwitchingElementTrajectory]
    switching_time: float
    switching_energy: float

    def __post_init__(self) -> None:
        self.survivor_mask = _array(self.survivor_mask, bool)
        self.moving_mask = _array(self.moving_mask, bool)
        self.survivor_coordinates = _array(self.survivor_coordinates, float)
        self.post_coordinates = _array(self.post_coordinates, float)
        self.switching_time = float(self.switching_time)
        self.switching_energy = float(self.switching_energy)

    @property
    def num_survivors(self) -> int:
        return int(np.count_nonzero(self.survivor_mask))

    @property
    def num_moving(self) -> int:
        return int(np.count_nonzero(self.moving_mask))

    @property
    def survivor_fraction(self) -> float:
        total = int(self.survivor_mask.size)
        return float(self.num_survivors / max(total, 1))


@dataclass
class SwitchingPhaseMetrics:
    rate_per_user: np.ndarray
    sensing_score: float
    fd_slack: float
    schedule: ScheduleAction | None
    fd_status: str
    service_duration: float
    data_duty_factor: float
    fd_backend: str = ""
    fd_dimension: int = 0
    fd_solve_time: float = 0.0
    fd_objective: float = 0.0
    fd_power_used: float = 0.0
    fd_fallback_reason: str = ""
    hbf_backend: str = ""
    hbf_status: str = ""
    hbf_power_before: float = 0.0
    hbf_power_after: float = 0.0
    hbf_power_target: float = 0.0
    hbf_power_match_error: float = 0.0
    hbf_power_match_pass: bool = True
    hbf_qos_residual: float = 0.0
    metric_backend: str = "FD"
    active_users: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.rate_per_user = _array(self.rate_per_user, float)
        self.sensing_score = float(self.sensing_score)
        self.fd_slack = float(self.fd_slack)
        self.service_duration = float(self.service_duration)
        self.data_duty_factor = float(self.data_duty_factor)
        self.fd_power_used = float(self.fd_power_used)
        self.hbf_power_before = float(self.hbf_power_before)
        self.hbf_power_after = float(self.hbf_power_after)
        self.hbf_power_target = float(self.hbf_power_target)
        self.hbf_power_match_error = float(self.hbf_power_match_error)
        self.hbf_power_match_pass = bool(self.hbf_power_match_pass)
        self.hbf_qos_residual = float(self.hbf_qos_residual)
        self.metric_backend = str(self.metric_backend).strip().upper()
        if self.metric_backend not in {"FD", "HBF"}:
            raise ValueError("SwitchingPhaseMetrics.metric_backend must be FD or HBF")
        self.active_users = (
            self.rate_per_user > 0.0
            if self.active_users is None
            else _array(self.active_users, bool)
        )
        _require_shape(
            "SwitchingPhaseMetrics.active_users",
            self.active_users,
            self.rate_per_user.shape,
        )


@dataclass
class ScientificValidityReport:
    rollout_complete: bool
    hard_duration_valid: bool
    finite_geometry_channel: bool
    finite_queue_state: bool
    fd_status_accepted: bool
    finite_fd_objective: bool
    finite_fd_state: bool
    fd_power_constraint_pass: bool
    hbf_status_accepted: bool
    finite_hbf_state: bool
    hbf_hardware_feasibility_pass: bool
    hbf_power_match_pass: bool
    backend_dataflow_pass: bool
    reward_consistency_pass: bool
    queue_conservation_pass: bool
    no_current_gap_leakage: bool
    layer1_gap_blind: bool
    scientifically_valid: bool
    reasons: tuple[str, ...] = ()
    hbf_status_source: str = "hbf_result.status"

    def __post_init__(self) -> None:
        for name in (
            "rollout_complete",
            "hard_duration_valid",
            "finite_geometry_channel",
            "finite_queue_state",
            "fd_status_accepted",
            "finite_fd_objective",
            "finite_fd_state",
            "fd_power_constraint_pass",
            "hbf_status_accepted",
            "finite_hbf_state",
            "hbf_hardware_feasibility_pass",
            "hbf_power_match_pass",
            "backend_dataflow_pass",
            "reward_consistency_pass",
            "queue_conservation_pass",
            "no_current_gap_leakage",
            "layer1_gap_blind",
            "scientifically_valid",
        ):
            setattr(self, name, bool(getattr(self, name)))
        self.reasons = tuple(str(reason) for reason in self.reasons)
        self.hbf_status_source = str(self.hbf_status_source)


@dataclass
class WallClockCycleMetrics:
    cycle_duration: float
    switching_service: np.ndarray
    post_service: np.ndarray
    service_total: np.ndarray
    wallclock_rates: np.ndarray
    switching_sensing: float
    post_sensing: float
    wallclock_sensing: float
    arrivals: np.ndarray
    served: np.ndarray
    ending_queues: np.ndarray
    rate_violations: np.ndarray
    slack_wallclock: float
    active_users: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.cycle_duration = float(self.cycle_duration)
        for name in (
            "switching_service",
            "post_service",
            "service_total",
            "wallclock_rates",
            "arrivals",
            "served",
            "ending_queues",
            "rate_violations",
        ):
            setattr(self, name, _array(getattr(self, name), float))
        self.switching_sensing = float(self.switching_sensing)
        self.post_sensing = float(self.post_sensing)
        self.wallclock_sensing = float(self.wallclock_sensing)
        self.slack_wallclock = float(self.slack_wallclock)
        self.active_users = (
            self.wallclock_rates > 0.0
            if self.active_users is None
            else _array(self.active_users, bool)
        )
        _require_shape(
            "WallClockCycleMetrics.active_users",
            self.active_users,
            self.wallclock_rates.shape,
        )


@dataclass
class TopRewardBreakdown:
    sensing_term: float
    rate_penalty: float
    queue_penalty: float
    slack_penalty: float
    energy_penalty: float
    reward: float

    def as_dict(self) -> dict[str, float]:
        return {
            "top_sensing_term": float(self.sensing_term),
            "top_rate_penalty": float(self.rate_penalty),
            "top_queue_penalty": float(self.queue_penalty),
            "top_slack_penalty": float(self.slack_penalty),
            "top_energy_penalty": float(self.energy_penalty),
            "reward_top": float(self.reward),
        }


@dataclass
class DurationValidityMetrics:
    duration_value: int
    cycle_duration: float
    max_user_displacement: float
    max_target_displacement: float
    displacement_wavelengths: float
    displacement_range_fraction: float
    comm_channel_correlation: float
    sensing_channel_correlation: float
    is_valid: bool
    invalidity_reason: str = ""

    def __post_init__(self) -> None:
        self.duration_value = int(self.duration_value)
        self.cycle_duration = float(self.cycle_duration)
        self.max_user_displacement = float(self.max_user_displacement)
        self.max_target_displacement = float(self.max_target_displacement)
        self.displacement_wavelengths = float(self.displacement_wavelengths)
        self.displacement_range_fraction = float(self.displacement_range_fraction)
        self.comm_channel_correlation = float(self.comm_channel_correlation)
        self.sensing_channel_correlation = float(self.sensing_channel_correlation)
        self.is_valid = bool(self.is_valid)
