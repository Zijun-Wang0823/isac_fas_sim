from __future__ import annotations

from dataclasses import MISSING, dataclass, fields
from typing import Any

import numpy as np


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SystemConfig":
        field_map = {field.name: field for field in fields(cls)}
        required = {
            name
            for name, field in field_map.items()
            if field.default is MISSING and field.default_factory is MISSING
        }
        missing = sorted(required.difference(data))
        if missing:
            raise ValueError(f"Missing required config fields: {missing}")
        kwargs = {name: data[name] for name in field_map if name in data}
        return cls(**kwargs)

    def __post_init__(self) -> None:
        positive_ints = {
            "num_rb": self.num_rb,
            "num_users": self.num_users,
            "num_objects": self.num_objects,
            "num_fa": self.num_fa,
            "num_candidate_ports": self.num_candidate_ports,
            "num_active_ports_per_fa": self.num_active_ports_per_fa,
            "num_active_ports": self.num_active_ports,
            "num_rf_chains": self.num_rf_chains,
            "duration_min": self.duration_min,
            "duration_max": self.duration_max,
            "g_max": self.g_max,
            "u_max": self.u_max,
        }
        for name, value in positive_ints.items():
            if int(value) != value or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))

        expected_active_ports = self.num_fa * self.num_active_ports_per_fa
        if self.num_active_ports != expected_active_ports:
            raise ValueError(
                "num_active_ports must equal num_fa * num_active_ports_per_fa"
            )
        if self.num_active_ports_per_fa > self.num_candidate_ports:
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

        rb_frequencies = _array(self.rb_frequencies, float)
        _require_shape("rb_frequencies", rb_frequencies, (self.num_rb,))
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
            "data_time": self.data_time,
            "pilot_time": self.pilot_time,
            "reference_power": self.reference_power,
            "epsilon": self.epsilon,
            "packet_size_bits": self.packet_size_bits,
            "queue_max_bits": self.queue_max_bits,
        }
        for name, value in positive_scalars.items():
            if not np.isfinite(value) or float(value) <= 0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, float(value))

        for name in (
            "reward_lambda_rate",
            "reward_lambda_switch_power",
            "reward_lambda_switch_delay",
            "reward_lambda_queue",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)

        object.__setattr__(self, "rb_frequencies", rb_frequencies)
        object.__setattr__(self, "movement_speed", movement_speed)
        object.__setattr__(self, "movement_power", movement_power)
        object.__setattr__(self, "noise_power_comm", noise_power_comm)
        object.__setattr__(self, "noise_power_sensing", noise_power_sensing)
        object.__setattr__(self, "traffic_arrival_lambda", traffic_arrival_lambda)
        object.__setattr__(self, "initial_queue_bits", initial_queue_bits)
        object.__setattr__(self, "random_seed", int(self.random_seed))


@dataclass
class TopAction:
    port_indices: np.ndarray
    duration: int

    def __post_init__(self) -> None:
        self.port_indices = _array(self.port_indices, np.int64)
        self.duration = int(self.duration)

    def validate(self, config: SystemConfig) -> None:
        _require_shape(
            "TopAction.port_indices",
            self.port_indices,
            (config.num_fa, config.num_active_ports_per_fa),
        )
        _require_valid_port_indices("TopAction.port_indices", self.port_indices, config)
        if not config.duration_min <= self.duration <= config.duration_max:
            raise ValueError(
                "TopAction.duration must lie in "
                f"[{config.duration_min}, {config.duration_max}]"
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
    H: np.ndarray
    A: np.ndarray

    def __post_init__(self) -> None:
        self.h = _array(self.h, complex)
        self.a = _array(self.a, complex)
        self.H = _array(self.H, complex)
        self.A = _array(self.A, complex)

    def validate(self, config: SystemConfig) -> None:
        n_a = config.num_active_ports
        _require_shape("h", self.h, (config.num_users, config.num_rb, n_a))
        _require_shape("a", self.a, (config.num_objects, config.num_rb, n_a))
        _require_shape("H", self.H, (config.num_users, config.num_rb, n_a, n_a))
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

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, _array(getattr(self, name), float))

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


@dataclass
class FDResult:
    C: np.ndarray
    S: np.ndarray
    xi: np.ndarray
    objective_value: float
    status: str

    def __post_init__(self) -> None:
        self.C = _array(self.C, complex)
        self.S = _array(self.S, complex)
        self.xi = _array(self.xi, float)
        self.objective_value = float(self.objective_value)


@dataclass
class FDFactorResult:
    W_fd: np.ndarray
    column_slices: dict[str, slice]

    def __post_init__(self) -> None:
        self.W_fd = _array(self.W_fd, complex)


@dataclass
class HBFResult:
    F_RF: np.ndarray
    F_BB: np.ndarray
    W_hbf: np.ndarray
    column_slices: dict[str, slice]
    approximation_error: float

    def __post_init__(self) -> None:
        self.F_RF = _array(self.F_RF, complex)
        self.F_BB = _array(self.F_BB, complex)
        self.W_hbf = _array(self.W_hbf, complex)
        self.approximation_error = float(self.approximation_error)


@dataclass
class FastMetrics:
    sinr: np.ndarray
    rate_per_user: np.ndarray
    sensing_score: float
    total_power: float

    def __post_init__(self) -> None:
        self.sinr = _array(self.sinr, float)
        self.rate_per_user = _array(self.rate_per_user, float)
        self.sensing_score = float(self.sensing_score)
        self.total_power = float(self.total_power)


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

    def __post_init__(self) -> None:
        self.reward = float(self.reward)
        self.duration = int(self.duration)
        self.tau_sw = float(self.tau_sw)
        self.e_sw = float(self.e_sw)
        self.cycle_time = float(self.cycle_time)
        self.rate_avg = _array(self.rate_avg, float)
        self.sensing_avg = float(self.sensing_avg)
        self.energy_total = float(self.energy_total)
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
