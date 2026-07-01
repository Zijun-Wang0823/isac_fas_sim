from __future__ import annotations

from typing import Any

import numpy as np

from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.config import load_config
from core.metrics import aggregate_cycle_metrics, evaluate_fast_metrics
from core.ports import (
    compute_switching_cost,
    default_port_indices,
    index_to_coordinate,
    repair_or_raise_invalid_ports,
)
from core.traffic import apply_queue_update, sample_poisson_arrivals
from core.types import CycleResult, SystemConfig, TopAction
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.feature_extractors import extract_csi_summary_features
from solvers.covariance_factor import factorize_fd_covariances
from solvers.fd_sdp import solve_fd_sdp
from solvers.hbf_als import approximate_hbf, hbf_to_fd_result


class ProtocolEnv:
    def __init__(
        self,
        config: SystemConfig | None = None,
        *,
        user_positions: np.ndarray | None = None,
        object_positions: np.ndarray | None = None,
        scatterer_positions_comm: np.ndarray | None = None,
        scatterer_positions_sensing: np.ndarray | None = None,
        channel_seed: int | None = None,
        gamma_min: float = 0.02,
        rate_min: np.ndarray | None = None,
        circuit_power: float = 0.0,
        solver_kwargs: dict[str, Any] | None = None,
        use_hbf: bool = False,
        scheduler: Any | None = None,
    ) -> None:
        self.config = load_config() if config is None else config
        self.user_positions = (
            _default_positions(self.config.num_users, offset_y=1.0)
            if user_positions is None
            else np.asarray(user_positions, dtype=float)
        )
        self.object_positions = (
            _default_positions(self.config.num_objects, offset_y=-2.0, start_x=14.0)
            if object_positions is None
            else np.asarray(object_positions, dtype=float)
        )
        self.scatterer_positions_comm = (
            None
            if scatterer_positions_comm is None
            else np.asarray(scatterer_positions_comm, dtype=float)
        )
        self.scatterer_positions_sensing = (
            None
            if scatterer_positions_sensing is None
            else np.asarray(scatterer_positions_sensing, dtype=float)
        )
        self.channel_seed = (
            self.config.random_seed if channel_seed is None else int(channel_seed)
        )
        self.gamma_min = float(gamma_min)
        self.rate_min = (
            np.zeros(self.config.num_users, dtype=float)
            if rate_min is None
            else np.asarray(rate_min, dtype=float)
        )
        if self.rate_min.shape != (self.config.num_users,):
            raise ValueError("rate_min must have shape [K]")
        self.circuit_power = float(circuit_power)
        self.use_hbf = bool(use_hbf)
        self.solver_kwargs = {"eps": 1.0e-4, "max_iters": 5_000}
        if solver_kwargs:
            self.solver_kwargs.update(solver_kwargs)
        self.scheduler = (
            HeuristicCSIAwareScheduler(self.config) if scheduler is None else scheduler
        )
        self.traffic_rng = np.random.default_rng(self.config.random_seed)
        self.reset()

    def reset(self) -> None:
        self.previous_indices = default_port_indices(self.config)
        self.queue_lengths = self.config.initial_queue_bits.copy()
        self.rate_history = np.zeros(self.config.num_users, dtype=float)
        self.sensing_history = np.zeros(self.config.num_objects, dtype=float)
        self.violation_history = np.zeros(self.config.num_users, dtype=float)
        self.last_queue_arrivals = np.zeros(self.config.num_users, dtype=float)
        self.last_served_bits = np.zeros(self.config.num_users, dtype=float)
        self.last_dropped_bits = np.zeros(self.config.num_users, dtype=float)
        self.last_e_sw = 0.0
        self.last_tau_sw = 0.0
        self.last_factor_result = None
        self.last_hbf_result = None
        self.last_fast_records: list[dict[str, Any]] = []

    def get_top_state(self) -> dict[str, np.ndarray | float]:
        return {
            "user_positions": self.user_positions.copy(),
            "object_positions": self.object_positions.copy(),
            "previous_port_indices": self.previous_indices.copy(),
            "rate_history": self.rate_history.copy(),
            "sensing_history": self.sensing_history.copy(),
            "violation_history": self.violation_history.copy(),
            "queue_lengths": self.queue_lengths.copy(),
            "e_sw_previous": float(self.last_e_sw),
            "tau_sw_previous": float(self.last_tau_sw),
        }

    def step_top(self, top_action: TopAction) -> CycleResult:
        top_action.validate(self.config)
        current_indices = repair_or_raise_invalid_ports(
            top_action.port_indices, self.config
        )
        switching = compute_switching_cost(
            self.previous_indices, current_indices, self.config
        )
        port_coordinates = index_to_coordinate(current_indices, self.config)

        fast_metrics = []
        self.last_fast_records = []
        sensing_service = np.zeros(self.config.num_objects, dtype=float)
        total_arrivals = np.zeros(self.config.num_users, dtype=float)
        total_served = np.zeros(self.config.num_users, dtype=float)
        total_dropped = np.zeros(self.config.num_users, dtype=float)
        switch_arrivals = sample_poisson_arrivals(
            self.config.traffic_arrival_lambda,
            switching["tau_sw"],
            self.config.packet_size_bits,
            self.traffic_rng,
        )
        total_arrivals += switch_arrivals
        arrival_update = apply_queue_update(
            self.queue_lengths,
            switch_arrivals,
            np.zeros(self.config.num_users, dtype=float),
            self.config,
        )
        self.queue_lengths = arrival_update["queue_bits"]
        total_dropped += arrival_update["dropped_bits"]
        for _ in range(top_action.duration):
            pilot_arrivals = sample_poisson_arrivals(
                self.config.traffic_arrival_lambda,
                self.config.pilot_time,
                self.config.packet_size_bits,
                self.traffic_rng,
            )
            total_arrivals += pilot_arrivals
            arrival_update = apply_queue_update(
                self.queue_lengths,
                pilot_arrivals,
                np.zeros(self.config.num_users, dtype=float),
                self.config,
            )
            self.queue_lengths = arrival_update["queue_bits"]
            total_dropped += arrival_update["dropped_bits"]
            channel = generate_wideband_nearfield_channel(
                port_coordinates,
                self.user_positions,
                self.object_positions,
                self.config,
                scatterer_positions_comm=self.scatterer_positions_comm,
                scatterer_positions_sensing=self.scatterer_positions_sensing,
                random_seed=self.channel_seed,
            )
            csi = extract_csi_summary_features(
                channel.h,
                channel.a,
                self.config.noise_power_comm,
                self.config.noise_power_sensing,
                self.config.reference_power,
                self.config.epsilon,
            )
            q_buf = self.queue_lengths.copy()
            rate_violation = self.violation_history.copy()
            sensing_history = self.sensing_history.copy()
            schedule = self.scheduler.schedule(
                csi,
                q_buf=q_buf,
                rate_violation=rate_violation,
                sensing_history=sensing_history,
            )
            fd_result = solve_fd_sdp(
                channel,
                schedule,
                self.config,
                gamma_min=self.gamma_min,
                solver_kwargs=self.solver_kwargs,
            )
            self.last_factor_result = factorize_fd_covariances(fd_result, self.config)
            metric_result = fd_result
            if self.use_hbf:
                self.last_hbf_result = approximate_hbf(
                    self.last_factor_result, self.config
                )
                metric_result = hbf_to_fd_result(self.last_hbf_result, self.config)
            fast_metric = evaluate_fast_metrics(
                channel, metric_result, schedule, self.config
            )
            fast_metrics.append(fast_metric)
            self.last_fast_records.append(
                {
                    "csi": csi,
                    "q_buf": q_buf,
                    "rate_violation": rate_violation,
                    "sensing_history": sensing_history,
                    "schedule": schedule,
                    "fd_status": fd_result.status,
                }
            )
            sensing_service += np.sum(schedule.M_s, axis=0)
            service_capacity = self.config.data_time * fast_metric.rate_per_user
            service_update = apply_queue_update(
                self.queue_lengths,
                np.zeros(self.config.num_users, dtype=float),
                service_capacity,
                self.config,
            )
            self.queue_lengths = service_update["queue_bits"]
            total_served += service_update["served_bits"]
            data_arrivals = sample_poisson_arrivals(
                self.config.traffic_arrival_lambda,
                self.config.data_time,
                self.config.packet_size_bits,
                self.traffic_rng,
            )
            total_arrivals += data_arrivals
            arrival_update = apply_queue_update(
                self.queue_lengths,
                data_arrivals,
                np.zeros(self.config.num_users, dtype=float),
                self.config,
            )
            self.queue_lengths = arrival_update["queue_bits"]
            total_dropped += arrival_update["dropped_bits"]

        cycle = aggregate_cycle_metrics(
            fast_metrics,
            duration=top_action.duration,
            tau_sw=switching["tau_sw"],
            e_sw=switching["e_sw"],
            config=self.config,
            circuit_power=self.circuit_power,
            reward=0.0,
        )
        rate_gap = np.maximum(self.rate_min - cycle.rate_avg, 0.0)
        cycle.reward = float(
            cycle.sensing_avg
            - self.config.reward_lambda_rate * np.sum(rate_gap)
            - self.config.reward_lambda_queue
            * np.sum(self.queue_lengths)
            / max(self.config.queue_max_bits, self.config.epsilon)
            - self.config.reward_lambda_switch_power
            * switching["e_sw"]
            / max(cycle.cycle_time, self.config.epsilon)
            - self.config.reward_lambda_switch_delay
            * switching["tau_sw"]
            / max(cycle.cycle_time, self.config.epsilon)
        )

        self.previous_indices = current_indices.copy()
        self.rate_history = cycle.rate_avg.copy()
        self.sensing_history = self.sensing_history + sensing_service
        self.violation_history = rate_gap
        self.last_queue_arrivals = total_arrivals
        self.last_served_bits = total_served
        self.last_dropped_bits = total_dropped
        self.last_e_sw = float(switching["e_sw"])
        self.last_tau_sw = float(switching["tau_sw"])
        cycle.queue_lengths = self.queue_lengths.copy()
        cycle.queue_arrivals = total_arrivals
        cycle.served_bits = total_served
        cycle.dropped_bits = total_dropped
        return cycle


def _default_positions(
    count: int, *, offset_y: float, start_x: float = 8.0
) -> np.ndarray:
    positions = np.zeros((count, 3), dtype=float)
    for idx in range(count):
        positions[idx] = [start_x + 2.5 * idx, offset_y * ((-1) ** idx), 0.5]
    return positions
