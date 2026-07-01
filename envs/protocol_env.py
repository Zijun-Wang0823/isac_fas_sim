from __future__ import annotations

from typing import Any

import numpy as np

from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.config import load_config
from core.metrics import aggregate_cycle_metrics, evaluate_fast_metrics
from core.ports import (
    compute_switching_cost,
    index_to_coordinate,
    repair_or_raise_invalid_ports,
)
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
        self.reset()

    def reset(self) -> None:
        self.previous_indices = np.zeros(
            (self.config.num_fa, self.config.num_active_ports_per_fa), dtype=int
        )
        self.rate_history = np.zeros(self.config.num_users, dtype=float)
        self.sensing_history = np.zeros(self.config.num_objects, dtype=float)
        self.violation_history = np.zeros(self.config.num_users, dtype=float)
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
        for _ in range(top_action.duration):
            channel = generate_wideband_nearfield_channel(
                port_coordinates,
                self.user_positions,
                self.object_positions,
                self.config,
            )
            csi = extract_csi_summary_features(
                channel.h,
                channel.a,
                self.config.noise_power_comm,
                self.config.noise_power_sensing,
                self.config.reference_power,
                self.config.epsilon,
            )
            q_buf = np.ones(self.config.num_users)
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
            fast_metrics.append(
                evaluate_fast_metrics(channel, metric_result, schedule, self.config)
            )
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
        self.last_e_sw = float(switching["e_sw"])
        self.last_tau_sw = float(switching["tau_sw"])
        return cycle


def _default_positions(
    count: int, *, offset_y: float, start_x: float = 8.0
) -> np.ndarray:
    positions = np.zeros((count, 3), dtype=float)
    for idx in range(count):
        positions[idx] = [start_x + 2.5 * idx, offset_y * ((-1) ** idx), 0.5]
    return positions
