import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.metrics import evaluate_fast_metrics
from core.types import ChannelBatch, ScheduleAction, SystemConfig
from solvers.communication_only_baseline import (
    COMM_ONLY_MAX_MIN_STATUS,
    solve_max_min_sinr_communication_only,
)
from solvers.power_accounting import fd_total_power


def baseline_config() -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 2,
            "num_users": 2,
            "num_objects": 1,
            "num_fa": 2,
            "num_candidate_ports": 4,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "rb_frequencies": [27.9e9, 28.1e9],
            "g_max": 1,
            "u_max": 1,
            "noise_power_comm": [1.0, 2.0],
            "noise_power_sensing": 1.0,
            "traffic_arrival_lambda": [0.0, 0.0],
            "initial_queue_bits": [0.0, 0.0],
            "p_max": 3.0,
        }
    )
    return SystemConfig.from_dict(raw)


def test_max_min_communication_only_has_equal_sinr_zero_sensing_and_exact_power():
    config = baseline_config()
    h = np.zeros((2, 2, 2), dtype=complex)
    h[0, 0] = [2.0, 0.0]
    h[1, 1] = [0.0, 1.0]
    channel = ChannelBatch(
        h=h,
        a=np.ones((1, 2, 2), dtype=complex),
    )
    schedule = ScheduleAction(
        M_c=np.eye(2, dtype=bool),
        M_s=np.ones((2, 1), dtype=bool),
    )
    result = solve_max_min_sinr_communication_only(channel, schedule, config)
    metric = evaluate_fast_metrics(channel, result, schedule, config)

    assert result.status == COMM_ONLY_MAX_MIN_STATUS
    assert result.audit["sensing_covariance_exactly_zero"] is True
    assert fd_total_power(result, config) == pytest.approx(config.p_max)
    assert metric.sinr[0, 0] == pytest.approx(metric.sinr[1, 1])
    assert metric.sinr[0, 0] == pytest.approx(result.objective_value)
    assert all(np.allclose(value, 0.0) for value in result.S_tilde)


def test_max_min_baseline_rejects_ambiguous_multiuser_assignment():
    config = baseline_config()
    channel = ChannelBatch(
        h=np.ones((2, 2, 2), dtype=complex),
        a=np.ones((1, 2, 2), dtype=complex),
    )
    schedule = ScheduleAction(
        M_c=np.asarray([[True, True], [True, False]]),
        M_s=np.ones((2, 1), dtype=bool),
    )
    with pytest.raises(ValueError):
        solve_max_min_sinr_communication_only(channel, schedule, config)
