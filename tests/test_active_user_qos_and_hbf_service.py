from __future__ import annotations

import inspect

import numpy as np
import pytest

from core.metrics import (
    active_user_qos_metrics,
    aggregate_cycle_metrics,
    compute_fast_reward,
    compute_service_capacity_metrics,
    compute_top_reward,
)
from core.queue_ledger import apply_queue_interval, offered_service_bits
from core.types import CycleResult, FastMetrics, ScheduleAction
from envs.protocol_env import ProtocolEnv
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.stage1_common import (
    DEFAULT_STAGE1_CONFIG,
    config_hash,
    load_stage1_config,
)


FIXED_CONFIG_HASH = "9532a57abc388b01fe834b23cbadd9635bf857e21a0792134bb96d9251eaa1c0"


def config():
    return load_stage1_config(DEFAULT_STAGE1_CONFIG, seed=101)


def schedule_for(*users: int) -> ScheduleAction:
    cfg = config()
    comm = np.zeros((cfg.num_rb, cfg.num_users), dtype=bool)
    for rb, user in enumerate(users):
        comm[rb, user] = True
    return ScheduleAction(
        M_c=comm,
        M_s=np.zeros((cfg.num_rb, cfg.num_objects), dtype=bool),
    )


def hbf_metric(rates: np.ndarray, schedule: ScheduleAction) -> FastMetrics:
    cfg = config()
    return FastMetrics(
        sinr=np.zeros((cfg.num_rb, cfg.num_users)),
        rate_per_user=np.asarray(rates, dtype=float),
        sensing_score=0.0,
        total_power=1.0,
        backend="HBF",
        qos_residual=np.zeros((cfg.num_rb, cfg.num_users)),
        active_users=np.any(schedule.M_c, axis=0),
    )


def cycle_with(rates: np.ndarray, active_users: np.ndarray) -> CycleResult:
    cfg = config()
    return CycleResult(
        reward=0.0,
        duration=1,
        tau_sw=0.0,
        e_sw=0.0,
        cycle_time=cfg.pilot_time + cfg.data_time,
        rate_avg=np.asarray(rates, dtype=float),
        sensing_avg=0.0,
        energy_total=0.0,
        fast_metrics=[],
        active_users=np.asarray(active_users, dtype=bool),
    )


def test_only_two_scheduled_users_above_target_have_zero_qos_violation():
    cfg = config()
    active = np.zeros(cfg.num_users, dtype=bool)
    active[:2] = True
    rates = np.zeros(cfg.num_users)
    rates[:2] = 1.1 * cfg.scientific_rate_min[:2]

    qos = active_user_qos_metrics(rates, cfg.scientific_rate_min, active)

    assert qos["qos_violation"] == 0.0
    assert qos["active_qos_satisfaction"] == 1.0
    assert qos["service_coverage"] == 0.2
    assert qos["scheduled_user_count"] == 2


def test_only_below_target_scheduled_user_contributes_qos_violation():
    cfg = config()
    active = np.zeros(cfg.num_users, dtype=bool)
    active[:2] = True
    rates = np.zeros(cfg.num_users)
    rates[0] = 1.1 * cfg.scientific_rate_min[0]
    rates[1] = 0.5 * cfg.scientific_rate_min[1]

    qos = active_user_qos_metrics(rates, cfg.scientific_rate_min, active)

    assert qos["qos_violation"] == pytest.approx(0.5)
    assert qos["active_qos_satisfaction"] == 0.5
    assert qos["service_coverage"] == 0.2
    assert np.all(rates[2:] == 0.0)


def test_fast_reward_does_not_penalize_eight_unscheduled_zero_rate_users():
    cfg = config()
    schedule = schedule_for(0, 1)
    rates = np.zeros(cfg.num_users)
    rates[:2] = 1.1 * cfg.scientific_rate_min[:2]

    _, breakdown = compute_fast_reward(
        hbf_metric(rates, schedule),
        rate_min=cfg.scientific_rate_min,
        queue_lengths=np.zeros(cfg.num_users),
        fd_result=None,
        schedule=schedule,
        config=cfg,
    )

    assert breakdown["fast_rate_penalty"] == 0.0
    assert breakdown["service_coverage"] == 0.2


def test_no_scheduled_user_has_zero_violation_and_nan_satisfaction():
    cfg = config()
    schedule = schedule_for()
    rates = np.zeros(cfg.num_users)
    qos = active_user_qos_metrics(
        rates, cfg.scientific_rate_min, np.zeros(cfg.num_users, dtype=bool)
    )
    _, breakdown = compute_fast_reward(
        hbf_metric(rates, schedule),
        rate_min=cfg.scientific_rate_min,
        queue_lengths=np.ones(cfg.num_users),
        fd_result=None,
        schedule=schedule,
        config=cfg,
    )

    assert qos["qos_violation"] == 0.0
    assert np.isnan(qos["active_qos_satisfaction"])
    assert qos["service_coverage"] == 0.0
    assert breakdown["fast_rate_penalty"] == 0.0
    assert breakdown["fast_queue_penalty"] > 0.0


def test_action_and_stay_top_rewards_use_their_own_active_masks():
    cfg = config()
    rates = np.zeros(cfg.num_users)
    rates[0] = 1.1 * cfg.scientific_rate_min[0]
    rates[1] = 0.5 * cfg.scientific_rate_min[1]
    action_active = np.zeros(cfg.num_users, dtype=bool)
    action_active[:2] = True
    stay_active = np.zeros(cfg.num_users, dtype=bool)
    stay_active[0] = True

    _, action_terms = compute_top_reward(
        cycle_with(rates, action_active),
        rate_min=cfg.scientific_rate_min,
        queue_lengths=np.zeros(cfg.num_users),
        config=cfg,
    )
    _, stay_terms = compute_top_reward(
        cycle_with(rates, stay_active),
        rate_min=cfg.scientific_rate_min,
        queue_lengths=np.zeros(cfg.num_users),
        config=cfg,
    )

    assert action_terms["rate_violation_penalty"] == pytest.approx(
        0.5 * cfg.reward_rate_weight
    )
    assert stay_terms["rate_violation_penalty"] == 0.0
    assert action_terms["scheduled_user_count"] == 2
    assert stay_terms["scheduled_user_count"] == 1


def test_slow_aggregation_preserves_union_of_fast_active_user_masks():
    cfg = config()
    first_schedule = schedule_for(0)
    second_schedule = schedule_for(1)
    first_rates = np.zeros(cfg.num_users)
    second_rates = np.zeros(cfg.num_users)
    first_rates[0] = 20.0e6
    second_rates[1] = 20.0e6

    cycle = aggregate_cycle_metrics(
        [hbf_metric(first_rates, first_schedule), hbf_metric(second_rates, second_schedule)],
        duration=2,
        tau_sw=0.0,
        e_sw=0.0,
        config=cfg,
    )

    np.testing.assert_array_equal(
        np.flatnonzero(cycle.active_users), np.array([0, 1])
    )


def test_full_aggregate_hbf_rate_scales_one_and_two_rb_service():
    data_time = 0.25
    r1 = 12.0e6
    r2 = 8.0e6

    one_rb = offered_service_bits(np.array([r1]), data_time)
    two_rb = offered_service_bits(np.array([r1 + r2]), data_time)

    np.testing.assert_allclose(one_rb, [data_time * r1])
    np.testing.assert_allclose(two_rb, [data_time * (r1 + r2)])
    assert two_rb[0] > one_rb[0]


def test_hbf_service_above_rate_min_is_not_clipped():
    cfg = config()
    aggregate_hbf_rate = 2.5 * cfg.scientific_rate_min[0]
    service = offered_service_bits(np.array([aggregate_hbf_rate]), cfg.data_time)

    assert service[0] == pytest.approx(cfg.data_time * aggregate_hbf_rate)
    assert service[0] > cfg.data_time * cfg.scientific_rate_min[0]


def test_service_capacity_overshoot_useful_and_wasted_metrics():
    result = compute_service_capacity_metrics(
        actual_hbf_rate_bps=np.array([20.0, 5.0]),
        target_rate_bps=np.array([10.0, 10.0]),
        departure_bits=np.array([4.0, 1.0]),
        available_queue_bits=np.array([4.0, 10.0]),
        data_time_seconds=0.5,
    )
    np.testing.assert_allclose(result["rate_overshoot_ratio"], [2.0, 0.5])
    np.testing.assert_allclose(result["offered_service_bits"], [10.0, 2.5])
    np.testing.assert_allclose(result["useful_service_ratio"], [0.4, 0.4])
    np.testing.assert_allclose(result["wasted_service_capacity_bps"], [12.0, 0.0])
    assert result["aggregate_wasted_service_capacity_bps"] == pytest.approx(12.0)


def test_service_capacity_zero_time_queue_and_target_are_finite():
    result = compute_service_capacity_metrics(
        actual_hbf_rate_bps=np.array([0.0, 1.0]),
        target_rate_bps=np.zeros(2),
        departure_bits=np.zeros(2),
        available_queue_bits=np.zeros(2),
        data_time_seconds=0.0,
    )
    for value in result.values():
        assert np.all(np.isfinite(value))


def test_departure_is_capped_only_by_queue_availability_and_conserves_bits():
    offered = offered_service_bits(np.array([100.0]), 1.0)
    ledger = apply_queue_interval(
        queue_before=np.array([10.0]),
        arrivals_before_service=np.array([5.0]),
        arrivals_after_service=np.array([3.0]),
        offered_service=offered,
        queue_max_bits=1000.0,
        backend="HBF",
        phase="data",
        interval_index=0,
    )

    assert ledger.actual_served[0] == 15.0
    assert ledger.unused_service[0] == 85.0
    assert ledger.queue_after[0] == 3.0
    assert ledger.conservation_pass


def test_normal_and_survivor_paths_select_full_hbf_rate_without_rate_min_clip():
    normal_source = inspect.getsource(ProtocolEnv.step_top)
    survivor_source = inspect.getsource(ProtocolEnv._compute_switching_phase)

    assert "hbf_fast_metric if self.use_hbf" in normal_source
    assert "offered_service_bits(\n                fast_metric.rate_per_user" in normal_source
    assert "metric = realized.hbf_metric" in survivor_source
    assert "offered_service_bits(\n                metric.rate_per_user" in survivor_source
    assert "rate_min" not in inspect.getsource(offered_service_bits)


def test_fixed_scientific_training_and_architecture_invariants():
    cfg = config()

    assert config_hash(cfg) == FIXED_CONFIG_HASH
    assert cfg.scientific_gamma_min == 0.1
    assert np.all(cfg.scientific_rate_min == 10_000_000.0)
    assert np.all(cfg.movement_speed == 10.0)
    assert np.all(cfg.movement_power == 0.001)
    assert cfg.hbf_architecture == "grouped_ttd"
    assert cfg.hbf_elements_per_ttd == 2
    assert type(HeuristicCSIAwareScheduler(cfg)) is HeuristicCSIAwareScheduler
    encoder_source = inspect.getsource(PermutationAwareTopStateEncoder)
    assert "realized_gap" not in encoder_source
    assert "W_fd" not in encoder_source
