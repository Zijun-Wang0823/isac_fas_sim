from __future__ import annotations

import inspect
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from core.feasibility_qos import (
    FeasibilityAwareQoSConfig,
    active_relative_qos_violation,
    classify_feasibility,
    feasibility_aware_targets,
)
from core.queue_ledger import apply_queue_interval
from core.rate_reference_calibration import (
    initialize_scheduler_from_audit,
    load_audit_calibration_split,
    validate_safe_reference_on_audit,
)
from core.types import CSISummaryFeatures, ContinuousPlacementTopAction, ScheduleAction
from diagnostics import continuous_user_rate_feasibility_audit as feasibility_audit
from envs.protocol_env import ProtocolEnv
from policies.csi_aware_scheduler import QueueAwareOrthogonalJointScheduler
from policies.csi_aware_scheduler import JointSchedulerConfig, compute_comm_proxy
from train.continuous_stage1_common import (
    SCENARIO9_SEED,
    apply_continuous_initial_placement,
    load_continuous_stage1_config,
)
from train.stage1_common import make_stage1_env, make_stage1_scenario


make_stage1_env = partial(
    make_stage1_env,
    hbf_mode="fixed_direction_rank_one_communication_repair",
)


def _features(config, rate0: float = 0.01) -> CSISummaryFeatures:
    return CSISummaryFeatures(
        g_c=np.ones((config.num_rb, config.num_users)),
        g_s=np.ones((config.num_rb, config.num_objects)),
        rate0_c=np.full((config.num_rb, config.num_users), rate0),
        scnr0_s=np.ones((config.num_rb, config.num_objects)),
        rho_cc=np.zeros((config.num_rb, config.num_users, config.num_users)),
        rho_cs=np.full(
            (config.num_rb, config.num_users, config.num_objects), 0.10
        ),
        rho_ss=np.zeros((config.num_rb, config.num_objects, config.num_objects)),
    )


def _inputs(config):
    return (
        np.full(config.num_users, 1.0e6),
        np.zeros(config.num_users),
        np.zeros(config.num_objects),
    )


def test_feasibility_aware_target_formula_strong_weak_and_floor():
    qos = FeasibilityAwareQoSConfig(
        relative_fraction=0.8,
        reference_floor_bps=1.0e5,
    )
    result = feasibility_aware_targets(
        np.asarray([20.0e6, 5.0e6, 0.0]), qos
    )
    np.testing.assert_allclose(result.safe_reference_rate_bps, [20.0e6, 5.0e6, 1.0e5])
    np.testing.assert_allclose(result.target_rate_bps, [10.0e6, 4.0e6, 8.0e4])
    np.testing.assert_array_equal(result.reference_floor_active, [False, False, True])


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        (10.0e6, "fixed_qos_feasible"),
        (7.2e6, "queue_stable_but_fixed_qos_infeasible"),
        (7.2e6 - 1.0, "traffic_infeasible"),
    ],
)
def test_feasibility_classification_thresholds(reference, expected):
    assert classify_feasibility(reference, 7.2e6, 10.0e6) == expected
    assert feasibility_audit.classify_reference_rate(reference, 7.2e6) == expected


def test_relative_violation_is_active_only_and_uses_actual_hbf_rate():
    violation = active_relative_qos_violation(
        actual_hbf_rate_bps=np.asarray([2.0e6, 0.0, 12.0e6]),
        target_rate_bps=np.asarray([4.0e6, 4.0e6, 10.0e6]),
        active_users=np.asarray([True, False, True]),
        epsilon_bps=1.0,
    )
    assert violation[0] == pytest.approx(2.0e6 / (4.0e6 + 1.0))
    assert violation[1] == 0.0
    assert violation[2] == 0.0


def test_unscheduled_queue_keeps_arrivals_backlog_and_exact_drops():
    ledger = apply_queue_interval(
        queue_before=np.asarray([90.0, 10.0]),
        arrivals_before_service=np.asarray([20.0, 5.0]),
        arrivals_after_service=np.asarray([0.0, 0.0]),
        offered_service=np.zeros(2),
        queue_max_bits=100.0,
        backend="HBF",
        phase="post_switching",
        interval_index=0,
    )
    np.testing.assert_allclose(ledger.actual_served, 0.0)
    np.testing.assert_allclose(ledger.queue_after, [100.0, 15.0])
    np.testing.assert_allclose(ledger.dropped_bits, [10.0, 0.0])
    assert ledger.conservation_pass


def test_reference_proxy_is_legal_coverage_preserving_and_calibrated():
    config = load_continuous_stage1_config()
    csi = _features(config)
    inputs = _inputs(config)
    scheduler = QueueAwareOrthogonalJointScheduler(config)
    baseline = scheduler.compute_reference_rates(csi, *inputs)

    assert np.all((baseline.user_rb_counts >= 1) & (baseline.user_rb_counts <= 4))
    assert np.all(baseline.user_rb_counts < config.num_rb)
    for user in range(config.num_users):
        user_counts = np.bincount(
            baseline.user_by_rb[user], minlength=config.num_users
        )
        object_counts = np.bincount(
            baseline.object_by_rb[user], minlength=config.num_objects
        )
        assert np.all((user_counts >= 1) & (user_counts <= 4))
        assert np.all((object_counts >= 1) & (object_counts <= 5))

    np.testing.assert_allclose(
        baseline.safe_rate_bps,
        scheduler.qos_config.safe_factor_prior * baseline.upper_rate_bps,
    )
    scheduler.hbf_realizability_factor.fill(0.25)
    calibrated = scheduler.compute_reference_rates(csi, *inputs)
    np.testing.assert_array_equal(calibrated.user_by_rb, baseline.user_by_rb)
    np.testing.assert_array_equal(calibrated.object_by_rb, baseline.object_by_rb)
    np.testing.assert_allclose(calibrated.upper_rate_bps, baseline.upper_rate_bps)
    np.testing.assert_allclose(calibrated.eta_hbf_used, 0.25)
    np.testing.assert_allclose(calibrated.rate_bps, calibrated.safe_rate_bps)


def test_stronger_legal_rate_sets_do_not_reduce_reference_rate():
    config = load_continuous_stage1_config()
    scheduler = QueueAwareOrthogonalJointScheduler(config)
    inputs = _inputs(config)
    weak = scheduler.compute_reference_rates(_features(config, 0.005), *inputs)
    strong = scheduler.compute_reference_rates(_features(config, 0.010), *inputs)
    assert np.all(strong.rate_bps >= weak.rate_bps)


def test_calibration_ema_clipping_unscheduled_behavior_and_exact_resume():
    config = load_continuous_stage1_config()
    scheduler = QueueAwareOrthogonalJointScheduler(config)
    csi = _features(config)
    inputs = _inputs(config)
    scheduler.schedule(csi, *inputs)
    predicted = scheduler.last_diagnostics.assigned_raw_predicted_rate_bps.copy()

    M_c = np.zeros((config.num_rb, config.num_users), dtype=bool)
    M_s = np.zeros((config.num_rb, config.num_objects), dtype=bool)
    users = np.asarray([0] * 4 + [1] * 3 + [2] * 3 + [3] * 3 + [4] * 3)
    M_c[np.arange(config.num_rb), users] = True
    M_s[np.arange(config.num_rb), np.arange(config.num_rb) % config.num_objects] = True
    manual = ScheduleAction(M_c=M_c, M_s=M_s)
    scheduler.last_diagnostics.assigned_raw_predicted_rate_bps[1:] = 0.0
    actual = np.zeros(config.num_users)
    actual[0] = 10.0 * predicted[0]
    scheduler.observe_outcome(
        manual,
        actual_hbf_rate=actual,
        actual_served_bits=np.zeros(config.num_users),
        active_rate_violation=np.zeros(config.num_users),
    )
    expected = (1.0 - 0.2) * 1.0 + 0.2 * 2.0
    assert scheduler.hbf_realizability_factor.shape == (config.num_users, 4)
    assert scheduler.hbf_realizability_factor[0, 3] == pytest.approx(expected)
    unchanged = scheduler.hbf_realizability_factor.copy()
    unchanged[0, 3] = 1.0
    np.testing.assert_allclose(unchanged, 1.0)
    assert scheduler.last_diagnostics.calibration_ratio_raw[0] > 2.0
    assert scheduler.last_diagnostics.calibration_ratio_clipped[0] == 2.0
    expected_mask = np.zeros((config.num_users, 4), dtype=bool)
    expected_mask[0, 3] = True
    np.testing.assert_array_equal(
        scheduler.last_diagnostics.calibration_update_mask, expected_mask
    )
    assert scheduler.safe_residual_sample_counts[0, 3] == 1

    before_invalid = scheduler.hbf_realizability_factor.copy()
    samples_before_invalid = scheduler.safe_residual_sample_counts.copy()
    scheduler.observe_outcome(
        manual,
        actual_hbf_rate=actual,
        actual_served_bits=np.zeros(config.num_users),
        active_rate_violation=np.zeros(config.num_users),
        transition_valid=False,
    )
    np.testing.assert_allclose(scheduler.hbf_realizability_factor, before_invalid)
    np.testing.assert_array_equal(
        scheduler.safe_residual_sample_counts, samples_before_invalid
    )

    state = scheduler.state_dict()
    restored = QueueAwareOrthogonalJointScheduler(config)
    restored.load_state_dict(state)
    np.testing.assert_allclose(
        restored.hbf_realizability_factor, scheduler.hbf_realizability_factor
    )
    np.testing.assert_array_equal(
        restored.safe_residual_sample_counts,
        scheduler.safe_residual_sample_counts,
    )
    expected_action = scheduler.schedule(csi, *inputs)
    resumed_action = restored.schedule(csi, *inputs)
    np.testing.assert_array_equal(resumed_action.M_c, expected_action.M_c)
    np.testing.assert_array_equal(resumed_action.M_s, expected_action.M_s)
    np.testing.assert_allclose(
        restored.last_diagnostics.rate_proxy_bps,
        scheduler.last_diagnostics.rate_proxy_bps,
    )


def test_safe_factor_quantile_prior_counts_and_full_scale_chain_persistence():
    config = load_continuous_stage1_config()
    qos = FeasibilityAwareQoSConfig(
        safe_quantile=0.20,
        safe_min_samples=3,
        safe_factor_prior=0.05,
    )
    scheduler = QueueAwareOrthogonalJointScheduler(config, qos_config=qos)
    prior, count, prior_used = scheduler.safe_factor(0, 2)
    assert prior == pytest.approx(0.05)
    assert count == 0
    assert prior_used
    for residual in (0.2, 0.4, 0.6):
        scheduler._append_safe_residual(0, 1, residual)
    factor, count, prior_used = scheduler.safe_factor(0, 2)
    assert factor == pytest.approx(np.quantile([0.2, 0.4, 0.6], 0.20))
    assert count == 3
    assert not prior_used

    csi = _features(config)
    schedule = scheduler.schedule(csi, *_inputs(config))
    diagnostics = scheduler.last_diagnostics
    actual = 0.5 * diagnostics.assigned_predicted_rate_bps
    scheduler.observe_outcome(
        schedule,
        actual_hbf_rate=actual,
        actual_served_bits=np.zeros(config.num_users),
        active_rate_violation=np.zeros(config.num_users),
    )
    persisted = scheduler.last_diagnostics.to_dict()
    required = {
        "assigned_rb_count",
        "assigned_rb_indices",
        "assigned_sensing_object_indices",
        "R_predicted_assigned_raw_bps",
        "R_predicted_assigned_calibrated_bps",
        "R_actual_hbf_bps",
        "actual_over_raw_ratio",
        "actual_over_calibrated_ratio",
        "R_ref_upper_bps",
        "R_ref_safe_bps",
        "R_ref_predecision_frozen_bps",
        "R_target_bps",
        "eta_hbf_used",
        "safe_factor_used",
        "calibration_sample_count",
        "raw_rate_bin",
        "predicted_qos_deficit_bps",
        "actual_qos_deficit_bps",
        "predicted_qos_deficit_closure",
        "actual_qos_satisfaction",
        "active_user_violation",
    }
    assert required.issubset(persisted)
    assert "qos_deficit_closure" not in persisted
    np.testing.assert_allclose(
        persisted["actual_qos_satisfaction"],
        np.minimum(actual / (persisted["R_target_bps"] + qos.epsilon_bps), 1.0),
    )


def test_safe_quantile_uses_fixed_raw_ratio_and_is_independent_of_eta_mean():
    config = load_continuous_stage1_config()
    scheduler = QueueAwareOrthogonalJointScheduler(
        config,
        qos_config=FeasibilityAwareQoSConfig(
            safe_quantile=0.25,
            safe_min_samples=3,
        ),
    )
    for value in (0.10, 0.20, 0.40):
        scheduler._append_safe_residual(2, 1, value)
    before = scheduler.safe_factor(2, 2)[0]
    scheduler.hbf_realizability_factor[2, 1] = 0.01
    after = scheduler.safe_factor(2, 2)[0]
    assert before == pytest.approx(np.quantile([0.10, 0.20, 0.40], 0.25))
    assert after == pytest.approx(before)


def test_default_online_cold_start_does_not_use_arbitrary_1e_minus_3():
    qos = FeasibilityAwareQoSConfig()
    assert qos.safe_factor_prior == 1.0
    assert qos.safe_reference_cold_start_mode == "absolute_target_until_calibrated"
    config = load_continuous_stage1_config()
    scheduler = QueueAwareOrthogonalJointScheduler(config, qos_config=qos)
    reference = scheduler.compute_reference_rates(_features(config), *_inputs(config))
    assert np.all(reference.cold_start_active)
    assert not np.any(reference.calibration_ready)
    np.testing.assert_allclose(reference.safe_rate_bps, reference.upper_rate_bps)


def test_reference_power_modes_reproduce_legacy_and_equal_share_total_power():
    config = load_continuous_stage1_config()
    csi = _features(config, rate0=4.0)
    legacy, _, _ = compute_comm_proxy(
        csi,
        config,
        reference_power_mode="legacy_per_rb_full_power",
        active_rb_count=config.num_rb,
    )
    equal, _, _ = compute_comm_proxy(
        csi,
        config,
        reference_power_mode="equal_share_total_power",
        active_rb_count=config.num_rb,
    )
    np.testing.assert_allclose(legacy, config.rb_bandwidth * csi.rate0_c)
    expected_se = np.log2(
        1.0
        + (np.exp2(csi.rate0_c) - 1.0)
        * (config.p_max / config.num_rb)
        / config.reference_power
    )
    np.testing.assert_allclose(equal, config.rb_bandwidth * expected_se)
    assert JointSchedulerConfig().reference_power_mode == "equal_share_total_power"


def test_audit_calibration_split_is_disjoint_and_validation_only_is_held_out():
    config = load_continuous_stage1_config()
    source = (
        Path(__file__).resolve().parents[1]
        / "runs"
        / "layer1_continuous_16rf"
        / "20260715_rate_decomposition_and_calibration"
        / "power_consistent_user_rate_feasibility_results.csv"
    )
    if not source.is_file():
        pytest.skip("untracked rate-calibration audit artifact is unavailable")
    split = load_audit_calibration_split(source, fold="A")
    reverse = load_audit_calibration_split(source, fold="B")
    assert set(split.calibration_identities).isdisjoint(split.validation_identities)
    assert len(split.calibration_rows) == 72
    assert len(split.validation_rows) == 72
    assert set(split.placement_modes) == {
        "compact_left",
        "compact_center",
        "full_aperture_uniform",
    }
    assert set(reverse.placement_modes) == set(split.placement_modes)
    assert split.calibration_identities == reverse.validation_identities
    assert split.validation_identities == reverse.calibration_identities
    scheduler = QueueAwareOrthogonalJointScheduler(
        config,
        qos_config=FeasibilityAwareQoSConfig(
            calibration_mode="audit_calibrated_prior",
            safe_reference_cold_start_mode="audit_prior_until_online_calibrated",
            safe_min_samples=3,
        ),
    )
    initialize_scheduler_from_audit(scheduler, split)
    assert scheduler.calibration_source["split_hash"] == split.split_hash
    np.testing.assert_array_equal(scheduler.safe_residual_sample_counts, 3)
    initialized_eta = scheduler.hbf_realizability_factor.copy()
    scheduler.reset_history()
    np.testing.assert_allclose(scheduler.hbf_realizability_factor, initialized_eta)
    np.testing.assert_array_equal(scheduler.safe_residual_sample_counts, 3)
    state_before_validation = scheduler.state_dict()
    records, summary = validate_safe_reference_on_audit(scheduler, split)
    assert len(records) == 72
    assert set(summary["per_placement"]) == set(split.placement_modes)
    assert set(summary["per_user"]) == {str(user) for user in range(6)}
    assert set(summary["per_rb_count"]) == {"1", "2", "3", "4"}
    np.testing.assert_allclose(
        scheduler.hbf_realizability_factor,
        state_before_validation["hbf_realizability_factor"],
    )


def test_safe_reference_activates_relative_target_below_fixed_threshold():
    qos = FeasibilityAwareQoSConfig(relative_fraction=0.8)
    result = feasibility_aware_targets(np.asarray([5.0e6]), qos)
    assert result.target_rate_bps[0] == pytest.approx(4.0e6)
    assert result.target_rate_bps[0] < qos.absolute_target_bps


def test_qos_marginal_relief_decreases_after_rate_is_assigned():
    config = load_continuous_stage1_config()
    scheduler = QueueAwareOrthogonalJointScheduler(
        config,
        scheduler_config=JointSchedulerConfig(
            reference_power_mode="legacy_per_rb_full_power"
        ),
    )
    csi = _features(config, 0.01)
    queue, violation, sensing = _inputs(config)
    target = np.full(config.num_users, 4.0e6)
    arrays = scheduler._score_arrays(csi, queue, violation, sensing, target)
    object_counts = np.zeros(config.num_objects, dtype=int)
    empty = scheduler._component(
        0, 0, 0, queue, np.zeros(config.num_users), object_counts, arrays
    )
    assigned = np.zeros(config.num_users)
    assigned[0] = 3.5e6
    residual = scheduler._component(
        0, 0, 0, queue, assigned, object_counts, arrays
    )
    assert empty["qos_relief"] > residual["qos_relief"]
    assert empty["joint_score"] > residual["joint_score"]


def test_qos_repair_precedes_residual_fill_and_logs_infeasibility():
    config = load_continuous_stage1_config()
    scheduler = QueueAwareOrthogonalJointScheduler(
        config,
        scheduler_config=JointSchedulerConfig(
            reference_power_mode="legacy_per_rb_full_power"
        ),
    )
    csi = _features(config, 0.01)
    queue, violation, sensing = _inputs(config)
    target = np.full(config.num_users, 0.5e6)
    target[0] = 2.1e6
    scheduler.schedule(
        csi,
        queue,
        violation,
        sensing,
        rate_target=target,
        reference_rate=np.full(config.num_users, 4.0e6),
    )
    stages = scheduler.last_diagnostics.assignment_stage_sequence
    assert "stage_c_qos_deficit_repair" in stages
    assert "stage_d_queue_residual_fill" in stages
    assert stages.index("stage_c_qos_deficit_repair") < stages.index(
        "stage_d_queue_residual_fill"
    )

    scheduler.schedule(
        csi,
        queue,
        violation,
        sensing,
        rate_target=np.full(config.num_users, 1.0e9),
        reference_rate=np.full(config.num_users, 4.0e6),
    )
    diagnostics = scheduler.last_diagnostics
    assert np.any(diagnostics.predicted_qos_infeasible)
    for user in np.flatnonzero(diagnostics.predicted_qos_infeasible):
        assert diagnostics.predicted_qos_infeasibility_reasons[user]
    assert scheduler.qos_config.queue_weight == 0.45
    assert scheduler.qos_config.queue_weight > scheduler.qos_config.qos_relief_weight


def test_actual_hbf_audit_declares_complete_fd_hbf_pipeline():
    main_source = inspect.getsource(feasibility_audit.main)
    row_source = inspect.getsource(feasibility_audit._result_row)
    build_source = inspect.getsource(feasibility_audit._build_matched_env)
    assert "base_env.step_top(action)" in main_source
    assert 'record["fast_metric"].rate_per_user' in row_source
    assert 'record["realized_gap"].hbf_result.status' in row_source
    assert "make_stage1_env" in build_source
    assert "diagnostic_only_not_training_data" in row_source


def test_matched_move_and_stay_freeze_identical_predecision_denominators():
    config = load_continuous_stage1_config()
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    stay_env = make_stage1_env(
        config,
        scenario,
        scheduler=QueueAwareOrthogonalJointScheduler(config),
    )
    move_env = make_stage1_env(
        config,
        scenario,
        scheduler=QueueAwareOrthogonalJointScheduler(config),
    )
    apply_continuous_initial_placement(stay_env, "full_aperture_uniform")
    apply_continuous_initial_placement(move_env, "full_aperture_uniform")

    stay = ContinuousPlacementTopAction(
        True,
        np.zeros((config.num_fa, config.num_active_ports_per_fa)),
        2,
    )
    move_target = np.tile(
        np.asarray([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]),
        (config.num_fa, 1),
    )
    move_target[0] = np.asarray([0.01, 0.34, 0.67, 0.99])
    move = ContinuousPlacementTopAction(False, move_target, 2)
    stay_env.step_top(stay)
    move_env.step_top(move)

    np.testing.assert_allclose(
        stay_env.frozen_qos_reference_bps, move_env.frozen_qos_reference_bps
    )
    np.testing.assert_allclose(
        stay_env.frozen_qos_target_bps, move_env.frozen_qos_target_bps
    )
    for record in move_env.last_fast_records:
        np.testing.assert_allclose(
            record["predecision_qos_reference"]["reference_rate_bps"],
            move_env.frozen_qos_reference_bps,
        )
        np.testing.assert_allclose(
            record["predecision_qos_reference"]["target_rate_bps"],
            move_env.frozen_qos_target_bps,
        )


def test_hbf_algorithm_hash_mismatch_explicitly_invalidates_calibration():
    config = load_continuous_stage1_config(seed=SCENARIO9_SEED)
    old_hash = "1" * 64
    active_hash = "2" * 64
    saved = QueueAwareOrthogonalJointScheduler(config)
    saved.set_active_hbf_algorithm_hash(old_hash)
    saved.hbf_realizability_factor.fill(0.25)
    saved.hbf_calibration_sample_counts.fill(4)
    saved.safe_residual_sample_counts.fill(3)
    state = saved.state_dict()
    assert state["hbf_algorithm_hash"] == old_hash

    restored = QueueAwareOrthogonalJointScheduler(config)
    restored.set_active_hbf_algorithm_hash(active_hash)
    restored.load_state_dict(state)

    np.testing.assert_allclose(restored.hbf_realizability_factor, 1.0)
    np.testing.assert_array_equal(restored.hbf_calibration_sample_counts, 0)
    np.testing.assert_array_equal(restored.safe_residual_sample_counts, 0)
    assert restored.calibration_source["calibration_invalidated"] is True
    assert restored.calibration_source["previous_hbf_hash"] == old_hash
    assert restored.calibration_source["active_hbf_hash"] == active_hash
    assert restored.calibration_source["invalidation_reason"] == (
        "incompatible_hbf_algorithm_hash"
    )


def test_missing_previous_hash_with_nonempty_buffers_invalidates_every_cache():
    config = load_continuous_stage1_config(seed=SCENARIO9_SEED)
    scheduler = QueueAwareOrthogonalJointScheduler(config)
    scheduler.hbf_calibration_sample_counts.fill(2)
    scheduler.safe_residual_sample_counts.fill(1)
    scheduler.last_reference_result = object()
    scheduler.last_diagnostics = object()
    scheduler.set_active_hbf_algorithm_hash("3" * 64)

    assert scheduler.calibration_source["calibration_invalidated"] is True
    assert scheduler.calibration_source["source"] == (
        "absolute_target_cold_start_after_hash_invalidation"
    )
    assert scheduler.calibration_source["invalidation_reason"] == (
        "missing_previous_hbf_algorithm_hash"
    )
    assert scheduler.last_reference_result is None
    assert scheduler.last_diagnostics is None


def test_full_snapshot_raw_scheduler_restore_cannot_bypass_hash_validation():
    config = load_continuous_stage1_config(seed=SCENARIO9_SEED)
    scheduler = QueueAwareOrthogonalJointScheduler(config)
    env = ProtocolEnv(
        config=config,
        scheduler=scheduler,
        use_hbf=True,
        hbf_algorithm_mode="fixed_direction_rank_one_communication_repair",
    )
    snapshot = env.get_full_snapshot()
    snapshot["scheduler_state"]["hbf_calibration_sample_counts"].fill(2)
    snapshot["scheduler_state"]["hbf_algorithm_hash"] = ""
    snapshot["scheduler_state"]["calibration_source"]["hbf_algorithm_hash"] = ""
    for key in (
        "hbf_algorithm_metadata",
        "canonical_hbf_algorithm_mode",
        "hbf_algorithm_hash",
        "realized_gap_schema_name",
        "realized_gap_schema_version",
    ):
        snapshot.pop(key, None)

    env.restore_full_snapshot(snapshot)

    assert scheduler.calibration_source["calibration_invalidated"] is True
    assert scheduler.calibration_source["source"] == (
        "absolute_target_cold_start_after_hash_invalidation"
    )
    np.testing.assert_array_equal(scheduler.hbf_calibration_sample_counts, 0)
