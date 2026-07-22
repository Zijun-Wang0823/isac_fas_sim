import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import eigvalsh

from core.types import ChannelBatch, FDResult, ScheduleAction
from solvers.hbf_analog_refinement import (
    A0_MODE,
    A1_MODE,
    A2_MODE,
    AnalogDesignConfig,
    _covariance_projection_ratio,
    a1_projection_objective,
    a2_objective_components,
    analog_algorithm_hash,
    analog_hash_metadata,
    analog_physical_hashes,
    build_a1_covariance_targets,
    compute_analog_subspace_metrics,
    full_significant_psd_factor,
    softmin_weights,
    stable_analog_projector,
    stable_softmin,
)
from solvers.hbf_hardware import HBFAnalogParameters
from solvers.hbf_hardware import (
    AvailableArrayView,
    HBFHardwareConfig,
)
from solvers.hbf_grouped_ttd import build_analog_tensor
from solvers.hbf_analog_optimizer import fit_a1_analog, fit_a2_analog
from solvers.hbf_analog_selection import (
    METRIC_SELECTOR,
    ORACLE_SELECTOR,
    communication_feasibility_screen,
    select_metric_based_candidate,
    select_oracle_candidate,
    selector_regret,
)


def _small_problem(zero_covariance=False):
    analog = np.array(
        [
            [[1.0, 0.2], [0.0, 1.0], [0.0, 0.0]],
            [[1.0, 0.1], [0.0, 1.0], [0.0, 0.0]],
        ],
        dtype=complex,
    )
    h = np.array(
        [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.2]],
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.1]],
        ],
        dtype=complex,
    )
    a = np.array(
        [
            [[0.0, 1.0, 0.3], [1.0, 0.0, 0.4]],
            [[1.0, 0.0, 0.2], [0.0, 1.0, 0.5]],
        ],
        dtype=complex,
    )
    schedule = ScheduleAction(
        M_c=np.array([[True, False], [False, True]]),
        M_s=np.array([[True, False], [False, True]]),
    )
    communication = np.zeros((2, 2, 3, 3), dtype=complex)
    sensing = np.zeros((2, 3, 3), dtype=complex)
    if not zero_covariance:
        communication[0, 0] = np.diag([0.4, 0.1, 0.02])
        communication[1, 1] = np.diag([0.2, 0.3, 0.01])
        sensing[0] = np.diag([0.1, 0.3, 0.04])
        sensing[1] = np.diag([0.3, 0.1, 0.05])
    fd = FDResult(
        C=communication,
        S=sensing,
        xi=np.zeros((2, 2)),
        objective_value=0.0,
        status="optimal",
    )
    return analog, ChannelBatch(h=h, a=a), fd, schedule


def test_analog_algorithm_hash_is_mode_specific_and_uses_only_active_parameters():
    a0 = AnalogDesignConfig(mode=A0_MODE)
    a0_inactive = dataclasses.replace(a0, lambda_projection_sense=999.0)
    a1 = dataclasses.replace(a0, mode=A1_MODE)
    a2 = dataclasses.replace(
        a0,
        mode=A2_MODE,
        lambda_projection_sense=1.0,
        lambda_projection_comm=0.5,
        lambda_softmin=0.25,
    )
    assert analog_algorithm_hash(a0) == analog_algorithm_hash(a0_inactive)
    assert len(
        {
            analog_algorithm_hash(a0),
            analog_algorithm_hash(a1),
            analog_algorithm_hash(a2),
        }
    ) == 3
    assert analog_algorithm_hash(a2) != analog_algorithm_hash(
        dataclasses.replace(a2, lambda_projection_sense=2.0)
    )


def test_analog_physical_hash_tracks_phase_delay_and_assignment_only():
    base = HBFAnalogParameters(
        phase_rad=np.array([0.0, 1.0]),
        delay_s=np.array([0.0, 1.0e-10]),
        group_to_rf=np.array([0, 1]),
    )
    analog = np.eye(2, dtype=complex)[None]
    base_hashes = analog_physical_hashes(base, analog)
    variants = (
        HBFAnalogParameters([0.1, 1.0], base.delay_s, base.group_to_rf),
        HBFAnalogParameters(base.phase_rad, [0.0, 2.0e-10], base.group_to_rf),
        HBFAnalogParameters(base.phase_rad, base.delay_s, [1, 0]),
    )
    for variant in variants:
        assert (
            analog_physical_hashes(variant, analog)["analog_physical_state_hash"]
            != base_hashes["analog_physical_state_hash"]
        )
    digital_audit = {"full_covariance_solver_tolerance": 1.0e-2}
    metadata = analog_hash_metadata(AnalogDesignConfig(), base, analog)
    digital_audit["full_covariance_solver_tolerance"] = 1.0e-12
    assert metadata["analog_algorithm_hash"] == analog_algorithm_hash(
        AnalogDesignConfig()
    )


def test_projector_is_hermitian_idempotent_and_rank_deficient_safe():
    matrix = np.array([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]], dtype=complex)
    projector, audit = stable_analog_projector(matrix)
    assert np.allclose(projector, projector.conjugate().T, atol=1.0e-12)
    assert np.allclose(projector @ projector, projector, atol=1.0e-12)
    assert audit["gram_rank"] == 1
    assert np.all(np.isfinite(projector))


def test_subspace_ratios_are_bounded_and_zero_covariances_are_finite():
    analog, channel, fd, schedule = _small_problem()
    metrics = compute_analog_subspace_metrics(
        analog, channel, fd, schedule, sensing_weights=np.ones((2, 2))
    )
    assert np.all((metrics["rho_comm"][schedule.M_c] >= 0.0))
    assert np.all((metrics["rho_comm"][schedule.M_c] <= 1.0))
    assert np.all((metrics["rho_sense"][schedule.M_s] >= 0.0))
    assert np.all((metrics["rho_sense"][schedule.M_s] <= 1.0))
    for key in ("eta_comm_cov", "eta_sense_cov", "eta_total_cov"):
        assert np.all((metrics[key] >= 0.0) & (metrics[key] <= 1.0))

    _, _, zero_fd, _ = _small_problem(zero_covariance=True)
    zero_metrics = compute_analog_subspace_metrics(
        analog, channel, zero_fd, schedule, sensing_weights=np.ones((2, 2))
    )
    for key in ("eta_comm_cov", "eta_sense_cov", "eta_total_cov"):
        assert np.all(np.isfinite(zero_metrics[key]))
        assert np.all(zero_metrics[key] == 0.0)


def test_covariance_projection_is_factor_rotation_invariant():
    projector, _ = stable_analog_projector(
        np.array([[1.0], [0.0], [0.0]], dtype=complex)
    )
    factor = np.array([[1.0, 0.0], [0.2, 0.4], [0.0, 0.3]], dtype=complex)
    unitary = np.array([[1.0, 1.0], [-1.0, 1.0]], dtype=complex) / np.sqrt(2.0)
    covariance = factor @ factor.conjugate().T
    rotated_covariance = (factor @ unitary) @ (factor @ unitary).conjugate().T
    assert _covariance_projection_ratio(
        projector, covariance, 1.0e-15
    ) == pytest.approx(
        _covariance_projection_ratio(projector, rotated_covariance, 1.0e-15)
    )


def test_rho_lambda_sense_matches_generalized_eigenvalue_reference():
    analog = np.array([[[1.0, 0.2], [0.0, 1.0], [0.3, 0.0]]], dtype=complex)
    h = np.array([[[1.0, 0.0, 0.0]]], dtype=complex)
    steering = np.array([[[0.4, 1.0, 0.2]]], dtype=complex)
    channel = ChannelBatch(h=h, a=steering)
    schedule = ScheduleAction(M_c=np.array([[True]]), M_s=np.array([[True]]))
    fd = FDResult(
        C=np.zeros((1, 1, 3, 3), dtype=complex),
        S=np.zeros((1, 3, 3), dtype=complex),
        xi=np.zeros((1, 1)),
        objective_value=0.0,
        status="optimal",
    )
    metrics = compute_analog_subspace_metrics(analog, channel, fd, schedule)
    A = np.outer(steering[0, 0], steering[0, 0].conjugate())
    F = analog[0]
    generalized = float(
        np.max(eigvalsh(F.conjugate().T @ A @ F, F.conjugate().T @ F))
    )
    unrestricted = float(np.max(np.linalg.eigvalsh(A)))
    assert metrics["rho_lambda_sense"][0] == pytest.approx(
        generalized / unrestricted, abs=1.0e-12
    )


def test_a1_is_factor_rotation_permutation_and_zero_padding_invariant():
    analog = np.array([[[1.0], [0.0], [0.0]]], dtype=complex)
    comm = np.array([[1.0, 0.0], [0.2, 0.4], [0.1, 0.3]], dtype=complex)
    sense = np.array([[0.0, 0.3], [1.0, 0.0], [0.2, 0.4]], dtype=complex)
    unitary = np.array([[1.0, 1.0], [-1.0, 1.0]], dtype=complex) / np.sqrt(2.0)
    config = AnalogDesignConfig(mode=A1_MODE, alpha_comm=0.7, alpha_sense=1.3)
    reference = a1_projection_objective(analog, [comm], [sense], config)["a1_total"]
    rotated = a1_projection_objective(
        analog, [comm @ unitary], [sense[:, ::-1]], config
    )["a1_total"]
    padded = a1_projection_objective(
        analog,
        [np.column_stack((comm, np.zeros(3)))],
        [np.column_stack((sense, np.zeros(3)))],
        config,
    )["a1_total"]
    assert rotated == pytest.approx(reference, abs=1.0e-12)
    assert padded == pytest.approx(reference, abs=1.0e-12)


def test_a1_uses_all_significant_modes_and_not_compact_99_percent_rule():
    covariance = np.diag([1.0, 0.009, 0.0]).astype(complex)
    factor, audit = full_significant_psd_factor(covariance)
    assert factor.shape[1] == 2
    assert audit["uses_compact_energy_threshold"] is False
    fd = FDResult(
        C=covariance[None, None],
        S=covariance[None],
        xi=np.zeros((1, 1)),
        objective_value=0.0,
        status="optimal",
    )
    target, comm, sense, target_audit = build_a1_covariance_targets(
        fd, AnalogDesignConfig(mode=A1_MODE)
    )
    assert comm[0].shape[1] == 2
    assert sense[0].shape[1] == 2
    assert target.shape[2] == 4
    assert target_audit["uses_compact_99_percent_threshold"] is False


def test_a2_components_reconcile_and_communication_penalty_remains_active():
    schedule = ScheduleAction(
        M_c=np.array([[True, False], [False, True]]),
        M_s=np.array([[True, False], [False, True]]),
    )
    rho_comm = np.array([[0.8, np.nan], [np.nan, 0.6]])
    rho_sense = np.array([[0.9, np.nan], [np.nan, 0.5]])
    config = AnalogDesignConfig(
        mode=A2_MODE,
        lambda_projection_sense=2.0,
        lambda_projection_comm=3.0,
        lambda_softmin=0.5,
        beta=10.0,
    )
    components = a2_objective_components(
        {"a1_total": 1.25, "components_dimensionless": True},
        rho_comm,
        rho_sense,
        schedule,
        np.ones((2, 2)),
        config,
    )
    reconciled = (
        components["a1_total"]
        + components["weighted_projection_sense_component"]
        + components["weighted_projection_comm_component"]
        + components["weighted_softmin_component"]
    )
    assert components["a2_total"] == pytest.approx(reconciled)
    assert components["communication_projection_penalty_active"] is True
    assert components["weighted_projection_comm_component"] > 0.0
    assert components["components_dimensionless"] is True
    improved = rho_sense.copy()
    improved[schedule.M_s] += 0.05
    improved_components = a2_objective_components(
        {"a1_total": 1.25, "components_dimensionless": True},
        rho_comm,
        improved,
        schedule,
        np.ones((2, 2)),
        config,
    )
    assert improved_components["projection_sense_loss"] < components[
        "projection_sense_loss"
    ]


def test_softmin_weights_emphasize_the_worst_sensing_pair():
    values = np.array([0.2, 0.6, 0.9])
    weights = softmin_weights(values, beta=12.0)
    assert weights[0] > weights[1] > weights[2]
    assert np.sum(weights) == pytest.approx(1.0)
    assert stable_softmin(values, 12.0) <= np.min(values)


def test_a1_a2_preserve_one_shared_physical_state_across_rbs():
    hardware = HBFHardwareConfig(
        architecture="grouped_ttd",
        num_physical_fas=1,
        active_elements_per_fa=4,
        fas_per_cluster=1,
        rf_chains_per_cluster=2,
        num_rf_chains=2,
        elements_per_ttd=2,
        ttd_enabled=True,
        ttd_grouping="sorted_physical_position",
        group_to_rf_assignment="fixed_round_robin",
        phase_shifter_per_element=True,
        ttd_max_delay_s=2.0e-10,
        ttd_resolution_s=1.0e-10,
        phase_resolution_bits=4,
        max_iterations=1,
        convergence_tolerance=1.0e-8,
        num_initializations=1,
        assignment_update_period=1,
        allow_empty_rf_chains=False,
        power_match_tolerance=1.0e-6,
    )
    view = AvailableArrayView(
        original_fa_index=np.zeros(4, dtype=int),
        branch_index=np.arange(4),
        candidate_port_index=np.arange(4),
        coordinates=np.zeros((4, 3)),
        full_array_flat_index=np.arange(4),
        local_row_index=np.arange(4),
        cluster_index=np.zeros(4, dtype=int),
        ttd_group_index=np.array([0, 0, 1, 1]),
        allowed_rf_chain_indices=np.tile(np.array([[0, 1]]), (4, 1)),
        num_physical_fas=1,
        full_array_num_elements=4,
    )
    frequencies = np.array([27.9e9, 28.1e9])
    communication = np.zeros((1, 2, 4, 4), dtype=complex)
    sensing = np.zeros((2, 4, 4), dtype=complex)
    communication[0, 0] = np.diag([0.4, 0.1, 0.02, 0.01])
    communication[0, 1] = np.diag([0.1, 0.4, 0.01, 0.02])
    sensing[0] = np.diag([0.1, 0.2, 0.3, 0.05])
    sensing[1] = np.diag([0.3, 0.1, 0.05, 0.2])
    fd = FDResult(
        C=communication,
        S=sensing,
        xi=np.zeros((1, 2)),
        objective_value=0.0,
        status="optimal",
    )
    channel = ChannelBatch(
        h=np.array([[[1.0, 0.2, 0.1, 0.0], [0.1, 1.0, 0.0, 0.2]]]),
        a=np.array([[[0.2, 1.0, 0.3, 0.1], [1.0, 0.2, 0.1, 0.3]]]),
    )
    schedule = ScheduleAction(
        M_c=np.ones((2, 1), dtype=bool),
        M_s=np.ones((2, 1), dtype=bool),
    )
    weights = np.ones((1, 2))
    a1_config = AnalogDesignConfig(mode=A1_MODE, analog_iteration_count=1)
    a1 = fit_a1_analog(
        fd,
        channel,
        schedule,
        frequencies,
        28.0e9,
        hardware,
        view,
        a1_config,
        sensing_weights=weights,
    )
    rebuilt = build_analog_tensor(
        a1.parameters, hardware, view, frequencies, 28.0e9
    )
    assert np.allclose(rebuilt, a1.F_RF_by_rb)
    assert a1.audit["shared_phase_delay_assignment_across_rbs"] is True

    a2_config = AnalogDesignConfig(
        mode=A2_MODE,
        analog_iteration_count=1,
        robust_reweight_iterations=1,
        lambda_projection_sense=1.0,
        lambda_projection_comm=0.5,
        lambda_softmin=0.25,
    )
    a2 = fit_a2_analog(
        fd,
        channel,
        schedule,
        frequencies,
        28.0e9,
        hardware,
        view,
        a2_config,
        sensing_weights=weights,
    )
    rebuilt_a2 = build_analog_tensor(
        a2.parameters, hardware, view, frequencies, 28.0e9
    )
    assert np.allclose(rebuilt_a2, a2.F_RF_by_rb)
    assert len(a2.audit["robust_reweight_decisions"]) == 1
    components = a2.objective_components
    assert components["a2_total"] == pytest.approx(
        components["a1_total"]
        + components["weighted_projection_sense_component"]
        + components["weighted_projection_comm_component"]
        + components["weighted_softmin_component"]
    )


def _selector_candidate(candidate_id, objective, projection, sensing, accepted=True):
    return {
        "candidate_id": candidate_id,
        "screen": {"accepted": accepted},
        "pre_m4_metrics": {
            "normalized_analog_objective": objective,
            "rho_sense_p10": projection,
            "rho_comm_p10": projection,
            "eta_sense_cov_p10": projection,
            "eta_comm_cov_p10": projection,
            "rho_lambda_sense_p10": projection,
        },
        "m4": {
            "sensing_utility": sensing,
            "all_final_gates_pass": True,
            "runtime_seconds": 1.0,
        },
    }


def test_oracle_and_deployable_selectors_are_labeled_deterministic_and_separate():
    candidates = [
        _selector_candidate("A", 0.2, 0.8, 1.0),
        _selector_candidate("B", 0.1, 0.9, 1.2),
        _selector_candidate("failed", 0.0, 1.0, 10.0, accepted=False),
    ]
    oracle = select_oracle_candidate(candidates)
    pre_m4 = [
        {
            "candidate_id": row["candidate_id"],
            "screen": row["screen"],
            "pre_m4_metrics": row["pre_m4_metrics"],
        }
        for row in candidates
    ]
    metric = select_metric_based_candidate(pre_m4)
    assert oracle["selector"] == ORACLE_SELECTOR
    assert oracle["deployable"] is False
    assert oracle["selected_candidate_id"] == "B"
    assert metric["selector"] == METRIC_SELECTOR
    assert metric["uses_actual_m4_sensing"] is False
    assert metric["selected_candidate_id"] == "B"
    assert "failed" not in metric["candidate_scores"]
    assert select_metric_based_candidate(pre_m4) == metric
    assert selector_regret(oracle, metric, candidates) == pytest.approx(0.0)

    candidates[0]["m4"]["sensing_utility"] = 1000.0
    assert select_metric_based_candidate(pre_m4) == metric
    changed_oracle = select_oracle_candidate(candidates)
    assert changed_oracle["selected_candidate_id"] == "A"
    assert selector_regret(changed_oracle, metric, candidates) == pytest.approx(998.8)


def test_metric_selector_uses_frozen_configuration_only_after_pre_m4_screen():
    candidates = [
        _selector_candidate("A0", 0.1, 0.9, 100.0),
        _selector_candidate("frozen", 0.5, 0.5, 1.0),
    ]
    pre_m4 = [
        {
            "candidate_id": row["candidate_id"],
            "screen": row["screen"],
            "pre_m4_metrics": row["pre_m4_metrics"],
        }
        for row in candidates
    ]
    selected = select_metric_based_candidate(
        pre_m4,
        frozen_candidate_id="frozen",
    )
    assert selected["selected_candidate_id"] == "frozen"
    assert selected["uses_actual_m4_sensing"] is False
    assert selected["selection_policy"] == (
        "frozen_configuration_with_pre_m4_feasibility"
    )

    pre_m4[1]["screen"]["accepted"] = False
    fallback = select_metric_based_candidate(
        pre_m4,
        frozen_candidate_id="frozen",
    )
    assert fallback["selected_candidate_id"] == "A0"
    assert fallback["frozen_candidate_pre_m4_feasible"] is False


def test_communication_screen_rejects_failed_m3_and_accepts_valid_candidate():
    metrics = {
        "projector_audits": [
            {"gram_condition_number_retained": 2.0},
            {"gram_condition_number_retained": 3.0},
        ],
        "aggregate": {"rho_comm": {"minimum": 0.4, "mean": 0.5}},
    }
    audit = {
        "hbf_hardware_feasibility_pass": True,
        "repair_status": "ok",
        "post_repair_hbf_performance": {"gamma_satisfaction_fraction": 1.0},
        "hbf_power_budget_pass": True,
    }
    result = SimpleNamespace(
        status="ok",
        audit=audit,
        F_RF_by_rb=np.ones((2, 3, 1), dtype=complex),
    )
    accepted = communication_feasibility_screen(result, metrics)
    assert accepted["accepted"] is True
    result.status = "failed"
    rejected = communication_feasibility_screen(result, metrics)
    assert rejected["accepted"] is False
    assert "m3_certificate_infeasible" in rejected["rejection_reasons"]
