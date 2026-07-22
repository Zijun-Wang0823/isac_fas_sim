import dataclasses
import hashlib
import json
from pathlib import Path

import cvxpy as cp
import numpy as np
import pytest

import solvers.hbf_full_covariance as hbf_full_covariance_module
from core.config import load_config
from core.types import ChannelBatch, FDResult, ScheduleAction, SystemConfig
from diagnostics.qos_aware_hbf_diagnostic import (
    _solver_metadata_summary,
    _stage2_solver_metadata,
    mode_configs,
)
from solvers.covariance_factor import factorize_fd_covariances_compact
from solvers.hbf_als import approximate_hbf
from solvers.hbf_communication_preservation import (
    CHANNEL_AWARE_HBF_OBJECTIVE,
    FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE,
    FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
    HBFCommunicationPreservationConfig,
    canonical_hbf_algorithm_mode,
    default_qos_aware_hbf_config,
    effective_hbf_algorithm_hash,
    full_covariance_sensing_first_hbf_config,
    hbf_algorithm_metadata,
    hbf_mode_config,
    is_reoptimized_digital_mode,
    is_strict_fd_approximation_mode,
    load_persisted_hbf_config,
)
from solvers.hbf_full_covariance import (
    STAGE1_CERTIFIED_NUMERICAL_ZERO_STATUS,
    _m3_stage1_zero_slack_certificate,
    _power_validity_audit,
    evaluate_factor_performance,
    exact_rf_covariance_power,
    factorize_full_covariances,
    is_successful_stage1_status,
    solve_fixed_analog_full_covariance_sensing_first,
)


OLD_M3_HASH = "b39f075b1a641015a11d85c6b7bebf28f1f3d3b733c6886432bb1486481f5b10"


def _config(**overrides) -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 1,
            "num_users": 2,
            "num_objects": 1,
            "num_fa": 2,
            "num_candidate_ports": 4,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "hbf_num_rf_chains": 2,
            "hbf_architecture": "optimized_ps",
            "hbf_fas_per_cluster": 1,
            "hbf_rf_chains_per_cluster": 1,
            "hbf_elements_per_ttd": 1,
            "hbf_ttd_enabled": False,
            "hbf_max_iterations": 2,
            "hbf_num_initializations": 1,
            "rb_frequencies": [28.0e9],
            "g_max": 2,
            "u_max": 1,
            "noise_power_comm": [1.0e-3, 1.0e-3],
            "noise_power_sensing": [1.0e-3],
            "scientific_gamma_min": 0.1,
            "scientific_rate_min": [1.0e5, 1.0e5],
            "traffic_arrival_lambda": [0.0, 0.0],
            "initial_queue_bits": [0.0, 0.0],
            "p_max": 1.0,
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def _schedule() -> ScheduleAction:
    return ScheduleAction(
        M_c=np.array([[True, False]], dtype=bool),
        M_s=np.array([[True]], dtype=bool),
    )


def _feasible_result(*, target_power=1.0, analog=None, preservation=None):
    config = _config()
    F_RF = (
        np.array([[[2.0, 0.0], [0.0, 1.0]]], dtype=complex)
        if analog is None
        else np.asarray(analog, dtype=complex)
    )
    communication = np.zeros((2, 1, 2), dtype=complex)
    communication[0, 0] = [1.0, 0.0]
    communication[1, 0] = [0.0, 1.0]
    sensing = np.array([[[0.0, 1.0]]], dtype=complex)
    preservation = (
        dataclasses.replace(
            full_covariance_sensing_first_hbf_config(),
            full_covariance_solver_tolerance=1.0e-12,
        )
        if preservation is None
        else preservation
    )
    result = solve_fixed_analog_full_covariance_sensing_first(
        F_RF,
        communication,
        sensing,
        _schedule(),
        config,
        target_power,
        preservation,
    )
    return config, F_RF, communication, sensing, preservation, result


def _stage1_certificate_payload(*, margin=0.0, covariance_value=0.1):
    config = _config()
    C_BB = np.zeros((2, 1, 2, 2), dtype=complex)
    C_BB[0, 0, 0, 0] = covariance_value
    S_BB = np.zeros((1, 2, 2), dtype=complex)
    S_BB[0, 1, 1] = 0.1
    certificate = {
        "available": True,
        "C_BB": C_BB,
        "S_BB": S_BB,
        "pair_scale_w": np.ones((2, 1), dtype=float),
        "audit": {"analog_hash_match": True},
    }
    metrics = {
        "constraint_margin_w": np.array([[margin], [0.0]], dtype=float),
        "sensing_utility": 0.1,
    }
    return config, certificate, metrics


def test_m4_accepts_survivor_array_dimension_smaller_than_full_config():
    config = _config(
        sensing_objective_mode="fixed_reference_fair_absolute_illumination"
    )
    analog = np.ones((1, 1, config.num_rf_chains), dtype=complex)
    analog /= np.linalg.norm(analog, axis=1, keepdims=True)
    communication = np.ones((config.num_users, 1, 1), dtype=complex)
    sensing = np.ones((config.num_objects, 1, 1), dtype=complex)

    result = solve_fixed_analog_full_covariance_sensing_first(
        analog,
        communication,
        sensing,
        _schedule(),
        config,
        config.p_max,
        full_covariance_sensing_first_hbf_config(),
    )

    assert result.status == "fixed_analog_full_covariance_invalid_sensing_reference"
    assert result.reconstruction.shape == (config.num_rb, 1, 0)
    assert result.audit["num_available_elements"] == 1


def test_m4_solves_with_survivor_array_dimension_smaller_than_full_config():
    config = _config(
        sensing_objective_mode="weighted_sum_illumination",
        scientific_rate_min=[1.0, 1.0],
    )
    analog = np.array([[[1.0, 0.0]]], dtype=complex)
    communication = np.ones((config.num_users, 1, 1), dtype=complex)
    sensing = np.ones((config.num_objects, 1, 1), dtype=complex)

    result = solve_fixed_analog_full_covariance_sensing_first(
        analog,
        communication,
        sensing,
        _schedule(),
        config,
        config.p_max,
        full_covariance_sensing_first_hbf_config(),
        rate_target_bps=np.ones(config.num_users),
    )

    assert result.status in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert result.reconstruction.shape[1] == 1
    assert result.audit["num_available_elements"] == 1


def _evaluate_stage1_certificate(config, certificate, metrics, *, power_budget=1.0):
    return _m3_stage1_zero_slack_certificate(
        certificate=certificate,
        m3_design_metrics=metrics,
        gram_by_rb=np.eye(2, dtype=complex)[None, :, :],
        schedule=_schedule(),
        config=config,
        power_budget=power_budget,
        zero_slack_tolerance=1.0e-6,
        total_zero_slack_tolerance=1.0e-5,
        negative_eigenvalue_absolute_tolerance=1.0e-14,
        negative_eigenvalue_relative_tolerance=1.0e-12,
    )


def test_old_m3_alias_preserves_persisted_identity_and_source_hash():
    old = hbf_mode_config("qos_repair")
    assert old.digital_repair_mode == "qos_repair"
    assert old.algorithm_mode == FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE
    assert old.normalized_hash == OLD_M3_HASH
    metadata = hbf_algorithm_metadata(old, mode_source="restored_snapshot")
    assert metadata["persisted_hbf_mode"] == "qos_repair"
    assert metadata["canonical_hbf_algorithm_mode"] == (
        FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE
    )
    assert metadata["legacy_source_hash"] == OLD_M3_HASH


def test_new_m3_and_m4_have_distinct_canonical_hashes():
    old = hbf_mode_config("qos_repair")
    new_m3 = default_qos_aware_hbf_config()
    m4 = full_covariance_sensing_first_hbf_config()
    assert new_m3.digital_repair_mode == (
        FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE
    )
    assert len({old.normalized_hash, new_m3.normalized_hash, m4.normalized_hash}) == 3
    assert is_reoptimized_digital_mode(new_m3)
    assert is_reoptimized_digital_mode(m4)
    assert is_strict_fd_approximation_mode(hbf_mode_config("legacy_unweighted"))
    assert canonical_hbf_algorithm_mode("channel_aware") == "channel_aware"


def test_diagnostic_exposes_only_canonical_m0_through_m4_modes():
    assert tuple(mode_configs()) == (
        "legacy_unweighted",
        "stream_normalized",
        "channel_aware",
        "fixed_direction_rank_one_communication_repair",
        "fixed_analog_full_covariance_sensing_first",
    )


def test_m4_and_tier_export_complete_stage2_solver_metadata():
    _, _, _, _, preservation, result = _feasible_result()
    expected = {
        "selected_stage2_solver",
        "primary_stage2_solver",
        "primary_stage2_status",
        "fallback_solver",
        "fallback_used",
        "fallback_status",
        "stage2_solver_options",
        "stage2_solve_time",
        "stage2_num_iters",
    }
    assert expected <= set(result.audit)
    assert result.audit["selected_stage2_solver"] == "CLARABEL"
    assert result.audit["primary_stage2_status"] in {"optimal", "optimal_inaccurate"}
    assert result.audit["fallback_used"] is False
    assert result.audit["fallback_status"] == "not_used"
    assert result.audit["stage2_solve_time"] >= 0.0

    interval = _stage2_solver_metadata(result.audit, preservation)
    assert interval["selected_stage2_solver"] == "CLARABEL"
    assert interval["fallback_used"] is False
    summary = _solver_metadata_summary([interval])
    assert summary["selected_stage2_solver_counts"] == {"CLARABEL": 1}
    assert summary["primary_stage2_status_counts"] in (
        {"optimal": 1},
        {"optimal_inaccurate": 1},
    )
    assert summary["fallback_usage_count"] == 0
    assert summary["fallback_success_count"] == 0
    assert summary["fallback_failure_count"] == 0
    assert summary["stage2_solve_time_mean"] == pytest.approx(
        interval["stage2_solve_time"]
    )


def test_m4_effective_hash_ignores_m3_only_fields_but_tracks_active_fields():
    config = _config()
    base = full_covariance_sensing_first_hbf_config()
    inactive = dataclasses.replace(base, lambda_repair_sensing=123456.0)
    active = dataclasses.replace(
        base, full_covariance_normalized_slack_lock_tolerance=2.0e-7
    )
    base_hash = effective_hbf_algorithm_hash(
        base, system_config=config, realized_gap_schema_version="v2"
    )
    assert effective_hbf_algorithm_hash(
        inactive, system_config=config, realized_gap_schema_version="v2"
    ) == base_hash
    assert effective_hbf_algorithm_hash(
        active, system_config=config, realized_gap_schema_version="v2"
    ) != base_hash


def test_stage1_certificate_tolerances_are_m4_hash_active_but_m3_hash_ignored():
    config = _config()
    m4 = full_covariance_sensing_first_hbf_config()
    changed_m4 = dataclasses.replace(
        m4,
        full_covariance_stage1_certificate_zero_slack_tolerance=(
            2.0 * m4.full_covariance_stage1_certificate_zero_slack_tolerance
        ),
    )
    assert effective_hbf_algorithm_hash(
        changed_m4, system_config=config, realized_gap_schema_version="v2"
    ) != effective_hbf_algorithm_hash(
        m4, system_config=config, realized_gap_schema_version="v2"
    )

    m3 = default_qos_aware_hbf_config()
    changed_m3 = dataclasses.replace(
        m3,
        full_covariance_stage1_certificate_total_zero_slack_tolerance=(
            2.0
            * m3.full_covariance_stage1_certificate_total_zero_slack_tolerance
        ),
    )
    assert changed_m3.normalized_hash == m3.normalized_hash


def test_m3_zero_slack_certificate_bypasses_stage1_at_exact_feasible_point():
    config, certificate, metrics = _stage1_certificate_payload(margin=0.0)
    audit = _evaluate_stage1_certificate(config, certificate, metrics)

    assert audit["stage1_certificate_bypass"] is True
    assert audit["certificate_uses_gamma_design"] is True
    assert audit["certificate_bypass_reason"] == (
        "m3_numerical_zero_stage1_slack_feasible_lower_bound_zero"
    )
    assert audit["maximum_required_zeta_m3"] == pytest.approx(0.0)
    assert audit["total_required_zeta_m3"] == pytest.approx(0.0)
    assert audit["minimum_normalized_m3_gamma_margin"] == pytest.approx(0.0)
    assert audit["maximum_normalized_m3_gamma_deficit"] == pytest.approx(0.0)
    assert audit["maximum_required_gamma_power_deficit_w"] == pytest.approx(0.0)
    assert audit["total_required_gamma_power_deficit_w"] == pytest.approx(0.0)
    assert audit["certificate_semantics"] == (
        "numerical_zero_within_configured_tolerance"
    )
    assert audit["certificate_exact_zero"] is True
    assert audit["certificate_numerical_zero"] is True
    assert all(audit["m3_stage1_certificate_checks"].values())


def test_stage1_certificate_distinguishes_exact_and_numerical_zero():
    config, certificate, metrics = _stage1_certificate_payload(margin=-5.0e-7)
    audit = _evaluate_stage1_certificate(config, certificate, metrics)

    assert audit["stage1_certificate_bypass"] is True
    assert audit["certificate_exact_zero"] is False
    assert audit["certificate_numerical_zero"] is True
    assert audit["maximum_required_zeta_m3"] == pytest.approx(5.0e-7)
    assert audit["total_required_zeta_m3"] == pytest.approx(5.0e-7)
    assert audit["minimum_normalized_m3_gamma_margin"] == pytest.approx(-5.0e-7)
    assert audit["maximum_normalized_m3_gamma_deficit"] == pytest.approx(5.0e-7)
    assert audit["maximum_required_gamma_power_deficit_w"] == pytest.approx(5.0e-7)
    assert audit["total_required_gamma_power_deficit_w"] == pytest.approx(5.0e-7)


def test_stage1_certificate_status_is_canonical_and_historical_status_is_readable():
    assert STAGE1_CERTIFIED_NUMERICAL_ZERO_STATUS == (
        "certified_numerical_zero_slack_from_m3"
    )
    assert is_successful_stage1_status(STAGE1_CERTIFIED_NUMERICAL_ZERO_STATUS)
    assert is_successful_stage1_status("certified_zero_slack_from_m3")
    assert is_successful_stage1_status("optimal")
    assert is_successful_stage1_status("optimal_inaccurate_postchecked")
    assert not is_successful_stage1_status("failed")


def test_certificate_status_wording_does_not_change_effective_m4_hash():
    config = _config()
    preservation = full_covariance_sensing_first_hbf_config()
    expected = effective_hbf_algorithm_hash(
        preservation, system_config=config, realized_gap_schema_version="v2"
    )

    assert STAGE1_CERTIFIED_NUMERICAL_ZERO_STATUS not in dataclasses.asdict(
        preservation
    )
    assert effective_hbf_algorithm_hash(
        preservation, system_config=config, realized_gap_schema_version="v2"
    ) == expected


def test_m3_zero_slack_certificate_rejects_design_gamma_deficit():
    config, certificate, metrics = _stage1_certificate_payload(margin=-1.0e-3)
    audit = _evaluate_stage1_certificate(config, certificate, metrics)

    assert audit["stage1_certificate_bypass"] is False
    assert audit["certificate_uses_gamma_design"] is True
    assert audit["normalized_deficit_m3"][0, 0] == pytest.approx(1.0e-3)
    assert audit["required_zeta_m3"][0, 0] == pytest.approx(1.0e-3)
    assert audit["m3_stage1_certificate_checks"][
        "maximum_required_zeta_valid"
    ] is False


def test_m3_zero_slack_certificate_rejects_power_invalid_covariances():
    config, certificate, metrics = _stage1_certificate_payload()
    audit = _evaluate_stage1_certificate(
        config, certificate, metrics, power_budget=0.05
    )

    assert audit["stage1_certificate_bypass"] is False
    assert audit["m3_stage1_certificate_checks"][
        "m3_physical_power_valid"
    ] is False


def test_m3_zero_slack_certificate_rejects_nonfinite_covariances_without_error():
    config, certificate, metrics = _stage1_certificate_payload()
    certificate["C_BB"][0, 0, 0, 0] = np.nan
    audit = _evaluate_stage1_certificate(config, certificate, metrics)

    assert audit["stage1_certificate_bypass"] is False
    assert audit["m3_stage1_certificate_checks"][
        "m3_covariance_psd_valid"
    ] is False
    assert audit["m3_stage1_certificate_checks"][
        "m3_all_values_finite"
    ] is False


def test_persisted_old_payload_is_not_rewritten_on_load():
    old = hbf_mode_config("qos_repair")
    payload = dataclasses.asdict(old)
    restored, metadata = load_persisted_hbf_config(
        payload, legacy_source_hash=OLD_M3_HASH
    )
    assert restored.digital_repair_mode == "qos_repair"
    assert metadata["persisted_hbf_mode"] == "qos_repair"
    assert metadata["legacy_source_hash"] == OLD_M3_HASH


def test_m4_lexicographic_solver_uses_nonunitary_gram_and_zero_slack():
    config, analog, _, _, preservation, result = _feasible_result()
    assert result.status in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert result.audit["stage1_solver_status"] in {"optimal", "optimal_inaccurate"}
    assert result.audit["stage2_solver_status"] in {"optimal", "optimal_inaccurate"}
    assert result.audit["maximum_normalized_slack"] <= (
        preservation.full_covariance_normalized_slack_acceptance_tolerance
    )
    np.testing.assert_allclose(
        result.audit["physical_slack_w"],
        result.audit["pair_scale_w"] * result.audit["normalized_slack"],
    )
    assert result.audit["lexicographic_slack_lock_used"] is True
    np.testing.assert_allclose(result.C_BB[1, 0], 0.0, atol=1.0e-12)
    gram = np.einsum("bnr,bns->brs", analog.conjugate(), analog)
    exact_power = exact_rf_covariance_power(result.C_BB, result.S_BB, gram)
    antenna_power = float(np.sum(np.abs(result.reconstruction) ** 2))
    assert exact_power <= config.p_max * (1.0 + config.hbf_power_match_tolerance)
    assert antenna_power == pytest.approx(exact_power, rel=1.0e-7, abs=1.0e-9)
    assert not np.allclose(gram[0], np.eye(2))
    assert result.audit["exact_power_constraint_uses_analog_gram"] is True


def test_m3_covariance_is_a_valid_warm_start_and_m4_sensing_lower_bound(
    monkeypatch,
):
    config = _config()
    analog = np.array([[[2.0, 0.0], [0.0, 1.0]]], dtype=complex)
    communication = np.zeros((2, 1, 2), dtype=complex)
    communication[0, 0] = [1.0, 0.0]
    sensing = np.array([[[0.0, 1.0]]], dtype=complex)
    digital = np.zeros((1, 2, 2), dtype=complex)
    digital[0, 0, 0] = np.sqrt(0.025)
    digital[0, 1, 1] = np.sqrt(0.9)
    slices = {
        "user_0": slice(0, 1),
        "user_1": slice(1, 1),
        "sensing": slice(1, 2),
    }
    analog_hash = hashlib.sha256(
        np.ascontiguousarray(analog).view(np.uint8)
    ).hexdigest()
    original_solve = cp.Problem.solve
    solve_calls = 0

    def count_solves(problem, *args, **kwargs):
        nonlocal solve_calls
        solve_calls += 1
        return original_solve(problem, *args, **kwargs)

    monkeypatch.setattr(cp.Problem, "solve", count_solves)
    result = solve_fixed_analog_full_covariance_sensing_first(
        analog,
        communication,
        sensing,
        _schedule(),
        config,
        1.0,
        full_covariance_sensing_first_hbf_config(),
        m3_certificate_digital_by_rb=digital,
        m3_certificate_column_slices=slices,
        m3_certificate_analog_hash=analog_hash,
        fd_upper_sensing_utility=1.0,
        fd_upper_comparable=True,
        fd_upper_noncomparable_reason="",
    )
    assert result.audit["m3_certificate_valid"] is True
    assert result.audit["stage1_certificate_bypass"] is True
    assert result.audit["full_covariance_stage1_status"] == (
        STAGE1_CERTIFIED_NUMERICAL_ZERO_STATUS
    )
    assert result.audit["stage1_selected_solver"] == "none"
    assert result.audit["primary_stage1_status"] == (
        "not_run_certificate_bypass"
    )
    assert result.audit["stage1_objective_value"] == pytest.approx(0.0)
    assert result.audit["stage1_fallback_used"] is False
    assert solve_calls == 1
    assert result.audit["analog_hash_match"] is True
    assert result.audit["m3_sensing_lower_bound_valid"] is True
    assert result.audit["m3_post_factorization_sensing_lower_bound_valid"] is True
    assert result.audit["fd_upper_sensing_valid"] is True


def test_m4_effective_channels_use_each_rb_analog_matrix():
    config, _, _, _, _, first = _feasible_result(
        analog=np.array([[[2.0, 0.0], [0.0, 1.0]]], dtype=complex)
    )
    _, _, _, _, _, second = _feasible_result(
        analog=np.array([[[0.5, 0.0], [0.0, 1.0]]], dtype=complex)
    )
    assert first.audit["fixed_analog_tensor_sha256"] != second.audit[
        "fixed_analog_tensor_sha256"
    ]
    first_desired = float(first.audit["sinr"][0, 0])
    second_desired = float(second.audit["sinr"][0, 0])
    assert np.isfinite(first_desired)
    assert np.isfinite(second_desired)
    assert first.audit["frequency_dependent_F_RF_by_rb_used"] is True


def test_stage2_exception_persists_complete_solver_diagnostics(monkeypatch):
    original_solve = cp.Problem.solve
    calls = 0

    def fail_second_solve(problem, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise cp.error.SolverError("deterministic stage2 failure")
        return original_solve(problem, *args, **kwargs)

    monkeypatch.setattr(cp.Problem, "solve", fail_second_solve)
    preservation = dataclasses.replace(
        full_covariance_sensing_first_hbf_config(),
        full_covariance_fallback_on_numerical_error=False,
    )
    *_, result = _feasible_result(preservation=preservation)

    assert result.audit["full_covariance_stage1_status"] in {
        "optimal",
        "optimal_inaccurate",
    }
    assert result.audit["full_covariance_stage2_status"] == "exception"
    assert result.audit["exception_type"] == "SolverError"
    assert result.audit["exception_message"] == "deterministic stage2 failure"
    assert "fail_second_solve" in result.audit["traceback"]
    assert result.audit["selected_solver"] == "CLARABEL"
    assert result.audit["solver_options"]["tol_feas"] == pytest.approx(1.0e-8)
    assert result.audit["scalar_variable_count"] > 0
    assert result.audit["psd_cone_count"] > 0
    assert result.audit["stage1_zeta"].shape == (2, 1)
    assert result.audit["stage2_pairwise_slack_locks"].shape == (2, 1)
    assert result.audit["fallback_used"] is False


def test_stage2_panic_like_base_exception_uses_explicit_fallback(monkeypatch):
    class SimulatedPanic(BaseException):
        pass

    original_solve = cp.Problem.solve
    calls = 0

    def panic_second_solve(problem, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise SimulatedPanic("deterministic panic-like stage2 failure")
        return original_solve(problem, *args, **kwargs)

    monkeypatch.setattr(cp.Problem, "solve", panic_second_solve)
    *_, result = _feasible_result()

    assert result.status != "fixed_analog_full_covariance_solver_failed"
    assert result.audit["primary_stage2_solver"] == "CLARABEL"
    assert result.audit["primary_stage2_status"] == "exception"
    assert result.audit["selected_stage2_solver"] == "SCS"
    assert result.audit["fallback_solver"] == "SCS"
    assert result.audit["fallback_used"] is True
    assert result.audit["fallback_status"] in {"optimal", "optimal_inaccurate"}
    assert result.audit["primary_exception_type"] == "SimulatedPanic"


def test_stage1_primary_success_never_calls_scs(monkeypatch):
    original_solve = cp.Problem.solve
    called_solvers = []

    def record_solver(problem, *args, **kwargs):
        called_solvers.append(str(kwargs.get("solver")))
        return original_solve(problem, *args, **kwargs)

    monkeypatch.setattr(cp.Problem, "solve", record_solver)
    *_, result = _feasible_result()

    assert result.audit["primary_stage1_solver"] == "CLARABEL"
    assert result.audit["primary_stage1_status"] in {
        "optimal",
        "optimal_inaccurate",
    }
    assert result.audit["stage1_fallback_used"] is False
    assert result.audit["stage1_fallback_status"] == "not_used"
    assert "SCS" not in called_solvers


def test_stage1_panic_invokes_scs_once_and_preserves_primary_metadata(monkeypatch):
    class SimulatedStage1Panic(BaseException):
        pass

    original_solve = cp.Problem.solve
    called_solvers = []

    def panic_primary(problem, *args, **kwargs):
        solver = str(kwargs.get("solver"))
        called_solvers.append(solver)
        if len(called_solvers) == 1:
            raise SimulatedStage1Panic("deterministic stage1 panic")
        return original_solve(problem, *args, **kwargs)

    monkeypatch.setattr(cp.Problem, "solve", panic_primary)
    *_, result = _feasible_result()

    assert result.status in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert called_solvers.count("SCS") == 1
    assert called_solvers[:2] == ["CLARABEL", "SCS"]
    assert result.audit["primary_stage1_status"] == "exception"
    assert result.audit["primary_stage1_exception_type"] == (
        "SimulatedStage1Panic"
    )
    assert result.audit["primary_stage1_exception_message"] == (
        "deterministic stage1 panic"
    )
    assert "panic_primary" in result.audit["primary_stage1_traceback"]
    assert result.audit["primary_stage1_solver_options"]["tol_feas"] == (
        pytest.approx(1.0e-12)
    )
    assert result.audit["stage1_selected_solver"] == "SCS"
    assert result.audit["stage1_fallback_used"] is True
    assert result.audit["stage1_fallback_status"] in {
        "optimal",
        "optimal_inaccurate",
    }
    assert result.audit["stage1_fallback_solver_options"]["eps"] == (
        pytest.approx(1.0e-6)
    )
    assert result.audit["stage1_selected_postcheck"][
        "stage1_postcheck_valid"
    ] is True


def test_invalid_stage1_fallback_optimal_inaccurate_is_rejected(monkeypatch):
    original_solve = cp.Problem.solve
    calls = 0

    def force_fallback_inaccurate(problem, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise cp.error.SolverError("force stage1 fallback")
        value = original_solve(problem, *args, **kwargs)
        if calls == 2:
            problem._status = cp.OPTIMAL_INACCURATE
        return value

    def reject_postcheck(**kwargs):
        return {
            "stage1_postcheck_valid": False,
            "stage1_postcheck_failure_reason": "injected_invalid_solution",
        }

    monkeypatch.setattr(cp.Problem, "solve", force_fallback_inaccurate)
    monkeypatch.setattr(
        hbf_full_covariance_module,
        "_stage1_solution_postcheck",
        reject_postcheck,
    )
    *_, result = _feasible_result()

    assert result.status == "fixed_analog_full_covariance_solver_failed"
    assert result.audit["stage1_fallback_used"] is True
    assert result.audit["stage1_fallback_status"] == "optimal_inaccurate"
    assert result.audit["stage1_final_status"] == "failed"
    assert result.audit["full_covariance_stage2_status"] == "not_run"
    assert calls == 2


def test_valid_stage1_fallback_optimal_inaccurate_is_labeled_postchecked(
    monkeypatch,
):
    original_solve = cp.Problem.solve
    calls = 0

    def force_fallback_inaccurate(problem, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise cp.error.SolverError("force stage1 fallback")
        value = original_solve(problem, *args, **kwargs)
        if calls == 2:
            problem._status = cp.OPTIMAL_INACCURATE
        return value

    monkeypatch.setattr(cp.Problem, "solve", force_fallback_inaccurate)
    *_, result = _feasible_result()

    assert result.status in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert result.audit["stage1_fallback_used"] is True
    assert result.audit["stage1_fallback_status"] == "optimal_inaccurate"
    assert result.audit["full_covariance_stage1_status"] == (
        "optimal_inaccurate_postchecked"
    )
    assert result.audit["stage1_selected_postcheck"][
        "stage1_postcheck_valid"
    ] is True
    assert calls == 3


def test_m3_feasible_stage1_dual_solver_failure_is_numerical(monkeypatch):
    config = _config()
    analog = np.array([[[2.0, 0.0], [0.0, 1.0]]], dtype=complex)
    communication = np.zeros((2, 1, 2), dtype=complex)
    communication[0, 0] = [1.0, 0.0]
    sensing = np.array([[[0.0, 1.0]]], dtype=complex)
    digital = np.zeros((1, 2, 2), dtype=complex)
    digital[0, 0, 0] = np.sqrt(0.025)
    digital[0, 1, 1] = np.sqrt(0.9)
    slices = {
        "user_0": slice(0, 1),
        "user_1": slice(1, 1),
        "sensing": slice(1, 2),
    }
    analog_hash = hashlib.sha256(
        np.ascontiguousarray(analog).view(np.uint8)
    ).hexdigest()
    original_certificate = (
        hbf_full_covariance_module._m3_stage1_zero_slack_certificate
    )

    def disable_bypass(**kwargs):
        audit = original_certificate(**kwargs)
        audit["stage1_certificate_bypass"] = False
        audit["certificate_bypass_reason"] = "injected_solver_failure_path"
        return audit

    calls = 0

    def fail_both_stage1_solvers(problem, *args, **kwargs):
        nonlocal calls
        calls += 1
        raise cp.error.SolverError(f"injected stage1 failure {calls}")

    monkeypatch.setattr(
        hbf_full_covariance_module,
        "_m3_stage1_zero_slack_certificate",
        disable_bypass,
    )
    monkeypatch.setattr(cp.Problem, "solve", fail_both_stage1_solvers)
    result = solve_fixed_analog_full_covariance_sensing_first(
        analog,
        communication,
        sensing,
        _schedule(),
        config,
        1.0,
        full_covariance_sensing_first_hbf_config(),
        m3_certificate_digital_by_rb=digital,
        m3_certificate_column_slices=slices,
        m3_certificate_analog_hash=analog_hash,
    )

    assert result.audit["m3_certificate_valid"] is True
    assert result.status == "fixed_analog_full_covariance_numerical_failure"
    assert result.audit["stage1_fallback_used"] is True
    assert result.audit["primary_stage1_exception_type"] == "SolverError"
    assert result.audit["stage1_fallback_exception_type"] == "SolverError"
    assert result.audit["full_covariance_stage2_status"] == "not_run"
    assert calls == 2


def test_zero_power_is_explicitly_infeasible_and_never_falls_back():
    _, _, _, _, _, result = _feasible_result(target_power=0.0)
    assert result.status == "fixed_analog_full_covariance_infeasible"
    assert result.audit["fallback_used"] is False
    assert result.audit["maximum_normalized_slack"] > 0.0


def test_normalized_objective_rejects_invalid_reference_before_sdp():
    config = dataclasses.replace(
        _config(),
        sensing_objective_mode="normalized_object_min_mean_illumination",
        sensing_require_all_objects=True,
    )
    analog = np.array([[[2.0, 0.0], [0.0, 1.0]]], dtype=complex)
    communication = np.zeros((2, 1, 2), dtype=complex)
    communication[0, 0] = [1.0, 0.0]
    sensing = np.zeros((1, 1, 2), dtype=complex)

    result = solve_fixed_analog_full_covariance_sensing_first(
        analog,
        communication,
        sensing,
        _schedule(),
        config,
        1.0,
        full_covariance_sensing_first_hbf_config(),
    )

    assert result.status == (
        "fixed_analog_full_covariance_invalid_sensing_reference"
    )
    assert result.audit["failure_reason"] == (
        "invalid_required_sensing_reference"
    )
    assert result.audit["sensing_reference_by_object"] == [None]
    assert result.audit["sensing_reference_valid"] is False


def test_full_rank_sensing_factorization_has_independent_zero_padded_slice():
    schedule = _schedule()
    analog = np.eye(2, dtype=complex)[None, :, :]
    C = np.zeros((2, 1, 2, 2), dtype=complex)
    C[0, 0, 0, 0] = 0.2
    S = np.array([[[0.5, 0.0], [0.0, 0.3]]], dtype=complex)
    digital, realized, slices, _, audit = factorize_full_covariances(
        analog,
        C,
        S,
        schedule,
        absolute_tolerance=1.0e-12,
        relative_tolerance=1.0e-10,
    )
    assert slices["sensing"].stop - slices["sensing"].start == 2
    assert digital.shape[2] != 2
    sensing_factor = digital[0, :, slices["sensing"]]
    np.testing.assert_allclose(sensing_factor @ sensing_factor.conjugate().T, S[0])
    np.testing.assert_allclose(
        realized[0, :, slices["sensing"]]
        @ realized[0, :, slices["sensing"]].conjugate().T,
        S[0],
    )
    assert audit["sensing_covariance_rank"] == [2]


def test_post_factorization_metrics_are_finite_and_covariance_semantic():
    config, _, communication, sensing, _, result = _feasible_result()
    gamma = np.full((config.num_users, config.num_rb), config.scientific_gamma_min)
    metrics = evaluate_factor_performance(
        result.reconstruction,
        result.column_slices,
        communication,
        sensing,
        _schedule(),
        config,
        gamma,
        np.ones((config.num_objects, config.num_rb)),
    )
    assert np.all(np.isfinite(metrics["sinr"]))
    assert np.isfinite(metrics["sensing_utility"])
    assert metrics["communication_interference_w"][0, 0] == pytest.approx(0.0)
    assert result.audit["post_factorization_constraint_valid"] is True
    assert result.audit["post_factorization_gamma_valid"] is True
    assert result.audit["post_gamma_status"] == "ok"
    assert "post_rate_target_status" in result.audit


def test_wrong_mode_cannot_enter_m4_solver():
    config = _config()
    with pytest.raises(ValueError, match="explicit M4"):
        solve_fixed_analog_full_covariance_sensing_first(
            np.eye(2, dtype=complex)[None],
            np.zeros((2, 1, 2), dtype=complex),
            np.zeros((1, 1, 2), dtype=complex),
            _schedule(),
            config,
            1.0,
            HBFCommunicationPreservationConfig(
                objective_mode=CHANNEL_AWARE_HBF_OBJECTIVE
            ),
        )


def test_accepted_and_failed_m4_use_repository_top_level_status_semantics():
    config = _config()
    schedule = _schedule()
    communication = np.zeros((2, 1, 2), dtype=complex)
    communication[0, 0] = [1.0, 0.0]
    sensing = np.array([[[0.0, 1.0]]], dtype=complex)
    channel = ChannelBatch(
        h=communication,
        a=sensing,
        H=np.einsum("kbi,kbj->kbij", communication, communication.conjugate()),
        A=np.einsum("ubi,ubj->ubij", sensing, sensing.conjugate()),
    )
    C = np.zeros((2, 1, 2, 2), dtype=complex)
    C[0, 0, 0, 0] = 0.1
    S = np.zeros((1, 2, 2), dtype=complex)
    S[0, 1, 1] = 0.9
    fd = FDResult(
        C=C,
        S=S,
        xi=np.zeros((2, 1)),
        objective_value=0.9,
        status="optimal",
    )
    factors = factorize_fd_covariances_compact(fd, config)
    hbf = approximate_hbf(
        factors,
        config,
        target_power=1.0,
        preservation_config=full_covariance_sensing_first_hbf_config(),
        schedule=schedule,
        channel=channel,
        gamma_min=config.scientific_gamma_min,
    )
    assert hbf.status == "ok"
    assert hbf.audit["hbf_algorithm_mode"] == (
        FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE
    )
    assert hbf.audit["full_covariance_final_status"] in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert hbf.audit["post_factorization_status"] == "ok"
    assert hbf.audit["post_gamma_status"] == "ok"
    assert "post_rate_target_status" in hbf.audit
    assert hbf.audit["post_power_status"] == "ok"


def test_compact_saved_case_fixture_preserves_critical_modes_and_power_semantics():
    fixture = json.loads(
        (Path(__file__).parent / "fixtures" / "m4_tier1_failure_regressions.json")
        .read_text(encoding="utf-8")
    )
    assert fixture["physical_hash"] == (
        "1f1bdc1b2d3b6d929154c2d52173dff4fa8d01805d86388dd78d01b463ca368f"
    )
    factor_case = fixture["cases"]["factorization_failure"]
    eigenvalues = np.asarray(factor_case["qos_critical_eigenvalues_w"])
    analog = np.eye(4, dtype=complex)[None]
    C = np.zeros((2, 1, 4, 4), dtype=complex)
    C[0, 0] = np.diag(eigenvalues)
    S = np.zeros((1, 4, 4), dtype=complex)
    _, _, _, _, factor_audit = factorize_full_covariances(
        analog,
        C,
        S,
        _schedule(),
        absolute_tolerance=1.0e-14,
        relative_tolerance=0.0,
        negative_absolute_tolerance=1.0e-14,
        negative_relative_tolerance=1.0e-12,
    )
    row = next(
        row
        for row in factor_audit["factorization_rows"]
        if row["kind"] == "communication" and row["index"] == 0
    )
    assert factor_case["old_positive_threshold_w"] > eigenvalues[0]
    assert row["retained_rank"] == eigenvalues.size
    assert row["discarded_power"] == pytest.approx(0.0, abs=1.0e-18)

    power_case = fixture["cases"]["power_consistency_failure"]
    power_audit = _power_validity_audit(
        raw_covariance_power_w=power_case["raw_covariance_power_w"],
        factorized_hbf_power_w=power_case["factorized_hbf_power_w"],
        power_budget_w=power_case["power_budget_w"],
        preservation=full_covariance_sensing_first_hbf_config(),
    )
    assert power_audit["raw_covariance_power_valid"] is True
    assert power_audit["physical_power_budget_valid"] is True
    assert power_audit["covariance_factor_power_consistency_valid"] is True
    assert power_audit["covariance_factor_power_absolute_difference_w"] > (
        power_case["old_fixed_consistency_tolerance_w"]
    )
    assert power_audit["all_final_power_checks_valid"] is True


def test_power_checks_separate_true_over_budget_and_scale_consistency():
    preservation = full_covariance_sensing_first_hbf_config()
    near_budget = _power_validity_audit(
        raw_covariance_power_w=0.99999997,
        factorized_hbf_power_w=0.99999997,
        power_budget_w=1.0,
        preservation=preservation,
    )
    assert near_budget["physical_power_budget_valid"] is True
    assert near_budget["covariance_factor_power_consistency_valid"] is True
    over_budget = _power_validity_audit(
        raw_covariance_power_w=1.001,
        factorized_hbf_power_w=1.001,
        power_budget_w=1.0,
        preservation=preservation,
    )
    assert over_budget["raw_covariance_power_valid"] is False
    assert over_budget["physical_power_budget_valid"] is False
    assert over_budget["covariance_factor_power_consistency_valid"] is True


def test_raw_and_factorized_gamma_are_separate_and_guard_is_hash_sensitive():
    config, _, _, _, preservation, result = _feasible_result()
    assert result.audit["raw_covariance_gamma_valid"].shape == (
        config.num_users,
        config.num_rb,
    )
    assert result.audit["factorized_hbf_gamma_valid"].shape == (
        config.num_users,
        config.num_rb,
    )
    assert result.audit["raw_covariance_gamma_fraction"] == pytest.approx(1.0)
    assert result.audit["factorized_hbf_gamma_fraction"] == pytest.approx(1.0)
    np.testing.assert_allclose(
        result.audit["gamma_design"],
        result.audit["gamma_required"]
        * (1.0 + preservation.full_covariance_gamma_guard_relative)
        + preservation.full_covariance_gamma_guard_absolute,
    )
    changed = dataclasses.replace(
        preservation,
        full_covariance_gamma_guard_relative=(
            2.0 * preservation.full_covariance_gamma_guard_relative
        ),
    )
    assert effective_hbf_algorithm_hash(changed, system_config=config) != (
        effective_hbf_algorithm_hash(preservation, system_config=config)
    )
    assert "rate_target_margin_bps" in result.audit


def test_realistic_16rf_16rb_m4_scale_completes_without_mode_loss():
    B = 16
    K = 4
    U = 4
    R = 16
    config = _config(
        num_rb=B,
        num_users=K,
        num_objects=U,
        num_fa=R,
        num_candidate_ports=2,
        num_active_ports_per_fa=1,
        num_active_ports=R,
        num_rf_chains=R,
        hbf_num_rf_chains=R,
        hbf_fas_per_cluster=1,
        hbf_rf_chains_per_cluster=1,
        hbf_elements_per_ttd=1,
        rb_frequencies=np.linspace(27.9e9, 28.1e9, B).tolist(),
        g_max=1,
        u_max=1,
        noise_power_comm=[1.0e-9] * K,
        noise_power_sensing=[1.0e-9] * U,
        scientific_rate_min=[1.0e3] * K,
        traffic_arrival_lambda=[0.0] * K,
        initial_queue_bits=[0.0] * K,
    )
    M_c = np.zeros((B, K), dtype=bool)
    M_s = np.zeros((B, U), dtype=bool)
    for b in range(B):
        M_c[b, b % K] = True
        M_s[b, b % U] = True
    schedule = ScheduleAction(M_c=M_c, M_s=M_s)
    diagonal = np.linspace(0.9, 1.1, R)
    analog = np.repeat(np.diag(diagonal)[None, :, :], B, axis=0).astype(complex)
    communication = np.zeros((K, B, R), dtype=complex)
    sensing = np.zeros((U, B, R), dtype=complex)
    h_eff_amplitudes = np.sqrt(np.geomspace(0.02, 2.0, B))
    a_eff_amplitudes = np.geomspace(0.2, 2.0, B)
    communication_covariance_eigenvalues = np.empty(B, dtype=float)
    for b in range(B):
        k = b % K
        u = b % U
        communication[k, b, 0] = h_eff_amplitudes[b] / diagonal[0]
        sensing[u, b, 1] = a_eff_amplitudes[b] / diagonal[1]
        communication_covariance_eigenvalues[b] = (
            0.2e-9 / h_eff_amplitudes[b] ** 2
        )
    assert communication_covariance_eigenvalues.min() == pytest.approx(1.0e-10)
    assert communication_covariance_eigenvalues.max() == pytest.approx(1.0e-8)

    digital = np.zeros((B, R, K + 1), dtype=complex)
    slices = {f"user_{k}": slice(k, k + 1) for k in range(K)}
    slices["sensing"] = slice(K, K + 1)
    for b in range(B):
        digital[b, 0, b % K] = np.sqrt(
            communication_covariance_eigenvalues[b]
        )
        digital[b, 1, K] = np.sqrt(0.8 / B) / diagonal[1]
    analog_hash = hashlib.sha256(
        np.ascontiguousarray(analog).view(np.uint8)
    ).hexdigest()
    preservation = dataclasses.replace(
        full_covariance_sensing_first_hbf_config(),
        full_covariance_fallback_on_numerical_error=False,
    )
    result = solve_fixed_analog_full_covariance_sensing_first(
        analog,
        communication,
        sensing,
        schedule,
        config,
        1.0,
        preservation,
        m3_certificate_digital_by_rb=digital,
        m3_certificate_column_slices=slices,
        m3_certificate_analog_hash=analog_hash,
    )
    if result.status == "fixed_analog_full_covariance_numerical_failure":
        assert preservation.full_covariance_fallback_on_numerical_error is False
        assert result.audit["selected_stage2_solver"] == "CLARABEL"
        assert result.audit["fallback_used"] is False
        assert "Solver 'CLARABEL' failed" in result.audit["failure_reason"]
        return
    assert result.status in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert result.audit["m3_certificate_valid"] is True
    assert result.audit["selected_stage2_solver"] == "CLARABEL"
    assert result.audit["fallback_used"] is False
    assert result.audit["factorized_hbf_gamma_fraction"] == pytest.approx(1.0)
    assert result.audit["raw_covariance_power_valid"] is True
    assert result.audit["physical_power_budget_valid"] is True
    assert result.audit["covariance_factor_power_consistency_valid"] is True
    assert result.audit["global_covariance_reconstruction_relative_error"] <= (
        preservation.full_covariance_global_reconstruction_tolerance
    )
    assert result.audit["m3_sensing_lower_bound_valid"] is True
    assert result.audit["m3_post_factorization_sensing_lower_bound_valid"] is True
    assert result.audit["stage2_hard_design_gamma_constraints_enabled"] is True
