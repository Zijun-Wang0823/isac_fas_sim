import dataclasses
import hashlib

import cvxpy as cp
import numpy as np
import pytest

from core.config import load_config
from core.sensing_objective import (
    FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION,
    FixedSensingReference,
    SensingObjectiveContext,
)
from core.types import ScheduleAction, SystemConfig
from solvers.hbf_communication_preservation import (
    LEGACY_NORMALIZED_MATRIX_SENSING_EPIGRAPH,
    SCALED_SCALAR_PHASE1_SENSING_EPIGRAPH,
    STABLE_IDENTITY_STAGE2_HBF_ALGORITHM_HASH_SCHEMA,
    effective_hbf_algorithm_hash,
    full_covariance_sensing_first_hbf_config,
    resolve_hbf_algorithm_provenance,
)
from solvers.hbf_full_covariance import (
    _build_scaled_sensing_epigraph,
    _solve_phase1_with_recovery,
    deterministic_sensing_object_scales,
    solve_fixed_analog_full_covariance_sensing_first,
)


def _context(
    *,
    fixed_reference: np.ndarray,
    current_reference: np.ndarray,
    fairness_ratio: float = 0.95,
) -> SensingObjectiveContext:
    fixed = np.asarray(fixed_reference, dtype=float)
    current = np.asarray(current_reference, dtype=float)
    count = fixed.size
    return SensingObjectiveContext(
        mode=FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
        schema_version=FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION,
        min_weight=1.0,
        mean_weight=0.05,
        absolute_secondary_cap=1.0,
        reference_epsilon=1.0e-12,
        required_object_indices=tuple(range(count)),
        assigned_rb_count_by_object=np.ones(count, dtype=int),
        assignment_mask=np.ones((count, 1), dtype=bool),
        sensing_weights=np.ones((count, 1), dtype=float),
        reference_by_object=fixed.copy(),
        reference_efficiency_by_object_rb=fixed[:, None],
        current_reference_by_object=current.copy(),
        current_reference_efficiency_by_object_rb=current[:, None],
        fixed_reference_by_object=fixed.copy(),
        fixed_reference_efficiency_by_object_rb=fixed[:, None],
        fixed_reference_geometry="test_geometry",
        fixed_reference_analog_mode="test_analog",
        fixed_reference_hash="test_reference_hash",
        fixed_reference_valid=True,
        relative_fairness_ratio=fairness_ratio,
        relative_fairness_penalty_weight=0.05,
        absolute_floor_enabled=False,
        absolute_floor=None,
        absolute_floor_lock_tolerance=1.0e-8,
        absolute_floor_penalty_weight=1.0,
        required_object_coverage_valid=True,
        reference_valid=True,
        status="ok",
    )


def _fixed_config() -> SystemConfig:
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
            "sensing_objective_mode": (
                FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION
            ),
            "sensing_absolute_floor_enabled": False,
            "sensing_absolute_floor": None,
            "sensing_require_all_objects": True,
        }
    )
    return SystemConfig.from_dict(raw)


def _fixed_reference_case(*, scaled: bool):
    config = _fixed_config()
    analog = np.array([[[2.0, 0.0], [0.0, 1.0]]], dtype=complex)
    communication = np.zeros((2, 1, 2), dtype=complex)
    communication[0, 0] = [1.0, 0.0]
    communication[1, 0] = [0.0, 1.0]
    sensing = np.array([[[0.0, 1.0]]], dtype=complex)
    schedule = ScheduleAction(
        M_c=np.array([[True, False]], dtype=bool),
        M_s=np.array([[True]], dtype=bool),
    )
    digital = np.zeros((1, 2, 2), dtype=complex)
    digital[0, 0, 0] = np.sqrt(0.05)
    digital[0, 1, 1] = np.sqrt(0.10)
    slices = {
        "user_0": slice(0, 1),
        "user_1": slice(1, 1),
        "sensing": slice(1, 2),
    }
    analog_hash = hashlib.sha256(
        np.ascontiguousarray(analog).view(np.uint8)
    ).hexdigest()
    reference = FixedSensingReference(
        geometry="full_aperture_uniform",
        analog_mode="frozen_a2",
        reference_hash="deterministic_test_reference",
        efficiency_by_object_rb=np.ones((1, 1), dtype=float),
        reference_by_object=np.ones(1, dtype=float),
        schedule_hash="deterministic_test_schedule",
        valid=True,
        status="ok",
    )
    preservation = full_covariance_sensing_first_hbf_config()
    if not scaled:
        preservation = dataclasses.replace(
            preservation,
            m4_sensing_epigraph_mode=(
                LEGACY_NORMALIZED_MATRIX_SENSING_EPIGRAPH
            ),
            m4_phase1_enabled=False,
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
        rate_target_bps=np.asarray(config.scientific_rate_min, dtype=float),
        fixed_sensing_reference=reference,
    )
    return config, preservation, result


def test_object_scale_is_deterministic_and_derived_from_physical_inputs():
    coefficients = np.array([[2.0e-9, 4.0e-9], [3.0e-8, 1.0e-8]])
    fixed = np.array([8.0e-9, 2.0e-8])
    current = np.array([6.0e-9, 4.0e-8])
    first = deterministic_sensing_object_scales(
        coefficients, fixed, current, 2.0, 1.0e-12
    )
    second = deterministic_sensing_object_scales(
        coefficients.copy(), fixed.copy(), current.copy(), 2.0, 1.0e-12
    )
    expected = np.maximum.reduce(
        (2.0 * coefficients.max(axis=1), fixed + 1.0e-12, current + 1.0e-12)
    )
    assert np.array_equal(first, second)
    assert first == pytest.approx(expected, rel=0.0, abs=0.0)


def test_scaled_absolute_min_and_capped_secondary_epigraph_are_equivalent():
    fixed = np.array([2.0e-9, 5.0e-9])
    epsilon = 1.0e-12
    q_abs = np.array([0.6, 1.4])
    illumination = (fixed + epsilon) * q_abs
    context = _context(
        fixed_reference=fixed,
        current_reference=illumination - epsilon,
        fairness_ratio=0.95,
    )
    epigraph = _build_scaled_sensing_epigraph(
        sensing_by_object=[cp.Constant(value) for value in illumination],
        coefficient_spectral_norm_by_object_rb=np.array([[2.0e-9], [5.0e-9]]),
        sensing_context=context,
        power_budget=1.0,
    )
    problem = cp.Problem(cp.Maximize(epigraph["objective"]), epigraph["full_constraints"])
    problem.solve(solver="CLARABEL")

    expected = q_abs.min() + 0.05 * np.minimum(q_abs, 1.0).mean()
    assert problem.status == cp.OPTIMAL
    assert problem.value == pytest.approx(expected, rel=1.0e-6, abs=1.0e-7)
    assert epigraph["tau"].value == pytest.approx(q_abs.min(), abs=1.0e-7)
    assert epigraph["capped"].value == pytest.approx(
        np.minimum(q_abs, 1.0), abs=1.0e-7
    )
    assert epigraph["relative_quality"].value == pytest.approx(
        np.ones(2), abs=1.0e-7
    )


def test_scaled_relative_fairness_matches_scalar_definition():
    fixed = np.array([1.0e-8, 1.0e-8])
    current = np.array([1.0e-8, 1.0e-8])
    context = _context(
        fixed_reference=fixed,
        current_reference=current,
        fairness_ratio=0.95,
    )
    illumination = (current + context.reference_epsilon) * np.array([0.1, 1.9])
    epigraph = _build_scaled_sensing_epigraph(
        sensing_by_object=[cp.Constant(value) for value in illumination],
        coefficient_spectral_norm_by_object_rb=np.ones((2, 1)) * 1.0e-8,
        sensing_context=context,
        power_budget=1.0,
    )
    problem = cp.Problem(cp.Maximize(epigraph["objective"]), epigraph["full_constraints"])
    problem.solve(solver="CLARABEL")
    assert problem.status in {cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE}


def test_scaled_epigraph_does_not_divide_sensing_matrices_by_references():
    context = _context(
        fixed_reference=np.array([2.0e-12, 3.0e-12]),
        current_reference=np.array([4.0e-12, 5.0e-12]),
    )
    epigraph = _build_scaled_sensing_epigraph(
        sensing_by_object=[cp.Constant(2.0e-12), cp.Constant(3.0e-12)],
        coefficient_spectral_norm_by_object_rb=np.ones((2, 1)) * 1.0e-12,
        sensing_context=context,
        power_budget=1.0,
    )
    assert epigraph["audit"]["sensing_matrix_division_by_fixed_reference"] is False
    assert epigraph["audit"]["sensing_matrix_division_by_current_reference"] is False
    assert np.all(np.isfinite(epigraph["object_scales"]))


def test_phase1_recovery_preserves_material_sensing_slack_for_classification():
    preservation = full_covariance_sensing_first_hbf_config()
    slack = cp.Variable(nonneg=True, name="test_phase1_sensing_slack")
    problem = cp.Problem(cp.Minimize(slack), [slack >= 0.25])

    def evaluate():
        value = float(slack.value)
        return {
            "trustworthy": True,
            "zero_sensing_slack": value <= preservation.m4_phase1_slack_tolerance,
            "maximum_sensing_slack": value,
            "first_failed_invariant": "material_sensing_phase1_slack",
        }

    candidate, attempts = _solve_phase1_with_recovery(
        problem, preservation, phase="phase1a_test", evaluate_candidate=evaluate
    )
    assert candidate is not None
    assert candidate["zero_sensing_slack"] is False
    assert candidate["maximum_sensing_slack"] == pytest.approx(0.25, abs=1.0e-8)
    assert attempts[0]["candidate_trustworthy"] is True


def test_scaled_phase1_zero_slack_anchor_and_diagnostic_families():
    _, _, result = _fixed_reference_case(scaled=True)
    assert result.status in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert result.audit["phase1a_status"] == "zero_slack_feasible"
    assert result.audit["phase1a_candidate"]["zero_sensing_slack"] is True
    assert result.audit["phase1a_anchor_warm_start_propagated"] is True
    assert result.audit["phase1b_status"] == "diagnostic_complete"
    assert result.audit["phase1b_accepted_as_m4_solution"] is False
    phase1b = result.audit["phase1b_candidate"]
    assert {
        "relative_fairness_slack_by_object",
        "absolute_min_epigraph_slack_by_object",
        "communication_margin_slack_by_pair",
        "rate_slack_by_user",
        "power_slack",
    } <= set(phase1b)
    assert result.audit["sensing_matrix_division_by_fixed_reference"] is False


def test_legacy_and_scaled_fixed_reference_controls_are_equivalent():
    _, _, legacy = _fixed_reference_case(scaled=False)
    _, _, scaled = _fixed_reference_case(scaled=True)
    valid = {"full_covariance_optimal", "full_covariance_optimal_inaccurate"}
    assert legacy.status in valid
    assert scaled.status in valid
    assert scaled.objective_value == pytest.approx(
        legacy.objective_value, rel=5.0e-5, abs=5.0e-6
    )
    for key in (
        "q_abs_raw_by_object",
        "q_abs_capped_raw_by_object",
        "q_rel_raw_by_object",
        "gamma_required",
        "actual_rate_bps",
    ):
        assert np.asarray(scaled.audit[key], dtype=float) == pytest.approx(
            np.asarray(legacy.audit[key], dtype=float), rel=5.0e-5, abs=5.0e-6
        )
    assert scaled.audit["solved_exact_power_w"] == pytest.approx(
        legacy.audit["solved_exact_power_w"], rel=5.0e-5, abs=5.0e-6
    )


def test_scaled_epigraph_changes_only_m4_formulation_provenance():
    config = _fixed_config()
    scaled = full_covariance_sensing_first_hbf_config()
    legacy = dataclasses.replace(
        scaled,
        m4_sensing_epigraph_mode=LEGACY_NORMALIZED_MATRIX_SENSING_EPIGRAPH,
        m4_phase1_enabled=False,
    )
    assert scaled.m4_sensing_epigraph_mode == SCALED_SCALAR_PHASE1_SENSING_EPIGRAPH
    assert effective_hbf_algorithm_hash(
        scaled, system_config=config, realized_gap_schema_version="v2"
    ) != effective_hbf_algorithm_hash(
        legacy, system_config=config, realized_gap_schema_version="v2"
    )
    provenance = resolve_hbf_algorithm_provenance(
        scaled, system_config=config, realized_gap_schema_version="v2"
    )
    assert provenance["hbf_algorithm_hash_schema"] == (
        STABLE_IDENTITY_STAGE2_HBF_ALGORITHM_HASH_SCHEMA
    )
