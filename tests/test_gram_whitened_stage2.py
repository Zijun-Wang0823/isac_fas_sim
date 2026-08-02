import dataclasses
import hashlib

import numpy as np
import pytest

from core.config import load_config
from core.types import ScheduleAction, SystemConfig
from solvers.hbf_communication_preservation import (
    GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION,
    SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    effective_hbf_algorithm_hash,
    full_covariance_sensing_first_hbf_config,
    resolve_hbf_algorithm_provenance,
    scaled_identity_v11_hbf_config,
    scaled_identity_v9_hbf_config,
)
from solvers.hbf_full_covariance import (
    _failed_result,
    _deterministic_column_phase_normalization,
    _gram_identity_transform,
    _gram_orthonormal_transform,
    _gram_whitening_transform,
    _hermitian,
    solve_fixed_analog_full_covariance_sensing_first,
)


def _config() -> SystemConfig:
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
                "normalized_object_min_mean_illumination"
            ),
            "sensing_min_weight": 1.0,
            "sensing_mean_weight": 0.05,
            "sensing_require_all_objects": True,
        }
    )
    return SystemConfig.from_dict(raw)


def _certified_case(
    parameterization: str,
    *,
    analog: np.ndarray | None = None,
    preservation_config=None,
):
    config = _config()
    if analog is None:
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
    preservation = dataclasses.replace(
        (
            full_covariance_sensing_first_hbf_config()
            if preservation_config is None
            else preservation_config
        ),
        m4_stage2_parameterization=parameterization,
        full_covariance_solver_tolerance=1.0e-10,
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
    )
    return config, preservation, result


def _full_rank_transform():
    gram = np.array([[4.0, 0.2], [0.2, 1.0]], dtype=complex)
    return gram, _gram_whitening_transform(
        gram, relative_eigenvalue_floor=1.0e-10
    )


def test_full_rank_gram_whitening():
    gram, transform = _full_rank_transform()
    identity = transform.whitening.conjugate().T @ gram @ transform.whitening
    assert transform.rank == 2
    assert np.allclose(identity, np.eye(2), rtol=0.0, atol=1.0e-12)


def test_rank_deficient_gram_whitening_uses_positive_subspace_only():
    gram = np.diag([4.0, 0.0]).astype(complex)
    transform = _gram_whitening_transform(
        gram, relative_eigenvalue_floor=1.0e-10
    )
    assert transform.rank == 1
    assert transform.whitening.shape == (2, 1)
    assert transform.residual <= 1.0e-12


def test_gram_whitening_preserves_physical_power():
    gram, transform = _full_rank_transform()
    X = np.array([[0.3, 0.04j], [-0.04j, 0.2]], dtype=complex)
    covariance = transform.whitening @ X @ transform.whitening.conjugate().T
    assert np.real(np.trace(gram @ covariance)) == pytest.approx(
        np.real(np.trace(X)), abs=1.0e-12
    )


def test_orthonormal_subspace_uses_exact_gram_power_metric():
    gram, _ = _full_rank_transform()
    transform = _gram_orthonormal_transform(
        gram, relative_eigenvalue_floor=1.0e-10
    )
    identity = transform.basis.conjugate().T @ transform.basis
    exact_metric = transform.basis.conjugate().T @ gram @ transform.basis
    assert np.allclose(identity, np.eye(2), rtol=0.0, atol=1.0e-12)
    assert np.allclose(
        transform.power_metric, exact_metric, rtol=0.0, atol=1.0e-12
    )
    assert transform.parameterization == (
        GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )


def test_deterministic_column_phase_normalization_is_idempotent():
    vectors = np.array(
        [
            [0.5j, -0.1 + 0.2j],
            [0.5, -0.8j],
            [0.1, 0.3],
        ],
        dtype=complex,
    )
    normalized = _deterministic_column_phase_normalization(vectors)
    repeated = _deterministic_column_phase_normalization(normalized)
    assert np.allclose(normalized, repeated, rtol=0.0, atol=1.0e-15)
    assert np.allclose(
        normalized @ normalized.conjugate().T,
        vectors @ vectors.conjugate().T,
        rtol=0.0,
        atol=1.0e-15,
    )
    for column_index in range(normalized.shape[1]):
        pivot_index = int(np.argmax(np.abs(normalized[:, column_index])))
        pivot = normalized[pivot_index, column_index]
        assert pivot.imag == 0.0
        assert pivot.real >= 0.0


def test_identity_basis_uses_exact_gram_metric_without_dimension_change():
    gram, _ = _full_rank_transform()
    transform = _gram_identity_transform(
        gram, relative_eigenvalue_floor=1.0e-10
    )
    assert transform.rank == gram.shape[0]
    assert transform.basis.shape == gram.shape
    assert np.array_equal(transform.basis, np.eye(gram.shape[0]))
    assert np.allclose(
        transform.power_metric, gram, rtol=0.0, atol=1.0e-15
    )
    assert transform.parameterization == (
        IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )


def test_identity_basis_rejects_discarded_gram_mode():
    with pytest.raises(ValueError, match="identity_zero_slack_not_applicable"):
        _gram_identity_transform(
            np.diag([1.0, 0.0]).astype(complex),
            relative_eigenvalue_floor=1.0e-10,
        )


def test_whitened_and_orthonormal_variables_map_to_same_covariance():
    gram, whitened = _full_rank_transform()
    orthonormal = _gram_orthonormal_transform(
        gram, relative_eigenvalue_floor=1.0e-10
    )
    factor = np.array([[0.5, 0.1j], [0.2, -0.3j]])
    X_whitened = factor @ factor.conjugate().T
    inverse_sqrt = np.diag(
        1.0 / np.sqrt(whitened.positive_eigenvalues)
    )
    X_orthonormal = inverse_sqrt @ X_whitened @ inverse_sqrt
    covariance_whitened = (
        whitened.basis @ X_whitened @ whitened.basis.conjugate().T
    )
    covariance_orthonormal = (
        orthonormal.basis
        @ X_orthonormal
        @ orthonormal.basis.conjugate().T
    )
    inverse_map = (
        np.diag(np.sqrt(whitened.positive_eigenvalues))
        @ X_orthonormal
        @ np.diag(np.sqrt(whitened.positive_eigenvalues))
    )
    assert np.allclose(
        covariance_whitened, covariance_orthonormal, rtol=0.0, atol=1.0e-12
    )
    assert np.allclose(inverse_map, X_whitened, rtol=0.0, atol=1.0e-12)
    assert np.real(np.trace(gram @ covariance_orthonormal)) == pytest.approx(
        np.real(np.trace(orthonormal.power_metric @ X_orthonormal)),
        abs=1.0e-12,
    )


def test_whitened_and_identity_variables_map_to_same_covariance():
    gram, whitened = _full_rank_transform()
    identity = _gram_identity_transform(
        gram, relative_eigenvalue_floor=1.0e-10
    )
    factor = np.array([[0.5, 0.1j], [0.2, -0.3j]])
    X_whitened = factor @ factor.conjugate().T
    covariance_whitened = (
        whitened.basis @ X_whitened @ whitened.basis.conjugate().T
    )
    X_identity = covariance_whitened
    covariance_identity = (
        identity.basis @ X_identity @ identity.basis.conjugate().T
    )
    assert np.allclose(
        covariance_whitened, covariance_identity, rtol=0.0, atol=1.0e-12
    )
    assert np.real(np.trace(gram @ covariance_identity)) == pytest.approx(
        np.real(np.trace(identity.power_metric @ X_identity)),
        abs=1.0e-12,
    )


def test_gram_whitening_preserves_communication_trace():
    _, transform = _full_rank_transform()
    h = np.array([1.0 + 0.2j, -0.3j])
    Q = np.outer(h, h.conjugate())
    X = np.array([[0.4, 0.03], [0.03, 0.1]], dtype=complex)
    covariance = transform.whitening @ X @ transform.whitening.conjugate().T
    transformed_Q = transform.whitening.conjugate().T @ Q @ transform.whitening
    assert np.trace(Q @ covariance) == pytest.approx(
        np.trace(transformed_Q @ X), abs=1.0e-12
    )


def test_gram_whitening_preserves_sensing_trace():
    _, transform = _full_rank_transform()
    a = np.array([0.4 - 0.1j, 0.8j])
    A = np.outer(a, a.conjugate())
    X = np.array([[0.2, -0.02j], [0.02j, 0.3]], dtype=complex)
    covariance = transform.whitening @ X @ transform.whitening.conjugate().T
    transformed_A = transform.whitening.conjugate().T @ A @ transform.whitening
    assert np.trace(A @ covariance) == pytest.approx(
        np.trace(transformed_A @ X), abs=1.0e-12
    )


def test_reconstructed_whitened_covariance_is_hermitian_psd():
    _, transform = _full_rank_transform()
    factor = np.array([[0.4, 0.1j], [0.2, -0.3j]])
    X = factor @ factor.conjugate().T
    covariance = _hermitian(
        transform.whitening @ X @ transform.whitening.conjugate().T
    )
    assert np.allclose(covariance, covariance.conjugate().T, atol=1.0e-14)
    assert np.min(np.linalg.eigvalsh(covariance)) >= -1.0e-14


def test_certified_zero_slack_path_has_no_stage2_slack_variables():
    _, _, result = _certified_case(
        GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )
    assert result.audit["full_covariance_stage1_status"] == (
        "certified_numerical_zero_slack_from_m3"
    )
    assert result.audit["stage2_zero_slack_elimination_used"] is True
    assert result.audit["stage2_slack_variable_count"] == 0
    assert result.audit["gram_whitening_valid_every_rb"] is True


def test_certified_orthonormal_path_uses_metric_power_and_no_slack():
    _, _, result = _certified_case(
        GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )
    assert result.status in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert result.audit["m4_stage2_parameterization_used"] == (
        GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )
    assert result.audit["stage2_zero_slack_elimination_used"] is True
    assert result.audit["stage2_slack_variable_count"] == 0
    assert result.audit["gram_orthonormal_basis_used_by_rb"] == [True]
    assert result.audit["gram_inverse_square_root_used_by_rb"] == [False]
    assert result.audit["raw_covariance_power_valid"] is True
    assert result.audit["factorization_valid"] is True


def test_certified_identity_path_uses_metric_power_and_no_slack():
    _, _, result = _certified_case(
        IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        analog=np.eye(2, dtype=complex)[None, :, :],
    )
    assert result.status in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert result.audit["m4_stage2_parameterization_used"] == (
        IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )
    assert result.audit["stage2_zero_slack_elimination_used"] is True
    assert result.audit["stage2_slack_variable_count"] == 0
    assert result.audit["gram_identity_basis_used_by_rb"] == [True]
    assert result.audit["gram_inverse_square_root_used_by_rb"] == [False]
    assert result.audit["raw_covariance_power_valid"] is True
    assert result.audit["factorization_valid"] is True


def test_certified_v9_path_runs_one_scaled_solve_and_executes_hard_postchecks():
    _, _, result = _certified_case(
        SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        analog=np.eye(2, dtype=complex)[None, :, :],
        preservation_config=scaled_identity_v9_hbf_config(),
    )
    assert result.status == (
        "stage2_gram_whitened_primary_candidate_failed_postchecks"
    )
    assert result.audit["stage2_numerical_schema"] == (
        "mode_specific_v9_scaled_identity"
    )
    assert result.audit["stage2_solver_invocations"] == 1
    assert result.audit["stage2_retry_count"] == 0
    assert result.audit["stage2_fallback_count"] == 0
    assert result.audit["stage2_scs_call_count"] == 0
    assert result.audit["stage2_inverse_mapping_valid"] is True
    assert result.audit["stage2_cone_block_audit"]["all_checks_pass"] is True
    assert result.audit["stage2_objective_mapping_absolute_residual"] <= 1.0e-10
    assert result.audit["stage2_candidate_attempt_count"] == 1
    assert result.audit["stage2_candidate_recovery_used"] is False
    assert result.audit["hard_postchecks_all_passed"] is False
    assert result.audit["stage2_candidate_attempts"][0][
        "candidate_failure_reason"
    ] == "psd_within_tolerance"


def test_certified_v11_path_realizes_psd_then_uses_actual_hbf_authority():
    _, _, result = _certified_case(
        SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        analog=np.eye(2, dtype=complex)[None, :, :],
        preservation_config=scaled_identity_v11_hbf_config(),
    )
    assert result.status in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert result.audit["stage2_numerical_schema"] == (
        "mode_specific_v11_scaled_identity_actual_hbf_authoritative"
    )
    assert result.audit["stage2_solver_invocations"] == 1
    assert result.audit["stage2_retry_count"] == 0
    assert result.audit["stage2_fallback_count"] == 0
    assert result.audit["stage2_scs_call_count"] == 0
    assert result.audit["covariance_realization_mandatory"] is True
    assert result.audit["all_realized_covariances_psd"] is True
    assert result.audit["raw_covariance_psd_advisory_only"] is True
    assert result.audit["actual_hbf_sensing_quality_valid"] is True
    assert result.audit["actual_hbf_authoritative_acceptance_valid"] is True
    assert result.audit["actual_hbf_reward_authority_confirmed"] is True


def test_full_covariance_default_uses_stable_identity_coordinates():
    config = full_covariance_sensing_first_hbf_config()
    assert config.m4_stage2_parameterization == (
        IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )


def test_noncertified_stage2_request_retains_legacy_variables():
    config = _config()
    analog = np.array([[[2.0, 0.0], [0.0, 1.0]]], dtype=complex)
    communication = np.zeros((2, 1, 2), dtype=complex)
    communication[0, 0] = [1.0, 0.0]
    sensing = np.array([[[0.0, 1.0]]], dtype=complex)
    schedule = ScheduleAction(
        M_c=np.array([[True, False]], dtype=bool),
        M_s=np.array([[True]], dtype=bool),
    )
    result = solve_fixed_analog_full_covariance_sensing_first(
        analog,
        communication,
        sensing,
        schedule,
        config,
        1.0,
        full_covariance_sensing_first_hbf_config(),
    )
    assert result.audit["stage2_zero_slack_elimination_used"] is False
    assert result.audit["m4_stage2_parameterization_used"] == (
        LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION
    )
    assert result.audit["stage2_slack_variable_count"] == 2


def test_legacy_and_whitened_small_case_are_equivalent():
    _, _, legacy = _certified_case(LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION)
    _, _, whitened = _certified_case(
        GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )
    assert legacy.status in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert whitened.status in {
        "full_covariance_optimal",
        "full_covariance_optimal_inaccurate",
    }
    assert whitened.objective_value == pytest.approx(
        legacy.objective_value, rel=2.0e-5, abs=2.0e-6
    )
    assert whitened.audit["sensing_utility_hbf"] == pytest.approx(
        legacy.audit["sensing_utility_hbf"], rel=2.0e-5, abs=2.0e-6
    )
    assert whitened.audit["factorized_hbf_gamma_fraction"] == 1.0
    assert whitened.audit["active_user_rate_target_fraction"] == 1.0


def test_normalized_sensing_objective_is_preserved_by_whitening():
    _, _, legacy = _certified_case(LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION)
    _, _, whitened = _certified_case(
        GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )
    assert whitened.audit["sensing_normalized_hbf_min"] == pytest.approx(
        legacy.audit["sensing_normalized_hbf_min"], rel=2.0e-5, abs=2.0e-6
    )
    assert whitened.audit["sensing_normalized_hbf_mean"] == pytest.approx(
        legacy.audit["sensing_normalized_hbf_mean"], rel=2.0e-5, abs=2.0e-6
    )


def test_actual_hbf_reward_authority_semantics_are_unchanged():
    _, _, result = _certified_case(
        GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )
    assert result.audit["raw_metric_not_used_as_reward"] is True
    assert result.audit["actual_hbf_metric_available"] is True
    assert result.audit["actual_hbf_reward_authority_confirmed"] is True
    assert result.audit["sensing_reward_authority"] == "realized_factorized_hbf"


def test_unavailable_actual_hbf_utility_is_null():
    failed = _failed_result(_config(), status="stage2_gram_whitening_failed", audit={})
    assert failed.audit["raw_metric_not_used_as_reward"] is True
    assert failed.audit["actual_hbf_metric_available"] is False
    assert failed.audit["actual_hbf_reward_authority_confirmed"] is False
    assert failed.audit["sensing_utility_hbf"] is None


def test_parameterization_is_hash_active_without_schema_change():
    config = _config()
    legacy = dataclasses.replace(
        full_covariance_sensing_first_hbf_config(),
        m4_stage2_parameterization=LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION,
    )
    whitened = dataclasses.replace(
        legacy,
        m4_stage2_parameterization=(
            GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
    )
    legacy_hash = effective_hbf_algorithm_hash(
        legacy, system_config=config, realized_gap_schema_version="v2"
    )
    whitened_hash = effective_hbf_algorithm_hash(
        whitened, system_config=config, realized_gap_schema_version="v2"
    )
    orthonormal = dataclasses.replace(
        legacy,
        m4_stage2_parameterization=(
            GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
    )
    orthonormal_hash = effective_hbf_algorithm_hash(
        orthonormal, system_config=config, realized_gap_schema_version="v2"
    )
    identity = dataclasses.replace(
        legacy,
        m4_stage2_parameterization=(
            IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
    )
    identity_hash = effective_hbf_algorithm_hash(
        identity, system_config=config, realized_gap_schema_version="v2"
    )
    provenance = resolve_hbf_algorithm_provenance(
        whitened, system_config=config, realized_gap_schema_version="v2"
    )
    assert legacy_hash != whitened_hash
    assert orthonormal_hash not in {legacy_hash, whitened_hash}
    assert identity_hash not in {legacy_hash, whitened_hash, orthonormal_hash}
    assert provenance["hbf_algorithm_hash_schema"] == "mode_specific_v3"
