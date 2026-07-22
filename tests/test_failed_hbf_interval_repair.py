from __future__ import annotations

import dataclasses

import cvxpy as cp
import numpy as np
import pytest

import solvers.hbf_full_covariance as hbf_full_covariance
from diagnostics.broader_no_update_placement_audit import (
    EXPECTED_HISTORICAL_WEIGHTED_M4_HASH,
    EXPECTED_M4_HASH,
    OFFSETS,
    PLACEMENTS,
    validity_separated_signal_analysis,
)
from diagnostics.replay_failed_hbf_intervals import (
    interval_identity,
    interval_identity_payload,
)
from solvers.hbf_communication_preservation import (
    full_covariance_sensing_first_hbf_config,
)
from tests.test_hbf_full_covariance import _config, _feasible_result, _schedule


FAILURE_A_IDENTITY = (
    "ae8eb73ec341b4a225b9711e6cce96e42bab9f9f322f800f1cadb6f7413db7e9"
)


def test_exact_failure_a_interval_identity_reconstruction():
    payload = interval_identity_payload(
        placement_mode="alternating_left_right",
        trajectory_offset=0,
        episode_index=0,
        slow_step_index=0,
        global_step=5,
        fast_interval_index=1,
        physical_state_hash=(
            "be8ec4ec64659b61b3f54fee46009f0545e8878ac6cf6c6080d087e16b443341"
        ),
    )
    assert interval_identity(payload) == FAILURE_A_IDENTITY


def test_materially_non_psd_raw_candidate_fails_before_factorization(monkeypatch):
    original_solve = cp.Problem.solve
    solve_calls = 0
    factorization_calls = 0

    def force_stage2_fallback(problem, *args, **kwargs):
        nonlocal solve_calls
        solve_calls += 1
        if solve_calls == 2:
            raise cp.error.SolverError("force deterministic Stage-2 fallback")
        return original_solve(problem, *args, **kwargs)

    def reject_raw_candidate(**kwargs):
        return {
            "raw_stage2_candidate_postcheck_checks": {
                "psd_within_tolerance": False
            },
            "raw_stage2_candidate_postcheck_failures": [
                "psd_within_tolerance"
            ],
            "raw_stage2_candidate_failure_reason": "psd_within_tolerance",
            "raw_stage2_candidate_passed_all_postchecks": False,
        }

    def forbidden_factorization(*args, **kwargs):
        nonlocal factorization_calls
        factorization_calls += 1
        raise AssertionError("rejected fallback reached factorization")

    monkeypatch.setattr(cp.Problem, "solve", force_stage2_fallback)
    monkeypatch.setattr(
        hbf_full_covariance,
        "_raw_stage2_candidate_postcheck",
        reject_raw_candidate,
    )
    monkeypatch.setattr(
        hbf_full_covariance,
        "factorize_full_covariances",
        forbidden_factorization,
    )
    *_, result = _feasible_result()

    assert result.status == "stage2_fallback_candidate_failed_raw_postchecks"
    assert result.audit["fallback_returned"] is True
    assert result.audit["fallback_passed_raw_postchecks"] is False
    assert factorization_calls == 0


def test_raw_postcheck_rejects_nonfinite_covariance_without_eigendecomposition_error():
    C_BB, S_BB, kwargs = raw_postcheck_payload()
    C_BB[0, 0, 0, 0] = np.nan
    audit = hbf_full_covariance._raw_stage2_candidate_postcheck(
        C_BB=C_BB, S_BB=S_BB, **kwargs
    )
    assert audit["raw_stage2_candidate_passed_all_postchecks"] is False
    assert audit["raw_stage2_candidate_postcheck_checks"]["finite"] is False
    assert audit["raw_stage2_candidate_postcheck_checks"][
        "psd_within_tolerance"
    ] is False


def test_tiny_negative_eigenvalue_is_projected_within_frozen_tolerance():
    covariance = np.diag([1.0, -5.0e-15]).astype(complex)
    factor, audit = hbf_full_covariance._psd_factor_all_modes(
        covariance,
        positive_absolute_tolerance=1.0e-14,
        positive_relative_tolerance=0.0,
        negative_absolute_tolerance=1.0e-14,
        negative_relative_tolerance=1.0e-12,
    )
    reconstructed = factor @ factor.conjugate().T
    assert audit["negative_eigenvalues_within_cleanup_tolerance"] is True
    assert np.min(np.linalg.eigvalsh(reconstructed)) >= 0.0
    assert audit["retained_rank"] == 1


def test_factorization_power_and_gamma_are_preserved_within_frozen_tolerances():
    config, _, _, _, preservation, result = _feasible_result()
    assert result.audit["raw_covariance_gamma_fraction"] == pytest.approx(1.0)
    assert result.audit["factorized_hbf_gamma_fraction"] >= (
        result.audit["raw_covariance_gamma_fraction"] - 1.0e-12
    )
    assert result.audit["post_factorization_power_valid"] is True
    assert result.audit["covariance_factor_power_consistency_valid"] is True
    difference = result.audit["covariance_factor_power_absolute_difference_w"]
    tolerance = (
        preservation.full_covariance_power_consistency_abs_tolerance_w
        + preservation.full_covariance_power_consistency_rel_tolerance
        * max(result.audit["raw_covariance_power_w"], config.p_max)
    )
    assert difference <= tolerance


def test_failed_actions_are_excluded_from_complete_six_spans_and_rankings():
    rows = synthetic_top_rows()
    rows_by_key = {
        (row["offset"], row["placement_name"]): row for row in rows
    }
    rows_by_key[(0, "alternating_left_right")].update(
        all_fast_valid=False,
        top_reward=1.0e9,
        wallclock_current_normalized_sensing_utility=1.0e9,
    )
    rows_by_key[(2, "compact_right")].update(
        all_fast_valid=False,
        top_reward=-1.0e9,
        wallclock_current_normalized_sensing_utility=-1.0e9,
    )
    analysis = validity_separated_signal_analysis(
        rows, OFFSETS, PLACEMENTS, tie_relative_tolerance=1.0e-3
    )
    assert analysis["valid_complete_six_offset_count"] == 4
    assert analysis["valid_only_signal_metrics"]["included_offsets"] == [4, 6, 8, 10]
    assert len(analysis["failed_actions_excluded_from_signal_analysis"]) == 2
    assert analysis["top_reward_span_all_actions"]["maximum"] > (
        100.0 * analysis["top_reward_span_valid_only"]["maximum"]
    )
    assert analysis["top_reward_span_valid_only"]["maximum"] < 1.0


def test_formal_and_audit_only_groups_apply_validity_independently():
    rows = synthetic_top_rows()
    rows_by_key = {
        (row["offset"], row["placement_name"]): row for row in rows
    }
    rows_by_key[(0, "compact_left")]["all_fast_valid"] = False
    rows_by_key[(2, "compact_right")]["all_fast_valid"] = False
    analysis = validity_separated_signal_analysis(
        rows, OFFSETS, PLACEMENTS, tie_relative_tolerance=1.0e-3
    )
    assert analysis["valid_complete_six_offset_count"] == 4
    assert analysis["valid_formal_three_offset_count"] == 5
    assert analysis["valid_audit_three_offset_count"] == 5
    assert 2 in analysis["formal_placement_signal_metrics"]["included_offsets"]
    assert 0 in analysis[
        "audit_only_extreme_placement_signal_metrics"
    ]["included_offsets"]


def test_repair_analysis_keeps_frozen_m4_provenance_constants():
    assert EXPECTED_M4_HASH == (
        "24f6da67720a720471378fdf48eab1287a8e24dec7bb5f3eeef4a7b03294eaf2"
    )
    assert EXPECTED_HISTORICAL_WEIGHTED_M4_HASH == (
        "6cb1bf1f4518db7ccc833abc9db84d39efe6f3b73af74df0c18ae44fc2abf18b"
    )


def raw_postcheck_payload():
    config = _config()
    schedule = _schedule()
    C_BB = np.zeros((config.num_users, config.num_rb, 2, 2), dtype=complex)
    C_BB[0, 0, 0, 0] = 0.1
    S_BB = np.zeros((config.num_rb, 2, 2), dtype=complex)
    S_BB[0, 1, 1] = 0.1
    gamma = np.full(
        (config.num_users, config.num_rb), config.scientific_gamma_min
    )
    kwargs = {
        "raw_metrics": {
            "sinr": np.array([[1.0, 0.0]]),
            "rate_per_user_bps": np.array([1.0e6, 0.0]),
            "sensing_normalized_by_object": np.ones(config.num_objects),
            "sensing_utility": 1.0,
            "sensing_metric_valid": True,
        },
        "design_metrics": {
            "constraint_margin_w": np.zeros(
                (config.num_users, config.num_rb)
            )
        },
        "schedule": schedule,
        "config": config,
        "gamma": gamma,
        "gamma_design": gamma,
        "rate_target_bps": np.zeros(config.num_users),
        "zeta_value": np.zeros((config.num_users, config.num_rb)),
        "pair_scale_w": np.ones((config.num_users, config.num_rb)),
        "total_slack_lock": 0.0,
        "pairwise_slack_locks": np.zeros((config.num_users, config.num_rb)),
        "pairwise_locks_enabled": False,
        "raw_power_audit": {"raw_covariance_power_valid": True},
        "preservation": full_covariance_sensing_first_hbf_config(),
    }
    return C_BB, S_BB, kwargs


def synthetic_top_rows():
    rows = []
    for offset_index, offset in enumerate(OFFSETS):
        for placement_index, placement in enumerate(PLACEMENTS):
            value = 1.0 + 0.01 * offset_index + 0.001 * placement_index
            rows.append(
                {
                    "offset": offset,
                    "placement_name": placement,
                    "top_action_id": f"offset_{offset:03d}__{placement}",
                    "all_fast_valid": True,
                    "any_fallback": False,
                    "wallclock_current_normalized_sensing_utility": value,
                    "top_reward": value,
                }
            )
    return rows
