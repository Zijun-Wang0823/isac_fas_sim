from __future__ import annotations

import numpy as np

from diagnostics.stage2_v10_psd_forensic import analyze_owned_block, candidate_contract


def _audit(*, primal: float = 1.0e-14, dual: float = 1.0e-14) -> dict[str, float]:
    return {
        "stage2_raw_solver_primal_residual": primal,
        "stage2_raw_solver_dual_residual": dual,
        "stage2_raw_solver_objective_primal": -0.25,
        "stage2_raw_solver_objective_dual": -0.25,
        "stage2_objective_mapping_original": -0.25,
    }


def test_candidate_contract_is_fixed_and_explicitly_not_installed() -> None:
    first = candidate_contract()
    second = candidate_contract()

    assert first == second
    assert first["status"] == "CANDIDATE_NOT_INSTALLED"
    assert first["constants"]["normalized_negative_eigenvalue_limit"] == 1.0e-7
    assert len(first["candidate_contract_hash"]) == 64


def test_material_relative_negative_eigenvalue_is_rejected() -> None:
    row = analyze_owned_block(
        np.diag([-6.33e-10, 1.98e-8]),
        covariance_owner="communication",
        rb_index=5,
        owner_label=5,
        solve_audit=_audit(dual=8.16e-8),
    )

    assert row["normalized_negative_eigenvalue"] > 0.03
    assert not row["normalized_negative_eigenvalue_within_limit"]
    assert not row["minimum_eigenvalue_within_tau"]
    assert not row["sanitation_eligible"]
    assert row["sanitized_covariance_status"] == "NOT_CREATED"


def test_residual_derived_tolerance_above_cap_is_fatal() -> None:
    row = analyze_owned_block(
        np.diag([-2.1e-10, 0.10025]),
        covariance_owner="dedicated_sensing",
        rb_index=12,
        owner_label="sensing",
        solve_audit=_audit(dual=2.22e-8),
    )

    assert row["normalized_negative_eigenvalue_within_limit"]
    assert row["tau_uncapped"] > row["tau_cap"]
    assert not row["tau_within_cap"]
    assert not row["sanitation_eligible"]


def test_well_scaled_psd_block_is_eligible_but_not_sanitized_by_forensic() -> None:
    row = analyze_owned_block(
        np.diag([0.1, 0.2]),
        covariance_owner="dedicated_sensing",
        rb_index=0,
        owner_label="sensing",
        solve_audit=_audit(),
    )

    assert row["sanitation_eligible"]
    assert row["sanitation_decision"] == "NOT_APPLIED_CASE_GATE_FAILED"
    assert row["sanitized_covariance_status"] == "NOT_CREATED"
