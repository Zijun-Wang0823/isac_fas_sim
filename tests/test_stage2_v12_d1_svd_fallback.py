from __future__ import annotations

import copy

import cvxpy as cp
import pytest

from solvers.hbf_communication_preservation import (
    ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION,
    APPROVED_PRE_CANDIDATE_SVD_FALLBACK,
    scaled_identity_v12_hbf_config,
    stage2_numerical_schema_for_config,
)
from solvers.hbf_grouped_ttd import (
    APPROVED_PRE_CANDIDATE_SVD_PANIC,
    classify_v12_d1_fallback,
)
from solvers.stage2_scaled_identity import (
    ScaledIdentityStage2Problem,
    V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    V12_STAGE2_NUMERICAL_CONTRACT_HASH,
    stage2_numerical_contract_metadata,
)


def _eligible_audit() -> dict[str, object]:
    return {
        "failure_reason": "PanicException: SVD error: SVD(1)",
        "stage2_solver_attempts_before_candidate": [
            {
                "solver": "CLARABEL",
                "warm_start": False,
                "status": "exception",
                "candidate_checked": False,
            }
        ],
        "stage2_candidate_count": 0,
        "stage2_mapped_covariance_exists": False,
        "stage2_factorization_started": False,
        "factorization_valid": None,
        "stage2_solver_invocations": 1,
        "stage2_retry_count": 0,
        "stage2_scs_call_count": 0,
        "unscaled_A_semantic_hash": "a",
        "unscaled_b_hash": "b",
        "unscaled_c_hash": "c",
        "stage2_cone_layout_hash": "cones",
        "stage2_column_scale_hash": "columns",
        "stage2_row_scale_hash": "rows",
        "stage2_scaled_A_semantic_hash": "scaled-a",
        "stage2_scaled_b_hash": "scaled-b",
        "stage2_scaled_c_hash": "scaled-c",
    }


def test_v12_config_and_contract_are_explicit_and_actual_hbf_authoritative():
    config = scaled_identity_v12_hbf_config()
    metadata = stage2_numerical_contract_metadata(
        V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA
    )

    assert config.m4_pre_candidate_svd_fallback_mode == (
        APPROVED_PRE_CANDIDATE_SVD_FALLBACK
    )
    assert config.m4_covariance_realization_mode == (
        ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION
    )
    assert stage2_numerical_schema_for_config(config) == (
        V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA
    )
    assert metadata["stage2_numerical_contract_hash"] == (
        V12_STAGE2_NUMERICAL_CONTRACT_HASH
    )
    assert len(V12_STAGE2_NUMERICAL_CONTRACT_HASH) == 64
    assert metadata["stage2_reward_authority"] == "actual_hbf_only"


def test_d2_preserves_canonical_and_scaling_audit_before_solver_panic(monkeypatch):
    import solvers.stage2_scaled_identity as scaled

    class PanicException(BaseException):
        pass

    class PanickingClarabel:
        def solve_via_data(self, *args, **kwargs):
            raise PanicException("SVD error: SVD(1)")

    monkeypatch.setattr(scaled, "CLARABEL", PanickingClarabel)
    x = cp.Variable()
    wrapped = ScaledIdentityStage2Problem(
        cp.Problem(cp.Minimize(x), [x >= 1.0]),
        numerical_schema=V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    )

    with pytest.raises(PanicException, match=r"SVD error: SVD\(1\)"):
        wrapped.solve(solver="CLARABEL", warm_start=False)

    for key in (
        "unscaled_A_semantic_hash",
        "unscaled_b_hash",
        "unscaled_c_hash",
        "stage2_cone_layout_hash",
        "stage2_column_scale_hash",
        "stage2_row_scale_hash",
        "stage2_scaled_A_semantic_hash",
        "stage2_scaled_b_hash",
        "stage2_scaled_c_hash",
    ):
        assert len(wrapped.audit[key]) == 64
    assert wrapped.audit["stage2_candidate_count"] == 0
    assert wrapped.audit["stage2_solver_invocations"] == 1
    assert wrapped.audit["stage2_scs_call_count"] == 0


def test_exact_pre_candidate_svd_panic_is_eligible_once():
    decision = classify_v12_d1_fallback(_eligible_audit(), enabled=True)
    assert decision["eligible"] is True
    assert decision["reason"] == APPROVED_PRE_CANDIDATE_SVD_PANIC
    assert all(decision["checks"].values())


@pytest.mark.parametrize(
    ("case", "mutate", "already_attempted"),
    [
        (
            "d2_solved_candidate",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                failure_reason="",
            ),
            False,
        ),
        (
            "d2_almost_solved_candidate",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                failure_reason="AlmostSolved",
            ),
            False,
        ),
        (
            "raw_psd_projection_after_candidate",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                tiny_psd_projection_applied=True,
            ),
            False,
        ),
        (
            "actual_hbf_gamma_failure",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                factorization_valid=True,
                post_gamma_status="failed",
            ),
            False,
        ),
        (
            "actual_hbf_rate_failure",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                factorization_valid=True,
                post_rate_target_status="failed",
            ),
            False,
        ),
        (
            "actual_hbf_sensing_failure",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                factorization_valid=True,
                sensing_metric_valid=False,
            ),
            False,
        ),
        (
            "non_svd_exception",
            lambda audit: audit.update(
                failure_reason="RuntimeError: numerical failure"
            ),
            False,
        ),
        (
            "post_candidate_exception",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                failure_reason="PanicException: SVD error: SVD(1)",
            ),
            False,
        ),
        (
            "fallback_already_attempted",
            lambda audit: None,
            True,
        ),
    ],
)
def test_d1_is_not_eligible_for_any_unapproved_trigger(case, mutate, already_attempted):
    audit = copy.deepcopy(_eligible_audit())
    mutate(audit)
    decision = classify_v12_d1_fallback(
        audit,
        enabled=True,
        fallback_already_attempted=already_attempted,
    )
    assert decision["eligible"] is False, case


def test_disabled_controller_cannot_invoke_d1():
    decision = classify_v12_d1_fallback(_eligible_audit(), enabled=False)
    assert decision["eligible"] is False
    assert decision["checks"]["fallback_enabled"] is False
