from __future__ import annotations

import copy
from types import SimpleNamespace

import cvxpy as cp
import pytest

from solvers.hbf_communication_preservation import (
    ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION,
    APPROVED_PRE_CANDIDATE_CLARABEL_FAILURE_ALLOWLIST,
    scaled_identity_v13_hbf_config,
    stage2_numerical_schema_for_config,
)
from solvers.hbf_grouped_ttd import (
    APPROVED_PRE_CANDIDATE_CLARABEL_INSUFFICIENT_PROGRESS,
    APPROVED_PRE_CANDIDATE_SVD_PANIC,
    classify_v13_d1_fallback,
)
from solvers.stage2_scaled_identity import (
    ScaledIdentityStage2Problem,
    V13_CLARABEL_ADAPTER_FAILURE_MESSAGE,
    V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST,
    V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH,
    V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
    V13_FALLBACK_CLASSIFIER,
    V13_STAGE2_NUMERICAL_CONTRACT_HASH,
    stage2_numerical_contract_metadata,
)


def _eligible_audit(*, signature: str = "insufficient_progress") -> dict[str, object]:
    if signature == "svd":
        exception_type = "PanicException"
        exception_module = "pyo3_runtime"
        exception_message = "SVD error: SVD(1)"
        raw_status = "invoking"
        raw_status_class = ""
        failure_reason = "PanicException: SVD error: SVD(1)"
    else:
        exception_type = "SolverError"
        exception_module = "cvxpy.error"
        exception_message = V13_CLARABEL_ADAPTER_FAILURE_MESSAGE
        raw_status = "InsufficientProgress"
        raw_status_class = "builtins.SolverStatus"
        failure_reason = f"SolverError: {exception_message}"
    return {
        "failure_reason": failure_reason,
        "exception_type": exception_type,
        "exception_module": exception_module,
        "exception_message": exception_message,
        "stage2_raw_solver_status": raw_status,
        "stage2_raw_solver_status_class": raw_status_class,
        "stage2_solver_attempts_before_candidate": [
            {
                "solver": "CLARABEL",
                "warm_start": False,
                "status": "exception",
                "candidate_checked": False,
            }
        ],
        "stage2_candidate_count": 0,
        "stage2_candidate_attempts": [],
        "stage2_mapped_covariance_exists": False,
        "stage2_covariance_realization_started": False,
        "stage2_factorization_started": False,
        "stage2_actual_hbf_metrics_computed": False,
        "actual_hbf_metric_available": False,
        "factorization_valid": None,
        "stage2_solver_invocations": 1,
        "stage2_retry_count": 0,
        "stage2_scs_call_count": 0,
        "stage2_cone_block_audit": {"checks": {"all_finite": True}},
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


def test_v13_config_contract_and_allowlist_are_explicit():
    config = scaled_identity_v13_hbf_config()
    metadata = stage2_numerical_contract_metadata(
        V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA
    )

    assert config.m4_pre_candidate_svd_fallback_mode == (
        APPROVED_PRE_CANDIDATE_CLARABEL_FAILURE_ALLOWLIST
    )
    assert config.m4_covariance_realization_mode == (
        ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION
    )
    assert stage2_numerical_schema_for_config(config) == (
        V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA
    )
    assert metadata["stage2_numerical_contract_hash"] == (
        V13_STAGE2_NUMERICAL_CONTRACT_HASH
    )
    assert metadata["stage2_failure_allowlist_hash"] == (
        V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH
    )
    assert metadata["stage2_fallback_classifier"] == V13_FALLBACK_CLASSIFIER
    assert len(V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST) == 2


def test_raw_clarabel_status_is_persisted_before_cvxpy_unpack_failure(monkeypatch):
    import solvers.stage2_scaled_identity as scaled

    class Status:
        def __str__(self) -> str:
            return "InsufficientProgress"

    class Adapter:
        def solve_via_data(self, *args, **kwargs):
            return SimpleNamespace(
                status=Status(),
                x=[1.0],
                z=[1.0],
                s=[0.0],
                obj_val=1.0,
                obj_val_dual=1.0,
                r_dual=0.1,
                r_prim=0.2,
                solve_time=0.01,
                iterations=1,
            )

    monkeypatch.setattr(scaled, "CLARABEL", Adapter)
    x = cp.Variable()
    wrapped = ScaledIdentityStage2Problem(
        cp.Problem(cp.Minimize(x), [x >= 1.0]),
        numerical_schema=(
            V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA
        ),
    )

    with pytest.raises(cp.error.SolverError):
        wrapped.solve(solver="CLARABEL", warm_start=False)

    assert wrapped.audit["stage2_raw_solver_status"] == "InsufficientProgress"
    assert wrapped.audit["stage2_raw_solver_iterations"] == 1
    assert wrapped.audit["stage2_candidate_count"] == 0
    assert wrapped.audit["stage2_mapped_covariance_exists"] is False


@pytest.mark.parametrize(
    ("signature", "expected_reason", "expected_id"),
    [
        ("svd", APPROVED_PRE_CANDIDATE_SVD_PANIC, "clarabel_panic_svd_1_v1"),
        (
            "insufficient_progress",
            APPROVED_PRE_CANDIDATE_CLARABEL_INSUFFICIENT_PROGRESS,
            "clarabel_insufficient_progress_unpack_v1",
        ),
    ],
)
def test_both_exact_allowlisted_events_are_eligible_once(
    signature, expected_reason, expected_id
):
    decision = classify_v13_d1_fallback(
        _eligible_audit(signature=signature), enabled=True
    )
    assert decision["eligible"] is True
    assert decision["reason"] == expected_reason
    assert decision["signature_id"] == expected_id
    assert all(decision["checks"].values())


@pytest.mark.parametrize(
    ("case", "mutate"),
    [
        (
            "d2_solved_candidate",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                stage2_raw_solver_status="Solved",
            ),
        ),
        (
            "d2_almost_solved_candidate",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                stage2_raw_solver_status="AlmostSolved",
            ),
        ),
        (
            "candidate_raw_negative_eigenvalue",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                raw_covariance_minimum_eigenvalue=-1.0e-3,
            ),
        ),
        (
            "candidate_psd_realization",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                stage2_covariance_realization_started=True,
            ),
        ),
        (
            "candidate_hbf_gamma_failure",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                stage2_factorization_started=True,
                factorization_valid=True,
                post_gamma_status="failed",
            ),
        ),
        (
            "candidate_sensing_failure",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                stage2_actual_hbf_metrics_computed=True,
                actual_hbf_metric_available=True,
                actual_hbf_sensing_quality_valid=False,
            ),
        ),
        (
            "low_final_reward",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                stage2_actual_hbf_metrics_computed=True,
                final_reward=-100.0,
            ),
        ),
        (
            "model_infeasibility",
            lambda audit: audit.update(
                exception_type="",
                exception_module="",
                exception_message="",
                stage2_raw_solver_status="PrimalInfeasible",
            ),
        ),
        (
            "invalid_canonical_dimensions",
            lambda audit: audit.update(unscaled_A_semantic_hash=""),
        ),
        (
            "nonfinite_canonical_input",
            lambda audit: audit["stage2_cone_block_audit"]["checks"].update(
                all_finite=False
            ),
        ),
        (
            "canonical_construction_exception",
            lambda audit: audit.update(
                stage2_solver_attempts_before_candidate=[],
                unscaled_A_semantic_hash="",
            ),
        ),
        (
            "scheduler_runtime_error",
            lambda audit: audit.update(
                exception_type="RuntimeError",
                exception_module="builtins",
                exception_message="scheduler failed",
            ),
        ),
        (
            "generic_unknown_clarabel_exception",
            lambda audit: audit.update(
                exception_message="some other Clarabel error",
                stage2_raw_solver_status="NumericalError",
            ),
        ),
        (
            "generic_python_runtime_error",
            lambda audit: audit.update(
                exception_type="RuntimeError",
                exception_module="builtins",
                exception_message="numerical failure",
            ),
        ),
        (
            "post_candidate_solver_exception",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_candidate_attempts=[{"candidate_checked": True}],
                stage2_mapped_covariance_exists=True,
            ),
        ),
        (
            "material_negative_final_gamma_control",
            lambda audit: audit.update(
                stage2_candidate_count=1,
                stage2_mapped_covariance_exists=True,
                stage2_factorization_started=True,
                stage2_actual_hbf_metrics_computed=True,
                factorization_valid=True,
                factorized_hbf_gamma_fraction=0.5,
            ),
        ),
    ],
)
def test_ineligible_failures_never_authorize_a_d1_invocation(case, mutate):
    audit = copy.deepcopy(_eligible_audit())
    mutate(audit)
    decision = classify_v13_d1_fallback(audit, enabled=True)
    d1_invocation_count = int(decision["eligible"])
    assert decision["eligible"] is False, case
    assert d1_invocation_count == 0, case


def test_exact_event_is_rejected_after_one_fallback_attempt():
    decision = classify_v13_d1_fallback(
        _eligible_audit(), enabled=True, fallback_already_attempted=True
    )
    assert decision["eligible"] is False
    assert decision["checks"]["fallback_not_previously_attempted"] is False
