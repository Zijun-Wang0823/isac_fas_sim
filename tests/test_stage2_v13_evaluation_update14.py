from __future__ import annotations

from types import SimpleNamespace

from diagnostics.stage2_v13_evaluation import v13_physical_checks
from diagnostics.stage2_v13_update14 import _v13_transition_gate
from solvers.stage2_scaled_identity import (
    V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH,
    V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
    V13_FALLBACK_CLASSIFIER,
    V13_STAGE2_NUMERICAL_CONTRACT_HASH,
)


def _interval() -> dict[str, object]:
    return {
        "stage2_numerical_schema": (
            V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA
        ),
        "stage2_numerical_contract_hash": V13_STAGE2_NUMERICAL_CONTRACT_HASH,
        "stage2_fallback_classifier": V13_FALLBACK_CLASSIFIER,
        "stage2_failure_allowlist_hash": (
            V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH
        ),
        "stage2_primary_solver_invocation_count": 1,
        "stage2_fallback_solver_invocation_count": 0,
        "stage2_total_clarabel_invocation_count": 1,
        "stage2_total_scs_invocation_count": 0,
        "stage2_retry_count": 0,
        "stage2_fallback_invoked": False,
        "stage2_fallback_reason": "NOT_ELIGIBLE",
        "stage2_root_failure_signature_id": None,
        "stage2_candidate_count_before_fallback": 1,
        "stage2_candidate_source": "D2",
        "stage2_reward_based_candidate_selection": False,
        "stage2_physical_problem_hash_before_d2": "physical",
        "stage2_physical_problem_hash_before_d1": None,
        "stage2_canonical_mathematical_problem_hash_before_d2": "physical",
        "stage2_canonical_mathematical_problem_hash_before_d1": None,
        "stage2_d2_canonical_hashes": {"a": "a", "b": "b"},
        "covariance_realization_mapping": (
            "actual_hbf_authoritative_psd_projection_v1"
        ),
        "all_realized_covariances_finite": True,
        "all_realized_covariances_hermitian": True,
        "all_realized_covariances_psd": True,
        "factorization_valid": True,
        "covariance_reconstruction_valid": True,
        "physical_power_budget_valid": True,
        "post_factorization_power_valid": True,
        "factorized_hbf_gamma_fraction": 1.0,
        "active_user_rate_target_fraction": 1.0,
        "actual_rate_domain_valid": True,
        "actual_hbf_q_metrics_finite": True,
        "actual_user_rates_bps": [1.0] * 6,
        "actual_hbf_sensing_quality_valid": True,
        "actual_hbf_authoritative_acceptance_valid": True,
        "v11_solver_contract_valid": True,
        "hbf_reward_authority_confirmed": True,
        "actual_hbf_reward_authority_confirmed": True,
        "hard_postchecks_all_passed": True,
    }


def test_v13_physical_gate_accepts_ordinary_d2_only_case():
    row = {
        "panel": "heldout",
        "state_id": 1000,
        "interval_safety": [_interval(), _interval()],
        "reward": 0.2,
        "final_queue_bits": [0.0] * 6,
        "queue_drops_bits": [0.0] * 6,
        "queue_capacity_bits_per_user": 1.0,
        "switching_time_seconds": 0.0,
        "switching_energy_joules": 0.0,
    }
    assert all(v13_physical_checks(row).values())


def test_update14_gate_rejects_unknown_signature_fallback():
    interval = _interval()
    interval.update(
        stage2_fallback_solver_invocation_count=1,
        stage2_total_clarabel_invocation_count=2,
        stage2_fallback_invoked=True,
        stage2_fallback_reason="APPROVED_PRE_CANDIDATE_UNKNOWN",
        stage2_root_failure_signature_id="unknown",
        stage2_candidate_count_before_fallback=0,
        stage2_candidate_source="D1",
    )
    env = SimpleNamespace(
        config=SimpleNamespace(queue_max_bits=1.0),
        get_continuation_state=lambda: {
            "fields": {
                "queue_lengths": [0.0] * 6,
                "last_dropped_bits": [0.0] * 6,
                "last_tau_sw": 0.0,
                "last_e_sw": 0.0,
            }
        },
    )
    result = _v13_transition_gate(
        {
            "hbf_interval_audit": [interval, _interval()],
            "invalid_log2_warning_count": 0,
            "reward": 0.2,
        },
        env,
    )
    assert result["checks"]["fallback_contract_exact"] is False
    assert result["all_checks_pass"] is False
