from __future__ import annotations

import cvxpy as cp
import json
import numpy as np
from pathlib import Path
import pytest
from types import SimpleNamespace

from diagnostics.stage2_v11_evaluation import _active_head_kl
from diagnostics.stage2_v11_update12 import _v11_transition_gate
from solvers.hbf_communication_preservation import (
    ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION,
    full_covariance_sensing_first_hbf_config,
    scaled_identity_v11_hbf_config,
    scaled_identity_v9_hbf_config,
    stage2_numerical_schema_for_config,
)
from solvers.hbf_full_covariance import (
    _actual_hbf_sensing_quality_gate,
    _realize_owned_covariances_psd,
)
from solvers.stage2_scaled_identity import (
    ScaledIdentityStage2Problem,
    V11_ACTUAL_HBF_AUTHORITY_REALIZATION_MAPPING,
    V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
    V11_STAGE2_NUMERICAL_CONTRACT_HASH,
    stage2_numerical_contract_metadata,
)


def test_v11_contract_has_distinct_actual_hbf_authority_identity():
    metadata = stage2_numerical_contract_metadata(
        V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA
    )
    config = scaled_identity_v11_hbf_config()

    assert metadata["stage2_numerical_contract_hash"] == (
        V11_STAGE2_NUMERICAL_CONTRACT_HASH
    )
    assert metadata["stage2_realization_mapping"] == (
        V11_ACTUAL_HBF_AUTHORITY_REALIZATION_MAPPING
    )
    assert metadata["stage2_covariance_authority"] == "provisional"
    assert metadata["stage2_final_metric_authority"] == "actual_hbf"
    assert metadata["stage2_reward_authority"] == "actual_hbf_only"
    assert config.m4_covariance_realization_mode == (
        ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION
    )
    assert stage2_numerical_schema_for_config(config) == (
        V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA
    )


def test_v11_config_is_one_shot_clarabel_without_retry_fallback_or_scs():
    config = scaled_identity_v11_hbf_config()
    assert config.repair_solver == "CLARABEL"
    assert config.full_covariance_fallback_solver == ""
    assert config.full_covariance_fallback_on_numerical_error is False
    assert config.m4_primary_candidate_postcheck_retry is False
    assert config.m4_primary_candidate_retry_cold_start is False
    assert config.m4_postcheck_failed_candidate_use_fallback is False
    assert config.m4_tiny_psd_repair_enabled is False


def test_v8_and_v9_configuration_hashes_are_unchanged():
    assert full_covariance_sensing_first_hbf_config().normalized_hash == (
        "5a9f495e6872018599c66b3034d992beff1d2ec0c5684b1feef48959f2a6d909"
    )
    assert scaled_identity_v9_hbf_config().normalized_hash == (
        "b9732cc10ca96f81a998168f494bd6f90460ea9852f687e2fa9a68509c3cede6"
    )


def test_v11_realization_is_deterministic_and_clips_all_negative_modes():
    config = scaled_identity_v11_hbf_config()
    positive = np.diag([0.4, 0.1]).astype(complex)
    indefinite = np.array([[0.3, 0.2j], [-0.2j, -0.05]], dtype=complex)
    first_c, first_s, first_audit = _realize_owned_covariances_psd(
        communication_by_rb=[{0: positive}],
        sensing_by_rb=[indefinite],
        preservation=config,
    )
    second_c, second_s, second_audit = _realize_owned_covariances_psd(
        communication_by_rb=[{0: positive}],
        sensing_by_rb=[indefinite],
        preservation=config,
    )

    np.testing.assert_array_equal(first_c[0][0], positive)
    np.testing.assert_array_equal(first_c[0][0], second_c[0][0])
    np.testing.assert_array_equal(first_s[0], second_s[0])
    assert np.min(np.linalg.eigvalsh(first_s[0])) >= -1.0e-15
    assert first_audit["projection_applied"] is True
    assert first_audit["projection_applied_block_count"] == 1
    assert first_audit["all_realized_covariances_psd"] is True
    assert first_audit["aggregate_frobenius_correction"] > 0.0
    assert first_audit["realization_diagnostics_by_block"] == (
        second_audit["realization_diagnostics_by_block"]
    )
    negative_row = first_audit["realization_diagnostics_by_block"][1]
    assert negative_row["raw_negative_eigenvalue_count"] == 1
    assert negative_row["raw_negative_spectral_mass"] > 0.0
    assert negative_row["raw_covariance_hash"] != (
        negative_row["realized_covariance_hash"]
    )


@pytest.mark.parametrize(
    ("provisional", "actual", "passed"),
    [
        (0.2, 0.19, True),
        (0.2, 0.189999, False),
        (1.0, 0.95, True),
        (1.0, 0.949999, False),
        (np.nan, 1.0, False),
    ],
)
def test_v11_final_sensing_quality_gate(provisional, actual, passed):
    audit = _actual_hbf_sensing_quality_gate(provisional, actual)
    assert audit["actual_hbf_sensing_quality_valid"] is passed


def test_v11_adapter_runs_one_cold_clarabel_solve_and_serializes_schema(
    monkeypatch,
):
    import solvers.stage2_scaled_identity as scaled

    x = cp.Variable(2)
    problem = cp.Problem(cp.Maximize(cp.sum(x)), [cp.SOC(1.0, x), x >= 0.0])
    calls = []
    original = scaled.CLARABEL.solve_via_data

    def instrumented(self, data, warm_start, verbose, solver_opts, solver_cache=None):
        calls.append((warm_start, dict(solver_opts)))
        return original(
            self, data, warm_start, verbose, solver_opts, solver_cache
        )

    monkeypatch.setattr(scaled.CLARABEL, "solve_via_data", instrumented)
    adapter = ScaledIdentityStage2Problem(
        problem,
        numerical_schema=V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
    )
    value = adapter.solve(
        solver="CLARABEL",
        warm_start=False,
        max_iter=200,
        tol_gap_abs=1.0e-8,
        tol_gap_rel=1.0e-8,
        tol_feas=1.0e-8,
        equilibrate_enable=True,
    )

    assert np.isfinite(value)
    assert len(calls) == 1
    assert calls[0][0] is False
    assert adapter.audit["stage2_solver_invocations"] == 1
    assert adapter.audit["stage2_retry_count"] == 0
    assert adapter.audit["stage2_fallback_count"] == 0
    assert adapter.audit["stage2_scs_call_count"] == 0
    assert adapter.audit["stage2_numerical_schema"] == (
        V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA
    )


def test_update12_gate_requires_actual_hbf_authority_and_one_solve():
    interval = {
        "stage2_numerical_schema": (
            V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA
        ),
        "stage2_numerical_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
        "covariance_realization_mapping": (
            V11_ACTUAL_HBF_AUTHORITY_REALIZATION_MAPPING
        ),
        "stage2_solver_invocations": 1,
        "stage2_candidate_attempt_count": 1,
        "solver_status": "ok",
        "stage2_candidate_attempts": [
            {"solver": "CLARABEL", "solver_status": "optimal"}
        ],
        "stage2_retry_count": 0,
        "stage2_fallback_count": 0,
        "stage2_fallback_used": False,
        "stage2_scs_call_count": 0,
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
    }
    exported = {
        "hbf_interval_audit": [interval.copy(), interval.copy()],
        "invalid_log2_warning_count": 0,
        "reward": 0.25,
    }
    fields = {
        "queue_lengths": np.zeros(6),
        "last_dropped_bits": np.zeros(6),
        "last_tau_sw": 0.0,
        "last_e_sw": 0.0,
    }
    env = SimpleNamespace(
        config=SimpleNamespace(queue_max_bits=10.0),
        get_continuation_state=lambda: {"fields": fields},
    )

    assert _v11_transition_gate(exported, env)["all_checks_pass"] is True
    exported["hbf_interval_audit"][1]["stage2_solver_invocations"] = 2
    rejected = _v11_transition_gate(exported, env)
    assert rejected["checks"]["one_solve_only"] is False
    assert rejected["all_checks_pass"] is False


def test_checkpoint012_active_head_kl_is_zero_for_identical_policy_rows():
    row = {
        "raw_mean": np.zeros((2, 3)),
        "position_std": np.full(3, 0.2),
        "stay_probability": 0.35,
    }
    result = _active_head_kl(row, row)
    assert result["position_head_kl"] == pytest.approx(0.0, abs=1.0e-15)
    assert result["stay_head_kl"] == pytest.approx(0.0, abs=1.0e-15)
    assert result["combined_active_head_kl"] == pytest.approx(
        0.0, abs=1.0e-15
    )


def test_v11_retired_artifact_manifest_forbids_training_consumption():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads(
        (
            root
            / "docs/releases/layer1_stage2_v11_retired_artifacts.json"
        ).read_text(encoding="utf-8")
    )
    assert manifest["global_rules"] == [
        "NEVER_CONSUME",
        "NEVER_MIX_WITH_V11_TRAINING",
        "HISTORICAL_OR_DIAGNOSTIC_ONLY",
    ]
    assert manifest["deleted_or_modified_retired_artifacts"] is False
    assert manifest["training_consumption_authorized"] is False
