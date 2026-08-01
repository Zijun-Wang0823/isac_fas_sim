from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pytest
import scipy.sparse as sp

from solvers.hbf_communication_preservation import (
    full_covariance_sensing_first_hbf_config,
    scaled_identity_v9_hbf_config,
    stage2_numerical_schema_for_config,
)
from solvers.stage2_scaled_identity import (
    ScaledIdentityStage2Problem,
    V8_STAGE2_NUMERICAL_SCHEMA,
    V9_CANDIDATE_CONTRACT_HASH,
    V9_SCALED_IDENTITY_BASIS_NAME,
    V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
    V9_STAGE2_NUMERICAL_CONTRACT_HASH,
    cone_block_scaling_audit,
    cone_row_labels,
    deterministic_static_diagonal_equilibration,
    stage2_numerical_contract_metadata,
)


ROOT = Path(__file__).resolve().parents[1]


def _synthetic_canonical():
    labels = ["zero"] * 2 + ["soc_0"] * 3 + ["psd_0"] * 3
    A = sp.csr_matrix(
        np.arange(1, 33, dtype=float).reshape(8, 4)
        * np.where(np.arange(8)[:, None] % 2, 1.0e-4, 1.0e4)
    )
    b = np.linspace(0.5, 1.5, 8)
    c = np.array([2.0, -3.0, 0.25, 5.0])
    return A, b, c, labels


def test_v9_d2_algebraic_and_inverse_mapping_are_exact():
    A, b, c, labels = _synthetic_canonical()
    scaling = deterministic_static_diagonal_equilibration(A, b, c, labels)
    z = np.array([0.1, -0.2, 0.3, 0.05])
    x = scaling["column_scale"] * z
    slack = b - np.asarray(A @ x).ravel()
    scaled_slack = scaling["row_scale"] * slack

    assert np.allclose(x / scaling["column_scale"], z, rtol=0.0, atol=0.0)
    assert np.allclose(
        scaled_slack / scaling["row_scale"], slack, rtol=0.0, atol=1.0e-13
    )
    assert float(c @ x) == pytest.approx(
        float(scaling["objective"] @ z), rel=0.0, abs=1.0e-12
    )
    assert np.allclose(
        scaling["matrix"] @ z + scaled_slack,
        scaling["row_scale"] * b,
        rtol=0.0,
        atol=1.0e-10,
    )


def test_v9_scaling_is_deterministic_and_preserves_complete_cones():
    A, b, c, labels = _synthetic_canonical()
    first = deterministic_static_diagonal_equilibration(A, b, c, labels)
    second = deterministic_static_diagonal_equilibration(A, b, c, labels)
    for key in (
        "column_scale_hash",
        "row_scale_hash",
        "scaled_A_semantic_hash",
        "scaled_b_hash",
        "scaled_c_hash",
    ):
        assert first[key] == second[key]
    assert first["cone_block_audit"]["all_checks_pass"] is True
    rejected = cone_block_scaling_audit(
        ["psd_0", "psd_0", "psd_0"], np.array([1.0, 1.0, 2.0])
    )
    assert rejected["all_checks_pass"] is False


def test_v9_cone_labels_never_merge_exponential_or_split_psd_blocks():
    dims = SimpleNamespace(
        zero=2, nonneg=4, exp=2, soc=[3], psd=[2, 3], p3d=[]
    )
    labels = cone_row_labels(dims, 2 + 4 + 6 + 3 + 3 + 6)
    assert labels.count("exponential_0") == 3
    assert labels.count("exponential_1") == 3
    assert labels.count("psd_0") == 3
    assert labels.count("psd_1") == 6


def test_v9_contract_hash_is_bound_to_the_tracked_candidate_contract():
    tracked = json.loads(
        (ROOT / "docs/releases/layer1_stage2_v9_candidate_contract.json").read_text(
            encoding="utf-8"
        )
    )
    metadata = stage2_numerical_contract_metadata(
        V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA
    )
    assert tracked["candidate_contract_hash"] == V9_CANDIDATE_CONTRACT_HASH
    assert tracked["proposed_numerical_schema_hash"] != (
        V9_STAGE2_NUMERICAL_CONTRACT_HASH
    )
    assert metadata["stage2_basis_name"] == V9_SCALED_IDENTITY_BASIS_NAME
    assert (
        metadata["stage2_numerical_contract_hash"]
        == V9_STAGE2_NUMERICAL_CONTRACT_HASH
    )


def test_v9_config_has_no_retry_fallback_scs_or_psd_repair():
    config = scaled_identity_v9_hbf_config()
    assert stage2_numerical_schema_for_config(config) == (
        V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA
    )
    assert config.repair_solver == "CLARABEL"
    assert config.full_covariance_fallback_solver == ""
    assert config.full_covariance_fallback_on_numerical_error is False
    assert config.m4_primary_candidate_postcheck_retry is False
    assert config.m4_primary_candidate_retry_cold_start is False
    assert config.m4_postcheck_failed_candidate_use_fallback is False
    assert config.m4_tiny_psd_repair_enabled is False


def test_v8_explicit_config_and_physical_hash_remain_unchanged():
    before = full_covariance_sensing_first_hbf_config()
    assert stage2_numerical_schema_for_config(before) == V8_STAGE2_NUMERICAL_SCHEMA
    assert before.full_covariance_fallback_solver == "SCS"
    assert before.m4_primary_candidate_postcheck_retry is True
    assert before.normalized_hash == (
        "5a9f495e6872018599c66b3034d992beff1d2ec0c5684b1feef48959f2a6d909"
    )


def test_direct_v9_adapter_runs_one_cold_clarabel_and_maps_objective(monkeypatch):
    import solvers.stage2_scaled_identity as scaled

    x = cp.Variable(2)
    X = cp.Variable((2, 2), symmetric=True)
    problem = cp.Problem(
        cp.Maximize(x[0] + 0.2 * cp.trace(X)),
        [cp.SOC(1.0, x), x >= 0.0, X >> 0.0, cp.trace(X) <= 2.0],
    )
    calls = []
    original = scaled.CLARABEL.solve_via_data

    def instrumented(self, data, warm_start, verbose, solver_opts, solver_cache=None):
        calls.append(
            {
                "warm_start": warm_start,
                "solver_opts": dict(solver_opts),
            }
        )
        return original(
            self,
            data,
            warm_start,
            verbose,
            solver_opts,
            solver_cache,
        )

    monkeypatch.setattr(scaled.CLARABEL, "solve_via_data", instrumented)
    adapter = ScaledIdentityStage2Problem(problem)
    value = adapter.solve(
        solver="CLARABEL",
        warm_start=False,
        max_iter=200,
        tol_gap_abs=1.0e-8,
        tol_gap_rel=1.0e-8,
        tol_feas=1.0e-8,
        equilibrate_enable=True,
    )

    assert len(calls) == 1
    assert calls[0]["warm_start"] is False
    assert np.isfinite(value)
    assert adapter.audit["stage2_solver_invocations"] == 1
    assert adapter.audit["stage2_retry_count"] == 0
    assert adapter.audit["stage2_fallback_count"] == 0
    assert adapter.audit["stage2_scs_call_count"] == 0
    assert adapter.audit["stage2_inverse_mapping_valid"] is True
    assert adapter.audit["stage2_cone_block_audit"]["all_checks_pass"] is True
    assert adapter.audit["stage2_objective_mapping_absolute_residual"] <= 1.0e-10


def test_v9_scaling_api_has_no_result_action_or_case_specific_input():
    parameters = inspect.signature(
        deterministic_static_diagonal_equilibration
    ).parameters
    assert set(parameters) == {
        "matrix",
        "rhs",
        "objective",
        "cone_labels",
        "norm_floor",
        "scale_minimum",
        "scale_maximum",
    }


def test_failed_canary_case_persists_progress_and_stops(tmp_path):
    from diagnostics.stage2_v9_fasttrack import _require_case_passed

    manifest = {"manifest_hash": "frozen", "case_count": 24}
    result = {
        "case_id": "V9_TEST",
        "numerical_pass": True,
        "physical_pass": False,
        "actual_hbf_pass": False,
    }
    reconstruction = {
        "case_id": "V9_TEST",
        "all_checks_pass": True,
        "checks": {"canonical_hashes_exact": True},
    }

    with pytest.raises(RuntimeError, match="failed an authoritative gate"):
        _require_case_passed(
            tmp_path, manifest, [result], [reconstruction]
        )

    progress = json.loads(
        (tmp_path / "prospective_canary_progress.json").read_text(
            encoding="utf-8"
        )
    )
    assert progress["generated"] == 1
    assert progress["first_failed_case"] == "V9_TEST"
    assert (tmp_path / "prospective_case_results.partial.csv").is_file()
    assert (tmp_path / "prospective_reconstruction.partial.csv").is_file()
