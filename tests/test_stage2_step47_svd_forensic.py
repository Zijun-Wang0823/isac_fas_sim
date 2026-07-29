from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from diagnostics.run_stage2_step47_svd_forensic import (
    CHECKPOINT,
    FAILURE_PACKAGE,
    RUN_DIR,
    audit_checkpoint011,
    audit_partial_batch,
    classify_root_cause,
    reconstruct_step47,
)
from diagnostics.stage2_conditioning_forensics import (
    deterministic_static_diagonal_equilibration,
    semantic_sparse_matrix_hash,
)
from diagnostics.stage2_step47_forensic_worker import _configured_arm
from diagnostics.stage2_step47_psd_analysis import (
    analyze_fallback_psd,
    covariance_block_audit,
    nearest_psd,
)
from diagnostics.stage2_basis_stability import load_case
from diagnostics.identity_stage2_update5 import checkpoint_fingerprint
from solvers.hbf_communication_preservation import (
    GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
)


def test_sparse_semantic_hash_ignores_layout_and_duplicate_storage():
    coo = sp.coo_matrix(
        (
            np.array([1.0, 2.0, 3.0, -1.0]),
            (
                np.array([0, 0, 1, 0]),
                np.array([0, 0, 1, 1]),
            ),
        ),
        shape=(3, 3),
    )
    csr = sp.csr_matrix(
        np.array([[3.0, -1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 0.0]])
    )
    assert semantic_sparse_matrix_hash(coo) == semantic_sparse_matrix_hash(csr)


def test_sparse_semantic_hash_detects_numeric_change():
    left = sp.eye(3, format="csr")
    right = left.copy()
    right.data[0] += 1.0e-12
    assert semantic_sparse_matrix_hash(left) != semantic_sparse_matrix_hash(right)


def test_static_equilibration_is_deterministic_and_cone_preserving():
    A = sp.csr_matrix(
        np.array(
            [
                [1.0e8, 0.0, 1.0],
                [0.0, 1.0e-8, 2.0],
                [1.0, 2.0, 0.0],
                [2.0, 4.0, 0.0],
            ]
        )
    )
    b = np.array([1.0, 2.0, 3.0, 6.0])
    c = np.array([1.0, -2.0, 3.0])
    labels = ["zero", "nonnegative", "soc_0", "soc_0"]
    first = deterministic_static_diagonal_equilibration(A, b, c, labels)
    second = deterministic_static_diagonal_equilibration(A, b, c, labels)
    assert first["row_scale_hash"] == second["row_scale_hash"]
    assert first["column_scale_hash"] == second["column_scale_hash"]
    assert first["scaled_A_semantic_hash"] == second["scaled_A_semantic_hash"]
    assert first["row_scale"][2] == first["row_scale"][3]
    assert np.all(first["row_scale"] > 0.0)
    assert np.all(first["column_scale"] > 0.0)


def test_nearest_psd_is_read_only_and_psd():
    matrix = np.array([[1.0, 0.0], [0.0, -1.0e-3]], dtype=complex)
    before = matrix.copy()
    projected, values, _ = nearest_psd(matrix)
    assert np.array_equal(matrix, before)
    assert values[0] == pytest.approx(-1.0e-3)
    assert np.min(np.linalg.eigvalsh(projected)) >= -1.0e-15


def test_covariance_block_audit_records_negative_eigenvector():
    matrix = np.diag([2.0, -0.25]).astype(complex)
    row = covariance_block_audit(
        matrix,
        owner="communication",
        rb_index=3,
        user_index_or_sensing_label=1,
        independently_owned=True,
    )
    assert row["minimum_eigenvalue"] == pytest.approx(-0.25)
    assert row["negative_eigenvalue_count"] == 1
    assert row["negative_eigenvalue_mass"] == pytest.approx(0.25)
    assert len(row["minimum_eigenvector"]) == 2


def test_root_cause_rule_selects_coordinate_failure():
    assert (
        classify_root_cause(
            production_svd_reproductions=[True, True, True],
            canonical_identical=True,
            static_valid_arm_count=2,
        )
        == "REPRODUCIBLE_CLARABEL_COORDINATE_FAILURE"
    )


def test_root_cause_rule_prioritizes_canonical_inconsistency():
    assert (
        classify_root_cause(
            production_svd_reproductions=[True, True, True],
            canonical_identical=False,
            static_valid_arm_count=2,
        )
        == "CANONICAL_ASSEMBLY_INCONSISTENCY"
    )


def _forensic_case():
    manifest = RUN_DIR / "working_manifest.json"
    if not manifest.is_file():
        pytest.skip("step-47 forensic replay manifest is not available")
    entry = json.loads(manifest.read_text(encoding="utf-8"))["cases"][0]
    return load_case(entry)


def test_named_arm_configuration_does_not_mutate_production_config():
    case = _forensic_case()
    production = case["hbf_preservation_config"]
    before = production.m4_stage2_parameterization
    D1 = _configured_arm(case, "D1")
    D2 = _configured_arm(case, "D2")
    D4 = _configured_arm(case, "D4")
    assert before == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
    assert D1.m4_stage2_parameterization == (
        GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )
    assert D2.m4_stage2_parameterization == (
        IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )
    assert D4 is production
    assert production.m4_stage2_parameterization == before


@pytest.mark.skipif(
    not FAILURE_PACKAGE.is_file(),
    reason="exact failed step-47 package is not available",
)
def test_exact_step47_action_reconstruction_without_sampling():
    _, loaded = audit_checkpoint011()
    reconstruction = reconstruct_step47(loaded)
    assert reconstruction["all_checks_pass"] is True
    assert reconstruction["no_sampling_performed"] is True
    assert reconstruction["sampled_stay"] is False
    assert reconstruction["sampled_duration"] == 2
    assert reconstruction["action_log_probability_masked"] == pytest.approx(
        -0.5188198521726205, abs=1.0e-14
    )
    assert reconstruction["policy_entropy_masked"] == pytest.approx(
        0.5014354605343707, abs=1.0e-14
    )


@pytest.mark.skipif(
    not CHECKPOINT.is_dir(),
    reason="checkpoint 011 is not available",
)
def test_checkpoint011_load_is_byte_read_only():
    before = checkpoint_fingerprint(CHECKPOINT)
    audit, _ = audit_checkpoint011()
    after = checkpoint_fingerprint(CHECKPOINT)
    assert audit["all_checks_pass"] is True
    assert before == after


@pytest.mark.skipif(
    not FAILURE_PACKAGE.is_file(),
    reason="partial Update-12 artifacts are not available",
)
def test_partial_update12_packages_remain_unconsumed_and_protected():
    audit = audit_partial_batch()
    assert audit["all_checks_pass"] is True
    assert audit["global_steps"] == [44, 45, 46]
    assert audit["gae_attempted"] is False
    assert audit["actor_optimizer_steps"] == 0
    assert audit["critic_optimizer_steps"] == 0
    assert audit["incomplete_batch_consumed"] is False
    assert audit["replacement_action_collected"] is False


@pytest.mark.skipif(
    not (RUN_DIR / "D4.covariance.npz").is_file(),
    reason="D4 covariance diagnostic is not available",
)
def test_exact_fallback_psd_and_projection_remain_hard_invalid():
    rows, summary = analyze_fallback_psd(
        RUN_DIR / "working_manifest.json",
        RUN_DIR / "D4.covariance.npz",
    )
    assert len(rows) == 112
    assert summary["global_minimum"]["minimum_eigenvalue"] == pytest.approx(
        -7.771954305350767e-4, rel=0.0, abs=1.0e-15
    )
    assert summary["classification"] == "MATERIAL_PSD_VIOLATION"
    assert (
        summary["nearest_psd"]["factorization"]["actual_hbf_hard_valid"]
        is False
    )
    assert (
        summary["nearest_psd"]["factorization"]["actual_hbf_gamma_fraction"]
        == pytest.approx(0.8125)
    )


@pytest.mark.skipif(
    not all((RUN_DIR / f"{name}.json").is_file() for name in ("P1", "P2", "P3")),
    reason="production forensic arm outputs are not available",
)
def test_fresh_production_arms_have_identical_semantic_canonical_data():
    identities = []
    for arm in ("P1", "P2", "P3"):
        result = json.loads(
            (RUN_DIR / f"{arm}.json").read_text(encoding="utf-8")
        )["result"]
        summary = result["canonical_attempts"][0]["summary"]
        identities.append(
            (
                summary["A_semantic_hash"],
                summary["A_pattern_semantic_hash"],
                summary["b_hash"],
                summary["c_hash"],
            )
        )
        assert result["svd_1_reproduced"] is True
    assert len(set(identities)) == 1


@pytest.mark.skipif(
    not all(
        path.is_file()
        for path in (
            RUN_DIR / "D1.json",
            RUN_DIR / "D2_retry01.json",
            RUN_DIR / "D4.json",
        )
    ),
    reason="diagnostic arm outputs are not available",
)
def test_diagnostic_arm_hard_gate_outcomes_are_not_training_acceptance():
    D1 = json.loads((RUN_DIR / "D1.json").read_text())["result"]
    D2 = json.loads((RUN_DIR / "D2_retry01.json").read_text())["result"]
    D4 = json.loads((RUN_DIR / "D4.json").read_text())["result"]
    assert D1["all_hard_checks_pass"] is True
    assert D2["all_hard_checks_pass"] is True
    assert D4["all_hard_checks_pass"] is False
    for result in (D1, D2, D4):
        assert result["diagnostic_only"] is True
        assert result["training_acceptance_forbidden"] is True


def test_forensic_tool_defines_no_training_outputs():
    source = (
        Path(__file__).resolve().parents[1]
        / "diagnostics/run_stage2_step47_svd_forensic.py"
    ).read_text(encoding="utf-8")
    assert "optimizer.step(" not in source
    assert "compute_gae(" not in source
    assert "save_checkpoint(" not in source
    assert "sample_action(" not in source
