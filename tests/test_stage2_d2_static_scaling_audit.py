from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from diagnostics.stage2_conditioning_forensics import (
    _cone_row_labels,
    algebraic_equivalence_audit,
    cone_block_scaling_audit,
    deterministic_static_diagonal_equilibration,
)
from diagnostics.stage2_d2_audit_worker import _configured
from diagnostics.stage2_d2_corpus import (
    SOURCE_COMMIT,
    build_d2_corpus_manifest,
    fixed_v9_candidate_contract,
    objective_quality_gate,
    semantic_json_hash,
)
from diagnostics.stage2_basis_stability import load_case
from diagnostics.run_stage2_step47_svd_forensic import RUN_DIR
from solvers.hbf_communication_preservation import (
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
)


def _algebraic_case(labels: list[str]) -> dict:
    rows = len(labels)
    columns = 4
    A = sp.csr_matrix(
        np.arange(1, rows * columns + 1, dtype=float).reshape(rows, columns)
        * np.where(np.arange(rows)[:, None] % 2, 1.0e-4, 1.0e4)
    )
    b = np.linspace(0.5, 1.5, rows)
    c = np.array([2.0, -3.0, 0.25, 5.0])
    scaling = deterministic_static_diagonal_equilibration(A, b, c, labels)
    z = np.array([0.1, -0.2, 0.3, 0.05])
    x = scaling["column_scale"] * z
    original_slack = b - np.asarray(A @ x).ravel()
    scaled_slack = scaling["row_scale"] * original_slack
    return algebraic_equivalence_audit(A, b, c, labels, z, scaled_slack)


@pytest.mark.parametrize(
    "labels",
    [
        ["zero"] * 4,
        ["nonnegative"] * 5,
        ["soc_0"] * 4,
        ["psd_0"] * 6,
        ["zero", "nonnegative", "soc_0", "soc_0", "psd_0", "psd_0", "psd_0"],
    ],
)
def test_d2_algebraic_mapping_is_bidirectional(labels):
    audit = _algebraic_case(labels)
    assert audit["all_checks_pass"] is True
    assert audit["objective_absolute_residual"] <= 1.0e-10
    assert audit["bidirectional_equation_residual"]["absolute"] <= 1.0e-10


def test_cone_block_audit_rejects_within_block_psd_scaling():
    audit = cone_block_scaling_audit(
        ["psd_0", "psd_0", "psd_0"], np.array([1.0, 1.0, 2.0])
    )
    assert audit["all_checks_pass"] is False
    assert audit["checks"]["uniform_within_every_block"] is False


def test_exact_step47_cone_layout_keeps_every_psd_triangle_whole():
    dims = SimpleNamespace(
        zero=12,
        nonneg=50,
        exp=0,
        soc=[],
        psd=[32] * 32,
        p3d=[],
    )
    labels = _cone_row_labels(dims, 16958)
    assert len(labels) == 16958
    for index in range(32):
        assert labels.count(f"psd_{index}") == 32 * 33 // 2


def test_exponential_cones_receive_separate_complete_labels():
    dims = SimpleNamespace(
        zero=0, nonneg=0, exp=2, soc=[], psd=[], p3d=[]
    )
    assert _cone_row_labels(dims, 6) == [
        "exponential_0",
        "exponential_0",
        "exponential_0",
        "exponential_1",
        "exponential_1",
        "exponential_1",
    ]


def test_scaling_function_contract_has_no_result_or_action_input():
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


def test_corpus_manifest_is_deterministic_and_has_required_coverage():
    first = build_d2_corpus_manifest()
    second = build_d2_corpus_manifest()
    assert first["manifest_hash"] == second["manifest_hash"]
    assert semantic_json_hash({k: v for k, v in first.items() if k != "manifest_hash"}) == first["manifest_hash"]
    assert first["required_coverage"]["step47_present"] is True
    assert first["required_coverage"]["historical_F_present"] is True
    assert first["required_coverage"]["updates_5_11_global_steps"] == list(
        range(16, 44)
    )
    assert first["required_coverage"]["steps_44_46"] == [44, 45, 46]
    assert first["unique_replayable_case_count"] == len(first["cases"])


def test_manifest_records_every_metadata_only_exclusion_reason():
    manifest = build_d2_corpus_manifest()
    assert manifest["metadata_only_case_count"] == 24
    assert all(
        row["exclusion_reason"] for row in manifest["metadata_only_cases"]
    )


def test_step47_expected_scaling_hashes_are_preserved():
    path = RUN_DIR / "D2_retry01.json"
    if not path.is_file():
        pytest.skip("step-47 D2 forensic artifact is unavailable")
    result = json.loads(path.read_text(encoding="utf-8"))["result"]
    scaling = result["canonical_attempts"][0]["direct_solver"]["scaling"]
    assert scaling["column_scale_hash"] == (
        "537895f2577f29353d59fa43424e47746a730be058640c32c96290a8bcb8d0b6"
    )
    assert scaling["row_scale_hash"] == (
        "00acd05af6b5bc2088e36c496c3ecf34d4739992b695c273374019867a0eb701"
    )


def test_d2_configuration_does_not_mutate_identity_production_config():
    manifest_path = RUN_DIR / "working_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("step-47 direct replay manifest is unavailable")
    locator = json.loads(manifest_path.read_text(encoding="utf-8"))["cases"][0]
    case = load_case(locator)
    production = case["hbf_preservation_config"]
    before = production.m4_stage2_parameterization
    configured = _configured(production, "D2")
    assert before == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
    assert configured.m4_stage2_parameterization == before
    assert configured is not production
    assert production.m4_stage2_parameterization == before


def test_objective_quality_gate_uses_predeclared_maximum_threshold():
    assert objective_quality_gate(0.94, 1.0)["passes"] is False
    assert objective_quality_gate(0.951, 1.0)["passes"] is True
    assert objective_quality_gate(0.091, 0.1)["passes"] is True
    assert objective_quality_gate(0.089, 0.1)["passes"] is False


def test_v9_contract_remains_nonproduction_and_hash_bound():
    contract = fixed_v9_candidate_contract(audit_passed=True)
    assert contract["numerical_schema_name"] == "mode_specific_v9_scaled_identity"
    assert contract["production_installed"] is False
    assert contract["retry"] is False
    assert contract["fallback"] is False
    assert contract["dynamic_basis_selection"] is False
    expected = semantic_json_hash(
        {key: value for key, value in contract.items() if key != "candidate_contract_hash"}
    )
    assert contract["candidate_contract_hash"] == expected


def test_audit_worker_defines_no_training_side_effects():
    source = (
        Path(__file__).resolve().parents[1]
        / "diagnostics/stage2_d2_audit_worker.py"
    ).read_text(encoding="utf-8")
    for forbidden in (
        "optimizer.step(",
        "compute_gae(",
        "sample_action(",
        "save_checkpoint(",
        "rollout.append(",
    ):
        assert forbidden not in source
    assert SOURCE_COMMIT == "27cd96c5aff10bf86aa2dfe4599ec4790cd0d009"
