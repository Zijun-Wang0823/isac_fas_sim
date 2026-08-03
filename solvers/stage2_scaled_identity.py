from __future__ import annotations

import hashlib
import json
import contextvars
import copy
from types import SimpleNamespace
from typing import Any

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
from cvxpy.reductions.solvers.conic_solvers.clarabel_conif import CLARABEL


V8_STAGE2_NUMERICAL_SCHEMA = "mode_specific_v8"
V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA = (
    "mode_specific_v9_scaled_identity"
)
V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA = (
    "mode_specific_v11_scaled_identity_actual_hbf_authoritative"
)
V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA = (
    "mode_specific_v12_d2_primary_d1_svd_fallback_actual_hbf_authoritative"
)
V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA = (
    "mode_specific_v13_d2_primary_d1_precandidate_clarabel_allowlist_"
    "actual_hbf_authoritative"
)
V9_SCALED_IDENTITY_BASIS_NAME = (
    "identity_zero_slack_static_block_equilibrated"
)
V11_ACTUAL_HBF_AUTHORITY_REALIZATION_MAPPING = (
    "actual_hbf_authoritative_psd_projection_v1"
)
V9_CANDIDATE_CONTRACT_HASH = (
    "d0a1f21f8fd85a9193aa4d61e8112bf6388d0756da7ff60d564c9294effafaf5"
)
V9_STAGE2_NUMERICAL_CONTRACT_HASH = (
    "a9fd473567bcf160d25179aaf32cf948b5cd0415e3e585949cdba65836f1f6e9"
)
V9_SCALING_RULE_VERSION = "d2_static_diagonal_equilibration_v1"
V9_CONE_LABEL_SCHEMA = "cvxpy_complete_cone_blocks_v1"
V9_INVERSE_MAPPING_SCHEMA = "canonical_x_Dz_dual_Ez_slack_E_inverse_v1"
V11_STAGE2_NUMERICAL_CONTRACT_HASH = (
    "824e8742e2f207adbc4c9298684f7fecbe2e6576febafe96fb399941ec4905fb"
)
V12_APPROVED_EXCEPTION_TYPE = "PanicException"
V12_APPROVED_EXCEPTION_MESSAGE = "SVD error: SVD(1)"
V12_D1_FALLBACK_BASIS_NAME = "gram_orthonormal_zero_slack"
V13_FALLBACK_CLASSIFIER = (
    "approved_pre_candidate_clarabel_numerical_failure_v2"
)
V13_CLARABEL_ADAPTER_FAILURE_MESSAGE = (
    "Solver 'CLARABEL' failed. Try another solver, or solve with verbose=True "
    "for more information."
)
V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST = (
    {
        "signature_id": "clarabel_panic_svd_1_v1",
        "event_kind": "internal_numerical_exception",
        "exception_type": V12_APPROVED_EXCEPTION_TYPE,
        "exception_module": "pyo3_runtime",
        "message_match": "contains",
        "message_pattern": V12_APPROVED_EXCEPTION_MESSAGE,
        "raw_status": None,
        "raw_status_class": None,
        "clarabel_version": "0.11.1",
        "required_structural_predicates": "v13_pre_candidate_all",
        "reference_forensic_case": "stage2_v12_exact_failed_chain_replay_v1",
        "reference_canonical_hash": (
            "7113a8c9d9a7f55fb1a068fcb543b771854c9ad8dde6ef2dc5a7027c437aaec6"
        ),
        "d1_validation_hash": (
            "e4049e059881a87ec0a6eebeec9f07b58fe092be724b39117ad269dae5e4d371"
        ),
        "approval_rationale": (
            "historical deterministic Clarabel SVD panic recovered by the fixed D1"
        ),
    },
    {
        "signature_id": "clarabel_insufficient_progress_unpack_v1",
        "event_kind": "internal_numerical_status",
        "exception_type": "SolverError",
        "exception_module": "cvxpy.error",
        "message_match": "exact",
        "message_pattern": V13_CLARABEL_ADAPTER_FAILURE_MESSAGE,
        "raw_status": "InsufficientProgress",
        "raw_status_class": "builtins.SolverStatus",
        "clarabel_version": "0.11.1",
        "required_structural_predicates": "v13_pre_candidate_all",
        "reference_forensic_case": "checkpoint013_frozen_state0_interval0",
        "reference_canonical_hash": (
            "7d2f10d962efcece4c480dfb09c42919548997d6b636fa0badc8a5b856efc688"
        ),
        "d1_validation_hash": (
            "f03f79e61aaaa2d8b57ab89e49ccb981d22855331a895bf36ec330652450fe02"
        ),
        "approval_rationale": (
            "three-process finite canonical reproduction and fixed-D1 final-effect pass"
        ),
    },
)
V12_STAGE2_NUMERICAL_CONTRACT = {
    "schema": V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    "primary_basis": V9_SCALED_IDENTITY_BASIS_NAME,
    "fallback_basis": V12_D1_FALLBACK_BASIS_NAME,
    "approved_exception_type": V12_APPROVED_EXCEPTION_TYPE,
    "approved_exception_message_contains": V12_APPROVED_EXCEPTION_MESSAGE,
    "candidate_count_before_fallback": 0,
    "canonical_problem_immutable": True,
    "primary_clarabel_invocation_limit": 1,
    "fallback_clarabel_invocation_limit": 1,
    "warm_start_retries": 0,
    "scs_invocations": 0,
    "d2_inverse_mapping": V9_INVERSE_MAPPING_SCHEMA,
    "d1_inverse_mapping": "orthonormal_basis_congruence_v1",
    "realization_mapping": V11_ACTUAL_HBF_AUTHORITY_REALIZATION_MAPPING,
    "final_metric_authority": "actual_hbf",
    "reward_authority": "actual_hbf_only",
    "reward_based_candidate_selection": False,
}
V13_STAGE2_NUMERICAL_CONTRACT = {
    "schema": V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
    "primary_basis": V9_SCALED_IDENTITY_BASIS_NAME,
    "fallback_basis": V12_D1_FALLBACK_BASIS_NAME,
    "fallback_classifier": V13_FALLBACK_CLASSIFIER,
    "failure_allowlist": V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST,
    "structural_eligibility": "v13_pre_candidate_all",
    "candidate_count_before_fallback": 0,
    "canonical_problem_immutable": True,
    "primary_clarabel_invocation_limit": 1,
    "fallback_clarabel_invocation_limit": 1,
    "total_clarabel_invocation_limit": 2,
    "warm_start_retries": 0,
    "scs_invocations": 0,
    "d2_inverse_mapping": V9_INVERSE_MAPPING_SCHEMA,
    "d1_inverse_mapping": "orthonormal_basis_congruence_v1",
    "realization_mapping": V11_ACTUAL_HBF_AUTHORITY_REALIZATION_MAPPING,
    "grouped_ttd_factorization": "unchanged_production_grouped_ttd",
    "final_metric_authority": "actual_hbf",
    "reward_authority": "actual_hbf_only",
    "reward_based_candidate_selection": False,
}
V9_NORM_FLOOR = 1.0e-12
V9_SCALE_MINIMUM = 1.0e-6
V9_SCALE_MAXIMUM = 1.0e6
_ACTIVE_PRODUCTION_RECORDER: contextvars.ContextVar[
    list[dict[str, Any]] | None
] = contextvars.ContextVar("stage2_v9_production_recorder", default=None)


class Stage2ProductionRecorder:
    """Task-local diagnostic capture of complete v9 canonical inputs."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._token = None

    def __enter__(self) -> Stage2ProductionRecorder:
        self._token = _ACTIVE_PRODUCTION_RECORDER.set(self.records)
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._token is not None:
            _ACTIVE_PRODUCTION_RECORDER.reset(self._token)


def _semantic_json_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Defined after the hashing helper so the persisted identity is deterministic.
V12_STAGE2_NUMERICAL_CONTRACT_HASH = _semantic_json_hash(
    V12_STAGE2_NUMERICAL_CONTRACT
)
V13_STAGE2_NUMERICAL_CONTRACT_HASH = _semantic_json_hash(
    V13_STAGE2_NUMERICAL_CONTRACT
)
V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH = _semantic_json_hash(
    V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST
)


def approved_v13_clarabel_failure_signature(
    *,
    exception_type: str,
    exception_module: str,
    exception_message: str,
    raw_status: str,
    raw_status_class: str,
) -> dict[str, Any] | None:
    """Return the exact approved Clarabel event, never a broad failure class."""

    for entry in V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST:
        if str(exception_type) != entry["exception_type"]:
            continue
        if str(exception_module) != entry["exception_module"]:
            continue
        if entry["message_match"] == "exact":
            message_matches = str(exception_message) == entry["message_pattern"]
        else:
            message_matches = entry["message_pattern"] in str(exception_message)
        if not message_matches:
            continue
        expected_status = entry["raw_status"]
        expected_status_class = entry["raw_status_class"]
        if expected_status is not None and str(raw_status) != expected_status:
            continue
        if (
            expected_status_class is not None
            and str(raw_status_class) != expected_status_class
        ):
            continue
        return copy.deepcopy(entry)
    return None


def stage2_numerical_contract_metadata(schema: str) -> dict[str, Any]:
    """Return versioned Stage-2 representation metadata independent of HBF physics."""

    selected = str(schema).strip().lower()
    if selected == V8_STAGE2_NUMERICAL_SCHEMA:
        return {
            "stage2_numerical_schema": V8_STAGE2_NUMERICAL_SCHEMA,
            "stage2_basis_name": "identity_zero_slack",
            "stage2_numerical_contract_hash": "",
            "stage2_candidate_contract_hash": "",
            "stage2_scaling_rule_version": "none",
            "stage2_cone_label_schema": "none",
            "stage2_inverse_mapping_schema": "identity",
        }
    if selected == V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA:
        production_identity = {
            "schema": V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
            "basis": V9_SCALED_IDENTITY_BASIS_NAME,
            "scaling": V9_SCALING_RULE_VERSION,
            "realization_mapping": V11_ACTUAL_HBF_AUTHORITY_REALIZATION_MAPPING,
            "stage2_covariance_authority": "provisional",
            "raw_psd_authority": "diagnostic_only",
            "realized_covariance_authority": "factorization_input",
            "final_metric_authority": "actual_hbf",
            "reward_authority": "actual_hbf_only",
            "dynamic_candidate_selection": False,
            "solver_retry": False,
            "fallback_solver": False,
            "scs_production": False,
        }
        actual_hash = _semantic_json_hash(production_identity)
        if actual_hash != V11_STAGE2_NUMERICAL_CONTRACT_HASH:
            raise RuntimeError("embedded v11 Stage-2 realization contract is inconsistent")
        return {
            "stage2_numerical_schema": (
                V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA
            ),
            "stage2_basis_name": V9_SCALED_IDENTITY_BASIS_NAME,
            "stage2_numerical_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
            "stage2_candidate_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
            "stage2_realization_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
            "stage2_scaling_rule_version": V9_SCALING_RULE_VERSION,
            "stage2_cone_label_schema": V9_CONE_LABEL_SCHEMA,
            "stage2_inverse_mapping_schema": V9_INVERSE_MAPPING_SCHEMA,
            "stage2_realization_mapping": (
                V11_ACTUAL_HBF_AUTHORITY_REALIZATION_MAPPING
            ),
            "stage2_covariance_authority": "provisional",
            "stage2_final_metric_authority": "actual_hbf",
            "stage2_reward_authority": "actual_hbf_only",
        }
    if selected == V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA:
        return {
            "stage2_numerical_schema": selected,
            "stage2_basis_name": V9_SCALED_IDENTITY_BASIS_NAME,
            "stage2_primary_basis_name": V9_SCALED_IDENTITY_BASIS_NAME,
            "stage2_fallback_basis_name": V12_D1_FALLBACK_BASIS_NAME,
            "stage2_numerical_contract_hash": V12_STAGE2_NUMERICAL_CONTRACT_HASH,
            "stage2_candidate_contract_hash": V12_STAGE2_NUMERICAL_CONTRACT_HASH,
            "stage2_realization_contract_hash": V12_STAGE2_NUMERICAL_CONTRACT_HASH,
            "stage2_scaling_rule_version": V9_SCALING_RULE_VERSION,
            "stage2_cone_label_schema": V9_CONE_LABEL_SCHEMA,
            "stage2_inverse_mapping_schema": V9_INVERSE_MAPPING_SCHEMA,
            "stage2_fallback_inverse_mapping_schema": (
                "orthonormal_basis_congruence_v1"
            ),
            "stage2_realization_mapping": (
                V11_ACTUAL_HBF_AUTHORITY_REALIZATION_MAPPING
            ),
            "stage2_covariance_authority": "provisional",
            "stage2_final_metric_authority": "actual_hbf",
            "stage2_reward_authority": "actual_hbf_only",
            "stage2_approved_exception_type": V12_APPROVED_EXCEPTION_TYPE,
            "stage2_approved_exception_message_contains": (
                V12_APPROVED_EXCEPTION_MESSAGE
            ),
        }
    if selected == V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA:
        return {
            "stage2_numerical_schema": selected,
            "stage2_basis_name": V9_SCALED_IDENTITY_BASIS_NAME,
            "stage2_primary_basis_name": V9_SCALED_IDENTITY_BASIS_NAME,
            "stage2_fallback_basis_name": V12_D1_FALLBACK_BASIS_NAME,
            "stage2_numerical_contract_hash": V13_STAGE2_NUMERICAL_CONTRACT_HASH,
            "stage2_candidate_contract_hash": V13_STAGE2_NUMERICAL_CONTRACT_HASH,
            "stage2_realization_contract_hash": V13_STAGE2_NUMERICAL_CONTRACT_HASH,
            "stage2_scaling_rule_version": V9_SCALING_RULE_VERSION,
            "stage2_cone_label_schema": V9_CONE_LABEL_SCHEMA,
            "stage2_inverse_mapping_schema": V9_INVERSE_MAPPING_SCHEMA,
            "stage2_fallback_inverse_mapping_schema": (
                "orthonormal_basis_congruence_v1"
            ),
            "stage2_realization_mapping": (
                V11_ACTUAL_HBF_AUTHORITY_REALIZATION_MAPPING
            ),
            "stage2_covariance_authority": "provisional",
            "stage2_final_metric_authority": "actual_hbf",
            "stage2_reward_authority": "actual_hbf_only",
            "stage2_fallback_classifier": V13_FALLBACK_CLASSIFIER,
            "stage2_failure_allowlist_hash": (
                V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH
            ),
        }
    if selected != V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA:
        raise ValueError(f"unknown Stage-2 numerical schema: {schema}")
    production_identity = {
        "schema": V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
        "contract_hash": V9_CANDIDATE_CONTRACT_HASH,
    }
    actual_hash = _semantic_json_hash(production_identity)
    if actual_hash != V9_STAGE2_NUMERICAL_CONTRACT_HASH:
        raise RuntimeError("embedded v9 Stage-2 numerical contract is inconsistent")
    return {
        "stage2_numerical_schema": V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
        "stage2_basis_name": V9_SCALED_IDENTITY_BASIS_NAME,
        "stage2_numerical_contract_hash": V9_STAGE2_NUMERICAL_CONTRACT_HASH,
        "stage2_candidate_contract_hash": V9_CANDIDATE_CONTRACT_HASH,
        "stage2_scaling_rule_version": V9_SCALING_RULE_VERSION,
        "stage2_cone_label_schema": V9_CONE_LABEL_SCHEMA,
        "stage2_inverse_mapping_schema": V9_INVERSE_MAPPING_SCHEMA,
    }


def _sha256_arrays(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def semantic_sparse_matrix_hash(matrix: sp.spmatrix) -> str:
    canonical = sp.coo_matrix(matrix, copy=True)
    canonical.sum_duplicates()
    canonical.eliminate_zeros()
    if canonical.nnz:
        order = np.lexsort((canonical.col, canonical.row))
        row = np.asarray(canonical.row[order], dtype=np.int64)
        column = np.asarray(canonical.col[order], dtype=np.int64)
        data = np.asarray(canonical.data[order])
    else:
        row = np.zeros(0, dtype=np.int64)
        column = np.zeros(0, dtype=np.int64)
        data = np.zeros(0, dtype=canonical.dtype)
    return _sha256_arrays(
        np.asarray(canonical.shape, dtype=np.int64), row, column, data
    )


def cone_row_labels(dims: Any, row_count: int) -> list[str]:
    """Label every complete CVXPY cone block without splitting its rows."""

    labels: list[str] = []

    def extend(label: str, count: int) -> None:
        labels.extend([label] * int(count))

    extend("zero", int(dims.zero))
    extend("nonnegative", int(dims.nonneg))
    for index in range(int(dims.exp)):
        extend(f"exponential_{index}", 3)
    for index, size in enumerate(dims.soc):
        extend(f"soc_{index}", int(size))
    for index, size in enumerate(dims.psd):
        extend(f"psd_{index}", int(size) * (int(size) + 1) // 2)
    for index, _ in enumerate(dims.p3d):
        extend(f"power3d_{index}", 3)
    if len(labels) != int(row_count):
        raise ValueError(
            f"cone rows do not match canonical A: {len(labels)} != {row_count}"
        )
    return labels


def cone_block_scaling_audit(
    cone_labels: list[str], row_scale: np.ndarray
) -> dict[str, Any]:
    labels = np.asarray(cone_labels, dtype=object)
    scale = np.asarray(row_scale, dtype=float).ravel()
    if labels.size != scale.size:
        raise ValueError("cone labels and row scales have different lengths")
    blocks: list[dict[str, Any]] = []
    for label in dict.fromkeys(cone_labels):
        selected = scale[labels == label]
        unique = np.unique(selected)
        blocks.append(
            {
                "label": label,
                "row_count": int(selected.size),
                "scale": None if unique.size != 1 else float(unique[0]),
                "finite": bool(np.all(np.isfinite(selected))),
                "strictly_positive": bool(np.all(selected > 0.0)),
                "uniform_within_block": bool(unique.size == 1),
            }
        )
    checks = {
        "row_count_exact": int(labels.size) == int(scale.size),
        "all_finite": bool(np.all(np.isfinite(scale))),
        "all_strictly_positive": bool(np.all(scale > 0.0)),
        "uniform_within_every_block": all(
            row["uniform_within_block"] for row in blocks
        ),
    }
    return {
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "blocks": blocks,
    }


def deterministic_static_diagonal_equilibration(
    matrix: sp.spmatrix,
    rhs: np.ndarray,
    objective: np.ndarray,
    cone_labels: list[str],
    *,
    norm_floor: float = V9_NORM_FLOOR,
    scale_minimum: float = V9_SCALE_MINIMUM,
    scale_maximum: float = V9_SCALE_MAXIMUM,
) -> dict[str, Any]:
    """Apply the audited D2 static variable and complete-cone scaling."""

    value = sp.csr_matrix(matrix)
    b = np.asarray(rhs, dtype=float).ravel()
    c = np.asarray(objective, dtype=float).ravel()
    if value.shape != (b.size, c.size):
        raise ValueError("canonical A, b, and c shapes are inconsistent")
    if len(cone_labels) != b.size:
        raise ValueError("cone label count does not match canonical rows")
    if not (
        np.all(np.isfinite(value.data))
        and np.all(np.isfinite(b))
        and np.all(np.isfinite(c))
    ):
        raise ValueError("canonical A, b, and c must be finite")

    column_norm = np.sqrt(
        np.asarray(value.multiply(value).sum(axis=0)).ravel() + c * c
    )
    column_scale = np.clip(
        1.0 / np.sqrt(np.maximum(column_norm, norm_floor)),
        scale_minimum,
        scale_maximum,
    )
    column_scaled = value @ sp.diags(column_scale, format="csr")
    row_norm = np.sqrt(
        np.asarray(column_scaled.multiply(column_scaled).sum(axis=1)).ravel()
        + b * b
    )
    row_scale = np.ones(b.size, dtype=float)
    labels = np.asarray(cone_labels, dtype=object)
    for label in dict.fromkeys(cone_labels):
        selected = labels == label
        positive = row_norm[selected]
        positive = positive[positive > 0.0]
        representative = (
            norm_floor if positive.size == 0 else float(np.median(positive))
        )
        row_scale[selected] = np.clip(
            1.0 / np.sqrt(max(representative, norm_floor)),
            scale_minimum,
            scale_maximum,
        )

    if not (
        np.all(np.isfinite(column_scale))
        and np.all(column_scale > 0.0)
        and np.all(np.isfinite(row_scale))
        and np.all(row_scale > 0.0)
    ):
        raise ValueError("D2 scales must be finite, positive, and invertible")
    block_audit = cone_block_scaling_audit(cone_labels, row_scale)
    if not block_audit["all_checks_pass"]:
        raise ValueError("D2 row scaling does not preserve complete cone blocks")

    scaled_matrix = (
        sp.diags(row_scale, format="csr") @ column_scaled
    ).tocsr()
    scaled_rhs = row_scale * b
    scaled_objective = column_scale * c
    return {
        "matrix": scaled_matrix,
        "rhs": scaled_rhs,
        "objective": scaled_objective,
        "row_scale": row_scale,
        "column_scale": column_scale,
        "row_scale_hash": _sha256_arrays(row_scale),
        "column_scale_hash": _sha256_arrays(column_scale),
        "scaled_A_semantic_hash": semantic_sparse_matrix_hash(scaled_matrix),
        "scaled_b_hash": _sha256_arrays(scaled_rhs),
        "scaled_c_hash": _sha256_arrays(scaled_objective),
        "cone_block_audit": block_audit,
    }


def _canonical_problem_hashes(
    matrix: sp.spmatrix, rhs: np.ndarray, objective: np.ndarray
) -> dict[str, str]:
    return {
        "unscaled_A_semantic_hash": semantic_sparse_matrix_hash(matrix),
        "unscaled_b_hash": _sha256_arrays(np.asarray(rhs, dtype=float)),
        "unscaled_c_hash": _sha256_arrays(np.asarray(objective, dtype=float)),
    }


def reconstruct_scaled_identity_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Independently rebuild D2 canonical data and require exact semantic hashes."""

    if bundle.get("schema_version") != (
        "stage2_v9_direct_reconstruction_bundle_v1"
    ):
        raise ValueError("unexpected v9 direct reconstruction bundle schema")
    matrix = sp.csr_matrix(bundle["unscaled_A"])
    rhs = np.asarray(bundle["unscaled_b"], dtype=float)
    objective = np.asarray(bundle["unscaled_c"], dtype=float)
    labels = cone_row_labels(bundle["cone_dims"], matrix.shape[0])
    scaling = deterministic_static_diagonal_equilibration(
        matrix, rhs, objective, labels
    )
    recorded_audit = dict(bundle.get("solve_audit", {}))
    hashes = {
        **_canonical_problem_hashes(matrix, rhs, objective),
        "stage2_column_scale_hash": scaling["column_scale_hash"],
        "stage2_row_scale_hash": scaling["row_scale_hash"],
        "stage2_scaled_A_semantic_hash": scaling["scaled_A_semantic_hash"],
        "stage2_scaled_b_hash": scaling["scaled_b_hash"],
        "stage2_scaled_c_hash": scaling["scaled_c_hash"],
    }
    checks = {
        "cone_labels_exact": labels == list(bundle["cone_labels"]),
        "column_scale_exact": np.array_equal(
            scaling["column_scale"], np.asarray(bundle["column_scale"])
        ),
        "row_scale_exact": np.array_equal(
            scaling["row_scale"], np.asarray(bundle["row_scale"])
        ),
        "scaled_A_exact": (
            scaling["matrix"] != sp.csr_matrix(bundle["scaled_A"])
        ).nnz
        == 0,
        "scaled_b_exact": np.array_equal(
            scaling["rhs"], np.asarray(bundle["scaled_b"])
        ),
        "scaled_c_exact": np.array_equal(
            scaling["objective"], np.asarray(bundle["scaled_c"])
        ),
        "canonical_hashes_exact": all(
            not recorded_audit or recorded_audit.get(key) == value
            for key, value in hashes.items()
        ),
        "cone_blocks_preserved": scaling["cone_block_audit"][
            "all_checks_pass"
        ],
    }
    return {
        "hashes": hashes,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def solve_scaled_identity_clarabel(
    problem: cp.Problem,
    *,
    numerical_schema: str = V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
    solve_kwargs: dict[str, Any] | None = None,
    audit_sink: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run exactly one cold Clarabel invocation on the audited v9 canonical form."""

    kwargs = {} if solve_kwargs is None else dict(solve_kwargs)
    verbose = bool(kwargs.pop("verbose", False))
    data, chain, inverse_data = problem.get_problem_data("CLARABEL")
    matrix = sp.csr_matrix(data["A"])
    rhs = np.asarray(data["b"], dtype=float)
    objective = np.asarray(data["c"], dtype=float)
    labels = cone_row_labels(data["dims"], matrix.shape[0])
    scaling = deterministic_static_diagonal_equilibration(
        matrix, rhs, objective, labels
    )
    contract = stage2_numerical_contract_metadata(numerical_schema)
    audit = {
        **contract,
        **_canonical_problem_hashes(matrix, rhs, objective),
        "stage2_solver_invocations": 1,
        "stage2_retry_count": 0,
        "stage2_fallback_count": 0,
        "stage2_scs_call_count": 0,
        "stage2_warm_start_used": False,
        "stage2_candidate_count": 0,
        "stage2_mapped_covariance_exists": False,
        "stage2_covariance_realization_started": False,
        "stage2_factorization_started": False,
        "stage2_actual_hbf_metrics_computed": False,
        "stage2_inverse_mapping_valid": False,
        "stage2_column_scale_hash": scaling["column_scale_hash"],
        "stage2_row_scale_hash": scaling["row_scale_hash"],
        "stage2_scaled_A_semantic_hash": scaling["scaled_A_semantic_hash"],
        "stage2_scaled_b_hash": scaling["scaled_b_hash"],
        "stage2_scaled_c_hash": scaling["scaled_c_hash"],
        "stage2_cone_block_audit": scaling["cone_block_audit"],
        "stage2_cone_block_manifest": [
            {"label": label, "row_count": labels.count(label)}
            for label in dict.fromkeys(labels)
        ],
        "stage2_cone_layout_hash": _semantic_json_hash(labels),
        "stage2_raw_solver_status": "invoking",
    }
    if audit_sink is not None:
        audit_sink.clear()
        audit_sink.update(copy.deepcopy(audit))
    recorder = _ACTIVE_PRODUCTION_RECORDER.get()
    recorded: dict[str, Any] | None = None
    if recorder is not None:
        from core.solver_advisory import solver_advisory_context_snapshot

        recorded = {
            "schema_version": "stage2_v9_direct_reconstruction_bundle_v1",
            "unscaled_A": matrix.copy(),
            "unscaled_b": rhs.copy(),
            "unscaled_c": objective.copy(),
            "cone_dims": copy.deepcopy(data["dims"]),
            "cone_labels": list(labels),
            "column_scale": np.asarray(scaling["column_scale"]).copy(),
            "row_scale": np.asarray(scaling["row_scale"]).copy(),
            "scaled_A": scaling["matrix"].copy(),
            "scaled_b": np.asarray(scaling["rhs"]).copy(),
            "scaled_c": np.asarray(scaling["objective"]).copy(),
            "solver_options": copy.deepcopy(kwargs),
            "solver_verbose": verbose,
            "solver_advisory_context": solver_advisory_context_snapshot(),
            "solve_audit": copy.deepcopy(audit),
        }
        recorder.append(recorded)
    solve_data = dict(data)
    solve_data["A"] = scaling["matrix"].tocsc()
    solve_data["b"] = scaling["rhs"]
    solve_data["c"] = scaling["objective"]
    raw = CLARABEL().solve_via_data(
        solve_data,
        warm_start=False,
        verbose=verbose,
        solver_opts=kwargs,
    )
    raw_status = raw.status
    audit.update(
        {
            "stage2_raw_solver_status": str(raw_status),
            "stage2_raw_solver_status_class": (
                f"{type(raw_status).__module__}.{type(raw_status).__qualname__}"
            ),
            "stage2_raw_solver_iterations": int(raw.iterations),
            "stage2_raw_solver_primal_residual": float(raw.r_prim),
            "stage2_raw_solver_dual_residual": float(raw.r_dual),
            "stage2_raw_solver_objective_primal": float(raw.obj_val),
            "stage2_raw_solver_objective_dual": float(raw.obj_val_dual),
        }
    )
    # Persist the raw Clarabel event before CVXPY inverse unpacking can fail.
    if audit_sink is not None:
        audit_sink.clear()
        audit_sink.update(copy.deepcopy(audit))
    if recorded is not None:
        recorded["solve_audit"] = copy.deepcopy(audit)
    if raw.x is None or raw.z is None or raw.s is None:
        raise RuntimeError(f"v9 D2 returned no canonical solution: {raw.status}")

    row_scale = np.asarray(scaling["row_scale"], dtype=float)
    column_scale = np.asarray(scaling["column_scale"], dtype=float)
    scaled_x = np.asarray(raw.x, dtype=float)
    mapped_x = column_scale * scaled_x
    mapped_z = row_scale * np.asarray(raw.z, dtype=float)
    mapped_s = np.asarray(raw.s, dtype=float) / row_scale
    mapped = SimpleNamespace(
        status=raw.status,
        x=mapped_x.tolist(),
        z=mapped_z.tolist(),
        s=mapped_s.tolist(),
        obj_val=raw.obj_val,
        obj_val_dual=raw.obj_val_dual,
        r_dual=raw.r_dual,
        r_prim=raw.r_prim,
        solve_time=raw.solve_time,
        iterations=raw.iterations,
    )
    problem.unpack_results(mapped, chain, inverse_data)
    original_objective = float(objective @ mapped_x)
    scaled_objective = float(np.asarray(scaling["objective"]) @ scaled_x)
    objective_residual = abs(original_objective - scaled_objective)
    audit.update({
        "stage2_candidate_count": 1,
        "stage2_mapped_covariance_exists": True,
        "stage2_inverse_mapping_valid": bool(
            np.all(np.isfinite(mapped_x))
            and np.all(np.isfinite(mapped_z))
            and np.all(np.isfinite(mapped_s))
        ),
        "stage2_objective_mapping_original": original_objective,
        "stage2_objective_mapping_scaled": scaled_objective,
        "stage2_objective_mapping_absolute_residual": objective_residual,
        "stage2_objective_mapping_relative_residual": objective_residual
        / max(abs(original_objective), abs(scaled_objective), 1.0e-300),
    })
    if audit_sink is not None:
        audit_sink.clear()
        audit_sink.update(copy.deepcopy(audit))
    if recorded is not None:
        recorded["solve_audit"] = copy.deepcopy(audit)
    return problem.value, audit


class ScaledIdentityStage2Problem:
    """Problem proxy that keeps existing advisory instrumentation intact."""

    def __init__(
        self,
        problem: cp.Problem,
        *,
        numerical_schema: str = V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
    ) -> None:
        self.problem = problem
        self.numerical_schema = str(numerical_schema)
        self.audit: dict[str, Any] = {}

    def solve(
        self,
        *,
        solver: str | None = None,
        warm_start: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        if str(solver or "CLARABEL").strip().upper() != "CLARABEL":
            raise ValueError("v9 Stage-2 production supports Clarabel only")
        if warm_start not in {None, False}:
            raise ValueError("v9 Stage-2 production requires a cold solve")
        value, audit = solve_scaled_identity_clarabel(
            self.problem,
            numerical_schema=self.numerical_schema,
            solve_kwargs=kwargs,
            audit_sink=self.audit,
        )
        self.audit = audit
        return value

    def __getattr__(self, name: str) -> Any:
        return getattr(self.problem, name)
