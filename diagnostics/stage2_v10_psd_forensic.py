from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


V10_CANDIDATE_SCHEMA = "mode_specific_v10_scaled_identity_psd_sanitized"
V10_BASIS = "identity_zero_slack_static_block_equilibrated"


def candidate_contract() -> dict[str, Any]:
    """Return the fixed candidate contract without claiming installation."""
    payload: dict[str, Any] = {
        "schema_version": V10_CANDIDATE_SCHEMA,
        "basis_name": V10_BASIS,
        "status": "CANDIDATE_NOT_INSTALLED",
        "placement": "after_inverse_mapping_before_factorization",
        "mapping": [
            "hermitian_symmetrization",
            "uniform_block_eligibility_test",
            "zero_clip_eligible_negative_eigenvalues",
        ],
        "constants": {
            "eps64": float(np.finfo(np.float64).eps),
            "tau_machine_multiplier": 1000.0,
            "tau_solver_multiplier": 10.0,
            "tau_abs": 1.0e-12,
            "tau_cap_relative": 1.0e-7,
            "tau_cap_absolute": 1.0e-12,
            "normalized_negative_eigenvalue_limit": 1.0e-7,
            "normalized_negative_mass_limit": 2.0e-7,
            "hermitian_residual_multiplier": 1.0e-12,
        },
        "formulas": {
            "W_H": "(W + W^H) / 2",
            "scale_W": "max(spectral_norm(W_H), abs(trace(W_H))/n, 1e-12)",
            "residual_quality": (
                "max(abs(primal_residual), abs(dual_residual), "
                "abs_gap/max(1.0, abs(mapped_objective)))"
            ),
            "tau_machine": "1000*n*eps64*scale_W",
            "tau_solver": "10*residual_quality*scale_W",
            "tau_uncapped": "max(1e-12, tau_machine, tau_solver)",
            "tau_cap": "1e-7*scale_W + 1e-12",
            "eligible_cleaning": "V diag(max(lambda_i, 0)) V^H",
            "already_psd": "W_clean = W_H",
        },
        "eligibility_conditions": [
            "tau_uncapped <= tau_cap",
            "lambda_min >= -tau_uncapped",
            "normalized_negative_eigenvalue <= 1e-7",
            "normalized_negative_mass <= 2e-7",
            "hermitian_residual <= 1e-12*max(1.0, frobenius_norm(W_H))",
        ],
        "impact_gates": {
            "aggregate_relative_frobenius_correction": 1.0e-7,
            "absolute_total_power_change_w": 1.0e-8,
            "absolute_sensing_utility_change": 1.0e-6,
            "maximum_per_user_relative_rate_change": 1.0e-5,
            "maximum_per_user_absolute_rate_change_bps": 1.0e3,
        },
        "solver_behavior": {
            "retry": False,
            "fallback": False,
            "scs_production": False,
            "result_selection": False,
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["candidate_contract_hash"] = hashlib.sha256(encoded).hexdigest()
    return payload


def residual_metrics(solve_audit: dict[str, Any]) -> dict[str, float]:
    primal = float(solve_audit["stage2_raw_solver_primal_residual"])
    dual = float(solve_audit["stage2_raw_solver_dual_residual"])
    objective_primal = float(solve_audit["stage2_raw_solver_objective_primal"])
    objective_dual = float(solve_audit["stage2_raw_solver_objective_dual"])
    mapped_objective = float(solve_audit["stage2_objective_mapping_original"])
    absolute_gap = abs(objective_primal - objective_dual)
    normalized_gap = absolute_gap / max(1.0, abs(mapped_objective))
    quality = max(abs(primal), abs(dual), normalized_gap)
    return {
        "primal_residual": primal,
        "dual_residual": dual,
        "objective_primal": objective_primal,
        "objective_dual": objective_dual,
        "mapped_objective": mapped_objective,
        "absolute_gap": absolute_gap,
        "normalized_gap": normalized_gap,
        "residual_quality": quality,
    }


def analyze_owned_block(
    matrix: np.ndarray,
    *,
    covariance_owner: str,
    rb_index: int,
    owner_label: Any,
    solve_audit: dict[str, Any],
) -> dict[str, Any]:
    raw = np.asarray(matrix, dtype=np.complex128)
    n = int(raw.shape[0])
    if raw.shape != (n, n):
        raise ValueError(f"covariance must be square, got {raw.shape}")

    hermitian = (raw + raw.conj().T) / 2.0
    raw_hermitian_residual = float(np.linalg.norm(raw - raw.conj().T, ord="fro"))
    eigenvalues = np.linalg.eigvalsh(hermitian)
    minimum = float(eigenvalues[0])
    maximum = float(eigenvalues[-1])
    spectral_norm = float(np.linalg.norm(hermitian, ord=2))
    frobenius_norm = float(np.linalg.norm(hermitian, ord="fro"))
    trace = float(np.trace(hermitian).real)
    negative = eigenvalues[eigenvalues < 0.0]
    negative_mass = float(-negative.sum())
    scale_w = max(spectral_norm, abs(trace) / n, 1.0e-12)
    residual = residual_metrics(solve_audit)
    eps64 = float(np.finfo(np.float64).eps)
    tau_machine = 1000.0 * n * eps64 * scale_w
    tau_solver = 10.0 * residual["residual_quality"] * scale_w
    tau_uncapped = max(1.0e-12, tau_machine, tau_solver)
    tau_cap = 1.0e-7 * scale_w + 1.0e-12
    normalized_negative_eigenvalue = max(0.0, -minimum) / scale_w
    normalized_negative_mass = negative_mass / scale_w
    hermitian_limit = 1.0e-12 * max(1.0, frobenius_norm)
    checks = {
        "tau_within_cap": tau_uncapped <= tau_cap,
        "minimum_eigenvalue_within_tau": minimum >= -tau_uncapped,
        "normalized_negative_eigenvalue_within_limit": (
            normalized_negative_eigenvalue <= 1.0e-7
        ),
        "normalized_negative_mass_within_limit": normalized_negative_mass <= 2.0e-7,
        "hermitian_residual_within_limit": raw_hermitian_residual <= hermitian_limit,
    }
    positive = eigenvalues[eigenvalues > max(eps64 * max(1.0, spectral_norm) * n, 0.0)]
    condition_estimate = (
        float(positive[-1] / positive[0]) if positive.size and maximum > 0.0 else None
    )
    eligible = all(checks.values())
    return {
        "covariance_owner": covariance_owner,
        "rb_index": int(rb_index),
        "user_index_or_sensing_label": owner_label,
        "matrix_dimension": n,
        "raw_hermitian_residual": raw_hermitian_residual,
        "symmetrization_applied_for_analysis": True,
        "minimum_eigenvalue": minimum,
        "maximum_eigenvalue": maximum,
        "trace": trace,
        "spectral_norm": spectral_norm,
        "frobenius_norm": frobenius_norm,
        "negative_eigenvalue_count": int(negative.size),
        "negative_spectral_mass": negative_mass,
        "positive_subspace_condition_estimate": condition_estimate,
        **residual,
        "scale_W": scale_w,
        "normalized_negative_eigenvalue": normalized_negative_eigenvalue,
        "normalized_negative_mass": normalized_negative_mass,
        "tau_machine": tau_machine,
        "tau_solver": tau_solver,
        "tau_abs": 1.0e-12,
        "tau_uncapped": tau_uncapped,
        "tau_cap": tau_cap,
        "hermitian_residual_limit": hermitian_limit,
        **checks,
        "sanitation_eligible": eligible,
        "failed_eligibility_conditions": [
            key for key, passed in checks.items() if not passed
        ],
        "sanitation_decision": (
            "NOT_APPLIED_CASE_GATE_FAILED"
            if eligible
            else "REJECTED_BY_FIXED_CONTRACT"
        ),
        "sanitized_covariance_status": "NOT_CREATED",
        "sanitation_correction_status": "NOT_APPLICABLE_INELIGIBLE_CASE",
    }


def covariance_for_diagnostic(
    communication: np.ndarray,
    sensing: np.ndarray,
    diagnostic: dict[str, Any],
) -> np.ndarray:
    owner = diagnostic["covariance_owner"]
    rb = int(diagnostic["rb_index"])
    if owner == "communication":
        user = int(diagnostic["user_index_or_sensing_label"])
        return np.asarray(communication[user, rb])
    if owner == "dedicated_sensing":
        return np.asarray(sensing[rb])
    raise ValueError(f"not an independently owned covariance: {owner}")
