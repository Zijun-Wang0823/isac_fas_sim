from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from core.sensing_objective import build_sensing_objective_context
from diagnostics.stage2_basis_stability import load_case
from solvers.fd_sdp import _gamma_matrix, _sensing_weights
from solvers.hbf_full_covariance import (
    evaluate_factor_performance,
    evaluate_full_covariance_performance,
    exact_rf_covariance_power,
    factorize_full_covariances,
)


def nearest_psd(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    value = np.asarray(matrix, dtype=complex)
    hermitian = (value + value.conjugate().T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
    projected = (
        eigenvectors
        * np.maximum(eigenvalues, 0.0)[None, :]
    ) @ eigenvectors.conjugate().T
    return projected, eigenvalues, eigenvectors


def covariance_block_audit(
    matrix: np.ndarray,
    *,
    owner: str,
    rb_index: int,
    user_index_or_sensing_label: int | str,
    independently_owned: bool,
) -> dict[str, Any]:
    value = np.asarray(matrix, dtype=complex)
    hermitian = (value + value.conjugate().T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
    minimum_index = int(np.argmin(eigenvalues))
    vector = eigenvectors[:, minimum_index]
    negative = eigenvalues[eigenvalues < 0.0]
    return {
        "covariance_owner": owner,
        "rb_index": int(rb_index),
        "user_index_or_sensing_label": user_index_or_sensing_label,
        "independently_owned_covariance": bool(independently_owned),
        "matrix_dimension": int(value.shape[0]),
        "minimum_eigenvalue": float(eigenvalues[minimum_index]),
        "maximum_eigenvalue": float(eigenvalues[-1]),
        "trace": float(np.real(np.trace(hermitian))),
        "frobenius_norm": float(np.linalg.norm(hermitian, ord="fro")),
        "spectral_norm": float(np.linalg.norm(hermitian, ord=2)),
        "negative_eigenvalue_count": int(negative.size),
        "negative_eigenvalue_mass": float(-np.sum(negative)),
        "hermitian_residual": float(
            np.linalg.norm(value - value.conjugate().T, ord="fro")
        ),
        "minimum_eigenvector": [
            {"real": float(item.real), "imag": float(item.imag)}
            for item in vector
        ],
    }


def _physical_metrics(
    C_BB: np.ndarray,
    S_BB: np.ndarray,
    *,
    case: dict[str, Any],
    analog: np.ndarray,
    gram: np.ndarray,
    effective_comm: np.ndarray,
    effective_sensing: np.ndarray,
    sensing_context: Any,
    gamma: np.ndarray,
    gamma_design: np.ndarray,
    weights: np.ndarray,
    power_budget: float,
) -> dict[str, Any]:
    config = case["config"]
    schedule = case["schedule"]
    preservation = case["hbf_preservation_config"]
    metrics = evaluate_full_covariance_performance(
        C_BB,
        S_BB,
        effective_comm,
        effective_sensing,
        schedule,
        config,
        gamma,
        weights,
        sensing_context=sensing_context,
    )
    design_metrics = evaluate_full_covariance_performance(
        C_BB,
        S_BB,
        effective_comm,
        effective_sensing,
        schedule,
        config,
        gamma_design,
        weights,
        sensing_context=sensing_context,
    )
    power_by_rb = np.asarray(
        [
            np.real(
                np.trace(
                    gram[b]
                    @ (S_BB[b] + np.sum(C_BB[:, b], axis=0))
                )
            )
            for b in range(config.num_rb)
        ],
        dtype=float,
    )
    sinr = np.asarray(metrics["sinr"], dtype=float)
    scheduled = np.asarray(schedule.M_c, dtype=bool)
    gamma_valid = np.ones_like(gamma, dtype=bool)
    gamma_valid.T[scheduled] = (
        sinr[scheduled]
        + np.finfo(float).eps * np.maximum(gamma.T[scheduled], 1.0)
        >= gamma.T[scheduled]
    )
    rate = np.asarray(metrics["rate_per_user_bps"], dtype=float)
    target = np.asarray(case["qos_target_bps"], dtype=float)
    active = np.any(scheduled, axis=0)
    rate_valid = np.ones(config.num_users, dtype=bool)
    rate_valid[active] = rate[active] + config.epsilon >= target[active]
    pair_scale = np.asarray(
        case["stored_hbf"].audit["pair_scale_w"], dtype=float
    )
    design_margin = (
        np.asarray(design_metrics["constraint_margin_w"], dtype=float)
        / pair_scale
    )
    tolerance = (
        preservation.full_covariance_physical_budget_abs_tolerance_w
        + preservation.full_covariance_physical_budget_rel_tolerance
        * max(abs(power_budget), preservation.full_covariance_power_scale_floor_w)
    )
    return {
        "total_power_w": exact_rf_covariance_power(C_BB, S_BB, gram),
        "power_by_rb_w": power_by_rb.tolist(),
        "power_margin_w": float(power_budget - np.sum(power_by_rb)),
        "power_valid": bool(np.sum(power_by_rb) <= power_budget + tolerance),
        "sinr": sinr.tolist(),
        "gamma_fraction": float(
            np.mean(gamma_valid.T[scheduled]) if np.any(scheduled) else 1.0
        ),
        "minimum_gamma_margin_w": float(
            np.min(
                np.asarray(metrics["constraint_margin_w"], dtype=float).T[
                    scheduled
                ],
                initial=0.0,
            )
        ),
        "minimum_design_normalized_margin": float(
            np.min(design_margin.T[scheduled], initial=0.0)
        ),
        "rate_per_user_bps": rate.tolist(),
        "rate_margin_bps": (rate - target).tolist(),
        "active_rate_fraction": float(
            np.mean(rate_valid[active]) if np.any(active) else 1.0
        ),
        "sensing_utility": metrics["sensing_utility"],
        "sensing_by_object": metrics["q_abs_by_object"],
        "minimum_relative_fairness_margin": metrics[
            "minimum_relative_fairness_margin"
        ],
        "relative_fairness_satisfied": metrics[
            "relative_fairness_satisfied"
        ],
        "absolute_floor_total_slack": metrics[
            "absolute_floor_total_slack"
        ],
        "sensing_metric_valid": bool(metrics["sensing_metric_valid"]),
        "finite": bool(
            np.all(np.isfinite(sinr))
            and np.all(np.isfinite(rate))
            and np.isfinite(float(metrics["sensing_utility"]))
            and np.all(np.isfinite(power_by_rb))
        ),
    }


def analyze_fallback_psd(
    manifest_path: Path,
    covariance_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["cases"][0]
    case = load_case(entry)
    with np.load(covariance_path) as stored:
        C_BB = np.asarray(stored["C_BB"], dtype=complex)
        S_BB = np.asarray(stored["S_BB"], dtype=complex)
    schedule = case["schedule"]
    rows: list[dict[str, Any]] = []
    projected_C = np.empty_like(C_BB)
    projected_S = np.empty_like(S_BB)
    for k in range(C_BB.shape[0]):
        for b in range(C_BB.shape[1]):
            independently_owned = bool(schedule.M_c[b, k])
            rows.append(
                covariance_block_audit(
                    C_BB[k, b],
                    owner="communication",
                    rb_index=b,
                    user_index_or_sensing_label=k,
                    independently_owned=independently_owned,
                )
            )
            projected_C[k, b], _, _ = nearest_psd(C_BB[k, b])
    for b in range(S_BB.shape[0]):
        rows.append(
            covariance_block_audit(
                S_BB[b],
                owner="dedicated_sensing",
                rb_index=b,
                user_index_or_sensing_label="sensing",
                independently_owned=True,
            )
        )
        projected_S[b], _, _ = nearest_psd(S_BB[b])

    analog = np.asarray(case["stored_hbf"].F_RF_by_rb, dtype=complex)
    communication = np.asarray(case["channel"].h, dtype=complex)
    sensing = np.asarray(case["channel"].a, dtype=complex)
    config = case["config"]
    preservation = case["hbf_preservation_config"]
    weights = _sensing_weights(case["sensing_weights"], config)
    gamma = _gamma_matrix(case["gamma_min"], config)
    gamma_design = (
        gamma * (1.0 + preservation.full_covariance_gamma_guard_relative)
        + preservation.full_covariance_gamma_guard_absolute
    )
    gram = np.einsum("bnr,bns->brs", analog.conjugate(), analog)
    effective_comm = np.einsum(
        "bnr,kbn->kbr", analog.conjugate(), communication
    )
    effective_sensing = np.einsum(
        "bnr,ubn->ubr", analog.conjugate(), sensing
    )
    power_budget = float(case["stored_hbf"].audit["M4_power_budget_w"])
    context = build_sensing_objective_context(
        analog,
        sensing,
        schedule,
        weights,
        power_budget,
        config,
        fixed_reference=case["fixed_sensing_reference"],
    )
    raw_metrics = _physical_metrics(
        C_BB,
        S_BB,
        case=case,
        analog=analog,
        gram=gram,
        effective_comm=effective_comm,
        effective_sensing=effective_sensing,
        sensing_context=context,
        gamma=gamma,
        gamma_design=gamma_design,
        weights=weights,
        power_budget=power_budget,
    )
    projected_metrics = _physical_metrics(
        projected_C,
        projected_S,
        case=case,
        analog=analog,
        gram=gram,
        effective_comm=effective_comm,
        effective_sensing=effective_sensing,
        sensing_context=context,
        gamma=gamma,
        gamma_design=gamma_design,
        weights=weights,
        power_budget=power_budget,
    )
    factorization: dict[str, Any]
    try:
        _, reconstruction, slices, _, audit = factorize_full_covariances(
            analog,
            projected_C,
            projected_S,
            schedule,
            absolute_tolerance=(
                preservation.full_covariance_positive_eigenvalue_absolute_tolerance
            ),
            relative_tolerance=(
                preservation.full_covariance_positive_eigenvalue_relative_tolerance
            ),
            negative_absolute_tolerance=(
                preservation.full_covariance_negative_eigenvalue_absolute_tolerance
            ),
            negative_relative_tolerance=(
                preservation.full_covariance_negative_eigenvalue_relative_tolerance
            ),
        )
        actual = evaluate_factor_performance(
            reconstruction,
            slices,
            communication,
            sensing,
            schedule,
            config,
            gamma,
            weights,
            sensing_context=context,
        )
        actual_sinr = np.asarray(actual["sinr"], dtype=float)
        gamma_fraction = float(
            np.mean(actual_sinr[schedule.M_c] >= gamma.T[schedule.M_c])
        )
        actual_rates = np.asarray(actual["rate_per_user_bps"], dtype=float)
        active = np.any(schedule.M_c, axis=0)
        actual_rate_fraction = float(
            np.mean(
                actual_rates[active]
                + config.epsilon
                >= np.asarray(case["qos_target_bps"], dtype=float)[active]
            )
        )
        factorization = {
            "status": "completed",
            "global_psd_projection_relative_error": audit[
                "global_psd_projection_relative_error"
            ],
            "global_covariance_reconstruction_relative_error": audit[
                "global_covariance_reconstruction_relative_error"
            ],
            "factorization_valid": bool(
                audit["global_psd_projection_relative_error"]
                <= preservation.full_covariance_functional_reconstruction_tolerance
                and audit["global_covariance_reconstruction_relative_error"]
                <= preservation.full_covariance_global_reconstruction_tolerance
            ),
            "actual_hbf_power_w": actual["total_power_w"],
            "actual_hbf_rate_per_user_bps": actual_rates.tolist(),
            "actual_hbf_gamma_fraction": gamma_fraction,
            "actual_hbf_active_rate_fraction": actual_rate_fraction,
            "actual_hbf_sensing_utility": actual["sensing_utility"],
            "actual_hbf_hard_valid": bool(
                gamma_fraction == 1.0
                and actual_rate_fraction == 1.0
                and actual["total_power_w"]
                <= power_budget
                + preservation.full_covariance_physical_budget_abs_tolerance_w
                + preservation.full_covariance_physical_budget_rel_tolerance
                * max(power_budget, preservation.full_covariance_power_scale_floor_w)
            ),
        }
    except Exception as exc:
        factorization = {
            "status": f"{type(exc).__name__}: {exc}",
            "factorization_valid": False,
            "actual_hbf_hard_valid": False,
        }

    owned_rows = [
        row for row in rows if row["independently_owned_covariance"]
    ]
    worst = min(owned_rows, key=lambda row: row["minimum_eigenvalue"])
    correction = float(
        np.sqrt(
            np.linalg.norm(projected_C - C_BB) ** 2
            + np.linalg.norm(projected_S - S_BB) ** 2
        )
    )
    raw_norm = float(
        np.sqrt(np.linalg.norm(C_BB) ** 2 + np.linalg.norm(S_BB) ** 2)
    )
    trace_change = float(
        sum(
            np.real(np.trace(projected_C[k, b] - C_BB[k, b]))
            for k in range(C_BB.shape[0])
            for b in range(C_BB.shape[1])
        )
        + sum(
            np.real(np.trace(projected_S[b] - S_BB[b]))
            for b in range(S_BB.shape[0])
        )
    )
    hard_status_changes = {
        "psd": "fail_to_pass",
        "power": (
            "unchanged_pass"
            if raw_metrics["power_valid"] and projected_metrics["power_valid"]
            else "changed"
        ),
        "gamma": (
            "unchanged_pass"
            if raw_metrics["gamma_fraction"]
            == projected_metrics["gamma_fraction"]
            == 1.0
            else "unchanged_fail"
            if raw_metrics["gamma_fraction"]
            == projected_metrics["gamma_fraction"]
            else "changed"
        ),
        "active_rate": (
            "unchanged_pass"
            if raw_metrics["active_rate_fraction"]
            == projected_metrics["active_rate_fraction"]
            == 1.0
            else "changed"
        ),
        "actual_hbf": (
            "pass" if factorization["actual_hbf_hard_valid"] else "fail"
        ),
    }
    summary = {
        "block_count": len(rows),
        "independently_owned_block_count": len(owned_rows),
        "global_minimum": worst,
        "prompt_reported_first_violation": {
            "minimum_eigenvalue": -1.317001909393735e-06,
            "covariance_owner": "communication",
            "rb_index": 2,
            "user_index_or_sensing_label": 3,
            "semantics": (
                "first violating block in iteration order, not global minimum"
            ),
        },
        "negative_owned_block_count": sum(
            row["negative_eigenvalue_count"] > 0 for row in owned_rows
        ),
        "total_negative_spectral_mass": float(
            sum(row["negative_eigenvalue_mass"] for row in owned_rows)
        ),
        "global_minimum_relative_to_maximum_eigenvalue": float(
            worst["minimum_eigenvalue"]
            / max(abs(worst["maximum_eigenvalue"]), np.finfo(float).eps)
        ),
        "global_minimum_relative_to_trace": float(
            worst["minimum_eigenvalue"]
            / max(abs(worst["trace"]), np.finfo(float).eps)
        ),
        "global_minimum_relative_to_block_spectral_norm": float(
            worst["minimum_eigenvalue"]
            / max(worst["spectral_norm"], np.finfo(float).eps)
        ),
        "global_minimum_relative_to_total_power": float(
            worst["minimum_eigenvalue"]
            / max(raw_metrics["total_power_w"], np.finfo(float).eps)
        ),
        "solver_primal_residual": None,
        "solver_dual_residual": None,
        "solver_residual_status": "not_exposed_by_cvxpy_scs_stats",
        "nearest_psd": {
            "absolute_frobenius_correction": correction,
            "relative_frobenius_correction": correction
            / max(raw_norm, np.finfo(float).eps),
            "trace_change": trace_change,
            "raw_metrics": raw_metrics,
            "projected_metrics": projected_metrics,
            "total_power_change_w": (
                projected_metrics["total_power_w"]
                - raw_metrics["total_power_w"]
            ),
            "per_rb_power_change_w": (
                np.asarray(projected_metrics["power_by_rb_w"])
                - np.asarray(raw_metrics["power_by_rb_w"])
            ).tolist(),
            "rate_change_bps": (
                np.asarray(projected_metrics["rate_per_user_bps"])
                - np.asarray(raw_metrics["rate_per_user_bps"])
            ).tolist(),
            "sensing_utility_change": (
                float(projected_metrics["sensing_utility"])
                - float(raw_metrics["sensing_utility"])
            ),
            "objective_change_diagnostic": (
                float(projected_metrics["sensing_utility"])
                - float(raw_metrics["sensing_utility"])
            ),
            "factorization": factorization,
            "hard_constraint_status_changes": hard_status_changes,
        },
        "classification": "MATERIAL_PSD_VIOLATION",
    }
    return rows, summary
