from __future__ import annotations

from typing import Any

import numpy as np

from core.types import HBFResult


ORACLE_SELECTOR = "oracle_candidate_selector"
METRIC_SELECTOR = "metric_based_candidate_selector"


def communication_feasibility_screen(
    hbf_m3: HBFResult,
    subspace_metrics: dict[str, Any],
    *,
    maximum_gram_condition_number: float = 1.0e12,
    catastrophic_comm_projection_threshold: float = 0.05,
) -> dict[str, Any]:
    audit = hbf_m3.audit or {}
    analog = np.asarray(hbf_m3.F_RF_by_rb)
    projector_audits = subspace_metrics.get("projector_audits", [])
    conditions = np.asarray(
        [row.get("gram_condition_number_retained", np.inf) for row in projector_audits],
        dtype=float,
    )
    maximum_condition = float(np.max(conditions, initial=0.0))
    rho_comm_minimum = float(
        subspace_metrics["aggregate"]["rho_comm"]["minimum"]
    )
    rho_comm_screen_value = float(
        subspace_metrics["aggregate"]["rho_comm"]["mean"]
    )
    post_repair_performance = audit.get("post_repair_hbf_performance", {})
    gamma_fraction = float(
        audit.get(
            "scheduled_gamma_constraint_satisfaction_fraction",
            post_repair_performance.get("gamma_satisfaction_fraction", 0.0),
        )
    )
    checks = {
        "hardware_valid": bool(
            audit.get("hbf_hardware_feasibility_pass", False)
        ),
        "finite_F_RF_by_rb": bool(np.all(np.isfinite(analog))),
        "gram_condition_number_valid": bool(
            np.all(np.isfinite(conditions))
            and maximum_condition <= maximum_gram_condition_number
        ),
        "m3_certificate_feasible": bool(
            hbf_m3.status == "ok"
            and audit.get("repair_status") == "ok"
            and gamma_fraction >= 1.0
        ),
        "m3_physical_power_valid": bool(
            audit.get("hbf_power_budget_pass", False)
            and audit.get("power_accounting_finite", True)
        ),
        "communication_projection_noncatastrophic": bool(
            rho_comm_screen_value >= catastrophic_comm_projection_threshold
        ),
    }
    reason_by_check = {
        "hardware_valid": "hardware_invalid",
        "finite_F_RF_by_rb": "nonfinite_F_RF_by_rb",
        "gram_condition_number_valid": "gram_condition_number_exceeds_limit",
        "m3_certificate_feasible": "m3_certificate_infeasible",
        "m3_physical_power_valid": "m3_physical_power_invalid",
        "communication_projection_noncatastrophic": (
            "catastrophic_communication_projection_loss"
        ),
    }
    rejection_reasons = [
        reason_by_check[key] for key, passed in checks.items() if not passed
    ]
    return {
        "accepted": not rejection_reasons,
        "rejection_reasons": rejection_reasons,
        "checks": checks,
        "maximum_gram_condition_number": maximum_condition,
        "maximum_allowed_gram_condition_number": float(
            maximum_gram_condition_number
        ),
        "minimum_rho_comm": rho_comm_minimum,
        "communication_projection_screen_statistic": "mean_rho_comm",
        "communication_projection_screen_value": rho_comm_screen_value,
        "m3_gamma_satisfaction_fraction": gamma_fraction,
        "catastrophic_comm_projection_threshold": float(
            catastrophic_comm_projection_threshold
        ),
    }


def select_oracle_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        candidate
        for candidate in candidates
        if candidate.get("screen", {}).get("accepted", False)
        and candidate.get("m4", {}).get("all_final_gates_pass", False)
    ]
    if not eligible:
        return {
            "selector": ORACLE_SELECTOR,
            "deployable": False,
            "selected_candidate_id": None,
            "status": "no_eligible_candidate",
        }
    selected = max(
        eligible,
        key=lambda candidate: (
            float(candidate["m4"]["sensing_utility"]),
            -float(candidate["m4"].get("runtime_seconds", np.inf)),
            str(candidate["candidate_id"]),
        ),
    )
    return {
        "selector": ORACLE_SELECTOR,
        "deployable": False,
        "selected_candidate_id": str(selected["candidate_id"]),
        "selected_m4_sensing_utility": float(
            selected["m4"]["sensing_utility"]
        ),
        "status": "selected",
    }


def select_metric_based_candidate(
    pre_m4_candidates: list[dict[str, Any]],
    *,
    score_weights: tuple[float, ...] = (0.15, 0.25, 0.15, 0.15, 0.10, 0.20),
    frozen_candidate_id: str | None = None,
) -> dict[str, Any]:
    eligible = [
        candidate
        for candidate in pre_m4_candidates
        if candidate.get("screen", {}).get("accepted", False)
    ]
    if not eligible:
        return {
            "selector": METRIC_SELECTOR,
            "deployable": True,
            "uses_actual_m4_sensing": False,
            "selected_candidate_id": None,
            "status": "no_eligible_candidate",
        }
    features = np.asarray(
        [_metric_feature_vector(candidate["pre_m4_metrics"]) for candidate in eligible],
        dtype=float,
    )
    normalized = np.zeros_like(features)
    for column in range(features.shape[1]):
        values = features[:, column]
        low = float(np.min(values))
        high = float(np.max(values))
        if high > low:
            normalized[:, column] = (values - low) / (high - low)
        else:
            normalized[:, column] = 1.0
    weights = np.asarray(score_weights, dtype=float)
    if weights.shape != (features.shape[1],) or np.any(weights < 0.0):
        raise ValueError("metric selector score_weights are invalid")
    weights = weights / np.sum(weights)
    scores = normalized @ weights
    eligible_by_id = {
        str(candidate["candidate_id"]): index
        for index, candidate in enumerate(eligible)
    }
    frozen_available = (
        frozen_candidate_id is not None
        and str(frozen_candidate_id) in eligible_by_id
    )
    if frozen_available:
        selected_index = eligible_by_id[str(frozen_candidate_id)]
        policy = "frozen_configuration_with_pre_m4_feasibility"
    else:
        selected_index = min(
            range(len(eligible)),
            key=lambda index: (
                -float(scores[index]),
                str(eligible[index]["candidate_id"]),
            ),
        )
        policy = "weighted_pre_m4_metric_score"
    selected = eligible[selected_index]
    return {
        "selector": METRIC_SELECTOR,
        "deployable": True,
        "uses_actual_m4_sensing": False,
        "selection_policy": policy,
        "frozen_candidate_id": (
            None if frozen_candidate_id is None else str(frozen_candidate_id)
        ),
        "frozen_candidate_pre_m4_feasible": bool(frozen_available),
        "selected_candidate_id": str(selected["candidate_id"]),
        "selected_score": float(scores[selected_index]),
        "candidate_scores": {
            str(candidate["candidate_id"]): float(score)
            for candidate, score in zip(eligible, scores)
        },
        "status": "selected",
    }


def selector_regret(
    oracle_result: dict[str, Any],
    metric_result: dict[str, Any],
    evaluated_candidates: list[dict[str, Any]],
) -> float | None:
    oracle_id = oracle_result.get("selected_candidate_id")
    metric_id = metric_result.get("selected_candidate_id")
    if oracle_id is None or metric_id is None:
        return None
    sensing_by_id = {
        str(candidate["candidate_id"]): float(candidate["m4"]["sensing_utility"])
        for candidate in evaluated_candidates
    }
    return float(sensing_by_id[oracle_id] - sensing_by_id[metric_id])


def _metric_feature_vector(metrics: dict[str, Any]) -> np.ndarray:
    objective = float(metrics["normalized_analog_objective"])
    return np.asarray(
        [
            -objective,
            float(metrics["rho_sense_p10"]),
            float(metrics["rho_comm_p10"]),
            float(metrics["eta_sense_cov_p10"]),
            float(metrics["eta_comm_cov_p10"]),
            float(metrics["rho_lambda_sense_p10"]),
        ],
        dtype=float,
    )
