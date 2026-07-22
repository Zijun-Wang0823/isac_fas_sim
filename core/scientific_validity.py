from __future__ import annotations

from typing import Any

import numpy as np

from .types import FDResult, HBFResult, ScientificValidityReport, SystemConfig
from solvers.hbf_communication_preservation import (
    canonical_hbf_algorithm_mode,
    uses_physical_power_budget_semantics,
)
from solvers.power_accounting import fd_total_power


def resolve_scientific_qos(
    config: SystemConfig,
    gamma_min: float | None,
    rate_min: Any | None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    no_qos = config.experiment_mode == "no_qos_ablation"
    gamma = config.scientific_gamma_min if gamma_min is None else float(gamma_min)
    if rate_min is None:
        rates = config.scientific_rate_min.copy()
    else:
        raw = np.asarray(rate_min, dtype=float)
        rates = np.full(config.num_users, float(raw)) if raw.ndim == 0 else raw.copy()
    if rates.shape != (config.num_users,):
        raise ValueError("rate_min must have shape [num_users]")
    if not no_qos and (gamma <= 0.0 or np.any(rates <= 0.0)):
        raise ValueError(
            "zero QoS requires experiment_mode=no_qos_ablation; scientific runs "
            "must use configured positive QoS"
        )
    if no_qos and (gamma != 0.0 or np.any(rates != 0.0)):
        raise ValueError("no_qos_ablation must use zero gamma_min and rate_min")
    source = "SystemConfig" if gamma_min is None and rate_min is None else "explicit_override"
    return gamma, rates, {
        "gamma_min_used": float(gamma),
        "rate_min_used": rates.tolist(),
        "qos_source": source,
        "no_qos_ablation": bool(no_qos),
    }


def hbf_power_constraint_is_valid(
    hbf_result: HBFResult | None, config: SystemConfig
) -> bool:
    """Use exact matching for legacy HBF and a budget inequality after repair."""

    if hbf_result is None:
        return False
    audit = hbf_result.audit or {}
    target = float(audit.get("hbf_power_target", 0.0))
    if not np.isfinite(target) or target <= config.epsilon:
        return False
    explicit = audit.get("hbf_algorithm_mode") or audit.get(
        "canonical_hbf_algorithm_mode"
    )
    persisted = audit.get("hbf_digital_repair_mode")
    objective = audit.get("hbf_objective_mode")
    if explicit is None and persisted is None:
        return False
    try:
        mode = (
            canonical_hbf_algorithm_mode(str(explicit))
            if explicit is not None
            else canonical_hbf_algorithm_mode(
                str(persisted),
                objective_mode=None if objective is None else str(objective),
            )
        )
    except ValueError:
        return False
    budget_semantics = uses_physical_power_budget_semantics(mode)
    key = "hbf_power_budget_pass" if budget_semantics else "hbf_power_match_pass"
    return bool(audit.get(key, False))


def apply_qos_to_args(args: Any, config: SystemConfig) -> dict[str, Any]:
    gamma, rates, audit = resolve_scientific_qos(
        config,
        getattr(args, "gamma_min", None),
        getattr(args, "rate_min", None),
    )
    args.gamma_min = gamma
    if np.allclose(rates, rates[0]):
        args.rate_min = float(rates[0])
    else:
        args.rate_min = rates.copy()
    args.qos_audit = audit
    return audit


def fd_result_is_usable(fd_result: FDResult, config: SystemConfig) -> bool:
    return (
        str(fd_result.status).strip().lower() in set(config.accepted_fd_statuses)
        and np.isfinite(fd_result.objective_value)
        and _finite_fd_state(fd_result)
    )


def evaluate_scientific_validity(
    *,
    config: SystemConfig,
    rollout_complete: bool,
    hard_duration_valid: bool,
    finite_geometry_channel: bool,
    finite_queue_state: bool,
    fd_result: FDResult,
    hbf_result: HBFResult | None,
    require_hbf: bool,
    backend_dataflow_pass: bool,
    reward_consistency_pass: bool,
    queue_conservation_pass: bool,
    no_current_gap_leakage: bool,
    layer1_gap_blind: bool,
) -> ScientificValidityReport:
    fd_status = str(fd_result.status).strip().lower() in set(config.accepted_fd_statuses)
    finite_fd_objective = bool(np.isfinite(fd_result.objective_value))
    finite_fd_state = _finite_fd_state(fd_result)
    try:
        fd_power = fd_total_power(fd_result, config)
        fd_power_pass = bool(
            np.isfinite(fd_power)
            and fd_power >= -config.epsilon
            and fd_power <= config.p_max + max(config.epsilon, 1.0e-7 * config.p_max)
        )
    except (ValueError, TypeError):
        fd_power_pass = False
    hbf_status = not require_hbf or (
        hbf_result is not None
        and str(hbf_result.status).strip().lower() == "ok"
    )
    finite_hbf = not require_hbf or (
        hbf_result is not None
        and all(
            np.all(np.isfinite(value.real))
            and np.all(np.isfinite(value.imag))
            for value in (
                hbf_result.F_RF,
                hbf_result.F_RF_by_rb,
                hbf_result.F_BB,
                hbf_result.W_hbf,
            )
        )
        and np.isfinite(hbf_result.approximation_error)
        and np.isfinite(
            float((hbf_result.audit or {}).get("hbf_factorization_residual", np.nan))
        )
    )
    hardware_pass = not require_hbf or bool(
        hbf_result is not None
        and (hbf_result.audit or {}).get("hbf_hardware_feasibility_pass", False)
    )
    hbf_power_pass = not require_hbf or hbf_power_constraint_is_valid(
        hbf_result, config
    )
    checks = {
        "rollout_complete": bool(rollout_complete),
        "hard_duration_valid": bool(hard_duration_valid),
        "finite_geometry_channel": bool(finite_geometry_channel),
        "finite_queue_state": bool(finite_queue_state),
        "fd_status": fd_status,
        "finite_fd_objective": finite_fd_objective,
        "finite_fd_state": finite_fd_state,
        "fd_power_constraint": fd_power_pass,
        "hbf_status": hbf_status,
        "finite_hbf_state": finite_hbf,
        "hbf_hardware_feasibility": hardware_pass,
        "hbf_power_match": hbf_power_pass,
        "backend_dataflow": bool(backend_dataflow_pass),
        "reward_consistency": bool(reward_consistency_pass),
        "queue_conservation": bool(queue_conservation_pass),
        "no_current_gap_leakage": bool(no_current_gap_leakage),
        "layer1_gap_blind": bool(layer1_gap_blind),
    }
    reasons = tuple(name for name, passed in checks.items() if not passed)
    return ScientificValidityReport(
        rollout_complete=checks["rollout_complete"],
        hard_duration_valid=checks["hard_duration_valid"],
        finite_geometry_channel=checks["finite_geometry_channel"],
        finite_queue_state=checks["finite_queue_state"],
        fd_status_accepted=checks["fd_status"],
        finite_fd_objective=checks["finite_fd_objective"],
        finite_fd_state=checks["finite_fd_state"],
        fd_power_constraint_pass=checks["fd_power_constraint"],
        hbf_status_accepted=checks["hbf_status"],
        finite_hbf_state=checks["finite_hbf_state"],
        hbf_hardware_feasibility_pass=checks["hbf_hardware_feasibility"],
        hbf_power_match_pass=checks["hbf_power_match"],
        backend_dataflow_pass=checks["backend_dataflow"],
        reward_consistency_pass=checks["reward_consistency"],
        queue_conservation_pass=checks["queue_conservation"],
        no_current_gap_leakage=checks["no_current_gap_leakage"],
        layer1_gap_blind=checks["layer1_gap_blind"],
        scientifically_valid=not reasons,
        reasons=reasons,
        hbf_status_source="hbf_result.status",
    )


def _finite_fd_state(fd_result: FDResult) -> bool:
    arrays = [fd_result.xi]
    if fd_result.C is not None:
        arrays.append(fd_result.C)
    if fd_result.S is not None:
        arrays.append(fd_result.S)
    if fd_result.C_tilde is not None:
        arrays.extend(value for rb in fd_result.C_tilde for value in rb)
    if fd_result.S_tilde is not None:
        arrays.extend(fd_result.S_tilde)
    if len(arrays) <= 1:
        return False
    return all(
        np.all(np.isfinite(np.asarray(value).real))
        and np.all(np.isfinite(np.asarray(value).imag))
        for value in arrays
    )
