from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FeasibilityAwareQoSConfig:
    enabled: bool = True
    absolute_target_bps: float = 10.0e6
    relative_fraction: float = 0.80
    reference_floor_bps: float = 1.0e5
    epsilon_bps: float = 1.0
    hbf_calibration_beta: float = 0.20
    hbf_ratio_min: float = 1.0e-4
    hbf_ratio_max: float = 2.0
    calibration_mode: str = "online_only"
    safe_reference_cold_start_mode: str = "absolute_target_until_calibrated"
    safe_quantile: float = 0.10
    safe_min_samples: int = 4
    safe_factor_prior: float = 1.0
    safe_factor_min: float = 1.0e-4
    safe_factor_max: float = 1.0
    safe_residual_window: int = 64
    queue_weight: float = 0.45
    qos_relief_weight: float = 0.30
    rate_weight: float = 0.10
    previous_violation_weight: float = 0.10
    service_age_weight: float = 0.05

    def __post_init__(self) -> None:
        positive = (
            "absolute_target_bps",
            "relative_fraction",
            "reference_floor_bps",
            "epsilon_bps",
            "hbf_ratio_min",
            "hbf_ratio_max",
        )
        for name in positive:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        beta = float(self.hbf_calibration_beta)
        if not np.isfinite(beta) or beta <= 0.0 or beta > 1.0:
            raise ValueError("hbf_calibration_beta must lie in (0, 1]")
        if self.hbf_ratio_max < self.hbf_ratio_min:
            raise ValueError("hbf_ratio_max must be at least hbf_ratio_min")
        if self.calibration_mode not in {"online_only", "audit_calibrated_prior"}:
            raise ValueError(
                "calibration_mode must be online_only or audit_calibrated_prior"
            )
        cold_start_modes = {
            "absolute_target_until_calibrated",
            "audit_prior_until_online_calibrated",
        }
        if self.safe_reference_cold_start_mode not in cold_start_modes:
            raise ValueError(
                "safe_reference_cold_start_mode must be "
                "absolute_target_until_calibrated or "
                "audit_prior_until_online_calibrated"
            )
        if (
            self.safe_reference_cold_start_mode
            == "audit_prior_until_online_calibrated"
            and self.calibration_mode != "audit_calibrated_prior"
        ):
            raise ValueError(
                "audit-prior cold start requires calibration_mode=audit_calibrated_prior"
            )
        quantile = float(self.safe_quantile)
        if not np.isfinite(quantile) or quantile <= 0.0 or quantile >= 0.5:
            raise ValueError("safe_quantile must lie in (0, 0.5)")
        for name in ("safe_min_samples", "safe_residual_window"):
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.safe_min_samples > self.safe_residual_window:
            raise ValueError("safe_min_samples cannot exceed safe_residual_window")
        for name in ("safe_factor_prior", "safe_factor_min", "safe_factor_max"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if not self.safe_factor_min <= self.safe_factor_prior <= self.safe_factor_max:
            raise ValueError("safe_factor_prior must lie inside the safe-factor bounds")
        weights = (
            "queue_weight",
            "qos_relief_weight",
            "rate_weight",
            "previous_violation_weight",
            "service_age_weight",
        )
        for name in weights:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.queue_weight < max(
            self.qos_relief_weight,
            self.rate_weight,
            self.previous_violation_weight,
            self.service_age_weight,
        ):
            raise ValueError("queue relief must remain the dominant communication term")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def checksum(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class QoSTargetResult:
    reference_rate_bps: np.ndarray
    safe_reference_rate_bps: np.ndarray
    target_rate_bps: np.ndarray
    reference_floor_active: np.ndarray


def feasibility_aware_targets(
    safe_reference_rate_bps: Any,
    config: FeasibilityAwareQoSConfig,
) -> QoSTargetResult:
    """Build targets from a conservative reference, never the optimistic upper proxy."""

    reference = np.maximum(np.asarray(safe_reference_rate_bps, dtype=float), 0.0)
    if reference.ndim != 1 or not np.all(np.isfinite(reference)):
        raise ValueError("reference_rate_bps must be a finite vector")
    floor_active = reference < float(config.reference_floor_bps)
    safe = np.maximum(reference, float(config.reference_floor_bps))
    target = np.minimum(
        float(config.absolute_target_bps),
        float(config.relative_fraction) * safe,
    )
    return QoSTargetResult(
        reference_rate_bps=reference.copy(),
        safe_reference_rate_bps=safe,
        target_rate_bps=target,
        reference_floor_active=floor_active,
    )


def active_relative_qos_violation(
    actual_hbf_rate_bps: Any,
    target_rate_bps: Any,
    active_users: Any,
    *,
    epsilon_bps: float,
) -> np.ndarray:
    actual = np.maximum(np.asarray(actual_hbf_rate_bps, dtype=float), 0.0)
    target = np.maximum(np.asarray(target_rate_bps, dtype=float), 0.0)
    active = np.asarray(active_users, dtype=bool)
    if actual.ndim != 1 or target.shape != actual.shape or active.shape != actual.shape:
        raise ValueError("actual, target, and active-user vectors must have matching shapes")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(target)):
        raise ValueError("actual and target rates must be finite")
    epsilon = float(epsilon_bps)
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon_bps must be positive and finite")
    return np.where(
        active,
        np.maximum(target - actual, 0.0) / (target + epsilon),
        0.0,
    )


def relative_qos_satisfaction(
    actual_hbf_rate_bps: Any,
    target_rate_bps: Any,
    *,
    epsilon_bps: float,
) -> np.ndarray:
    actual = np.maximum(np.asarray(actual_hbf_rate_bps, dtype=float), 0.0)
    target = np.maximum(np.asarray(target_rate_bps, dtype=float), 0.0)
    if actual.ndim != 1 or target.shape != actual.shape:
        raise ValueError("actual and target rates must have matching vector shapes")
    return np.minimum(actual / (target + float(epsilon_bps)), 1.0)


def service_to_arrival_ratio(
    actual_hbf_rate_bps: Any,
    arrival_rate_bps: Any,
    *,
    epsilon_bps: float,
) -> np.ndarray:
    actual = np.maximum(np.asarray(actual_hbf_rate_bps, dtype=float), 0.0)
    arrival = np.maximum(np.asarray(arrival_rate_bps, dtype=float), 0.0)
    if actual.ndim != 1 or arrival.shape != actual.shape:
        raise ValueError("actual and arrival rates must have matching vector shapes")
    return actual / (arrival + float(epsilon_bps))


def classify_feasibility(
    reference_rate_bps: float,
    arrival_rate_bps: float,
    absolute_target_bps: float,
) -> str:
    reference = float(reference_rate_bps)
    arrival = float(arrival_rate_bps)
    absolute = float(absolute_target_bps)
    if not all(np.isfinite(value) and value >= 0.0 for value in (reference, arrival, absolute)):
        raise ValueError("feasibility-classification rates must be finite and nonnegative")
    if reference >= absolute:
        return "fixed_qos_feasible"
    if reference >= arrival:
        return "queue_stable_but_fixed_qos_infeasible"
    return "traffic_infeasible"
