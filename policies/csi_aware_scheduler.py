from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import numpy as np

from core.feasibility_qos import FeasibilityAwareQoSConfig, classify_feasibility
from core.types import CSISummaryFeatures, ScheduleAction, SystemConfig


REFERENCE_POWER_MODES = {
    "legacy_per_rb_full_power",
    "equal_share_total_power",
}


def _vector(value: Any, length: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = np.full(length, float(arr))
    if arr.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},)")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values")
    return arr


def _normalize_nonnegative(value: np.ndarray) -> np.ndarray:
    clipped = np.maximum(np.asarray(value, dtype=float), 0.0)
    max_value = float(np.max(clipped, initial=0.0))
    if max_value <= 0:
        return np.zeros_like(clipped)
    return clipped / max_value


def gap_cost_from_features(features: np.ndarray) -> np.ndarray:
    """Convert mixed-direction realizability features to monotone unit costs."""

    values = np.asarray(features, dtype=float)
    if values.ndim < 2 or values.shape[-1] < 5:
        raise ValueError("gap features must include chordal, projection, gain, and dB loss")
    chordal = np.clip(values[..., 0], 0.0, 1.0)
    projection = np.clip(values[..., 2], 0.0, 1.0)
    gain_cost = np.clip(1.0 - np.minimum(values[..., 3], 1.0), 0.0, 1.0)
    gain_loss = np.clip(values[..., 4], 0.0, 1.0)
    return 0.30 * chordal + 0.25 * projection + 0.25 * gain_cost + 0.20 * gain_loss


@dataclass(frozen=True)
class JointSchedulerConfig:
    reference_power_mode: str = "equal_share_total_power"
    communication_queue_weight: float = 0.45
    communication_qos_relief_weight: float = 0.30
    communication_rate_weight: float = 0.10
    communication_violation_weight: float = 0.10
    communication_age_weight: float = 0.05
    communication_gap_weight: float = 0.10
    sensing_quality_weight: float = 0.40
    sensing_need_weight: float = 0.60
    sensing_gap_weight: float = 0.10
    sensing_count_penalty: float = 0.05
    communication_weight: float = 0.50
    sensing_weight: float = 0.30
    orthogonality_weight: float = 0.20
    preferred_correlation_threshold: float = 0.50
    correlation_relaxation_thresholds: tuple[float, ...] = (0.50, 0.70, 0.90, 1.00)
    max_rbs_per_user: int = 4
    max_rbs_per_object: int = 5
    queue_reference_bits: float = 0.0
    local_improvement_iterations: int = 2
    numerical_tolerance: float = 1.0e-12

    def __post_init__(self) -> None:
        mode = str(self.reference_power_mode).strip().lower()
        if mode not in REFERENCE_POWER_MODES:
            raise ValueError(
                f"reference_power_mode must be one of {sorted(REFERENCE_POWER_MODES)}"
            )
        object.__setattr__(self, "reference_power_mode", mode)
        nonnegative = (
            "communication_queue_weight",
            "communication_qos_relief_weight",
            "communication_rate_weight",
            "communication_violation_weight",
            "communication_age_weight",
            "communication_gap_weight",
            "sensing_quality_weight",
            "sensing_need_weight",
            "sensing_gap_weight",
            "sensing_count_penalty",
            "communication_weight",
            "sensing_weight",
            "orthogonality_weight",
            "queue_reference_bits",
        )
        for name in nonnegative:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.communication_queue_weight < max(
            self.communication_qos_relief_weight,
            self.communication_rate_weight,
            self.communication_violation_weight,
            self.communication_age_weight,
        ):
            raise ValueError("queue relief must be the largest communication term")
        thresholds = tuple(float(value) for value in self.correlation_relaxation_thresholds)
        if (
            not thresholds
            or thresholds[0] != float(self.preferred_correlation_threshold)
            or thresholds[-1] != 1.0
            or any(not np.isfinite(value) or value < 0.0 or value > 1.0 for value in thresholds)
            or any(right <= left for left, right in zip(thresholds, thresholds[1:]))
        ):
            raise ValueError("correlation relaxation thresholds are invalid")
        object.__setattr__(self, "correlation_relaxation_thresholds", thresholds)
        for name in ("max_rbs_per_user", "max_rbs_per_object"):
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        iterations = int(self.local_improvement_iterations)
        if iterations < 0:
            raise ValueError("local_improvement_iterations must be nonnegative")
        object.__setattr__(self, "local_improvement_iterations", iterations)
        if self.numerical_tolerance <= 0.0:
            raise ValueError("numerical_tolerance must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def checksum(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("ascii")).hexdigest()


@dataclass
class JointSchedulerDiagnostics:
    selected_users: np.ndarray
    selected_objects: np.ndarray
    per_user_rb_counts: np.ndarray
    per_object_rb_counts: np.ndarray
    rate_proxy_bps: np.ndarray
    raw_rate_proxy_bps: np.ndarray
    predicted_service_bits: np.ndarray
    assigned_predicted_rate_bps: np.ndarray
    assigned_raw_predicted_rate_bps: np.ndarray
    assigned_predicted_service_bits: np.ndarray
    assigned_rb_indices: np.ndarray
    assigned_sensing_object_indices: np.ndarray
    reference_rate_upper_bps: np.ndarray
    reference_rate_safe_bps: np.ndarray
    reference_rate_predecision_frozen_bps: np.ndarray
    reference_user_rb_indices: np.ndarray
    reference_user_rb_counts: np.ndarray
    rate_target_bps: np.ndarray
    initial_qos_deficit_bps: np.ndarray
    remaining_qos_deficit_bps: np.ndarray
    predicted_qos_infeasible: np.ndarray
    predicted_qos_infeasibility_reasons: tuple[str, ...]
    predicted_traffic_feasibility_class: tuple[str, ...]
    predicted_qos_deficit_closure: np.ndarray
    predicted_qos_deficit_closure_rate: float
    actual_hbf_rate_bps: np.ndarray
    actual_over_raw_ratio: np.ndarray
    actual_over_calibrated_ratio: np.ndarray
    actual_qos_deficit_bps: np.ndarray
    actual_qos_satisfaction: np.ndarray
    active_user_violation: np.ndarray
    eta_hbf_used: np.ndarray
    safe_factor_used: np.ndarray
    calibration_sample_count: np.ndarray
    raw_rate_bin: np.ndarray
    hbf_realizability_factor_before: np.ndarray
    hbf_realizability_factor_after: np.ndarray
    safe_residual_sample_counts: np.ndarray
    calibration_ratio_raw: np.ndarray
    calibration_ratio_clipped: np.ndarray
    calibration_update_mask: np.ndarray
    calibration_transition_valid: bool
    queue_before_bits: np.ndarray
    queue_remaining_bits: np.ndarray
    communication_service_age_before: np.ndarray
    sensing_service_age_before: np.ndarray
    selected_queue_relief: np.ndarray
    selected_qos_relief: np.ndarray
    selected_rate_quality: np.ndarray
    selected_violation: np.ndarray
    selected_communication_age: np.ndarray
    selected_communication_gap_cost: np.ndarray
    selected_sensing_quality: np.ndarray
    selected_sensing_need: np.ndarray
    selected_sensing_gap_cost: np.ndarray
    selected_sensing_count_penalty: np.ndarray
    selected_rho_cs: np.ndarray
    selected_joint_score: np.ndarray
    assignment_stage_sequence: tuple[str, ...]
    rho_cs_quantiles: np.ndarray
    active_correlation_threshold: float
    threshold_relaxation_count: int
    pairs_admitted_after_relaxation: int
    objective_before_local_improvement: float
    objective_after_local_improvement: float
    local_improvement_count: int
    communication_coverage_fallback: bool
    sensing_coverage_fallback: bool
    scheduler_config_hash: str
    qos_config_hash: str
    reference_power_mode: str
    active_rb_count: int
    total_power_budget: float
    P_reference_per_rb: float
    calibration_ready: np.ndarray
    cold_start_active: np.ndarray
    cold_start_mode: str
    prior_source: str
    prior_split_hash: str

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        output = {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in result.items()
        }
        output.update(
            {
                "assigned_rb_count": self.per_user_rb_counts.copy(),
                "R_predicted_assigned_raw_bps": (
                    self.assigned_raw_predicted_rate_bps.copy()
                ),
                "R_predicted_assigned_calibrated_bps": (
                    self.assigned_predicted_rate_bps.copy()
                ),
                "R_actual_hbf_bps": self.actual_hbf_rate_bps.copy(),
                "R_ref_upper_bps": self.reference_rate_upper_bps.copy(),
                "R_ref_safe_bps": self.reference_rate_safe_bps.copy(),
                "R_ref_predecision_frozen_bps": (
                    self.reference_rate_predecision_frozen_bps.copy()
                ),
                "R_target_bps": self.rate_target_bps.copy(),
                "predicted_qos_deficit_bps": (
                    self.remaining_qos_deficit_bps.copy()
                ),
                "reference_rate_proxy_bps": (
                    self.reference_rate_upper_bps.copy()
                ),
            }
        )
        return output


@dataclass(frozen=True)
class ReferenceRateProxyResult:
    upper_rate_bps: np.ndarray
    safe_rate_bps: np.ndarray
    user_rb_indices: np.ndarray
    user_rb_counts: np.ndarray
    user_by_rb: np.ndarray
    object_by_rb: np.ndarray
    active_correlation_thresholds: np.ndarray
    eta_hbf_used: np.ndarray
    safe_factor_used: np.ndarray
    calibration_sample_count: np.ndarray
    safe_prior_used: np.ndarray
    raw_rate_bin: np.ndarray
    reference_power_mode: str
    active_rb_count: int
    total_power_budget: float
    P_reference_per_rb: float
    calibration_ready: np.ndarray
    cold_start_active: np.ndarray
    cold_start_mode: str
    prior_source: str
    prior_split_hash: str

    @property
    def rate_bps(self) -> np.ndarray:
        """Compatibility alias: the operational reference is the safe reference."""

        return self.safe_rate_bps

    def validate(self, config: SystemConfig, max_rbs_per_user: int) -> None:
        for name in ("upper_rate_bps", "safe_rate_bps"):
            if np.asarray(getattr(self, name)).shape != (config.num_users,):
                raise ValueError(f"{name} must have shape [num_users]")
        if self.user_rb_indices.shape != (config.num_users, max_rbs_per_user):
            raise ValueError("reference RB indices have an invalid shape")
        if self.user_rb_counts.shape != (config.num_users,):
            raise ValueError("reference RB counts have an invalid shape")
        if self.user_by_rb.shape != (config.num_users, config.num_rb):
            raise ValueError("reference user assignments have an invalid shape")
        if self.object_by_rb.shape != (config.num_users, config.num_rb):
            raise ValueError("reference object assignments have an invalid shape")
        if np.any(self.user_rb_counts < 1) or np.any(
            self.user_rb_counts > max_rbs_per_user
        ):
            raise ValueError("reference RB counts violate the legal user bounds")
        for name in (
            "eta_hbf_used",
            "safe_factor_used",
            "calibration_sample_count",
            "safe_prior_used",
            "raw_rate_bin",
            "calibration_ready",
            "cold_start_active",
        ):
            if np.asarray(getattr(self, name)).shape != (config.num_users,):
                raise ValueError(f"{name} must have shape [num_users]")


def compute_comm_proxy(
    csi: CSISummaryFeatures,
    config: SystemConfig,
    *,
    reference_power_mode: str = "legacy_per_rb_full_power",
    active_rb_count: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mode = str(reference_power_mode).strip().lower()
    if mode not in REFERENCE_POWER_MODES:
        raise ValueError(
            f"reference_power_mode must be one of {sorted(REFERENCE_POWER_MODES)}"
        )
    count = config.num_rb if active_rb_count is None else int(active_rb_count)
    if count <= 0 or count > config.num_rb:
        raise ValueError("active_rb_count must lie in [1, num_rb]")
    legacy_spectral_efficiency = np.maximum(
        np.asarray(csi.rate0_c, dtype=float), 0.0
    )
    if mode == "legacy_per_rb_full_power":
        spectral_efficiency = legacy_spectral_efficiency
    else:
        legacy_snr = np.maximum(np.exp2(legacy_spectral_efficiency) - 1.0, 0.0)
        reference_power_per_rb = float(config.p_max) / count
        spectral_efficiency = np.log2(
            1.0
            + legacy_snr
            * reference_power_per_rb
            / float(config.reference_power)
        )
    rate_bps = float(config.rb_bandwidth) * spectral_efficiency
    predicted_service_bits = float(config.data_time) * rate_bps
    denominator = np.max(rate_bps, axis=1, keepdims=True) + float(config.epsilon)
    normalized_rate = np.divide(
        rate_bps,
        denominator,
        out=np.zeros_like(rate_bps),
        where=denominator > 0.0,
    )
    return rate_bps, predicted_service_bits, np.clip(normalized_rate, 0.0, 1.0)


def scheduler_reference_power_audit(
    config: SystemConfig,
    reference_power_mode: str,
    *,
    active_rb_count: int,
) -> dict[str, float | int | str]:
    mode = str(reference_power_mode).strip().lower()
    if mode not in REFERENCE_POWER_MODES:
        raise ValueError(
            f"reference_power_mode must be one of {sorted(REFERENCE_POWER_MODES)}"
        )
    count = int(active_rb_count)
    if count <= 0 or count > config.num_rb:
        raise ValueError("active_rb_count must lie in [1, num_rb]")
    per_rb = (
        float(config.reference_power)
        if mode == "legacy_per_rb_full_power"
        else float(config.p_max) / count
    )
    return {
        "reference_power_mode": mode,
        "active_rb_count": count,
        "total_power_budget": float(config.p_max),
        "P_reference_per_rb": per_rb,
    }


def compute_queue_relief(
    queue_remaining_bits: Any,
    predicted_service_bits: Any,
    queue_reference_bits: float,
) -> np.ndarray:
    queue = np.maximum(np.asarray(queue_remaining_bits, dtype=float), 0.0)
    service = np.maximum(np.asarray(predicted_service_bits, dtype=float), 0.0)
    if service.ndim != 2 or queue.shape != (service.shape[1],):
        raise ValueError("queue and predicted-service dimensions are incompatible")
    reference = float(queue_reference_bits)
    if not np.isfinite(reference) or reference <= 0.0:
        raise ValueError("queue_reference_bits must be positive and finite")
    return np.minimum(queue[None, :], service) / reference


def compute_sensing_proxy(csi: CSISummaryFeatures, epsilon: float) -> np.ndarray:
    quality = np.log1p(np.maximum(np.asarray(csi.scnr0_s, dtype=float), 0.0))
    denominator = np.max(quality, axis=1, keepdims=True) + float(epsilon)
    return np.clip(
        np.divide(
            quality,
            denominator,
            out=np.zeros_like(quality),
            where=denominator > 0.0,
        ),
        0.0,
        1.0,
    )


def compute_comm_sensing_correlation(
    csi: CSISummaryFeatures, config: SystemConfig
) -> np.ndarray:
    rho = np.asarray(csi.rho_cs, dtype=float)
    expected = (config.num_rb, config.num_users, config.num_objects)
    if rho.shape != expected or not np.all(np.isfinite(rho)):
        raise ValueError(f"rho_cs must be finite with shape {expected}")
    tolerance = max(float(config.epsilon), 1.0e-10)
    if np.any(rho < -tolerance) or np.any(rho > 1.0 + tolerance):
        raise ValueError("rho_cs lies outside its normalized [0, 1] range")
    return np.clip(rho, 0.0, 1.0)


def jain_fairness(values: Any, epsilon: float = 1.0e-12) -> float:
    vector = np.maximum(np.asarray(values, dtype=float).reshape(-1), 0.0)
    if vector.size == 0:
        raise ValueError("Jain fairness requires at least one value")
    if not np.all(np.isfinite(vector)) or epsilon <= 0.0:
        raise ValueError("Jain fairness inputs must be finite")
    return float(
        np.sum(vector) ** 2
        / (vector.size * np.sum(vector**2) + float(epsilon))
    )


class HeuristicCSIAwareScheduler:
    def __init__(
        self,
        config: SystemConfig,
        *,
        queue_weight: float = 0.25,
        violation_weight: float = 0.75,
        user_overlap_penalty: float = 2.0,
        sensing_need_weight: float = 0.5,
        comm_sensing_overlap_penalty: float = 1.0,
        sensing_overlap_penalty: float = 1.0,
    ) -> None:
        self.config = config
        self.queue_weight = float(queue_weight)
        self.violation_weight = float(violation_weight)
        self.user_overlap_penalty = float(user_overlap_penalty)
        self.sensing_need_weight = float(sensing_need_weight)
        self.comm_sensing_overlap_penalty = float(comm_sensing_overlap_penalty)
        self.sensing_overlap_penalty = float(sensing_overlap_penalty)

    def schedule(
        self,
        csi: CSISummaryFeatures,
        q_buf: Any,
        rate_violation: Any,
        sensing_history: Any,
    ) -> ScheduleAction:
        csi.validate(self.config)
        q = _normalize_nonnegative(_vector(q_buf, self.config.num_users, "q_buf"))
        violations = _normalize_nonnegative(
            _vector(rate_violation, self.config.num_users, "rate_violation")
        )
        history = _vector(
            sensing_history, self.config.num_objects, "sensing_history"
        )
        sensing_need = _normalize_nonnegative(np.max(history, initial=0.0) - history)

        M_c = np.zeros((self.config.num_rb, self.config.num_users), dtype=bool)
        M_s = np.zeros((self.config.num_rb, self.config.num_objects), dtype=bool)

        user_urgency = self.queue_weight * q + self.violation_weight * violations
        for b in range(self.config.num_rb):
            base_user_score = csi.rate0_c[b] + user_urgency
            if csi.pre_gap_comm is not None:
                base_user_score = base_user_score - gap_cost_from_features(
                    csi.pre_gap_comm[:, b, :]
                )
            selected_users: list[int] = []
            for _ in range(min(self.config.g_max, self.config.num_users)):
                adjusted = base_user_score.copy()
                if selected_users:
                    adjusted -= self.user_overlap_penalty * np.sum(
                        np.take(csi.rho_cc[b], selected_users, axis=1), axis=1
                    )
                adjusted[selected_users] = -np.inf
                best_user = int(np.argmax(adjusted))
                if not np.isfinite(adjusted[best_user]):
                    break
                selected_users.append(best_user)
                M_c[b, best_user] = True

            base_object_score = csi.scnr0_s[b] + self.sensing_need_weight * sensing_need
            if csi.pre_gap_sense is not None:
                base_object_score = base_object_score - gap_cost_from_features(
                    csi.pre_gap_sense[:, b, :]
                )
            selected_objects: list[int] = []
            for _ in range(min(self.config.u_max, self.config.num_objects)):
                adjusted = base_object_score.copy()
                if selected_users:
                    adjusted -= self.comm_sensing_overlap_penalty * np.mean(
                        csi.rho_cs[b, selected_users, :], axis=0
                    )
                if selected_objects:
                    adjusted -= self.sensing_overlap_penalty * np.sum(
                        np.take(csi.rho_ss[b], selected_objects, axis=1), axis=1
                    )
                adjusted[selected_objects] = -np.inf
                best_object = int(np.argmax(adjusted))
                if not np.isfinite(adjusted[best_object]):
                    break
                selected_objects.append(best_object)
                M_s[b, best_object] = True

        action = ScheduleAction(M_c=M_c, M_s=M_s)
        action.validate(self.config)
        return action


class QueueAwareOrthogonalJointScheduler:
    """Deterministic joint user-object assignment for the continuous 16-RF path."""

    schema_version = "queue_aware_orthogonal_joint_scheduler_v4_fixed_safe_ratio"

    def __init__(
        self,
        config: SystemConfig,
        *,
        scheduler_config: JointSchedulerConfig | None = None,
        qos_config: FeasibilityAwareQoSConfig | None = None,
    ) -> None:
        if config.g_max != 1 or config.u_max != 1:
            raise ValueError("joint scheduler requires exactly one user and object per RB")
        self.config = config
        self.scheduler_config = scheduler_config or JointSchedulerConfig()
        self.qos_config = qos_config or FeasibilityAwareQoSConfig(
            queue_weight=self.scheduler_config.communication_queue_weight,
            qos_relief_weight=self.scheduler_config.communication_qos_relief_weight,
            rate_weight=self.scheduler_config.communication_rate_weight,
            previous_violation_weight=self.scheduler_config.communication_violation_weight,
            service_age_weight=self.scheduler_config.communication_age_weight,
        )
        if config.num_rb > config.num_users * self.scheduler_config.max_rbs_per_user:
            raise ValueError("user RB cap cannot cover every configured RB")
        if config.num_rb > config.num_objects * self.scheduler_config.max_rbs_per_object:
            raise ValueError("object RB cap cannot cover every configured RB")
        self.communication_service_age = np.zeros(config.num_users, dtype=float)
        self.sensing_service_age = np.zeros(config.num_objects, dtype=float)
        self.prior_actual_hbf_rate = np.zeros(config.num_users, dtype=float)
        self.prior_actual_hbf_service = np.zeros(config.num_users, dtype=float)
        self.prior_active_rate_violation = np.zeros(config.num_users, dtype=float)
        calibration_shape = (
            config.num_users,
            self.scheduler_config.max_rbs_per_user,
        )
        self.hbf_realizability_factor = np.ones(calibration_shape, dtype=float)
        self.hbf_calibration_sample_counts = np.zeros(
            calibration_shape, dtype=np.int64
        )
        self.safe_factor_prior = np.full(
            calibration_shape, self.qos_config.safe_factor_prior, dtype=float
        )
        self.safe_residual_samples = np.full(
            calibration_shape + (self.qos_config.safe_residual_window,),
            np.nan,
            dtype=float,
        )
        self.safe_residual_sample_counts = np.zeros(
            calibration_shape, dtype=np.int64
        )
        self.safe_residual_total_counts = np.zeros(
            calibration_shape, dtype=np.int64
        )
        self.calibration_source: dict[str, Any] = {
            "mode": self.qos_config.calibration_mode,
            "source": "online_updates_only",
            "split_hash": "",
            "calibration_identity_hash": "",
            "validation_identity_hash": "",
            "hbf_algorithm_hash": "",
            "calibration_invalidated": False,
            "previous_hbf_hash": "",
            "active_hbf_hash": "",
            "invalidation_reason": "",
            "previous_gap_schema": "",
            "active_gap_schema": "",
        }
        self.hbf_algorithm_hash = ""
        self.realized_gap_schema_version = ""
        self._audit_prior_state: dict[str, Any] | None = None
        self.last_reference_result: ReferenceRateProxyResult | None = None
        self.last_diagnostics: JointSchedulerDiagnostics | None = None

    def reset_history(self) -> None:
        self.communication_service_age.fill(0.0)
        self.sensing_service_age.fill(0.0)
        self.prior_actual_hbf_rate.fill(0.0)
        self.prior_actual_hbf_service.fill(0.0)
        self.prior_active_rate_violation.fill(0.0)
        if self._audit_prior_state is None:
            self.hbf_realizability_factor.fill(1.0)
            self.hbf_calibration_sample_counts.fill(0)
            self.safe_factor_prior.fill(self.qos_config.safe_factor_prior)
            self.safe_residual_samples.fill(np.nan)
            self.safe_residual_sample_counts.fill(0)
            self.safe_residual_total_counts.fill(0)
            self.calibration_source = {
                "mode": self.qos_config.calibration_mode,
                "source": "online_updates_only",
                "split_hash": "",
                "calibration_identity_hash": "",
                "validation_identity_hash": "",
                "hbf_algorithm_hash": self.hbf_algorithm_hash,
                "calibration_invalidated": False,
                "previous_hbf_hash": "",
                "active_hbf_hash": self.hbf_algorithm_hash,
                "invalidation_reason": "",
                "previous_gap_schema": "",
                "active_gap_schema": self.realized_gap_schema_version,
            }
        else:
            for name in (
                "hbf_realizability_factor",
                "hbf_calibration_sample_counts",
                "safe_residual_samples",
                "safe_residual_sample_counts",
                "safe_residual_total_counts",
            ):
                setattr(self, name, self._audit_prior_state[name].copy())
            self.calibration_source = dict(
                self._audit_prior_state["calibration_source"]
            )
        self.last_reference_result = None
        self.last_diagnostics = None

    @property
    def scheduler_config_hash(self) -> str:
        return self.scheduler_config.checksum()

    @property
    def eta_mean(self) -> np.ndarray:
        return self.hbf_realizability_factor

    @property
    def eta_mean_sample_counts(self) -> np.ndarray:
        return self.hbf_calibration_sample_counts

    @property
    def g_raw_to_actual_samples(self) -> np.ndarray:
        return self.safe_residual_samples

    @property
    def g_safe(self) -> np.ndarray:
        values = np.zeros_like(self.hbf_realizability_factor)
        for user in range(self.config.num_users):
            for count_index in range(self.scheduler_config.max_rbs_per_user):
                values[user, count_index] = self.safe_factor(
                    user, count_index + 1
                )[0]
        return values

    @property
    def reference_power_audit(self) -> dict[str, float | int | str]:
        return scheduler_reference_power_audit(
            self.config,
            self.scheduler_config.reference_power_mode,
            active_rb_count=self.config.num_rb,
        )

    def identity_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scheduler_config": self.scheduler_config.to_dict(),
            "scheduler_config_hash": self.scheduler_config_hash,
            "qos_config": self.qos_config.to_dict(),
            "qos_config_hash": self.qos_config.checksum(),
        }

    def initialize_audit_calibrated_prior(
        self,
        raw_ratio_samples_by_cell: list[list[np.ndarray]],
        *,
        split_metadata: dict[str, Any],
    ) -> None:
        """Initialize calibration from a designated audit calibration split only."""

        if self.qos_config.calibration_mode != "audit_calibrated_prior":
            raise ValueError(
                "audit initialization requires calibration_mode=audit_calibrated_prior"
            )
        expected_shape = (
            self.config.num_users,
            self.scheduler_config.max_rbs_per_user,
        )
        if len(raw_ratio_samples_by_cell) != expected_shape[0] or any(
            len(row) != expected_shape[1] for row in raw_ratio_samples_by_cell
        ):
            raise ValueError(f"audit calibration cells must have shape {expected_shape}")
        self.hbf_realizability_factor.fill(1.0)
        self.hbf_calibration_sample_counts.fill(0)
        self.safe_residual_samples.fill(np.nan)
        self.safe_residual_sample_counts.fill(0)
        self.safe_residual_total_counts.fill(0)
        for user in range(expected_shape[0]):
            for count_index in range(expected_shape[1]):
                values = np.asarray(
                    raw_ratio_samples_by_cell[user][count_index], dtype=float
                ).reshape(-1)
                values = values[np.isfinite(values) & (values > 0.0)]
                if values.size == 0:
                    continue
                clipped = np.clip(
                    values,
                    self.qos_config.hbf_ratio_min,
                    self.qos_config.hbf_ratio_max,
                )
                eta = float(np.median(clipped))
                self.hbf_realizability_factor[user, count_index] = eta
                self.hbf_calibration_sample_counts[user, count_index] = values.size
                for raw_to_actual in values:
                    self._append_safe_residual(
                        user, count_index, float(raw_to_actual)
                    )
        required = {
            "split_hash",
            "calibration_identity_hash",
            "validation_identity_hash",
        }
        missing = sorted(required.difference(split_metadata))
        if missing:
            raise ValueError(f"audit split metadata is missing fields: {missing}")
        self.calibration_source = {
            "mode": "audit_calibrated_prior",
            "source": "completed_144_point_audit_calibration_split",
            "hbf_algorithm_hash": self.hbf_algorithm_hash,
            "active_hbf_hash": self.hbf_algorithm_hash,
            "previous_hbf_hash": "",
            "active_gap_schema": self.realized_gap_schema_version,
            "previous_gap_schema": "",
            "calibration_invalidated": False,
            "invalidation_reason": "",
            **dict(split_metadata),
        }
        self._audit_prior_state = {
            "hbf_realizability_factor": self.hbf_realizability_factor.copy(),
            "hbf_calibration_sample_counts": (
                self.hbf_calibration_sample_counts.copy()
            ),
            "safe_residual_samples": self.safe_residual_samples.copy(),
            "safe_residual_sample_counts": (
                self.safe_residual_sample_counts.copy()
            ),
            "safe_residual_total_counts": self.safe_residual_total_counts.copy(),
            "calibration_source": dict(self.calibration_source),
        }

    def safe_factor(self, user: int, rb_count: int) -> tuple[float, int, bool]:
        count_index = self._count_index(rb_count)
        sample_count = int(self.safe_residual_sample_counts[user, count_index])
        prior_used = sample_count < self.qos_config.safe_min_samples
        if prior_used:
            value = float(self.safe_factor_prior[user, count_index])
        else:
            samples = self.safe_residual_samples[
                user, count_index, :sample_count
            ]
            value = float(np.quantile(samples, self.qos_config.safe_quantile))
        value = float(
            np.clip(
                value,
                self.qos_config.safe_factor_min,
                self.qos_config.safe_factor_max,
            )
        )
        return value, sample_count, prior_used

    def _count_index(self, rb_count: int) -> int:
        count = int(rb_count)
        if count < 1 or count > self.scheduler_config.max_rbs_per_user:
            raise ValueError("RB count lies outside the calibrated user cap")
        return count - 1

    def _append_safe_residual(
        self, user: int, count_index: int, residual: float
    ) -> None:
        if not np.isfinite(residual) or residual < 0.0:
            raise ValueError("safe residual must be finite and nonnegative")
        count = int(self.safe_residual_sample_counts[user, count_index])
        window = self.qos_config.safe_residual_window
        if count < window:
            self.safe_residual_samples[user, count_index, count] = residual
            self.safe_residual_sample_counts[user, count_index] = count + 1
        else:
            cell = self.safe_residual_samples[user, count_index]
            cell[:-1] = cell[1:]
            cell[-1] = residual
        self.safe_residual_total_counts[user, count_index] += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scheduler_config_hash": self.scheduler_config_hash,
            "qos_config_hash": self.qos_config.checksum(),
            "hbf_algorithm_hash": self.hbf_algorithm_hash,
            "realized_gap_schema_version": self.realized_gap_schema_version,
            "communication_service_age": self.communication_service_age.copy(),
            "sensing_service_age": self.sensing_service_age.copy(),
            "prior_actual_hbf_rate": self.prior_actual_hbf_rate.copy(),
            "prior_actual_hbf_service": self.prior_actual_hbf_service.copy(),
            "prior_active_rate_violation": self.prior_active_rate_violation.copy(),
            "hbf_realizability_factor": self.hbf_realizability_factor.copy(),
            "hbf_calibration_sample_counts": self.hbf_calibration_sample_counts.copy(),
            "eta_mean": self.hbf_realizability_factor.copy(),
            "eta_mean_sample_counts": self.hbf_calibration_sample_counts.copy(),
            "safe_factor_prior": self.safe_factor_prior.copy(),
            "safe_residual_samples": self.safe_residual_samples.copy(),
            "safe_residual_sample_counts": self.safe_residual_sample_counts.copy(),
            "safe_residual_total_counts": self.safe_residual_total_counts.copy(),
            "g_raw_to_actual_samples": self.safe_residual_samples.copy(),
            "g_raw_to_actual_sample_counts": self.safe_residual_sample_counts.copy(),
            "g_safe": self.g_safe.copy(),
            "calibration_source": dict(self.calibration_source),
            "audit_prior_state": None
            if self._audit_prior_state is None
            else {
                key: value.copy() if isinstance(value, np.ndarray) else dict(value)
                for key, value in self._audit_prior_state.items()
            },
            "last_reference_result": None
            if self.last_reference_result is None
            else asdict(self.last_reference_result),
            "last_diagnostics": None
            if self.last_diagnostics is None
            else asdict(self.last_diagnostics),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != self.schema_version:
            raise ValueError("incompatible joint-scheduler state schema")
        if state.get("scheduler_config_hash") != self.scheduler_config_hash:
            raise ValueError("joint-scheduler config hash mismatch")
        if state.get("qos_config_hash") != self.qos_config.checksum():
            raise ValueError("joint-scheduler QoS config hash mismatch")
        active_hbf_hash = self.hbf_algorithm_hash
        active_gap_schema = self.realized_gap_schema_version
        saved_hbf_hash = str(
            state.get("hbf_algorithm_hash")
            or state.get("calibration_source", {}).get("hbf_algorithm_hash", "")
        )
        saved_gap_schema = str(
            state.get("realized_gap_schema_version")
            or state.get("calibration_source", {}).get("active_gap_schema", "")
        )
        vectors = {
            "communication_service_age": self.config.num_users,
            "sensing_service_age": self.config.num_objects,
            "prior_actual_hbf_rate": self.config.num_users,
            "prior_actual_hbf_service": self.config.num_users,
            "prior_active_rate_violation": self.config.num_users,
        }
        for name, length in vectors.items():
            setattr(self, name, _vector(state[name], length, name).copy())
        shape = (
            self.config.num_users,
            self.scheduler_config.max_rbs_per_user,
        )
        matrix_fields = (
            "hbf_realizability_factor",
            "hbf_calibration_sample_counts",
            "safe_factor_prior",
            "safe_residual_sample_counts",
            "safe_residual_total_counts",
        )
        for name in matrix_fields:
            value = np.asarray(state[name])
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            setattr(self, name, value.copy())
        residuals = np.asarray(state["safe_residual_samples"], dtype=float)
        expected_residual_shape = shape + (self.qos_config.safe_residual_window,)
        if residuals.shape != expected_residual_shape:
            raise ValueError(
                f"safe_residual_samples must have shape {expected_residual_shape}"
            )
        self.safe_residual_samples = residuals.copy()
        self.calibration_source = dict(state["calibration_source"])
        audit_prior_state = state.get("audit_prior_state")
        self._audit_prior_state = (
            None
            if audit_prior_state is None
            else {
                key: value.copy() if isinstance(value, np.ndarray) else dict(value)
                for key, value in audit_prior_state.items()
            }
        )
        diagnostics = state.get("last_diagnostics")
        self.last_diagnostics = (
            None if diagnostics is None else JointSchedulerDiagnostics(**diagnostics)
        )
        reference = state.get("last_reference_result")
        self.last_reference_result = (
            None if reference is None else ReferenceRateProxyResult(**reference)
        )
        if active_hbf_hash and saved_hbf_hash != active_hbf_hash:
            reason = (
                "missing_saved_hbf_algorithm_hash"
                if not saved_hbf_hash
                else "incompatible_hbf_algorithm_hash"
            )
            self._invalidate_hbf_calibration(
                previous_hash=saved_hbf_hash,
                active_hash=active_hbf_hash,
                reason=reason,
                previous_gap_schema=saved_gap_schema,
                active_gap_schema=active_gap_schema,
            )
        elif active_gap_schema and saved_gap_schema != active_gap_schema and self._has_hbf_calibration():
            self._invalidate_hbf_calibration(
                previous_hash=saved_hbf_hash,
                active_hash=active_hbf_hash or saved_hbf_hash,
                reason=(
                    "missing_saved_realized_gap_schema"
                    if not saved_gap_schema
                    else "incompatible_realized_gap_schema"
                ),
                previous_gap_schema=saved_gap_schema,
                active_gap_schema=active_gap_schema,
            )
        else:
            self.hbf_algorithm_hash = saved_hbf_hash or active_hbf_hash
            self.realized_gap_schema_version = saved_gap_schema or active_gap_schema
            self.calibration_source["hbf_algorithm_hash"] = self.hbf_algorithm_hash
            self.calibration_source["active_hbf_hash"] = self.hbf_algorithm_hash
            self.calibration_source["active_gap_schema"] = (
                self.realized_gap_schema_version
            )

    def set_active_hbf_algorithm_hash(self, algorithm_hash: str) -> None:
        active = str(algorithm_hash).strip().lower()
        if len(active) != 64 or any(character not in "0123456789abcdef" for character in active):
            raise ValueError("HBF algorithm hash must be a lowercase SHA-256 hex digest")
        previous = str(
            self.hbf_algorithm_hash
            or self.calibration_source.get("hbf_algorithm_hash", "")
        )
        has_calibration = self._has_hbf_calibration()
        audit_hash = ""
        if self._audit_prior_state is not None:
            audit_hash = str(
                self._audit_prior_state.get("calibration_source", {}).get(
                    "hbf_algorithm_hash", ""
                )
            )
        incompatible = bool(
            (previous and previous != active)
            or (not previous and has_calibration)
            or (audit_hash and audit_hash != active)
        )
        if incompatible and has_calibration:
            self._invalidate_hbf_calibration(
                previous_hash=previous,
                active_hash=active,
                reason=(
                    "missing_previous_hbf_algorithm_hash"
                    if not previous
                    else "incompatible_audit_prior_hbf_algorithm_hash"
                    if audit_hash and audit_hash != active
                    else "incompatible_hbf_algorithm_hash"
                ),
                previous_gap_schema=self.realized_gap_schema_version,
                active_gap_schema=self.realized_gap_schema_version,
            )
            return
        self.hbf_algorithm_hash = active
        if previous == active:
            self.calibration_source["hbf_algorithm_hash"] = active
            self.calibration_source["active_hbf_hash"] = active
            return
        self.calibration_source.update(
            {
                "hbf_algorithm_hash": active,
                "active_hbf_hash": active,
                "calibration_invalidated": False,
                "previous_hbf_hash": previous,
                "invalidation_reason": "",
                "active_gap_schema": self.realized_gap_schema_version,
            }
        )

    def set_active_hbf_runtime(
        self, algorithm_hash: str, realized_gap_schema_version: str
    ) -> None:
        active_schema = str(realized_gap_schema_version).strip()
        previous_schema = str(
            self.realized_gap_schema_version
            or self.calibration_source.get("active_gap_schema", "")
        )
        self.set_active_hbf_algorithm_hash(algorithm_hash)
        if previous_schema == active_schema:
            self.realized_gap_schema_version = active_schema
            self.calibration_source["active_gap_schema"] = active_schema
            return
        if (
            self._has_hbf_calibration()
            and active_schema
            and previous_schema != active_schema
        ):
            self._invalidate_hbf_calibration(
                previous_hash=self.hbf_algorithm_hash,
                active_hash=str(algorithm_hash),
                reason=(
                    "missing_previous_realized_gap_schema"
                    if not previous_schema
                    else "incompatible_realized_gap_schema"
                ),
                previous_gap_schema=previous_schema,
                active_gap_schema=active_schema,
            )
            return
        self.realized_gap_schema_version = active_schema
        self.calibration_source.update(
            {
                "previous_gap_schema": previous_schema,
                "active_gap_schema": active_schema,
            }
        )

    def _has_hbf_calibration(self) -> bool:
        return bool(
            np.any(self.hbf_calibration_sample_counts > 0)
            or np.any(self.safe_residual_sample_counts > 0)
            or self._audit_prior_state is not None
        )

    def _invalidate_hbf_calibration(
        self,
        *,
        previous_hash: str,
        active_hash: str,
        reason: str,
        previous_gap_schema: str = "",
        active_gap_schema: str = "",
    ) -> None:
        self.hbf_realizability_factor.fill(1.0)
        self.hbf_calibration_sample_counts.fill(0)
        self.safe_factor_prior.fill(self.qos_config.safe_factor_prior)
        self.safe_residual_samples.fill(np.nan)
        self.safe_residual_sample_counts.fill(0)
        self.safe_residual_total_counts.fill(0)
        self._audit_prior_state = None
        self.last_reference_result = None
        self.last_diagnostics = None
        self.hbf_algorithm_hash = str(active_hash)
        self.realized_gap_schema_version = str(active_gap_schema)
        self.calibration_source = {
            "mode": self.qos_config.calibration_mode,
            "source": "absolute_target_cold_start_after_hash_invalidation",
            "split_hash": "",
            "calibration_identity_hash": "",
            "validation_identity_hash": "",
            "hbf_algorithm_hash": str(active_hash),
            "calibration_invalidated": True,
            "previous_hbf_hash": str(previous_hash),
            "active_hbf_hash": str(active_hash),
            "invalidation_reason": str(reason),
            "previous_gap_schema": str(previous_gap_schema),
            "active_gap_schema": str(active_gap_schema),
        }

    def schedule(
        self,
        csi: CSISummaryFeatures,
        q_buf: Any,
        rate_violation: Any,
        sensing_history: Any,
        *,
        rate_target: Any | None = None,
        reference_rate: Any | None = None,
        reference_rate_upper: Any | None = None,
        reference_rate_safe: Any | None = None,
    ) -> ScheduleAction:
        csi.validate(self.config)
        q = np.maximum(_vector(q_buf, self.config.num_users, "q_buf"), 0.0)
        violation_input = np.maximum(
            _vector(rate_violation, self.config.num_users, "rate_violation"), 0.0
        )
        history = np.maximum(
            _vector(sensing_history, self.config.num_objects, "sensing_history"),
            0.0,
        )
        target = (
            np.asarray(self.config.scientific_rate_min, dtype=float)
            if rate_target is None
            else np.maximum(
                _vector(rate_target, self.config.num_users, "rate_target"), 0.0
            )
        )
        reference_safe_input = (
            reference_rate_safe
            if reference_rate_safe is not None
            else reference_rate
        )
        reference_safe = (
            target.copy()
            if reference_safe_input is None
            else np.maximum(
                _vector(
                    reference_safe_input,
                    self.config.num_users,
                    "reference_rate_safe",
                ),
                0.0,
            )
        )
        reference_upper = (
            reference_safe.copy()
            if reference_rate_upper is None
            else np.maximum(
                _vector(
                    reference_rate_upper,
                    self.config.num_users,
                    "reference_rate_upper",
                ),
                0.0,
            )
        )
        arrays = self._score_arrays(csi, q, violation_input, history, target)
        coverage_users, communication_fallback = self._coverage_users(q, arrays)
        coverage_objects, sensing_fallback = self._coverage_objects(arrays)

        user_by_rb = np.full(self.config.num_rb, -1, dtype=np.int64)
        object_by_rb = np.full(self.config.num_rb, -1, dtype=np.int64)
        user_counts = np.zeros(self.config.num_users, dtype=np.int64)
        object_counts = np.zeros(self.config.num_objects, dtype=np.int64)
        queue_remaining = q.copy()
        rate_assigned = np.zeros(self.config.num_users, dtype=float)
        threshold_index = 0
        assignment_stage_sequence: list[str] = []

        urgency = (
            _normalize_nonnegative(q)
            + _normalize_nonnegative(arrays["violation"])
            + _normalize_nonnegative(self.communication_service_age)
        )
        ordered_users = sorted(coverage_users, key=lambda k: (-urgency[k], k))
        stage_a_objects = (
            coverage_objects
            if sensing_fallback
            else list(range(self.config.num_objects))
        )
        for user in ordered_users:
            candidates = [
                (b, user, u)
                for b in range(self.config.num_rb)
                if user_by_rb[b] < 0
                for u in stage_a_objects
                if object_counts[u] < self.scheduler_config.max_rbs_per_object
            ]
            choice, threshold_index = self._best_with_relaxation(
                candidates,
                arrays,
                queue_remaining,
                rate_assigned,
                user_counts,
                object_counts,
                threshold_index,
                prefer_uncovered_object=True,
            )
            self._assign(
                choice,
                user_by_rb,
                object_by_rb,
                user_counts,
                object_counts,
                queue_remaining,
                rate_assigned,
                arrays,
            )
            assignment_stage_sequence.append("stage_a_communication_coverage")

        for sensing_object in coverage_objects:
            if object_counts[sensing_object] > 0:
                continue
            candidates = [
                (b, k, sensing_object)
                for b in range(self.config.num_rb)
                if user_by_rb[b] < 0
                for k in range(self.config.num_users)
                if user_counts[k] < self.scheduler_config.max_rbs_per_user
            ]
            choice, threshold_index = self._best_with_relaxation(
                candidates,
                arrays,
                queue_remaining,
                rate_assigned,
                user_counts,
                object_counts,
                threshold_index,
            )
            self._assign(
                choice,
                user_by_rb,
                object_by_rb,
                user_counts,
                object_counts,
                queue_remaining,
                rate_assigned,
                arrays,
            )
            assignment_stage_sequence.append("stage_b_sensing_coverage")

        # Stage C: close calibrated predicted QoS deficits before the ordinary
        # queue-aware residual fill. Coverage and caps are already established.
        while np.any(user_by_rb < 0):
            deficit = np.maximum(target - rate_assigned, 0.0)
            deficit_users = [
                user
                for user in range(self.config.num_users)
                if deficit[user] > self.scheduler_config.numerical_tolerance
                and user_counts[user] < self.scheduler_config.max_rbs_per_user
            ]
            if not deficit_users:
                break
            candidates = [
                (rb, user, sensing_object)
                for rb in np.flatnonzero(user_by_rb < 0)
                for user in deficit_users
                for sensing_object in range(self.config.num_objects)
                if object_counts[sensing_object]
                < self.scheduler_config.max_rbs_per_object
            ]
            if not candidates:
                break
            choice, threshold_index = self._best_with_relaxation(
                candidates,
                arrays,
                queue_remaining,
                rate_assigned,
                user_counts,
                object_counts,
                threshold_index,
            )
            self._assign(
                choice,
                user_by_rb,
                object_by_rb,
                user_counts,
                object_counts,
                queue_remaining,
                rate_assigned,
                arrays,
            )
            assignment_stage_sequence.append("stage_c_qos_deficit_repair")

        for rb in range(self.config.num_rb):
            if user_by_rb[rb] >= 0:
                continue
            candidates = [
                (rb, k, u)
                for k in range(self.config.num_users)
                if user_counts[k] < self.scheduler_config.max_rbs_per_user
                for u in range(self.config.num_objects)
                if object_counts[u] < self.scheduler_config.max_rbs_per_object
            ]
            choice, threshold_index = self._best_with_relaxation(
                candidates,
                arrays,
                queue_remaining,
                rate_assigned,
                user_counts,
                object_counts,
                threshold_index,
            )
            self._assign(
                choice,
                user_by_rb,
                object_by_rb,
                user_counts,
                object_counts,
                queue_remaining,
                rate_assigned,
                arrays,
            )
            assignment_stage_sequence.append("stage_d_queue_residual_fill")

        active_threshold = self.scheduler_config.correlation_relaxation_thresholds[
            threshold_index
        ]
        before, _ = self._evaluate_assignment(user_by_rb, object_by_rb, q, arrays)
        user_by_rb, object_by_rb, improvements = self.repair_and_improve(
            user_by_rb,
            object_by_rb,
            q,
            arrays,
            active_threshold,
            coverage_users,
            coverage_objects,
        )
        after, components = self._evaluate_assignment(
            user_by_rb, object_by_rb, q, arrays
        )
        user_counts = np.bincount(
            user_by_rb, minlength=self.config.num_users
        ).astype(np.int64)
        object_counts = np.bincount(
            object_by_rb, minlength=self.config.num_objects
        ).astype(np.int64)
        self._validate_counts(
            user_counts, object_counts, coverage_users, coverage_objects
        )

        M_c = np.zeros((self.config.num_rb, self.config.num_users), dtype=bool)
        M_s = np.zeros((self.config.num_rb, self.config.num_objects), dtype=bool)
        rb_indices = np.arange(self.config.num_rb)
        M_c[rb_indices, user_by_rb] = True
        M_s[rb_indices, object_by_rb] = True
        action = ScheduleAction(M_c=M_c, M_s=M_s)
        action.validate(self.config)

        selected_rho = components["rho_cs"]
        preferred = self.scheduler_config.preferred_correlation_threshold
        assigned_rates = np.zeros(self.config.num_users)
        assigned_raw_rates = np.zeros(self.config.num_users)
        for b, k in enumerate(user_by_rb):
            assigned_raw_rates[k] += arrays["raw_rate_bps"][b, k]
        eta_used = np.zeros(self.config.num_users, dtype=float)
        safe_factor_used = np.zeros(self.config.num_users, dtype=float)
        calibration_sample_count = np.zeros(self.config.num_users, dtype=np.int64)
        safe_prior_used = np.zeros(self.config.num_users, dtype=bool)
        for user in range(self.config.num_users):
            count_index = self._count_index(int(user_counts[user]))
            eta_used[user] = self.hbf_realizability_factor[user, count_index]
            assigned_rates[user] = assigned_raw_rates[user] * eta_used[user]
            (
                safe_factor_used[user],
                calibration_sample_count[user],
                safe_prior_used[user],
            ) = self.safe_factor(user, int(user_counts[user]))
        assigned_service = float(self.config.data_time) * assigned_rates
        remaining_deficit = np.maximum(target - assigned_rates, 0.0)
        predicted_infeasible = (
            remaining_deficit > self.scheduler_config.numerical_tolerance
        )
        reference_result = self.last_reference_result
        if reference_result is None:
            reference_indices = np.full(
                (self.config.num_users, self.scheduler_config.max_rbs_per_user),
                -1,
                dtype=np.int64,
            )
            reference_counts = np.zeros(self.config.num_users, dtype=np.int64)
            calibration_ready = calibration_sample_count >= self.qos_config.safe_min_samples
            cold_start_active = ~calibration_ready
            cold_start_mode = self.qos_config.safe_reference_cold_start_mode
            prior_source = str(self.calibration_source.get("source", ""))
            prior_split_hash = str(self.calibration_source.get("split_hash", ""))
        else:
            reference_indices = reference_result.user_rb_indices.copy()
            reference_counts = reference_result.user_rb_counts.copy()
            safe_factor_used = reference_result.safe_factor_used.copy()
            calibration_sample_count = (
                reference_result.calibration_sample_count.copy()
            )
            calibration_ready = reference_result.calibration_ready.copy()
            cold_start_active = reference_result.cold_start_active.copy()
            cold_start_mode = reference_result.cold_start_mode
            prior_source = reference_result.prior_source
            prior_split_hash = reference_result.prior_split_hash
        reasons = self._predicted_infeasibility_reasons(
            target,
            reference_safe,
            remaining_deficit,
            user_counts,
            arrays,
            active_threshold,
        )
        arrival_rate = (
            np.asarray(self.config.traffic_arrival_lambda, dtype=float)
            * float(self.config.packet_size_bits)
        )
        predicted_classes = tuple(
            classify_feasibility(
                reference_safe[user],
                arrival_rate[user],
                self.qos_config.absolute_target_bps,
            )
            for user in range(self.config.num_users)
        )
        initial_deficit_sum = float(np.sum(target))
        closure_rate = (
            1.0
            if initial_deficit_sum <= self.qos_config.epsilon_bps
            else float(
                np.clip(
                    1.0 - np.sum(remaining_deficit) / initial_deficit_sum,
                    0.0,
                    1.0,
                )
            )
        )
        predicted_closure = np.minimum(
            assigned_rates / (target + self.qos_config.epsilon_bps), 1.0
        )
        assigned_indices = np.full(
            (self.config.num_users, self.scheduler_config.max_rbs_per_user),
            -1,
            dtype=np.int64,
        )
        assigned_objects = np.full_like(assigned_indices, -1)
        for user in range(self.config.num_users):
            selected = np.flatnonzero(user_by_rb == user)
            assigned_indices[user, : selected.size] = selected
            assigned_objects[user, : selected.size] = object_by_rb[selected]
        power_audit = self.reference_power_audit
        self.last_diagnostics = JointSchedulerDiagnostics(
            selected_users=user_by_rb.copy(),
            selected_objects=object_by_rb.copy(),
            per_user_rb_counts=user_counts,
            per_object_rb_counts=object_counts,
            rate_proxy_bps=arrays["rate_bps"].copy(),
            raw_rate_proxy_bps=arrays["raw_rate_bps"].copy(),
            predicted_service_bits=arrays["predicted_service_bits"].copy(),
            assigned_predicted_rate_bps=assigned_rates,
            assigned_raw_predicted_rate_bps=assigned_raw_rates,
            assigned_predicted_service_bits=assigned_service,
            assigned_rb_indices=assigned_indices,
            assigned_sensing_object_indices=assigned_objects,
            reference_rate_upper_bps=reference_upper.copy(),
            reference_rate_safe_bps=reference_safe.copy(),
            reference_rate_predecision_frozen_bps=reference_safe.copy(),
            reference_user_rb_indices=reference_indices,
            reference_user_rb_counts=reference_counts,
            rate_target_bps=target.copy(),
            initial_qos_deficit_bps=target.copy(),
            remaining_qos_deficit_bps=remaining_deficit,
            predicted_qos_infeasible=predicted_infeasible,
            predicted_qos_infeasibility_reasons=reasons,
            predicted_traffic_feasibility_class=predicted_classes,
            predicted_qos_deficit_closure=predicted_closure,
            predicted_qos_deficit_closure_rate=closure_rate,
            actual_hbf_rate_bps=np.zeros(self.config.num_users),
            actual_over_raw_ratio=np.full(self.config.num_users, np.nan),
            actual_over_calibrated_ratio=np.full(self.config.num_users, np.nan),
            actual_qos_deficit_bps=target.copy(),
            actual_qos_satisfaction=np.zeros(self.config.num_users),
            active_user_violation=np.zeros(self.config.num_users),
            eta_hbf_used=eta_used,
            safe_factor_used=safe_factor_used,
            calibration_sample_count=calibration_sample_count,
            raw_rate_bin=np.full(self.config.num_users, -1, dtype=np.int64),
            hbf_realizability_factor_before=self.hbf_realizability_factor.copy(),
            hbf_realizability_factor_after=self.hbf_realizability_factor.copy(),
            safe_residual_sample_counts=self.safe_residual_sample_counts.copy(),
            calibration_ratio_raw=np.full(self.config.num_users, np.nan),
            calibration_ratio_clipped=np.full(self.config.num_users, np.nan),
            calibration_update_mask=np.zeros_like(
                self.hbf_realizability_factor, dtype=bool
            ),
            calibration_transition_valid=False,
            queue_before_bits=q.copy(),
            queue_remaining_bits=np.maximum(q - assigned_service, 0.0),
            communication_service_age_before=self.communication_service_age.copy(),
            sensing_service_age_before=self.sensing_service_age.copy(),
            selected_queue_relief=components["queue_relief"],
            selected_qos_relief=components["qos_relief"],
            selected_rate_quality=components["rate_quality"],
            selected_violation=components["violation"],
            selected_communication_age=components["communication_age"],
            selected_communication_gap_cost=components["communication_gap_cost"],
            selected_sensing_quality=components["sensing_quality"],
            selected_sensing_need=components["sensing_need"],
            selected_sensing_gap_cost=components["sensing_gap_cost"],
            selected_sensing_count_penalty=components["sensing_count_penalty"],
            selected_rho_cs=selected_rho,
            selected_joint_score=components["joint_score"],
            assignment_stage_sequence=tuple(assignment_stage_sequence),
            rho_cs_quantiles=np.quantile(
                selected_rho, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
            ),
            active_correlation_threshold=float(active_threshold),
            threshold_relaxation_count=int(threshold_index),
            pairs_admitted_after_relaxation=int(
                np.sum(selected_rho > preferred + self.scheduler_config.numerical_tolerance)
            ),
            objective_before_local_improvement=float(before),
            objective_after_local_improvement=float(after),
            local_improvement_count=int(improvements),
            communication_coverage_fallback=communication_fallback,
            sensing_coverage_fallback=sensing_fallback,
            scheduler_config_hash=self.scheduler_config_hash,
            qos_config_hash=self.qos_config.checksum(),
            reference_power_mode=str(power_audit["reference_power_mode"]),
            active_rb_count=int(power_audit["active_rb_count"]),
            total_power_budget=float(power_audit["total_power_budget"]),
            P_reference_per_rb=float(power_audit["P_reference_per_rb"]),
            calibration_ready=calibration_ready,
            cold_start_active=cold_start_active,
            cold_start_mode=cold_start_mode,
            prior_source=prior_source,
            prior_split_hash=prior_split_hash,
        )
        return action

    def compute_reference_rates(
        self,
        csi: CSISummaryFeatures,
        q_buf: Any,
        rate_violation: Any,
        sensing_history: Any,
    ) -> ReferenceRateProxyResult:
        """Compute legal per-user references with six cheap proxy schedules."""

        csi.validate(self.config)
        raw_rate, _, _ = compute_comm_proxy(
            csi,
            self.config,
            reference_power_mode=self.scheduler_config.reference_power_mode,
            active_rb_count=self.config.num_rb,
        )
        max_count_index = self.scheduler_config.max_rbs_per_user - 1
        calibrated_max_count = (
            raw_rate * self.hbf_realizability_factor[None, :, max_count_index]
        )
        upper_rates = np.zeros(self.config.num_users, dtype=float)
        safe_rates = np.zeros(self.config.num_users, dtype=float)
        rb_indices = np.full(
            (self.config.num_users, self.scheduler_config.max_rbs_per_user),
            -1,
            dtype=np.int64,
        )
        rb_counts = np.zeros(self.config.num_users, dtype=np.int64)
        user_assignments = np.zeros(
            (self.config.num_users, self.config.num_rb), dtype=np.int64
        )
        object_assignments = np.zeros_like(user_assignments)
        thresholds = np.zeros(self.config.num_users, dtype=float)
        eta_used = np.zeros(self.config.num_users, dtype=float)
        safe_used = np.zeros(self.config.num_users, dtype=float)
        sample_counts = np.zeros(self.config.num_users, dtype=np.int64)
        prior_used = np.zeros(self.config.num_users, dtype=bool)
        previous_diagnostics = self.last_diagnostics
        previous_reference = self.last_reference_result
        self.last_reference_result = None
        try:
            for user in range(self.config.num_users):
                target = np.zeros(self.config.num_users, dtype=float)
                strongest = np.sort(calibrated_max_count[:, user])[
                    -self.scheduler_config.max_rbs_per_user :
                ]
                target[user] = float(np.sum(strongest)) + self.qos_config.epsilon_bps
                action = self.schedule(
                    csi,
                    q_buf,
                    rate_violation,
                    sensing_history,
                    rate_target=target,
                    reference_rate_safe=np.zeros(self.config.num_users),
                    reference_rate_upper=np.zeros(self.config.num_users),
                )
                diagnostics = self.last_diagnostics
                if diagnostics is None:
                    raise RuntimeError("reference proxy schedule produced no diagnostics")
                selected = np.flatnonzero(action.M_c[:, user]).astype(np.int64)
                count = min(selected.size, self.scheduler_config.max_rbs_per_user)
                rb_indices[user, :count] = selected[:count]
                rb_counts[user] = count
                count_index = self._count_index(count)
                eta_used[user] = self.hbf_realizability_factor[user, count_index]
                upper_rates[user] = float(np.sum(raw_rate[selected, user]))
                safe_used[user], sample_counts[user], prior_used[user] = (
                    self.safe_factor(user, count)
                )
                safe_rates[user] = upper_rates[user] * safe_used[user]
                user_assignments[user] = diagnostics.selected_users
                object_assignments[user] = diagnostics.selected_objects
                thresholds[user] = diagnostics.active_correlation_threshold
        finally:
            self.last_diagnostics = previous_diagnostics
            self.last_reference_result = previous_reference
        power_audit = self.reference_power_audit
        calibration_ready = sample_counts >= self.qos_config.safe_min_samples
        cold_start_active = ~calibration_ready
        result = ReferenceRateProxyResult(
            upper_rate_bps=upper_rates,
            safe_rate_bps=safe_rates,
            user_rb_indices=rb_indices,
            user_rb_counts=rb_counts,
            user_by_rb=user_assignments,
            object_by_rb=object_assignments,
            active_correlation_thresholds=thresholds,
            eta_hbf_used=eta_used,
            safe_factor_used=safe_used,
            calibration_sample_count=sample_counts,
            safe_prior_used=prior_used,
            raw_rate_bin=np.full(self.config.num_users, -1, dtype=np.int64),
            reference_power_mode=str(power_audit["reference_power_mode"]),
            active_rb_count=int(power_audit["active_rb_count"]),
            total_power_budget=float(power_audit["total_power_budget"]),
            P_reference_per_rb=float(power_audit["P_reference_per_rb"]),
            calibration_ready=calibration_ready,
            cold_start_active=cold_start_active,
            cold_start_mode=self.qos_config.safe_reference_cold_start_mode,
            prior_source=str(self.calibration_source.get("source", "")),
            prior_split_hash=str(self.calibration_source.get("split_hash", "")),
        )
        result.validate(self.config, self.scheduler_config.max_rbs_per_user)
        self.last_reference_result = result
        return result

    def _predicted_infeasibility_reasons(
        self,
        target: np.ndarray,
        reference: np.ndarray,
        remaining_deficit: np.ndarray,
        user_counts: np.ndarray,
        arrays: dict[str, Any],
        active_threshold: float,
    ) -> tuple[str, ...]:
        reasons = []
        tolerance = self.scheduler_config.numerical_tolerance
        rho = np.asarray(arrays["rho_cs"])
        for user in range(self.config.num_users):
            if remaining_deficit[user] <= tolerance:
                reasons.append("")
                continue
            user_reasons = ["rb_exhaustion"]
            if user_counts[user] >= self.scheduler_config.max_rbs_per_user:
                user_reasons.append("user_cap")
            if reference[user] + tolerance < target[user]:
                user_reasons.append("low_calibrated_achievable_rate")
            legal_pair_exists = bool(
                np.any(rho[:, user, :] <= active_threshold + tolerance)
            )
            if not legal_pair_exists:
                user_reasons.extend(["correlation_restriction", "no_legal_pair"])
            reasons.append(",".join(user_reasons))
        return tuple(reasons)

    def observe_outcome(
        self,
        schedule: ScheduleAction,
        *,
        actual_hbf_rate: Any,
        actual_served_bits: Any,
        active_rate_violation: Any,
        transition_valid: bool = True,
    ) -> None:
        schedule.validate(self.config)
        rate = np.maximum(
            _vector(actual_hbf_rate, self.config.num_users, "actual_hbf_rate"), 0.0
        )
        served = np.maximum(
            _vector(actual_served_bits, self.config.num_users, "actual_served_bits"),
            0.0,
        )
        violation = np.maximum(
            _vector(
                active_rate_violation,
                self.config.num_users,
                "active_rate_violation",
            ),
            0.0,
        )
        assigned_users = np.any(schedule.M_c, axis=0)
        diagnostics = self.last_diagnostics
        raw_ratio = np.full(self.config.num_users, np.nan)
        calibrated_ratio = np.full(self.config.num_users, np.nan)
        clipped_ratio = np.full(self.config.num_users, np.nan)
        calibration_mask = np.zeros_like(
            self.hbf_realizability_factor, dtype=bool
        )
        factor_before = self.hbf_realizability_factor.copy()
        if diagnostics is not None:
            predicted_raw = np.asarray(
                diagnostics.assigned_raw_predicted_rate_bps, dtype=float
            )
            predicted_calibrated = np.asarray(
                diagnostics.assigned_predicted_rate_bps, dtype=float
            )
            ratio_mask = assigned_users & (
                predicted_raw > self.qos_config.epsilon_bps
            )
            raw_ratio[ratio_mask] = rate[ratio_mask] / (
                predicted_raw[ratio_mask] + self.qos_config.epsilon_bps
            )
            calibrated_mask = assigned_users & (
                predicted_calibrated > self.qos_config.epsilon_bps
            )
            calibrated_ratio[calibrated_mask] = rate[calibrated_mask] / (
                predicted_calibrated[calibrated_mask]
                + self.qos_config.epsilon_bps
            )
            clipped_ratio[ratio_mask] = np.clip(
                raw_ratio[ratio_mask],
                self.qos_config.hbf_ratio_min,
                self.qos_config.hbf_ratio_max,
            )
            beta = self.qos_config.hbf_calibration_beta
            if bool(transition_valid):
                assigned_counts = np.sum(schedule.M_c, axis=0).astype(np.int64)
                for user in np.flatnonzero(ratio_mask):
                    count_index = self._count_index(int(assigned_counts[user]))
                    calibration_mask[user, count_index] = True
                    if np.isfinite(calibrated_ratio[user]):
                        self._append_safe_residual(
                            int(user),
                            count_index,
                            float(raw_ratio[user]),
                        )
                    self.hbf_realizability_factor[user, count_index] = (
                        (1.0 - beta)
                        * self.hbf_realizability_factor[user, count_index]
                        + beta * clipped_ratio[user]
                    )
                    self.hbf_calibration_sample_counts[user, count_index] += 1
            diagnostics.hbf_realizability_factor_before = factor_before
            diagnostics.hbf_realizability_factor_after = (
                self.hbf_realizability_factor.copy()
            )
            diagnostics.actual_hbf_rate_bps = rate.copy()
            diagnostics.actual_over_raw_ratio = raw_ratio.copy()
            diagnostics.actual_over_calibrated_ratio = calibrated_ratio.copy()
            diagnostics.actual_qos_deficit_bps = np.maximum(
                diagnostics.rate_target_bps - rate, 0.0
            )
            diagnostics.actual_qos_satisfaction = np.minimum(
                rate
                / (
                    diagnostics.rate_target_bps
                    + self.qos_config.epsilon_bps
                ),
                1.0,
            )
            diagnostics.active_user_violation = violation.copy()
            diagnostics.safe_residual_sample_counts = (
                self.safe_residual_sample_counts.copy()
            )
            diagnostics.calibration_ratio_raw = raw_ratio
            diagnostics.calibration_ratio_clipped = clipped_ratio
            diagnostics.calibration_update_mask = calibration_mask
            diagnostics.calibration_transition_valid = bool(transition_valid)
        actual_service = (served > self.config.epsilon) | (rate > self.config.epsilon)
        self.communication_service_age = np.where(
            assigned_users & actual_service,
            0.0,
            self.communication_service_age + 1.0,
        )
        assigned_objects = np.any(schedule.M_s, axis=0)
        self.sensing_service_age = np.where(
            assigned_objects, 0.0, self.sensing_service_age + 1.0
        )
        self.prior_actual_hbf_rate = rate.copy()
        self.prior_actual_hbf_service = served.copy()
        self.prior_active_rate_violation = violation.copy()

    def _score_arrays(
        self,
        csi: CSISummaryFeatures,
        queue: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
        rate_target: np.ndarray,
    ) -> dict[str, np.ndarray | float]:
        raw_rate_bps, _, _ = compute_comm_proxy(
            csi,
            self.config,
            reference_power_mode=self.scheduler_config.reference_power_mode,
            active_rb_count=self.config.num_rb,
        )
        rate_bps_by_count = (
            raw_rate_bps[:, :, None] * self.hbf_realizability_factor[None, :, :]
        )
        rate_bps = rate_bps_by_count[:, :, 0]
        service_bits = float(self.config.data_time) * rate_bps
        service_bits_by_count = float(self.config.data_time) * rate_bps_by_count
        rate_denominator = (
            np.max(rate_bps_by_count, axis=1, keepdims=True)
            + self.qos_config.epsilon_bps
        )
        normalized_rate_by_count = np.clip(
            rate_bps_by_count / rate_denominator, 0.0, 1.0
        )
        normalized_rate = normalized_rate_by_count[:, :, 0]
        sensing_quality = compute_sensing_proxy(csi, self.config.epsilon)
        rho = compute_comm_sensing_correlation(csi, self.config)
        violation = _normalize_nonnegative(
            np.maximum(rate_violation, self.prior_active_rate_violation)
        )
        communication_age = _normalize_nonnegative(self.communication_service_age)
        history_need = np.max(sensing_history, initial=0.0) - sensing_history
        sensing_need = _normalize_nonnegative(
            history_need + self.sensing_service_age
        )
        communication_gap = np.zeros_like(rate_bps)
        sensing_gap = np.zeros_like(sensing_quality)
        if csi.pre_gap_comm is not None:
            communication_gap = gap_cost_from_features(csi.pre_gap_comm).T
        if csi.pre_gap_sense is not None:
            sensing_gap = gap_cost_from_features(csi.pre_gap_sense).T
        configured_reference = self.scheduler_config.queue_reference_bits
        queue_reference = (
            configured_reference
            if configured_reference > 0.0
            else max(
                float(np.max(queue, initial=0.0)),
                float(np.max(service_bits, initial=0.0)),
                1.0,
            )
        )
        return {
            "rate_bps": rate_bps,
            "rate_bps_by_count": rate_bps_by_count,
            "raw_rate_bps": raw_rate_bps,
            "predicted_service_bits": service_bits,
            "predicted_service_bits_by_count": service_bits_by_count,
            "normalized_rate": normalized_rate,
            "normalized_rate_by_count": normalized_rate_by_count,
            "sensing_quality": sensing_quality,
            "rho_cs": rho,
            "violation": violation,
            "communication_age": communication_age,
            "sensing_need": sensing_need,
            "communication_gap": np.clip(communication_gap, 0.0, 1.0),
            "sensing_gap": np.clip(sensing_gap, 0.0, 1.0),
            "queue_reference_bits": float(queue_reference),
            "rate_target_bps": np.asarray(rate_target, dtype=float).copy(),
        }

    def _coverage_users(
        self, queue: np.ndarray, arrays: dict[str, Any]
    ) -> tuple[list[int], bool]:
        arrivals = np.asarray(self.config.traffic_arrival_lambda, dtype=float)
        traffic_bearing = np.flatnonzero(
            (arrivals > self.config.epsilon) | (queue > self.config.epsilon)
        ).tolist()
        if not traffic_bearing:
            traffic_bearing = list(range(self.config.num_users))
        fallback = len(traffic_bearing) > self.config.num_rb
        if fallback:
            urgency = (
                _normalize_nonnegative(queue)
                + np.asarray(arrays["violation"])
                + np.asarray(arrays["communication_age"])
            )
            traffic_bearing = sorted(
                traffic_bearing, key=lambda k: (-urgency[k], k)
            )[: self.config.num_rb]
        return traffic_bearing, fallback

    def _coverage_objects(self, arrays: dict[str, Any]) -> tuple[list[int], bool]:
        objects = list(range(self.config.num_objects))
        fallback = len(objects) > self.config.num_rb
        if fallback:
            need = np.asarray(arrays["sensing_need"])
            objects = sorted(objects, key=lambda u: (-need[u], u))[
                : self.config.num_rb
            ]
        return objects, fallback

    def _component(
        self,
        rb: int,
        user: int,
        sensing_object: int,
        queue_remaining: np.ndarray,
        rate_assigned: np.ndarray,
        object_counts: np.ndarray,
        arrays: dict[str, Any],
        user_counts: np.ndarray | None = None,
    ) -> dict[str, float]:
        settings = self.scheduler_config
        next_count = 1 if user_counts is None else int(user_counts[user]) + 1
        count_index = self._count_index(next_count)
        predicted_service = arrays["predicted_service_bits_by_count"][
            rb, user, count_index
        ]
        predicted_rate = arrays["rate_bps_by_count"][rb, user, count_index]
        queue_relief = min(
            queue_remaining[user], predicted_service
        ) / arrays["queue_reference_bits"]
        qos_deficit = max(
            arrays["rate_target_bps"][user] - rate_assigned[user], 0.0
        )
        qos_relief = min(qos_deficit, predicted_rate) / (
            arrays["rate_target_bps"][user] + self.qos_config.epsilon_bps
        )
        rate_quality = arrays["normalized_rate_by_count"][rb, user, count_index]
        violation = arrays["violation"][user]
        communication_age = arrays["communication_age"][user]
        communication_gap = arrays["communication_gap"][rb, user]
        sensing_quality = arrays["sensing_quality"][rb, sensing_object]
        sensing_need = arrays["sensing_need"][sensing_object]
        sensing_gap = arrays["sensing_gap"][rb, sensing_object]
        count_penalty = settings.sensing_count_penalty * object_counts[sensing_object]
        rho = arrays["rho_cs"][rb, user, sensing_object]
        communication_score = (
            self.qos_config.queue_weight * queue_relief
            + self.qos_config.qos_relief_weight * qos_relief
            + self.qos_config.rate_weight * rate_quality
            + self.qos_config.previous_violation_weight * violation
            + self.qos_config.service_age_weight * communication_age
            - settings.communication_gap_weight * communication_gap
        )
        sensing_score = (
            settings.sensing_quality_weight * sensing_quality
            + settings.sensing_need_weight * sensing_need
            - settings.sensing_gap_weight * sensing_gap
            - count_penalty
        )
        joint_score = (
            settings.communication_weight * communication_score
            + settings.sensing_weight * sensing_score
            + settings.orthogonality_weight * (1.0 - rho)
        )
        return {
            "queue_relief": float(queue_relief),
            "qos_relief": float(qos_relief),
            "rate_quality": float(rate_quality),
            "violation": float(violation),
            "communication_age": float(communication_age),
            "communication_gap_cost": float(communication_gap),
            "sensing_quality": float(sensing_quality),
            "sensing_need": float(sensing_need),
            "sensing_gap_cost": float(sensing_gap),
            "sensing_count_penalty": float(count_penalty),
            "rho_cs": float(rho),
            "joint_score": float(joint_score),
        }

    def _best_with_relaxation(
        self,
        candidates: list[tuple[int, int, int]],
        arrays: dict[str, Any],
        queue_remaining: np.ndarray,
        rate_assigned: np.ndarray,
        user_counts: np.ndarray,
        object_counts: np.ndarray,
        threshold_index: int,
        *,
        prefer_uncovered_object: bool = False,
    ) -> tuple[tuple[int, int, int], int]:
        thresholds = self.scheduler_config.correlation_relaxation_thresholds
        for index in range(threshold_index, len(thresholds)):
            threshold = thresholds[index]
            scored = []
            for rb, user, sensing_object in candidates:
                component = self._component(
                    rb,
                    user,
                    sensing_object,
                    queue_remaining,
                    rate_assigned,
                    object_counts,
                    arrays,
                    user_counts,
                )
                if component["rho_cs"] > threshold + self.scheduler_config.numerical_tolerance:
                    continue
                key = (
                    component["joint_score"],
                    component["qos_relief"],
                    int(prefer_uncovered_object and object_counts[sensing_object] == 0),
                    -int(user_counts[user]),
                    -int(object_counts[sensing_object]),
                    float(queue_remaining[user]),
                    float(self.communication_service_age[user]),
                    float(self.sensing_service_age[sensing_object]),
                    -component["rho_cs"],
                    -rb,
                    -user,
                    -sensing_object,
                )
                scored.append((key, (rb, user, sensing_object)))
            if scored:
                return max(scored, key=lambda item: item[0])[1], index
        raise RuntimeError("joint scheduler found no feasible pair after threshold relaxation")

    def _assign(
        self,
        choice: tuple[int, int, int],
        user_by_rb: np.ndarray,
        object_by_rb: np.ndarray,
        user_counts: np.ndarray,
        object_counts: np.ndarray,
        queue_remaining: np.ndarray,
        rate_assigned: np.ndarray,
        arrays: dict[str, Any],
    ) -> None:
        rb, user, sensing_object = choice
        if user_by_rb[rb] >= 0:
            raise RuntimeError("attempted to assign an RB twice")
        next_count = int(user_counts[user]) + 1
        count_index = self._count_index(next_count)
        user_by_rb[rb] = user
        object_by_rb[rb] = sensing_object
        user_counts[user] += 1
        object_counts[sensing_object] += 1
        queue_remaining[user] = max(
            queue_remaining[user]
            - arrays["predicted_service_bits_by_count"][rb, user, count_index],
            0.0,
        )
        rate_assigned[user] += arrays["rate_bps_by_count"][
            rb, user, count_index
        ]

    def _evaluate_assignment(
        self,
        user_by_rb: np.ndarray,
        object_by_rb: np.ndarray,
        initial_queue: np.ndarray,
        arrays: dict[str, Any],
    ) -> tuple[float, dict[str, np.ndarray]]:
        queue_remaining = initial_queue.copy()
        rate_assigned = np.zeros(self.config.num_users, dtype=float)
        user_counts = np.zeros(self.config.num_users, dtype=np.int64)
        object_counts = np.zeros(self.config.num_objects, dtype=np.int64)
        names = (
            "queue_relief",
            "qos_relief",
            "rate_quality",
            "violation",
            "communication_age",
            "communication_gap_cost",
            "sensing_quality",
            "sensing_need",
            "sensing_gap_cost",
            "sensing_count_penalty",
            "rho_cs",
            "joint_score",
        )
        values = {name: np.zeros(self.config.num_rb) for name in names}
        for rb in range(self.config.num_rb):
            user = int(user_by_rb[rb])
            sensing_object = int(object_by_rb[rb])
            component = self._component(
                rb,
                user,
                sensing_object,
                queue_remaining,
                rate_assigned,
                object_counts,
                arrays,
                user_counts,
            )
            for name in names:
                values[name][rb] = component[name]
            object_counts[sensing_object] += 1
            count_index = self._count_index(int(user_counts[user]) + 1)
            queue_remaining[user] = max(
                queue_remaining[user]
                - arrays["predicted_service_bits_by_count"][
                    rb, user, count_index
                ],
                0.0,
            )
            rate_assigned[user] += arrays["rate_bps_by_count"][
                rb, user, count_index
            ]
            user_counts[user] += 1
        values["queue_remaining"] = queue_remaining
        values["rate_assigned"] = rate_assigned
        values["qos_deficit"] = np.maximum(
            arrays["rate_target_bps"] - rate_assigned, 0.0
        )
        return float(np.sum(values["joint_score"])), values

    def repair_and_improve(
        self,
        user_by_rb: np.ndarray,
        object_by_rb: np.ndarray,
        initial_queue: np.ndarray,
        arrays: dict[str, Any],
        active_threshold: float,
        coverage_users: list[int],
        coverage_objects: list[int],
    ) -> tuple[np.ndarray, np.ndarray, int]:
        users = user_by_rb.copy()
        objects = object_by_rb.copy()
        objective, _ = self._evaluate_assignment(users, objects, initial_queue, arrays)
        improvements = 0
        tolerance = self.scheduler_config.numerical_tolerance
        for _ in range(self.scheduler_config.local_improvement_iterations):
            best_objective = objective
            best_users = None
            best_objects = None

            def consider(candidate_users: np.ndarray, candidate_objects: np.ndarray) -> None:
                nonlocal best_objective, best_users, best_objects
                if np.any(
                    arrays["rho_cs"][
                        np.arange(self.config.num_rb), candidate_users, candidate_objects
                    ]
                    > active_threshold + tolerance
                ):
                    return
                user_counts = np.bincount(
                    candidate_users, minlength=self.config.num_users
                )
                object_counts = np.bincount(
                    candidate_objects, minlength=self.config.num_objects
                )
                if not self._counts_valid(
                    user_counts,
                    object_counts,
                    coverage_users,
                    coverage_objects,
                ):
                    return
                candidate_objective, _ = self._evaluate_assignment(
                    candidate_users, candidate_objects, initial_queue, arrays
                )
                if candidate_objective > best_objective + tolerance:
                    best_objective = candidate_objective
                    best_users = candidate_users.copy()
                    best_objects = candidate_objects.copy()

            for rb in range(self.config.num_rb):
                for user in range(self.config.num_users):
                    for sensing_object in range(self.config.num_objects):
                        if users[rb] == user and objects[rb] == sensing_object:
                            continue
                        candidate_users = users.copy()
                        candidate_objects = objects.copy()
                        candidate_users[rb] = user
                        candidate_objects[rb] = sensing_object
                        consider(candidate_users, candidate_objects)
            for left in range(self.config.num_rb):
                for right in range(left + 1, self.config.num_rb):
                    if users[left] != users[right]:
                        candidate_users = users.copy()
                        candidate_users[left], candidate_users[right] = (
                            candidate_users[right],
                            candidate_users[left],
                        )
                        consider(candidate_users, objects)
                    if objects[left] != objects[right]:
                        candidate_objects = objects.copy()
                        candidate_objects[left], candidate_objects[right] = (
                            candidate_objects[right],
                            candidate_objects[left],
                        )
                        consider(users, candidate_objects)
            if best_users is None or best_objects is None:
                break
            users, objects = best_users, best_objects
            objective = best_objective
            improvements += 1
        return users, objects, improvements

    def _counts_valid(
        self,
        user_counts: np.ndarray,
        object_counts: np.ndarray,
        coverage_users: list[int],
        coverage_objects: list[int],
    ) -> bool:
        return bool(
            np.all(user_counts <= self.scheduler_config.max_rbs_per_user)
            and np.all(object_counts <= self.scheduler_config.max_rbs_per_object)
            and all(user_counts[user] >= 1 for user in coverage_users)
            and all(object_counts[obj] >= 1 for obj in coverage_objects)
        )

    def _validate_counts(
        self,
        user_counts: np.ndarray,
        object_counts: np.ndarray,
        coverage_users: list[int],
        coverage_objects: list[int],
    ) -> None:
        if not self._counts_valid(
            user_counts, object_counts, coverage_users, coverage_objects
        ):
            raise RuntimeError("joint scheduler failed coverage/cap repair")
        if np.sum(user_counts) != self.config.num_rb or np.sum(object_counts) != self.config.num_rb:
            raise RuntimeError("joint scheduler did not assign every RB exactly once")


def default_heuristic_scheduler(config: SystemConfig):
    if config.port_position_mode == "continuous":
        return QueueAwareOrthogonalJointScheduler(config)
    return HeuristicCSIAwareScheduler(config)
