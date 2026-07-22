from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import numpy as np

from core.types import ChannelBatch, FDResult, ScheduleAction
from solvers.hbf_hardware import HBFAnalogParameters


A0_MODE = "current_channel_aware_compact_factor_fit"
A1_MODE = "full_covariance_energy_aware_fit"
A2_MODE = "projection_aware_sensing_robust_fit"
A3_MODE = "m4_informed_analog_refinement"
ANALOG_ALGORITHM_HASH_SCHEMA = "analog_mode_specific_v1"
ANALOG_PHYSICAL_STATE_HASH_SCHEMA = "analog_physical_state_v1"
FROZEN_A2_ANALOG_ALGORITHM_HASH = (
    "50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9"
)


@dataclass(frozen=True)
class AnalogDesignConfig:
    mode: str = A0_MODE
    alpha_comm: float = 1.0
    alpha_sense: float = 1.0
    lambda_projection_sense: float = 0.0
    lambda_projection_comm: float = 0.0
    lambda_softmin: float = 0.0
    beta: float = 12.0
    analog_iteration_count: int = 4
    robust_reweight_iterations: int = 2
    a3_outer_iterations: int = 3
    random_seed: int = 1
    pseudoinverse_rcond: float = 1.0e-10
    covariance_eigenvalue_absolute_tolerance: float = 1.0e-14
    covariance_eigenvalue_relative_tolerance: float = 1.0e-12
    epsilon: float = 1.0e-15
    hardware_regularization: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in {A0_MODE, A1_MODE, A2_MODE, A3_MODE}:
            raise ValueError(f"unknown analog algorithm mode: {self.mode}")
        for name in (
            "alpha_comm",
            "alpha_sense",
            "lambda_projection_sense",
            "lambda_projection_comm",
            "lambda_softmin",
            "beta",
            "pseudoinverse_rcond",
            "covariance_eigenvalue_absolute_tolerance",
            "covariance_eigenvalue_relative_tolerance",
            "epsilon",
            "hardware_regularization",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        if self.beta <= 0.0 or self.epsilon <= 0.0:
            raise ValueError("beta and epsilon must be positive")
        for name in (
            "analog_iteration_count",
            "robust_reweight_iterations",
            "a3_outer_iterations",
        ):
            value = int(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)
        if self.a3_outer_iterations > 3:
            raise ValueError("A3 outer iteration count must be at most 3")
        object.__setattr__(self, "random_seed", int(self.random_seed))


def frozen_a2_analog_design_config() -> AnalogDesignConfig:
    config = AnalogDesignConfig(
        mode=A2_MODE,
        alpha_comm=1.0,
        alpha_sense=1.0,
        lambda_projection_sense=1.0,
        lambda_projection_comm=0.5,
        lambda_softmin=0.5,
        beta=12.0,
        analog_iteration_count=6,
        robust_reweight_iterations=2,
        a3_outer_iterations=3,
        random_seed=11,
        pseudoinverse_rcond=1.0e-10,
        covariance_eigenvalue_absolute_tolerance=1.0e-14,
        covariance_eigenvalue_relative_tolerance=1.0e-12,
        epsilon=1.0e-15,
        hardware_regularization=0.0,
    )
    if analog_algorithm_hash(config) != FROZEN_A2_ANALOG_ALGORITHM_HASH:
        raise RuntimeError("frozen A2 algorithm identity changed")
    return config


def active_analog_algorithm_parameters(config: AnalogDesignConfig) -> dict[str, Any]:
    common = {
        "mode": config.mode,
        "analog_iteration_count": config.analog_iteration_count,
        "random_seed": config.random_seed,
    }
    if config.mode == A0_MODE:
        return common
    common.update(
        {
            "alpha_comm": config.alpha_comm,
            "alpha_sense": config.alpha_sense,
            "covariance_eigenvalue_absolute_tolerance": (
                config.covariance_eigenvalue_absolute_tolerance
            ),
            "covariance_eigenvalue_relative_tolerance": (
                config.covariance_eigenvalue_relative_tolerance
            ),
            "epsilon": config.epsilon,
            "hardware_regularization": config.hardware_regularization,
        }
    )
    if config.mode in {A2_MODE, A3_MODE}:
        common.update(
            {
                "lambda_projection_sense": config.lambda_projection_sense,
                "lambda_projection_comm": config.lambda_projection_comm,
                "lambda_softmin": config.lambda_softmin,
                "beta": config.beta,
                "pseudoinverse_rcond": config.pseudoinverse_rcond,
                "robust_reweight_iterations": config.robust_reweight_iterations,
            }
        )
    if config.mode == A3_MODE:
        common["a3_outer_iterations"] = config.a3_outer_iterations
    return common


def analog_algorithm_hash(config: AnalogDesignConfig) -> str:
    payload = {
        "schema": ANALOG_ALGORITHM_HASH_SCHEMA,
        "active_parameters": active_analog_algorithm_parameters(config),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def analog_physical_hashes(
    parameters: HBFAnalogParameters,
    F_RF_by_rb: np.ndarray,
) -> dict[str, str]:
    phase_hash = _array_hash(parameters.phase_rad)
    delay_hash = _array_hash(parameters.delay_s)
    assignment_hash = _array_hash(parameters.group_to_rf)
    tensor_hash = _array_hash(F_RF_by_rb)
    payload = {
        "schema": ANALOG_PHYSICAL_STATE_HASH_SCHEMA,
        "phase_rad_hash": phase_hash,
        "delay_s_hash": delay_hash,
        "group_to_rf_hash": assignment_hash,
    }
    physical_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "analog_physical_state_hash": physical_hash,
        "phase_rad_hash": phase_hash,
        "delay_s_hash": delay_hash,
        "group_to_rf_hash": assignment_hash,
        "F_RF_by_rb_hash": tensor_hash,
    }


def analog_hash_metadata(
    config: AnalogDesignConfig,
    parameters: HBFAnalogParameters,
    F_RF_by_rb: np.ndarray,
) -> dict[str, Any]:
    return {
        "analog_algorithm_mode": config.mode,
        "analog_algorithm_hash": analog_algorithm_hash(config),
        "analog_algorithm_hash_schema": ANALOG_ALGORITHM_HASH_SCHEMA,
        "analog_algorithm_active_parameters": active_analog_algorithm_parameters(config),
        **analog_physical_hashes(parameters, F_RF_by_rb),
    }


def stable_analog_projector(
    F_RF: np.ndarray,
    *,
    rcond: float = 1.0e-10,
) -> tuple[np.ndarray, dict[str, Any]]:
    F = np.asarray(F_RF, dtype=complex)
    if F.ndim != 2:
        raise ValueError("F_RF must be a matrix")
    if not np.all(np.isfinite(F)):
        raise ValueError("F_RF must be finite")
    gram = _hermitian(F.conjugate().T @ F)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    maximum = float(np.max(eigenvalues, initial=0.0))
    tolerance = max(
        float(rcond) * maximum,
        np.finfo(float).eps * max(gram.shape, default=1) * maximum,
    )
    retained = eigenvalues > tolerance
    gram_pinv = np.zeros_like(gram)
    if np.any(retained):
        retained_vectors = eigenvectors[:, retained]
        gram_pinv = (
            retained_vectors
            * (1.0 / eigenvalues[retained])[None, :]
        ) @ retained_vectors.conjugate().T
    projector = _hermitian(F @ gram_pinv @ F.conjugate().T)
    positive = eigenvalues[retained]
    condition = (
        float(np.max(positive) / np.min(positive))
        if positive.size
        else float("inf")
    )
    return projector, {
        "pseudoinverse_rcond": float(rcond),
        "pseudoinverse_absolute_tolerance": float(tolerance),
        "gram_rank": int(np.count_nonzero(retained)),
        "gram_dimension": int(gram.shape[0]),
        "gram_condition_number_retained": condition,
        "projector_hermitian_error": float(
            np.linalg.norm(projector - projector.conjugate().T, "fro")
        ),
        "projector_idempotence_error": float(
            np.linalg.norm(projector @ projector - projector, "fro")
        ),
    }


def fd_covariances_antenna_domain(
    fd_result: FDResult,
) -> tuple[np.ndarray, np.ndarray]:
    if fd_result.C is not None and fd_result.S is not None:
        return (
            np.asarray(fd_result.C, dtype=complex),
            np.asarray(fd_result.S, dtype=complex),
        )
    if (
        fd_result.reduced_bases is None
        or fd_result.C_tilde is None
        or fd_result.S_tilde is None
    ):
        raise ValueError("FDResult has no reconstructable covariance representation")
    bases = [np.asarray(value, dtype=complex) for value in fd_result.reduced_bases]
    b_count = len(bases)
    k_count = len(fd_result.C_tilde[0])
    n_count = bases[0].shape[0]
    communication = np.zeros((k_count, b_count, n_count, n_count), dtype=complex)
    sensing = np.zeros((b_count, n_count, n_count), dtype=complex)
    for b, basis in enumerate(bases):
        for k in range(k_count):
            communication[k, b] = _hermitian(
                basis
                @ np.asarray(fd_result.C_tilde[b][k], dtype=complex)
                @ basis.conjugate().T
            )
        sensing[b] = _hermitian(
            basis
            @ np.asarray(fd_result.S_tilde[b], dtype=complex)
            @ basis.conjugate().T
        )
    return communication, sensing


def compute_analog_subspace_metrics(
    F_RF_by_rb: np.ndarray,
    channel: ChannelBatch,
    fd_result: FDResult,
    schedule: ScheduleAction,
    *,
    sensing_weights: np.ndarray | None = None,
    pseudoinverse_rcond: float = 1.0e-10,
    epsilon: float = 1.0e-15,
) -> dict[str, Any]:
    analog = np.asarray(F_RF_by_rb, dtype=complex)
    if analog.ndim != 3:
        raise ValueError("F_RF_by_rb must have shape [B,N,R]")
    communication, sensing = fd_covariances_antenna_domain(fd_result)
    k_count, b_count = communication.shape[:2]
    u_count = channel.a.shape[0]
    if analog.shape[:2] != (b_count, channel.h.shape[-1]):
        raise ValueError("analog/channel dimensions do not match")
    weights = (
        np.ones((u_count, b_count), dtype=float)
        if sensing_weights is None
        else np.asarray(sensing_weights, dtype=float)
    )
    if weights.shape != (u_count, b_count):
        raise ValueError("sensing_weights must have shape [U,B]")

    rho_comm = np.full((b_count, k_count), np.nan, dtype=float)
    rho_sense = np.full((b_count, u_count), np.nan, dtype=float)
    eta_comm_cov = np.zeros(b_count, dtype=float)
    eta_sense_cov = np.zeros(b_count, dtype=float)
    eta_total_cov = np.zeros(b_count, dtype=float)
    lambda_sense_subspace = np.zeros(b_count, dtype=float)
    lambda_sense_unrestricted = np.zeros(b_count, dtype=float)
    rho_lambda_sense = np.zeros(b_count, dtype=float)
    projector_audits: list[dict[str, Any]] = []
    per_rb: list[dict[str, Any]] = []
    projectors = np.zeros(
        (b_count, analog.shape[1], analog.shape[1]), dtype=complex
    )

    for b in range(b_count):
        projector, projector_audit = stable_analog_projector(
            analog[b], rcond=pseudoinverse_rcond
        )
        projectors[b] = projector
        projector_audits.append(projector_audit)
        for k in np.flatnonzero(schedule.M_c[b]):
            vector = channel.h[int(k), b]
            rho_comm[b, int(k)] = _projection_ratio(vector, projector, epsilon)
        for u in np.flatnonzero(schedule.M_s[b]):
            vector = channel.a[int(u), b]
            rho_sense[b, int(u)] = _projection_ratio(vector, projector, epsilon)

        comm_covariance = _hermitian(np.sum(communication[:, b], axis=0))
        sense_covariance = _hermitian(sensing[b])
        total_covariance = _hermitian(comm_covariance + sense_covariance)
        eta_comm_cov[b] = _covariance_projection_ratio(
            projector, comm_covariance, epsilon
        )
        eta_sense_cov[b] = _covariance_projection_ratio(
            projector, sense_covariance, epsilon
        )
        eta_total_cov[b] = _covariance_projection_ratio(
            projector, total_covariance, epsilon
        )
        sensing_matrix = np.zeros_like(projector)
        for u in np.flatnonzero(schedule.M_s[b]):
            vector = channel.a[int(u), b]
            sensing_matrix += float(weights[int(u), b]) * np.outer(
                vector, vector.conjugate()
            )
        unrestricted = np.linalg.eigvalsh(_hermitian(sensing_matrix))
        lambda_sense_unrestricted[b] = max(
            float(np.max(unrestricted, initial=0.0)), 0.0
        )
        basis = _orthonormal_range(analog[b], pseudoinverse_rcond)
        if basis.shape[1]:
            restricted = np.linalg.eigvalsh(
                _hermitian(basis.conjugate().T @ sensing_matrix @ basis)
            )
            lambda_sense_subspace[b] = max(
                float(np.max(restricted, initial=0.0)), 0.0
            )
        rho_lambda_sense[b] = float(
            np.clip(
                lambda_sense_subspace[b]
                / max(lambda_sense_unrestricted[b], epsilon),
                0.0,
                1.0,
            )
        )
        per_rb.append(
            {
                "rb": int(b),
                **projector_audit,
                "rho_comm": _finite_index_map(rho_comm[b]),
                "rho_sense": _finite_index_map(rho_sense[b]),
                "eta_comm_cov": float(eta_comm_cov[b]),
                "eta_sense_cov": float(eta_sense_cov[b]),
                "eta_total_cov": float(eta_total_cov[b]),
                "lambda_sense_subspace": float(lambda_sense_subspace[b]),
                "lambda_sense_unrestricted": float(
                    lambda_sense_unrestricted[b]
                ),
                "rho_lambda_sense": float(rho_lambda_sense[b]),
            }
        )

    rb_sensing_weight = np.sum(weights.T * schedule.M_s, axis=1)
    aggregate = {
        "rho_comm": _aggregate_metric(rho_comm, None),
        "rho_sense": _aggregate_metric(rho_sense, None),
        "eta_comm_cov": _aggregate_metric(eta_comm_cov, rb_sensing_weight),
        "eta_sense_cov": _aggregate_metric(eta_sense_cov, rb_sensing_weight),
        "eta_total_cov": _aggregate_metric(eta_total_cov, rb_sensing_weight),
        "rho_lambda_sense": _aggregate_metric(
            rho_lambda_sense, rb_sensing_weight
        ),
    }
    return {
        "pseudoinverse_rcond": float(pseudoinverse_rcond),
        "epsilon": float(epsilon),
        "projectors": projectors,
        "projector_audits": projector_audits,
        "rho_comm": rho_comm,
        "rho_sense": rho_sense,
        "eta_comm_cov": eta_comm_cov,
        "eta_sense_cov": eta_sense_cov,
        "eta_total_cov": eta_total_cov,
        "lambda_sense_subspace": lambda_sense_subspace,
        "lambda_sense_unrestricted": lambda_sense_unrestricted,
        "rho_lambda_sense": rho_lambda_sense,
        "per_rb": per_rb,
        "aggregate": aggregate,
    }


def full_significant_psd_factor(
    covariance: np.ndarray,
    *,
    absolute_tolerance: float = 1.0e-14,
    relative_tolerance: float = 1.0e-12,
) -> tuple[np.ndarray, dict[str, Any]]:
    matrix = _hermitian(np.asarray(covariance, dtype=complex))
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    maximum = max(float(np.max(eigenvalues, initial=0.0)), 0.0)
    threshold = max(
        float(absolute_tolerance),
        float(relative_tolerance) * maximum,
        np.finfo(float).eps * max(matrix.shape, default=1) * maximum,
    )
    retained = eigenvalues > threshold
    factor = eigenvectors[:, retained] * np.sqrt(eigenvalues[retained])[None, :]
    return factor, {
        "eigenvalue_threshold": float(threshold),
        "retained_rank": int(np.count_nonzero(retained)),
        "positive_rank": int(np.count_nonzero(eigenvalues > 0.0)),
        "retained_energy": float(np.sum(eigenvalues[retained])),
        "total_positive_energy": float(np.sum(np.maximum(eigenvalues, 0.0))),
        "uses_compact_energy_threshold": False,
    }


def a1_projection_objective(
    F_RF_by_rb: np.ndarray,
    communication_factors: list[np.ndarray],
    sensing_factors: list[np.ndarray],
    config: AnalogDesignConfig,
) -> dict[str, float]:
    analog = np.asarray(F_RF_by_rb, dtype=complex)
    if len(communication_factors) != analog.shape[0] or len(sensing_factors) != analog.shape[0]:
        raise ValueError("A1 factor lists must have one entry per RB")
    comm_loss = 0.0
    sense_loss = 0.0
    for b in range(analog.shape[0]):
        projector, _ = stable_analog_projector(
            analog[b], rcond=config.pseudoinverse_rcond
        )
        comm_loss += _factor_projection_loss(
            projector, communication_factors[b], config.epsilon
        )
        sense_loss += _factor_projection_loss(
            projector, sensing_factors[b], config.epsilon
        )
    weighted_comm = config.alpha_comm * comm_loss
    weighted_sense = config.alpha_sense * sense_loss
    hardware = config.hardware_regularization
    total = weighted_comm + weighted_sense + hardware
    return {
        "a1_communication_projection_loss": float(comm_loss),
        "a1_sensing_projection_loss": float(sense_loss),
        "a1_weighted_communication_component": float(weighted_comm),
        "a1_weighted_sensing_component": float(weighted_sense),
        "hardware_regularization_component": float(hardware),
        "a1_total": float(total),
        "components_dimensionless": True,
    }


def build_a1_covariance_targets(
    fd_result: FDResult,
    config: AnalogDesignConfig,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    communication, sensing = fd_covariances_antenna_domain(fd_result)
    b_count = communication.shape[1]
    comm_factors: list[np.ndarray] = []
    sense_factors: list[np.ndarray] = []
    diagnostics: list[dict[str, Any]] = []
    for b in range(b_count):
        comm_factor, comm_audit = full_significant_psd_factor(
            np.sum(communication[:, b], axis=0),
            absolute_tolerance=config.covariance_eigenvalue_absolute_tolerance,
            relative_tolerance=config.covariance_eigenvalue_relative_tolerance,
        )
        sense_factor, sense_audit = full_significant_psd_factor(
            sensing[b],
            absolute_tolerance=config.covariance_eigenvalue_absolute_tolerance,
            relative_tolerance=config.covariance_eigenvalue_relative_tolerance,
        )
        comm_factors.append(comm_factor)
        sense_factors.append(sense_factor)
        diagnostics.append(
            {"rb": b, "communication": comm_audit, "sensing": sense_audit}
        )
    comm_width = max((value.shape[1] for value in comm_factors), default=0)
    sense_width = max((value.shape[1] for value in sense_factors), default=0)
    n_count = communication.shape[-1]
    target = np.zeros(
        (b_count, n_count, comm_width + sense_width), dtype=complex
    )
    for b, (comm_factor, sense_factor) in enumerate(
        zip(comm_factors, sense_factors)
    ):
        comm_energy = float(np.linalg.norm(comm_factor, "fro") ** 2)
        sense_energy = float(np.linalg.norm(sense_factor, "fro") ** 2)
        if comm_factor.shape[1]:
            target[b, :, : comm_factor.shape[1]] = comm_factor * np.sqrt(
                config.alpha_comm / max(comm_energy, config.epsilon)
            )
        if sense_factor.shape[1]:
            start = comm_width
            target[b, :, start : start + sense_factor.shape[1]] = (
                sense_factor
                * np.sqrt(config.alpha_sense / max(sense_energy, config.epsilon))
            )
    return target, comm_factors, sense_factors, {
        "per_rb": diagnostics,
        "communication_width": comm_width,
        "sensing_width": sense_width,
        "uses_all_numerically_significant_modes": True,
        "uses_compact_99_percent_threshold": False,
    }


def a2_objective_components(
    a1_components: dict[str, Any],
    rho_comm: np.ndarray,
    rho_sense: np.ndarray,
    schedule: ScheduleAction,
    sensing_weights: np.ndarray,
    config: AnalogDesignConfig,
) -> dict[str, Any]:
    comm = np.asarray(rho_comm, dtype=float)
    sense = np.asarray(rho_sense, dtype=float)
    comm_values = comm[schedule.M_c]
    sense_mask = schedule.M_s
    sense_values = sense[sense_mask]
    resolved_weights = np.asarray(sensing_weights, dtype=float).T[sense_mask]
    if comm_values.size:
        projection_comm = float(np.mean(1.0 - np.clip(comm_values, 0.0, 1.0)))
    else:
        projection_comm = 0.0
    if sense_values.size:
        normalized_weights = resolved_weights / max(
            float(np.sum(resolved_weights)), config.epsilon
        )
        projection_sense = float(
            np.sum(normalized_weights * (1.0 - np.clip(sense_values, 0.0, 1.0)))
        )
        softmin = stable_softmin(sense_values, config.beta)
    else:
        projection_sense = 0.0
        softmin = 0.0
    base = float(a1_components["a1_total"])
    sense_component = config.lambda_projection_sense * projection_sense
    comm_component = config.lambda_projection_comm * projection_comm
    softmin_component = -config.lambda_softmin * softmin
    total = base + sense_component + comm_component + softmin_component
    return {
        **a1_components,
        "projection_sense_loss": projection_sense,
        "projection_comm_loss": projection_comm,
        "softmin_sense": float(softmin),
        "weighted_projection_sense_component": float(sense_component),
        "weighted_projection_comm_component": float(comm_component),
        "weighted_softmin_component": float(softmin_component),
        "a2_total": float(total),
        "communication_projection_penalty_active": bool(
            config.lambda_projection_comm > 0.0 and comm_values.size > 0
        ),
        "components_dimensionless": True,
    }


def stable_softmin(values: np.ndarray, beta: float) -> float:
    array = np.asarray(values, dtype=float).reshape(-1)
    if not array.size:
        return 0.0
    scaled = -float(beta) * array
    maximum = float(np.max(scaled))
    return float(-(maximum + np.log(np.sum(np.exp(scaled - maximum)))) / beta)


def softmin_weights(values: np.ndarray, beta: float) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    if not array.size:
        return np.zeros(0, dtype=float)
    scaled = -float(beta) * array
    scaled -= float(np.max(scaled))
    weights = np.exp(scaled)
    return weights / np.sum(weights)


def pure_sensing_subspace_bound(
    metrics: dict[str, Any], total_power_w: float
) -> float:
    values = np.asarray(metrics["lambda_sense_subspace"], dtype=float)
    return float(max(total_power_w, 0.0) * np.max(values, initial=0.0))


def classify_analog_loss(
    metrics: dict[str, Any],
    *,
    fd_sensing: float,
    m4_raw_sensing: float,
    m4_factorized_sensing: float,
    total_power_w: float,
    threshold: float = 0.75,
) -> dict[str, Any]:
    upper = pure_sensing_subspace_bound(metrics, total_power_w)
    analog_upper_retention = upper / max(float(fd_sensing), 1.0e-15)
    digital_efficiency = float(m4_raw_sensing) / max(upper, 1.0e-15)
    factor_efficiency = float(m4_factorized_sensing) / max(
        float(m4_raw_sensing), 1.0e-15
    )
    aggregate = metrics["aggregate"]
    causes: list[str] = []
    if aggregate["rho_lambda_sense"]["p10"] < threshold:
        causes.append("steering/subspace projection")
    if aggregate["eta_sense_cov"]["p10"] < threshold:
        causes.append("FD covariance-energy projection")
    if digital_efficiency < threshold:
        causes.append("communication feasibility cost")
    if factor_efficiency < 0.99:
        causes.append("solver/factorization loss")
    dominant = causes[0] if len(causes) == 1 else "mixed" if causes else "mixed"
    return {
        "analog_subspace_retention_upper": float(analog_upper_retention),
        "analog_subspace_upper_label": (
            "pure_sensing_not_jointly_communication_constrained"
        ),
        "digital_qos_efficiency": float(digital_efficiency),
        "solver_factorization_efficiency": float(factor_efficiency),
        "triggered_causes": causes,
        "dominant_loss": dominant,
        "classification_threshold": float(threshold),
    }


def _factor_projection_loss(
    projector: np.ndarray, factor: np.ndarray, epsilon: float
) -> float:
    target = np.asarray(factor, dtype=complex)
    energy = float(np.linalg.norm(target, "fro") ** 2)
    residual = target - projector @ target
    return float(np.linalg.norm(residual, "fro") ** 2 / max(energy, epsilon))


def _projection_ratio(
    vector: np.ndarray, projector: np.ndarray, epsilon: float
) -> float:
    value = np.asarray(vector, dtype=complex)
    numerator = float(np.real(np.vdot(value, projector @ value)))
    denominator = float(np.real(np.vdot(value, value)))
    return float(np.clip(numerator / max(denominator, epsilon), 0.0, 1.0))


def _covariance_projection_ratio(
    projector: np.ndarray, covariance: np.ndarray, epsilon: float
) -> float:
    numerator = float(np.real(np.trace(projector @ covariance)))
    denominator = float(np.real(np.trace(covariance)))
    if denominator <= epsilon:
        return 0.0
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def _orthonormal_range(matrix: np.ndarray, rcond: float) -> np.ndarray:
    U, singular_values, _ = np.linalg.svd(
        np.asarray(matrix, dtype=complex), full_matrices=False
    )
    maximum = float(np.max(singular_values, initial=0.0))
    threshold = max(
        float(rcond) * maximum,
        np.finfo(float).eps * max(matrix.shape, default=1) * maximum,
    )
    return U[:, singular_values > threshold]


def _aggregate_metric(
    values: np.ndarray, sensing_weights: np.ndarray | None
) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        per_rb = array
    else:
        per_rb = np.asarray(
            [
                np.mean(row[np.isfinite(row)]) if np.any(np.isfinite(row)) else np.nan
                for row in array
            ],
            dtype=float,
        )
    finite = per_rb[np.isfinite(per_rb)]
    if not finite.size:
        return {
            "mean": 0.0,
            "minimum": 0.0,
            "p10": 0.0,
            "sensing_weighted_mean": 0.0,
            "worst_rb_identity": None,
        }
    valid_rb = np.flatnonzero(np.isfinite(per_rb))
    worst_local = int(np.argmin(finite))
    if sensing_weights is None:
        weighted = float(np.mean(finite))
    else:
        weights = np.asarray(sensing_weights, dtype=float)[valid_rb]
        weighted = float(
            np.sum(weights * finite) / max(float(np.sum(weights)), 1.0e-15)
        )
    return {
        "mean": float(np.mean(finite)),
        "minimum": float(np.min(finite)),
        "p10": float(np.quantile(finite, 0.10)),
        "sensing_weighted_mean": weighted,
        "worst_rb_identity": int(valid_rb[worst_local]),
    }


def _finite_index_map(values: np.ndarray) -> dict[str, float]:
    return {
        str(index): float(value)
        for index, value in enumerate(np.asarray(values, dtype=float))
        if np.isfinite(value)
    }


def _array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _hermitian(value: np.ndarray) -> np.ndarray:
    matrix = np.asarray(value, dtype=complex)
    return 0.5 * (matrix + matrix.conjugate().T)
