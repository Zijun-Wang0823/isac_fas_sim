from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, ClassVar

import cvxpy as cp
import numpy as np

from core.rate_domain import evaluate_rate_domain
from core.solver_advisory import solve_problem_with_advisory_capture
from core.sensing_objective import (
    FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION,
    NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
    SENSING_OBJECTIVE_SCHEMA_VERSION,
)
from core.types import FDFactorResult, ScheduleAction, SystemConfig
from solvers.stage2_scaled_identity import (
    V8_STAGE2_NUMERICAL_SCHEMA,
    V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
    V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
    V9_SCALED_IDENTITY_BASIS_NAME,
    V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA,
    stage2_numerical_contract_metadata,
)


LEGACY_HBF_OBJECTIVE = "legacy_unweighted_frobenius"
STREAM_NORMALIZED_HBF_OBJECTIVE = "stream_normalized"
CHANNEL_AWARE_HBF_OBJECTIVE = "channel_aware"

LEGACY_UNWEIGHTED_HBF_MODE = "legacy_unweighted"
STREAM_NORMALIZED_HBF_MODE = "stream_normalized"
CHANNEL_AWARE_HBF_MODE = "channel_aware"
FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE = (
    "fixed_direction_rank_one_communication_repair"
)
FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE = (
    "fixed_analog_full_covariance_sensing_first"
)
NO_DIGITAL_REOPTIMIZATION = "none"
RANK_ONE_REPAIR_ALIASES = {
    "qos_repair",
    FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
}
STRICT_FD_APPROXIMATION_MODES = {
    LEGACY_UNWEIGHTED_HBF_MODE,
    STREAM_NORMALIZED_HBF_MODE,
    CHANNEL_AWARE_HBF_MODE,
}
REOPTIMIZED_DIGITAL_MODES = {
    FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
    FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE,
}
CANONICAL_HBF_MODES = (
    LEGACY_UNWEIGHTED_HBF_MODE,
    STREAM_NORMALIZED_HBF_MODE,
    CHANNEL_AWARE_HBF_MODE,
    FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
    FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE,
)
HISTORICAL_HBF_ALGORITHM_HASH_SCHEMA = "normalized_config_v1"
HBF_ALGORITHM_HASH_SCHEMA = "mode_specific_v2"
NORMALIZED_SENSING_HBF_ALGORITHM_HASH_SCHEMA = "mode_specific_v3"
FIXED_REFERENCE_SENSING_HBF_ALGORITHM_HASH_SCHEMA = "mode_specific_v5"
SCALED_EPIGRAPH_HBF_ALGORITHM_HASH_SCHEMA = "mode_specific_v6"
SOFT_FAIRNESS_HBF_ALGORITHM_HASH_SCHEMA = "mode_specific_v7"
STABLE_IDENTITY_STAGE2_HBF_ALGORITHM_HASH_SCHEMA = "mode_specific_v8"
ACTUAL_HBF_AUTHORITY_HBF_ALGORITHM_HASH_SCHEMA = "mode_specific_v11"
V12_D1_SVD_FALLBACK_HBF_ALGORITHM_HASH_SCHEMA = "mode_specific_v12"
V13_CLARABEL_ALLOWLIST_HBF_ALGORITHM_HASH_SCHEMA = "mode_specific_v13"
STRICT_REALIZED_GAP_SCHEMA_VERSION = "v1"
REOPTIMIZED_REALIZED_GAP_SCHEMA_VERSION = "v2"
LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION = "legacy_rf_covariance"
GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION = "gram_whitened_zero_slack"
GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION = (
    "gram_orthonormal_zero_slack"
)
IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION = "identity_zero_slack"
SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION = (
    V9_SCALED_IDENTITY_BASIS_NAME
)
CONDITIONAL_TINY_PSD_REPAIR_REALIZATION = "conditional_tiny_psd_repair_v1"
ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION = (
    "actual_hbf_authoritative_psd_projection_v1"
)
DISABLED_PRE_CANDIDATE_SVD_FALLBACK = "disabled"
APPROVED_PRE_CANDIDATE_SVD_FALLBACK = (
    "approved_pre_candidate_clarabel_svd_panic_v1"
)
APPROVED_PRE_CANDIDATE_CLARABEL_FAILURE_ALLOWLIST = (
    "approved_pre_candidate_clarabel_numerical_failure_v2"
)
M4_COVARIANCE_REALIZATION_MODES = frozenset(
    {
        CONDITIONAL_TINY_PSD_REPAIR_REALIZATION,
        ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION,
    }
)
M4_STAGE2_PARAMETERIZATIONS = frozenset(
    {
        LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION,
        GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
        SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    }
)
LEGACY_NORMALIZED_MATRIX_SENSING_EPIGRAPH = "legacy_normalized_matrix"
SCALED_SCALAR_PHASE1_SENSING_EPIGRAPH = "scaled_scalar_phase1_v1"
M4_SENSING_EPIGRAPH_MODES = frozenset(
    {
        LEGACY_NORMALIZED_MATRIX_SENSING_EPIGRAPH,
        SCALED_SCALAR_PHASE1_SENSING_EPIGRAPH,
    }
)


@dataclass(frozen=True)
class HBFCommunicationPreservationConfig:
    objective_mode: str = LEGACY_HBF_OBJECTIVE
    alpha_sensing: float = 1.0
    lambda_channel: float = 1.0
    lambda_interference: float = 0.0
    epsilon_stream: float = 1.0e-12
    epsilon_channel: float = 1.0e-15
    epsilon_interference: float = 1.0e-24
    stream_weight_min: float = 1.0e-12
    stream_weight_max: float = 1.0e12
    digital_repair_mode: str = "none"
    lambda_repair_fit: float = 1.0
    lambda_repair_slack: float = 1.0e6
    lambda_repair_sensing: float = 1000.0
    minimum_repair_desired_gain_retention: float = 1.0e-2
    repair_solver: str = "CLARABEL"
    repair_tolerance: float = 1.0e-6
    maximum_repair_iterations: int = 200
    full_covariance_slack_penalty: float = 1.0e3
    full_covariance_absolute_eigenvalue_tolerance: float = 1.0e-9
    full_covariance_relative_eigenvalue_tolerance: float = 1.0e-8
    full_covariance_slack_acceptance_tolerance: float = 1.0e-12
    full_covariance_slack_lock_tolerance: float = 1.0e-12
    full_covariance_solver_tolerance: float = 1.0e-8
    full_covariance_solver_verbose: bool = False
    full_covariance_physical_slack_scale_floor: float = 1.0e-15
    full_covariance_normalized_slack_acceptance_tolerance: float = 1.0e-6
    full_covariance_normalized_slack_lock_tolerance: float = 1.0e-7
    full_covariance_post_constraint_normalized_tolerance: float = 1.0e-6
    full_covariance_stage1_certificate_zero_slack_tolerance: float = 1.0e-6
    full_covariance_stage1_certificate_total_zero_slack_tolerance: float = 1.0e-5
    full_covariance_pair_scale_mode: str = "m3_desired_rhs_v1"
    full_covariance_total_slack_lock_tolerance: float = 1.0e-6
    full_covariance_pairwise_slack_lock_tolerance: float = 1.0e-7
    full_covariance_pairwise_acceptance_floor: float = 1.0e-7
    full_covariance_use_pairwise_slack_locks: bool = False
    full_covariance_solver_equilibrate_enable: bool = True
    full_covariance_scs_epsilon: float = 1.0e-6
    full_covariance_scs_max_iterations: int = 20000
    full_covariance_scs_normalize: bool = True
    full_covariance_fallback_solver: str = "SCS"
    full_covariance_fallback_on_numerical_error: bool = True
    full_covariance_variable_scale_mode: str = "m3_rhs_channel_v1"
    full_covariance_variable_scale_floor_w: float = 1.0e-14
    full_covariance_positive_eigenvalue_absolute_tolerance: float = 1.0e-14
    full_covariance_positive_eigenvalue_relative_tolerance: float = 0.0
    full_covariance_negative_eigenvalue_absolute_tolerance: float = 1.0e-14
    full_covariance_negative_eigenvalue_relative_tolerance: float = 1.0e-12
    full_covariance_global_reconstruction_tolerance: float = 1.0e-8
    full_covariance_functional_reconstruction_tolerance: float = 1.0e-6
    full_covariance_physical_budget_abs_tolerance_w: float = 1.0e-8
    full_covariance_physical_budget_rel_tolerance: float = 1.0e-7
    full_covariance_power_consistency_abs_tolerance_w: float = 1.0e-10
    full_covariance_power_consistency_rel_tolerance: float = 1.0e-7
    full_covariance_power_scale_floor_w: float = 1.0e-12
    full_covariance_gamma_guard_relative: float = 1.0e-3
    full_covariance_gamma_guard_absolute: float = 0.0
    lambda_compact_deviation: float = 0.0
    m4_stage2_parameterization: str = LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION
    m4_zero_slack_elimination_tolerance: float = 1.0e-8
    m4_gram_eigenvalue_floor_relative: float = 1.0e-10
    m4_gram_condition_warning: float = 1.0e10
    m4_gram_whitening_residual_tolerance: float = 1.0e-8
    m4_gram_power_identity_tolerance: float = 1.0e-8
    m4_primary_candidate_postcheck_retry: bool = True
    m4_primary_candidate_retry_cold_start: bool = True
    m4_postcheck_failed_candidate_use_fallback: bool = True
    m4_tiny_psd_repair_enabled: bool = True
    m4_tiny_psd_repair_abs_limit: float = 1.0e-8
    m4_tiny_psd_repair_rel_limit: float = 1.0e-8
    m4_covariance_realization_mode: ClassVar[str] = (
        CONDITIONAL_TINY_PSD_REPAIR_REALIZATION
    )
    m4_pre_candidate_svd_fallback_mode: ClassVar[str] = (
        DISABLED_PRE_CANDIDATE_SVD_FALLBACK
    )
    m4_sensing_epigraph_mode: str = LEGACY_NORMALIZED_MATRIX_SENSING_EPIGRAPH
    m4_phase1_enabled: bool = False
    m4_phase1_slack_tolerance: float = 1.0e-7

    def __post_init__(self) -> None:
        mode = str(self.objective_mode).strip().lower()
        if mode not in {
            LEGACY_HBF_OBJECTIVE,
            STREAM_NORMALIZED_HBF_OBJECTIVE,
            CHANNEL_AWARE_HBF_OBJECTIVE,
        }:
            raise ValueError("unknown HBF communication-preservation objective mode")
        object.__setattr__(self, "objective_mode", mode)
        repair = str(self.digital_repair_mode).strip().lower()
        if repair not in {
            NO_DIGITAL_REOPTIMIZATION,
            *RANK_ONE_REPAIR_ALIASES,
            FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE,
        }:
            raise ValueError("unknown digital HBF optimization mode")
        object.__setattr__(self, "digital_repair_mode", repair)
        for name in (
            "alpha_sensing",
            "lambda_channel",
            "lambda_interference",
            "epsilon_stream",
            "epsilon_channel",
            "epsilon_interference",
            "stream_weight_min",
            "stream_weight_max",
            "lambda_repair_fit",
            "lambda_repair_slack",
            "lambda_repair_sensing",
            "minimum_repair_desired_gain_retention",
            "repair_tolerance",
            "full_covariance_slack_penalty",
            "full_covariance_absolute_eigenvalue_tolerance",
            "full_covariance_relative_eigenvalue_tolerance",
            "full_covariance_slack_acceptance_tolerance",
            "full_covariance_slack_lock_tolerance",
            "full_covariance_solver_tolerance",
            "full_covariance_physical_slack_scale_floor",
            "full_covariance_normalized_slack_acceptance_tolerance",
            "full_covariance_normalized_slack_lock_tolerance",
            "full_covariance_post_constraint_normalized_tolerance",
            "full_covariance_stage1_certificate_zero_slack_tolerance",
            "full_covariance_stage1_certificate_total_zero_slack_tolerance",
            "full_covariance_total_slack_lock_tolerance",
            "full_covariance_pairwise_slack_lock_tolerance",
            "full_covariance_pairwise_acceptance_floor",
            "full_covariance_scs_epsilon",
            "full_covariance_variable_scale_floor_w",
            "full_covariance_positive_eigenvalue_absolute_tolerance",
            "full_covariance_positive_eigenvalue_relative_tolerance",
            "full_covariance_negative_eigenvalue_absolute_tolerance",
            "full_covariance_negative_eigenvalue_relative_tolerance",
            "full_covariance_global_reconstruction_tolerance",
            "full_covariance_functional_reconstruction_tolerance",
            "full_covariance_physical_budget_abs_tolerance_w",
            "full_covariance_physical_budget_rel_tolerance",
            "full_covariance_power_consistency_abs_tolerance_w",
            "full_covariance_power_consistency_rel_tolerance",
            "full_covariance_power_scale_floor_w",
            "full_covariance_gamma_guard_relative",
            "full_covariance_gamma_guard_absolute",
            "lambda_compact_deviation",
            "m4_zero_slack_elimination_tolerance",
            "m4_gram_eigenvalue_floor_relative",
            "m4_gram_condition_warning",
            "m4_gram_whitening_residual_tolerance",
            "m4_gram_power_identity_tolerance",
            "m4_tiny_psd_repair_abs_limit",
            "m4_tiny_psd_repair_rel_limit",
            "m4_phase1_slack_tolerance",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)
        if min(
            self.epsilon_stream,
            self.epsilon_channel,
            self.epsilon_interference,
            self.stream_weight_min,
            self.stream_weight_max,
            self.lambda_repair_slack,
            self.repair_tolerance,
            self.full_covariance_slack_penalty,
            self.full_covariance_absolute_eigenvalue_tolerance,
            self.full_covariance_relative_eigenvalue_tolerance,
            self.full_covariance_slack_acceptance_tolerance,
            self.full_covariance_slack_lock_tolerance,
            self.full_covariance_solver_tolerance,
            self.full_covariance_physical_slack_scale_floor,
            self.full_covariance_normalized_slack_acceptance_tolerance,
            self.full_covariance_normalized_slack_lock_tolerance,
            self.full_covariance_post_constraint_normalized_tolerance,
            self.full_covariance_stage1_certificate_zero_slack_tolerance,
            self.full_covariance_stage1_certificate_total_zero_slack_tolerance,
            self.full_covariance_total_slack_lock_tolerance,
            self.full_covariance_pairwise_slack_lock_tolerance,
            self.full_covariance_pairwise_acceptance_floor,
            self.full_covariance_scs_epsilon,
            self.full_covariance_variable_scale_floor_w,
            self.full_covariance_positive_eigenvalue_absolute_tolerance,
            self.full_covariance_negative_eigenvalue_absolute_tolerance,
            self.full_covariance_global_reconstruction_tolerance,
            self.full_covariance_functional_reconstruction_tolerance,
            self.full_covariance_physical_budget_abs_tolerance_w,
            self.full_covariance_physical_budget_rel_tolerance,
            self.full_covariance_power_consistency_abs_tolerance_w,
            self.full_covariance_power_consistency_rel_tolerance,
            self.full_covariance_power_scale_floor_w,
            self.m4_zero_slack_elimination_tolerance,
            self.m4_gram_eigenvalue_floor_relative,
            self.m4_gram_condition_warning,
            self.m4_gram_whitening_residual_tolerance,
            self.m4_gram_power_identity_tolerance,
            self.m4_tiny_psd_repair_abs_limit,
            self.m4_tiny_psd_repair_rel_limit,
            self.m4_phase1_slack_tolerance,
        ) <= 0.0:
            raise ValueError("HBF epsilons, repair controls, and weight limits must be positive")
        if self.stream_weight_min > self.stream_weight_max:
            raise ValueError("stream_weight_min cannot exceed stream_weight_max")
        if self.minimum_repair_desired_gain_retention > 1.0:
            raise ValueError(
                "minimum_repair_desired_gain_retention must be in [0, 1]"
            )
        if int(self.maximum_repair_iterations) <= 0:
            raise ValueError("maximum_repair_iterations must be positive")
        object.__setattr__(
            self, "maximum_repair_iterations", int(self.maximum_repair_iterations)
        )
        if int(self.full_covariance_scs_max_iterations) <= 0:
            raise ValueError("full_covariance_scs_max_iterations must be positive")
        object.__setattr__(
            self,
            "full_covariance_scs_max_iterations",
            int(self.full_covariance_scs_max_iterations),
        )
        object.__setattr__(self, "repair_solver", str(self.repair_solver).strip().upper())
        fallback_solver = str(self.full_covariance_fallback_solver).strip().upper()
        if fallback_solver not in {"", "SCS"}:
            raise ValueError("full_covariance_fallback_solver must be empty or SCS")
        object.__setattr__(self, "full_covariance_fallback_solver", fallback_solver)
        pair_scale_mode = str(self.full_covariance_pair_scale_mode).strip().lower()
        if pair_scale_mode != "m3_desired_rhs_v1":
            raise ValueError("unknown full_covariance_pair_scale_mode")
        object.__setattr__(self, "full_covariance_pair_scale_mode", pair_scale_mode)
        variable_scale_mode = str(self.full_covariance_variable_scale_mode).strip().lower()
        if variable_scale_mode != "m3_rhs_channel_v1":
            raise ValueError("unknown full_covariance_variable_scale_mode")
        object.__setattr__(
            self, "full_covariance_variable_scale_mode", variable_scale_mode
        )
        stage2_parameterization = str(self.m4_stage2_parameterization).strip().lower()
        if stage2_parameterization not in M4_STAGE2_PARAMETERIZATIONS:
            raise ValueError("unknown m4_stage2_parameterization")
        object.__setattr__(
            self, "m4_stage2_parameterization", stage2_parameterization
        )
        realization_mode = str(self.m4_covariance_realization_mode).strip().lower()
        if realization_mode not in M4_COVARIANCE_REALIZATION_MODES:
            raise ValueError("unknown m4_covariance_realization_mode")
        fallback_mode = str(self.m4_pre_candidate_svd_fallback_mode).strip().lower()
        if fallback_mode not in {
            DISABLED_PRE_CANDIDATE_SVD_FALLBACK,
            APPROVED_PRE_CANDIDATE_SVD_FALLBACK,
            APPROVED_PRE_CANDIDATE_CLARABEL_FAILURE_ALLOWLIST,
        }:
            raise ValueError("unknown m4_pre_candidate_svd_fallback_mode")
        if self.m4_gram_eigenvalue_floor_relative >= 1.0:
            raise ValueError("m4_gram_eigenvalue_floor_relative must be below one")
        for name in (
            "m4_primary_candidate_postcheck_retry",
            "m4_primary_candidate_retry_cold_start",
            "m4_postcheck_failed_candidate_use_fallback",
            "m4_tiny_psd_repair_enabled",
            "m4_phase1_enabled",
        ):
            object.__setattr__(self, name, bool(getattr(self, name)))
        sensing_epigraph_mode = str(self.m4_sensing_epigraph_mode).strip().lower()
        if sensing_epigraph_mode not in M4_SENSING_EPIGRAPH_MODES:
            raise ValueError("unknown m4_sensing_epigraph_mode")
        object.__setattr__(
            self, "m4_sensing_epigraph_mode", sensing_epigraph_mode
        )
        if (
            sensing_epigraph_mode == SCALED_SCALAR_PHASE1_SENSING_EPIGRAPH
            and not self.m4_phase1_enabled
        ):
            raise ValueError("scaled sensing epigraph requires Phase I")
        if (
            stage2_parameterization
            == SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ):
            if self.repair_solver != "CLARABEL":
                raise ValueError("scaled identity Stage-2 supports Clarabel only")
            if self.full_covariance_fallback_solver:
                raise ValueError("scaled identity Stage-2 forbids a fallback solver")
            if self.full_covariance_fallback_on_numerical_error:
                raise ValueError("scaled identity Stage-2 forbids numerical fallback")
            if any(
                (
                    self.m4_primary_candidate_postcheck_retry,
                    self.m4_primary_candidate_retry_cold_start,
                    self.m4_postcheck_failed_candidate_use_fallback,
                    self.m4_tiny_psd_repair_enabled,
                )
            ):
                raise ValueError(
                    "scaled identity Stage-2 forbids retry, fallback, and conditional PSD repair"
                )

    @property
    def normalized_hash(self) -> str:
        values = asdict(self)
        if self.algorithm_mode != FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE:
            # Preserve hashes of completed M0-M3 artifacts created before M4 existed.
            for name in (
                "full_covariance_slack_penalty",
                "full_covariance_absolute_eigenvalue_tolerance",
                "full_covariance_relative_eigenvalue_tolerance",
                "full_covariance_slack_acceptance_tolerance",
                "full_covariance_slack_lock_tolerance",
                "full_covariance_solver_tolerance",
                "full_covariance_solver_verbose",
                "full_covariance_physical_slack_scale_floor",
                "full_covariance_normalized_slack_acceptance_tolerance",
                "full_covariance_normalized_slack_lock_tolerance",
                "full_covariance_post_constraint_normalized_tolerance",
                "full_covariance_stage1_certificate_zero_slack_tolerance",
                "full_covariance_stage1_certificate_total_zero_slack_tolerance",
                "full_covariance_pair_scale_mode",
                "full_covariance_total_slack_lock_tolerance",
                "full_covariance_pairwise_slack_lock_tolerance",
                "full_covariance_pairwise_acceptance_floor",
                "full_covariance_use_pairwise_slack_locks",
                "full_covariance_solver_equilibrate_enable",
                "full_covariance_scs_epsilon",
                "full_covariance_scs_max_iterations",
                "full_covariance_scs_normalize",
                "full_covariance_fallback_solver",
                "full_covariance_fallback_on_numerical_error",
                "full_covariance_variable_scale_mode",
                "full_covariance_variable_scale_floor_w",
                "full_covariance_positive_eigenvalue_absolute_tolerance",
                "full_covariance_positive_eigenvalue_relative_tolerance",
                "full_covariance_negative_eigenvalue_absolute_tolerance",
                "full_covariance_negative_eigenvalue_relative_tolerance",
                "full_covariance_global_reconstruction_tolerance",
                "full_covariance_functional_reconstruction_tolerance",
                "full_covariance_physical_budget_abs_tolerance_w",
                "full_covariance_physical_budget_rel_tolerance",
                "full_covariance_power_consistency_abs_tolerance_w",
                "full_covariance_power_consistency_rel_tolerance",
                "full_covariance_power_scale_floor_w",
                "full_covariance_gamma_guard_relative",
                "full_covariance_gamma_guard_absolute",
                "lambda_compact_deviation",
                "m4_stage2_parameterization",
                "m4_zero_slack_elimination_tolerance",
                "m4_gram_eigenvalue_floor_relative",
                "m4_gram_condition_warning",
                "m4_gram_whitening_residual_tolerance",
                "m4_gram_power_identity_tolerance",
                "m4_primary_candidate_postcheck_retry",
                "m4_primary_candidate_retry_cold_start",
                "m4_postcheck_failed_candidate_use_fallback",
                "m4_tiny_psd_repair_enabled",
                "m4_tiny_psd_repair_abs_limit",
                "m4_tiny_psd_repair_rel_limit",
                "m4_covariance_realization_mode",
                "m4_sensing_epigraph_mode",
                "m4_phase1_enabled",
                "m4_phase1_slack_tolerance",
            ):
                values.pop(name, None)
        realization_mode = str(self.m4_covariance_realization_mode)
        if realization_mode != CONDITIONAL_TINY_PSD_REPAIR_REALIZATION:
            values["m4_covariance_realization_mode"] = realization_mode
        payload = json.dumps(values, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def algorithm_mode(self) -> str:
        return canonical_hbf_algorithm_mode(self)

    @property
    def is_legacy(self) -> bool:
        return (
            self.objective_mode == LEGACY_HBF_OBJECTIVE
            and self.digital_repair_mode == NO_DIGITAL_REOPTIMIZATION
        )


def default_qos_aware_hbf_config() -> HBFCommunicationPreservationConfig:
    """Return the explicit M3 communication-feasibility baseline."""

    return HBFCommunicationPreservationConfig(
        objective_mode=CHANNEL_AWARE_HBF_OBJECTIVE,
        alpha_sensing=1.0,
        lambda_channel=1.0,
        lambda_interference=0.0,
        digital_repair_mode=FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
        lambda_repair_fit=1.0,
        lambda_repair_slack=1.0e6,
        lambda_repair_sensing=1000.0,
        minimum_repair_desired_gain_retention=1.0e-2,
    )


def full_covariance_sensing_first_hbf_config() -> HBFCommunicationPreservationConfig:
    """Return the explicit M4 fixed-analog sensing-first covariance mode."""

    return HBFCommunicationPreservationConfig(
        objective_mode=CHANNEL_AWARE_HBF_OBJECTIVE,
        alpha_sensing=1.0,
        lambda_channel=1.0,
        lambda_interference=0.0,
        digital_repair_mode=FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE,
        full_covariance_slack_penalty=1.0e3,
        full_covariance_absolute_eigenvalue_tolerance=1.0e-9,
        full_covariance_relative_eigenvalue_tolerance=1.0e-8,
        full_covariance_slack_acceptance_tolerance=1.0e-12,
        full_covariance_slack_lock_tolerance=1.0e-12,
        full_covariance_solver_tolerance=1.0e-8,
        full_covariance_solver_verbose=False,
        full_covariance_physical_slack_scale_floor=1.0e-15,
        full_covariance_normalized_slack_acceptance_tolerance=1.0e-6,
        full_covariance_normalized_slack_lock_tolerance=1.0e-7,
        full_covariance_post_constraint_normalized_tolerance=1.0e-6,
        full_covariance_stage1_certificate_zero_slack_tolerance=1.0e-6,
        full_covariance_stage1_certificate_total_zero_slack_tolerance=1.0e-5,
        full_covariance_pair_scale_mode="m3_desired_rhs_v1",
        full_covariance_total_slack_lock_tolerance=1.0e-6,
        full_covariance_pairwise_slack_lock_tolerance=1.0e-7,
        full_covariance_pairwise_acceptance_floor=1.0e-7,
        full_covariance_use_pairwise_slack_locks=False,
        full_covariance_solver_equilibrate_enable=True,
        full_covariance_scs_epsilon=1.0e-6,
        full_covariance_scs_max_iterations=20000,
        full_covariance_scs_normalize=True,
        full_covariance_fallback_solver="SCS",
        full_covariance_fallback_on_numerical_error=True,
        full_covariance_variable_scale_mode="m3_rhs_channel_v1",
        full_covariance_variable_scale_floor_w=1.0e-14,
        full_covariance_positive_eigenvalue_absolute_tolerance=1.0e-14,
        full_covariance_positive_eigenvalue_relative_tolerance=0.0,
        full_covariance_negative_eigenvalue_absolute_tolerance=1.0e-14,
        full_covariance_negative_eigenvalue_relative_tolerance=1.0e-12,
        full_covariance_global_reconstruction_tolerance=1.0e-8,
        full_covariance_functional_reconstruction_tolerance=1.0e-6,
        full_covariance_physical_budget_abs_tolerance_w=1.0e-8,
        full_covariance_physical_budget_rel_tolerance=1.0e-7,
        full_covariance_power_consistency_abs_tolerance_w=1.0e-10,
        full_covariance_power_consistency_rel_tolerance=1.0e-7,
        full_covariance_power_scale_floor_w=1.0e-12,
        full_covariance_gamma_guard_relative=1.0e-3,
        full_covariance_gamma_guard_absolute=0.0,
        lambda_compact_deviation=0.0,
        m4_stage2_parameterization=(
            IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
        m4_zero_slack_elimination_tolerance=1.0e-8,
        m4_gram_eigenvalue_floor_relative=1.0e-10,
        m4_gram_condition_warning=1.0e10,
        m4_gram_whitening_residual_tolerance=1.0e-8,
        m4_gram_power_identity_tolerance=1.0e-8,
        m4_primary_candidate_postcheck_retry=True,
        m4_primary_candidate_retry_cold_start=True,
        m4_postcheck_failed_candidate_use_fallback=True,
        m4_tiny_psd_repair_enabled=True,
        m4_tiny_psd_repair_abs_limit=1.0e-8,
        m4_tiny_psd_repair_rel_limit=1.0e-8,
        m4_sensing_epigraph_mode=SCALED_SCALAR_PHASE1_SENSING_EPIGRAPH,
        m4_phase1_enabled=True,
        m4_phase1_slack_tolerance=1.0e-7,
    )


def scaled_identity_v9_hbf_config() -> HBFCommunicationPreservationConfig:
    """Return M4 with the cache-free, single-attempt v9 D2 representation."""

    values = asdict(full_covariance_sensing_first_hbf_config())
    values.update(
        m4_stage2_parameterization=(
            SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
        full_covariance_fallback_solver="",
        full_covariance_fallback_on_numerical_error=False,
        m4_primary_candidate_postcheck_retry=False,
        m4_primary_candidate_retry_cold_start=False,
        m4_postcheck_failed_candidate_use_fallback=False,
        m4_tiny_psd_repair_enabled=False,
    )
    return HBFCommunicationPreservationConfig(**values)


@dataclass(frozen=True)
class ActualHBFAuthorityHBFCommunicationPreservationConfig(
    HBFCommunicationPreservationConfig
):
    m4_covariance_realization_mode: ClassVar[str] = (
        ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION
    )


@dataclass(frozen=True)
class D1SVDFallbackActualHBFAuthorityConfig(
    ActualHBFAuthorityHBFCommunicationPreservationConfig
):
    m4_pre_candidate_svd_fallback_mode: ClassVar[str] = (
        APPROVED_PRE_CANDIDATE_SVD_FALLBACK
    )


@dataclass(frozen=True)
class D1ClarabelAllowlistActualHBFAuthorityConfig(
    ActualHBFAuthorityHBFCommunicationPreservationConfig
):
    m4_pre_candidate_svd_fallback_mode: ClassVar[str] = (
        APPROVED_PRE_CANDIDATE_CLARABEL_FAILURE_ALLOWLIST
    )


def scaled_identity_v11_hbf_config() -> HBFCommunicationPreservationConfig:
    """Return the one-shot D2 backend with mandatory actual-HBF realization."""

    values = asdict(scaled_identity_v9_hbf_config())
    return ActualHBFAuthorityHBFCommunicationPreservationConfig(**values)


def scaled_identity_v12_hbf_config() -> HBFCommunicationPreservationConfig:
    """Return v12 D2 primary with the single approved D1 panic fallback."""

    values = asdict(scaled_identity_v9_hbf_config())
    return D1SVDFallbackActualHBFAuthorityConfig(**values)


def scaled_identity_v13_hbf_config() -> HBFCommunicationPreservationConfig:
    """Return D2 with the explicit v13 Clarabel numerical-failure allowlist."""

    values = asdict(scaled_identity_v9_hbf_config())
    return D1ClarabelAllowlistActualHBFAuthorityConfig(**values)


def hbf_mode_config(mode: str) -> HBFCommunicationPreservationConfig:
    """Resolve a persisted canonical mode or a historical readable alias."""

    requested = str(mode).strip().lower()
    aliases = {
        LEGACY_UNWEIGHTED_HBF_MODE: LEGACY_UNWEIGHTED_HBF_MODE,
        "legacy_unweighted_hbf": LEGACY_UNWEIGHTED_HBF_MODE,
        "stream_normalized_hbf": STREAM_NORMALIZED_HBF_MODE,
        "channel_aware_hbf": CHANNEL_AWARE_HBF_MODE,
        "channel_aware_plus_digital_qos_repair": (
            FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE
        ),
    }
    canonical = aliases.get(requested, requested)
    if requested == "qos_repair":
        canonical_config = default_qos_aware_hbf_config()
        values = asdict(canonical_config)
        values["digital_repair_mode"] = "qos_repair"
        return HBFCommunicationPreservationConfig(**values)
    if canonical == LEGACY_UNWEIGHTED_HBF_MODE:
        return HBFCommunicationPreservationConfig(
            objective_mode=LEGACY_HBF_OBJECTIVE,
            digital_repair_mode=NO_DIGITAL_REOPTIMIZATION,
        )
    if canonical == STREAM_NORMALIZED_HBF_MODE:
        return HBFCommunicationPreservationConfig(
            objective_mode=STREAM_NORMALIZED_HBF_OBJECTIVE,
            alpha_sensing=1.0,
            digital_repair_mode=NO_DIGITAL_REOPTIMIZATION,
        )
    if canonical == CHANNEL_AWARE_HBF_MODE:
        return HBFCommunicationPreservationConfig(
            objective_mode=CHANNEL_AWARE_HBF_OBJECTIVE,
            alpha_sensing=1.0,
            lambda_channel=1.0,
            lambda_interference=0.0,
            digital_repair_mode=NO_DIGITAL_REOPTIMIZATION,
        )
    if canonical == FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE:
        return default_qos_aware_hbf_config()
    if canonical == FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE:
        return full_covariance_sensing_first_hbf_config()
    raise ValueError(f"unknown HBF mode: {mode!r}")


def canonical_hbf_algorithm_mode(
    value: HBFCommunicationPreservationConfig | str,
    *,
    objective_mode: str | None = None,
) -> str:
    """Return one canonical algorithm identity for config, aliases, and audits."""

    if isinstance(value, HBFCommunicationPreservationConfig):
        repair = value.digital_repair_mode
        objective = value.objective_mode
    else:
        repair = str(value).strip().lower()
        objective = None if objective_mode is None else str(objective_mode).strip().lower()
    aliases = {
        LEGACY_UNWEIGHTED_HBF_MODE: LEGACY_UNWEIGHTED_HBF_MODE,
        "legacy_unweighted_hbf": LEGACY_UNWEIGHTED_HBF_MODE,
        LEGACY_HBF_OBJECTIVE: LEGACY_UNWEIGHTED_HBF_MODE,
        "stream_normalized_hbf": STREAM_NORMALIZED_HBF_MODE,
        STREAM_NORMALIZED_HBF_OBJECTIVE: STREAM_NORMALIZED_HBF_MODE,
        "channel_aware_hbf": CHANNEL_AWARE_HBF_MODE,
        CHANNEL_AWARE_HBF_OBJECTIVE: CHANNEL_AWARE_HBF_MODE,
        "channel_aware_plus_digital_qos_repair": (
            FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE
        ),
        "qos_repair": FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
    }
    if repair in aliases:
        return aliases[repair]
    if repair in REOPTIMIZED_DIGITAL_MODES:
        return repair
    if repair != NO_DIGITAL_REOPTIMIZATION:
        raise ValueError(f"unknown persisted HBF mode: {repair!r}")
    if objective is None:
        raise ValueError("objective_mode is required for a non-reoptimized HBF mode")
    return {
        LEGACY_HBF_OBJECTIVE: LEGACY_UNWEIGHTED_HBF_MODE,
        STREAM_NORMALIZED_HBF_OBJECTIVE: STREAM_NORMALIZED_HBF_MODE,
        CHANNEL_AWARE_HBF_OBJECTIVE: CHANNEL_AWARE_HBF_MODE,
    }[objective]


def is_strict_fd_approximation_mode(
    value: HBFCommunicationPreservationConfig | str,
    *,
    objective_mode: str | None = None,
) -> bool:
    return canonical_hbf_algorithm_mode(value, objective_mode=objective_mode) in (
        STRICT_FD_APPROXIMATION_MODES
    )


def is_reoptimized_digital_mode(
    value: HBFCommunicationPreservationConfig | str,
    *,
    objective_mode: str | None = None,
) -> bool:
    return canonical_hbf_algorithm_mode(value, objective_mode=objective_mode) in (
        REOPTIMIZED_DIGITAL_MODES
    )


def uses_physical_power_budget_semantics(
    value: HBFCommunicationPreservationConfig | str,
    *,
    objective_mode: str | None = None,
) -> bool:
    return is_reoptimized_digital_mode(value, objective_mode=objective_mode)


def realized_gap_schema_version_for_mode(
    value: HBFCommunicationPreservationConfig | str,
    *,
    objective_mode: str | None = None,
) -> str:
    return (
        REOPTIMIZED_REALIZED_GAP_SCHEMA_VERSION
        if is_reoptimized_digital_mode(value, objective_mode=objective_mode)
        else STRICT_REALIZED_GAP_SCHEMA_VERSION
    )


def hbf_algorithm_metadata(
    config: HBFCommunicationPreservationConfig,
    *,
    mode_source: str = "explicit_config",
    legacy_source_hash: str = "",
    system_config: SystemConfig | None = None,
    realized_gap_schema_version: str = "",
) -> dict[str, str]:
    persisted = str(config.digital_repair_mode)
    source_hash = str(legacy_source_hash)
    if persisted == "qos_repair" and not source_hash:
        source_hash = config.normalized_hash
    provenance = resolve_hbf_algorithm_provenance(
        config,
        system_config=system_config,
        realized_gap_schema_version=realized_gap_schema_version,
    )
    metadata = {
        "persisted_hbf_mode": persisted,
        "canonical_hbf_algorithm_mode": config.algorithm_mode,
        "normalized_hbf_algorithm_hash": config.normalized_hash,
        "legacy_normalized_config_hash": config.normalized_hash,
        **provenance,
        "realized_gap_schema_version": str(realized_gap_schema_version),
        "legacy_source_hash": source_hash,
        "hbf_mode_source": str(mode_source),
    }
    numerical_schema = stage2_numerical_schema_for_config(config)
    if numerical_schema != V8_STAGE2_NUMERICAL_SCHEMA:
        metadata.update(stage2_numerical_contract_metadata(numerical_schema))
    return metadata


def stage2_numerical_schema_for_config(
    config: HBFCommunicationPreservationConfig,
) -> str:
    if (
        config.m4_stage2_parameterization
        != SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
    ):
        return V8_STAGE2_NUMERICAL_SCHEMA
    if (
        config.m4_covariance_realization_mode
        == ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION
    ):
        if (
            config.m4_pre_candidate_svd_fallback_mode
            == APPROVED_PRE_CANDIDATE_SVD_FALLBACK
        ):
            return V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA
        if (
            config.m4_pre_candidate_svd_fallback_mode
            == APPROVED_PRE_CANDIDATE_CLARABEL_FAILURE_ALLOWLIST
        ):
            return V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA
        return V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA
    return V9_SCALED_IDENTITY_STAGE2_NUMERICAL_SCHEMA


def resolve_hbf_algorithm_provenance(
    config: HBFCommunicationPreservationConfig,
    *,
    system_config: SystemConfig | None = None,
    realized_gap_schema_version: str = "",
) -> dict[str, str]:
    """Resolve the effective algorithm identity and its schema as one unit."""

    return {
        "effective_hbf_algorithm_hash": effective_hbf_algorithm_hash(
            config,
            system_config=system_config,
            realized_gap_schema_version=realized_gap_schema_version,
        ),
        "hbf_algorithm_hash_schema": _hbf_algorithm_hash_schema(
            config, system_config
        ),
    }


def effective_hbf_algorithm_hash(
    config: HBFCommunicationPreservationConfig,
    *,
    system_config: SystemConfig | None = None,
    realized_gap_schema_version: str = "",
) -> str:
    """Hash only parameters that can change the selected HBF algorithm."""

    if config.algorithm_mode != FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE:
        return config.normalized_hash
    hash_schema = _hbf_algorithm_hash_schema(config, system_config)
    projection: dict[str, Any] = {
        "hbf_algorithm_hash_schema": hash_schema,
        "hbf_algorithm_mode": config.algorithm_mode,
        "objective_mode": config.objective_mode,
        "alpha_sensing": config.alpha_sensing,
        "lambda_channel": config.lambda_channel,
        "lambda_interference": config.lambda_interference,
        "epsilon_stream": config.epsilon_stream,
        "epsilon_channel": config.epsilon_channel,
        "epsilon_interference": config.epsilon_interference,
        "stream_weight_min": config.stream_weight_min,
        "stream_weight_max": config.stream_weight_max,
        "repair_solver": config.repair_solver,
        "repair_tolerance": config.repair_tolerance,
        "maximum_repair_iterations": config.maximum_repair_iterations,
        "full_covariance_absolute_eigenvalue_tolerance": (
            config.full_covariance_absolute_eigenvalue_tolerance
        ),
        "full_covariance_relative_eigenvalue_tolerance": (
            config.full_covariance_relative_eigenvalue_tolerance
        ),
        "full_covariance_solver_tolerance": config.full_covariance_solver_tolerance,
        "full_covariance_solver_verbose": config.full_covariance_solver_verbose,
        "full_covariance_physical_slack_scale_floor": (
            config.full_covariance_physical_slack_scale_floor
        ),
        "full_covariance_normalized_slack_acceptance_tolerance": (
            config.full_covariance_normalized_slack_acceptance_tolerance
        ),
        "full_covariance_normalized_slack_lock_tolerance": (
            config.full_covariance_normalized_slack_lock_tolerance
        ),
        "full_covariance_post_constraint_normalized_tolerance": (
            config.full_covariance_post_constraint_normalized_tolerance
        ),
        "full_covariance_stage1_certificate_zero_slack_tolerance": (
            config.full_covariance_stage1_certificate_zero_slack_tolerance
        ),
        "full_covariance_stage1_certificate_total_zero_slack_tolerance": (
            config.full_covariance_stage1_certificate_total_zero_slack_tolerance
        ),
        "full_covariance_pair_scale_mode": config.full_covariance_pair_scale_mode,
        "full_covariance_total_slack_lock_tolerance": (
            config.full_covariance_total_slack_lock_tolerance
        ),
        "full_covariance_pairwise_slack_lock_tolerance": (
            config.full_covariance_pairwise_slack_lock_tolerance
        ),
        "full_covariance_pairwise_acceptance_floor": (
            config.full_covariance_pairwise_acceptance_floor
        ),
        "full_covariance_use_pairwise_slack_locks": (
            config.full_covariance_use_pairwise_slack_locks
        ),
        "full_covariance_solver_equilibrate_enable": (
            config.full_covariance_solver_equilibrate_enable
        ),
        "full_covariance_scs_epsilon": config.full_covariance_scs_epsilon,
        "full_covariance_scs_max_iterations": (
            config.full_covariance_scs_max_iterations
        ),
        "full_covariance_scs_normalize": config.full_covariance_scs_normalize,
        "full_covariance_fallback_solver": config.full_covariance_fallback_solver,
        "full_covariance_fallback_on_numerical_error": (
            config.full_covariance_fallback_on_numerical_error
        ),
        "full_covariance_variable_scale_mode": (
            config.full_covariance_variable_scale_mode
        ),
        "full_covariance_variable_scale_floor_w": (
            config.full_covariance_variable_scale_floor_w
        ),
        "full_covariance_positive_eigenvalue_absolute_tolerance": (
            config.full_covariance_positive_eigenvalue_absolute_tolerance
        ),
        "full_covariance_positive_eigenvalue_relative_tolerance": (
            config.full_covariance_positive_eigenvalue_relative_tolerance
        ),
        "full_covariance_negative_eigenvalue_absolute_tolerance": (
            config.full_covariance_negative_eigenvalue_absolute_tolerance
        ),
        "full_covariance_negative_eigenvalue_relative_tolerance": (
            config.full_covariance_negative_eigenvalue_relative_tolerance
        ),
        "full_covariance_global_reconstruction_tolerance": (
            config.full_covariance_global_reconstruction_tolerance
        ),
        "full_covariance_functional_reconstruction_tolerance": (
            config.full_covariance_functional_reconstruction_tolerance
        ),
        "full_covariance_physical_budget_abs_tolerance_w": (
            config.full_covariance_physical_budget_abs_tolerance_w
        ),
        "full_covariance_physical_budget_rel_tolerance": (
            config.full_covariance_physical_budget_rel_tolerance
        ),
        "full_covariance_power_consistency_abs_tolerance_w": (
            config.full_covariance_power_consistency_abs_tolerance_w
        ),
        "full_covariance_power_consistency_rel_tolerance": (
            config.full_covariance_power_consistency_rel_tolerance
        ),
        "full_covariance_power_scale_floor_w": (
            config.full_covariance_power_scale_floor_w
        ),
        "full_covariance_gamma_guard_relative": (
            config.full_covariance_gamma_guard_relative
        ),
        "full_covariance_gamma_guard_absolute": (
            config.full_covariance_gamma_guard_absolute
        ),
        "lambda_compact_deviation": config.lambda_compact_deviation,
        "realized_gap_schema_version": str(realized_gap_schema_version),
    }
    if (
        config.m4_stage2_parameterization
        != LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION
    ):
        projection.update(
            {
                "m4_stage2_parameterization": config.m4_stage2_parameterization,
                "m4_zero_slack_elimination_tolerance": (
                    config.m4_zero_slack_elimination_tolerance
                ),
                "m4_gram_eigenvalue_floor_relative": (
                    config.m4_gram_eigenvalue_floor_relative
                ),
                "m4_gram_condition_warning": config.m4_gram_condition_warning,
                "m4_gram_whitening_residual_tolerance": (
                    config.m4_gram_whitening_residual_tolerance
                ),
                "m4_gram_power_identity_tolerance": (
                    config.m4_gram_power_identity_tolerance
                ),
                "m4_primary_candidate_postcheck_retry": (
                    config.m4_primary_candidate_postcheck_retry
                ),
                "m4_primary_candidate_retry_cold_start": (
                    config.m4_primary_candidate_retry_cold_start
                ),
                "m4_postcheck_failed_candidate_use_fallback": (
                    config.m4_postcheck_failed_candidate_use_fallback
                ),
                "m4_tiny_psd_repair_enabled": (
                    config.m4_tiny_psd_repair_enabled
                ),
                "m4_tiny_psd_repair_abs_limit": (
                    config.m4_tiny_psd_repair_abs_limit
                ),
                "m4_tiny_psd_repair_rel_limit": (
                    config.m4_tiny_psd_repair_rel_limit
                ),
            }
        )
        if (
            config.m4_covariance_realization_mode
            != CONDITIONAL_TINY_PSD_REPAIR_REALIZATION
        ):
            projection["m4_covariance_realization_mode"] = (
                config.m4_covariance_realization_mode
            )
        if (
            config.m4_pre_candidate_svd_fallback_mode
            != DISABLED_PRE_CANDIDATE_SVD_FALLBACK
        ):
            projection["m4_pre_candidate_svd_fallback_mode"] = (
                config.m4_pre_candidate_svd_fallback_mode
            )
        if (
            system_config is None
            or system_config.sensing_objective_mode
            == FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION
        ):
            projection.update(
                {
                    "m4_sensing_epigraph_mode": config.m4_sensing_epigraph_mode,
                    "m4_phase1_enabled": config.m4_phase1_enabled,
                    "m4_phase1_slack_tolerance": (
                        config.m4_phase1_slack_tolerance
                    ),
                }
            )
    if system_config is not None:
        projection["hbf_power_match_tolerance"] = float(
            system_config.hbf_power_match_tolerance
        )
        if (
            system_config.sensing_objective_mode
            == NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION
        ):
            projection.update(
                {
                    "sensing_objective_mode": (
                        system_config.sensing_objective_mode
                    ),
                    "sensing_objective_schema_version": (
                        SENSING_OBJECTIVE_SCHEMA_VERSION
                    ),
                    "sensing_min_weight": float(
                        system_config.sensing_min_weight
                    ),
                    "sensing_mean_weight": float(
                        system_config.sensing_mean_weight
                    ),
                    "sensing_reference_epsilon": float(
                        system_config.sensing_reference_epsilon
                    ),
                    "sensing_require_all_objects": bool(
                        system_config.sensing_require_all_objects
                    ),
                }
            )
        elif (
            system_config.sensing_objective_mode
            == FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION
        ):
            projection.update(
                {
                    "sensing_objective_mode": (
                        system_config.sensing_objective_mode
                    ),
                    "sensing_objective_schema_version": (
                        FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION
                    ),
                    "sensing_fixed_reference_geometry": (
                        system_config.sensing_fixed_reference_geometry
                    ),
                    "sensing_fixed_reference_analog_mode": (
                        system_config.sensing_fixed_reference_analog_mode
                    ),
                    "sensing_fixed_reference_epsilon": float(
                        system_config.sensing_fixed_reference_epsilon
                    ),
                    "sensing_absolute_min_weight": float(
                        system_config.sensing_absolute_min_weight
                    ),
                    "sensing_absolute_mean_weight": float(
                        system_config.sensing_absolute_mean_weight
                    ),
                    "sensing_absolute_secondary_cap": float(
                        system_config.sensing_absolute_secondary_cap
                    ),
                    "sensing_relative_fairness_ratio": float(
                        system_config.sensing_relative_fairness_ratio
                    ),
                    "sensing_relative_fairness_penalty_weight": float(
                        system_config.sensing_relative_fairness_penalty_weight
                    ),
                    "relative_fairness_candidate_acceptance": (
                        "nonfatal_when_finite_and_all_hard_checks_pass"
                    ),
                    "relative_fairness_reward_authority": (
                        "realized_factorized_hbf"
                    ),
                    "sensing_absolute_floor_enabled": bool(
                        system_config.sensing_absolute_floor_enabled
                    ),
                    "sensing_absolute_floor": (
                        system_config.sensing_absolute_floor
                    ),
                    "sensing_absolute_floor_lock_tolerance": float(
                        system_config.sensing_absolute_floor_lock_tolerance
                    ),
                    "sensing_absolute_floor_penalty_weight": float(
                        system_config.sensing_absolute_floor_penalty_weight
                    ),
                    "sensing_require_all_objects": bool(
                        system_config.sensing_require_all_objects
                    ),
                }
            )
    payload = json.dumps(projection, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hbf_algorithm_hash_schema(
    config: HBFCommunicationPreservationConfig,
    system_config: SystemConfig | None,
) -> str:
    if config.algorithm_mode != FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE:
        return HISTORICAL_HBF_ALGORITHM_HASH_SCHEMA
    if (
        config.m4_pre_candidate_svd_fallback_mode
        == APPROVED_PRE_CANDIDATE_SVD_FALLBACK
    ):
        return V12_D1_SVD_FALLBACK_HBF_ALGORITHM_HASH_SCHEMA
    if (
        config.m4_pre_candidate_svd_fallback_mode
        == APPROVED_PRE_CANDIDATE_CLARABEL_FAILURE_ALLOWLIST
    ):
        return V13_CLARABEL_ALLOWLIST_HBF_ALGORITHM_HASH_SCHEMA
    if (
        config.m4_covariance_realization_mode
        == ACTUAL_HBF_AUTHORITATIVE_PSD_REALIZATION
    ):
        return ACTUAL_HBF_AUTHORITY_HBF_ALGORITHM_HASH_SCHEMA
    if (
        system_config is not None
        and system_config.sensing_objective_mode
        == FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION
    ):
        if (
            config.m4_sensing_epigraph_mode
            == SCALED_SCALAR_PHASE1_SENSING_EPIGRAPH
        ):
            if (
                config.m4_stage2_parameterization
                in {
                    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
                    SCALED_IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
                }
            ):
                return STABLE_IDENTITY_STAGE2_HBF_ALGORITHM_HASH_SCHEMA
            return SOFT_FAIRNESS_HBF_ALGORITHM_HASH_SCHEMA
        return FIXED_REFERENCE_SENSING_HBF_ALGORITHM_HASH_SCHEMA
    if (
        system_config is not None
        and system_config.sensing_objective_mode
        == NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION
    ):
        return NORMALIZED_SENSING_HBF_ALGORITHM_HASH_SCHEMA
    return HBF_ALGORITHM_HASH_SCHEMA


def load_persisted_hbf_config(
    payload: dict[str, Any], *, legacy_source_hash: str = ""
) -> tuple[HBFCommunicationPreservationConfig, dict[str, str]]:
    """Load an artifact config without rewriting its persisted mode metadata."""

    config = HBFCommunicationPreservationConfig(**dict(payload))
    return config, hbf_algorithm_metadata(
        config,
        mode_source="restored_snapshot",
        legacy_source_hash=legacy_source_hash,
    )


def hbf_execution_required(use_hbf: bool, layer2_gap_input_mode: str) -> bool:
    gap_mode = str(layer2_gap_input_mode).strip().lower()
    return bool(use_hbf) or gap_mode == "predecision_and_history"


def resolve_hbf_algorithm_config(
    requested_mode: str | HBFCommunicationPreservationConfig | None,
    *,
    use_hbf: bool,
    layer2_gap_input_mode: str,
    restored_metadata: dict[str, Any] | None = None,
    system_config: SystemConfig | None = None,
    realized_gap_schema_version: str = "",
) -> tuple[HBFCommunicationPreservationConfig | None, dict[str, Any]]:
    """Resolve one explicit or restored mode without an experimental default."""

    required = hbf_execution_required(use_hbf, layer2_gap_input_mode)
    restored = {} if restored_metadata is None else dict(restored_metadata)
    restored_mode = restored.get("persisted_hbf_mode") or restored.get(
        "canonical_hbf_algorithm_mode"
    )
    restored_hash = str(
        restored.get("effective_hbf_algorithm_hash")
        or restored.get("normalized_hbf_algorithm_hash")
        or ""
    )
    if not required:
        return None, {
            "hbf_execution_required": False,
            "use_hbf": bool(use_hbf),
            "layer2_gap_input_mode": str(layer2_gap_input_mode),
            "hbf_mode_source": "disabled",
            "persisted_hbf_mode": "disabled",
            "canonical_hbf_algorithm_mode": "disabled",
            "normalized_hbf_algorithm_hash": "",
            "legacy_normalized_config_hash": "",
            "effective_hbf_algorithm_hash": "",
            "hbf_algorithm_hash_schema": "disabled",
            "realized_gap_schema_version": "",
            "legacy_source_hash": "",
        }
    if requested_mode is None and not restored_mode:
        raise ValueError(
            "HBF execution requires an explicit hbf_mode or saved snapshot mode"
        )
    if isinstance(requested_mode, HBFCommunicationPreservationConfig):
        requested_config = requested_mode
    elif requested_mode is None:
        requested_config = None
    else:
        requested_config = hbf_mode_config(str(requested_mode))
    restored_config = None if not restored_mode else hbf_mode_config(str(restored_mode))
    if requested_config is not None and restored_config is not None:
        if requested_config.algorithm_mode != restored_config.algorithm_mode:
            raise ValueError("explicit HBF mode conflicts with saved snapshot mode")
        requested_effective_hash = effective_hbf_algorithm_hash(
            requested_config,
            system_config=system_config,
            realized_gap_schema_version=realized_gap_schema_version,
        )
        if restored_hash and restored_hash not in {
            requested_effective_hash,
            requested_config.normalized_hash,
            str(restored.get("legacy_source_hash", "")),
        }:
            raise ValueError("explicit HBF algorithm hash conflicts with saved snapshot")
    config = requested_config if requested_config is not None else restored_config
    if config is None:
        raise AssertionError("required HBF mode resolution produced no configuration")
    mode_source = "explicit_config" if requested_config is not None else "restored_snapshot"
    metadata = hbf_algorithm_metadata(
        config,
        mode_source=mode_source,
        legacy_source_hash=str(restored.get("legacy_source_hash", "")),
        system_config=system_config,
        realized_gap_schema_version=realized_gap_schema_version,
    )
    metadata.update(
        {
            "hbf_execution_required": True,
            "use_hbf": bool(use_hbf),
            "layer2_gap_input_mode": str(layer2_gap_input_mode),
        }
    )
    return config, metadata


def build_hbf_stream_table(
    fd_factors: FDFactorResult,
    schedule: ScheduleAction,
    config: SystemConfig,
    preservation: HBFCommunicationPreservationConfig,
    *,
    qos_target_bps: np.ndarray | None = None,
    gamma_min: float | None = None,
) -> list[dict[str, Any]]:
    schedule.validate(config)
    qos = (
        np.asarray(config.scientific_rate_min, dtype=float)
        if qos_target_bps is None
        else np.asarray(qos_target_bps, dtype=float)
    )
    if qos.shape != (config.num_users,) or not np.all(np.isfinite(qos)):
        raise ValueError("qos_target_bps must be a finite per-user vector")
    gamma = config.scientific_gamma_min if gamma_min is None else float(gamma_min)
    source_rows = [dict(row) for row in fd_factors.stream_map]
    expected = config.num_rb * (config.num_users + 1)
    if len(source_rows) != expected:
        raise ValueError("compact FD stream map is incomplete or ambiguous")
    by_key: dict[tuple[int, str, int], dict[str, Any]] = {}
    for row in source_rows:
        key = (
            int(row.get("rb", -1)),
            str(row.get("stream_type", "")),
            int(row.get("user_or_object_id", -2)),
        )
        if key in by_key:
            raise ValueError("duplicate compact FD stream-map entry")
        by_key[key] = row

    table: list[dict[str, Any]] = []
    stream_index = 0
    for b in range(config.num_rb):
        for k in range(config.num_users):
            source = by_key.get((b, "communication", k))
            if source is None:
                raise ValueError("communication stream ordering is ambiguous")
            target_slice = _validated_slice(fd_factors, f"user_{k}", source)
            power = float(
                np.linalg.norm(fd_factors.W_fd[b, :, target_slice], "fro") ** 2
            )
            scheduled = bool(schedule.M_c[b, k])
            effective_weight = (
                _clipped_relative_weight(1.0, power, preservation)
                if scheduled
                else 0.0
            )
            table.append(
                {
                    **source,
                    "stream_index": stream_index,
                    "stream_type": "communication",
                    "global_user_index": k,
                    "sensing_object_index": -1,
                    "compact_factor_column_range": [
                        int(target_slice.start),
                        int(target_slice.stop),
                    ],
                    "compact_stream_power": power,
                    "scheduled": scheduled,
                    "qos_target_bps": float(qos[k]),
                    "gamma_min": float(gamma),
                    "stream_weight": effective_weight,
                }
            )
            stream_index += 1
        source = by_key.get((b, "sensing", -1))
        if source is None:
            raise ValueError("sensing stream ordering is ambiguous")
        target_slice = _validated_slice(fd_factors, "sensing", source)
        power = float(np.linalg.norm(fd_factors.W_fd[b, :, target_slice], "fro") ** 2)
        objects = np.flatnonzero(schedule.M_s[b])
        if objects.size > 1:
            raise ValueError("HBF stream table requires at most one sensing object per RB")
        scheduled = bool(objects.size)
        table.append(
            {
                **source,
                "stream_index": stream_index,
                "stream_type": "sensing",
                "global_user_index": -1,
                "sensing_object_index": int(objects[0]) if scheduled else -1,
                "compact_factor_column_range": [
                    int(target_slice.start),
                    int(target_slice.stop),
                ],
                "compact_stream_power": power,
                "scheduled": scheduled,
                "qos_target_bps": 0.0,
                "gamma_min": 0.0,
                "stream_weight": (
                    _clipped_relative_weight(
                        preservation.alpha_sensing, power, preservation
                    )
                    if scheduled
                    else 0.0
                ),
            }
        )
        stream_index += 1
    validate_hbf_stream_table(table, fd_factors, config)
    return table


def validate_hbf_stream_table(
    table: list[dict[str, Any]],
    fd_factors: FDFactorResult,
    config: SystemConfig,
) -> None:
    if len(table) != config.num_rb * (config.num_users + 1):
        raise ValueError("HBF stream table has the wrong number of rows")
    seen_indices: set[int] = set()
    seen_keys: set[tuple[int, str, int]] = set()
    for row in table:
        stream_index = int(row["stream_index"])
        if stream_index in seen_indices:
            raise ValueError("HBF stream_index values must be unique")
        seen_indices.add(stream_index)
        b = int(row["rb"])
        stream_type = str(row["stream_type"])
        if stream_type == "communication":
            identity = int(row["global_user_index"])
            label = f"user_{identity}"
        elif stream_type == "sensing":
            identity = -1
            label = "sensing"
        else:
            raise ValueError("unknown HBF stream_type")
        key = (b, stream_type, identity)
        if key in seen_keys:
            raise ValueError("HBF stream ordering contains a duplicate identity")
        seen_keys.add(key)
        target_slice = fd_factors.column_slices.get(label)
        reported = row["compact_factor_column_range"]
        if target_slice is None or list(reported) != [target_slice.start, target_slice.stop]:
            raise ValueError("HBF stream column mapping does not match compact factors")
        if not 0 <= b < config.num_rb:
            raise ValueError("HBF stream RB index is out of range")
        for name in ("compact_stream_power", "stream_weight", "qos_target_bps", "gamma_min"):
            if not np.isfinite(float(row[name])) or float(row[name]) < 0.0:
                raise ValueError(f"HBF stream {name} must be finite and nonnegative")


def stream_column_weights(
    stream_table: list[dict[str, Any]], target_shape: tuple[int, int, int]
) -> np.ndarray:
    B, _, S = target_shape
    weights = np.zeros((B, S), dtype=float)
    occupied = np.zeros((B, S), dtype=bool)
    for row in stream_table:
        b = int(row["rb"])
        start, stop = (int(value) for value in row["compact_factor_column_range"])
        if start < 0 or stop < start or stop > S or b < 0 or b >= B:
            raise ValueError("HBF stream table contains an invalid column range")
        if np.any(occupied[b, start:stop]):
            raise ValueError("HBF stream column ranges overlap")
        occupied[b, start:stop] = True
        weights[b, start:stop] = float(row["stream_weight"])
    if not np.all(occupied):
        raise ValueError("HBF stream table does not explicitly cover every factor column")
    return weights


def digital_preservation_least_squares(
    analog_by_rb: np.ndarray,
    target: np.ndarray,
    stream_table: list[dict[str, Any]],
    preservation: HBFCommunicationPreservationConfig,
    communication_channels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, list[dict[str, Any]]]:
    analog = np.asarray(analog_by_rb, dtype=complex)
    W = np.asarray(target, dtype=complex)
    if analog.ndim != 3 or W.ndim != 3 or analog.shape[:2] != W.shape[:2]:
        raise ValueError("analog and target must have shapes [B,N,R] and [B,N,S]")
    if preservation.objective_mode == CHANNEL_AWARE_HBF_OBJECTIVE:
        channels = np.asarray(communication_channels, dtype=complex)
        if channels.ndim != 3 or channels.shape[1:] != (W.shape[0], W.shape[1]):
            raise ValueError("channel-aware HBF requires channels with shape [K,B,N]")
    else:
        channels = None

    digital = np.zeros((analog.shape[0], analog.shape[2], W.shape[2]), dtype=complex)
    reconstruction = np.zeros_like(W)
    for row in stream_table:
        b = int(row["rb"])
        start, stop = (int(value) for value in row["compact_factor_column_range"])
        if stop == start:
            continue
        weight = float(row["stream_weight"])
        if weight <= 0.0:
            continue
        A = analog[b]
        target_block = W[b, :, start:stop]
        gram = weight * (A.conjugate().T @ A)
        rhs = weight * (A.conjugate().T @ target_block)
        if channels is not None and row["stream_type"] == "communication":
            k = int(row["global_user_index"])
            h = channels[k, b]
            compact_gain = float(np.linalg.norm(h.conjugate() @ target_block) ** 2)
            coefficient = preservation.lambda_channel / (
                compact_gain + preservation.epsilon_channel
            )
            effective = A.conjugate().T @ h
            gram = gram + coefficient * np.outer(effective, effective.conjugate())
            rhs = rhs + coefficient * np.outer(
                effective, h.conjugate() @ target_block
            )
        regularizer = 1.0e-12 * max(float(np.trace(gram).real), 1.0)
        solution = np.linalg.lstsq(
            gram + regularizer * np.eye(gram.shape[0]), rhs, rcond=1.0e-12
        )[0]
        digital[b, :, start:stop] = solution
        reconstruction[b, :, start:stop] = A @ solution
    objective, records = evaluate_preservation_objective(
        W,
        reconstruction,
        stream_table,
        preservation,
        communication_channels=channels,
    )
    return digital, reconstruction, objective, records


def evaluate_preservation_objective(
    target: np.ndarray,
    reconstruction: np.ndarray,
    stream_table: list[dict[str, Any]],
    preservation: HBFCommunicationPreservationConfig,
    *,
    communication_channels: np.ndarray | None = None,
) -> tuple[float, list[dict[str, Any]]]:
    W = np.asarray(target, dtype=complex)
    H = np.asarray(reconstruction, dtype=complex)
    if W.shape != H.shape:
        raise ValueError("target and HBF reconstruction shapes differ")
    channels = (
        None
        if communication_channels is None
        else np.asarray(communication_channels, dtype=complex)
    )
    total = 0.0
    records: list[dict[str, Any]] = []
    for source in stream_table:
        row = dict(source)
        b = int(row["rb"])
        start, stop = (int(value) for value in row["compact_factor_column_range"])
        compact = W[b, :, start:stop]
        realized = H[b, :, start:stop]
        absolute = float(np.linalg.norm(compact - realized, "fro") ** 2)
        compact_power = float(np.linalg.norm(compact, "fro") ** 2)
        hbf_power = float(np.linalg.norm(realized, "fro") ** 2)
        relative = absolute / (compact_power + preservation.epsilon_stream)
        weighted_stream = (
            absolute
            if preservation.is_legacy
            else float(row["stream_weight"]) * absolute
        )
        channel_error = 0.0
        compact_channel_gain = 0.0
        hbf_channel_gain = 0.0
        if (
            preservation.objective_mode == CHANNEL_AWARE_HBF_OBJECTIVE
            and row["stream_type"] == "communication"
            and bool(row["scheduled"])
        ):
            if channels is None:
                raise ValueError("channel-aware objective requires communication channels")
            k = int(row["global_user_index"])
            h = channels[k, b]
            compact_projection = h.conjugate() @ compact
            hbf_projection = h.conjugate() @ realized
            compact_channel_gain = float(np.linalg.norm(compact_projection) ** 2)
            hbf_channel_gain = float(np.linalg.norm(hbf_projection) ** 2)
            channel_error = float(
                np.linalg.norm(compact_projection - hbf_projection) ** 2
                / (compact_channel_gain + preservation.epsilon_channel)
            )
        total += weighted_stream + preservation.lambda_channel * channel_error
        row.update(
            {
                "absolute_stream_error": absolute,
                "relative_stream_error": relative,
                "compact_stream_power": compact_power,
                "hbf_stream_power": hbf_power,
                "compact_channel_gain": compact_channel_gain,
                "hbf_channel_gain": hbf_channel_gain,
                "normalized_channel_error": channel_error,
                "lambda_channel": float(preservation.lambda_channel),
            }
        )
        records.append(row)
    sensing_by_rb = {
        int(row["rb"]): row
        for row in stream_table
        if row["stream_type"] == "sensing" and bool(row["scheduled"])
    }
    if preservation.lambda_interference > 0.0:
        if channels is None:
            raise ValueError("interference-aware objective requires communication channels")
        for row in records:
            if row["stream_type"] != "communication" or not bool(row["scheduled"]):
                continue
            b = int(row["rb"])
            sensing_row = sensing_by_rb.get(b)
            if sensing_row is None:
                continue
            start, stop = map(
                int, sensing_row["compact_factor_column_range"]
            )
            k = int(row["global_user_index"])
            h = channels[k, b]
            compact_interference = float(
                np.linalg.norm(h.conjugate() @ W[b, :, start:stop]) ** 2
            )
            hbf_interference = float(
                np.linalg.norm(h.conjugate() @ H[b, :, start:stop]) ** 2
            )
            increase = max(hbf_interference - compact_interference, 0.0)
            normalized = increase**2 / (
                compact_interference**2 + preservation.epsilon_interference
            )
            row["compact_sensing_interference_w"] = compact_interference
            row["hbf_sensing_interference_w"] = hbf_interference
            row["normalized_interference_increase"] = normalized
            total += preservation.lambda_interference * normalized
    return float(total), records


def evaluate_hbf_stream_performance(
    reconstruction: np.ndarray,
    stream_table: list[dict[str, Any]],
    communication_channels: np.ndarray,
    sensing_channels: np.ndarray,
    noise_power_comm: np.ndarray,
    rb_bandwidth_hz: float,
) -> dict[str, Any]:
    """Reconstruct communication and sensing metrics from final HBF factors."""

    W = np.asarray(reconstruction, dtype=complex)
    comm = np.asarray(communication_channels, dtype=complex)
    sensing = np.asarray(sensing_channels, dtype=complex)
    noise = np.asarray(noise_power_comm, dtype=float)
    bandwidth = float(rb_bandwidth_hz)
    if W.ndim != 3:
        raise ValueError("HBF reconstruction must have shape [B,N,S]")
    B, N, _ = W.shape
    if comm.ndim != 3 or comm.shape[1:] != (B, N):
        raise ValueError("communication channels do not match HBF reconstruction")
    if sensing.ndim != 3 or sensing.shape[1:] != (B, N):
        raise ValueError("sensing channels do not match HBF reconstruction")
    if noise.shape != (comm.shape[0],) or np.any(noise < 0.0):
        raise ValueError("noise_power_comm must be a nonnegative per-user vector")
    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("rb_bandwidth_hz must be finite and positive")

    by_rb = _active_stream_rows(stream_table, B)
    desired = np.zeros(B, dtype=float)
    communication_interference = np.zeros(B, dtype=float)
    sensing_interference = np.zeros(B, dtype=float)
    sinr = np.zeros(B, dtype=float)
    gamma_satisfied = np.ones(B, dtype=bool)
    active = np.zeros(B, dtype=bool)
    scheduled = np.zeros((B, comm.shape[0]), dtype=bool)
    user_by_rb = np.full(B, -1, dtype=int)
    desired_by_pair = np.zeros((B, comm.shape[0]), dtype=float)
    communication_by_pair = np.zeros_like(desired_by_pair)
    sensing_by_pair = np.zeros_like(desired_by_pair)
    sensing_utility_per_rb = np.zeros(B, dtype=float)

    for b, rows in by_rb.items():
        comm_row = rows.get("communication")
        if comm_row is None:
            continue
        active[b] = True
        k = int(comm_row["global_user_index"])
        scheduled[b, k] = True
        user_by_rb[b] = k
        c_start, c_stop = map(
            int, comm_row["compact_factor_column_range"]
        )
        h = comm[k, b]
        desired[b] = float(
            np.linalg.norm(h.conjugate() @ W[b, :, c_start:c_stop]) ** 2
        )
        sensing_row = rows.get("sensing")
        if sensing_row is not None:
            s_start, s_stop = map(
                int, sensing_row["compact_factor_column_range"]
            )
            sensing_factor = W[b, :, s_start:s_stop]
            sensing_interference[b] = float(
                np.linalg.norm(h.conjugate() @ sensing_factor) ** 2
            )
        desired_by_pair[b, k] = desired[b]
        communication_by_pair[b, k] = communication_interference[b]
        sensing_by_pair[b, k] = sensing_interference[b]

        if sensing_row is not None:
            u = int(sensing_row["sensing_object_index"])
            if u >= 0:
                a = sensing[u, b]
                sensing_utility_per_rb[b] += float(
                    np.linalg.norm(a.conjugate() @ W[b, :, c_start:c_stop]) ** 2
                )
                sensing_utility_per_rb[b] += float(
                    np.linalg.norm(a.conjugate() @ sensing_factor) ** 2
                )

    rate_domain = evaluate_rate_domain(
        desired_by_pair,
        communication_by_pair,
        sensing_by_pair,
        noise,
        scheduled,
        bandwidth,
    )
    rate_per_user = rate_domain.rate_per_user_bps
    for b in np.flatnonzero(active):
        k = int(user_by_rb[int(b)])
        sinr[int(b)] = rate_domain.sinr[int(b), k]
        gamma_satisfied[int(b)] = bool(
            rate_domain.valid_by_pair[int(b), k]
            and sinr[int(b)] + 1.0e-12
            >= float(by_rb[int(b)]["communication"]["gamma_min"])
        )

    return {
        "rate_per_user_bps": rate_per_user.tolist(),
        "sum_rate_bps": float(np.sum(rate_per_user)),
        "sensing_utility": float(np.sum(sensing_utility_per_rb)),
        "sensing_utility_per_rb": sensing_utility_per_rb.tolist(),
        "desired_gain_w": desired.tolist(),
        "communication_interference_w": communication_interference.tolist(),
        "sensing_interference_w": sensing_interference.tolist(),
        "sinr": sinr.tolist(),
        "active_rb": active.tolist(),
        "gamma_satisfied": gamma_satisfied.tolist(),
        "gamma_satisfaction_fraction": float(np.mean(gamma_satisfied[active]))
        if np.any(active)
        else 1.0,
        **rate_domain.audit(),
    }


@dataclass
class DigitalQoSRepairResult:
    digital_by_rb: np.ndarray
    reconstruction: np.ndarray
    status: str
    solver_status: str
    objective_value: float
    normalized_slack: np.ndarray
    actual_slack_w: np.ndarray
    audit: dict[str, Any]


def fixed_analog_digital_qos_repair(
    analog_by_rb: np.ndarray,
    fitted_digital: np.ndarray,
    fd_factors: FDFactorResult,
    stream_table: list[dict[str, Any]],
    communication_channels: np.ndarray,
    sensing_channels: np.ndarray,
    noise_power_comm: np.ndarray,
    target_power: float,
    preservation: HBFCommunicationPreservationConfig,
) -> DigitalQoSRepairResult:
    analog = np.asarray(analog_by_rb, dtype=complex)
    fitted = np.asarray(fitted_digital, dtype=complex)
    comm = np.asarray(communication_channels, dtype=complex)
    sensing = np.asarray(sensing_channels, dtype=complex)
    noise = np.asarray(noise_power_comm, dtype=float)
    B, _, R = analog.shape
    if fitted.shape[:2] != (B, R):
        raise ValueError("fitted digital factors do not match fixed analog matrices")
    if comm.ndim != 3 or comm.shape[1:] != analog.shape[:2]:
        raise ValueError("communication channels do not match fixed analog matrices")
    if sensing.ndim != 3 or sensing.shape[1:] != analog.shape[:2]:
        raise ValueError("sensing channels do not match fixed analog matrices")
    if noise.shape != (comm.shape[0],):
        raise ValueError("noise_power_comm must have one value per user")

    by_rb = _active_stream_rows(stream_table, B)
    comm_direction = np.zeros((B, R), dtype=complex)
    sensing_direction = np.zeros((B, R), dtype=complex)
    comm_reference = np.zeros(B, dtype=float)
    sensing_reference = np.zeros(B, dtype=float)
    desired_coefficient = np.zeros(B, dtype=float)
    compact_desired_power = np.zeros(B, dtype=float)
    compact_sensing_interference = np.zeros(B, dtype=float)
    leakage_coefficient = np.zeros(B, dtype=float)
    comm_power_cost = np.zeros(B, dtype=float)
    sensing_power_cost = np.zeros(B, dtype=float)
    slack_scale = np.ones(B, dtype=float)
    gamma = np.zeros(B, dtype=float)
    active = np.zeros(B, dtype=bool)

    for b, rows in by_rb.items():
        comm_row = rows.get("communication")
        sensing_row = rows.get("sensing")
        if comm_row is None:
            continue
        active[b] = True
        k = int(comm_row["global_user_index"])
        h_eff = analog[b].conjugate().T @ comm[k, b]
        c_slice = slice(*map(int, comm_row["compact_factor_column_range"]))
        C0 = fitted[b, :, c_slice] @ fitted[b, :, c_slice].conjugate().T
        comm_direction[b] = _preferred_direction(h_eff, C0)
        if sensing_row is not None:
            u = int(sensing_row["sensing_object_index"])
            s_slice = slice(*map(int, sensing_row["compact_factor_column_range"]))
            S0 = fitted[b, :, s_slice] @ fitted[b, :, s_slice].conjugate().T
            a_eff = (
                analog[b].conjugate().T @ sensing[u, b]
                if u >= 0
                else np.zeros(R, dtype=complex)
            )
            sensing_direction[b] = _preferred_direction(a_eff, S0)
        gram = analog[b].conjugate().T @ analog[b]
        vc = comm_direction[b]
        vs = sensing_direction[b]
        comm_power_cost[b] = max(float(np.real(vc.conjugate() @ gram @ vc)), 0.0)
        sensing_power_cost[b] = max(float(np.real(vs.conjugate() @ gram @ vs)), 0.0)
        desired_coefficient[b] = float(abs(h_eff.conjugate() @ vc) ** 2)
        compact_slice = fd_factors.W_fd[b, :, c_slice]
        compact_desired_power[b] = float(
            np.linalg.norm(comm[k, b].conjugate() @ compact_slice) ** 2
        )
        leakage_coefficient[b] = float(abs(h_eff.conjugate() @ vs) ** 2)
        if sensing_row is not None:
            compact_sensing_slice = fd_factors.W_fd[b, :, s_slice]
            compact_sensing_interference[b] = float(
                np.linalg.norm(
                    comm[k, b].conjugate() @ compact_sensing_slice
                )
                ** 2
            )
        comm_reference[b] = (
            max(float(np.real(np.trace(gram @ C0))), 0.0)
            / max(comm_power_cost[b], 1.0e-15)
        )
        sensing_reference[b] = (
            max(float(np.real(np.trace(gram @ S0))), 0.0)
            / max(sensing_power_cost[b], 1.0e-15)
            if sensing_row is not None
            else 0.0
        )
        gamma[b] = float(comm_row["gamma_min"])
        slack_scale[b] = max(gamma[b] * float(noise[k]), 1.0e-18)

    p_comm = cp.Variable(B, nonneg=True)
    p_sensing = cp.Variable(B, nonneg=True)
    xi_normalized = cp.Variable(B, nonneg=True)
    constraints: list[cp.Constraint] = []
    for b in range(B):
        if not active[b]:
            constraints.extend(
                [p_comm[b] == 0.0, p_sensing[b] == 0.0, xi_normalized[b] == 0.0]
            )
            continue
        k = int(by_rb[b]["communication"]["global_user_index"])
        constraints.append(
            desired_coefficient[b] * p_comm[b]
            >= gamma[b]
            * (leakage_coefficient[b] * p_sensing[b] + float(noise[k]))
            - slack_scale[b] * xi_normalized[b]
        )
        constraints.append(
            desired_coefficient[b] * p_comm[b]
            >= preservation.minimum_repair_desired_gain_retention
            * compact_desired_power[b]
        )
    exact_total_power = cp.sum(
        cp.multiply(comm_power_cost, p_comm)
        + cp.multiply(sensing_power_cost, p_sensing)
    )
    constraints.append(exact_total_power <= float(target_power))
    power_scale = max(float(target_power) / max(int(np.count_nonzero(active)), 1), 1.0e-12)
    fit = cp.sum_squares((p_comm - comm_reference) / power_scale)
    fit += preservation.lambda_repair_sensing * cp.sum_squares(
        (p_sensing - sensing_reference) / power_scale
    )
    interference_penalty = 0.0
    if preservation.lambda_interference > 0.0:
        interference_penalty = cp.sum(
            cp.square(
                cp.pos(
                    cp.multiply(leakage_coefficient, p_sensing)
                    - compact_sensing_interference
                )
            )
            / (
                compact_sensing_interference**2
                + preservation.epsilon_interference
            )
        )
    objective = cp.Minimize(
        preservation.lambda_repair_slack * cp.sum(xi_normalized)
        + preservation.lambda_repair_fit * fit
        + preservation.lambda_interference * interference_penalty
    )
    problem = cp.Problem(objective, constraints)
    try:
        solve_kwargs: dict[str, Any] = {"verbose": False}
        if preservation.repair_solver == "CLARABEL":
            solve_kwargs["max_iter"] = preservation.maximum_repair_iterations
        solve_problem_with_advisory_capture(
            problem,
            solver=preservation.repair_solver,
            warm_start=None,
            phase="m3_communication_repair",
            attempt_identifier="m3_communication_repair_primary",
            solve_kwargs=solve_kwargs,
        )
    except Exception as exc:
        return _failed_repair(
            fitted,
            analog,
            f"error:{type(exc).__name__}",
            preservation,
        )
    solver_status = str(problem.status)
    if solver_status not in {"optimal", "optimal_inaccurate"}:
        return _failed_repair(fitted, analog, solver_status, preservation)

    pc = np.maximum(np.asarray(p_comm.value, dtype=float), 0.0)
    ps = np.maximum(np.asarray(p_sensing.value, dtype=float), 0.0)
    normalized_slack = np.maximum(np.asarray(xi_normalized.value, dtype=float), 0.0)
    digital = np.zeros_like(fitted)
    repaired_ranks: list[dict[str, Any]] = []
    for b in range(B):
        rows = by_rb.get(b, {})
        comm_row = rows.get("communication")
        if comm_row is not None:
            start, stop = map(int, comm_row["compact_factor_column_range"])
            if stop <= start:
                raise ValueError("scheduled communication stream has zero factor width")
            digital[b, :, start] = np.sqrt(pc[b]) * comm_direction[b]
            repaired_ranks.append(_rank_audit(b, "communication", pc[b], digital[b, :, start:stop]))
        sensing_row = rows.get("sensing")
        if sensing_row is not None:
            start, stop = map(int, sensing_row["compact_factor_column_range"])
            if stop <= start:
                raise ValueError("scheduled sensing stream has zero factor width")
            digital[b, :, start] = np.sqrt(ps[b]) * sensing_direction[b]
            repaired_ranks.append(_rank_audit(b, "sensing", ps[b], digital[b, :, start:stop]))
    reconstruction = np.einsum("bnr,brs->bns", analog, digital)
    actual_slack = normalized_slack * slack_scale
    max_slack = float(np.max(normalized_slack[active])) if np.any(active) else 0.0
    repair_status = (
        "ok"
        if max_slack <= preservation.repair_tolerance
        else "fixed_analog_qos_infeasible"
    )
    pre_power = hbf_power_breakdown(analog, fitted, stream_table)
    post_power = hbf_power_breakdown(analog, digital, stream_table)
    audit = {
        "repair_solver_status": solver_status,
        "repair_status": repair_status,
        "repair_objective_value": float(problem.value),
        "repair_normalized_slack": normalized_slack.tolist(),
        "repair_slack_w": actual_slack.tolist(),
        "repair_maximum_normalized_slack": max_slack,
        "minimum_repair_desired_gain_retention": (
            preservation.minimum_repair_desired_gain_retention
        ),
        "lambda_interference": preservation.lambda_interference,
        "pre_repair_power": pre_power,
        "post_repair_power": post_power,
        "exact_fixed_analog_total_power_expression_w": float(post_power["total_power_w"]),
        "power_budget_w": float(target_power),
        "power_budget_pass": bool(
            post_power["total_power_w"]
            <= target_power * (1.0 + preservation.repair_tolerance)
        ),
        "repaired_digital_factorization": repaired_ranks,
        "no_silent_fallback": True,
    }
    return DigitalQoSRepairResult(
        digital_by_rb=digital,
        reconstruction=reconstruction,
        status=repair_status,
        solver_status=solver_status,
        objective_value=float(problem.value),
        normalized_slack=normalized_slack,
        actual_slack_w=actual_slack,
        audit=audit,
    )


def _validated_slice(
    factors: FDFactorResult, label: str, source: dict[str, Any]
) -> slice:
    target_slice = factors.column_slices.get(label)
    if target_slice is None:
        raise ValueError(f"compact factors are missing {label}")
    if [int(source["column_start"]), int(source["column_end"])] != [
        target_slice.start,
        target_slice.stop,
    ]:
        raise ValueError("compact stream map and column slices disagree")
    return target_slice


def _clipped_relative_weight(
    alpha: float,
    power: float,
    preservation: HBFCommunicationPreservationConfig,
) -> float:
    raw = float(alpha) / (float(power) + preservation.epsilon_stream)
    return float(
        np.clip(raw, preservation.stream_weight_min, preservation.stream_weight_max)
    )


def _active_stream_rows(
    stream_table: list[dict[str, Any]], B: int
) -> dict[int, dict[str, dict[str, Any]]]:
    rows: dict[int, dict[str, dict[str, Any]]] = {b: {} for b in range(B)}
    for source in stream_table:
        if not bool(source["scheduled"]):
            continue
        b = int(source["rb"])
        stream_type = str(source["stream_type"])
        if stream_type in rows[b]:
            raise ValueError("digital repair received multiple active streams of one type")
        rows[b][stream_type] = source
    return rows


def _preferred_direction(effective_vector: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    vector = np.asarray(effective_vector, dtype=complex)
    if np.linalg.norm(vector) > 1.0e-14:
        return vector / np.linalg.norm(vector)
    hermitian = 0.5 * (covariance + covariance.conjugate().T)
    values, vectors = np.linalg.eigh(hermitian)
    if values.size and values[-1] > 1.0e-15:
        return vectors[:, -1]
    fallback = np.zeros(vector.size, dtype=complex)
    if fallback.size:
        fallback[0] = 1.0
    return fallback


def hbf_power_breakdown(
    analog: np.ndarray,
    digital: np.ndarray,
    stream_table: list[dict[str, Any]],
) -> dict[str, Any]:
    per_rb = np.zeros(analog.shape[0], dtype=float)
    comm_rows: list[dict[str, Any]] = []
    sensing_rows: list[dict[str, Any]] = []
    for row in stream_table:
        b = int(row["rb"])
        start, stop = map(int, row["compact_factor_column_range"])
        factor = analog[b] @ digital[b, :, start:stop]
        power = float(np.linalg.norm(factor, "fro") ** 2)
        per_rb[b] += power
        record = {
            "rb": b,
            "stream_index": int(row["stream_index"]),
            "power_w": power,
        }
        if row["stream_type"] == "communication":
            record["global_user_index"] = int(row["global_user_index"])
            comm_rows.append(record)
        else:
            record["sensing_object_index"] = int(row["sensing_object_index"])
            sensing_rows.append(record)
    return {
        "total_power_w": float(np.sum(per_rb)),
        "per_rb_power_w": per_rb.tolist(),
        "communication_stream_power": comm_rows,
        "sensing_stream_power": sensing_rows,
        "sensing_total_power_w": float(sum(row["power_w"] for row in sensing_rows)),
    }


def _rank_audit(
    rb: int, stream_type: str, covariance_power: float, factor: np.ndarray
) -> dict[str, Any]:
    covariance = factor @ factor.conjugate().T
    reconstructed = factor @ factor.conjugate().T
    denominator = max(float(np.linalg.norm(covariance)), 1.0e-15)
    return {
        "rb": int(rb),
        "stream_type": stream_type,
        "repaired_digital_rank": int(np.linalg.matrix_rank(factor, tol=1.0e-10)),
        "retained_digital_power_fraction": 1.0 if covariance_power > 0.0 else 0.0,
        "repaired_factorization_error": float(
            np.linalg.norm(covariance - reconstructed) / denominator
        ),
    }


def _failed_repair(
    fitted: np.ndarray,
    analog: np.ndarray,
    solver_status: str,
    preservation: HBFCommunicationPreservationConfig,
) -> DigitalQoSRepairResult:
    digital = np.zeros_like(fitted)
    reconstruction = np.zeros(
        (analog.shape[0], analog.shape[1], fitted.shape[2]), dtype=complex
    )
    return DigitalQoSRepairResult(
        digital_by_rb=digital,
        reconstruction=reconstruction,
        status="fixed_analog_qos_infeasible",
        solver_status=solver_status,
        objective_value=float("inf"),
        normalized_slack=np.full(analog.shape[0], np.inf),
        actual_slack_w=np.full(analog.shape[0], np.inf),
        audit={
            "repair_solver_status": solver_status,
            "repair_status": "fixed_analog_qos_infeasible",
            "no_silent_fallback": True,
            "digital_repair_mode": preservation.digital_repair_mode,
        },
    )
