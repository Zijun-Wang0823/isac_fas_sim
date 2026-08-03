from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass, replace
import hashlib
import json
from typing import Any, Iterable

import numpy as np

from core.sensing_objective import FixedSensingReference
from core.types import (
    FDFactorResult,
    HBFIterationRecord,
    HBFResult,
    ScheduleAction,
    SystemConfig,
)
from solvers.hbf_communication_preservation import (
    APPROVED_PRE_CANDIDATE_CLARABEL_FAILURE_ALLOWLIST,
    APPROVED_PRE_CANDIDATE_SVD_FALLBACK,
    CHANNEL_AWARE_HBF_OBJECTIVE,
    FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE,
    FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE,
    GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    HBFCommunicationPreservationConfig,
    HISTORICAL_HBF_ALGORITHM_HASH_SCHEMA,
    default_qos_aware_hbf_config,
    resolve_hbf_algorithm_provenance,
    digital_preservation_least_squares,
    evaluate_hbf_stream_performance,
    evaluate_preservation_objective,
    fixed_analog_digital_qos_repair,
    hbf_power_breakdown,
    stream_column_weights,
)
from solvers.stage2_scaled_identity import (
    V12_APPROVED_EXCEPTION_MESSAGE,
    V12_APPROVED_EXCEPTION_TYPE,
    V12_D1_FALLBACK_BASIS_NAME,
    V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
    V9_SCALED_IDENTITY_BASIS_NAME,
    approved_v13_clarabel_failure_signature,
    stage2_numerical_contract_metadata,
)
from solvers.hbf_full_covariance import (
    solve_fixed_analog_full_covariance_sensing_first,
)
from solvers.hbf_analog_refinement import (
    A0_MODE,
    AnalogDesignConfig,
    analog_hash_metadata,
)
from solvers.fd_sdp import _sensing_weights
from solvers.hbf_hardware import (
    AvailableArrayView,
    HBFAnalogParameters,
    HBFHardwareConfig,
    default_group_to_rf_assignment,
    validate_group_assignment,
)
from solvers.power_accounting import (
    FD_POWER_CONVENTION,
    factor_total_power,
    power_match_error,
    power_match_pass,
)


LS_RCOND = 1.0e-10
APPROVED_PRE_CANDIDATE_SVD_PANIC = "APPROVED_PRE_CANDIDATE_SVD_PANIC"
APPROVED_PRE_CANDIDATE_CLARABEL_INSUFFICIENT_PROGRESS = (
    "APPROVED_PRE_CANDIDATE_CLARABEL_INSUFFICIENT_PROGRESS"
)


def _pre_candidate_structural_checks(
    audit: dict[str, Any],
    *,
    enabled: bool,
    fallback_already_attempted: bool,
) -> dict[str, bool]:
    attempts = list(audit.get("stage2_solver_attempts_before_candidate", []))
    attempt = attempts[0] if len(attempts) == 1 else {}
    required_hashes = (
        "unscaled_A_semantic_hash",
        "unscaled_b_hash",
        "unscaled_c_hash",
        "stage2_cone_layout_hash",
        "stage2_column_scale_hash",
        "stage2_row_scale_hash",
        "stage2_scaled_A_semantic_hash",
        "stage2_scaled_b_hash",
        "stage2_scaled_c_hash",
    )
    return {
        "fallback_enabled": bool(enabled),
        "fallback_not_previously_attempted": not fallback_already_attempted,
        "one_primary_attempt": len(attempts) == 1,
        "primary_solver_clarabel": str(attempt.get("solver", "")).upper()
        == "CLARABEL",
        "primary_attempt_cold": attempt.get("warm_start") is False,
        "primary_attempt_exception": str(attempt.get("status", "")).lower()
        == "exception",
        "candidate_count_zero": int(audit.get("stage2_candidate_count", -1)) == 0,
        "candidate_not_checked": not bool(attempt.get("candidate_checked", False)),
        "candidate_attempts_absent": not bool(
            audit.get("stage2_candidate_attempts", [])
        ),
        "mapped_covariance_absent": not bool(
            audit.get("stage2_mapped_covariance_exists", False)
        ),
        "realization_not_started": not bool(
            audit.get("stage2_covariance_realization_started", False)
        ),
        "factorization_not_started": audit.get("factorization_valid")
        in {None, False}
        and not bool(audit.get("stage2_factorization_started", False)),
        "actual_hbf_not_computed": not bool(
            audit.get("stage2_actual_hbf_metrics_computed", False)
        )
        and not bool(audit.get("actual_hbf_metric_available", False)),
        "canonical_hashes_frozen": all(audit.get(name) for name in required_hashes),
        "canonical_cones_finite": bool(
            audit.get("stage2_cone_block_audit", {}).get("checks", {}).get(
                "all_finite", False
            )
        ),
        "one_d2_invocation": int(audit.get("stage2_solver_invocations", 0)) == 1,
        "zero_retry": int(audit.get("stage2_retry_count", 0)) == 0,
        "zero_scs": int(audit.get("stage2_scs_call_count", 0)) == 0,
    }


def classify_v12_d1_fallback(
    audit: dict[str, Any],
    *,
    enabled: bool,
    fallback_already_attempted: bool = False,
) -> dict[str, Any]:
    """Authorize D1 only for the audited zero-candidate Clarabel SVD panic."""

    failure = str(audit.get("failure_reason", ""))
    structural = _pre_candidate_structural_checks(
        audit,
        enabled=enabled,
        fallback_already_attempted=fallback_already_attempted,
    )
    checks = {
        "exception_type_exact": failure.startswith(
            f"{V12_APPROVED_EXCEPTION_TYPE}:"
        ),
        "exception_message_approved": V12_APPROVED_EXCEPTION_MESSAGE in failure,
        **{
            key: value
            for key, value in structural.items()
            if key not in {
                "realization_not_started",
                "actual_hbf_not_computed",
                "canonical_cones_finite",
            }
        },
    }
    eligible = all(checks.values())
    failed_checks = [name for name, passed in checks.items() if not passed]
    return {
        "eligible": eligible,
        "reason": (
            APPROVED_PRE_CANDIDATE_SVD_PANIC
            if eligible
            else "NOT_ELIGIBLE:" + ",".join(failed_checks)
        ),
        "checks": checks,
    }


def classify_v13_d1_fallback(
    audit: dict[str, Any],
    *,
    enabled: bool,
    fallback_already_attempted: bool = False,
) -> dict[str, Any]:
    """Authorize D1 only for an exact allowlisted pre-candidate Clarabel event."""

    signature = approved_v13_clarabel_failure_signature(
        exception_type=str(audit.get("exception_type", "")),
        exception_module=str(audit.get("exception_module", "")),
        exception_message=str(audit.get("exception_message", "")),
        raw_status=str(audit.get("stage2_raw_solver_status", "")),
        raw_status_class=str(audit.get("stage2_raw_solver_status_class", "")),
    )
    checks = {
        "failure_signature_allowlisted": signature is not None,
        **_pre_candidate_structural_checks(
            audit,
            enabled=enabled,
            fallback_already_attempted=fallback_already_attempted,
        ),
        "partial_reward_not_consulted": True,
        "candidate_reward_not_compared": True,
    }
    eligible = all(checks.values())
    signature_id = None if signature is None else signature["signature_id"]
    approved_reason = {
        "clarabel_panic_svd_1_v1": APPROVED_PRE_CANDIDATE_SVD_PANIC,
        "clarabel_insufficient_progress_unpack_v1": (
            APPROVED_PRE_CANDIDATE_CLARABEL_INSUFFICIENT_PROGRESS
        ),
    }.get(signature_id)
    failed_checks = [name for name, passed in checks.items() if not passed]
    return {
        "eligible": eligible,
        "reason": (
            str(approved_reason)
            if eligible
            else "NOT_ELIGIBLE:" + ",".join(failed_checks)
        ),
        "signature_id": signature_id,
        "signature": signature,
        "checks": checks,
    }


def _semantic_problem_hash(**values: Any) -> str:
    digest = hashlib.sha256()

    def update(value: Any) -> None:
        if is_dataclass(value):
            update(asdict(value))
        elif isinstance(value, np.ndarray):
            contiguous = np.ascontiguousarray(value)
            digest.update(b"array")
            digest.update(str(contiguous.dtype).encode("ascii"))
            digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
            digest.update(contiguous.view(np.uint8))
        elif isinstance(value, dict):
            digest.update(b"dict")
            for key in sorted(value, key=str):
                update(str(key))
                update(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(b"sequence")
            for item in value:
                update(item)
        elif isinstance(value, slice):
            update((value.start, value.stop, value.step))
        elif isinstance(value, np.generic):
            update(value.item())
        else:
            digest.update(
                json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
                .encode("utf-8")
            )

    update(values)
    return digest.hexdigest()


@dataclass
class _CandidateSolution:
    parameters: HBFAnalogParameters
    analog_by_rb: np.ndarray
    digital_by_rb: np.ndarray
    reconstruction: np.ndarray
    objective: float
    history: list[HBFIterationRecord]
    initialization: str
    converged: bool
    stream_metrics: list[dict[str, object]]


def quantize_delays(
    delays_s: np.ndarray, resolution_s: float, max_delay_s: float
) -> np.ndarray:
    values = np.clip(np.asarray(delays_s, dtype=float), 0.0, float(max_delay_s))
    resolution = float(resolution_s)
    if resolution <= 0.0:
        return values
    indices = np.rint(values / resolution)
    return np.clip(indices * resolution, 0.0, float(max_delay_s))


def quantize_phases(phases_rad: np.ndarray, resolution_bits: int) -> np.ndarray:
    phases = np.mod(np.asarray(phases_rad, dtype=float), 2.0 * np.pi)
    bits = int(resolution_bits)
    if bits <= 0:
        return phases
    step = 2.0 * np.pi / float(2**bits)
    return np.mod(np.rint(phases / step) * step, 2.0 * np.pi)


def build_analog_tensor(
    parameters: HBFAnalogParameters,
    hardware: HBFHardwareConfig,
    available_array_view: AvailableArrayView,
    rb_frequencies: Iterable[float],
    carrier_frequency: float,
) -> np.ndarray:
    """Generate every RB matrix from one physical phase/delay/assignment state.

    Each nonempty analog RF column has unit l2 norm over its currently
    connected available elements. Empty columns remain exactly zero.
    """

    view = available_array_view
    frequencies = np.asarray(tuple(rb_frequencies), dtype=float)
    if parameters.phase_rad.shape != (view.num_available_elements,):
        raise ValueError("phase_rad must have one value per available element")
    if parameters.delay_s.shape != (hardware.total_ttd_full_array,):
        raise ValueError("delay_s must have one value per physical TTD group")
    validate_group_assignment(view, hardware, parameters.group_to_rf)
    if np.any(parameters.delay_s < -1.0e-18) or np.any(
        parameters.delay_s > hardware.ttd_max_delay_s + 1.0e-18
    ):
        raise ValueError("TTD delay lies outside the hardware range")

    B = frequencies.size
    analog = np.zeros(
        (B, view.num_available_elements, hardware.num_rf_chains), dtype=complex
    )
    chain_for_row = parameters.group_to_rf[view.ttd_group_index]
    counts = np.bincount(chain_for_row, minlength=hardware.num_rf_chains)
    offsets = frequencies - float(carrier_frequency)
    for row in range(view.num_available_elements):
        chain = int(chain_for_row[row])
        amplitude = 1.0 / np.sqrt(float(counts[chain]))
        group = int(view.ttd_group_index[row])
        phase = parameters.phase_rad[row]
        delay = parameters.delay_s[group] if hardware.ttd_enabled else 0.0
        analog[:, row, chain] = (
            amplitude
            * np.exp(1j * phase)
            * np.exp(-1j * 2.0 * np.pi * offsets * delay)
        )
    return analog


def digital_least_squares(
    analog_by_rb: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    analog = np.asarray(analog_by_rb, dtype=complex)
    W = np.asarray(target, dtype=complex)
    if analog.ndim != 3 or W.ndim != 3 or analog.shape[:2] != W.shape[:2]:
        raise ValueError("analog and target must have shapes [B,N,R] and [B,N,S]")
    digital = np.zeros((analog.shape[0], analog.shape[2], W.shape[2]), dtype=complex)
    reconstruction = np.zeros_like(W)
    row_degrees = np.count_nonzero(np.abs(analog) > 0.0, axis=2)
    column_norms = np.linalg.norm(analog, axis=1)
    active_column_norms = column_norms[column_norms > 0.0]
    diagonal_topology = bool(
        np.all(row_degrees <= 1)
        and np.allclose(active_column_norms, 1.0, atol=1.0e-10)
    )
    if diagonal_topology:
        for b in range(W.shape[0]):
            chain_by_row = np.argmax(np.abs(analog[b]), axis=1)
            active_rows = np.max(np.abs(analog[b]), axis=1) > 0.0
            for chain in np.unique(chain_by_row[active_rows]):
                rows = active_rows & (chain_by_row == chain)
                digital[b, chain] = analog[b, rows, chain].conjugate() @ W[b, rows]
                reconstruction[b, rows] = analog[b, rows, chain, None] * digital[b, chain]
    else:
        for b in range(W.shape[0]):
            digital[b] = np.linalg.lstsq(analog[b], W[b], rcond=LS_RCOND)[0]
            reconstruction[b] = analog[b] @ digital[b]
    residual = float(np.linalg.norm(W - reconstruction) ** 2)
    return digital, reconstruction, residual


def solve_hbf_from_fd_target(
    fd_factors: FDFactorResult,
    rb_frequencies: Iterable[float],
    carrier_frequency: float,
    hardware_config: HBFHardwareConfig,
    available_array_view: AvailableArrayView,
    *,
    warm_start: HBFAnalogParameters | None = None,
    target_power: float | None = None,
    random_seed: int = 1,
    preservation_config: HBFCommunicationPreservationConfig | None = None,
    stream_table: list[dict[str, object]] | None = None,
    communication_channels: np.ndarray | None = None,
    sensing_channels: np.ndarray | None = None,
    noise_power_comm: np.ndarray | None = None,
    rb_bandwidth_hz: float | None = None,
    schedule: ScheduleAction | None = None,
    system_config: SystemConfig | None = None,
    gamma_min: float | None = None,
    sensing_weights: np.ndarray | None = None,
    rate_target_bps: np.ndarray | None = None,
    fd_upper_sensing_utility: float | None = None,
    fd_upper_comparable: bool = False,
    fd_upper_noncomparable_reason: str = "fd_status_or_slack_not_provided",
    analog_design_config: AnalogDesignConfig | None = None,
    fixed_analog_parameters: HBFAnalogParameters | None = None,
    fixed_sensing_reference: FixedSensingReference | None = None,
) -> HBFResult:
    target = np.asarray(fd_factors.W_fd, dtype=complex)
    frequencies = np.asarray(tuple(rb_frequencies), dtype=float)
    view = available_array_view
    hardware = hardware_config
    preservation = (
        HBFCommunicationPreservationConfig()
        if preservation_config is None
        else preservation_config
    )
    analog_design = (
        AnalogDesignConfig(
            mode=A0_MODE,
            analog_iteration_count=hardware.max_iterations,
            random_seed=int(random_seed),
        )
        if analog_design_config is None
        else analog_design_config
    )
    if target.ndim != 3 or target.shape[:2] != (
        frequencies.size,
        view.num_available_elements,
    ):
        raise ValueError(
            "fd_factors.W_fd must have shape [num_rb, num_available_elements, streams]"
        )
    if hardware.architecture not in {"optimized_ps", "grouped_ttd"}:
        raise ValueError("alternating solver requires optimized_ps or grouped_ttd hardware")
    if not preservation.is_legacy:
        if stream_table is None:
            raise ValueError("non-legacy HBF requires an explicit stream table")
        column_weights = stream_column_weights(list(stream_table), target.shape)
        if communication_channels is None:
            raise ValueError("non-legacy HBF requires communication channels")
    else:
        column_weights = np.ones((target.shape[0], target.shape[2]), dtype=float)

    if fixed_analog_parameters is None:
        if analog_design.mode != A0_MODE:
            raise ValueError(
                "non-A0 analog mode requires explicit fixed_analog_parameters"
            )
        initial_states = _initializations(
            target,
            frequencies,
            float(carrier_frequency),
            hardware,
            view,
            warm_start=warm_start,
            random_seed=int(random_seed),
            column_weights=column_weights,
        )
        candidates = [
            _alternating_solve(
                target,
                frequencies,
                float(carrier_frequency),
                hardware,
                view,
                state,
                name,
                preservation,
                stream_table,
                communication_channels,
                column_weights,
            )
            for name, state in initial_states
        ]
    else:
        fixed = _project_parameters(fixed_analog_parameters, hardware, view)
        analog, digital, reconstruction, objective, stream_metrics = _evaluate(
            target,
            frequencies,
            float(carrier_frequency),
            hardware,
            view,
            fixed,
            preservation,
            stream_table,
            communication_channels,
        )
        candidates = [
            _CandidateSolution(
                parameters=fixed,
                analog_by_rb=analog,
                digital_by_rb=digital,
                reconstruction=reconstruction,
                objective=objective,
                history=[
                    HBFIterationRecord(
                        iteration=0,
                        reconstruction_objective=objective,
                        digital_ls_residual=objective,
                        analog_feasibility_residual=(
                            _analog_feasibility_residual(analog)
                        ),
                        convergence_status="fixed",
                        initialization="fixed_analog_parameters",
                    )
                ],
                initialization="fixed_analog_parameters",
                converged=True,
                stream_metrics=stream_metrics,
            )
        ]
    best = min(candidates, key=lambda candidate: candidate.objective)
    analog_metadata = analog_hash_metadata(
        analog_design, best.parameters, best.analog_by_rb
    )

    requested_power = factor_total_power(target) if target_power is None else float(target_power)
    requested_power = max(requested_power, 0.0)
    power_before = factor_total_power(best.reconstruction)
    zero_target = requested_power <= 1.0e-15
    if zero_target:
        scale = 0.0
    elif power_before <= 1.0e-15:
        scale = 0.0
    else:
        scale = float(np.sqrt(requested_power / power_before))
    digital = best.digital_by_rb * scale
    reconstruction = best.reconstruction * scale
    analog_fit_power_after_scaling = factor_total_power(reconstruction)
    power_breakdown_before_normalization = (
        None
        if stream_table is None
        else hbf_power_breakdown(
            best.analog_by_rb, best.digital_by_rb, list(stream_table)
        )
    )
    pre_repair_power = (
        None
        if stream_table is None
        else hbf_power_breakdown(best.analog_by_rb, digital, list(stream_table))
    )
    repair_audit: dict[str, object] = {
        "repair_status": "not_requested",
        "digital_repair_mode": preservation.digital_repair_mode,
        "hbf_algorithm_mode": preservation.algorithm_mode,
    }
    final_column_slices = dict(fd_factors.column_slices)
    final_stream_map: list[dict[str, object]] | None = None
    full_covariance_mode = bool(
        preservation.algorithm_mode
        == FIXED_ANALOG_FULL_COVARIANCE_SENSING_FIRST_MODE
    )
    rank_one_repair_mode = bool(
        preservation.algorithm_mode
        == FIXED_DIRECTION_RANK_ONE_COMMUNICATION_REPAIR_MODE
    )
    if full_covariance_mode:
        if (
            communication_channels is None
            or sensing_channels is None
            or schedule is None
            or system_config is None
        ):
            raise ValueError(
                "full-covariance M4 requires channels, schedule, and SystemConfig"
            )
        m3_certificate = fixed_analog_digital_qos_repair(
            best.analog_by_rb,
            digital,
            fd_factors,
            list(stream_table),
            communication_channels,
            sensing_channels,
            noise_power_comm,
            requested_power,
            default_qos_aware_hbf_config(),
        )
        full_covariance_kwargs = {
            "gamma_min": gamma_min,
            "sensing_weights": sensing_weights,
            "rate_target_bps": rate_target_bps,
            "fd_upper_sensing_utility": fd_upper_sensing_utility,
            "fd_upper_comparable": fd_upper_comparable,
            "fd_upper_noncomparable_reason": fd_upper_noncomparable_reason,
            "fd_factors": fd_factors,
            "m3_certificate_digital_by_rb": m3_certificate.digital_by_rb,
            "m3_certificate_column_slices": dict(fd_factors.column_slices),
            "m3_certificate_analog_hash": _tensor_hash(best.analog_by_rb),
            "fixed_sensing_reference": fixed_sensing_reference,
        }
        physical_problem_hash = _semantic_problem_hash(
            analog_by_rb=best.analog_by_rb,
            communication_channels=communication_channels,
            sensing_channels=sensing_channels,
            schedule=schedule,
            system_config=system_config,
            power_budget=requested_power,
            gamma_min=gamma_min,
            sensing_weights=sensing_weights,
            rate_target_bps=rate_target_bps,
            fd_upper_sensing_utility=fd_upper_sensing_utility,
            fd_upper_comparable=fd_upper_comparable,
            fd_upper_noncomparable_reason=fd_upper_noncomparable_reason,
            fd_factors=fd_factors,
            m3_certificate_digital_by_rb=m3_certificate.digital_by_rb,
            m3_certificate_column_slices=dict(fd_factors.column_slices),
            fixed_sensing_reference=fixed_sensing_reference,
        )
        full_covariance = solve_fixed_analog_full_covariance_sensing_first(
            best.analog_by_rb,
            communication_channels,
            sensing_channels,
            schedule,
            system_config,
            requested_power,
            preservation,
            **full_covariance_kwargs,
        )
        fallback_mode = preservation.m4_pre_candidate_svd_fallback_mode
        if fallback_mode in {
            APPROVED_PRE_CANDIDATE_SVD_FALLBACK,
            APPROVED_PRE_CANDIDATE_CLARABEL_FAILURE_ALLOWLIST,
        }:
            d2_audit = dict(full_covariance.audit)
            if fallback_mode == APPROVED_PRE_CANDIDATE_CLARABEL_FAILURE_ALLOWLIST:
                decision = classify_v13_d1_fallback(d2_audit, enabled=True)
                contract_schema = (
                    V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA
                )
            else:
                decision = classify_v12_d1_fallback(d2_audit, enabled=True)
                contract_schema = (
                    V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA
                )
            d1_invocations = 0
            candidate_source = (
                "D2"
                if int(d2_audit.get("stage2_candidate_count", 0)) > 0
                else "NONE"
            )
            if decision["eligible"]:
                fallback_config = replace(
                    preservation,
                    m4_stage2_parameterization=(
                        GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION
                    ),
                )
                d1_result = solve_fixed_analog_full_covariance_sensing_first(
                    best.analog_by_rb,
                    communication_channels,
                    sensing_channels,
                    schedule,
                    system_config,
                    requested_power,
                    fallback_config,
                    **full_covariance_kwargs,
                )
                d1_invocations = 1
                full_covariance = d1_result
                candidate_source = "D1" if d1_result.audit.get(
                    "stage2_candidate_attempts"
                ) else "NONE"
            fallback_contract = stage2_numerical_contract_metadata(contract_schema)
            d1_audit = dict(full_covariance.audit) if d1_invocations else {}
            full_covariance.audit.update(
                {
                    **fallback_contract,
                    "stage2_primary_representation": V9_SCALED_IDENTITY_BASIS_NAME,
                    "stage2_fallback_representation": V12_D1_FALLBACK_BASIS_NAME,
                    "stage2_primary_solver_invocation_count": 1,
                    "stage2_fallback_solver_invocation_count": d1_invocations,
                    "stage2_total_clarabel_invocation_count": 1 + d1_invocations,
                    "stage2_total_scs_invocation_count": 0,
                    "stage2_candidate_count_before_fallback": int(
                        d2_audit.get("stage2_candidate_count", 0)
                    ),
                    "stage2_fallback_eligibility": decision,
                    "stage2_fallback_invoked": bool(d1_invocations),
                    "stage2_fallback_reason": decision["reason"],
                    "stage2_root_failure_signature_id": decision.get(
                        "signature_id"
                    ),
                    "stage2_root_failure_signature": decision.get("signature"),
                    "stage2_candidate_source": candidate_source,
                    "stage2_reward_based_candidate_selection": False,
                    "stage2_physical_problem_hash_before_d2": physical_problem_hash,
                    "stage2_physical_problem_hash_before_d1": (
                        physical_problem_hash if d1_invocations else None
                    ),
                    "stage2_canonical_mathematical_problem_hash_before_d2": (
                        physical_problem_hash
                    ),
                    "stage2_canonical_mathematical_problem_hash_before_d1": (
                        physical_problem_hash if d1_invocations else None
                    ),
                    "stage2_d2_canonical_hashes": {
                        key: d2_audit.get(key)
                        for key in (
                            "unscaled_A_semantic_hash",
                            "unscaled_b_hash",
                            "unscaled_c_hash",
                            "stage2_cone_layout_hash",
                            "stage2_column_scale_hash",
                            "stage2_row_scale_hash",
                            "stage2_scaled_A_semantic_hash",
                            "stage2_scaled_b_hash",
                            "stage2_scaled_c_hash",
                        )
                    },
                    "stage2_d1_transform_hashes": {
                        "gram_basis_hash_by_rb": d1_audit.get(
                            "gram_basis_hash_by_rb"
                        ),
                        "gram_power_metric_hash_by_rb": d1_audit.get(
                            "gram_power_metric_hash_by_rb"
                        ),
                    },
                    "stage2_d2_primary_status": d2_audit.get(
                        "stage2_solver_status"
                        if d2_audit.get("stage2_solver_status") == "exception"
                        else "stage2_raw_solver_status"
                    ),
                    "stage2_d2_primary_exception": d2_audit.get(
                        "failure_reason"
                    ),
                    "stage2_d2_raw_solver_status": d2_audit.get(
                        "stage2_raw_solver_status"
                    ),
                    "stage2_d2_raw_solver_status_class": d2_audit.get(
                        "stage2_raw_solver_status_class"
                    ),
                    "stage2_d2_exception_type": d2_audit.get("exception_type"),
                    "stage2_d2_exception_module": d2_audit.get(
                        "exception_module"
                    ),
                    "stage2_d2_exception_message": d2_audit.get(
                        "exception_message"
                    ),
                    "stage2_d2_exception_repr": d2_audit.get("exception_repr"),
                    "stage2_d2_exception_mro": d2_audit.get("exception_mro"),
                    "stage2_d1_fallback_status": (
                        d1_audit.get("stage2_solver_status")
                        if d1_invocations
                        else "not_invoked"
                    ),
                }
            )
        digital = full_covariance.digital_by_rb
        reconstruction = full_covariance.reconstruction
        final_column_slices = dict(full_covariance.column_slices)
        final_stream_map = [dict(row) for row in full_covariance.stream_map]
        repair_audit = {
            "repair_status": full_covariance.status,
            "digital_repair_mode": preservation.digital_repair_mode,
            "hbf_algorithm_mode": preservation.algorithm_mode,
            "full_covariance_C_BB": full_covariance.C_BB,
            "full_covariance_S_BB": full_covariance.S_BB,
            "full_covariance_xi": full_covariance.xi,
            "m3_certificate_repair_status": m3_certificate.audit.get(
                "repair_status", "missing"
            ),
            **full_covariance.audit,
        }
    elif rank_one_repair_mode:
        if (
            stream_table is None
            or communication_channels is None
            or sensing_channels is None
            or noise_power_comm is None
            or rb_bandwidth_hz is None
        ):
            raise ValueError(
                "qos_repair requires streams, channels, sensing, noise, and RB bandwidth"
            )
        pre_repair_performance = evaluate_hbf_stream_performance(
            reconstruction,
            list(stream_table),
            communication_channels,
            sensing_channels,
            noise_power_comm,
            rb_bandwidth_hz,
        )
        repair = fixed_analog_digital_qos_repair(
            best.analog_by_rb,
            digital,
            fd_factors,
            list(stream_table),
            communication_channels,
            sensing_channels,
            noise_power_comm,
            requested_power,
            preservation,
        )
        digital = repair.digital_by_rb
        reconstruction = repair.reconstruction
        repair_audit = dict(repair.audit)
        post_repair_performance = evaluate_hbf_stream_performance(
            reconstruction,
            list(stream_table),
            communication_channels,
            sensing_channels,
            noise_power_comm,
            rb_bandwidth_hz,
        )
        repair_audit.update(
            {
                "pre_repair_hbf_performance": pre_repair_performance,
                "post_repair_hbf_performance": post_repair_performance,
                "pre_repair_hbf_rate_per_user_bps": pre_repair_performance[
                    "rate_per_user_bps"
                ],
                "post_repair_hbf_rate_per_user_bps": post_repair_performance[
                    "rate_per_user_bps"
                ],
                "pre_repair_hbf_sum_rate_bps": pre_repair_performance[
                    "sum_rate_bps"
                ],
                "post_repair_hbf_sum_rate_bps": post_repair_performance[
                    "sum_rate_bps"
                ],
                "pre_repair_sensing_utility": pre_repair_performance[
                    "sensing_utility"
                ],
                "post_repair_sensing_utility": post_repair_performance[
                    "sensing_utility"
                ],
                "pre_repair_desired_gain_w": pre_repair_performance[
                    "desired_gain_w"
                ],
                "post_repair_desired_gain_w": post_repair_performance[
                    "desired_gain_w"
                ],
                "pre_repair_sensing_interference_w": pre_repair_performance[
                    "sensing_interference_w"
                ],
                "post_repair_sensing_interference_w": post_repair_performance[
                    "sensing_interference_w"
                ],
            }
        )
    power_after = factor_total_power(reconstruction)
    relative_error = (
        _covariance_relative_error(
            fd_factors, reconstruction, final_column_slices, 1.0e-15
        )
        if full_covariance_mode
        else float(
            np.linalg.norm(target - reconstruction)
            / max(float(np.linalg.norm(target)), 1.0e-15)
        )
    )
    match_error = power_match_error(requested_power, power_after, 1.0e-15)
    match_ok = power_match_pass(
        requested_power,
        power_after,
        tolerance=hardware.power_match_tolerance,
        eps=1.0e-15,
    )
    delay_indices = (
        np.rint(best.parameters.delay_s / hardware.ttd_resolution_s).astype(np.int64)
        if hardware.ttd_enabled
        else np.zeros_like(best.parameters.delay_s, dtype=np.int64)
    )
    center_rb = int(np.argmin(np.abs(frequencies - float(carrier_frequency))))
    all_histories = []
    for candidate in candidates:
        all_histories.extend(candidate.history)
    selected_history = list(best.history)
    if selected_history:
        selected_history[-1].power_before_normalization = power_before
        selected_history[-1].power_after_normalization = power_after
    factorization_residual = float(
        np.linalg.norm(
            reconstruction - np.einsum("bnr,brs->bns", best.analog_by_rb, digital)
        )
    )
    hardware_ok = bool(
        np.all(np.isfinite(best.analog_by_rb))
        and np.all(np.isfinite(digital))
        and factorization_residual <= 1.0e-9
    )
    power_budget_ok = bool(
        power_after <= requested_power * (1.0 + hardware.power_match_tolerance)
        + 1.0e-15
    )
    final_objective = float(best.objective)
    final_stream_metrics: list[dict[str, object]] = []
    if stream_table is not None and not full_covariance_mode:
        final_objective, final_stream_metrics = evaluate_preservation_objective(
            target,
            reconstruction,
            list(stream_table),
            preservation,
            communication_channels=communication_channels,
        )
    post_repair_power = (
        {
            "total_power_w": float(power_after),
            "per_rb_power_w": np.sum(
                np.abs(reconstruction) ** 2, axis=(1, 2)
            ).tolist(),
            "power_accounting": "antenna_domain_factor_norm",
        }
        if full_covariance_mode
        else (
            None
            if stream_table is None
            else hbf_power_breakdown(best.analog_by_rb, digital, list(stream_table))
        )
    )
    reoptimized = rank_one_repair_mode or full_covariance_mode
    accepted_power = (
        bool(repair_audit.get("all_final_power_checks_valid", False))
        if full_covariance_mode
        else (power_budget_ok if reoptimized else match_ok)
    )
    reported_physical_power_budget_ok = (
        bool(repair_audit.get("physical_power_budget_valid", False))
        if full_covariance_mode
        else power_budget_ok
    )
    repair_succeeded = bool(
        (not reoptimized)
        or repair_audit.get("repair_status") == "ok"
        or repair_audit.get("repair_status")
        in {"full_covariance_optimal", "full_covariance_optimal_inaccurate"}
    )
    final_status = (
        "ok" if accepted_power and hardware_ok and repair_succeeded else "failed"
    )
    resolved_sensing_weights = (
        np.ones((0, 0), dtype=float)
        if system_config is None
        else _sensing_weights(sensing_weights, system_config)
    )
    provenance = (
        {
            "effective_hbf_algorithm_hash": preservation.normalized_hash,
            "hbf_algorithm_hash_schema": HISTORICAL_HBF_ALGORITHM_HASH_SCHEMA,
        }
        if system_config is None
        else resolve_hbf_algorithm_provenance(
            preservation,
            system_config=system_config,
            realized_gap_schema_version=("v2" if reoptimized else "v1"),
        )
    )
    return HBFResult(
        F_RF=best.analog_by_rb[center_rb],
        F_BB=digital,
        W_hbf=reconstruction,
        column_slices=final_column_slices,
        approximation_error=relative_error,
        stream_map=(
            final_stream_map
            if final_stream_map is not None
            else (
                list(fd_factors.stream_map)
                if stream_table is None
                else [dict(row) for row in final_stream_metrics]
            )
        ),
        F_RF_by_rb=best.analog_by_rb,
        phase_rad=best.parameters.phase_rad,
        delay_s=best.parameters.delay_s,
        delay_indices=delay_indices,
        group_to_rf=best.parameters.group_to_rf,
        element_to_group=view.ttd_group_index,
        element_to_fa=view.original_fa_index,
        element_to_cluster=view.cluster_index,
        iteration_history=selected_history,
        audit={
            "hbf_architecture": hardware.architecture,
            "fd_power_constraint_convention": FD_POWER_CONVENTION,
            "analog_amplitude_convention": "unit_l2_norm_per_nonempty_rf_column",
            "hbf_initialization_selected": best.initialization,
            "hbf_initializations_evaluated": [candidate.initialization for candidate in candidates],
            "hbf_initialization_objectives": {
                candidate.initialization: float(candidate.objective) for candidate in candidates
            },
            "hbf_iterations": len(best.history),
            "hbf_converged": bool(best.converged),
            "hbf_reconstruction_objective_before_power_match": float(best.objective),
            "hbf_final_preservation_objective": final_objective,
            "hbf_objective_mode": preservation.objective_mode,
            "hbf_digital_repair_mode": preservation.digital_repair_mode,
            "hbf_algorithm_mode": preservation.algorithm_mode,
            "hbf_algorithm_config": asdict(preservation),
            "hbf_algorithm_config_hash": preservation.normalized_hash,
            "legacy_normalized_config_hash": preservation.normalized_hash,
            **provenance,
            "sensing_weight_sha256": _tensor_hash(resolved_sensing_weights),
            "full_covariance_final_status": (
                repair_audit.get("repair_status")
                if full_covariance_mode
                else "not_applicable"
            ),
            "post_factorization_status": (
                "valid"
                if full_covariance_mode and repair_succeeded
                else (
                    repair_audit.get("repair_status")
                    if full_covariance_mode
                    else "not_applicable"
                )
            ),
            "post_gamma_status": (
                "valid"
                if repair_audit.get("post_factorization_gamma_valid", False)
                else ("failed" if full_covariance_mode else "not_applicable")
            ),
            "post_rate_target_status": (
                repair_audit.get("post_rate_target_status", "not_applicable")
                if full_covariance_mode
                else "not_applicable"
            ),
            "post_power_status": (
                "valid"
                if power_budget_ok
                else ("failed" if full_covariance_mode else "not_applicable")
            ),
            "hbf_stream_table": final_stream_metrics,
            "hbf_power_before_normalization": float(power_before),
            "hbf_power_after_normalization": float(power_after),
            "hbf_power_target": float(requested_power),
            "hbf_normalization_factor": (
                None if full_covariance_mode else float(scale)
            ),
            "analog_fit_target_power_w": float(requested_power),
            "analog_fit_power_before_scaling_w": float(power_before),
            "analog_fit_scaling_factor": float(scale),
            "analog_fit_power_after_scaling_w": float(
                analog_fit_power_after_scaling
            ),
            "M4_power_budget_w": (
                float(requested_power) if full_covariance_mode else None
            ),
            "M4_covariance_power_before_factorization_w": (
                repair_audit.get("solved_exact_power_w")
                if full_covariance_mode
                else None
            ),
            "M4_factor_power_after_factorization_w": (
                repair_audit.get("post_factorization_exact_power_w")
                if full_covariance_mode
                else None
            ),
            "M4_reconciliation_factor": (
                repair_audit.get("reconciliation_factor")
                if full_covariance_mode
                else None
            ),
            "M4_final_power_w": float(power_after) if full_covariance_mode else None,
            "hbf_power_match_error": float(match_error),
            "hbf_power_match_pass": bool(match_ok),
            "hbf_power_budget_pass": reported_physical_power_budget_ok,
            "hbf_hardware_feasibility_pass": hardware_ok,
            "hbf_factorization_residual": factorization_residual,
            "hbf_physical_ttd_parameter_sha256": _parameter_hash(
                best.parameters
            ),
            **analog_metadata,
            "zero_target_power": bool(zero_target),
            "num_available_elements": view.num_available_elements,
            "num_physical_fas": view.num_physical_fas,
            "num_rf_chains": hardware.num_rf_chains,
            "num_active_ttd_groups": int(view.active_ttd_groups.size),
            "all_iteration_histories": [record.__dict__.copy() for record in all_histories],
            "pre_repair_power_breakdown": pre_repair_power,
            "post_repair_power_breakdown": post_repair_power,
            "power_breakdown_before_normalization": (
                power_breakdown_before_normalization
            ),
            "power_breakdown_after_normalization": pre_repair_power,
            **repair_audit,
        },
        status=final_status,
    )


def _covariance_relative_error(
    fd_factors: FDFactorResult,
    reconstruction: np.ndarray,
    hbf_slices: dict[str, slice],
    epsilon: float,
) -> float:
    numerator = 0.0
    denominator = 0.0
    for b in range(fd_factors.W_fd.shape[0]):
        fd_covariance = np.zeros(
            (fd_factors.W_fd.shape[1], fd_factors.W_fd.shape[1]), dtype=complex
        )
        hbf_covariance = np.zeros_like(fd_covariance)
        for label, fd_slice in fd_factors.column_slices.items():
            fd_factor = fd_factors.W_fd[b, :, fd_slice]
            hbf_factor = reconstruction[b, :, hbf_slices[label]]
            fd_covariance += fd_factor @ fd_factor.conjugate().T
            hbf_covariance += hbf_factor @ hbf_factor.conjugate().T
        numerator += float(np.linalg.norm(fd_covariance - hbf_covariance, "fro") ** 2)
        denominator += float(np.linalg.norm(fd_covariance, "fro") ** 2)
    return float(np.sqrt(numerator / max(denominator, epsilon)))


def _parameter_hash(parameters: HBFAnalogParameters) -> str:
    digest = hashlib.sha256()
    for value in (
        parameters.phase_rad,
        parameters.delay_s,
        parameters.group_to_rf,
    ):
        digest.update(np.ascontiguousarray(value).view(np.uint8))
    return digest.hexdigest()


def _tensor_hash(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _initializations(
    target: np.ndarray,
    frequencies: np.ndarray,
    carrier_frequency: float,
    hardware: HBFHardwareConfig,
    view: AvailableArrayView,
    *,
    warm_start: HBFAnalogParameters | None,
    random_seed: int,
    column_weights: np.ndarray,
) -> list[tuple[str, HBFAnalogParameters]]:
    states: list[tuple[str, HBFAnalogParameters]] = []
    if warm_start is not None:
        states.append(("warm_start", _project_parameters(warm_start, hardware, view)))
    states.append(("legacy_fixed", _legacy_initialization(hardware, view)))
    if len(states) < hardware.num_initializations:
        states.append(
            (
                "wideband_phase_slope",
                _wideband_initialization(
                    target,
                    frequencies,
                    carrier_frequency,
                    hardware,
                    view,
                    column_weights,
                ),
            )
        )
    rng = np.random.default_rng(random_seed)
    random_index = 0
    while len(states) < hardware.num_initializations:
        assignment = default_group_to_rf_assignment(view, hardware)
        phases = quantize_phases(
            rng.uniform(0.0, 2.0 * np.pi, view.num_available_elements),
            hardware.phase_resolution_bits,
        )
        delays = np.zeros(hardware.total_ttd_full_array)
        if hardware.ttd_enabled:
            delays[view.active_ttd_groups] = quantize_delays(
                rng.uniform(0.0, hardware.ttd_max_delay_s, view.active_ttd_groups.size),
                hardware.ttd_resolution_s,
                hardware.ttd_max_delay_s,
            )
        states.append(
            (
                f"random_feasible_{random_index}",
                HBFAnalogParameters(phases, delays, assignment),
            )
        )
        random_index += 1
    return states[: hardware.num_initializations]


def _legacy_initialization(
    hardware: HBFHardwareConfig, view: AvailableArrayView
) -> HBFAnalogParameters:
    phases = np.zeros(view.num_available_elements)
    for fa in range(hardware.num_physical_fas):
        rows = np.flatnonzero(view.original_fa_index == fa)
        if rows.size:
            order = np.argsort(view.branch_index[rows], kind="stable")
            phases[rows[order]] = 2.0 * np.pi * np.arange(rows.size) / max(rows.size, 1)
    return HBFAnalogParameters(
        quantize_phases(phases, hardware.phase_resolution_bits),
        np.zeros(hardware.total_ttd_full_array),
        default_group_to_rf_assignment(view, hardware),
    )


def _wideband_initialization(
    target: np.ndarray,
    frequencies: np.ndarray,
    carrier_frequency: float,
    hardware: HBFHardwareConfig,
    view: AvailableArrayView,
    column_weights: np.ndarray,
) -> HBFAnalogParameters:
    center = int(np.argmin(np.abs(frequencies - carrier_frequency)))
    weighted_energy = np.sum(
        np.abs(target) ** 2 * column_weights[:, None, :], axis=(0, 1)
    )
    dominant = int(np.argmax(weighted_energy)) if target.shape[2] else 0
    phases = (
        np.angle(target[center, :, dominant])
        if target.shape[2]
        else np.zeros(view.num_available_elements)
    )
    delays = np.zeros(hardware.total_ttd_full_array)
    if hardware.ttd_enabled and frequencies.size > 1 and target.shape[2]:
        offsets = frequencies - carrier_frequency
        for group in view.active_ttd_groups:
            rows = np.flatnonzero(view.ttd_group_index == group)
            estimates = []
            for row in rows:
                values = target[:, row, dominant]
                if np.linalg.norm(values) <= 1.0e-15:
                    continue
                slope = np.polyfit(offsets, np.unwrap(np.angle(values)), 1)[0]
                estimates.append(-float(slope) / (2.0 * np.pi))
            if estimates:
                delays[int(group)] = float(np.median(estimates))
        delays = quantize_delays(
            delays, hardware.ttd_resolution_s, hardware.ttd_max_delay_s
        )
    return HBFAnalogParameters(
        quantize_phases(phases, hardware.phase_resolution_bits),
        delays,
        default_group_to_rf_assignment(view, hardware),
    )


def _project_parameters(
    parameters: HBFAnalogParameters,
    hardware: HBFHardwareConfig,
    view: AvailableArrayView,
) -> HBFAnalogParameters:
    phases = quantize_phases(parameters.phase_rad, hardware.phase_resolution_bits)
    delays = quantize_delays(
        parameters.delay_s, hardware.ttd_resolution_s, hardware.ttd_max_delay_s
    )
    assignment = np.asarray(parameters.group_to_rf, dtype=np.int64).copy()
    validate_group_assignment(view, hardware, assignment)
    return HBFAnalogParameters(phases, delays, assignment)


def _alternating_solve(
    target: np.ndarray,
    frequencies: np.ndarray,
    carrier_frequency: float,
    hardware: HBFHardwareConfig,
    view: AvailableArrayView,
    initial: HBFAnalogParameters,
    initialization_name: str,
    preservation: HBFCommunicationPreservationConfig,
    stream_table: list[dict[str, object]] | None,
    communication_channels: np.ndarray | None,
    column_weights: np.ndarray,
) -> _CandidateSolution:
    parameters = initial.copy()
    analog = build_analog_tensor(
        parameters, hardware, view, frequencies, carrier_frequency
    )
    digital, reconstruction, objective, stream_metrics = _digital_fit(
        analog, target, preservation, stream_table, communication_channels
    )
    history = [
        HBFIterationRecord(
            iteration=0,
            reconstruction_objective=objective,
            digital_ls_residual=objective,
            analog_feasibility_residual=_analog_feasibility_residual(analog),
            initialization=initialization_name,
        )
    ]
    converged = False
    for iteration in range(1, hardware.max_iterations + 1):
        previous_objective = objective
        previous_phase = parameters.phase_rad.copy()
        previous_delay = parameters.delay_s.copy()
        previous_assignment = parameters.group_to_rf.copy()

        proposed_phase = _phase_update(
            target,
            digital,
            parameters,
            hardware,
            view,
            frequencies,
            carrier_frequency,
            column_weights,
        )
        phase_candidate = HBFAnalogParameters(
            proposed_phase, parameters.delay_s.copy(), parameters.group_to_rf.copy()
        )
        analog_c, digital_c, reconstruction_c, objective_c, metrics_c = _evaluate(
            target,
            frequencies,
            carrier_frequency,
            hardware,
            view,
            phase_candidate,
            preservation,
            stream_table,
            communication_channels,
        )
        if objective_c <= objective + 1.0e-10 * max(objective, 1.0):
            parameters, analog, digital, reconstruction, objective = (
                phase_candidate,
                analog_c,
                digital_c,
                reconstruction_c,
                objective_c,
            )
            stream_metrics = metrics_c

        if hardware.ttd_enabled:
            delay_candidate = HBFAnalogParameters(
                parameters.phase_rad.copy(),
                _delay_update(
                    target,
                    digital,
                    parameters,
                    hardware,
                    view,
                    frequencies,
                    carrier_frequency,
                    analog,
                    column_weights,
                ),
                parameters.group_to_rf.copy(),
            )
            analog_c, digital_c, reconstruction_c, objective_c, metrics_c = _evaluate(
                target,
                frequencies,
                carrier_frequency,
                hardware,
                view,
                delay_candidate,
                preservation,
                stream_table,
                communication_channels,
            )
            if objective_c <= objective + 1.0e-10 * max(objective, 1.0):
                parameters, analog, digital, reconstruction, objective = (
                    delay_candidate,
                    analog_c,
                    digital_c,
                    reconstruction_c,
                    objective_c,
                )
                stream_metrics = metrics_c

        if (
            hardware.group_to_rf_assignment == "dynamic_objective_minimizing"
            and iteration % hardware.assignment_update_period == 0
        ):
            proposed_assignment = _assignment_update(
                target,
                digital,
                parameters,
                hardware,
                view,
                analog,
                column_weights,
            )
            assignment_candidate = HBFAnalogParameters(
                parameters.phase_rad.copy(),
                parameters.delay_s.copy(),
                proposed_assignment,
            )
            analog_c, digital_c, reconstruction_c, objective_c, metrics_c = _evaluate(
                target,
                frequencies,
                carrier_frequency,
                hardware,
                view,
                assignment_candidate,
                preservation,
                stream_table,
                communication_channels,
            )
            if objective_c <= objective + 1.0e-10 * max(objective, 1.0):
                parameters, analog, digital, reconstruction, objective = (
                    assignment_candidate,
                    analog_c,
                    digital_c,
                    reconstruction_c,
                    objective_c,
                )
                stream_metrics = metrics_c

        relative_decrease = max(previous_objective - objective, 0.0) / max(
            previous_objective, 1.0e-15
        )
        phase_change = float(
            np.linalg.norm(np.angle(np.exp(1j * (parameters.phase_rad - previous_phase))))
        )
        delay_change = float(np.linalg.norm(parameters.delay_s - previous_delay))
        assignment_changes = int(
            np.count_nonzero(parameters.group_to_rf != previous_assignment)
        )
        converged = relative_decrease <= hardware.convergence_tolerance
        history.append(
            HBFIterationRecord(
                iteration=iteration,
                reconstruction_objective=objective,
                relative_objective_decrease=relative_decrease,
                phase_change_norm=phase_change,
                delay_change_norm=delay_change,
                assignment_changes=assignment_changes,
                digital_ls_residual=objective,
                analog_feasibility_residual=_analog_feasibility_residual(analog),
                convergence_status="converged" if converged else "iterating",
                initialization=initialization_name,
            )
        )
        if converged:
            break
    return _CandidateSolution(
        parameters=parameters,
        analog_by_rb=analog,
        digital_by_rb=digital,
        reconstruction=reconstruction,
        objective=objective,
        history=history,
        initialization=initialization_name,
        converged=converged,
        stream_metrics=stream_metrics,
    )


def _evaluate(
    target: np.ndarray,
    frequencies: np.ndarray,
    carrier_frequency: float,
    hardware: HBFHardwareConfig,
    view: AvailableArrayView,
    parameters: HBFAnalogParameters,
    preservation: HBFCommunicationPreservationConfig,
    stream_table: list[dict[str, object]] | None,
    communication_channels: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, list[dict[str, object]]]:
    analog = build_analog_tensor(
        parameters, hardware, view, frequencies, carrier_frequency
    )
    digital, reconstruction, objective, stream_metrics = _digital_fit(
        analog, target, preservation, stream_table, communication_channels
    )
    return analog, digital, reconstruction, objective, stream_metrics


def _digital_fit(
    analog: np.ndarray,
    target: np.ndarray,
    preservation: HBFCommunicationPreservationConfig,
    stream_table: list[dict[str, object]] | None,
    communication_channels: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float, list[dict[str, object]]]:
    if preservation.is_legacy:
        digital, reconstruction, objective = digital_least_squares(analog, target)
        return digital, reconstruction, objective, []
    if stream_table is None:
        raise ValueError("non-legacy HBF requires stream_table")
    return digital_preservation_least_squares(
        analog,
        target,
        list(stream_table),
        preservation,
        communication_channels,
    )


def _phase_update(
    target: np.ndarray,
    digital: np.ndarray,
    parameters: HBFAnalogParameters,
    hardware: HBFHardwareConfig,
    view: AvailableArrayView,
    frequencies: np.ndarray,
    carrier_frequency: float,
    column_weights: np.ndarray,
) -> np.ndarray:
    phases = parameters.phase_rad.copy()
    chain_for_row = parameters.group_to_rf[view.ttd_group_index]
    counts = np.bincount(chain_for_row, minlength=hardware.num_rf_chains)
    offsets = frequencies - carrier_frequency
    for row in range(view.num_available_elements):
        chain = int(chain_for_row[row])
        group = int(view.ttd_group_index[row])
        delay = parameters.delay_s[group] if hardware.ttd_enabled else 0.0
        amplitude = 1.0 / np.sqrt(float(counts[chain]))
        correlation = 0.0j
        for b, offset in enumerate(offsets):
            base = amplitude * np.exp(-1j * 2.0 * np.pi * offset * delay) * digital[b, chain]
            correlation += np.vdot(target[b, row], base * column_weights[b])
        if abs(correlation) > 1.0e-15:
            phases[row] = -float(np.angle(correlation))
    return quantize_phases(phases, hardware.phase_resolution_bits)


def _delay_update(
    target: np.ndarray,
    digital: np.ndarray,
    parameters: HBFAnalogParameters,
    hardware: HBFHardwareConfig,
    view: AvailableArrayView,
    frequencies: np.ndarray,
    carrier_frequency: float,
    analog: np.ndarray,
    column_weights: np.ndarray,
) -> np.ndarray:
    delays = parameters.delay_s.copy()
    grid = np.arange(
        0.0,
        hardware.ttd_max_delay_s + 0.5 * hardware.ttd_resolution_s,
        hardware.ttd_resolution_s,
    )
    offsets = frequencies - carrier_frequency
    for group in view.active_ttd_groups:
        rows = np.flatnonzero(view.ttd_group_index == group)
        chain = int(parameters.group_to_rf[int(group)])
        amplitude = float(np.abs(analog[0, rows[0], chain]))
        best_delay = delays[int(group)]
        best_error = np.inf
        slopes = np.exp(-1j * 2.0 * np.pi * grid[:, None] * offsets[None, :])
        errors = np.zeros(grid.size, dtype=float)
        for row in rows:
            coefficient = (
                amplitude
                * np.exp(1j * parameters.phase_rad[row])
                * slopes
            )
            approximation = coefficient[:, :, None] * digital[None, :, chain, :]
            errors += np.sum(
                np.abs(target[None, :, row, :] - approximation) ** 2
                * column_weights[None, :, :],
                axis=(1, 2),
            )
        best_index = int(np.argmin(errors))
        best_error = float(errors[best_index])
        best_delay = float(grid[best_index])
        delays[int(group)] = best_delay
    return quantize_delays(
        delays, hardware.ttd_resolution_s, hardware.ttd_max_delay_s
    )


def _assignment_update(
    target: np.ndarray,
    digital: np.ndarray,
    parameters: HBFAnalogParameters,
    hardware: HBFHardwareConfig,
    view: AvailableArrayView,
    analog: np.ndarray,
    column_weights: np.ndarray,
) -> np.ndarray:
    assignment = parameters.group_to_rf.copy()
    for cluster in range(hardware.num_clusters):
        rows_in_cluster = np.flatnonzero(view.cluster_index == cluster)
        if not rows_in_cluster.size:
            continue
        groups = np.unique(view.ttd_group_index[rows_in_cluster])
        allowed = np.unique(view.allowed_rf_chain_indices[rows_in_cluster])
        proposed = assignment.copy()
        for group in groups:
            rows = np.flatnonzero(view.ttd_group_index == group)
            current_chain = int(proposed[int(group)])
            best_chain = current_chain
            best_error = np.inf
            for chain in allowed:
                amplitude = 1.0 / np.sqrt(max(np.count_nonzero(
                    proposed[groups] == int(chain)
                ) * max(rows.size, 1), 1))
                error = 0.0
                for row in rows:
                    current = analog[:, row, current_chain]
                    phase_slope = np.zeros_like(current)
                    nonzero = np.abs(current) > 0.0
                    phase_slope[nonzero] = current[nonzero] / np.abs(current[nonzero])
                    approximation = amplitude * phase_slope[:, None] * digital[:, int(chain), :]
                    error += float(
                        np.sum(
                            np.abs(target[:, row, :] - approximation) ** 2
                            * column_weights
                        )
                    )
                if error < best_error:
                    best_error = error
                    best_chain = int(chain)
            proposed[int(group)] = best_chain
        if not hardware.allow_empty_rf_chains and groups.size >= allowed.size:
            counts = {int(chain): int(np.count_nonzero(proposed[groups] == chain)) for chain in allowed}
            for empty_chain in [chain for chain, count in counts.items() if count == 0]:
                donor = max(counts, key=counts.get)
                donor_groups = groups[proposed[groups] == donor]
                moved_group = int(donor_groups[-1])
                proposed[moved_group] = int(empty_chain)
                counts[donor] -= 1
                counts[int(empty_chain)] += 1
        assignment[groups] = proposed[groups]
    validate_group_assignment(view, hardware, assignment)
    return assignment


def _analog_feasibility_residual(analog: np.ndarray) -> float:
    residual = 0.0
    for b in range(analog.shape[0]):
        norms = np.linalg.norm(analog[b], axis=0)
        active = norms > 0.0
        if np.any(active):
            residual = max(residual, float(np.max(np.abs(norms[active] - 1.0))))
    return residual
