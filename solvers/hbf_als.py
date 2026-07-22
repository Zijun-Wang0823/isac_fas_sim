from __future__ import annotations

import numpy as np

from core.ports import default_port_indices
from core.types import (
    ChannelBatch,
    FDFactorResult,
    FDResult,
    HBFResult,
    ScheduleAction,
    SystemConfig,
)
from core.sensing_objective import FixedSensingReference
from solvers.hbf_communication_preservation import (
    HISTORICAL_HBF_ALGORITHM_HASH_SCHEMA,
    HBFCommunicationPreservationConfig,
    build_hbf_stream_table,
)
from solvers.hbf_grouped_ttd import solve_hbf_from_fd_target
from solvers.hbf_analog_refinement import AnalogDesignConfig
from solvers.hbf_hardware import (
    AvailableArrayView,
    HBFAnalogParameters,
    HBFHardwareConfig,
    build_available_array_view,
)
from solvers.power_accounting import (
    FD_POWER_CONVENTION,
    factor_total_power,
    power_match_error,
    power_match_pass,
)


def default_fixed_analog_matrix(config: SystemConfig) -> np.ndarray:
    """Explicit legacy frequency-flat baseline."""

    return per_fa_subarray_analog_matrix(config)


def per_fa_subarray_analog_matrix(
    config: SystemConfig,
    *,
    rf_chain_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Build the legacy fixed DFT-like per-FA phase-shifter matrix."""

    F_RF = np.zeros((config.num_active_ports, config.num_rf_chains), dtype=complex)
    if rf_chain_indices is not None:
        chains = np.asarray(rf_chain_indices, dtype=np.int64)
        if chains.shape != (config.num_active_ports,):
            raise ValueError("rf_chain_indices must have shape [num_active_ports]")
        counts = np.bincount(chains[chains >= 0], minlength=config.num_rf_chains)
        for row, chain in enumerate(chains):
            if 0 <= int(chain) < config.num_rf_chains:
                F_RF[row, int(chain)] = 1.0 / np.sqrt(max(int(counts[int(chain)]), 1))
        return F_RF

    block = config.num_active_ports_per_fa
    modulus = 1.0 / np.sqrt(max(block, 1))
    for fa_idx in range(config.num_fa):
        if fa_idx >= config.num_rf_chains:
            break
        start = fa_idx * block
        stop = start + block
        phases = np.exp(1j * 2.0 * np.pi * np.arange(block) / max(block, 1))
        F_RF[start:stop, fa_idx] = modulus * phases
    return F_RF


def legacy_fixed_analog_for_view(
    config: SystemConfig, view: AvailableArrayView
) -> np.ndarray:
    analog = np.zeros(
        (view.num_available_elements, config.num_rf_chains), dtype=complex
    )
    chain_by_row = np.minimum(view.original_fa_index, config.num_rf_chains - 1)
    counts = np.bincount(chain_by_row, minlength=config.num_rf_chains)
    for row, chain in enumerate(chain_by_row):
        rows_on_fa = np.flatnonzero(view.original_fa_index == view.original_fa_index[row])
        order = int(np.flatnonzero(rows_on_fa == row)[0])
        phase = 2.0 * np.pi * order / max(rows_on_fa.size, 1)
        analog[row, int(chain)] = np.exp(1j * phase) / np.sqrt(
            max(int(counts[int(chain)]), 1)
        )
    return analog


def approximate_hbf(
    fd_factors: FDFactorResult,
    config: SystemConfig,
    *,
    F_RF: np.ndarray | None = None,
    normalize_power: bool = True,
    target_power: float | None = None,
    debug_mode: str | None = None,
    available_array_view: AvailableArrayView | None = None,
    hardware_config: HBFHardwareConfig | None = None,
    warm_start: HBFAnalogParameters | None = None,
    preservation_config: HBFCommunicationPreservationConfig | None = None,
    schedule: ScheduleAction | None = None,
    channel: ChannelBatch | None = None,
    qos_target_bps: np.ndarray | None = None,
    gamma_min: float | None = None,
    sensing_weights: np.ndarray | None = None,
    fd_upper_sensing_utility: float | None = None,
    fd_upper_comparable: bool = False,
    fd_upper_noncomparable_reason: str = "fd_status_or_slack_not_provided",
    analog_design_config: AnalogDesignConfig | None = None,
    fixed_analog_parameters: HBFAnalogParameters | None = None,
    fixed_sensing_reference: FixedSensingReference | None = None,
) -> HBFResult:
    W_fd = np.asarray(fd_factors.W_fd, dtype=complex)
    if W_fd.ndim != 3 or W_fd.shape[0] != config.num_rb:
        raise ValueError("fd_factors.W_fd must have shape [B, N_available, streams]")
    hardware = (
        HBFHardwareConfig.from_system_config(config)
        if hardware_config is None
        else hardware_config
    )
    preservation = (
        HBFCommunicationPreservationConfig()
        if preservation_config is None
        else preservation_config
    )
    stream_table = None
    if schedule is not None:
        stream_table = build_hbf_stream_table(
            fd_factors,
            schedule,
            config,
            preservation,
            qos_target_bps=qos_target_bps,
            gamma_min=gamma_min,
        )
    if not preservation.is_legacy and (stream_table is None or channel is None):
        raise ValueError("non-legacy HBF requires explicit schedule and channel")
    if available_array_view is None:
        view = build_available_array_view(config, default_port_indices(config))
    else:
        view = available_array_view
    if W_fd.shape[1] != view.num_available_elements:
        raise ValueError("fd_factors.W_fd available-element dimension mismatch")

    mode = "" if debug_mode is None else str(debug_mode).strip().lower()
    target = factor_total_power(W_fd) if target_power is None else float(target_power)
    target = float(min(max(target, 0.0), float(config.p_max)))
    if not mode and F_RF is None and hardware.architecture in {"optimized_ps", "grouped_ttd"}:
        result = solve_hbf_from_fd_target(
            fd_factors,
            config.rb_frequencies,
            config.carrier_frequency,
            hardware,
            view,
            warm_start=warm_start,
            target_power=target if normalize_power else factor_total_power(W_fd),
            random_seed=config.random_seed,
            preservation_config=preservation,
            stream_table=stream_table,
            communication_channels=None if channel is None else channel.h,
            sensing_channels=None if channel is None else channel.a,
            noise_power_comm=config.noise_power_comm,
            rb_bandwidth_hz=config.rb_bandwidth,
            schedule=schedule,
            system_config=config,
            gamma_min=gamma_min,
            sensing_weights=sensing_weights,
            rate_target_bps=qos_target_bps,
            fd_upper_sensing_utility=fd_upper_sensing_utility,
            fd_upper_comparable=fd_upper_comparable,
            fd_upper_noncomparable_reason=fd_upper_noncomparable_reason,
            analog_design_config=analog_design_config,
            fixed_analog_parameters=fixed_analog_parameters,
            fixed_sensing_reference=fixed_sensing_reference,
        )
        if not normalize_power:
            result.audit["power_normalization_disabled"] = True
        return result

    n_available = view.num_available_elements
    reference_algorithm = ""
    if mode in {"exact_target_factor", "unconstrained_ls"}:
        if hardware.num_rf_chains < n_available:
            raise ValueError(f"{mode} requires num_rf_chains >= num_available_elements")
        analog = np.zeros((n_available, hardware.num_rf_chains), dtype=complex)
        if mode == "exact_target_factor":
            analog[:, :n_available] = np.eye(n_available, dtype=complex)
            reference_algorithm = "direct_identity_pass_through_no_ls"
        else:
            rows = np.arange(n_available)[:, None]
            cols = np.arange(n_available)[None, :]
            analog[:, :n_available] = np.exp(
                1j * 2.0 * np.pi * rows * cols / max(n_available, 1)
            ) / np.sqrt(max(n_available, 1))
            reference_algorithm = "independent_unitary_dft_least_squares"
    elif mode:
        raise ValueError(f"unknown HBF debug_mode: {debug_mode}")
    elif F_RF is not None:
        analog = np.asarray(F_RF, dtype=complex)
    elif hardware.architecture == "fully_connected_upper_bound":
        rows = np.arange(n_available)[:, None]
        cols = np.arange(hardware.num_rf_chains)[None, :]
        analog = np.exp(1j * 2.0 * np.pi * rows * cols / max(n_available, 1))
        analog /= np.sqrt(max(n_available, 1))
    else:
        analog = legacy_fixed_analog_for_view(config, view)
    if analog.shape != (n_available, hardware.num_rf_chains):
        raise ValueError("F_RF must have shape [N_available, N_RF]")

    num_streams = W_fd.shape[2]
    F_BB = np.zeros((config.num_rb, hardware.num_rf_chains, num_streams), dtype=complex)
    W_hbf = np.zeros_like(W_fd)
    for b in range(config.num_rb):
        if mode == "exact_target_factor":
            F_BB[b, :n_available] = W_fd[b]
        else:
            F_BB[b] = np.linalg.lstsq(analog, W_fd[b], rcond=1.0e-10)[0]
        W_hbf[b] = analog @ F_BB[b]

    power_before = factor_total_power(W_hbf)
    scale = 1.0
    zero_target_power = target <= config.epsilon
    if normalize_power:
        if zero_target_power:
            scale = 0.0
        elif power_before > config.epsilon:
            scale = float(np.sqrt(target / power_before))
        else:
            scale = 0.0
        F_BB *= scale
        W_hbf *= scale
    power_after = factor_total_power(W_hbf)
    numerator = np.linalg.norm(W_fd - W_hbf)
    denominator = max(np.linalg.norm(W_fd), config.epsilon)
    match_error = power_match_error(target, power_after, config.epsilon)
    match_ok = power_match_pass(
        target,
        power_after,
        tolerance=config.hbf_power_match_tolerance,
        eps=config.epsilon,
    )
    factorization_residual = float(
        np.linalg.norm(W_hbf - np.einsum("bnr,brs->bns", np.repeat(analog[None, :, :], config.num_rb, axis=0), F_BB))
    )
    hardware_ok = bool(
        np.all(np.isfinite(analog))
        and np.all(np.isfinite(F_BB))
        and factorization_residual <= 1.0e-10
    )
    return HBFResult(
        F_RF=analog,
        F_BB=F_BB,
        W_hbf=W_hbf,
        column_slices=dict(fd_factors.column_slices),
        approximation_error=float(numerator / denominator),
        stream_map=list(fd_factors.stream_map),
        F_RF_by_rb=np.repeat(analog[None, :, :], config.num_rb, axis=0),
        phase_rad=np.angle(analog[np.arange(n_available), np.argmax(np.abs(analog), axis=1)]),
        element_to_group=view.ttd_group_index,
        element_to_fa=view.original_fa_index,
        element_to_cluster=view.cluster_index,
        audit={
            "hbf_architecture": hardware.architecture,
            "hbf_objective_mode": preservation.objective_mode,
            "hbf_digital_repair_mode": preservation.digital_repair_mode,
            "hbf_algorithm_mode": preservation.algorithm_mode,
            "hbf_algorithm_config_hash": preservation.normalized_hash,
            "legacy_normalized_config_hash": preservation.normalized_hash,
            "effective_hbf_algorithm_hash": preservation.normalized_hash,
            "hbf_algorithm_hash_schema": HISTORICAL_HBF_ALGORITHM_HASH_SCHEMA,
            "hbf_debug_mode": mode,
            "reference_algorithm": reference_algorithm,
            "fd_power_constraint_convention": FD_POWER_CONVENTION,
            "analog_amplitude_convention": "unit_l2_norm_per_nonempty_rf_column",
            "hbf_power_before_normalization": float(power_before),
            "hbf_power_after_normalization": float(power_after),
            "hbf_power_target": float(target),
            "hbf_normalization_factor": float(scale),
            "hbf_power_match_error": float(match_error),
            "hbf_power_match_pass": bool(match_ok),
            "hbf_hardware_feasibility_pass": hardware_ok,
            "hbf_factorization_residual": factorization_residual,
            "zero_target_power": bool(zero_target_power),
            "num_available_elements": n_available,
            "num_physical_fas": config.num_fa,
        },
        status="ok" if match_ok and hardware_ok else "failed",
    )


def hbf_to_fd_result(hbf_result: HBFResult, config: SystemConfig) -> FDResult:
    n_available = int(hbf_result.W_hbf.shape[1])
    C = np.zeros(
        (config.num_users, config.num_rb, n_available, n_available), dtype=complex
    )
    S = np.zeros((config.num_rb, n_available, n_available), dtype=complex)
    for b in range(config.num_rb):
        for k in range(config.num_users):
            W_kb = hbf_result.W_hbf[
                b, :, hbf_result.column_slices[f"user_{k}"]
            ]
            C[k, b] = W_kb @ W_kb.conjugate().T
        W_sb = hbf_result.W_hbf[b, :, hbf_result.column_slices["sensing"]]
        S[b] = W_sb @ W_sb.conjugate().T
    return FDResult(
        C=C,
        S=S,
        xi=np.zeros((config.num_users, config.num_rb), dtype=float),
        objective_value=-hbf_result.approximation_error,
        status="hbf_approx",
        audit={"hbf_result_reused": True},
    )
