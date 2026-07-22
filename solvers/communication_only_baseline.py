from __future__ import annotations

import numpy as np

from core.types import ChannelBatch, FDResult, ScheduleAction, SystemConfig


COMM_ONLY_MAX_MIN_STATUS = "communication_only_max_min_sinr"


def solve_max_min_sinr_communication_only(
    channel: ChannelBatch,
    schedule: ScheduleAction,
    config: SystemConfig,
) -> FDResult:
    """Solve the one-user-per-RB communication-only max-min SINR problem.

    With S_b=0 and one scheduled user on each RB, matched-channel rank-one
    covariance minimizes the power required for any requested common SINR.
    The remaining scalar max-min allocation therefore has a closed form.
    """

    channel.validate(config, num_available_elements=channel.h.shape[-1])
    schedule.validate(config)
    if config.g_max != 1 or np.any(np.sum(schedule.M_c, axis=1) != 1):
        raise ValueError("max-min closed form requires exactly one user per RB")
    users = np.argmax(schedule.M_c, axis=1).astype(np.int64)
    bases: list[np.ndarray] = []
    gain = np.zeros(config.num_rb, dtype=float)
    required_power_per_unit_sinr = np.zeros(config.num_rb, dtype=float)
    for b, k in enumerate(users):
        h = np.asarray(channel.h[int(k), b], dtype=complex)
        norm = float(np.linalg.norm(h))
        if norm <= config.epsilon:
            raise ValueError("scheduled communication channel has zero norm")
        bases.append((h / norm)[:, None])
        gain[b] = norm**2
        required_power_per_unit_sinr[b] = (
            float(config.noise_power_comm[int(k)]) / gain[b]
        )
    denominator = float(np.sum(required_power_per_unit_sinr))
    if denominator <= config.epsilon:
        raise ValueError("max-min communication-only denominator is zero")
    tau = float(config.p_max) / denominator
    allocated_power = tau * required_power_per_unit_sinr
    C_tilde = []
    S_tilde = []
    for b, k in enumerate(users):
        blocks = [np.zeros((1, 1), dtype=complex) for _ in range(config.num_users)]
        blocks[int(k)][0, 0] = allocated_power[b]
        C_tilde.append(blocks)
        S_tilde.append(np.zeros((1, 1), dtype=complex))
    achieved_sinr = allocated_power * gain / np.asarray(
        [config.noise_power_comm[int(k)] for k in users], dtype=float
    )
    return FDResult(
        C=None,
        S=None,
        xi=np.zeros((config.num_users, config.num_rb), dtype=float),
        objective_value=tau,
        status=COMM_ONLY_MAX_MIN_STATUS,
        reduced_bases=bases,
        C_tilde=C_tilde,
        S_tilde=S_tilde,
        audit={
            "baseline": "communication_only_max_min_sinr",
            "mathematical_objective": "maximize tau subject to SINR[k,b] >= tau and S[b] = 0",
            "same_assignment": True,
            "total_power_constraint_w": float(config.p_max),
            "allocated_power_per_rb_w": allocated_power.tolist(),
            "total_allocated_power_w": float(np.sum(allocated_power)),
            "common_sinr_tau": tau,
            "achieved_sinr_per_rb": achieved_sinr.tolist(),
            "sensing_covariance_exactly_zero": True,
            "legacy_ablation_not_rate_optimal": False,
        },
    )
