from __future__ import annotations

import numpy as np

from .types import SystemConfig


def compute_cycle_time(duration: int, tau_sw: float, config: SystemConfig) -> float:
    duration = int(duration)
    if not config.duration_min <= duration <= config.duration_max:
        raise ValueError(
            f"duration must lie in [{config.duration_min}, {config.duration_max}]"
        )
    if not np.isfinite(tau_sw) or tau_sw < 0:
        raise ValueError("tau_sw must be finite and nonnegative")
    return float(tau_sw + duration * (config.pilot_time + config.data_time))
