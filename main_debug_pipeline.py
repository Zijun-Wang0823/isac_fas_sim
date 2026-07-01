import dataclasses

import numpy as np

from core.config import load_config
from core.types import SystemConfig, TopAction
from envs.protocol_env import ProtocolEnv


def debug_config() -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 1,
            "num_users": 2,
            "num_objects": 1,
            "num_fa": 2,
            "num_candidate_ports": 8,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "rb_frequencies": [28.0e9],
            "duration_max": 2,
            "g_max": 2,
            "u_max": 1,
            "p_max": 2.0,
            "movement_speed": 0.08,
            "movement_power": 0.01,
            "noise_power_comm": 1.0e-3,
            "noise_power_sensing": 1.0e-3,
        }
    )
    return SystemConfig.from_dict(raw)


def main() -> None:
    config = debug_config()
    env = ProtocolEnv(config=config, gamma_min=0.01)
    action = TopAction(
        port_indices=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=int
        ),
        duration=config.duration_min,
    )
    result = env.step_top(action)
    print(
        "reward={:.6f} sensing_avg={:.6f} rate_avg={} tau_sw={:.6f} "
        "queue={} arrivals={} served={}".format(
            result.reward,
            result.sensing_avg,
            np.array2string(result.rate_avg, precision=4),
            result.tau_sw,
            np.array2string(result.queue_lengths, precision=1),
            np.array2string(result.queue_arrivals, precision=1),
            np.array2string(result.served_bits, precision=1),
        )
    )


if __name__ == "__main__":
    main()
