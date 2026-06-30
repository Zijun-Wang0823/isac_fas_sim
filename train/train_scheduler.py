import numpy as np

from core.config import load_config
from core.types import CSISummaryFeatures
from policies.neural_scheduler import NeuralScheduler


def main() -> None:
    config = load_config()
    csi = CSISummaryFeatures(
        g_c=np.ones((config.num_rb, config.num_users)),
        g_s=np.ones((config.num_rb, config.num_objects)),
        rate0_c=np.ones((config.num_rb, config.num_users)),
        scnr0_s=np.ones((config.num_rb, config.num_objects)),
        rho_cc=np.zeros((config.num_rb, config.num_users, config.num_users)),
        rho_cs=np.zeros((config.num_rb, config.num_users, config.num_objects)),
        rho_ss=np.zeros((config.num_rb, config.num_objects, config.num_objects)),
    )
    policy = NeuralScheduler(config)
    logits_c, logits_s = policy(
        csi,
        q_buf=np.zeros(config.num_users),
        rate_violation=np.zeros(config.num_users),
        sensing_history=np.zeros(config.num_objects),
    )
    print(f"scheduler smoke logits_c={tuple(logits_c.shape)} logits_s={tuple(logits_s.shape)}")


if __name__ == "__main__":
    main()
