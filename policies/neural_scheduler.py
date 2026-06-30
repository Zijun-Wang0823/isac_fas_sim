from __future__ import annotations

import numpy as np

from core.types import CSISummaryFeatures, ScheduleAction, SystemConfig


class NeuralScheduler:
    def __init__(
        self, config: SystemConfig, hidden_dim: int = 64, random_seed: int | None = None
    ) -> None:
        self.config = config
        rng = np.random.default_rng(config.random_seed if random_seed is None else random_seed)
        self.user_net = _MLP(6, hidden_dim, rng)
        self.object_net = _MLP(5, hidden_dim, rng)

    def __call__(self, *args, **kwargs) -> tuple[np.ndarray, np.ndarray]:
        return self.forward(*args, **kwargs)

    def forward(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        csi.validate(self.config)
        q = _normalize(np.asarray(q_buf, dtype=float)).reshape(1, self.config.num_users)
        violation = _normalize(np.asarray(rate_violation, dtype=float)).reshape(
            1, self.config.num_users
        )
        history = np.asarray(sensing_history, dtype=float)
        sensing_need = _normalize(np.max(history, initial=0.0) - history).reshape(
            1, self.config.num_objects
        )

        user_features = np.stack(
            [
                csi.g_c,
                csi.rate0_c,
                np.mean(csi.rho_cc, axis=2),
                np.mean(csi.rho_cs, axis=2),
                np.repeat(q, self.config.num_rb, axis=0),
                np.repeat(violation, self.config.num_rb, axis=0),
            ],
            axis=-1,
        )
        object_features = np.stack(
            [
                csi.g_s,
                csi.scnr0_s,
                np.mean(csi.rho_ss, axis=2),
                np.mean(csi.rho_cs, axis=1),
                np.repeat(sensing_need, self.config.num_rb, axis=0),
            ],
            axis=-1,
        )
        return self.user_net(user_features), self.object_net(object_features)

    def decode(self, logits_c: np.ndarray, logits_s: np.ndarray) -> ScheduleAction:
        return ScheduleAction(
            M_c=_topk_mask(np.asarray(logits_c, dtype=float), self.config.g_max),
            M_s=_topk_mask(np.asarray(logits_s, dtype=float), self.config.u_max),
        )


class _MLP:
    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator) -> None:
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(input_dim), size=(input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, 1))
        self.b2 = np.zeros(1)

    def __call__(self, features: np.ndarray) -> np.ndarray:
        hidden = np.maximum(features @ self.W1 + self.b1, 0.0)
        return (hidden @ self.W2 + self.b2).squeeze(-1)


def _normalize(value: np.ndarray) -> np.ndarray:
    clipped = np.maximum(np.asarray(value, dtype=float), 0.0)
    max_value = float(np.max(clipped, initial=0.0))
    if max_value <= 0.0:
        return np.zeros_like(clipped)
    return clipped / max_value


def _topk_mask(logits: np.ndarray, k: int) -> np.ndarray:
    mask = np.zeros_like(logits, dtype=bool)
    count = min(int(k), logits.shape[1])
    if count <= 0:
        return mask
    indices = np.argsort(logits, axis=1)[:, -count:]
    rows = np.arange(logits.shape[0])[:, None]
    mask[rows, indices] = True
    return mask
