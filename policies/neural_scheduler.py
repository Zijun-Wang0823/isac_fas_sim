from __future__ import annotations

import numpy as np

from core.types import CSISummaryFeatures, ScheduleAction, SystemConfig


class NeuralScheduler:
    def __init__(
        self,
        config: SystemConfig,
        hidden_dim: int = 64,
        random_seed: int | None = None,
        stochastic: bool = False,
    ) -> None:
        self.config = config
        self.rng = np.random.default_rng(
            config.random_seed if random_seed is None else random_seed
        )
        self.stochastic = bool(stochastic)
        rng = self.rng
        self.user_net = _MLP(6, hidden_dim, rng)
        self.object_net = _MLP(5, hidden_dim, rng)
        self.last_trace: dict[str, np.ndarray | ScheduleAction] | None = None

    def __call__(self, *args, **kwargs) -> tuple[np.ndarray, np.ndarray]:
        return self.forward(*args, **kwargs)

    def forward(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        user_features, object_features = self.build_features(
            csi, q_buf, rate_violation, sensing_history
        )
        return self.user_net(user_features), self.object_net(object_features)

    def build_features(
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
        return user_features, object_features

    def decode(self, logits_c: np.ndarray, logits_s: np.ndarray) -> ScheduleAction:
        return ScheduleAction(
            M_c=_topk_mask(np.asarray(logits_c, dtype=float), self.config.g_max),
            M_s=_topk_mask(np.asarray(logits_s, dtype=float), self.config.u_max),
        )

    def schedule(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
    ) -> ScheduleAction:
        user_features, object_features = self.build_features(
            csi, q_buf, rate_violation, sensing_history
        )
        logits_c = self.user_net(user_features)
        logits_s = self.object_net(object_features)
        if self.stochastic:
            action = ScheduleAction(
                M_c=_sample_topk_mask(logits_c, self.config.g_max, self.rng),
                M_s=_sample_topk_mask(logits_s, self.config.u_max, self.rng),
            )
        else:
            action = self.decode(logits_c, logits_s)
        self.last_trace = {
            "user_features": user_features,
            "object_features": object_features,
            "logits_c": logits_c,
            "logits_s": logits_s,
            "schedule": action,
        }
        return action

    def reinforce_update(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
        schedule: ScheduleAction,
        advantage: float,
        *,
        learning_rate: float,
        entropy_coef: float = 0.0,
        grad_clip: float = 5.0,
    ) -> None:
        user_features, object_features = self.build_features(
            csi, q_buf, rate_violation, sensing_history
        )
        self.user_net.policy_update(
            user_features,
            schedule.M_c,
            advantage,
            learning_rate=learning_rate,
            entropy_coef=entropy_coef,
            grad_clip=grad_clip,
        )
        self.object_net.policy_update(
            object_features,
            schedule.M_s,
            advantage,
            learning_rate=learning_rate,
            entropy_coef=entropy_coef,
            grad_clip=grad_clip,
        )

    def supervised_update(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
        target_schedule: ScheduleAction,
        *,
        learning_rate: float,
        weight: float = 1.0,
        grad_clip: float = 5.0,
    ) -> None:
        user_features, object_features = self.build_features(
            csi, q_buf, rate_violation, sensing_history
        )
        self.user_net.policy_update(
            user_features,
            target_schedule.M_c,
            weight,
            learning_rate=learning_rate,
            entropy_coef=0.0,
            grad_clip=grad_clip,
        )
        self.object_net.policy_update(
            object_features,
            target_schedule.M_s,
            weight,
            learning_rate=learning_rate,
            entropy_coef=0.0,
            grad_clip=grad_clip,
        )

    def save(self, path: str) -> None:
        np.savez(
            path,
            hidden_dim=self.user_net.W1.shape[1],
            user_W1=self.user_net.W1,
            user_b1=self.user_net.b1,
            user_W2=self.user_net.W2,
            user_b2=self.user_net.b2,
            object_W1=self.object_net.W1,
            object_b1=self.object_net.b1,
            object_W2=self.object_net.W2,
            object_b2=self.object_net.b2,
        )

    def load(self, path: str) -> None:
        data = np.load(path)
        _load_mlp(self.user_net, data, "user")
        _load_mlp(self.object_net, data, "object")

    @classmethod
    def from_file(
        cls,
        config: SystemConfig,
        path: str,
        *,
        stochastic: bool = False,
        random_seed: int | None = None,
    ) -> "NeuralScheduler":
        data = np.load(path)
        hidden_dim = int(data["user_W1"].shape[1])
        scheduler = cls(
            config,
            hidden_dim=hidden_dim,
            random_seed=random_seed,
            stochastic=stochastic,
        )
        _load_mlp(scheduler.user_net, data, "user")
        _load_mlp(scheduler.object_net, data, "object")
        return scheduler


class _MLP:
    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator) -> None:
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(input_dim), size=(input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, 1))
        self.b2 = np.zeros(1)

    def __call__(self, features: np.ndarray) -> np.ndarray:
        hidden = np.maximum(features @ self.W1 + self.b1, 0.0)
        return (hidden @ self.W2 + self.b2).squeeze(-1)

    def policy_update(
        self,
        features: np.ndarray,
        selected_mask: np.ndarray,
        advantage: float,
        *,
        learning_rate: float,
        entropy_coef: float,
        grad_clip: float,
    ) -> None:
        z1 = features @ self.W1 + self.b1
        hidden = np.maximum(z1, 0.0)
        logits = (hidden @ self.W2 + self.b2).squeeze(-1)
        grad_logits = _selected_logit_gradient(
            logits, selected_mask, advantage, entropy_coef
        )
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        flat_features = features.reshape(-1, features.shape[-1])
        flat_grad = grad_logits.reshape(-1, 1)
        old_W2 = self.W2.copy()
        grad_W2 = flat_hidden.T @ flat_grad
        grad_b2 = np.sum(flat_grad, axis=0)
        grad_hidden = (flat_grad @ old_W2.T).reshape(hidden.shape)
        grad_z1 = grad_hidden * (z1 > 0.0)
        grad_W1 = flat_features.T @ grad_z1.reshape(-1, grad_z1.shape[-1])
        grad_b1 = np.sum(grad_z1.reshape(-1, grad_z1.shape[-1]), axis=0)
        for grad in (grad_W2, grad_b2, grad_W1, grad_b1):
            np.clip(grad, -grad_clip, grad_clip, out=grad)
        self.W2 += learning_rate * grad_W2
        self.b2 += learning_rate * grad_b2
        self.W1 += learning_rate * grad_W1
        self.b1 += learning_rate * grad_b1


def _load_mlp(model: _MLP, data: np.lib.npyio.NpzFile, prefix: str) -> None:
    W1 = data[f"{prefix}_W1"]
    b1 = data[f"{prefix}_b1"]
    W2 = data[f"{prefix}_W2"]
    b2 = data[f"{prefix}_b2"]
    if W1.shape != model.W1.shape or b1.shape != model.b1.shape:
        raise ValueError(f"{prefix} scheduler input/hidden shape mismatch")
    if W2.shape != model.W2.shape or b2.shape != model.b2.shape:
        raise ValueError(f"{prefix} scheduler output shape mismatch")
    model.W1 = W1.copy()
    model.b1 = b1.copy()
    model.W2 = W2.copy()
    model.b2 = b2.copy()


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


def _sample_topk_mask(
    logits: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    mask = np.zeros_like(logits, dtype=bool)
    count = min(int(k), logits.shape[1])
    if count <= 0:
        return mask
    for row_idx, row in enumerate(logits):
        probs = _softmax(row)
        selected = rng.choice(row.size, size=count, replace=False, p=probs)
        mask[row_idx, selected] = True
    return mask


def _selected_logit_gradient(
    logits: np.ndarray,
    selected_mask: np.ndarray,
    advantage: float,
    entropy_coef: float,
) -> np.ndarray:
    grad = np.zeros_like(logits, dtype=float)
    selected = np.asarray(selected_mask, dtype=bool)
    for row_idx, row in enumerate(logits):
        probs = _softmax(row)
        target = np.zeros_like(probs)
        count = int(np.sum(selected[row_idx]))
        if count > 0:
            target[selected[row_idx]] = 1.0 / count
        row_grad = float(advantage) * (target - probs)
        if entropy_coef > 0.0:
            safe_probs = np.maximum(probs, 1.0e-12)
            entropy = -float(np.sum(safe_probs * np.log(safe_probs)))
            row_grad += float(entropy_coef) * (
                -safe_probs * (np.log(safe_probs) + entropy)
            )
        grad[row_idx] = row_grad
    return grad


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_value = np.exp(shifted)
    return exp_value / np.sum(exp_value)
