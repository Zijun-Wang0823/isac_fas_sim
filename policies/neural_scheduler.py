from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from core.types import CSISummaryFeatures, ScheduleAction, SystemConfig


@dataclass
class SchedulerDecision:
    action: ScheduleAction
    log_prob: float
    entropy: float
    logits_c: np.ndarray
    logits_s: np.ndarray
    probs_c: np.ndarray
    probs_s: np.ndarray


class NeuralScheduler:
    """Factorized per-RB neural scheduler.

    The actor scores users and sensing objects per RB from CSI-summary features.
    It samples/decodes sequential categorical selections without replacement,
    preserving the existing ``sum_k M_c[b,k] <= g_max`` and
    ``sum_u M_s[b,u] <= u_max`` semantics.
    """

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
        self._gap_enabled = config.layer2_gap_input_mode != "disabled"
        self._history_enabled = config.layer2_gap_input_mode == "predecision_and_history"
        self.user_feature_dim = 6 + (3 if self._gap_enabled else 0) + (2 if self._history_enabled else 0)
        self.object_feature_dim = 5 + (3 if self._gap_enabled else 0) + (2 if self._history_enabled else 0)
        self.value_feature_dim = 8 + (4 if self._gap_enabled else 0) + (2 if self._history_enabled else 0)
        self.user_net = _MLP(self.user_feature_dim, hidden_dim, rng)
        self.object_net = _MLP(self.object_feature_dim, hidden_dim, rng)
        self.value_w = rng.normal(0.0, 1.0 / np.sqrt(self.value_feature_dim), size=self.value_feature_dim)
        self.value_b = 0.0
        self.last_trace: dict[str, Any] | None = None

    def __call__(self, *args, **kwargs) -> tuple[np.ndarray, np.ndarray]:
        return self.forward(*args, **kwargs)

    def forward(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.forward_logits(csi, q_buf, rate_violation, sensing_history)

    def forward_logits(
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
            ]
            + self._comm_gap_feature_planes(csi),
            axis=-1,
        )
        object_features = np.stack(
            [
                csi.g_s,
                csi.scnr0_s,
                np.mean(csi.rho_ss, axis=2),
                np.mean(csi.rho_cs, axis=1),
                np.repeat(sensing_need, self.config.num_rb, axis=0),
            ]
            + self._sense_gap_feature_planes(csi),
            axis=-1,
        )
        return user_features, object_features

    def _comm_gap_feature_planes(self, csi: CSISummaryFeatures) -> list[np.ndarray]:
        if not self._gap_enabled:
            return []
        if csi.pre_gap_comm is None:
            base = np.zeros((self.config.num_rb, self.config.num_users), dtype=float)
            planes = [base, base, base]
        else:
            gap = np.asarray(csi.pre_gap_comm, dtype=float).transpose(1, 0, 2)
            planes = [gap[:, :, 0], gap[:, :, 2], gap[:, :, 4]]
        if self._history_enabled:
            history = _history_planes(csi, self.config.num_users)
            planes.extend(history)
        return planes

    def _sense_gap_feature_planes(self, csi: CSISummaryFeatures) -> list[np.ndarray]:
        if not self._gap_enabled:
            return []
        if csi.pre_gap_sense is None:
            base = np.zeros((self.config.num_rb, self.config.num_objects), dtype=float)
            planes = [base, base, base]
        else:
            gap = np.asarray(csi.pre_gap_sense, dtype=float).transpose(1, 0, 2)
            planes = [gap[:, :, 0], gap[:, :, 2], gap[:, :, 4]]
        if self._history_enabled:
            history = _history_planes(csi, self.config.num_objects)
            planes.extend(history)
        return planes

    def greedy_action(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
    ) -> SchedulerDecision:
        logits_c, logits_s = self.forward_logits(
            csi, q_buf, rate_violation, sensing_history
        )
        action = ScheduleAction(
            M_c=_topk_mask(np.asarray(logits_c, dtype=float), self.config.g_max),
            M_s=_topk_mask(np.asarray(logits_s, dtype=float), self.config.u_max),
        )
        decision = self._decision_from_logits(action, logits_c, logits_s)
        self.last_trace = self._trace(csi, q_buf, rate_violation, sensing_history, decision)
        return decision

    def sample_action(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> SchedulerDecision:
        generator = self.rng if rng is None else rng
        logits_c, logits_s = self.forward_logits(
            csi, q_buf, rate_violation, sensing_history
        )
        M_c, logp_c, entropy_c = _sample_topk_mask_with_stats(
            logits_c, self.config.g_max, generator
        )
        M_s, logp_s, entropy_s = _sample_topk_mask_with_stats(
            logits_s, self.config.u_max, generator
        )
        action = ScheduleAction(M_c=M_c, M_s=M_s)
        decision = SchedulerDecision(
            action=action,
            log_prob=float(logp_c + logp_s),
            entropy=float(entropy_c + entropy_s),
            logits_c=np.asarray(logits_c, dtype=float),
            logits_s=np.asarray(logits_s, dtype=float),
            probs_c=_row_softmax(logits_c),
            probs_s=_row_softmax(logits_s),
        )
        self.last_trace = self._trace(csi, q_buf, rate_violation, sensing_history, decision)
        return decision

    def schedule(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
    ) -> ScheduleAction:
        decision = (
            self.sample_action(csi, q_buf, rate_violation, sensing_history)
            if self.stochastic
            else self.greedy_action(csi, q_buf, rate_violation, sensing_history)
        )
        return decision.action

    def decode(self, logits_c: np.ndarray, logits_s: np.ndarray) -> ScheduleAction:
        action = ScheduleAction(
            M_c=_topk_mask(np.asarray(logits_c, dtype=float), self.config.g_max),
            M_s=_topk_mask(np.asarray(logits_s, dtype=float), self.config.u_max),
        )
        action.validate(self.config)
        return action

    def log_prob_of_action(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
        schedule: ScheduleAction,
    ) -> float:
        logits_c, logits_s = self.forward_logits(
            csi, q_buf, rate_violation, sensing_history
        )
        return float(
            _log_prob_of_topk_mask(logits_c, schedule.M_c, self.config.g_max)
            + _log_prob_of_topk_mask(logits_s, schedule.M_s, self.config.u_max)
        )

    def entropy(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
    ) -> float:
        logits_c, logits_s = self.forward_logits(
            csi, q_buf, rate_violation, sensing_history
        )
        return float(
            _topk_entropy(logits_c, self.config.g_max)
            + _topk_entropy(logits_s, self.config.u_max)
        )

    def predict_value(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
    ) -> float:
        features = self.value_features(csi, q_buf, rate_violation, sensing_history)
        return float(features @ self.value_w + self.value_b)

    def value_features(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
    ) -> np.ndarray:
        history = np.asarray(sensing_history, dtype=float)
        sensing_need = _normalize(np.max(history, initial=0.0) - history)
        values = [
                np.mean(csi.g_c),
                np.max(csi.g_c, initial=0.0),
                np.mean(csi.rate0_c),
                np.mean(csi.g_s),
                np.max(csi.scnr0_s, initial=0.0),
                np.mean(_normalize(np.asarray(q_buf, dtype=float))),
                np.mean(_normalize(np.asarray(rate_violation, dtype=float))),
                np.mean(sensing_need) if sensing_need.size else 0.0,
            ]
        if self._gap_enabled:
            if csi.pre_gap_comm is None:
                values.extend([0.0, 0.0])
            else:
                values.extend([float(np.mean(csi.pre_gap_comm[..., 0])), float(np.mean(csi.pre_gap_comm[..., 4]))])
            if csi.pre_gap_sense is None:
                values.extend([0.0, 0.0])
            else:
                values.extend([float(np.mean(csi.pre_gap_sense[..., 0])), float(np.mean(csi.pre_gap_sense[..., 4]))])
        if self._history_enabled:
            if csi.previous_realized_gap_summary is None:
                values.extend([0.0, 0.0])
            else:
                values.extend([
                    float(np.mean(csi.previous_realized_gap_summary[:, 0])),
                    float(np.mean(csi.previous_realized_gap_summary[:, 4])),
                ])
        return np.asarray(values, dtype=float)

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

    def actor_critic_update(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
        schedule: ScheduleAction,
        reward: float,
        *,
        learning_rate: float,
        value_learning_rate: float | None = None,
        entropy_coef: float = 0.0,
        grad_clip: float = 5.0,
    ) -> dict[str, float]:
        value = self.predict_value(csi, q_buf, rate_violation, sensing_history)
        advantage = float(reward) - value
        log_prob = self.log_prob_of_action(
            csi, q_buf, rate_violation, sensing_history, schedule
        )
        entropy = self.entropy(csi, q_buf, rate_violation, sensing_history)
        self.reinforce_update(
            csi,
            q_buf,
            rate_violation,
            sensing_history,
            schedule,
            advantage,
            learning_rate=learning_rate,
            entropy_coef=entropy_coef,
            grad_clip=grad_clip,
        )
        value_lr = learning_rate if value_learning_rate is None else value_learning_rate
        value_loss = self._value_update(
            csi,
            q_buf,
            rate_violation,
            sensing_history,
            target=float(reward),
            learning_rate=value_lr,
            grad_clip=grad_clip,
        )
        return {
            "actor_loss": float(-advantage * log_prob),
            "value_loss": float(value_loss),
            "advantage": float(advantage),
            "value": float(value),
            "log_prob": float(log_prob),
            "entropy": float(entropy),
        }

    def _value_update(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
        *,
        target: float,
        learning_rate: float,
        grad_clip: float,
    ) -> float:
        features = self.value_features(csi, q_buf, rate_violation, sensing_history)
        value = float(features @ self.value_w + self.value_b)
        error = float(target) - value
        grad_w = np.clip(error * features, -grad_clip, grad_clip)
        grad_b = float(np.clip(error, -grad_clip, grad_clip))
        self.value_w += float(learning_rate) * grad_w
        self.value_b += float(learning_rate) * grad_b
        return 0.5 * error * error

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
    ) -> dict[str, float]:
        user_features, object_features = self.build_features(
            csi, q_buf, rate_violation, sensing_history
        )
        losses = self.behavior_cloning_loss(
            csi, q_buf, rate_violation, sensing_history, target_schedule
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
        return losses

    def behavior_cloning_loss(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
        target_schedule: ScheduleAction,
    ) -> dict[str, float]:
        logits_c, logits_s = self.forward_logits(
            csi, q_buf, rate_violation, sensing_history
        )
        comm_loss = -_log_prob_of_topk_mask(
            logits_c, target_schedule.M_c, self.config.g_max
        ) / max(self.config.num_rb, 1)
        sensing_loss = -_log_prob_of_topk_mask(
            logits_s, target_schedule.M_s, self.config.u_max
        ) / max(self.config.num_rb, 1)
        return {
            "bc_loss": float(comm_loss + sensing_loss),
            "comm_bc_loss": float(comm_loss),
            "sensing_bc_loss": float(sensing_loss),
        }

    def parameter_vector(self) -> np.ndarray:
        return np.concatenate(
            [
                self.user_net.parameter_vector(),
                self.object_net.parameter_vector(),
                self.value_w.ravel(),
                np.asarray([self.value_b], dtype=float),
            ]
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
            value_w=self.value_w,
            value_b=np.asarray([self.value_b], dtype=float),
        )

    def load(self, path: str) -> None:
        data = np.load(path)
        _load_mlp(self.user_net, data, "user")
        _load_mlp(self.object_net, data, "object")
        if "value_w" in data:
            self.value_w = np.asarray(data["value_w"], dtype=float).copy()
        if "value_b" in data:
            self.value_b = float(np.asarray(data["value_b"]).ravel()[0])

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
        scheduler.load(path)
        return scheduler

    def _decision_from_logits(
        self, action: ScheduleAction, logits_c: np.ndarray, logits_s: np.ndarray
    ) -> SchedulerDecision:
        action.validate(self.config)
        return SchedulerDecision(
            action=action,
            log_prob=float(
                _log_prob_of_topk_mask(logits_c, action.M_c, self.config.g_max)
                + _log_prob_of_topk_mask(logits_s, action.M_s, self.config.u_max)
            ),
            entropy=float(
                _topk_entropy(logits_c, self.config.g_max)
                + _topk_entropy(logits_s, self.config.u_max)
            ),
            logits_c=np.asarray(logits_c, dtype=float),
            logits_s=np.asarray(logits_s, dtype=float),
            probs_c=_row_softmax(logits_c),
            probs_s=_row_softmax(logits_s),
        )

    def _trace(
        self,
        csi: CSISummaryFeatures,
        q_buf: np.ndarray,
        rate_violation: np.ndarray,
        sensing_history: np.ndarray,
        decision: SchedulerDecision,
    ) -> dict[str, Any]:
        user_features, object_features = self.build_features(
            csi, q_buf, rate_violation, sensing_history
        )
        return {
            "user_features": user_features,
            "object_features": object_features,
            "logits_c": decision.logits_c,
            "logits_s": decision.logits_s,
            "probs_c": decision.probs_c,
            "probs_s": decision.probs_s,
            "schedule": decision.action,
            "log_prob": decision.log_prob,
            "entropy": decision.entropy,
        }


class _MLP:
    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator) -> None:
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(input_dim), size=(input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, 1))
        self.b2 = np.zeros(1)

    def __call__(self, features: np.ndarray) -> np.ndarray:
        hidden = np.maximum(features @ self.W1 + self.b1, 0.0)
        return (hidden @ self.W2 + self.b2).squeeze(-1)

    def parameter_vector(self) -> np.ndarray:
        return np.concatenate(
            [self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()]
        )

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


def _history_planes(csi: CSISummaryFeatures, count: int) -> list[np.ndarray]:
    if csi.previous_realized_gap_summary is None:
        base = np.zeros((csi.g_c.shape[0], count), dtype=float)
        return [base, base]
    summary = np.asarray(csi.previous_realized_gap_summary, dtype=float)
    chordal = np.repeat(summary[:, 0:1], count, axis=1)
    loss = np.repeat(summary[:, 4:5], count, axis=1)
    return [chordal, loss]


def _topk_mask(logits: np.ndarray, k: int) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    mask = np.zeros_like(logits, dtype=bool)
    count = min(int(k), logits.shape[1])
    if count <= 0:
        return mask
    indices = np.argsort(logits, axis=1)[:, -count:]
    rows = np.arange(logits.shape[0])[:, None]
    mask[rows, indices] = True
    return mask


def _sample_topk_mask_with_stats(
    logits: np.ndarray, k: int, rng: np.random.Generator
) -> tuple[np.ndarray, float, float]:
    logits = np.asarray(logits, dtype=float)
    mask = np.zeros_like(logits, dtype=bool)
    count = min(int(k), logits.shape[1])
    if count <= 0:
        return mask, 0.0, 0.0
    log_prob = 0.0
    entropy = 0.0
    for row_idx, row in enumerate(logits):
        available = np.ones(row.size, dtype=bool)
        for _ in range(count):
            masked_logits = np.where(available, row, -np.inf)
            probs = _softmax(masked_logits)
            selected = int(rng.choice(row.size, p=probs))
            log_prob += float(np.log(max(probs[selected], 1.0e-12)))
            entropy += _categorical_entropy(probs)
            mask[row_idx, selected] = True
            available[selected] = False
    return mask, log_prob, entropy


def _log_prob_of_topk_mask(logits: np.ndarray, selected_mask: np.ndarray, k: int) -> float:
    logits = np.asarray(logits, dtype=float)
    selected = np.asarray(selected_mask, dtype=bool)
    count = min(int(k), logits.shape[1])
    if count <= 0:
        return 0.0
    log_prob = 0.0
    for row_idx, row in enumerate(logits):
        available = np.ones(row.size, dtype=bool)
        selected_indices = np.flatnonzero(selected[row_idx])
        if selected_indices.size == 0:
            continue
        order_scores = row[selected_indices]
        selected_indices = selected_indices[np.argsort(order_scores)[::-1]]
        for selected_idx in selected_indices[:count]:
            masked_logits = np.where(available, row, -np.inf)
            probs = _softmax(masked_logits)
            log_prob += float(np.log(max(probs[int(selected_idx)], 1.0e-12)))
            available[int(selected_idx)] = False
    return float(log_prob)


def _topk_entropy(logits: np.ndarray, k: int) -> float:
    logits = np.asarray(logits, dtype=float)
    count = min(int(k), logits.shape[1])
    if count <= 0:
        return 0.0
    entropy = 0.0
    for row in logits:
        available = np.ones(row.size, dtype=bool)
        for _ in range(count):
            masked_logits = np.where(available, row, -np.inf)
            probs = _softmax(masked_logits)
            entropy += _categorical_entropy(probs)
            selected = int(np.argmax(probs))
            available[selected] = False
    return float(entropy)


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


def _row_softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    return np.vstack([_softmax(row) for row in logits])


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    finite_mask = np.isfinite(logits)
    if not np.any(finite_mask):
        raise ValueError("cannot softmax logits with no finite entries")
    shifted = np.full_like(logits, -np.inf, dtype=float)
    shifted[finite_mask] = logits[finite_mask] - np.max(logits[finite_mask])
    exp_value = np.exp(shifted)
    return exp_value / np.sum(exp_value)


def _categorical_entropy(probs: np.ndarray) -> float:
    safe_probs = np.maximum(np.asarray(probs, dtype=float), 1.0e-12)
    return float(-np.sum(safe_probs * np.log(safe_probs)))
