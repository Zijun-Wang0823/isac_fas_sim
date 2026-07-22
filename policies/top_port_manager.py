from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from core.types import SystemConfig, TopAction


FORBIDDEN_TOP_STATE_KEYS = {"h", "a", "H", "A", "csi", "channel"}


@dataclass
class TopPolicyOutput:
    port_logits: np.ndarray
    duration_logits: np.ndarray


@dataclass
class CategoricalDistribution:
    logits: np.ndarray

    @property
    def probs(self) -> np.ndarray:
        finite_mask = np.isfinite(self.logits)
        if np.any(~np.any(finite_mask, axis=-1)):
            raise ValueError("categorical logits contain a row with no finite entries")
        max_logits = np.max(
            np.where(finite_mask, self.logits, -np.inf), axis=-1, keepdims=True
        )
        shifted = np.where(finite_mask, self.logits - max_logits, -np.inf)
        exp_value = np.exp(shifted)
        return exp_value / np.sum(exp_value, axis=-1, keepdims=True)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        generator = np.random.default_rng() if rng is None else rng
        probs = self.probs.reshape(-1, self.probs.shape[-1])
        samples = [generator.choice(row.size, p=row) for row in probs]
        return np.asarray(samples, dtype=int).reshape(self.probs.shape[:-1])


def top_state_to_tensor(state: dict[str, Any], config: SystemConfig) -> np.ndarray:
    forbidden = FORBIDDEN_TOP_STATE_KEYS.intersection(state)
    if forbidden:
        raise ValueError(f"top state contains selected-placement CSI keys: {forbidden}")
    pieces = [
        np.asarray(state["user_positions"], dtype=float).ravel(),
        np.asarray(state["object_positions"], dtype=float).ravel(),
        np.asarray(
            state.get(
                "user_velocities", np.zeros((config.num_users, 3), dtype=float)
            ),
            dtype=float,
        ).ravel(),
        np.asarray(
            state.get(
                "object_velocities", np.zeros((config.num_objects, 3), dtype=float)
            ),
            dtype=float,
        ).ravel(),
        np.asarray(state["previous_port_indices"], dtype=float).ravel()
        / max(config.num_candidate_ports - 1, 1),
        np.asarray(state["rate_history"], dtype=float).ravel(),
        np.asarray(state["sensing_schedule_count_history"], dtype=float).ravel(),
        np.asarray(state["violation_history"], dtype=float).ravel(),
        np.asarray(state["queue_lengths"], dtype=float).ravel()
        / max(config.queue_max_bits, config.epsilon),
        np.asarray(
            [state["e_sw_previous"], state["tau_sw_previous"]], dtype=float
        ),
    ]
    return np.concatenate(pieces).astype(np.float32)


class DiscreteTopPortManager:
    def __init__(
        self,
        config: SystemConfig,
        input_dim: int,
        hidden_dim: int = 64,
        random_seed: int | None = None,
    ) -> None:
        self.config = config
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.duration_choices = tuple(int(x) for x in config.top_duration_choices)
        self.num_durations = len(self.duration_choices)
        rng = np.random.default_rng(config.random_seed if random_seed is None else random_seed)
        scale = 1.0 / np.sqrt(max(self.input_dim, 1))
        self.W1 = rng.normal(0.0, scale, size=(self.input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim)
        self.W_port = rng.normal(
            0.0,
            1.0 / np.sqrt(hidden_dim),
            size=(
                hidden_dim,
                config.num_fa
                * config.num_active_ports_per_fa
                * config.num_candidate_ports,
            ),
        )
        self.b_port = np.zeros(
            config.num_fa * config.num_active_ports_per_fa * config.num_candidate_ports
        )
        self.W_duration = rng.normal(
            0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, self.num_durations)
        )
        self.b_duration = np.zeros(self.num_durations)

    def __call__(self, *args, **kwargs) -> TopPolicyOutput:
        return self.forward(*args, **kwargs)

    def forward(
        self,
        top_features: np.ndarray,
        *,
        port_mask: np.ndarray | None = None,
        duration_mask: np.ndarray | None = None,
    ) -> TopPolicyOutput:
        one_dimensional = np.asarray(top_features).ndim == 1
        features = np.asarray(top_features, dtype=float)
        if one_dimensional:
            features = features[None, :]
        if features.shape[-1] != self.input_dim:
            raise ValueError(f"top_features last dimension must be {self.input_dim}")

        hidden = _relu(_relu(features @ self.W1 + self.b1) @ self.W2 + self.b2)
        batch_shape = hidden.shape[:-1]
        port_logits = (hidden @ self.W_port + self.b_port).reshape(
            *batch_shape,
            self.config.num_fa,
            self.config.num_active_ports_per_fa,
            self.config.num_candidate_ports,
        )
        duration_logits = hidden @ self.W_duration + self.b_duration

        if port_mask is not None:
            mask = np.asarray(port_mask, dtype=bool)
            while mask.ndim < port_logits.ndim:
                mask = mask[None, ...]
            port_logits = np.where(mask, port_logits, -np.inf)
        if duration_mask is not None:
            mask = np.asarray(duration_mask, dtype=bool)
            while mask.ndim < duration_logits.ndim:
                mask = mask[None, ...]
            duration_logits = np.where(mask, duration_logits, -np.inf)

        if one_dimensional:
            port_logits = port_logits[0]
            duration_logits = duration_logits[0]
        return TopPolicyOutput(port_logits=port_logits, duration_logits=duration_logits)

    def distributions(
        self, output: TopPolicyOutput
    ) -> tuple[CategoricalDistribution, CategoricalDistribution]:
        return (
            CategoricalDistribution(logits=output.port_logits),
            CategoricalDistribution(logits=output.duration_logits),
        )

    def sample_action(
        self, output: TopPolicyOutput, rng: np.random.Generator | None = None
    ) -> TopAction:
        return self.sample_action_with_info(output, rng)["action"]

    def sample_action_with_info(
        self, output: TopPolicyOutput, rng: np.random.Generator | None = None
    ) -> dict[str, Any]:
        generator = np.random.default_rng() if rng is None else rng
        if output.port_logits.ndim != 3:
            raise ValueError("sample_action expects unbatched port logits")
        _, duration_dist = self.distributions(output)
        port_indices = _sample_unique_port_indices(output.port_logits, generator)
        duration_index = int(duration_dist.sample(generator))
        duration_probs = duration_dist.probs
        duration_value = int(self.duration_choices[duration_index])
        action = TopAction(
            port_indices=port_indices,
            duration=duration_value,
        )
        return {
            "action": action,
            "duration_index": duration_index,
            "duration_value": duration_value,
            "duration_log_prob": float(np.log(max(duration_probs[duration_index], 1.0e-12))),
            "duration_entropy": float(_categorical_entropy(duration_probs)),
            "duration_valid_mask": np.isfinite(output.duration_logits).copy(),
        }

    def greedy_action(self, output: TopPolicyOutput) -> TopAction:
        return self.greedy_action_with_info(output)["action"]

    def greedy_action_with_info(self, output: TopPolicyOutput) -> dict[str, Any]:
        if output.port_logits.ndim != 3:
            raise ValueError("greedy_action expects unbatched port logits")
        port_indices = _greedy_unique_port_indices(output.port_logits)
        finite = np.isfinite(output.duration_logits)
        if not np.any(finite):
            raise ValueError("duration logits contain no valid duration")
        duration_index = int(np.argmax(np.where(finite, output.duration_logits, -np.inf)))
        duration_probs = CategoricalDistribution(output.duration_logits).probs
        duration_value = int(self.duration_choices[duration_index])
        action = TopAction(
            port_indices=port_indices,
            duration=duration_value,
        )
        return {
            "action": action,
            "duration_index": duration_index,
            "duration_value": duration_value,
            "duration_log_prob": float(np.log(max(duration_probs[duration_index], 1.0e-12))),
            "duration_entropy": float(_categorical_entropy(duration_probs)),
            "duration_valid_mask": finite.copy(),
        }

    def reinforce_update(
        self,
        top_features: np.ndarray,
        action: TopAction,
        advantage: float,
        *,
        learning_rate: float,
        entropy_coef: float = 0.0,
        grad_clip: float = 5.0,
    ) -> None:
        features = np.asarray(top_features, dtype=float)
        if features.ndim != 1:
            raise ValueError("reinforce_update expects a single top feature vector")
        action.validate(self.config)
        cache = self._forward_cache(features)
        port_logits = cache["port_logits"].reshape(
            self.config.num_fa,
            self.config.num_active_ports_per_fa,
            self.config.num_candidate_ports,
        )
        duration_logits = cache["duration_logits"]
        grad_port = np.zeros_like(port_logits)
        for fa_idx in range(self.config.num_fa):
            used_ports: list[int] = []
            for active_idx in range(self.config.num_active_ports_per_fa):
                selected = int(action.port_indices[fa_idx, active_idx])
                masked_logits = _mask_used_ports(
                    port_logits[fa_idx, active_idx], used_ports
                )
                grad_port[fa_idx, active_idx] = _categorical_policy_gradient(
                    masked_logits,
                    selected,
                    advantage,
                    entropy_coef,
                )
                used_ports.append(selected)

        try:
            duration_offset = self.duration_choices.index(int(action.duration))
        except ValueError as exc:
            raise ValueError("action duration is not in top_duration_choices") from exc
        grad_duration = _categorical_policy_gradient(
            duration_logits, duration_offset, advantage, entropy_coef
        )
        self._apply_output_gradient(
            cache,
            grad_port.reshape(-1),
            grad_duration,
            learning_rate=learning_rate,
            grad_clip=grad_clip,
        )

    def save(self, path: str) -> None:
        np.savez(
            path,
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            W_port=self.W_port,
            b_port=self.b_port,
            W_duration=self.W_duration,
            b_duration=self.b_duration,
        )

    def load(self, path: str) -> None:
        data = np.load(path)
        self.W1 = data["W1"]
        self.b1 = data["b1"]
        self.W2 = data["W2"]
        self.b2 = data["b2"]
        self.W_port = data["W_port"]
        self.b_port = data["b_port"]
        self.W_duration = data["W_duration"]
        self.b_duration = data["b_duration"]

    def _forward_cache(self, features: np.ndarray) -> dict[str, np.ndarray]:
        z1 = features @ self.W1 + self.b1
        h1 = _relu(z1)
        z2 = h1 @ self.W2 + self.b2
        h2 = _relu(z2)
        port_logits = h2 @ self.W_port + self.b_port
        duration_logits = h2 @ self.W_duration + self.b_duration
        return {
            "features": features,
            "z1": z1,
            "h1": h1,
            "z2": z2,
            "h2": h2,
            "port_logits": port_logits,
            "duration_logits": duration_logits,
        }

    def _apply_output_gradient(
        self,
        cache: dict[str, np.ndarray],
        grad_port_flat: np.ndarray,
        grad_duration: np.ndarray,
        *,
        learning_rate: float,
        grad_clip: float,
    ) -> None:
        grad_port_flat = np.clip(grad_port_flat, -grad_clip, grad_clip)
        grad_duration = np.clip(grad_duration, -grad_clip, grad_clip)
        h2 = cache["h2"]
        h1 = cache["h1"]
        features = cache["features"]

        old_W_port = self.W_port.copy()
        old_W_duration = self.W_duration.copy()
        grad_W_port = np.outer(h2, grad_port_flat)
        grad_b_port = grad_port_flat
        grad_W_duration = np.outer(h2, grad_duration)
        grad_b_duration = grad_duration

        grad_h2 = grad_port_flat @ old_W_port.T + grad_duration @ old_W_duration.T
        grad_z2 = grad_h2 * (cache["z2"] > 0.0)
        old_W2 = self.W2.copy()
        grad_W2 = np.outer(h1, grad_z2)
        grad_b2 = grad_z2
        grad_h1 = grad_z2 @ old_W2.T
        grad_z1 = grad_h1 * (cache["z1"] > 0.0)
        grad_W1 = np.outer(features, grad_z1)
        grad_b1 = grad_z1

        for grad in (
            grad_W_port,
            grad_b_port,
            grad_W_duration,
            grad_b_duration,
            grad_W2,
            grad_b2,
            grad_W1,
            grad_b1,
        ):
            np.clip(grad, -grad_clip, grad_clip, out=grad)

        self.W_port += learning_rate * grad_W_port
        self.b_port += learning_rate * grad_b_port
        self.W_duration += learning_rate * grad_W_duration
        self.b_duration += learning_rate * grad_b_duration
        self.W2 += learning_rate * grad_W2
        self.b2 += learning_rate * grad_b2
        self.W1 += learning_rate * grad_W1
        self.b1 += learning_rate * grad_b1


def _relu(value: np.ndarray) -> np.ndarray:
    return np.maximum(value, 0.0)


def _sample_unique_port_indices(
    port_logits: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    logits = np.asarray(port_logits, dtype=float)
    if logits.ndim != 3:
        raise ValueError("port_logits must have shape [num_fa, L, num_candidate_ports]")
    indices = np.zeros(logits.shape[:2], dtype=np.int64)
    for fa_idx in range(logits.shape[0]):
        used_ports: list[int] = []
        for active_idx in range(logits.shape[1]):
            masked_logits = _mask_used_ports(logits[fa_idx, active_idx], used_ports)
            probs = _softmax(masked_logits)
            selected = int(rng.choice(masked_logits.size, p=probs))
            indices[fa_idx, active_idx] = selected
            used_ports.append(selected)
    return indices


def _greedy_unique_port_indices(port_logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(port_logits, dtype=float)
    if logits.ndim != 3:
        raise ValueError("port_logits must have shape [num_fa, L, num_candidate_ports]")
    indices = np.zeros(logits.shape[:2], dtype=np.int64)
    for fa_idx in range(logits.shape[0]):
        used_ports: list[int] = []
        for active_idx in range(logits.shape[1]):
            masked_logits = _mask_used_ports(logits[fa_idx, active_idx], used_ports)
            selected = int(np.argmax(masked_logits))
            indices[fa_idx, active_idx] = selected
            used_ports.append(selected)
    return indices


def _mask_used_ports(logits: np.ndarray, used_ports: list[int]) -> np.ndarray:
    masked = np.asarray(logits, dtype=float).copy()
    if used_ports:
        masked[np.asarray(used_ports, dtype=int)] = -np.inf
    if not np.any(np.isfinite(masked)):
        raise ValueError("no unused candidate ports are available")
    return masked


def _categorical_policy_gradient(
    logits: np.ndarray, selected_index: int, advantage: float, entropy_coef: float
) -> np.ndarray:
    finite_mask = np.isfinite(logits)
    probs = _softmax(logits)
    one_hot = np.zeros_like(probs)
    one_hot[selected_index] = 1.0
    grad = float(advantage) * (one_hot - probs)
    if entropy_coef > 0.0:
        safe_probs = np.maximum(probs, 1.0e-12)
        entropy = -float(np.sum(safe_probs * np.log(safe_probs)))
        grad += float(entropy_coef) * (-safe_probs * (np.log(safe_probs) + entropy))
    grad[~finite_mask] = 0.0
    return grad


def _softmax(logits: np.ndarray) -> np.ndarray:
    finite_mask = np.isfinite(logits)
    if not np.any(finite_mask):
        raise ValueError("cannot softmax logits with no finite entries")
    shifted = np.full_like(logits, -np.inf, dtype=float)
    shifted[finite_mask] = logits[finite_mask] - np.max(logits[finite_mask])
    exp_value = np.exp(shifted)
    return exp_value / np.sum(exp_value)


def _categorical_entropy(probs: np.ndarray) -> float:
    safe = np.maximum(np.asarray(probs, dtype=float), 1.0e-12)
    return float(-np.sum(safe * np.log(safe)))
