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
        shifted = self.logits - np.max(self.logits, axis=-1, keepdims=True)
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
        np.asarray(state["previous_port_indices"], dtype=float).ravel()
        / max(config.num_candidate_ports - 1, 1),
        np.asarray(state["rate_history"], dtype=float).ravel(),
        np.asarray(state["sensing_history"], dtype=float).ravel(),
        np.asarray(state["violation_history"], dtype=float).ravel(),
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
        self.num_durations = config.duration_max - config.duration_min + 1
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

    def greedy_action(self, output: TopPolicyOutput) -> TopAction:
        if output.port_logits.ndim != 3:
            raise ValueError("greedy_action expects unbatched port logits")
        port_indices = np.argmax(output.port_logits, axis=-1)
        duration_offset = int(np.argmax(output.duration_logits))
        return TopAction(
            port_indices=port_indices,
            duration=self.config.duration_min + duration_offset,
        )


def _relu(value: np.ndarray) -> np.ndarray:
    return np.maximum(value, 0.0)
