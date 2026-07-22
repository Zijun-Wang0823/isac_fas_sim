from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from core.ports import repair_or_raise_invalid_ports
from core.types import SystemConfig
from policies.structured_top_action import StructuredTopAction, structured_action_to_top_action


@dataclass
class StructuredPolicyOutput:
    gate_logits: np.ndarray
    fa_logits: np.ndarray
    slot_logits: np.ndarray
    delta_logits: np.ndarray
    duration_logits: np.ndarray


@dataclass
class StructuredActionSample:
    action: StructuredTopAction
    log_probability: float
    entropy: float
    valid_masks: dict[str, np.ndarray]
    sample_order: tuple[str, ...]
    component_indices: dict[str, int]
    move_exploration_probability: float


class StructuredLayer1Policy:
    """Sparse one-FA/one-slot Layer-1 actor with exact behavior log probability."""

    schema_version = "structured_layer1_single_local_move_v1"

    def __init__(
        self,
        config: SystemConfig,
        input_dim: int,
        *,
        hidden_dim: int = 128,
        random_seed: int = 1,
    ) -> None:
        self.config = config
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.duration_choices = tuple(int(x) for x in config.top_duration_choices)
        self.delta_choices = tuple(int(x) for x in config.top_move_deltas)
        rng = np.random.default_rng(int(random_seed))
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(max(self.input_dim, 1)), (self.input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), (hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim)
        self._heads = {
            "gate": self._new_head(rng, 2),
            "fa": self._new_head(rng, config.num_fa),
            "slot": self._new_head(rng, config.num_active_ports_per_fa),
            "delta": self._new_head(rng, len(self.delta_choices)),
            "duration": self._new_head(rng, len(self.duration_choices)),
        }
        duration_weight, _ = self._heads["duration"]
        duration_prior = -1.5 * np.log(
            np.asarray(self.duration_choices, dtype=float)
            / float(min(self.duration_choices))
        )
        self._heads["duration"] = (duration_weight, duration_prior)

    def _new_head(
        self, rng: np.random.Generator, width: int
    ) -> tuple[np.ndarray, np.ndarray]:
        return (
            rng.normal(0.0, 1.0 / np.sqrt(self.hidden_dim), (self.hidden_dim, width)),
            np.zeros(width),
        )

    def forward(self, features: np.ndarray) -> StructuredPolicyOutput:
        cache = self._forward_cache(features)
        return StructuredPolicyOutput(
            gate_logits=cache["gate_logits"],
            fa_logits=cache["fa_logits"],
            slot_logits=cache["slot_logits"],
            delta_logits=cache["delta_logits"],
            duration_logits=cache["duration_logits"],
        )

    __call__ = forward

    def sample_action(
        self,
        features: np.ndarray,
        previous_indices: np.ndarray,
        rng: np.random.Generator,
        *,
        move_exploration_probability: float = 0.0,
    ) -> StructuredActionSample:
        previous = repair_or_raise_invalid_ports(previous_indices, self.config)
        output = self.forward(features)
        explore = float(np.clip(move_exploration_probability, 0.0, 1.0))
        base_gate = _softmax(output.gate_logits)
        gate_probs = (1.0 - explore) * base_gate + explore * np.array([0.0, 1.0])
        gate = int(rng.choice(2, p=gate_probs))
        duration_probs = _softmax(output.duration_logits)
        duration_idx = int(rng.choice(len(self.duration_choices), p=duration_probs))
        log_probability = _log_prob(gate_probs, gate) + _log_prob(duration_probs, duration_idx)
        entropy = _entropy(gate_probs) + _entropy(duration_probs)
        masks = {
            "gate": np.ones(2, dtype=bool),
            "duration": np.ones(len(self.duration_choices), dtype=bool),
        }
        indices = {"gate": gate, "duration": duration_idx}
        order = ["gate", "duration"]
        if gate == 0:
            action = StructuredTopAction(
                move_gate=0,
                moved_fas=np.zeros(0, dtype=np.int64),
                moved_port_slots=[],
                delta_ports=[],
                duration=self.duration_choices[duration_idx],
            )
        else:
            fa_probs = _softmax(output.fa_logits)
            fa_idx = int(rng.choice(self.config.num_fa, p=fa_probs))
            slot_probs = _softmax(output.slot_logits)
            slot_idx = int(rng.choice(self.config.num_active_ports_per_fa, p=slot_probs))
            delta_mask = _valid_delta_mask(previous, fa_idx, slot_idx, self.config)
            delta_probs = _masked_softmax(output.delta_logits, delta_mask)
            delta_idx = int(rng.choice(len(self.delta_choices), p=delta_probs))
            log_probability += (
                _log_prob(fa_probs, fa_idx)
                + _log_prob(slot_probs, slot_idx)
                + _log_prob(delta_probs, delta_idx)
            )
            entropy += _entropy(fa_probs) + _entropy(slot_probs) + _entropy(delta_probs)
            masks.update(
                {
                    "fa": np.ones(self.config.num_fa, dtype=bool),
                    "slot": np.ones(self.config.num_active_ports_per_fa, dtype=bool),
                    "delta": delta_mask,
                }
            )
            indices.update({"fa": fa_idx, "slot": slot_idx, "delta": delta_idx})
            order.extend(["fa", "slot", "delta"])
            action = StructuredTopAction(
                move_gate=1,
                moved_fas=np.asarray([fa_idx]),
                moved_port_slots=[np.asarray([slot_idx])],
                delta_ports=[np.asarray([self.delta_choices[delta_idx]])],
                duration=self.duration_choices[duration_idx],
            )
            physical = structured_action_to_top_action(previous, action, self.config)
            if np.array_equal(physical.port_indices, previous):
                raise RuntimeError("sampled structured move did not change physical ports")
        action.validate(self.config)
        return StructuredActionSample(
            action=action,
            log_probability=float(log_probability),
            entropy=float(entropy),
            valid_masks=masks,
            sample_order=tuple(order),
            component_indices=indices,
            move_exploration_probability=explore,
        )

    def greedy_action(
        self, features: np.ndarray, previous_indices: np.ndarray
    ) -> StructuredTopAction:
        previous = repair_or_raise_invalid_ports(previous_indices, self.config)
        output = self.forward(features)
        gate = int(np.argmax(output.gate_logits))
        duration_idx = int(np.argmax(output.duration_logits))
        if gate == 0:
            return StructuredTopAction(0, np.zeros(0, dtype=np.int64), [], [], self.duration_choices[duration_idx])
        fa_idx = int(np.argmax(output.fa_logits))
        slot_idx = int(np.argmax(output.slot_logits))
        mask = _valid_delta_mask(previous, fa_idx, slot_idx, self.config)
        delta_idx = int(np.argmax(np.where(mask, output.delta_logits, -np.inf)))
        return StructuredTopAction(
            1,
            np.asarray([fa_idx]),
            [np.asarray([slot_idx])],
            [np.asarray([self.delta_choices[delta_idx]])],
            self.duration_choices[duration_idx],
        )

    def log_probability(
        self,
        features: np.ndarray,
        previous_indices: np.ndarray,
        action: StructuredTopAction,
        *,
        move_exploration_probability: float = 0.0,
    ) -> float:
        action.validate(self.config)
        output = self.forward(features)
        explore = float(np.clip(move_exploration_probability, 0.0, 1.0))
        gate_probs = (1.0 - explore) * _softmax(output.gate_logits) + explore * np.array([0.0, 1.0])
        duration_idx = self.duration_choices.index(int(action.duration))
        value = _log_prob(gate_probs, action.move_gate) + _log_prob(
            _softmax(output.duration_logits), duration_idx
        )
        if action.move_gate:
            if action.moved_fas.size != 1 or action.moved_port_slots[0].size != 1:
                raise ValueError("policy supports one moved FA and one moved slot")
            fa_idx = int(action.moved_fas[0])
            slot_idx = int(action.moved_port_slots[0][0])
            delta_idx = self.delta_choices.index(int(action.delta_ports[0][0]))
            mask = _valid_delta_mask(previous_indices, fa_idx, slot_idx, self.config)
            value += _log_prob(_softmax(output.fa_logits), fa_idx)
            value += _log_prob(_softmax(output.slot_logits), slot_idx)
            value += _log_prob(_masked_softmax(output.delta_logits, mask), delta_idx)
        return float(value)

    def reinforce_update(
        self,
        features: np.ndarray,
        previous_indices: np.ndarray,
        sample: StructuredActionSample,
        advantage: float,
        *,
        learning_rate: float,
        entropy_coef: float,
        grad_clip: float,
    ) -> float:
        if not np.isfinite(advantage):
            raise FloatingPointError("nonfinite Layer-1 advantage")
        cache = self._forward_cache(features)
        action = sample.action
        gradients: dict[str, np.ndarray] = {}
        explore = sample.move_exploration_probability
        gradients["gate"] = _mixture_categorical_gradient(
            cache["gate_logits"], action.move_gate, advantage, entropy_coef, explore
        )
        duration_idx = self.duration_choices.index(action.duration)
        gradients["duration"] = _categorical_gradient(
            cache["duration_logits"], duration_idx, advantage, entropy_coef
        )
        if action.move_gate:
            fa_idx = int(action.moved_fas[0])
            slot_idx = int(action.moved_port_slots[0][0])
            delta_idx = self.delta_choices.index(int(action.delta_ports[0][0]))
            gradients["fa"] = _categorical_gradient(cache["fa_logits"], fa_idx, advantage, entropy_coef)
            gradients["slot"] = _categorical_gradient(cache["slot_logits"], slot_idx, advantage, entropy_coef)
            gradients["delta"] = _categorical_gradient(
                cache["delta_logits"],
                delta_idx,
                advantage,
                entropy_coef,
                mask=sample.valid_masks["delta"],
            )
        else:
            gradients.update(
                {
                    "fa": np.zeros_like(cache["fa_logits"]),
                    "slot": np.zeros_like(cache["slot_logits"]),
                    "delta": np.zeros_like(cache["delta_logits"]),
                }
            )
        norm = self._apply_gradients(cache, gradients, learning_rate, grad_clip)
        if not np.isfinite(norm):
            raise FloatingPointError("nonfinite Layer-1 gradient")
        return norm

    def _forward_cache(self, features: np.ndarray) -> dict[str, np.ndarray]:
        x = np.asarray(features, dtype=float)
        if x.shape != (self.input_dim,) or not np.all(np.isfinite(x)):
            raise ValueError("Layer-1 features must be one finite normalized vector")
        z1 = x @ self.W1 + self.b1
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ self.W2 + self.b2
        h2 = np.maximum(z2, 0.0)
        cache = {"features": x, "z1": z1, "h1": h1, "z2": z2, "h2": h2}
        for name, (weight, bias) in self._heads.items():
            cache[f"{name}_logits"] = h2 @ weight + bias
        return cache

    def _apply_gradients(
        self,
        cache: dict[str, np.ndarray],
        gradients: dict[str, np.ndarray],
        learning_rate: float,
        grad_clip: float,
    ) -> float:
        head_weights = {name: values[0].copy() for name, values in self._heads.items()}
        grad_h2 = np.zeros(self.hidden_dim)
        updates: list[np.ndarray] = []
        for name, grad_logits in gradients.items():
            grad_logits = np.asarray(grad_logits, dtype=float)
            grad_h2 += grad_logits @ head_weights[name].T
            grad_w = np.outer(cache["h2"], grad_logits)
            updates.extend([grad_w, grad_logits])
        grad_z2 = grad_h2 * (cache["z2"] > 0.0)
        old_w2 = self.W2.copy()
        grad_w2 = np.outer(cache["h1"], grad_z2)
        grad_b2 = grad_z2
        grad_z1 = (grad_z2 @ old_w2.T) * (cache["z1"] > 0.0)
        grad_w1 = np.outer(cache["features"], grad_z1)
        grad_b1 = grad_z1
        updates.extend([grad_w2, grad_b2, grad_w1, grad_b1])
        total_norm = float(np.sqrt(sum(float(np.sum(value**2)) for value in updates)))
        scale = min(1.0, float(grad_clip) / max(total_norm, 1.0e-12))
        for name, grad_logits in gradients.items():
            weight, bias = self._heads[name]
            weight += learning_rate * scale * np.outer(cache["h2"], grad_logits)
            bias += learning_rate * scale * grad_logits
        self.W2 += learning_rate * scale * grad_w2
        self.b2 += learning_rate * scale * grad_b2
        self.W1 += learning_rate * scale * grad_w1
        self.b1 += learning_rate * scale * grad_b1
        return total_norm

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
        }
        for name, (weight, bias) in self._heads.items():
            payload[f"{name}_weight"] = weight
            payload[f"{name}_bias"] = bias
        np.savez(path, **payload)

    def load(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            if int(data["input_dim"]) != self.input_dim or int(data["hidden_dim"]) != self.hidden_dim:
                raise ValueError("incompatible structured Layer-1 checkpoint dimensions")
            self.W1 = data["W1"].copy()
            self.b1 = data["b1"].copy()
            self.W2 = data["W2"].copy()
            self.b2 = data["b2"].copy()
            for name in self._heads:
                self._heads[name] = (
                    data[f"{name}_weight"].copy(), data[f"{name}_bias"].copy()
                )

    def checksum(self) -> str:
        digest = hashlib.sha256()
        for value in (self.W1, self.b1, self.W2, self.b2):
            digest.update(np.ascontiguousarray(value).view(np.uint8))
        for name in sorted(self._heads):
            for value in self._heads[name]:
                digest.update(np.ascontiguousarray(value).view(np.uint8))
        return digest.hexdigest()

    def action_schema(self) -> dict[str, Any]:
        return {
            "version": self.schema_version,
            "move_gate": [0, 1],
            "moved_fas_per_action": [0, 1],
            "moved_slots_per_fa": [0, 1],
            "configured_max_moved_fas": self.config.max_moved_fas_per_epoch,
            "configured_max_moved_slots_per_fa": self.config.max_moved_active_ports_per_fa,
            "delta_choices": list(self.delta_choices),
            "duration_choices": list(self.duration_choices),
            "duration_initial_logit_prior": "-1.5 * log(duration / min_duration)",
            "sample_order_move": ["gate", "duration", "fa", "slot", "delta"],
            "sample_order_stay": ["gate", "duration"],
        }


def _valid_delta_mask(
    previous_indices: np.ndarray, fa_idx: int, slot_idx: int, config: SystemConfig
) -> np.ndarray:
    previous = repair_or_raise_invalid_ports(previous_indices, config)
    mask = np.zeros(len(config.top_move_deltas), dtype=bool)
    for offset, delta in enumerate(config.top_move_deltas):
        action = StructuredTopAction(
            1,
            np.asarray([fa_idx]),
            [np.asarray([slot_idx])],
            [np.asarray([delta])],
            config.top_duration_choices[0],
        )
        physical = structured_action_to_top_action(previous, action, config)
        mask[offset] = not np.array_equal(physical.port_indices, previous)
    if not np.any(mask):
        raise ValueError("selected FA/slot has no feasible local displacement")
    return mask


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=float)
    shifted = values - np.max(values)
    exp_value = np.exp(shifted)
    return exp_value / np.sum(exp_value)


def _masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = np.asarray(mask, dtype=bool)
    if not np.any(valid):
        raise ValueError("categorical mask has no valid action")
    values = np.where(valid, np.asarray(logits, dtype=float), -np.inf)
    probabilities = _softmax(values[valid])
    out = np.zeros(values.size)
    out[valid] = probabilities
    return out


def _log_prob(probabilities: np.ndarray, index: int) -> float:
    return float(np.log(max(float(probabilities[int(index)]), 1.0e-300)))


def _entropy(probabilities: np.ndarray) -> float:
    positive = np.asarray(probabilities, dtype=float)
    positive = positive[positive > 0.0]
    return float(-np.sum(positive * np.log(positive)))


def _categorical_gradient(
    logits: np.ndarray,
    selected: int,
    advantage: float,
    entropy_coef: float,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    valid = np.ones(np.asarray(logits).size, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    probs = _masked_softmax(logits, valid)
    one_hot = np.zeros_like(probs)
    one_hot[int(selected)] = 1.0
    gradient = float(advantage) * (one_hot - probs)
    log_probs = np.zeros_like(probs)
    log_probs[valid] = np.log(np.maximum(probs[valid], 1.0e-300))
    entropy = _entropy(probs)
    gradient += float(entropy_coef) * (-probs * (log_probs + entropy))
    gradient[~valid] = 0.0
    return gradient


def _mixture_categorical_gradient(
    logits: np.ndarray,
    selected: int,
    advantage: float,
    entropy_coef: float,
    explore: float,
) -> np.ndarray:
    probs = _softmax(logits)
    mixture = (1.0 - explore) * probs + explore * np.array([0.0, 1.0])
    one_hot = np.zeros_like(probs)
    one_hot[int(selected)] = 1.0
    score_scale = (1.0 - explore) * probs[int(selected)] / max(mixture[int(selected)], 1.0e-300)
    gradient = float(advantage) * score_scale * (one_hot - probs)
    entropy_gradient = np.zeros_like(probs)
    for j in range(probs.size):
        derivative = (1.0 - explore) * probs * ((np.arange(probs.size) == j) - probs[j])
        entropy_gradient[j] = -np.sum((np.log(np.maximum(mixture, 1.0e-300)) + 1.0) * derivative)
    return gradient + float(entropy_coef) * entropy_gradient
