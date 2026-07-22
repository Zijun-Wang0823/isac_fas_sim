from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from core.continuous_ports import (
    current_centered_residual_target,
    normalized_to_continuous_positions,
)
from core.types import ContinuousPlacementTopAction, SystemConfig
from policies.top_state_encoder import EncodedTopState


@dataclass
class ContinuousPolicyOutput:
    position_logits: np.ndarray
    stay_logits: np.ndarray
    duration_logits: np.ndarray


@dataclass
class ContinuousActionSample:
    action: ContinuousPlacementTopAction
    raw_position_latent: np.ndarray
    position_mean_logits: np.ndarray
    stay_index: int
    duration_index: int
    log_probability: float
    entropy: float

    @property
    def raw_position_logits(self) -> np.ndarray:
        """Compatibility alias for v1 callers; the value is the sampled latent."""

        return self.raw_position_latent


@dataclass(frozen=True)
class ActorUpdateDiagnostics:
    actor_loss: float
    entropy: float
    gradient_norm: float
    clipped_gradient_norm: float
    position_head_gradient_norm: float
    position_log_std_gradient_norm: float
    stay_head_gradient_norm: float
    duration_head_gradient_norm: float
    stay_duration_trunk_gradient_norm: float
    position_trunk_gradient_norm: float
    beta_position: float
    gradients_finite: bool
    maximum_absolute_gradient: float
    nonfinite_gradient_count: int
    clipped_gradient_count: int
    parameters_changed: bool
    position_trunk_gradient_norm_by_layer: dict[str, float]
    duration_head_policy_gradient_masked: bool
    forward_backward_seconds: float
    optimizer_step_seconds: float


@dataclass(frozen=True)
class CriticUpdateDiagnostics:
    critic_loss: float
    gradient_norm: float
    clipped_gradient_norm: float
    gradients_finite: bool
    maximum_absolute_gradient: float
    nonfinite_gradient_count: int
    clipped_gradient_count: int
    parameters_changed: bool
    forward_backward_seconds: float
    optimizer_step_seconds: float


class ContinuousPlacementLayer1Policy:
    """Shared per-FA continuous actor with exact on-policy probabilities."""

    schema_version = "continuous_current_centered_actor_v4_balanced_trunks"

    def __init__(
        self,
        config: SystemConfig,
        input_dim: int,
        fa_embedding_dim: int,
        *,
        hidden_dim: int = 128,
        position_std: float = 0.20,
        position_radius_wavelengths: float = 1.0,
        position_log_std_min: float = -4.0,
        position_log_std_max: float = 0.5,
        beta_position: float = 1.0,
        random_seed: int = 1,
    ) -> None:
        if config.port_position_mode != "continuous":
            raise ValueError("continuous policy requires continuous port mode")
        self.config = config
        self.input_dim = int(input_dim)
        self.fa_embedding_dim = int(fa_embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.position_initial_std = float(position_std)
        if self.position_initial_std <= 0.0 or not np.isfinite(
            self.position_initial_std
        ):
            raise ValueError("position_std must be positive and finite")
        self.position_radius_wavelengths = float(position_radius_wavelengths)
        if (
            not np.isfinite(self.position_radius_wavelengths)
            or self.position_radius_wavelengths < 0.0
        ):
            raise ValueError("position_radius_wavelengths must be nonnegative")
        self.position_log_std_min = float(position_log_std_min)
        self.position_log_std_max = float(position_log_std_max)
        if not (
            np.isfinite(self.position_log_std_min)
            and np.isfinite(self.position_log_std_max)
            and self.position_log_std_min < self.position_log_std_max
        ):
            raise ValueError("position log-std bounds are invalid")
        initial_log_std = float(np.log(self.position_initial_std))
        if not self.position_log_std_min <= initial_log_std <= self.position_log_std_max:
            raise ValueError("initial position_std lies outside the log-std bounds")
        self.beta_position = float(beta_position)
        if not np.isfinite(self.beta_position) or self.beta_position < 0.0:
            raise ValueError("beta_position must be finite and nonnegative")
        self.duration_choices = tuple(int(x) for x in config.top_duration_choices)
        rng = np.random.default_rng(int(random_seed))
        scale_hidden = 1.0 / np.sqrt(max(self.hidden_dim, 1))
        fa_input_dim = self.hidden_dim + self.fa_embedding_dim
        array_input_dim = self.input_dim + config.num_fa * self.fa_embedding_dim
        self._params: dict[str, np.ndarray] = {
            "stay_duration_weight": rng.normal(
                0.0,
                1.0 / np.sqrt(max(array_input_dim, 1)),
                (array_input_dim, self.hidden_dim),
            ),
            "stay_duration_bias": np.zeros(self.hidden_dim),
            "position_global_weight": rng.normal(
                0.0,
                1.0 / np.sqrt(max(self.input_dim, 1)),
                (self.input_dim, self.hidden_dim),
            ),
            "position_global_bias": np.zeros(self.hidden_dim),
            "position_fa_weight": rng.normal(
                0.0, 1.0 / np.sqrt(fa_input_dim), (fa_input_dim, self.hidden_dim)
            ),
            "position_fa_bias": np.zeros(self.hidden_dim),
            "position_weight": np.zeros(
                (self.hidden_dim, config.num_active_ports_per_fa), dtype=float
            ),
            "position_bias": np.zeros(config.num_active_ports_per_fa),
            "position_log_std": np.full(
                config.num_active_ports_per_fa, initial_log_std, dtype=float
            ),
            "stay_weight": rng.normal(0.0, scale_hidden, self.hidden_dim),
            "stay_bias": np.zeros(1),
            "duration_weight": rng.normal(
                0.0, scale_hidden, (self.hidden_dim, len(self.duration_choices))
            ),
            "duration_bias": -1.5
            * np.log(
                np.asarray(self.duration_choices, dtype=float)
                / float(min(self.duration_choices))
            ),
        }
        self._adam_m = {
            name: np.zeros_like(value) for name, value in self._params.items()
        }
        self._adam_v = {
            name: np.zeros_like(value) for name, value in self._params.items()
        }
        self.optimizer_step = 0

    def forward(
        self, features: np.ndarray, fa_embeddings: np.ndarray
    ) -> ContinuousPolicyOutput:
        cache = self._forward_cache(features, fa_embeddings)
        return ContinuousPolicyOutput(
            position_logits=cache["position_logits"],
            stay_logits=cache["stay_logits"],
            duration_logits=cache["duration_logits"],
        )

    __call__ = forward

    def sample_action(
        self,
        encoded: EncodedTopState,
        rng: np.random.Generator,
    ) -> ContinuousActionSample:
        cache = self._forward_cache(encoded.features, encoded.fa_embeddings)
        mean = cache["position_logits"][0]
        position_std = self.position_std_values()[None, :]
        raw = mean + position_std * rng.normal(size=mean.shape)
        stay_probability = float(_sigmoid(cache["stay_logits"])[0])
        stay_index = int(rng.random() < stay_probability)
        duration_probs = _softmax(cache["duration_logits"][0])
        duration_index = int(rng.choice(len(self.duration_choices), p=duration_probs))
        log_probability = self._sample_log_probability_from_cache(
            cache, raw, stay_index, duration_index
        )
        entropy = self._entropy_from_cache(cache, stay_index)
        if encoded.current_positions_meters is None:
            raise ValueError("continuous actor requires exact current placement")
        target = current_centered_residual_target(
            encoded.current_positions_meters,
            raw,
            self.config,
            radius_wavelengths=self.position_radius_wavelengths,
        )
        action = ContinuousPlacementTopAction(
            stay=bool(stay_index),
            target_positions_normalized=target,
            duration=self.duration_choices[duration_index],
        )
        action.validate(self.config)
        return ContinuousActionSample(
            action=action,
            raw_position_latent=raw,
            position_mean_logits=mean.copy(),
            stay_index=stay_index,
            duration_index=duration_index,
            log_probability=float(log_probability),
            entropy=float(entropy),
        )

    def evaluate_sample(
        self,
        encoded: EncodedTopState,
        sample: ContinuousActionSample,
        *,
        mask_duration_policy_gradient: bool = False,
    ) -> tuple[float, float]:
        cache = self._forward_cache(encoded.features, encoded.fa_embeddings)
        return (
            self._objective_log_probability_from_cache(
                cache,
                sample.raw_position_latent,
                sample.stay_index,
                sample.duration_index,
                1.0,
                mask_duration_policy_gradient=mask_duration_policy_gradient,
            ),
            self._entropy_from_cache(
                cache,
                sample.stay_index,
                include_duration=not mask_duration_policy_gradient,
            ),
        )

    def greedy_action(self, encoded: EncodedTopState) -> ContinuousPlacementTopAction:
        output = self.forward(encoded.features, encoded.fa_embeddings)
        if encoded.current_positions_meters is None:
            raise ValueError("continuous actor requires exact current placement")
        target = current_centered_residual_target(
            encoded.current_positions_meters,
            output.position_logits[0],
            self.config,
            radius_wavelengths=self.position_radius_wavelengths,
        )
        return ContinuousPlacementTopAction(
            stay=bool(float(_sigmoid(output.stay_logits)[0]) >= 0.5),
            target_positions_normalized=target,
            duration=self.duration_choices[
                int(np.argmax(output.duration_logits[0]))
            ],
        )

    def soft_policy_outputs(self, encoded: EncodedTopState) -> dict[str, Any]:
        cache = self._forward_cache(encoded.features, encoded.fa_embeddings)
        if encoded.current_positions_meters is None:
            raise ValueError("continuous actor requires exact current placement")
        stay_logit = float(cache["stay_logits"][0])
        stay_probability = float(_sigmoid(cache["stay_logits"])[0])
        duration_logits = cache["duration_logits"][0].copy()
        duration_probabilities = _softmax(duration_logits)
        position_residual = cache["position_logits"][0]
        target_normalized = current_centered_residual_target(
            encoded.current_positions_meters,
            position_residual,
            self.config,
            radius_wavelengths=self.position_radius_wavelengths,
        )
        target_meters = normalized_to_continuous_positions(
            target_normalized, self.config
        )
        displacement = np.abs(
            target_meters - encoded.current_positions_meters
        )
        moved = displacement > max(self.config.epsilon, 1.0e-15)
        greedy_duration_index = int(np.argmax(duration_logits))
        return {
            "stay_logit": stay_logit,
            "stay_probability": stay_probability,
            "greedy_stay_decision": bool(stay_probability >= 0.5),
            "stay_probability_margin": abs(stay_probability - 0.5),
            "strong_move_preference": bool(stay_probability <= 0.1),
            "strong_stay_preference": bool(stay_probability >= 0.9),
            "duration_logits": duration_logits,
            "duration_probabilities": duration_probabilities,
            "greedy_duration": int(
                self.duration_choices[greedy_duration_index]
            ),
            "position_residual_mean_norm": float(
                np.mean(np.linalg.norm(position_residual, axis=1))
            ),
            "position_residual_std": float(np.std(position_residual)),
            "maximum_greedy_displacement_m": float(
                np.max(displacement, initial=0.0)
            ),
            "median_greedy_displacement_m": float(np.median(displacement)),
            "moved_FA_fraction": float(np.mean(np.any(moved, axis=1))),
            "moved_element_fraction": float(np.mean(moved)),
        }

    def actor_update(
        self,
        transitions: Sequence[dict[str, Any]],
        advantages: np.ndarray,
        *,
        learning_rate: float,
        entropy_coef: float,
        grad_clip: float,
        beta_position: float | None = None,
        mask_duration_policy_gradient: bool = False,
    ) -> ActorUpdateDiagnostics:
        if not transitions:
            raise ValueError("actor update requires a nonempty on-policy rollout")
        advantage_values = np.asarray(advantages, dtype=float)
        if advantage_values.shape != (len(transitions),):
            raise ValueError("advantages must match the rollout length")
        if not np.all(np.isfinite(advantage_values)):
            raise FloatingPointError("nonfinite continuous Layer-1 advantages")
        if learning_rate <= 0.0 or grad_clip <= 0.0:
            raise ValueError("learning_rate and grad_clip must be positive")
        position_coefficient = (
            self.beta_position
            if beta_position is None
            else float(beta_position)
        )
        if not np.isfinite(position_coefficient) or position_coefficient < 0.0:
            raise ValueError("beta_position must be finite and nonnegative")

        forward_backward_started = time.perf_counter()
        gradients = {
            name: np.zeros_like(value) for name, value in self._params.items()
        }
        log_probabilities: list[float] = []
        entropies: list[float] = []
        batch_size = float(len(transitions))
        for transition, advantage in zip(transitions, advantage_values, strict=True):
            cache = self._forward_cache(
                transition["features"], transition["fa_embeddings"]
            )
            raw = np.asarray(transition["raw_position_latent"], dtype=float)
            stay_index = int(transition["stay_action"])
            duration_index = int(transition["duration_index"])
            if raw.shape != (
                self.config.num_fa,
                self.config.num_active_ports_per_fa,
            ):
                raise ValueError("sampled position latent has an invalid shape")
            log_probabilities.append(
                self._objective_log_probability_from_cache(
                    cache,
                    raw,
                    stay_index,
                    duration_index,
                    position_coefficient,
                    mask_duration_policy_gradient=mask_duration_policy_gradient,
                )
            )
            entropies.append(
                self._entropy_from_cache(
                    cache,
                    stay_index,
                    include_duration=not mask_duration_policy_gradient,
                )
            )

            stay_probability = float(_sigmoid(cache["stay_logits"])[0])
            grad_stay = float(advantage) * (stay_index - stay_probability)
            grad_stay += float(entropy_coef) * _bernoulli_entropy_gradient(
                stay_probability
            )
            grad_duration = (
                np.zeros(len(self.duration_choices), dtype=float)
                if mask_duration_policy_gradient
                else _categorical_objective_gradient(
                    cache["duration_logits"][0],
                    duration_index,
                    float(advantage),
                    float(entropy_coef),
                )
            )
            stay_duration_hidden = cache["stay_duration_hidden"][0]
            gradients["stay_weight"] += (
                stay_duration_hidden * grad_stay / batch_size
            )
            gradients["stay_bias"] += grad_stay / batch_size
            gradients["duration_weight"] += (
                np.outer(stay_duration_hidden, grad_duration) / batch_size
            )
            gradients["duration_bias"] += grad_duration / batch_size
            grad_stay_duration_hidden = (
                grad_stay * self._params["stay_weight"]
                + grad_duration @ self._params["duration_weight"].T
            )
            grad_stay_duration_pre = grad_stay_duration_hidden * (
                1.0 - stay_duration_hidden**2
            )
            gradients["stay_duration_weight"] += (
                np.outer(
                    cache["stay_duration_input"][0],
                    grad_stay_duration_pre,
                )
                / batch_size
            )
            gradients["stay_duration_bias"] += (
                grad_stay_duration_pre / batch_size
            )

            if stay_index == 0:
                mean = cache["position_logits"][0]
                position_std = self.position_std_values()[None, :]
                normalized_residual = (raw - mean) / position_std
                position_dimension = float(raw.size)
                grad_position = (
                    position_coefficient
                    * float(advantage)
                    * normalized_residual
                    / position_std
                    / position_dimension
                )
                gradients["position_log_std"] += (
                    position_coefficient
                    * float(advantage)
                    * np.sum(normalized_residual**2 - 1.0, axis=0)
                    / position_dimension
                    / batch_size
                )
                gradients["position_log_std"] += (
                    float(entropy_coef)
                    * self.config.num_fa
                    / position_dimension
                    / batch_size
                )
                fa_hidden = cache["position_fa_hidden"][0]
                gradients["position_weight"] += (
                    fa_hidden.T @ grad_position / batch_size
                )
                gradients["position_bias"] += (
                    np.sum(grad_position, axis=0) / batch_size
                )
                grad_fa_hidden = grad_position @ self._params["position_weight"].T
                grad_fa_pre = grad_fa_hidden * (1.0 - fa_hidden**2)
                gradients["position_fa_weight"] += (
                    cache["position_fa_input"][0].T @ grad_fa_pre / batch_size
                )
                gradients["position_fa_bias"] += (
                    np.sum(grad_fa_pre, axis=0) / batch_size
                )
                grad_fa_input = (
                    grad_fa_pre @ self._params["position_fa_weight"].T
                )
                grad_position_global_hidden = np.sum(
                    grad_fa_input[:, self.fa_embedding_dim :], axis=0
                )
                position_global_hidden = cache["position_global_hidden"][0]
                grad_position_global_pre = grad_position_global_hidden * (
                    1.0 - position_global_hidden**2
                )
                gradients["position_global_weight"] += (
                    np.outer(
                        cache["features"][0], grad_position_global_pre
                    )
                    / batch_size
                )
                gradients["position_global_bias"] += (
                    grad_position_global_pre / batch_size
                )

        nonfinite_count = sum(
            int(np.count_nonzero(~np.isfinite(value)))
            for value in gradients.values()
        )
        finite = nonfinite_count == 0
        if not finite:
            raise FloatingPointError("nonfinite continuous actor gradients")
        total_norm = _gradient_norm(gradients.values())
        scale = min(1.0, float(grad_clip) / max(total_norm, 1.0e-12))
        before = self.checksum()
        forward_backward_seconds = time.perf_counter() - forward_backward_started
        optimizer_started = time.perf_counter()
        self._adam_ascent(
            gradients,
            float(learning_rate),
            scale,
            frozen_parameters=(
                frozenset({"duration_weight", "duration_bias"})
                if mask_duration_policy_gradient
                else frozenset()
            ),
        )
        optimizer_step_seconds = time.perf_counter() - optimizer_started
        after = self.checksum()
        actor_loss = -float(
            np.mean(advantage_values * np.asarray(log_probabilities))
            + float(entropy_coef) * np.mean(entropies)
        )
        return ActorUpdateDiagnostics(
            actor_loss=actor_loss,
            entropy=float(np.mean(entropies)),
            gradient_norm=total_norm,
            clipped_gradient_norm=total_norm * scale,
            position_head_gradient_norm=_gradient_norm(
                (
                    gradients["position_weight"],
                    gradients["position_bias"],
                )
            ),
            position_log_std_gradient_norm=_gradient_norm(
                (gradients["position_log_std"],)
            ),
            stay_head_gradient_norm=_gradient_norm(
                (gradients["stay_weight"], gradients["stay_bias"])
            ),
            duration_head_gradient_norm=_gradient_norm(
                (gradients["duration_weight"], gradients["duration_bias"])
            ),
            stay_duration_trunk_gradient_norm=_gradient_norm(
                (
                    gradients["stay_duration_weight"],
                    gradients["stay_duration_bias"],
                )
            ),
            position_trunk_gradient_norm=_gradient_norm(
                (
                    gradients["position_global_weight"],
                    gradients["position_global_bias"],
                    gradients["position_fa_weight"],
                    gradients["position_fa_bias"],
                )
            ),
            beta_position=position_coefficient,
            gradients_finite=finite,
            maximum_absolute_gradient=max(
                float(np.max(np.abs(value), initial=0.0))
                for value in gradients.values()
            ),
            nonfinite_gradient_count=nonfinite_count,
            clipped_gradient_count=int(scale < 1.0),
            parameters_changed=before != after,
            position_trunk_gradient_norm_by_layer={
                name: _gradient_norm((gradients[name],))
                for name in (
                    "position_global_weight",
                    "position_global_bias",
                    "position_fa_weight",
                    "position_fa_bias",
                )
            },
            duration_head_policy_gradient_masked=bool(
                mask_duration_policy_gradient
            ),
            forward_backward_seconds=float(forward_backward_seconds),
            optimizer_step_seconds=float(optimizer_step_seconds),
        )

    def _forward_cache(
        self, features: np.ndarray, fa_embeddings: np.ndarray
    ) -> dict[str, np.ndarray]:
        x = np.asarray(features, dtype=float)
        fa = np.asarray(fa_embeddings, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        if fa.ndim == 2:
            fa = fa[None, :, :]
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError("continuous Layer-1 features have an invalid shape")
        if fa.shape != (x.shape[0], self.config.num_fa, self.fa_embedding_dim):
            raise ValueError("continuous per-FA embeddings have an invalid shape")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(fa)):
            raise ValueError("continuous Layer-1 inputs must be finite")
        ordered_array = fa.reshape(x.shape[0], -1)
        stay_duration_input = np.concatenate([x, ordered_array], axis=1)
        stay_duration_pre = (
            stay_duration_input @ self._params["stay_duration_weight"]
            + self._params["stay_duration_bias"]
        )
        stay_duration_hidden = np.tanh(stay_duration_pre)
        position_global_pre = (
            x @ self._params["position_global_weight"]
            + self._params["position_global_bias"]
        )
        position_global_hidden = np.tanh(position_global_pre)
        repeated_global = np.repeat(
            position_global_hidden[:, None, :], self.config.num_fa, axis=1
        )
        position_fa_input = np.concatenate([fa, repeated_global], axis=2)
        position_fa_pre = np.einsum(
            "bnf,fh->bnh",
            position_fa_input,
            self._params["position_fa_weight"],
        ) + self._params["position_fa_bias"]
        position_fa_hidden = np.tanh(position_fa_pre)
        position_logits = np.einsum(
            "bnh,hl->bnl",
            position_fa_hidden,
            self._params["position_weight"],
        ) + self._params["position_bias"]
        stay_logits = (
            stay_duration_hidden @ self._params["stay_weight"]
            + float(self._params["stay_bias"][0])
        )
        duration_logits = (
            stay_duration_hidden @ self._params["duration_weight"]
            + self._params["duration_bias"]
        )
        return {
            "features": x,
            "fa_embeddings": fa,
            "ordered_array_embedding": ordered_array,
            "stay_duration_input": stay_duration_input,
            "stay_duration_pre": stay_duration_pre,
            "stay_duration_hidden": stay_duration_hidden,
            "position_global_pre": position_global_pre,
            "position_global_hidden": position_global_hidden,
            "position_fa_input": position_fa_input,
            "position_fa_pre": position_fa_pre,
            "position_fa_hidden": position_fa_hidden,
            "position_logits": position_logits,
            "stay_logits": stay_logits,
            "duration_logits": duration_logits,
        }

    def _sample_log_probability_from_cache(
        self,
        cache: dict[str, np.ndarray],
        raw_position_latent: np.ndarray,
        stay_index: int,
        duration_index: int,
    ) -> float:
        stay_probability = float(_sigmoid(cache["stay_logits"])[0])
        duration_probabilities = _softmax(cache["duration_logits"][0])
        stay_log_probability = (
            np.log(max(stay_probability, 1.0e-300))
            if int(stay_index) == 1
            else np.log(max(1.0 - stay_probability, 1.0e-300))
        )
        log_probability = stay_log_probability + _log_prob(
            duration_probabilities, duration_index
        )
        if int(stay_index) == 0:
            raw = np.asarray(raw_position_latent, dtype=float)
            log_probability += (
                _gaussian_log_probability(
                    raw,
                    cache["position_logits"][0],
                    self.position_std_values()[None, :],
                )
                / float(raw.size)
            )
        return float(log_probability)

    def _objective_log_probability_from_cache(
        self,
        cache: dict[str, np.ndarray],
        raw_position_latent: np.ndarray,
        stay_index: int,
        duration_index: int,
        beta_position: float,
        *,
        mask_duration_policy_gradient: bool = False,
    ) -> float:
        value = self._sample_log_probability_from_cache(
            cache, raw_position_latent, stay_index, duration_index
        )
        if mask_duration_policy_gradient:
            value -= _log_prob(
                _softmax(cache["duration_logits"][0]), duration_index
            )
        if int(stay_index) == 0 and beta_position != 1.0:
            raw = np.asarray(raw_position_latent, dtype=float)
            position_mean_log_probability = _gaussian_log_probability(
                raw,
                cache["position_logits"][0],
                self.position_std_values()[None, :],
            ) / float(raw.size)
            value += (float(beta_position) - 1.0) * position_mean_log_probability
        return float(value)

    def _entropy_from_cache(
        self,
        cache: dict[str, np.ndarray],
        stay_index: int,
        *,
        include_duration: bool = True,
    ) -> float:
        stay_probability = float(_sigmoid(cache["stay_logits"])[0])
        entropy = float(
            _entropy(np.asarray([1.0 - stay_probability, stay_probability]))
        )
        if include_duration:
            entropy += float(_entropy(_softmax(cache["duration_logits"][0])))
        if int(stay_index) == 0:
            entropy += float(
                (
                    self.config.num_fa
                    * np.sum(
                    0.5
                    * np.log(
                        2.0
                        * np.pi
                        * np.e
                        * self.position_std_values() ** 2
                    )
                )
                )
                / float(
                    self.config.num_fa
                    * self.config.num_active_ports_per_fa
                )
            )
        return entropy

    def _adam_ascent(
        self,
        gradients: dict[str, np.ndarray],
        learning_rate: float,
        scale: float,
        frozen_parameters: frozenset[str] = frozenset(),
    ) -> None:
        self.optimizer_step += 1
        beta1, beta2, epsilon = 0.9, 0.999, 1.0e-8
        for name, gradient in gradients.items():
            if name in frozen_parameters:
                continue
            value = scale * np.asarray(gradient, dtype=float)
            if name.startswith("position_") and not np.any(value):
                continue
            self._adam_m[name] = beta1 * self._adam_m[name] + (1.0 - beta1) * value
            self._adam_v[name] = beta2 * self._adam_v[name] + (1.0 - beta2) * value**2
            m_hat = self._adam_m[name] / (1.0 - beta1**self.optimizer_step)
            v_hat = self._adam_v[name] / (1.0 - beta2**self.optimizer_step)
            self._params[name] += learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
        self._params["position_log_std"] = np.clip(
            self._params["position_log_std"],
            self.position_log_std_min,
            self.position_log_std_max,
        )

    def position_std_values(self) -> np.ndarray:
        return np.exp(self._params["position_log_std"]).copy()

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "schema_version": np.asarray(self.schema_version),
            "input_dim": self.input_dim,
            "fa_embedding_dim": self.fa_embedding_dim,
            "hidden_dim": self.hidden_dim,
            "position_initial_std": self.position_initial_std,
            "position_radius_wavelengths": self.position_radius_wavelengths,
            "position_radius_meters": (
                self.position_radius_wavelengths * self.config.wavelength
            ),
            "position_log_std_min": self.position_log_std_min,
            "position_log_std_max": self.position_log_std_max,
            "beta_position": self.beta_position,
            "optimizer_step": self.optimizer_step,
        }
        for name, value in self._params.items():
            payload[f"param_{name}"] = value
            payload[f"adam_m_{name}"] = self._adam_m[name]
            payload[f"adam_v_{name}"] = self._adam_v[name]
        np.savez(path, **payload)

    def load(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            schema = str(np.asarray(data["schema_version"]).item())
            if schema != self.schema_version:
                raise ValueError("incompatible continuous actor checkpoint schema")
            expected = (self.input_dim, self.fa_embedding_dim, self.hidden_dim)
            actual = (
                int(data["input_dim"]),
                int(data["fa_embedding_dim"]),
                int(data["hidden_dim"]),
            )
            if actual != expected:
                raise ValueError("incompatible continuous actor dimensions")
            training_parameters = {
                "position_initial_std": self.position_initial_std,
                "position_radius_wavelengths": self.position_radius_wavelengths,
                "position_log_std_min": self.position_log_std_min,
                "position_log_std_max": self.position_log_std_max,
                "beta_position": self.beta_position,
            }
            mismatches = {
                name: (float(data[name]), expected)
                for name, expected in training_parameters.items()
                if not np.isclose(float(data[name]), expected)
            }
            if mismatches:
                raise ValueError(
                    f"incompatible continuous actor training parameters: {mismatches}"
                )
            for name in self._params:
                self._params[name] = data[f"param_{name}"].copy()
                self._adam_m[name] = data[f"adam_m_{name}"].copy()
                self._adam_v[name] = data[f"adam_v_{name}"].copy()
            self.optimizer_step = int(data["optimizer_step"])

    def checksum(self) -> str:
        return _parameter_checksum(self._params)

    def action_schema(self) -> dict[str, Any]:
        return {
            "version": self.schema_version,
            "stay_distribution": "Bernoulli",
            "raw_position_distribution": "Normal_trainable_bounded_log_std",
            "position_initial_std": self.position_initial_std,
            "position_log_std_bounds": [
                self.position_log_std_min,
                self.position_log_std_max,
            ],
            "position_radius_wavelengths": self.position_radius_wavelengths,
            "position_logits_shape": [
                self.config.num_fa,
                self.config.num_active_ports_per_fa,
            ],
            "position_mapping": "current_plus_radius_tanh_residual_then_sort",
            "absolute_full_placement": True,
            "duration_distribution": "Categorical",
            "duration_choices": list(self.duration_choices),
            "shared_per_fa_head": True,
            "zero_initialized_residual_mean_head": True,
            "stay_masks_position_probability_and_entropy": True,
            "position_log_probability_reduction": "mean_over_all_active_elements",
            "position_entropy_reduction": "mean_over_all_active_elements",
            "beta_position": self.beta_position,
            "stay_duration_trunk": "ordered_full_array_flatten_plus_global_features",
            "position_trunk": "separate_global_plus_shared_per_fa",
            "epsilon_mixture": False,
        }


class ContinuousValueCritic:
    """Value critic using only the actor's encoded, gap-blind observation."""

    schema_version = "continuous_layer1_value_critic_v3"

    def __init__(
        self,
        input_dim: int,
        fa_embedding_dim: int,
        *,
        num_fa: int,
        hidden_dim: int = 128,
        random_seed: int = 2,
    ) -> None:
        self.input_dim = int(input_dim)
        self.fa_embedding_dim = int(fa_embedding_dim)
        self.num_fa = int(num_fa)
        if self.num_fa <= 0:
            raise ValueError("continuous critic num_fa must be positive")
        self.hidden_dim = int(hidden_dim)
        self.critic_input_dim = (
            self.input_dim + self.num_fa * self.fa_embedding_dim
        )
        rng = np.random.default_rng(int(random_seed))
        self._params = {
            "hidden_weight": rng.normal(
                0.0,
                1.0 / np.sqrt(max(self.critic_input_dim, 1)),
                (self.critic_input_dim, self.hidden_dim),
            ),
            "hidden_bias": np.zeros(self.hidden_dim),
            "value_weight": rng.normal(
                0.0, 1.0 / np.sqrt(max(self.hidden_dim, 1)), self.hidden_dim
            ),
            "value_bias": np.zeros(1),
        }
        self._adam_m = {
            name: np.zeros_like(value) for name, value in self._params.items()
        }
        self._adam_v = {
            name: np.zeros_like(value) for name, value in self._params.items()
        }
        self.optimizer_step = 0

    def value(self, encoded: EncodedTopState) -> float:
        cache = self._forward_cache(encoded.features, encoded.fa_embeddings)
        return float(cache["value"][0])

    def values(
        self, features: np.ndarray, fa_embeddings: np.ndarray
    ) -> np.ndarray:
        return self._forward_cache(features, fa_embeddings)["value"].copy()

    def critic_update(
        self,
        transitions: Sequence[dict[str, Any]],
        returns: np.ndarray,
        *,
        learning_rate: float,
        grad_clip: float,
    ) -> CriticUpdateDiagnostics:
        if not transitions:
            raise ValueError("critic update requires a nonempty on-policy rollout")
        forward_backward_started = time.perf_counter()
        targets = np.asarray(returns, dtype=float)
        if targets.shape != (len(transitions),) or not np.all(np.isfinite(targets)):
            raise ValueError("critic returns must be finite and match rollout length")
        features = np.stack(
            [np.asarray(row["features"], dtype=float) for row in transitions]
        )
        fa_embeddings = np.stack(
            [np.asarray(row["fa_embeddings"], dtype=float) for row in transitions]
        )
        cache = self._forward_cache(features, fa_embeddings)
        predictions = cache["value"]
        residual = predictions - targets
        batch_size = float(len(transitions))
        grad_value = residual / batch_size
        gradients = {
            "value_weight": cache["hidden"].T @ grad_value,
            "value_bias": np.asarray([np.sum(grad_value)]),
        }
        grad_hidden = grad_value[:, None] * self._params["value_weight"][None, :]
        grad_hidden_pre = grad_hidden * (1.0 - cache["hidden"] ** 2)
        gradients["hidden_weight"] = cache["critic_input"].T @ grad_hidden_pre
        gradients["hidden_bias"] = np.sum(grad_hidden_pre, axis=0)
        nonfinite_count = sum(
            int(np.count_nonzero(~np.isfinite(value)))
            for value in gradients.values()
        )
        finite = nonfinite_count == 0
        if not finite:
            raise FloatingPointError("nonfinite continuous critic gradients")
        total_norm = _gradient_norm(gradients.values())
        scale = min(1.0, float(grad_clip) / max(total_norm, 1.0e-12))
        before = self.checksum()
        forward_backward_seconds = time.perf_counter() - forward_backward_started
        optimizer_started = time.perf_counter()
        self._adam_descent(gradients, float(learning_rate), scale)
        optimizer_step_seconds = time.perf_counter() - optimizer_started
        after = self.checksum()
        return CriticUpdateDiagnostics(
            critic_loss=float(0.5 * np.mean(residual**2)),
            gradient_norm=total_norm,
            clipped_gradient_norm=total_norm * scale,
            gradients_finite=finite,
            maximum_absolute_gradient=max(
                float(np.max(np.abs(value), initial=0.0))
                for value in gradients.values()
            ),
            nonfinite_gradient_count=nonfinite_count,
            clipped_gradient_count=int(scale < 1.0),
            parameters_changed=before != after,
            forward_backward_seconds=float(forward_backward_seconds),
            optimizer_step_seconds=float(optimizer_step_seconds),
        )

    def _forward_cache(
        self, features: np.ndarray, fa_embeddings: np.ndarray
    ) -> dict[str, np.ndarray]:
        x = np.asarray(features, dtype=float)
        fa = np.asarray(fa_embeddings, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        if fa.ndim == 2:
            fa = fa[None, :, :]
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError("continuous critic features have an invalid shape")
        if fa.shape != (
            x.shape[0],
            self.num_fa,
            self.fa_embedding_dim,
        ):
            raise ValueError("continuous critic FA embeddings have an invalid shape")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(fa)):
            raise ValueError("continuous critic inputs must be finite")
        critic_input = np.concatenate([x, fa.reshape(x.shape[0], -1)], axis=1)
        hidden_pre = (
            critic_input @ self._params["hidden_weight"]
            + self._params["hidden_bias"]
        )
        hidden = np.tanh(hidden_pre)
        value = hidden @ self._params["value_weight"] + float(
            self._params["value_bias"][0]
        )
        return {
            "critic_input": critic_input,
            "hidden_pre": hidden_pre,
            "hidden": hidden,
            "value": value,
        }

    def _adam_descent(
        self,
        gradients: dict[str, np.ndarray],
        learning_rate: float,
        scale: float,
    ) -> None:
        self.optimizer_step += 1
        beta1, beta2, epsilon = 0.9, 0.999, 1.0e-8
        for name, gradient in gradients.items():
            value = scale * np.asarray(gradient, dtype=float)
            self._adam_m[name] = beta1 * self._adam_m[name] + (1.0 - beta1) * value
            self._adam_v[name] = beta2 * self._adam_v[name] + (1.0 - beta2) * value**2
            m_hat = self._adam_m[name] / (1.0 - beta1**self.optimizer_step)
            v_hat = self._adam_v[name] / (1.0 - beta2**self.optimizer_step)
            self._params[name] -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "schema_version": np.asarray(self.schema_version),
            "input_dim": self.input_dim,
            "fa_embedding_dim": self.fa_embedding_dim,
            "num_fa": self.num_fa,
            "hidden_dim": self.hidden_dim,
            "optimizer_step": self.optimizer_step,
        }
        for name, value in self._params.items():
            payload[f"param_{name}"] = value
            payload[f"adam_m_{name}"] = self._adam_m[name]
            payload[f"adam_v_{name}"] = self._adam_v[name]
        np.savez(path, **payload)

    def load(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            schema = str(np.asarray(data["schema_version"]).item())
            if schema != self.schema_version:
                raise ValueError("incompatible continuous critic checkpoint schema")
            expected = (
                self.input_dim,
                self.fa_embedding_dim,
                self.num_fa,
                self.hidden_dim,
            )
            actual = (
                int(data["input_dim"]),
                int(data["fa_embedding_dim"]),
                int(data["num_fa"]),
                int(data["hidden_dim"]),
            )
            if actual != expected:
                raise ValueError("incompatible continuous critic dimensions")
            for name in self._params:
                self._params[name] = data[f"param_{name}"].copy()
                self._adam_m[name] = data[f"adam_m_{name}"].copy()
                self._adam_v[name] = data[f"adam_v_{name}"].copy()
            self.optimizer_step = int(data["optimizer_step"])

    def checksum(self) -> str:
        return _parameter_checksum(self._params)

    def observation_schema(self) -> dict[str, Any]:
        return {
            "source": "PermutationAwareTopStateEncoder",
            "full_complex_csi": False,
            "fd_hbf_gap": False,
            "rf_chain_information": False,
            "ttd_information": False,
            "codeword_information": False,
            "privileged_future_information": False,
            "fa_aggregation": "none_ordered_flatten",
            "num_fa": self.num_fa,
            "exact_ordered_current_positions_per_fa": True,
            "exact_ordered_current_gaps_per_fa": True,
        }


def _sigmoid(value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    positive = arr >= 0.0
    result = np.empty_like(arr)
    result[positive] = 1.0 / (1.0 + np.exp(-arr[positive]))
    exp_value = np.exp(arr[~positive])
    result[~positive] = exp_value / (1.0 + exp_value)
    return result


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=float)
    shifted = values - np.max(values)
    exp_value = np.exp(shifted)
    return exp_value / np.sum(exp_value)


def _log_prob(probabilities: np.ndarray, index: int) -> float:
    return float(np.log(max(float(probabilities[int(index)]), 1.0e-300)))


def _entropy(probabilities: np.ndarray) -> float:
    positive = np.asarray(probabilities, dtype=float)
    positive = positive[positive > 0.0]
    return float(-np.sum(positive * np.log(positive)))


def _gaussian_log_probability(
    sample: np.ndarray, mean: np.ndarray, std: np.ndarray | float
) -> float:
    sample_array = np.asarray(sample, dtype=float)
    mean_array = np.asarray(mean, dtype=float)
    std_array = np.broadcast_to(np.asarray(std, dtype=float), sample_array.shape)
    if np.any(std_array <= 0.0) or not np.all(np.isfinite(std_array)):
        raise ValueError("Gaussian standard deviation must be positive and finite")
    residual = (sample_array - mean_array) / std_array
    return float(
        -0.5 * np.sum(residual**2)
        - np.sum(np.log(std_array * np.sqrt(2.0 * np.pi)))
    )


def _bernoulli_entropy_gradient(probability: float) -> float:
    p = float(np.clip(probability, 1.0e-300, 1.0 - 1.0e-15))
    return float(p * (1.0 - p) * np.log((1.0 - p) / p))


def _categorical_objective_gradient(
    logits: np.ndarray,
    selected: int,
    advantage: float,
    entropy_coef: float,
) -> np.ndarray:
    probabilities = _softmax(logits)
    one_hot = np.zeros_like(probabilities)
    one_hot[int(selected)] = 1.0
    gradient = float(advantage) * (one_hot - probabilities)
    entropy = _entropy(probabilities)
    gradient += float(entropy_coef) * (
        -probabilities * (np.log(np.maximum(probabilities, 1.0e-300)) + entropy)
    )
    return gradient


def _gradient_norm(values: Sequence[np.ndarray] | Any) -> float:
    return float(
        np.sqrt(sum(float(np.sum(np.asarray(value, dtype=float) ** 2)) for value in values))
    )


def _parameter_checksum(parameters: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(parameters):
        digest.update(name.encode("ascii"))
        digest.update(np.ascontiguousarray(parameters[name]).view(np.uint8))
    return digest.hexdigest()
