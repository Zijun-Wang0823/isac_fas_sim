from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import time
from typing import Any, Iterable

import numpy as np

from core.config import load_config
from core.continuous_ports import (
    continuous_positions_to_feasible_normalized,
    continuous_track_length_m,
    minimum_continuous_spacing_m,
    normalized_to_continuous_positions,
    validate_continuous_positions,
)
from core.sensing_objective import (
    LEGACY_FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION,
    NORMALIZED_SENSING_OBJECTIVE_SCHEMA_VERSION,
    resolve_sensing_objective_schema_version,
)
from core.types import ContinuousPlacementTopAction, SystemConfig
from envs.protocol_env import ProtocolEnv
from policies.continuous_top_policy import (
    ActorUpdateDiagnostics,
    ContinuousPlacementLayer1Policy,
    ContinuousValueCritic,
    CriticUpdateDiagnostics,
)
from policies.top_state_encoder import top_observation_normalization_schema
from train.stage1_common import (
    config_hash,
    hardware_signature,
    heuristic_layer2_checksum,
    make_stage1_env,
    make_stage1_scenario,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTINUOUS_CONFIG = (
    ROOT / "configs" / "nearfield_wideband_training_continuous_16rf.yaml"
)
SCENARIO9_MODE = "scenario9_dynamic_sanity"
SCENARIO9_SEED = 20202
CONTINUOUS_CHECKPOINT_SCHEMA = "continuous_layer1_actor_critic_exact_resume_v4"
OLD_ACTOR_CRITIC_CHECKPOINT_SCHEMA = "continuous_layer1_actor_critic_exact_resume_v3"
OLD_CONTINUOUS_CHECKPOINT_SCHEMA = "continuous_layer1_exact_resume_v1"
CONTINUOUS_INITIAL_PLACEMENT_MODES = (
    "full_aperture_uniform",
    "compact_left",
    "compact_center",
)
STAGE2_RUNTIME_IDENTITY_FIELDS = (
    "stage2_numerical_schema",
    "stage2_basis_name",
    "stage2_primary_basis_name",
    "stage2_fallback_basis_name",
    "stage2_numerical_contract_hash",
    "stage2_candidate_contract_hash",
    "stage2_realization_contract_hash",
    "stage2_scaling_rule_version",
    "stage2_cone_label_schema",
    "stage2_inverse_mapping_schema",
    "stage2_fallback_inverse_mapping_schema",
    "stage2_realization_mapping",
    "stage2_covariance_authority",
    "stage2_final_metric_authority",
    "stage2_reward_authority",
    "stage2_approved_exception_type",
    "stage2_approved_exception_message_contains",
    "stage2_fallback_classifier",
    "stage2_failure_allowlist_hash",
)


@dataclasses.dataclass(frozen=True)
class ActorCriticUpdateDiagnostics:
    returns: np.ndarray
    advantages: np.ndarray
    normalized_advantages: np.ndarray
    bootstrap_values: np.ndarray
    advantage_normalization_fallback: bool
    terminated_count: int
    truncated_count: int
    actor: ActorUpdateDiagnostics
    critic: CriticUpdateDiagnostics
    consumed_transitions: int
    gae_seconds: float


@dataclasses.dataclass(frozen=True)
class ContinuousCheckpointPaths:
    actor: Path
    critic: Path
    metadata: Path
    state: Path


class OnPolicyRolloutBuffer:
    """Finite rollout consumed exactly once by an on-policy update."""

    schema_version = "continuous_on_policy_rollout_v4_duration_gae"
    required_fields = frozenset(
        {
            "features",
            "fa_embeddings",
            "raw_position_latent",
            "current_feasible_positions_normalized",
            "executed_target_normalized",
            "stay_action",
            "duration_action",
            "duration_index",
            "action_log_probability",
            "policy_entropy",
            "reward",
            "value_estimate",
            "next_value_estimate",
            "terminated",
            "truncated",
            "selected_duration",
            "episode_index",
            "global_step",
        }
    )

    def __init__(self, transitions: Iterable[dict[str, Any]] | None = None) -> None:
        self._transitions: list[dict[str, Any]] = []
        self.total_consumed = 0
        if transitions is not None:
            for transition in transitions:
                self.append(transition)

    def __len__(self) -> int:
        return len(self._transitions)

    @property
    def transitions(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._transitions)

    def append(self, transition: dict[str, Any]) -> None:
        missing = sorted(self.required_fields.difference(transition))
        if missing:
            raise ValueError(f"rollout transition is missing fields: {missing}")
        duration = int(transition["selected_duration"])
        if duration <= 0:
            raise ValueError("selected_duration must be positive")
        scalar_fields = (
            "action_log_probability",
            "policy_entropy",
            "reward",
            "value_estimate",
            "next_value_estimate",
        )
        if any(not np.isfinite(float(transition[name])) for name in scalar_fields):
            raise ValueError("rollout transition scalars must be finite")
        if bool(transition["terminated"]) and bool(transition["truncated"]):
            raise ValueError("a transition cannot be both terminated and truncated")
        self._transitions.append(copy.deepcopy(transition))

    def duration_aware_gae(
        self,
        gamma_fast: float,
        lambda_gae: float,
        *,
        normalization_epsilon: float = 1.0e-8,
        normalization_std_tolerance: float = 1.0e-8,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        if not self._transitions:
            raise ValueError("cannot compute GAE from an empty rollout")
        gamma = float(gamma_fast)
        gae_lambda = float(lambda_gae)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma_fast must be in [0, 1]")
        if not 0.0 <= gae_lambda <= 1.0:
            raise ValueError("lambda_gae must be in [0, 1]")
        epsilon = float(normalization_epsilon)
        std_tolerance = float(normalization_std_tolerance)
        if epsilon <= 0.0 or std_tolerance < 0.0:
            raise ValueError("advantage normalization tolerances are invalid")

        size = len(self._transitions)
        values = np.asarray(
            [float(row["value_estimate"]) for row in self._transitions],
            dtype=float,
        )
        raw_advantages = np.empty(size, dtype=float)
        bootstrap_values = np.empty(size, dtype=float)
        for index in range(size - 1, -1, -1):
            transition = self._transitions[index]
            terminated = bool(transition["terminated"])
            truncated = bool(transition["truncated"])
            discount = gamma ** int(transition["selected_duration"])
            bootstrap = (
                0.0
                if terminated
                else float(transition["next_value_estimate"])
            )
            bootstrap_values[index] = bootstrap
            delta = (
                float(transition["reward"])
                + discount * bootstrap
                - values[index]
            )
            has_contiguous_next = (
                not terminated
                and not truncated
                and index + 1 < size
                and int(self._transitions[index + 1]["episode_index"])
                == int(transition["episode_index"])
                and int(self._transitions[index + 1]["global_step"])
                == int(transition["global_step"]) + 1
            )
            next_advantage = (
                float(raw_advantages[index + 1]) if has_contiguous_next else 0.0
            )
            raw_advantages[index] = (
                delta + discount * gae_lambda * next_advantage
            )
        returns = raw_advantages + values
        mean = float(np.mean(raw_advantages))
        std = float(np.std(raw_advantages))
        fallback = size < 2 or std <= std_tolerance
        normalized = (
            np.zeros_like(raw_advantages)
            if fallback
            else (raw_advantages - mean) / (std + epsilon)
        )
        arrays = (returns, raw_advantages, normalized, bootstrap_values)
        if any(not np.all(np.isfinite(value)) for value in arrays):
            raise FloatingPointError("nonfinite duration-aware GAE values")
        return returns, raw_advantages, normalized, bootstrap_values, fallback

    def smdp_returns_and_advantages(
        self, gamma_fast: float
    ) -> tuple[np.ndarray, np.ndarray]:
        returns, advantages, _, _, _ = self.duration_aware_gae(
            gamma_fast, 1.0
        )
        return returns, advantages

    def consume(self) -> list[dict[str, Any]]:
        if not self._transitions:
            raise ValueError("cannot consume an empty rollout")
        transitions = self._transitions
        self._transitions = []
        self.total_consumed += len(transitions)
        return transitions

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "transitions": copy.deepcopy(self._transitions),
            "total_consumed": int(self.total_consumed),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != self.schema_version:
            raise ValueError("incompatible continuous rollout-buffer schema")
        restored = OnPolicyRolloutBuffer(state.get("transitions", []))
        self._transitions = list(restored._transitions)
        self.total_consumed = int(state.get("total_consumed", 0))


def update_actor_critic(
    policy: ContinuousPlacementLayer1Policy,
    critic: ContinuousValueCritic,
    rollout_buffer: OnPolicyRolloutBuffer,
    *,
    gamma_fast: float,
    actor_learning_rate: float,
    critic_learning_rate: float,
    entropy_coef: float,
    grad_clip: float,
    lambda_gae: float = 0.95,
    beta_position: float = 1.0,
    mask_duration_policy_gradient: bool = False,
) -> ActorCriticUpdateDiagnostics:
    gae_started = time.perf_counter()
    (
        returns,
        advantages,
        normalized_advantages,
        bootstrap_values,
        normalization_fallback,
    ) = rollout_buffer.duration_aware_gae(gamma_fast, lambda_gae)
    gae_seconds = time.perf_counter() - gae_started
    transitions = rollout_buffer.transitions
    actor = policy.actor_update(
        transitions,
        normalized_advantages,
        learning_rate=actor_learning_rate,
        entropy_coef=entropy_coef,
        grad_clip=grad_clip,
        beta_position=beta_position,
        mask_duration_policy_gradient=mask_duration_policy_gradient,
    )
    critic_update = critic.critic_update(
        transitions,
        returns,
        learning_rate=critic_learning_rate,
        grad_clip=grad_clip,
    )
    consumed = len(rollout_buffer.consume())
    return ActorCriticUpdateDiagnostics(
        returns=returns,
        advantages=advantages,
        normalized_advantages=normalized_advantages,
        bootstrap_values=bootstrap_values,
        advantage_normalization_fallback=normalization_fallback,
        terminated_count=sum(bool(row["terminated"]) for row in transitions),
        truncated_count=sum(bool(row["truncated"]) for row in transitions),
        actor=actor,
        critic=critic_update,
        consumed_transitions=consumed,
        gae_seconds=float(gae_seconds),
    )


def load_continuous_stage1_config(
    path: Path | str = DEFAULT_CONTINUOUS_CONFIG,
    *,
    seed: int = SCENARIO9_SEED,
) -> SystemConfig:
    raw = dataclasses.asdict(load_config(path))
    raw["random_seed"] = int(seed)
    config = SystemConfig.from_dict(raw)
    assert_continuous_stage1_config(config)
    return config


def assert_continuous_stage1_config(config: SystemConfig) -> None:
    exact = {
        "port_position_mode": "continuous",
        "carrier_frequency": 28.0e9,
        "total_bandwidth": 1.6e9,
        "rb_bandwidth": 100.0e6,
        "num_rb": 16,
        "num_users": 6,
        "num_objects": 4,
        "num_fa": 128,
        "num_candidate_ports": 0,
        "num_active_ports_per_fa": 4,
        "num_active_ports": 512,
        "num_rf_chains": 16,
        "fa_length_lambda": 24.0,
        "fa_spacing_wavelengths": 0.5,
        "minimum_port_spacing_wavelengths": 0.5,
        "g_max": 1,
        "u_max": 1,
        "hbf_architecture": "grouped_ttd",
        "hbf_fas_per_cluster": 8,
        "hbf_rf_chains_per_cluster": 1,
        "hbf_num_rf_chains": 16,
        "hbf_elements_per_ttd": 2,
        "hbf_ttd_enabled": True,
        "hbf_group_to_rf_assignment": "dynamic_objective_minimizing",
        "hbf_phase_shifter_per_element": True,
        "fd_backend": "large_array_reduced_sdp",
        "reduced_fd_max_dimension": 16,
        "reduced_fd_solver": "CLARABEL",
        "reduced_fd_allow_power_lp_fallback": False,
        "scientific_gamma_min": 0.1,
    }
    failures = {
        name: (getattr(config, name), expected)
        for name, expected in exact.items()
        if getattr(config, name) != expected
    }
    vector_checks = {
        "scientific_rate_min": np.all(config.scientific_rate_min == 10_000_000.0),
        "traffic_arrival_lambda": np.all(config.traffic_arrival_lambda == 600.0),
        "movement_speed": np.all(config.movement_speed == 10.0),
        "movement_power": np.all(config.movement_power == 0.001),
    }
    failures.update(
        {name: (False, True) for name, passed in vector_checks.items() if not passed}
    )
    if config.packet_size_bits != 12_000.0:
        failures["packet_size_bits"] = (config.packet_size_bits, 12_000.0)
    if config.queue_max_bits != 10_000_000.0:
        failures["queue_max_bits"] = (config.queue_max_bits, 10_000_000.0)
    if tuple(config.top_duration_choices) != (2, 4, 8, 16, 32, 64, 128):
        failures["top_duration_choices"] = (
            config.top_duration_choices,
            (2, 4, 8, 16, 32, 64, 128),
        )
    if tuple(config.top_move_deltas):
        failures["top_move_deltas"] = (config.top_move_deltas, ())
    if config.num_active_ports != config.num_fa * config.num_active_ports_per_fa:
        failures["active_port_product"] = (config.num_active_ports, 512)
    if config.num_fa % config.hbf_fas_per_cluster != 0:
        failures["cluster_divisibility"] = (config.num_fa, config.hbf_fas_per_cluster)
    derived_rf = (
        config.num_fa // config.hbf_fas_per_cluster
    ) * config.hbf_rf_chains_per_cluster
    if derived_rf != config.num_rf_chains:
        failures["derived_rf_chains"] = (derived_rf, config.num_rf_chains)
    if config.num_active_ports % config.hbf_elements_per_ttd != 0:
        failures["ttd_divisibility"] = (
            config.num_active_ports,
            config.hbf_elements_per_ttd,
        )
    if not np.isclose(
        config.total_bandwidth,
        config.num_rb * config.rb_bandwidth,
        rtol=0.0,
        atol=1.0e-6,
    ):
        failures["bandwidth_product"] = (
            config.total_bandwidth,
            config.num_rb * config.rb_bandwidth,
        )
    required_track = (
        config.num_active_ports_per_fa - 1
    ) * config.minimum_port_spacing_wavelengths
    if config.fa_length_lambda < required_track:
        failures["continuous_track_spacing"] = (
            config.fa_length_lambda,
            required_track,
        )
    if failures:
        raise ValueError(f"continuous Stage-1 config mismatch: {failures}")


def normalize_trajectory_offsets(values: Iterable[int]) -> tuple[int, ...]:
    offsets = tuple(int(value) for value in values)
    if not offsets:
        raise ValueError("trajectory offset list must not be empty")
    if any(value < 0 for value in offsets):
        raise ValueError("trajectory offsets must be nonnegative")
    if len(set(offsets)) != len(offsets):
        raise ValueError("trajectory offsets must be unique")
    return offsets


def validate_disjoint_offsets(
    train_offsets: Iterable[int], validation_offsets: Iterable[int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    train = normalize_trajectory_offsets(train_offsets)
    validation = normalize_trajectory_offsets(validation_offsets)
    overlap = sorted(set(train).intersection(validation))
    if overlap:
        raise ValueError(f"train and validation trajectory offsets overlap: {overlap}")
    return train, validation


def trajectory_offsets_hash(offsets: Iterable[int]) -> str:
    payload = json.dumps(list(normalize_trajectory_offsets(offsets)), separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def continuous_initial_placement(
    mode: str, config: SystemConfig
) -> np.ndarray:
    placement_mode = str(mode)
    if placement_mode not in CONTINUOUS_INITIAL_PLACEMENT_MODES:
        raise ValueError(f"unknown continuous initial-placement mode: {placement_mode}")
    active = config.num_active_ports_per_fa
    if placement_mode == "full_aperture_uniform":
        normalized_row = np.linspace(0.0, 1.0, active, dtype=float)
    elif placement_mode == "compact_left":
        normalized_row = np.zeros(active, dtype=float)
    else:
        normalized_row = np.full(active, 0.5, dtype=float)
    normalized = np.tile(normalized_row, (config.num_fa, 1))
    return normalized_to_continuous_positions(normalized, config)


def apply_continuous_initial_placement(
    env: ProtocolEnv, mode: str
) -> np.ndarray:
    positions = continuous_initial_placement(mode, env.config)
    env.current_positions_meters = positions.copy()
    return positions


def build_state_combinations(
    offsets: Iterable[int], placement_modes: Iterable[str]
) -> tuple[dict[str, Any], ...]:
    normalized_offsets = normalize_trajectory_offsets(offsets)
    modes = tuple(str(mode) for mode in placement_modes)
    if not modes:
        raise ValueError("initial-placement mode list must not be empty")
    unknown = sorted(set(modes).difference(CONTINUOUS_INITIAL_PLACEMENT_MODES))
    if unknown:
        raise ValueError(f"unknown continuous initial-placement modes: {unknown}")
    if len(set(modes)) != len(modes):
        raise ValueError("initial-placement modes must be unique")
    return tuple(
        {
            "scenario_seed": SCENARIO9_SEED,
            "trajectory_offset_slow_steps": int(offset),
            "initial_placement_mode": mode,
        }
        for mode in modes
        for offset in normalized_offsets
    )


def state_combinations_hash(combinations: Iterable[dict[str, Any]]) -> str:
    normalized = [
        {
            "scenario_seed": int(row["scenario_seed"]),
            "trajectory_offset_slow_steps": int(
                row["trajectory_offset_slow_steps"]
            ),
            "initial_placement_mode": str(row["initial_placement_mode"]),
        }
        for row in combinations
    ]
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def make_scenario9_offset_env(
    config: SystemConfig,
    trajectory_offset_slow_steps: int,
    *,
    hbf_mode: str,
    trajectory_warmup_duration: int = 2,
    initial_placement_mode: str = "full_aperture_uniform",
    stale_warmup_steps: int = 0,
) -> ProtocolEnv:
    offset = int(trajectory_offset_slow_steps)
    duration = int(trajectory_warmup_duration)
    if offset < 0:
        raise ValueError("trajectory offset must be nonnegative")
    stale_steps = int(stale_warmup_steps)
    if stale_steps < 0:
        raise ValueError("stale warm-up steps must be nonnegative")
    if duration not in config.top_duration_choices:
        raise ValueError("trajectory warm-up duration must be a valid top duration")
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    env = make_stage1_env(config, scenario, hbf_mode=hbf_mode)
    apply_continuous_initial_placement(env, initial_placement_mode)
    elapsed_before_warmup = float(env.mobility_elapsed_time)
    stay = ContinuousPlacementTopAction(
        stay=True,
        target_positions_normalized=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=float
        ),
        duration=duration,
    )
    for _ in range(offset + stale_steps):
        env.step_top(stay)
    env.continuous_initialization_metadata = {
        "mode": "inherited_stale" if stale_steps > 0 else str(initial_placement_mode),
        "source_placement_mode": str(initial_placement_mode),
        "inherited_stale_warmup_steps": stale_steps,
        "trajectory_offset_warmup_steps": offset,
        "warmup_duration_fast_intervals": duration,
        "warmup_elapsed_time_seconds": float(
            env.mobility_elapsed_time - elapsed_before_warmup
        ),
        "scenario_seed": SCENARIO9_SEED,
    }
    return env


def save_continuous_checkpoint(
    directory: Path,
    policy: ContinuousPlacementLayer1Policy,
    critic: ContinuousValueCritic,
    config: SystemConfig,
    config_path: Path,
    policy_rng: np.random.Generator,
    env: ProtocolEnv,
    rollout_buffer: OnPolicyRolloutBuffer,
    *,
    completed_global_step: int,
    next_global_step: int,
    current_episode_index: int,
    next_episode_index: int,
    current_slow_step_index: int,
    next_slow_step_index: int,
    episode_complete: bool,
    run_complete: bool,
    scenario_seed: int = SCENARIO9_SEED,
    scenario_mode: str = SCENARIO9_MODE,
    trajectory_offset: int = 0,
    trajectory_warmup_duration: int = 2,
    initial_placement_mode: str = "full_aperture_uniform",
    stale_warmup_steps: int = 0,
    train_offsets: Iterable[int] = (0,),
    validation_offsets: Iterable[int] = (1,),
    train_state_combinations: Iterable[dict[str, Any]] | None = None,
    validation_state_combinations: Iterable[dict[str, Any]] | None = None,
    trainer_state: dict[str, Any] | None = None,
    checkpoint_provenance: dict[str, Any] | None = None,
) -> ContinuousCheckpointPaths:
    if scenario_mode != SCENARIO9_MODE or int(scenario_seed) != SCENARIO9_SEED:
        raise ValueError("continuous checkpoint requires fixed Scenario-9 seed 20202")
    train, validation = validate_disjoint_offsets(train_offsets, validation_offsets)
    train_combinations = tuple(
        build_state_combinations(train, (initial_placement_mode,))
        if train_state_combinations is None
        else copy.deepcopy(tuple(train_state_combinations))
    )
    validation_combinations = tuple(
        build_state_combinations(validation, (initial_placement_mode,))
        if validation_state_combinations is None
        else copy.deepcopy(tuple(validation_state_combinations))
    )
    if str(initial_placement_mode) not in CONTINUOUS_INITIAL_PLACEMENT_MODES:
        raise ValueError("checkpoint has an invalid initial-placement mode")
    if int(next_global_step) != int(completed_global_step) + 1:
        raise ValueError("next_global_step must follow completed_global_step")
    hbf_runtime_metadata = env._hbf_runtime_metadata()
    directory.mkdir(parents=True, exist_ok=True)
    stem = (
        f"continuous_layer1_g{int(next_global_step):08d}"
        f"_e{int(next_episode_index):04d}_s{int(next_slow_step_index):05d}"
    )
    actor_path = directory / f"{stem}.actor.npz"
    critic_path = directory / f"{stem}.critic.npz"
    metadata_path = directory / f"{stem}.json"
    state_path = directory / f"{stem}.state.pkl"
    output_paths = (actor_path, critic_path, metadata_path, state_path)
    existing = [str(path) for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite checkpoint files: {existing}")

    _atomic_save_model(actor_path, policy.save)
    _atomic_save_model(critic_path, critic.save)
    state = {
        "schema_version": CONTINUOUS_CHECKPOINT_SCHEMA,
        "policy_rng_state": copy.deepcopy(policy_rng.bit_generator.state),
        "numpy_rng_state": copy.deepcopy(np.random.get_state()),
        "python_rng_state": copy.deepcopy(random.getstate()),
        "environment_snapshot": env.get_full_snapshot(),
        "rollout_buffer": rollout_buffer.state_dict(),
        "completed_global_step": int(completed_global_step),
        "next_global_step": int(next_global_step),
        "current_episode_index": int(current_episode_index),
        "next_episode_index": int(next_episode_index),
        "current_slow_step_index": int(current_slow_step_index),
        "next_slow_step_index": int(next_slow_step_index),
        "episode_complete": bool(episode_complete),
        "run_complete": bool(run_complete),
        "selected_duration_state": int(env.last_duration),
        "config_hash": config_hash(config),
        "hbf_runtime_metadata": copy.deepcopy(hbf_runtime_metadata),
        "effective_hbf_algorithm_hash": str(
            hbf_runtime_metadata["effective_hbf_algorithm_hash"]
        ),
        "hbf_algorithm_hash_schema": str(
            hbf_runtime_metadata["hbf_algorithm_hash_schema"]
        ),
        "realized_gap_schema_version": str(
            hbf_runtime_metadata["realized_gap_schema_version"]
        ),
        **{
            key: str(hbf_runtime_metadata[key])
            for key in STAGE2_RUNTIME_IDENTITY_FIELDS
            if key in hbf_runtime_metadata
        },
        "sensing_objective_mode": str(config.sensing_objective_mode),
        "sensing_objective_schema_version": (
            resolve_sensing_objective_schema_version(config)
        ),
        "reward_contract": _continuous_reward_contract(config),
        "normalization_state": _continuous_normalization_state(config),
        "scenario_mode": scenario_mode,
        "scenario_seed": int(scenario_seed),
        "trajectory_offset": int(trajectory_offset),
        "trajectory_warmup_duration": int(trajectory_warmup_duration),
        "initial_placement_mode": str(initial_placement_mode),
        "stale_warmup_steps": int(stale_warmup_steps),
        "continuous_initialization_metadata": copy.deepcopy(
            getattr(env, "continuous_initialization_metadata", {})
        ),
        "train_offsets": list(train),
        "validation_offsets": list(validation),
        "train_offsets_hash": trajectory_offsets_hash(train),
        "validation_offsets_hash": trajectory_offsets_hash(validation),
        "train_state_combinations": list(train_combinations),
        "validation_state_combinations": list(validation_combinations),
        "train_state_combinations_hash": state_combinations_hash(
            train_combinations
        ),
        "validation_state_combinations_hash": state_combinations_hash(
            validation_combinations
        ),
        "trainer_state": copy.deepcopy(trainer_state or {}),
        "checkpoint_provenance": copy.deepcopy(checkpoint_provenance or {}),
    }
    _atomic_write_pickle(state_path, state)
    metadata = {
        "schema_version": CONTINUOUS_CHECKPOINT_SCHEMA,
        "config_path": str(config_path.resolve()),
        "config_hash": config_hash(config),
        "hbf_runtime_metadata": _jsonable(hbf_runtime_metadata),
        "effective_hbf_algorithm_hash": str(
            hbf_runtime_metadata["effective_hbf_algorithm_hash"]
        ),
        "hbf_algorithm_hash_schema": str(
            hbf_runtime_metadata["hbf_algorithm_hash_schema"]
        ),
        "realized_gap_schema_version": str(
            hbf_runtime_metadata["realized_gap_schema_version"]
        ),
        **{
            key: str(hbf_runtime_metadata[key])
            for key in STAGE2_RUNTIME_IDENTITY_FIELDS
            if key in hbf_runtime_metadata
        },
        "sensing_objective_mode": str(config.sensing_objective_mode),
        "sensing_objective_schema_version": (
            resolve_sensing_objective_schema_version(config)
        ),
        "reward_contract": _continuous_reward_contract(config),
        "normalization_state": _continuous_normalization_state(config),
        "port_position_mode": config.port_position_mode,
        "hardware_signature": hardware_signature(config),
        "continuous_action_schema": policy.action_schema(),
        "critic_observation_schema": critic.observation_schema(),
        "actor_file": actor_path.name,
        "actor_sha256": _file_sha256(actor_path),
        "actor_checksum": policy.checksum(),
        "position_std_values": policy.position_std_values().tolist(),
        "critic_file": critic_path.name,
        "critic_sha256": _file_sha256(critic_path),
        "critic_checksum": critic.checksum(),
        "actor_optimizer": {"type": "adam", "step": policy.optimizer_step},
        "critic_optimizer": {"type": "adam", "step": critic.optimizer_step},
        "policy_rng_state": _jsonable(policy_rng.bit_generator.state),
        "environment_state_file": state_path.name,
        "environment_state_sha256": _file_sha256(state_path),
        "scenario_mode": scenario_mode,
        "scenario_seed": int(scenario_seed),
        "trajectory_offset": int(trajectory_offset),
        "trajectory_warmup_duration": int(trajectory_warmup_duration),
        "initial_placement_mode": str(initial_placement_mode),
        "stale_warmup_steps": int(stale_warmup_steps),
        "continuous_initialization_metadata": _jsonable(
            getattr(env, "continuous_initialization_metadata", {})
        ),
        "train_offsets": list(train),
        "validation_offsets": list(validation),
        "train_offsets_hash": trajectory_offsets_hash(train),
        "validation_offsets_hash": trajectory_offsets_hash(validation),
        "train_state_combinations": list(train_combinations),
        "validation_state_combinations": list(validation_combinations),
        "train_state_combinations_hash": state_combinations_hash(
            train_combinations
        ),
        "validation_state_combinations_hash": state_combinations_hash(
            validation_combinations
        ),
        "completed_global_step": int(completed_global_step),
        "next_global_step": int(next_global_step),
        "current_episode_index": int(current_episode_index),
        "next_episode_index": int(next_episode_index),
        "current_slow_step_index": int(current_slow_step_index),
        "next_slow_step_index": int(next_slow_step_index),
        "episode_complete": bool(episode_complete),
        "run_complete": bool(run_complete),
        "rollout_size": len(rollout_buffer),
        "rollout_total_consumed": rollout_buffer.total_consumed,
        "heuristic_layer2_identity_hash": heuristic_layer2_checksum(
            env.scheduler, config
        ),
        "layer2_scheduler_class": type(env.scheduler).__name__,
        "scheduler_config_hash": getattr(
            env.scheduler, "scheduler_config_hash", None
        ),
        "qos_config_hash": env.qos_config.checksum(),
        "qos_config": env.qos_config.to_dict(),
        "checkpoint_provenance": _jsonable(checkpoint_provenance or {}),
    }
    _atomic_write_text(metadata_path, json.dumps(metadata, indent=2, sort_keys=True))
    return ContinuousCheckpointPaths(actor_path, critic_path, metadata_path, state_path)


def load_continuous_checkpoint(
    actor_path: Path,
    critic_path: Path,
    metadata_path: Path,
    policy: ContinuousPlacementLayer1Policy,
    critic: ContinuousValueCritic,
    config: SystemConfig,
    policy_rng: np.random.Generator,
    env: ProtocolEnv,
    rollout_buffer: OnPolicyRolloutBuffer,
    *,
    state_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    schema = metadata.get("schema_version")
    if schema != CONTINUOUS_CHECKPOINT_SCHEMA:
        if schema == OLD_ACTOR_CRITIC_CHECKPOINT_SCHEMA:
            raise ValueError(
                "continuous actor-critic v3 is incompatible with the v4 "
                "duration-GAE balanced-trunk policy"
            )
        if schema == OLD_CONTINUOUS_CHECKPOINT_SCHEMA:
            raise ValueError(
                "continuous_layer1_exact_resume_v1 is incompatible with the v2 "
                "actor-critic trainer"
            )
        raise ValueError(
            "checkpoint is not continuous actor-critic v4; discrete checkpoints "
            "cannot be reinterpreted"
        )
    hbf_runtime_metadata = env._hbf_runtime_metadata()
    expected = {
        "config_hash": config_hash(config),
        "port_position_mode": "continuous",
        "hardware_signature": hardware_signature(config),
        "continuous_action_schema": policy.action_schema(),
        "critic_observation_schema": critic.observation_schema(),
        "scenario_mode": SCENARIO9_MODE,
        "scenario_seed": SCENARIO9_SEED,
        "heuristic_layer2_identity_hash": heuristic_layer2_checksum(
            env.scheduler, config
        ),
        "layer2_scheduler_class": type(env.scheduler).__name__,
        "scheduler_config_hash": getattr(
            env.scheduler, "scheduler_config_hash", None
        ),
        "qos_config_hash": env.qos_config.checksum(),
        "qos_config": env.qos_config.to_dict(),
        "effective_hbf_algorithm_hash": str(
            hbf_runtime_metadata["effective_hbf_algorithm_hash"]
        ),
        "hbf_algorithm_hash_schema": str(
            hbf_runtime_metadata["hbf_algorithm_hash_schema"]
        ),
        "realized_gap_schema_version": str(
            hbf_runtime_metadata["realized_gap_schema_version"]
        ),
        "sensing_objective_mode": str(config.sensing_objective_mode),
        "sensing_objective_schema_version": (
            resolve_sensing_objective_schema_version(config)
        ),
        "reward_contract": _continuous_reward_contract(config),
        "normalization_state": _continuous_normalization_state(config),
    }
    if hbf_runtime_metadata.get(
        "stage2_numerical_schema", "mode_specific_v8"
    ) != "mode_specific_v8":
        expected.update(
            {
                key: str(hbf_runtime_metadata[key])
                for key in STAGE2_RUNTIME_IDENTITY_FIELDS
                if key in hbf_runtime_metadata
            }
        )
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(f"incompatible continuous checkpoint: {mismatches}")
    train, validation = validate_disjoint_offsets(
        metadata["train_offsets"], metadata["validation_offsets"]
    )
    if metadata["train_offsets_hash"] != trajectory_offsets_hash(train):
        raise ValueError("continuous checkpoint train-offset hash mismatch")
    if metadata["validation_offsets_hash"] != trajectory_offsets_hash(validation):
        raise ValueError("continuous checkpoint validation-offset hash mismatch")
    train_combinations = metadata.get("train_state_combinations", [])
    validation_combinations = metadata.get("validation_state_combinations", [])
    if metadata.get("train_state_combinations_hash") != state_combinations_hash(
        train_combinations
    ):
        raise ValueError("continuous checkpoint train-state hash mismatch")
    if metadata.get(
        "validation_state_combinations_hash"
    ) != state_combinations_hash(validation_combinations):
        raise ValueError("continuous checkpoint validation-state hash mismatch")
    resolved_state_path = (
        metadata_path.parent / metadata["environment_state_file"]
        if state_path is None
        else Path(state_path)
    )
    file_checks = {
        "actor": (_file_sha256(actor_path), metadata["actor_sha256"]),
        "critic": (_file_sha256(critic_path), metadata["critic_sha256"]),
        "state": (
            _file_sha256(resolved_state_path),
            metadata["environment_state_sha256"],
        ),
    }
    bad_files = {
        name: values for name, values in file_checks.items() if values[0] != values[1]
    }
    if bad_files:
        raise ValueError(f"continuous checkpoint file checksum mismatch: {bad_files}")
    try:
        policy.load(actor_path)
        critic.load(critic_path)
    except (KeyError, ValueError) as exc:
        raise ValueError("checkpoint has incompatible continuous actor/critic state") from exc
    if policy.checksum() != metadata["actor_checksum"]:
        raise ValueError("continuous checkpoint actor checksum mismatch")
    if not np.array_equal(
        policy.position_std_values(),
        np.asarray(metadata["position_std_values"], dtype=float),
    ):
        raise ValueError("continuous checkpoint position log-std mismatch")
    if critic.checksum() != metadata["critic_checksum"]:
        raise ValueError("continuous checkpoint critic checksum mismatch")
    if metadata.get("actor_optimizer") != {
        "type": "adam",
        "step": policy.optimizer_step,
    }:
        raise ValueError("continuous checkpoint actor optimizer mismatch")
    if metadata.get("critic_optimizer") != {
        "type": "adam",
        "step": critic.optimizer_step,
    }:
        raise ValueError("continuous checkpoint critic optimizer mismatch")
    with resolved_state_path.open("rb") as handle:
        state = pickle.load(handle)
    if state.get("schema_version") != CONTINUOUS_CHECKPOINT_SCHEMA:
        raise ValueError("continuous checkpoint sidecar schema mismatch")
    if state.get("config_hash") != config_hash(config):
        raise ValueError("continuous checkpoint sidecar config mismatch")
    state_contract = {
        "effective_hbf_algorithm_hash": state.get(
            "effective_hbf_algorithm_hash"
        ),
        "hbf_algorithm_hash_schema": state.get("hbf_algorithm_hash_schema"),
        "realized_gap_schema_version": state.get("realized_gap_schema_version"),
        "sensing_objective_mode": state.get("sensing_objective_mode"),
        "sensing_objective_schema_version": state.get(
            "sensing_objective_schema_version"
        ),
        "reward_contract": state.get("reward_contract"),
        "normalization_state": state.get("normalization_state"),
    }
    expected_state_contract = {
        key: expected[key] for key in state_contract
    }
    if state_contract != expected_state_contract:
        raise ValueError(
            "continuous checkpoint sidecar reward/M4 provenance mismatch"
        )
    if state.get("checkpoint_provenance", {}) != metadata.get(
        "checkpoint_provenance", {}
    ):
        raise ValueError("continuous checkpoint provenance sidecar mismatch")
    position_fields = (
        "completed_global_step",
        "next_global_step",
        "current_episode_index",
        "next_episode_index",
        "current_slow_step_index",
        "next_slow_step_index",
        "episode_complete",
        "run_complete",
        "trajectory_offset",
        "trajectory_warmup_duration",
        "initial_placement_mode",
        "stale_warmup_steps",
        "continuous_initialization_metadata",
        "train_state_combinations_hash",
        "validation_state_combinations_hash",
    )
    position_mismatch = {
        field: (metadata.get(field), state.get(field))
        for field in position_fields
        if metadata.get(field) != state.get(field)
    }
    if position_mismatch:
        raise ValueError(
            f"continuous checkpoint next-position mismatch: {position_mismatch}"
        )
    policy_rng.bit_generator.state = copy.deepcopy(state["policy_rng_state"])
    np.random.set_state(copy.deepcopy(state["numpy_rng_state"]))
    random.setstate(copy.deepcopy(state["python_rng_state"]))
    env.restore_full_snapshot(state["environment_snapshot"])
    rollout_buffer.load_state_dict(state["rollout_buffer"])
    return metadata, state


def migrate_continuous_checkpoint_sensing_schema(
    source: ContinuousCheckpointPaths,
    destination: Path,
    policy: ContinuousPlacementLayer1Policy,
    critic: ContinuousValueCritic,
    config: SystemConfig,
    policy_rng: np.random.Generator,
    env: ProtocolEnv,
    rollout_buffer: OnPolicyRolloutBuffer,
    *,
    checkpoint_provenance: dict[str, Any] | None = None,
) -> tuple[ContinuousCheckpointPaths, dict[str, Any]]:
    """Migrate only the known fixed-reference schema-label defect.

    Ordinary checkpoint loading remains strict. This function accepts exactly the
    historical normalized-schema label on an otherwise current fixed-reference
    checkpoint, verifies the complete load contract, and writes a new checkpoint.
    """

    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite migration target: {destination}")
    metadata = json.loads(source.metadata.read_text(encoding="utf-8"))
    source_files = {
        "actor": (_file_sha256(source.actor), metadata.get("actor_sha256")),
        "critic": (_file_sha256(source.critic), metadata.get("critic_sha256")),
        "state": (_file_sha256(source.state), metadata.get("environment_state_sha256")),
    }
    if any(actual != expected for actual, expected in source_files.values()):
        raise ValueError("schema migration source checkpoint file checksum mismatch")
    with source.state.open("rb") as handle:
        state = pickle.load(handle)

    corrected_schema = resolve_sensing_objective_schema_version(config)
    legacy_schema = NORMALIZED_SENSING_OBJECTIVE_SCHEMA_VERSION
    if corrected_schema == legacy_schema:
        raise ValueError("schema migration is only valid for a mode-specific mismatch")
    if metadata.get("schema_version") != CONTINUOUS_CHECKPOINT_SCHEMA or state.get(
        "schema_version"
    ) != CONTINUOUS_CHECKPOINT_SCHEMA:
        raise ValueError("schema migration source checkpoint format mismatch")
    expected_mode = str(config.sensing_objective_mode)
    for owner, document in (("metadata", metadata), ("sidecar", state)):
        if document.get("sensing_objective_mode") != expected_mode:
            raise ValueError(f"schema migration {owner} sensing mode mismatch")
        if document.get("sensing_objective_schema_version") != legacy_schema:
            raise ValueError(f"schema migration {owner} does not contain the legacy label")

    expected_contract = _continuous_reward_contract(config)
    legacy_contract = copy.deepcopy(expected_contract)
    legacy_contract["sensing_objective_schema_version"] = legacy_schema
    for owner, document in (("metadata", metadata), ("sidecar", state)):
        if document.get("reward_contract") != legacy_contract:
            raise ValueError(f"schema migration {owner} reward-contract mismatch")
    runtime = env._hbf_runtime_metadata()
    expected_runtime = {
        "config_hash": config_hash(config),
        "effective_hbf_algorithm_hash": str(runtime["effective_hbf_algorithm_hash"]),
        "hbf_algorithm_hash_schema": str(runtime["hbf_algorithm_hash_schema"]),
        "realized_gap_schema_version": str(runtime["realized_gap_schema_version"]),
    }
    for owner, document in (("metadata", metadata), ("sidecar", state)):
        mismatches = {
            key: (document.get(key), value)
            for key, value in expected_runtime.items()
            if document.get(key) != value
        }
        if mismatches:
            raise ValueError(f"schema migration {owner} M4/config mismatch: {mismatches}")

    policy.load(source.actor)
    critic.load(source.critic)
    if policy.checksum() != metadata.get("actor_checksum"):
        raise ValueError("schema migration actor checksum mismatch")
    if critic.checksum() != metadata.get("critic_checksum"):
        raise ValueError("schema migration critic checksum mismatch")
    if metadata.get("actor_optimizer") != {
        "type": "adam",
        "step": policy.optimizer_step,
    } or metadata.get("critic_optimizer") != {
        "type": "adam",
        "step": critic.optimizer_step,
    }:
        raise ValueError("schema migration optimizer-counter mismatch")
    source_identity = {
        "actor_parameter_hash": policy.checksum(),
        "critic_parameter_hash": critic.checksum(),
        "actor_optimizer_hash": _optimizer_state_hash(policy),
        "critic_optimizer_hash": _optimizer_state_hash(critic),
        "policy_rng_hash": _value_sha256(state.get("policy_rng_state")),
        "numpy_rng_hash": _value_sha256(state.get("numpy_rng_state")),
        "python_rng_hash": _value_sha256(state.get("python_rng_state")),
        "update_counter_hash": _value_sha256(
            {
                key: state.get(key)
                for key in (
                    "completed_global_step",
                    "next_global_step",
                    "current_episode_index",
                    "next_episode_index",
                    "current_slow_step_index",
                    "next_slow_step_index",
                    "episode_complete",
                    "run_complete",
                )
            }
        ),
        "rollout_state_hash": _value_sha256(state.get("rollout_buffer")),
        "environment_snapshot_hash": _value_sha256(state.get("environment_snapshot")),
    }

    destination.mkdir(parents=True, exist_ok=False)
    actor_path = destination / source.actor.name
    critic_path = destination / source.critic.name
    metadata_path = destination / source.metadata.name
    state_path = destination / source.state.name
    shutil.copyfile(source.actor, actor_path)
    shutil.copyfile(source.critic, critic_path)
    migration = {
        "classification": "schema_metadata_migration_only",
        "source_checkpoint": str(source.metadata.resolve()),
        "source_schema": legacy_schema,
        "migrated_schema": corrected_schema,
        "source_file_hashes": {
            key: actual for key, (actual, _) in source_files.items()
        },
        "verified_source_identity": source_identity,
    }
    migrated_provenance = copy.deepcopy(checkpoint_provenance or {})
    migrated_provenance["checkpoint_migration"] = copy.deepcopy(migration)
    migrated_state = copy.deepcopy(state)
    migrated_state["sensing_objective_schema_version"] = corrected_schema
    migrated_state["reward_contract"] = copy.deepcopy(expected_contract)
    migrated_state["checkpoint_provenance"] = copy.deepcopy(migrated_provenance)
    migrated_state["schema_migration"] = copy.deepcopy(migration)
    _atomic_write_pickle(state_path, migrated_state)

    migrated_metadata = copy.deepcopy(metadata)
    migrated_metadata["actor_file"] = actor_path.name
    migrated_metadata["critic_file"] = critic_path.name
    migrated_metadata["environment_state_file"] = state_path.name
    migrated_metadata["actor_sha256"] = _file_sha256(actor_path)
    migrated_metadata["critic_sha256"] = _file_sha256(critic_path)
    migrated_metadata["environment_state_sha256"] = _file_sha256(state_path)
    migrated_metadata["sensing_objective_schema_version"] = corrected_schema
    migrated_metadata["reward_contract"] = copy.deepcopy(expected_contract)
    migrated_metadata["checkpoint_provenance"] = _jsonable(migrated_provenance)
    migrated_metadata["schema_migration"] = _jsonable(migration)
    _atomic_write_text(
        metadata_path, json.dumps(migrated_metadata, indent=2, sort_keys=True)
    )
    migrated_paths = ContinuousCheckpointPaths(
        actor_path, critic_path, metadata_path, state_path
    )
    loaded_metadata, loaded_state = load_continuous_checkpoint(
        actor_path,
        critic_path,
        metadata_path,
        policy,
        critic,
        config,
        policy_rng,
        env,
        rollout_buffer,
        state_path=state_path,
    )
    migrated_identity = {
        "actor_parameter_hash": policy.checksum(),
        "critic_parameter_hash": critic.checksum(),
        "actor_optimizer_hash": _optimizer_state_hash(policy),
        "critic_optimizer_hash": _optimizer_state_hash(critic),
        "policy_rng_hash": _value_sha256(loaded_state.get("policy_rng_state")),
        "numpy_rng_hash": _value_sha256(loaded_state.get("numpy_rng_state")),
        "python_rng_hash": _value_sha256(loaded_state.get("python_rng_state")),
        "update_counter_hash": source_identity["update_counter_hash"],
        "rollout_state_hash": _value_sha256(loaded_state.get("rollout_buffer")),
        "environment_snapshot_hash": _value_sha256(
            loaded_state.get("environment_snapshot")
        ),
    }
    if migrated_identity != source_identity:
        raise ValueError("schema migration changed learner, RNG, counter, or state identity")
    report = {
        **migration,
        "source_identity": source_identity,
        "migrated_identity": migrated_identity,
        "identity_preserved": True,
        "ordinary_reload_verified": True,
        "migrated_checkpoint_files": {
            "actor": _file_sha256(actor_path),
            "critic": _file_sha256(critic_path),
            "state": _file_sha256(state_path),
            "metadata": _file_sha256(metadata_path),
        },
        "reward_contract": loaded_metadata["reward_contract"],
        "M4_effective_hash": loaded_metadata["effective_hbf_algorithm_hash"],
        "M4_hash_schema": loaded_metadata["hbf_algorithm_hash_schema"],
    }
    return migrated_paths, report


def migrate_continuous_checkpoint_hbf_implementation(
    source: ContinuousCheckpointPaths,
    destination: Path,
    policy: ContinuousPlacementLayer1Policy,
    critic: ContinuousValueCritic,
    config: SystemConfig,
    policy_rng: np.random.Generator,
    env: ProtocolEnv,
    rollout_buffer: OnPolicyRolloutBuffer,
    *,
    expected_source_hbf_hash: str,
    expected_source_hbf_schema: str,
    expected_source_config_hash: str | None = None,
    expected_source_sensing_schema: str | None = None,
    expected_source_reward_contract: dict[str, Any] | None = None,
    migration_classification: str = (
        "hbf_implementation_metadata_migration_only"
    ),
    checkpoint_provenance: dict[str, Any] | None = None,
    preserve_scheduler_calibration_on_identity_only_change: bool = False,
) -> tuple[ContinuousCheckpointPaths, dict[str, Any]]:
    """Migrate an audited HBF/reward contract without changing learner state."""

    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite migration target: {destination}")
    metadata = json.loads(source.metadata.read_text(encoding="utf-8"))
    source_files = {
        "actor": (_file_sha256(source.actor), metadata.get("actor_sha256")),
        "critic": (_file_sha256(source.critic), metadata.get("critic_sha256")),
        "state": (_file_sha256(source.state), metadata.get("environment_state_sha256")),
    }
    if any(actual != expected for actual, expected in source_files.values()):
        raise ValueError("HBF migration source checkpoint file checksum mismatch")
    with source.state.open("rb") as handle:
        state = pickle.load(handle)

    if metadata.get("schema_version") != CONTINUOUS_CHECKPOINT_SCHEMA or state.get(
        "schema_version"
    ) != CONTINUOUS_CHECKPOINT_SCHEMA:
        raise ValueError("HBF migration source checkpoint format mismatch")
    expected_source = {
        "effective_hbf_algorithm_hash": str(expected_source_hbf_hash),
        "hbf_algorithm_hash_schema": str(expected_source_hbf_schema),
    }
    for owner, document in (("metadata", metadata), ("sidecar", state)):
        mismatches = {
            key: (document.get(key), value)
            for key, value in expected_source.items()
            if document.get(key) != value
        }
        if mismatches:
            raise ValueError(f"HBF migration {owner} source mismatch: {mismatches}")

    runtime = env._hbf_runtime_metadata()
    target_runtime = {
        "effective_hbf_algorithm_hash": str(
            runtime["effective_hbf_algorithm_hash"]
        ),
        "hbf_algorithm_hash_schema": str(runtime["hbf_algorithm_hash_schema"]),
        "realized_gap_schema_version": str(runtime["realized_gap_schema_version"]),
        **{
            key: str(runtime[key])
            for key in STAGE2_RUNTIME_IDENTITY_FIELDS
            if key in runtime
        },
    }
    if target_runtime["effective_hbf_algorithm_hash"] == expected_source_hbf_hash:
        raise ValueError("HBF migration target implementation is unchanged")
    expected_source_contract = {
        "config_hash": (
            config_hash(config)
            if expected_source_config_hash is None
            else str(expected_source_config_hash)
        ),
        "sensing_objective_mode": str(config.sensing_objective_mode),
        "sensing_objective_schema_version": (
            resolve_sensing_objective_schema_version(config)
            if expected_source_sensing_schema is None
            else str(expected_source_sensing_schema)
        ),
        "reward_contract": (
            _continuous_reward_contract(config)
            if expected_source_reward_contract is None
            else copy.deepcopy(expected_source_reward_contract)
        ),
        "normalization_state": _continuous_normalization_state(config),
        "realized_gap_schema_version": target_runtime["realized_gap_schema_version"],
    }
    for owner, document in (("metadata", metadata), ("sidecar", state)):
        mismatches = {
            key: (document.get(key), value)
            for key, value in expected_source_contract.items()
            if document.get(key) != value
        }
        if mismatches:
            raise ValueError(
                f"HBF migration {owner} source contract mismatch: {mismatches}"
            )

    policy.load(source.actor)
    critic.load(source.critic)
    if policy.checksum() != metadata.get("actor_checksum"):
        raise ValueError("HBF migration actor checksum mismatch")
    if critic.checksum() != metadata.get("critic_checksum"):
        raise ValueError("HBF migration critic checksum mismatch")
    if metadata.get("actor_optimizer") != {
        "type": "adam",
        "step": policy.optimizer_step,
    } or metadata.get("critic_optimizer") != {
        "type": "adam",
        "step": critic.optimizer_step,
    }:
        raise ValueError("HBF migration optimizer-counter mismatch")

    source_identity = {
        "actor_parameter_hash": policy.checksum(),
        "critic_parameter_hash": critic.checksum(),
        "actor_optimizer_hash": _optimizer_state_hash(policy),
        "critic_optimizer_hash": _optimizer_state_hash(critic),
        "policy_rng_hash": _value_sha256(state.get("policy_rng_state")),
        "numpy_rng_hash": _value_sha256(state.get("numpy_rng_state")),
        "python_rng_hash": _value_sha256(state.get("python_rng_state")),
        "update_counter_hash": _value_sha256(
            {
                key: state.get(key)
                for key in (
                    "completed_global_step",
                    "next_global_step",
                    "current_episode_index",
                    "next_episode_index",
                    "current_slow_step_index",
                    "next_slow_step_index",
                    "episode_complete",
                    "run_complete",
                )
            }
        ),
        "rollout_state_hash": _value_sha256(state.get("rollout_buffer")),
        "environment_snapshot_hash": _value_sha256(state.get("environment_snapshot")),
    }

    destination.mkdir(parents=True, exist_ok=False)
    actor_path = destination / source.actor.name
    critic_path = destination / source.critic.name
    metadata_path = destination / source.metadata.name
    state_path = destination / source.state.name
    shutil.copyfile(source.actor, actor_path)
    shutil.copyfile(source.critic, critic_path)
    migration = {
        "classification": str(migration_classification),
        "source_checkpoint": str(source.metadata.resolve()),
        "source_hbf": expected_source,
        "target_hbf": target_runtime,
        "source_contract": expected_source_contract,
        "target_contract": {
            "config_hash": config_hash(config),
            "sensing_objective_mode": str(config.sensing_objective_mode),
            "sensing_objective_schema_version": (
                resolve_sensing_objective_schema_version(config)
            ),
            "reward_contract": _continuous_reward_contract(config),
            "normalization_state": _continuous_normalization_state(config),
            "realized_gap_schema_version": (
                target_runtime["realized_gap_schema_version"]
            ),
        },
        "source_file_hashes": {
            key: actual for key, (actual, _) in source_files.items()
        },
        "verified_source_identity": source_identity,
    }
    migrated_environment_snapshot = None
    if preserve_scheduler_calibration_on_identity_only_change:
        migrated_environment_snapshot, environment_migration = (
            migrate_environment_snapshot_hbf_identity(
                state["environment_snapshot"],
                env,
                config,
            )
        )
        migration["environment_snapshot_migration"] = environment_migration
    migrated_provenance = copy.deepcopy(checkpoint_provenance or {})
    migrated_provenance["checkpoint_hbf_implementation_migration"] = copy.deepcopy(
        migration
    )
    migrated_state = copy.deepcopy(state)
    migrated_state.update(target_runtime)
    migrated_state["config_hash"] = config_hash(config)
    migrated_state["sensing_objective_schema_version"] = (
        resolve_sensing_objective_schema_version(config)
    )
    migrated_state["reward_contract"] = _continuous_reward_contract(config)
    if migrated_environment_snapshot is not None:
        migrated_state["environment_snapshot"] = migrated_environment_snapshot
    if isinstance(migrated_state.get("hbf_runtime_metadata"), dict):
        migrated_state["hbf_runtime_metadata"].update(target_runtime)
    migrated_state["checkpoint_provenance"] = copy.deepcopy(migrated_provenance)
    migrated_state["hbf_implementation_migration"] = copy.deepcopy(migration)
    _atomic_write_pickle(state_path, migrated_state)

    migrated_metadata = copy.deepcopy(metadata)
    migrated_metadata.update(target_runtime)
    migrated_metadata["config_hash"] = config_hash(config)
    migrated_metadata["sensing_objective_schema_version"] = (
        resolve_sensing_objective_schema_version(config)
    )
    migrated_metadata["reward_contract"] = _continuous_reward_contract(config)
    migrated_metadata["heuristic_layer2_identity_hash"] = (
        heuristic_layer2_checksum(env.scheduler, config)
    )
    if isinstance(migrated_metadata.get("hbf_runtime_metadata"), dict):
        migrated_metadata["hbf_runtime_metadata"].update(target_runtime)
    migrated_metadata["actor_file"] = actor_path.name
    migrated_metadata["critic_file"] = critic_path.name
    migrated_metadata["environment_state_file"] = state_path.name
    migrated_metadata["actor_sha256"] = _file_sha256(actor_path)
    migrated_metadata["critic_sha256"] = _file_sha256(critic_path)
    migrated_metadata["environment_state_sha256"] = _file_sha256(state_path)
    migrated_metadata["checkpoint_provenance"] = _jsonable(migrated_provenance)
    migrated_metadata["hbf_implementation_migration"] = _jsonable(migration)
    _atomic_write_text(
        metadata_path, json.dumps(migrated_metadata, indent=2, sort_keys=True)
    )
    migrated_paths = ContinuousCheckpointPaths(
        actor_path, critic_path, metadata_path, state_path
    )
    loaded_metadata, loaded_state = load_continuous_checkpoint(
        actor_path,
        critic_path,
        metadata_path,
        policy,
        critic,
        config,
        policy_rng,
        env,
        rollout_buffer,
        state_path=state_path,
    )
    migrated_identity = {
        "actor_parameter_hash": policy.checksum(),
        "critic_parameter_hash": critic.checksum(),
        "actor_optimizer_hash": _optimizer_state_hash(policy),
        "critic_optimizer_hash": _optimizer_state_hash(critic),
        "policy_rng_hash": _value_sha256(loaded_state.get("policy_rng_state")),
        "numpy_rng_hash": _value_sha256(loaded_state.get("numpy_rng_state")),
        "python_rng_hash": _value_sha256(loaded_state.get("python_rng_state")),
        "update_counter_hash": source_identity["update_counter_hash"],
        "rollout_state_hash": _value_sha256(loaded_state.get("rollout_buffer")),
        "environment_snapshot_hash": _value_sha256(
            loaded_state.get("environment_snapshot")
        ),
    }
    identity_fields = set(source_identity) - {"environment_snapshot_hash"}
    identity_mismatches = {
        key: (source_identity[key], migrated_identity[key])
        for key in identity_fields
        if source_identity[key] != migrated_identity[key]
    }
    expected_environment_hash = (
        source_identity["environment_snapshot_hash"]
        if migrated_environment_snapshot is None
        else migration["environment_snapshot_migration"][
            "target_environment_snapshot_hash"
        ]
    )
    environment_semantic_match = True
    if migrated_environment_snapshot is not None:
        environment_semantic_match = (
            _semantic_value_sha256(loaded_state.get("environment_snapshot"))
            == migration["environment_snapshot_migration"][
                "target_environment_snapshot_semantic_hash"
            ]
        )
    if (
        identity_mismatches
        or (
            migrated_environment_snapshot is None
            and migrated_identity["environment_snapshot_hash"]
            != expected_environment_hash
        )
        or not environment_semantic_match
    ):
        raise ValueError(
            "HBF migration changed learner, RNG, counter, rollout, or environment state"
        )
    report = {
        **migration,
        "source_identity": source_identity,
        "migrated_identity": migrated_identity,
        "identity_preserved": True,
        "environment_snapshot_identity_only_migration": bool(
            migrated_environment_snapshot is not None
        ),
        "environment_snapshot_semantic_reload_match": (
            environment_semantic_match
        ),
        "ordinary_reload_verified": True,
        "migrated_checkpoint_files": {
            "actor": _file_sha256(actor_path),
            "critic": _file_sha256(critic_path),
            "state": _file_sha256(state_path),
            "metadata": _file_sha256(metadata_path),
        },
        "reward_contract": loaded_metadata["reward_contract"],
        "M4_effective_hash": loaded_metadata["effective_hbf_algorithm_hash"],
        "M4_hash_schema": loaded_metadata["hbf_algorithm_hash_schema"],
    }
    return migrated_paths, report


def migrate_environment_snapshot_hbf_identity(
    snapshot: dict[str, Any],
    env: ProtocolEnv,
    config: SystemConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate acceptance-only HBF identity without resetting calibration."""

    migrated = copy.deepcopy(snapshot)
    scheduler_state = migrated.get("scheduler_state")
    if not isinstance(scheduler_state, dict):
        raise ValueError("environment snapshot is missing scheduler state")
    calibration_fields = (
        "hbf_realizability_factor",
        "hbf_calibration_sample_counts",
        "safe_factor_prior",
        "safe_residual_samples",
        "safe_residual_sample_counts",
        "safe_residual_total_counts",
    )
    source_calibration_hash = _value_sha256(
        {
            key: scheduler_state.get(key)
            for key in calibration_fields
        }
    )
    source_environment_hash = _value_sha256(snapshot)
    source_environment_semantic_hash = _semantic_value_sha256(snapshot)

    for key in env._HBF_RUNTIME_FIELDS:
        if hasattr(env, key):
            migrated[key] = copy.deepcopy(getattr(env, key))
    scheduler_state["config"] = config
    scheduler_state["hbf_algorithm_hash"] = str(env.hbf_algorithm_hash)
    scheduler_state["realized_gap_schema_version"] = str(
        env.realized_gap_schema_version
    )
    _translate_scheduler_calibration_identity(
        scheduler_state,
        hbf_hash=env.hbf_algorithm_hash,
        gap_schema=env.realized_gap_schema_version,
    )
    target_calibration_hash = _value_sha256(
        {
            key: scheduler_state.get(key)
            for key in calibration_fields
        }
    )
    if target_calibration_hash != source_calibration_hash:
        raise ValueError("HBF identity migration changed scheduler calibration values")
    return migrated, {
        "classification": "acceptance_only_hbf_identity_translation",
        "source_environment_snapshot_hash": source_environment_hash,
        "target_environment_snapshot_hash": _value_sha256(migrated),
        "source_environment_snapshot_semantic_hash": (
            source_environment_semantic_hash
        ),
        "target_environment_snapshot_semantic_hash": (
            _semantic_value_sha256(migrated)
        ),
        "scheduler_calibration_values_preserved": True,
        "source_scheduler_calibration_hash": source_calibration_hash,
        "target_scheduler_calibration_hash": target_calibration_hash,
        "target_hbf_algorithm_hash": str(env.hbf_algorithm_hash),
        "target_realized_gap_schema_version": str(
            env.realized_gap_schema_version
        ),
    }


def _translate_scheduler_calibration_identity(
    scheduler_state: dict[str, Any],
    *,
    hbf_hash: str,
    gap_schema: str,
) -> None:
    for container in (
        scheduler_state,
        scheduler_state.get("_audit_prior_state"),
        scheduler_state.get("audit_prior_state"),
    ):
        if not isinstance(container, dict):
            continue
        container["hbf_algorithm_hash"] = str(hbf_hash)
        container["realized_gap_schema_version"] = str(gap_schema)
        calibration_source = container.get("calibration_source")
        if isinstance(calibration_source, dict):
            calibration_source["hbf_algorithm_hash"] = str(hbf_hash)
            calibration_source["active_hbf_hash"] = str(hbf_hash)
            calibration_source["active_gap_schema"] = str(gap_schema)


def _continuous_reward_contract(config: SystemConfig) -> dict[str, Any]:
    return {
        "sensing_objective_mode": str(config.sensing_objective_mode),
        "sensing_objective_schema_version": (
            resolve_sensing_objective_schema_version(config)
        ),
        "sensing_absolute_min_weight": float(
            config.sensing_absolute_min_weight
        ),
        "sensing_absolute_mean_weight": float(
            config.sensing_absolute_mean_weight
        ),
        "sensing_absolute_secondary_cap": float(
            config.sensing_absolute_secondary_cap
        ),
        "sensing_relative_fairness_ratio": float(
            config.sensing_relative_fairness_ratio
        ),
        "sensing_relative_fairness_penalty_weight": float(
            config.sensing_relative_fairness_penalty_weight
        ),
        "relative_fairness_acceptance": (
            "nonfatal_when_finite_and_all_hard_checks_pass"
        ),
        "relative_fairness_penalty": (
            "lambda_times_capped_max_normalized_shortfall"
        ),
        "sensing_absolute_floor_enabled": bool(
            config.sensing_absolute_floor_enabled
        ),
        "sensing_absolute_floor": config.sensing_absolute_floor,
        "reward_authority": "realized_factorized_hbf",
        "base_sensing_utility_preserved": True,
        "final_sensing_utility": (
            "base_sensing_utility_minus_bounded_relative_fairness_penalty"
        ),
    }


def legacy_fixed_reference_reward_contract(
    config: SystemConfig,
) -> dict[str, Any]:
    """Return the exact pre-soft-fairness checkpoint reward contract."""

    return {
        "sensing_objective_mode": str(config.sensing_objective_mode),
        "sensing_objective_schema_version": (
            LEGACY_FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION
        ),
        "sensing_absolute_min_weight": float(
            config.sensing_absolute_min_weight
        ),
        "sensing_absolute_mean_weight": float(
            config.sensing_absolute_mean_weight
        ),
        "sensing_absolute_secondary_cap": float(
            config.sensing_absolute_secondary_cap
        ),
        "sensing_absolute_floor_enabled": bool(
            config.sensing_absolute_floor_enabled
        ),
        "sensing_absolute_floor": config.sensing_absolute_floor,
        "reward_authority": "realized_factorized_hbf",
    }


def _continuous_normalization_state(config: SystemConfig) -> dict[str, Any]:
    return {
        "schema": top_observation_normalization_schema(config),
        "mutable_statistics": False,
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _atomic_save_model(path: Path, save_function: Any) -> None:
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    save_function(temporary)
    _fsync_file(temporary)
    os.replace(temporary, path)


def _atomic_write_pickle(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_write_text(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _fsync_file(path: Path) -> None:
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _optimizer_state_hash(model: Any) -> str:
    digest = hashlib.sha256()
    digest.update(str(int(model.optimizer_step)).encode("ascii"))
    for collection in (model._adam_m, model._adam_v):
        for name in sorted(collection):
            value = np.ascontiguousarray(collection[name])
            digest.update(name.encode("utf-8"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(str(value.shape).encode("ascii"))
            digest.update(value.tobytes())
    return digest.hexdigest()


def _value_sha256(value: Any) -> str:
    return hashlib.sha256(
        pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    ).hexdigest()


def _semantic_value_sha256(value: Any) -> str:
    digest = hashlib.sha256()
    _update_semantic_digest(digest, value)
    return digest.hexdigest()


def semantic_value_sha256(value: Any) -> str:
    """Hash nested checkpoint state by value, independent of pickle layout."""

    return _semantic_value_sha256(value)


def _update_semantic_digest(digest: Any, value: Any) -> None:
    if value is None:
        digest.update(b"none")
        return
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(b"array")
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
        return
    if isinstance(value, np.generic):
        _update_semantic_digest(digest, value.item())
        return
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        digest.update(
            f"dataclass:{type(value).__module__}.{type(value).__qualname__}".encode(
                "utf-8"
            )
        )
        for field in dataclasses.fields(value):
            digest.update(field.name.encode("utf-8"))
            _update_semantic_digest(digest, getattr(value, field.name))
        return
    if isinstance(value, dict):
        digest.update(b"dict")
        for key in sorted(value, key=lambda item: str(item)):
            _update_semantic_digest(digest, key)
            _update_semantic_digest(digest, value[key])
        return
    if isinstance(value, (list, tuple)):
        digest.update(b"list" if isinstance(value, list) else b"tuple")
        for item in value:
            _update_semantic_digest(digest, item)
        return
    if isinstance(value, (set, frozenset)):
        digest.update(b"set")
        for item in sorted(value, key=repr):
            _update_semantic_digest(digest, item)
        return
    if isinstance(value, Path):
        digest.update(b"path")
        digest.update(str(value).encode("utf-8"))
        return
    if isinstance(value, bytes):
        digest.update(b"bytes")
        digest.update(value)
        return
    if isinstance(value, (str, bool, int, float, complex)):
        digest.update(type(value).__name__.encode("ascii"))
        digest.update(repr(value).encode("ascii"))
        return
    if hasattr(value, "__dict__"):
        digest.update(
            f"object:{type(value).__module__}.{type(value).__qualname__}".encode(
                "utf-8"
            )
        )
        _update_semantic_digest(digest, vars(value))
        return
    digest.update(
        f"fallback:{type(value).__module__}.{type(value).__qualname__}:".encode(
            "utf-8"
        )
    )
    digest.update(repr(value).encode("utf-8"))
