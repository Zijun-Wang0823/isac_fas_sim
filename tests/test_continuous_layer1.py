from __future__ import annotations

import dataclasses
from functools import partial
import json
from pathlib import Path

import numpy as np
import pytest

from core.config import load_config
from core.continuous_ports import (
    compute_continuous_switching_cost,
    continuous_positions_to_feasible_normalized,
    continuous_positions_to_coordinates,
    current_centered_residual_target,
    default_continuous_positions,
    normalized_to_continuous_positions,
    validate_continuous_positions,
)
from core.types import ContinuousPlacementTopAction, TopAction
from policies.continuous_top_policy import (
    ContinuousPlacementLayer1Policy,
    ContinuousValueCritic,
)
from policies.csi_aware_scheduler import QueueAwareOrthogonalJointScheduler
from policies.top_state_encoder import (
    PermutationAwareTopStateEncoder,
    continuous_position_embeddings,
    switching_normalization_references,
)
from solvers.hbf_hardware import HBFHardwareConfig, build_available_array_view
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    CONTINUOUS_CHECKPOINT_SCHEMA,
    CONTINUOUS_INITIAL_PLACEMENT_MODES,
    OLD_ACTOR_CRITIC_CHECKPOINT_SCHEMA,
    OLD_CONTINUOUS_CHECKPOINT_SCHEMA,
    SCENARIO9_MODE,
    SCENARIO9_SEED,
    OnPolicyRolloutBuffer,
    build_state_combinations,
    continuous_initial_placement,
    load_continuous_checkpoint,
    load_continuous_stage1_config,
    make_scenario9_offset_env,
    save_continuous_checkpoint,
    state_combinations_hash,
    update_actor_critic,
    validate_disjoint_offsets,
)
from train.stage1_common import (
    config_hash,
    heuristic_layer2_checksum,
    make_stage1_env,
    make_stage1_scenario,
    rollout_scientific_audit,
)


_EXPLICIT_TEST_HBF_MODE = "fixed_direction_rank_one_communication_repair"
make_stage1_env = partial(make_stage1_env, hbf_mode=_EXPLICIT_TEST_HBF_MODE)
make_scenario9_offset_env = partial(
    make_scenario9_offset_env, hbf_mode=_EXPLICIT_TEST_HBF_MODE
)
from train.train_continuous_layer1 import run_matched_smoke
from diagnostics.continuous_matched_placement_probe import (
    evaluate_matched_snapshot,
)
from diagnostics.continuous_initial_placement_probe import (
    classify_state_class_rows,
    summarize_state_class_probe,
)
from diagnostics.continuous_heldout_evaluator import _run_branch


EXPECTED_OLD_HASH = "af2cf5fe1b69111c6b31e293fd751aaf7d9a070c51cd99c8729130d64d3bb184"
EXPECTED_CONTINUOUS_HASH = "1f1bdc1b2d3b6d929154c2d52173dff4fa8d01805d86388dd78d01b463ca368f"


def test_continuous_config_exact_values_and_old_hash_compatibility():
    config = load_continuous_stage1_config()
    assert config.port_position_mode == "continuous"
    assert (
        config.num_fa,
        config.num_active_ports_per_fa,
        config.num_active_ports,
    ) == (128, 4, 512)
    assert (config.num_rf_chains, config.num_rb) == (16, 16)
    assert (config.num_users, config.num_objects) == (6, 4)
    assert (config.g_max, config.u_max) == (1, 1)
    assert config.fa_length_lambda == 24.0
    assert config.minimum_port_spacing_wavelengths == 0.5
    assert config.total_bandwidth == 1.6e9
    assert config.rb_bandwidth == 100.0e6
    assert config.num_candidate_ports == 0
    assert config.top_move_deltas == ()
    assert config.sensing_objective_mode == (
        "fixed_reference_fair_absolute_illumination"
    )
    assert config.sensing_min_weight == 1.0
    assert config.sensing_mean_weight == 0.05
    assert config.sensing_reference_epsilon == 1.0e-12
    assert config.sensing_require_all_objects is True
    assert HBFHardwareConfig.from_system_config(config).total_ttd_full_array == 256
    assert config_hash(config) == EXPECTED_CONTINUOUS_HASH

    old = load_config("configs/nearfield_wideband_training_32rf.yaml")
    assert old.port_position_mode == "discrete"
    assert config_hash(old) == EXPECTED_OLD_HASH


def test_continuous_mapping_is_feasible_and_not_candidate_quantized():
    config = load_continuous_stage1_config()
    raw = np.linspace(0.013, 0.987, config.num_active_ports).reshape(
        config.num_fa, config.num_active_ports_per_fa
    )
    raw[:, 1::2] = raw[:, 1::2][:, ::-1]
    positions = normalized_to_continuous_positions(raw, config)
    track = config.fa_length_lambda * config.wavelength
    minimum = config.minimum_port_spacing_wavelengths * config.wavelength
    assert np.all(positions >= 0.0)
    assert np.all(positions <= track)
    assert np.all(np.diff(positions, axis=1) >= minimum - 1.0e-15)
    assert np.unique(np.round(positions / config.wavelength, 10)).size > 48


@pytest.mark.parametrize("kind", ["shape", "nan", "bounds", "order", "spacing"])
def test_continuous_position_validation_rejects_invalid_geometry(kind: str):
    config = load_continuous_stage1_config()
    positions = default_continuous_positions(config)
    if kind == "shape":
        positions = positions[:-1]
    elif kind == "nan":
        positions[0, 0] = np.nan
    elif kind == "bounds":
        positions[0, -1] += config.wavelength
    elif kind == "order":
        positions[0, 1] = positions[0, 0]
    else:
        positions[0, 1] = (
            positions[0, 0]
            + 0.25 * config.minimum_port_spacing_wavelengths * config.wavelength
        )
    with pytest.raises(ValueError):
        validate_continuous_positions(positions, config)


def test_continuous_parallel_movement_time_and_per_fa_energy():
    config = load_continuous_stage1_config()
    previous = default_continuous_positions(config)
    target = previous.copy()
    target[0] = np.asarray([1.0, 9.0, 17.0, 23.0]) * config.wavelength
    target[1] = np.asarray([0.0, 8.0, 16.0, 23.0]) * config.wavelength
    switching = compute_continuous_switching_cost(previous, target, config)
    expected_time = config.wavelength / 10.0
    assert switching["tau_sw"] == pytest.approx(expected_time)
    assert switching["time_per_fa"][0] == pytest.approx(expected_time)
    assert switching["time_per_fa"][1] == pytest.approx(expected_time)
    assert switching["e_sw"] == pytest.approx(0.001 * 2.0 * expected_time)
    assert switching["moved_fa_count"] == 2
    assert switching["moved_active_port_count"] == 5


def test_continuous_action_and_policy_control_full_placement():
    config = load_continuous_stage1_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    encoder = PermutationAwareTopStateEncoder(config)
    encoded = encoder.encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config, encoded.features.size, encoded.fa_embeddings.shape[1], random_seed=7
    )
    output = policy.forward(
        np.stack([encoded.features, encoded.features]),
        np.stack([encoded.fa_embeddings, encoded.fa_embeddings]),
    )
    assert output.position_logits.shape == (2, 128, 4)
    action = ContinuousPlacementTopAction(
        False, np.full((128, 4), 0.37), config.top_duration_choices[0]
    )
    action.validate(config)
    positions = normalized_to_continuous_positions(
        action.target_positions_normalized, config
    )
    assert np.count_nonzero(
        np.abs(positions - env.current_positions_meters) > config.epsilon
    ) > 500
    with pytest.raises(ValueError, match="only valid in discrete"):
        TopAction(np.zeros((128, 4), dtype=np.int64), 2).validate(config)


def test_continuous_coordinates_and_hbf_view_keep_physical_shapes():
    config = load_continuous_stage1_config()
    positions = normalized_to_continuous_positions(
        np.linspace(0.05, 0.95, config.num_active_ports).reshape(128, 4), config
    )
    coordinates = continuous_positions_to_coordinates(positions, config)
    view = build_available_array_view(
        config, continuous_positions_meters=positions
    )
    assert coordinates.shape == (512, 3)
    assert view.coordinates.shape == (512, 3)
    assert view.num_available_elements == 512
    assert np.unique(view.ttd_group_index).size == 256
    assert np.max(view.allowed_rf_chain_indices) == 15
    np.testing.assert_allclose(view.coordinates, coordinates)


def test_continuous_checkpoint_exactly_reproduces_next_update(tmp_path: Path):
    config = _mini_continuous_config()
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    env = make_stage1_env(config, scenario)
    encoder = PermutationAwareTopStateEncoder(config)
    encoded = encoder.encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config,
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        random_seed=31,
    )
    critic = ContinuousValueCritic(
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        num_fa=config.num_fa,
        random_seed=32,
    )
    rng = np.random.default_rng(73)
    rollout = OnPolicyRolloutBuffer()
    initial_output = policy.forward(encoded.features, encoded.fa_embeddings)
    rollout.append(
        {
            "features": encoded.features.copy(),
            "fa_embeddings": encoded.fa_embeddings.copy(),
            "raw_position_latent": initial_output.position_logits[0].copy(),
            "current_feasible_positions_normalized": (
                encoded.current_feasible_positions_normalized.copy()
            ),
            "executed_target_normalized": (
                encoded.current_feasible_positions_normalized.copy()
            ),
            "stay_action": 1,
            "duration_action": 2,
            "duration_index": 0,
            "action_log_probability": -1.0,
            "policy_entropy": 1.0,
            "reward": 0.25,
            "value_estimate": critic.value(encoded),
            "next_value_estimate": 0.75,
            "terminated": False,
            "truncated": True,
            "selected_duration": 2,
            "episode_index": -1,
            "global_step": -1,
        }
    )
    paths = save_continuous_checkpoint(
        tmp_path,
        policy,
        critic,
        config,
        DEFAULT_CONTINUOUS_CONFIG,
        rng,
        env,
        rollout,
        completed_global_step=-1,
        next_global_step=0,
        current_episode_index=0,
        next_episode_index=0,
        current_slow_step_index=-1,
        next_slow_step_index=0,
        episode_complete=False,
        run_complete=False,
    )
    expected_encoded = encoder.encode(env.get_top_state())
    expected_value = critic.value(expected_encoded)
    expected_sample = policy.sample_action(expected_encoded, rng)
    expected_result = env.step_top(expected_sample.action)
    expected_next = critic.value(encoder.encode(env.get_top_state()))
    rollout.append(
        _transition(
            expected_encoded,
            expected_sample,
            expected_result.reward,
            expected_value,
            expected_next,
        )
    )
    expected_update = update_actor_critic(
        policy,
        critic,
        rollout,
        gamma_fast=0.99,
        actor_learning_rate=1.0e-4,
        critic_learning_rate=5.0e-4,
        entropy_coef=1.0e-3,
        grad_clip=1.0,
    )
    expected_actor_checksum = policy.checksum()
    expected_critic_checksum = critic.checksum()

    restored_env = make_stage1_env(config, scenario)
    restored_encoded = encoder.encode(restored_env.get_top_state())
    restored_policy = ContinuousPlacementLayer1Policy(
        config,
        restored_encoded.features.size,
        restored_encoded.fa_embeddings.shape[1],
        random_seed=999,
    )
    restored_critic = ContinuousValueCritic(
        restored_encoded.features.size,
        restored_encoded.fa_embeddings.shape[1],
        num_fa=config.num_fa,
        random_seed=998,
    )
    restored_rng = np.random.default_rng(999)
    restored_rollout = OnPolicyRolloutBuffer()
    metadata, state = load_continuous_checkpoint(
        paths.actor,
        paths.critic,
        paths.metadata,
        restored_policy,
        restored_critic,
        config,
        restored_rng,
        restored_env,
        restored_rollout,
    )
    actual_encoded = encoder.encode(restored_env.get_top_state())
    actual_value = restored_critic.value(actual_encoded)
    actual_sample = restored_policy.sample_action(actual_encoded, restored_rng)
    actual_result = restored_env.step_top(actual_sample.action)
    actual_next = restored_critic.value(encoder.encode(restored_env.get_top_state()))
    restored_rollout.append(
        _transition(
            actual_encoded,
            actual_sample,
            actual_result.reward,
            actual_value,
            actual_next,
        )
    )
    actual_update = update_actor_critic(
        restored_policy,
        restored_critic,
        restored_rollout,
        gamma_fast=0.99,
        actor_learning_rate=1.0e-4,
        critic_learning_rate=5.0e-4,
        entropy_coef=1.0e-3,
        grad_clip=1.0,
    )
    assert metadata["schema_version"] == CONTINUOUS_CHECKPOINT_SCHEMA
    assert state["next_global_step"] == 0
    assert state["rollout_buffer"]["transitions"][0]["terminated"] is False
    assert state["rollout_buffer"]["transitions"][0]["truncated"] is True
    assert actual_value == expected_value
    assert actual_sample.action.stay == expected_sample.action.stay
    assert actual_sample.action.duration == expected_sample.action.duration
    assert actual_sample.log_probability == expected_sample.log_probability
    np.testing.assert_array_equal(
        actual_sample.action.target_positions_normalized,
        expected_sample.action.target_positions_normalized,
    )
    assert actual_result.reward == pytest.approx(expected_result.reward, rel=0.0, abs=0.0)
    np.testing.assert_array_equal(actual_result.rate_avg, expected_result.rate_avg)
    np.testing.assert_array_equal(actual_result.queue_lengths, expected_result.queue_lengths)
    np.testing.assert_array_equal(actual_update.returns, expected_update.returns)
    np.testing.assert_array_equal(actual_update.advantages, expected_update.advantages)
    np.testing.assert_array_equal(
        actual_update.normalized_advantages,
        expected_update.normalized_advantages,
    )
    np.testing.assert_array_equal(
        actual_update.bootstrap_values, expected_update.bootstrap_values
    )
    assert actual_update.actor.actor_loss == expected_update.actor.actor_loss
    assert actual_update.critic.critic_loss == expected_update.critic.critic_loss
    assert restored_policy.checksum() == expected_actor_checksum
    assert restored_critic.checksum() == expected_critic_checksum


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        (OLD_ACTOR_CRITIC_CHECKPOINT_SCHEMA, "incompatible with the v4"),
        (OLD_CONTINUOUS_CHECKPOINT_SCHEMA, "incompatible with the v2"),
        ("stage1_exact_resume_v1", "discrete checkpoints"),
    ],
)
def test_continuous_checkpoint_rejects_old_schemas(
    tmp_path: Path, schema: str, message: str
):
    config = _mini_continuous_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config, encoded.features.size, encoded.fa_embeddings.shape[1]
    )
    critic = ContinuousValueCritic(
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        num_fa=config.num_fa,
    )
    metadata = tmp_path / "old.json"
    metadata.write_text(json.dumps({"schema_version": schema}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_continuous_checkpoint(
            tmp_path / "old.actor.npz",
            tmp_path / "old.critic.npz",
            metadata,
            policy,
            critic,
            config,
            np.random.default_rng(1),
            env,
            OnPolicyRolloutBuffer(),
        )


def test_checkpoint_names_are_global_and_next_position_is_explicit(tmp_path: Path):
    config = _mini_continuous_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config, encoded.features.size, encoded.fa_embeddings.shape[1]
    )
    critic = ContinuousValueCritic(
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        num_fa=config.num_fa,
    )
    rng = np.random.default_rng(5)
    rollout = OnPolicyRolloutBuffer()
    first = save_continuous_checkpoint(
        tmp_path,
        policy,
        critic,
        config,
        DEFAULT_CONTINUOUS_CONFIG,
        rng,
        env,
        rollout,
        completed_global_step=-1,
        next_global_step=0,
        current_episode_index=0,
        next_episode_index=0,
        current_slow_step_index=-1,
        next_slow_step_index=0,
        episode_complete=False,
        run_complete=False,
    )
    second = save_continuous_checkpoint(
        tmp_path,
        policy,
        critic,
        config,
        DEFAULT_CONTINUOUS_CONFIG,
        rng,
        env,
        rollout,
        completed_global_step=0,
        next_global_step=1,
        current_episode_index=0,
        next_episode_index=0,
        current_slow_step_index=0,
        next_slow_step_index=1,
        episode_complete=False,
        run_complete=False,
    )
    assert first.actor.name != second.actor.name
    assert "g00000000_e0000_s00000" in first.actor.name
    assert "g00000001_e0000_s00001" in second.actor.name
    saved = json.loads(second.metadata.read_text(encoding="utf-8"))
    assert saved["completed_global_step"] == 0
    assert saved["next_global_step"] == 1
    assert saved["next_slow_step_index"] == 1


def test_two_continuous_slow_steps_carry_positions_queues_and_mobility():
    config = _mini_continuous_config()
    scenario = make_stage1_scenario(config, SCENARIO9_SEED)
    env = make_stage1_env(config, scenario)
    assert type(env.scheduler) is QueueAwareOrthogonalJointScheduler
    move = ContinuousPlacementTopAction(
        False, np.asarray([[0.2, 0.8], [0.3, 0.7]]), 2
    )
    first = env.step_top(move)
    positions_after_move = env.current_positions_meters.copy()
    queue_after_move = env.queue_lengths.copy()
    users_after_move = env.user_positions.copy()
    stay = ContinuousPlacementTopAction(True, np.zeros((2, 2)), 2)
    second = env.step_top(stay)
    np.testing.assert_array_equal(env.current_positions_meters, positions_after_move)
    assert second.tau_sw == 0.0
    assert second.e_sw == 0.0
    assert np.any(env.queue_lengths != queue_after_move) or np.any(
        second.queue_arrivals > 0.0
    )
    assert np.any(env.user_positions != users_after_move)
    assert len(env.last_fast_records) == 2
    assert all(record["fast_metric"].backend == "HBF" for record in env.last_fast_records)
    assert rollout_scientific_audit(env)["scientifically_valid"]
    for record in env.last_fast_records:
        schedule = record["schedule"]
        assert np.max(np.sum(schedule.M_c, axis=1)) <= 1
        assert np.max(np.sum(schedule.M_s, axis=1)) <= 1
        assert record["realized_gap"].hbf_result.W_hbf.shape[:2] == (2, 4)
        diagnostics = record["scheduler_diagnostics"]
        np.testing.assert_array_equal(
            diagnostics["actual_hbf_rate_bps"],
            record["fast_metric"].rate_per_user,
        )
        np.testing.assert_array_equal(
            diagnostics["actual_departure_bits"],
            record["queue_ledger"].actual_served,
        )
    assert first.rate_avg.shape == (1,)


def test_layer1_encoder_rejects_forbidden_fields_in_continuous_mode():
    config = load_continuous_stage1_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    state = env.get_top_state()
    state["current_csi"] = np.ones(3)
    with pytest.raises(ValueError, match="Layer-2"):
        PermutationAwareTopStateEncoder(config).encode(state)


def test_actor_critic_update_is_finite_clipped_and_consumes_rollout():
    config = _mini_continuous_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    encoder = PermutationAwareTopStateEncoder(config)
    encoded = encoder.encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config,
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        random_seed=41,
    )
    critic = ContinuousValueCritic(
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        num_fa=config.num_fa,
        random_seed=42,
    )
    rollout = _synthetic_rollout(policy, critic, encoded)
    actor_before = policy.checksum()
    critic_before = critic.checksum()
    diagnostics = update_actor_critic(
        policy,
        critic,
        rollout,
        gamma_fast=0.9,
        actor_learning_rate=1.0e-3,
        critic_learning_rate=1.0e-3,
        entropy_coef=1.0e-3,
        grad_clip=1.0e-5,
    )
    assert np.isfinite(diagnostics.actor.actor_loss)
    assert np.isfinite(diagnostics.critic.critic_loss)
    assert np.isfinite(diagnostics.actor.entropy)
    assert diagnostics.actor.gradients_finite
    assert diagnostics.critic.gradients_finite
    assert diagnostics.actor.position_head_gradient_norm > 0.0
    assert diagnostics.actor.stay_head_gradient_norm > 0.0
    assert diagnostics.actor.duration_head_gradient_norm > 0.0
    assert diagnostics.actor.clipped_gradient_norm <= 1.0e-5 * (1.0 + 1.0e-12)
    assert diagnostics.critic.clipped_gradient_norm <= 1.0e-5 * (1.0 + 1.0e-12)
    assert policy.checksum() != actor_before
    assert critic.checksum() != critic_before
    assert len(rollout) == 0
    assert rollout.total_consumed == 4


def test_duration_aware_gae_uses_gamma_fast_to_selected_duration_power():
    rollout = OnPolicyRolloutBuffer()
    dummy = {
        "features": np.zeros(2),
        "fa_embeddings": np.zeros((1, 1)),
        "raw_position_latent": np.zeros((1, 1)),
        "current_feasible_positions_normalized": np.zeros((1, 1)),
        "executed_target_normalized": np.zeros((1, 1)),
        "stay_action": 0,
        "duration_action": 2,
        "duration_index": 0,
        "action_log_probability": -1.0,
        "policy_entropy": 1.0,
        "value_estimate": 0.0,
        "next_value_estimate": 0.0,
        "episode_index": 0,
    }
    rollout.append(
        {
            **dummy,
            "reward": 1.0,
            "terminated": False,
            "truncated": False,
            "selected_duration": 2,
            "global_step": 0,
        }
    )
    rollout.append(
        {
            **dummy,
            "reward": 3.0,
            "terminated": True,
            "truncated": False,
            "selected_duration": 4,
            "global_step": 1,
        }
    )
    returns, advantages = rollout.smdp_returns_and_advantages(0.9)
    np.testing.assert_allclose(returns, [1.0 + 0.9**2 * 3.0, 3.0])
    np.testing.assert_array_equal(advantages, returns)


def test_terminated_and_truncated_have_distinct_bootstrap_semantics():
    base = {
        "features": np.zeros(2),
        "fa_embeddings": np.zeros((1, 1)),
        "raw_position_latent": np.zeros((1, 1)),
        "current_feasible_positions_normalized": np.zeros((1, 1)),
        "executed_target_normalized": np.zeros((1, 1)),
        "stay_action": 0,
        "duration_action": 2,
        "duration_index": 0,
        "action_log_probability": -1.0,
        "policy_entropy": 1.0,
        "reward": 1.0,
        "value_estimate": 0.5,
        "next_value_estimate": 2.0,
        "selected_duration": 2,
        "episode_index": 0,
        "global_step": 0,
    }
    truncated = OnPolicyRolloutBuffer(
        [{**base, "terminated": False, "truncated": True}]
    )
    terminated = OnPolicyRolloutBuffer(
        [{**base, "terminated": True, "truncated": False}]
    )

    truncated_result = truncated.duration_aware_gae(0.9, 0.8)
    terminated_result = terminated.duration_aware_gae(0.9, 0.8)

    np.testing.assert_allclose(truncated_result[0], [1.0 + 0.9**2 * 2.0])
    np.testing.assert_allclose(truncated_result[3], [2.0])
    np.testing.assert_allclose(terminated_result[0], [1.0])
    np.testing.assert_allclose(terminated_result[3], [0.0])
    assert truncated_result[4] is True
    assert terminated_result[4] is True


def test_duration_aware_gae_matches_analytical_rollout_and_normalizes_actor_signal():
    common = {
        "features": np.zeros(2),
        "fa_embeddings": np.zeros((1, 1)),
        "raw_position_latent": np.zeros((1, 1)),
        "current_feasible_positions_normalized": np.zeros((1, 1)),
        "executed_target_normalized": np.zeros((1, 1)),
        "stay_action": 0,
        "duration_action": 2,
        "duration_index": 0,
        "action_log_probability": -1.0,
        "policy_entropy": 1.0,
        "episode_index": 0,
        "truncated": False,
    }
    rollout = OnPolicyRolloutBuffer(
        [
            {
                **common,
                "reward": 1.0,
                "value_estimate": 0.5,
                "next_value_estimate": 0.7,
                "terminated": False,
                "selected_duration": 2,
                "global_step": 0,
            },
            {
                **common,
                "reward": 3.0,
                "value_estimate": 0.7,
                "next_value_estimate": 9.0,
                "terminated": True,
                "selected_duration": 4,
                "global_step": 1,
            },
        ]
    )

    returns, raw_advantages, normalized, bootstrap, fallback = (
        rollout.duration_aware_gae(0.9, 0.8)
    )
    expected_last_advantage = 3.0 - 0.7
    expected_first_delta = 1.0 + 0.9**2 * 0.7 - 0.5
    expected_first_advantage = (
        expected_first_delta + 0.9**2 * 0.8 * expected_last_advantage
    )
    np.testing.assert_allclose(
        raw_advantages, [expected_first_advantage, expected_last_advantage]
    )
    np.testing.assert_allclose(
        returns, [expected_first_advantage + 0.5, 3.0]
    )
    np.testing.assert_allclose(bootstrap, [0.7, 0.0])
    assert fallback is False
    assert np.all(np.isfinite(normalized))
    assert np.mean(normalized) == pytest.approx(0.0, abs=1.0e-12)
    assert np.std(normalized) == pytest.approx(1.0, rel=1.0e-7)
    assert not np.allclose(returns, normalized)


def test_sample_log_probability_matches_exact_behavior_distribution():
    config = _mini_continuous_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config,
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        random_seed=51,
    )
    sample = policy.sample_action(encoded, np.random.default_rng(52))
    evaluated_log_probability, evaluated_entropy = policy.evaluate_sample(encoded, sample)
    assert evaluated_log_probability == sample.log_probability
    assert evaluated_entropy == sample.entropy
    assert policy.action_schema()["epsilon_mixture"] is False


def test_position_log_probability_and_entropy_are_dimension_normalized():
    normalized_position_terms = []
    normalized_entropy_terms = []
    for num_fa in (2, 4):
        config = dataclasses.replace(
            _mini_continuous_config(),
            num_fa=num_fa,
            num_active_ports=num_fa * 2,
            max_moved_fas_per_epoch=num_fa,
            movement_speed=10.0,
            movement_power=0.001,
            hbf_fas_per_cluster=num_fa,
            hbf_num_rf_chains=1,
        )
        policy = ContinuousPlacementLayer1Policy(
            config, 3, 2, hidden_dim=8, random_seed=53
        )
        features = np.asarray([0.2, -0.1, 0.3])
        fa_embeddings = np.tile(np.asarray([[0.4, -0.2]]), (num_fa, 1))
        cache = policy._forward_cache(features, fa_embeddings)
        raw = cache["position_logits"][0] + policy.position_std_values()[None, :]
        with_position = policy._objective_log_probability_from_cache(
            cache, raw, 0, 0, 1.0
        )
        without_position = policy._objective_log_probability_from_cache(
            cache, raw, 0, 0, 0.0
        )
        normalized_position_terms.append(with_position - without_position)
        normalized_entropy_terms.append(
            policy._entropy_from_cache(cache, 0)
            - policy._entropy_from_cache(cache, 1)
        )

    np.testing.assert_allclose(
        normalized_position_terms[0], normalized_position_terms[1], atol=1.0e-12
    )
    np.testing.assert_allclose(
        normalized_entropy_terms[0], normalized_entropy_terms[1], atol=1.0e-12
    )


def test_replicating_fas_does_not_linearly_inflate_position_gradient_scale():
    gradient_norms = []
    log_std_norms = []
    for num_fa in (2, 4):
        config = dataclasses.replace(
            _mini_continuous_config(),
            num_fa=num_fa,
            num_active_ports=num_fa * 2,
            max_moved_fas_per_epoch=num_fa,
            movement_speed=10.0,
            movement_power=0.001,
            hbf_fas_per_cluster=num_fa,
            hbf_num_rf_chains=1,
        )
        policy = ContinuousPlacementLayer1Policy(
            config, 3, 2, hidden_dim=8, random_seed=54
        )
        features = np.asarray([0.2, -0.1, 0.3])
        fa_embeddings = np.tile(np.asarray([[0.4, -0.2]]), (num_fa, 1))
        output = policy.forward(features, fa_embeddings)
        transition = {
            "features": features,
            "fa_embeddings": fa_embeddings,
            "raw_position_latent": (
                output.position_logits[0] + policy.position_std_values()[None, :]
            ),
            "stay_action": 0,
            "duration_index": 0,
        }
        diagnostics = policy.actor_update(
            [transition],
            np.asarray([1.0]),
            learning_rate=1.0e-3,
            entropy_coef=0.0,
            grad_clip=1.0e9,
        )
        gradient_norms.append(diagnostics.position_head_gradient_norm)
        log_std_norms.append(diagnostics.position_log_std_gradient_norm)

    ratio = gradient_norms[1] / gradient_norms[0]
    assert ratio < 1.25
    np.testing.assert_allclose(log_std_norms[0], log_std_norms[1], atol=1.0e-12)


def test_position_branch_does_not_update_stay_duration_trunk():
    config = _mini_continuous_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
    policies = [
        ContinuousPlacementLayer1Policy(
            config,
            encoded.features.size,
            encoded.fa_embeddings.shape[1],
            random_seed=55,
        )
        for _ in range(2)
    ]
    output = policies[0].forward(encoded.features, encoded.fa_embeddings)
    transition = {
        "features": encoded.features.copy(),
        "fa_embeddings": encoded.fa_embeddings.copy(),
        "raw_position_latent": output.position_logits[0] + 0.1,
        "stay_action": 0,
        "duration_index": 0,
    }
    for policy, beta_position in zip(policies, (0.0, 1.0), strict=True):
        policy.actor_update(
            [transition],
            np.asarray([1.0]),
            learning_rate=1.0e-3,
            entropy_coef=0.0,
            grad_clip=1.0e9,
            beta_position=beta_position,
        )

    for name in (
        "stay_duration_weight",
        "stay_duration_bias",
        "stay_weight",
        "stay_bias",
        "duration_weight",
        "duration_bias",
    ):
        np.testing.assert_array_equal(
            policies[0]._params[name], policies[1]._params[name]
        )
    assert not np.array_equal(
        policies[0]._params["position_bias"],
        policies[1]._params["position_bias"],
    )


def test_repeated_synthetic_update_is_deterministic():
    config = _mini_continuous_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
    outcomes = []
    for _ in range(2):
        policy = ContinuousPlacementLayer1Policy(
            config,
            encoded.features.size,
            encoded.fa_embeddings.shape[1],
            random_seed=61,
        )
        critic = ContinuousValueCritic(
            encoded.features.size,
            encoded.fa_embeddings.shape[1],
            num_fa=config.num_fa,
            random_seed=62,
        )
        diagnostics = update_actor_critic(
            policy,
            critic,
            _synthetic_rollout(policy, critic, encoded),
            gamma_fast=0.9,
            actor_learning_rate=1.0e-3,
            critic_learning_rate=1.0e-3,
            entropy_coef=1.0e-3,
            grad_clip=1.0,
        )
        outcomes.append(
            (
                policy.checksum(),
                critic.checksum(),
                diagnostics.actor.actor_loss,
                diagnostics.critic.critic_loss,
            )
        )
    assert outcomes[0] == outcomes[1]


def test_scenario9_offset_is_fixed_seed_deterministic_warmup():
    config = _mini_continuous_config()
    manual = make_scenario9_offset_env(config, 0, trajectory_warmup_duration=2)
    initial_positions = manual.current_positions_meters.copy()
    manual.step_top(
        ContinuousPlacementTopAction(True, np.zeros((2, 2)), 2)
    )
    offset = make_scenario9_offset_env(config, 1, trajectory_warmup_duration=2)
    np.testing.assert_array_equal(offset.current_positions_meters, initial_positions)
    np.testing.assert_array_equal(offset.queue_lengths, manual.queue_lengths)
    np.testing.assert_array_equal(offset.user_positions, manual.user_positions)
    np.testing.assert_array_equal(offset.object_positions, manual.object_positions)
    assert offset.traffic_rng.bit_generator.state == manual.traffic_rng.bit_generator.state
    assert offset.scene_rng.bit_generator.state == manual.scene_rng.bit_generator.state
    assert validate_disjoint_offsets((0, 4), (2, 6)) == ((0, 4), (2, 6))
    with pytest.raises(ValueError, match="overlap"):
        validate_disjoint_offsets((0, 2), (2, 4))


def test_continuous_switching_normalization_has_one_actuator_per_fa():
    continuous = load_continuous_stage1_config()
    time_ref, energy_ref = switching_normalization_references(continuous)
    track = continuous.fa_length_lambda * continuous.wavelength
    expected_time = track / np.min(continuous.movement_speed)
    expected_energy = np.sum(
        continuous.movement_power / continuous.movement_speed
    ) * track
    assert time_ref == pytest.approx(expected_time)
    assert energy_ref == pytest.approx(expected_energy)

    discrete = load_config("configs/nearfield_wideband_training_32rf.yaml")
    _, discrete_energy_ref = switching_normalization_references(discrete)
    discrete_track = discrete.fa_length_lambda * discrete.wavelength
    expected_discrete = (
        np.sum(discrete.movement_power / discrete.movement_speed)
        * discrete.num_active_ports_per_fa
        * discrete_track
    )
    assert discrete_energy_ref == pytest.approx(expected_discrete)


def test_reward_components_reconcile_and_matched_smoke_restores_snapshot():
    config = _mini_continuous_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    encoder = PermutationAwareTopStateEncoder(config)
    encoded = encoder.encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config, encoded.features.size, encoded.fa_embeddings.shape[1], random_seed=71
    )
    identity = heuristic_layer2_checksum(env.scheduler, config)
    rows, authoritative_steps = run_matched_smoke(
        env, encoder, policy, identity, sequential_steps=1
    )
    assert authoritative_steps == 2
    assert [row["smoke_phase"] for row in rows] == [
        "matched_stay_counterfactual",
        "matched_move",
        "sequential_continuity",
    ]
    assert rows[1]["matched_predecision_state_identical"]
    for row in rows:
        assert row["total_reward"] == pytest.approx(
            row["reward_component_sum"], rel=0.0, abs=1.0e-10
        )
        assert row["raw_reward_breakdown"]


def test_matched_probe_restores_snapshot_and_rng_for_every_candidate():
    config = _mini_continuous_config()
    env = make_scenario9_offset_env(config, 0, trajectory_warmup_duration=2)
    encoder = PermutationAwareTopStateEncoder(config)
    encoded = encoder.encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config, encoded.features.size, encoded.fa_embeddings.shape[1], random_seed=81
    )
    rows = evaluate_matched_snapshot(
        env,
        encoder,
        policy,
        np.random.default_rng(82),
        snapshot_id=0,
        trajectory_offset=0,
        layer2_identity=heuristic_layer2_checksum(env.scheduler, config),
    )
    assert len(rows) == 8
    assert all(row["snapshot_identity"] for row in rows)
    assert all(row["rng_state_identity"] for row in rows)
    assert all(row["layer2_state_identity"] for row in rows)
    assert all(row["comparison_valid"] for row in rows)


def test_stay_masks_position_mean_and_log_std_but_move_updates_them():
    config = _mini_continuous_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())

    stay_policy = ContinuousPlacementLayer1Policy(
        config, encoded.features.size, encoded.fa_embeddings.shape[1], random_seed=91
    )
    stay_output = stay_policy.forward(encoded.features, encoded.fa_embeddings)
    stay_transition = {
        "features": encoded.features.copy(),
        "fa_embeddings": encoded.fa_embeddings.copy(),
        "raw_position_latent": stay_output.position_logits[0] + 0.1,
        "stay_action": 1,
        "duration_index": 0,
    }
    position_before = {
        name: stay_policy._params[name].copy()
        for name in ("position_weight", "position_bias", "position_log_std")
    }
    stay_diagnostics = stay_policy.actor_update(
        [stay_transition],
        np.asarray([1.0]),
        learning_rate=1.0e-3,
        entropy_coef=1.0e-3,
        grad_clip=10.0,
    )
    assert stay_diagnostics.position_head_gradient_norm == 0.0
    assert stay_diagnostics.position_log_std_gradient_norm == 0.0
    assert np.isfinite(stay_diagnostics.stay_head_gradient_norm)
    assert np.isfinite(stay_diagnostics.duration_head_gradient_norm)
    assert stay_diagnostics.stay_head_gradient_norm > 0.0
    assert stay_diagnostics.duration_head_gradient_norm > 0.0
    for name, expected in position_before.items():
        np.testing.assert_array_equal(stay_policy._params[name], expected)

    move_policy = ContinuousPlacementLayer1Policy(
        config, encoded.features.size, encoded.fa_embeddings.shape[1], random_seed=91
    )
    move_output = move_policy.forward(encoded.features, encoded.fa_embeddings)
    move_transition = {
        **stay_transition,
        "raw_position_latent": move_output.position_logits[0] + 0.1,
        "stay_action": 0,
    }
    move_diagnostics = move_policy.actor_update(
        [move_transition],
        np.asarray([1.0]),
        learning_rate=1.0e-3,
        entropy_coef=1.0e-3,
        grad_clip=10.0,
    )
    assert move_diagnostics.position_head_gradient_norm > 0.0
    assert move_diagnostics.position_log_std_gradient_norm > 0.0
    assert move_diagnostics.gradients_finite


def test_exact_positions_and_gaps_are_in_actor_and_ordered_critic_observations():
    config = load_continuous_stage1_config()
    positions = continuous_initial_placement("compact_center", config)
    embeddings = continuous_position_embeddings(positions, config)
    normalized = positions / (config.fa_length_lambda * config.wavelength)
    assert embeddings.shape == (config.num_fa, 7 + 4 + 3)
    np.testing.assert_array_equal(embeddings[:, 7:11], normalized)
    np.testing.assert_array_equal(embeddings[:, 11:14], np.diff(normalized, axis=1))

    mini = _mini_continuous_config()
    env = make_stage1_env(mini, make_stage1_scenario(mini, SCENARIO9_SEED))
    state = env.get_top_state()
    left = continuous_initial_placement("compact_left", mini)[0]
    full = continuous_initial_placement("full_aperture_uniform", mini)[0]
    placement_a = np.stack([left, full])
    placement_b = np.stack([full, left])
    state_a = dict(state)
    state_b = dict(state)
    state_a["current_positions_meters"] = placement_a
    state_b["current_positions_meters"] = placement_b
    encoder = PermutationAwareTopStateEncoder(mini)
    encoded_a = encoder.encode(state_a)
    encoded_b = encoder.encode(state_b)
    np.testing.assert_array_equal(encoded_a.features, encoded_b.features)
    assert not np.array_equal(encoded_a.fa_embeddings, encoded_b.fa_embeddings)

    actor = ContinuousPlacementLayer1Policy(
        mini,
        encoded_a.features.size,
        encoded_a.fa_embeddings.shape[1],
        random_seed=92,
    )
    critic = ContinuousValueCritic(
        encoded_a.features.size,
        encoded_a.fa_embeddings.shape[1],
        num_fa=mini.num_fa,
        random_seed=93,
    )
    actor_cache = actor._forward_cache(encoded_a.features, encoded_a.fa_embeddings)
    actor_cache_b = actor._forward_cache(
        encoded_b.features, encoded_b.fa_embeddings
    )
    critic_cache_a = critic._forward_cache(
        encoded_a.features, encoded_a.fa_embeddings
    )
    critic_cache_b = critic._forward_cache(
        encoded_b.features, encoded_b.fa_embeddings
    )
    np.testing.assert_array_equal(
        actor_cache["fa_embeddings"][0], encoded_a.fa_embeddings
    )
    np.testing.assert_array_equal(
        critic_cache_a["critic_input"][0, -encoded_a.fa_embeddings.size :],
        encoded_a.fa_embeddings.reshape(-1),
    )
    assert not np.array_equal(
        critic_cache_a["critic_input"], critic_cache_b["critic_input"]
    )
    assert actor_cache["stay_logits"][0] != actor_cache_b["stay_logits"][0]
    assert not np.array_equal(
        actor_cache["duration_logits"], actor_cache_b["duration_logits"]
    )
    assert critic_cache_a["value"][0] != critic_cache_b["value"][0]
    schema = critic.observation_schema()
    assert schema["fa_aggregation"] == "none_ordered_flatten"
    assert schema["full_complex_csi"] is False
    assert schema["fd_hbf_gap"] is False


@pytest.mark.parametrize("mode", CONTINUOUS_INITIAL_PLACEMENT_MODES)
def test_zero_residual_and_untrained_greedy_reconstruct_exact_current(mode: str):
    config = _mini_continuous_config()
    current = continuous_initial_placement(mode, config)
    normalized = current_centered_residual_target(
        current,
        np.zeros_like(current),
        config,
        radius_wavelengths=1.0,
    )
    np.testing.assert_array_equal(
        normalized_to_continuous_positions(normalized, config), current
    )
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    env.current_positions_meters = current.copy()
    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config, encoded.features.size, encoded.fa_embeddings.shape[1], random_seed=94
    )
    greedy = policy.greedy_action(encoded)
    np.testing.assert_array_equal(
        normalized_to_continuous_positions(
            greedy.target_positions_normalized, config
        ),
        current,
    )


@pytest.mark.parametrize("radius_wavelengths", [0.25, 1.0, 4.0])
def test_residual_mapping_is_bounded_valid_and_not_quantized(radius_wavelengths: float):
    config = load_continuous_stage1_config()
    current = continuous_initial_placement("compact_center", config)
    latent = np.sin(np.arange(current.size, dtype=float).reshape(current.shape) * 0.37)
    normalized = current_centered_residual_target(
        current,
        latent,
        config,
        radius_wavelengths=radius_wavelengths,
    )
    target = normalized_to_continuous_positions(normalized, config)
    validate_continuous_positions(target, config)
    assert np.max(np.abs(target - current)) <= (
        radius_wavelengths * config.wavelength + 1.0e-12
    )
    assert np.all(
        np.diff(target, axis=1)
        >= config.minimum_port_spacing_wavelengths * config.wavelength
        - 1.0e-12
    )
    assert np.unique(np.round(target / config.wavelength, 9)).size > 32


def test_trainable_log_std_is_bounded_saved_and_reproduces_next_sample(tmp_path: Path):
    config = _mini_continuous_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config,
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        position_log_std_min=-2.0,
        position_log_std_max=-0.5,
        random_seed=95,
    )
    for _ in range(5):
        output = policy.forward(encoded.features, encoded.fa_embeddings)
        std = policy.position_std_values()[None, :]
        transition = {
            "features": encoded.features.copy(),
            "fa_embeddings": encoded.fa_embeddings.copy(),
            "raw_position_latent": output.position_logits[0] + 3.0 * std,
            "stay_action": 0,
            "duration_index": 0,
        }
        diagnostics = policy.actor_update(
            [transition],
            np.asarray([10.0]),
            learning_rate=1.0,
            entropy_coef=0.0,
            grad_clip=100.0,
        )
        assert diagnostics.gradients_finite
    log_std = np.log(policy.position_std_values())
    assert np.all(log_std >= -2.0)
    assert np.all(log_std <= -0.5)
    assert np.any(np.isclose(log_std, -0.5))

    checkpoint = tmp_path / "actor.npz"
    policy.save(checkpoint)
    restored = ContinuousPlacementLayer1Policy(
        config,
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        position_log_std_min=-2.0,
        position_log_std_max=-0.5,
        random_seed=999,
    )
    restored.load(checkpoint)
    np.testing.assert_array_equal(
        restored.position_std_values(), policy.position_std_values()
    )
    first_rng = np.random.default_rng(96)
    second_rng = np.random.default_rng(96)
    expected = policy.sample_action(encoded, first_rng)
    actual = restored.sample_action(encoded, second_rng)
    np.testing.assert_array_equal(actual.raw_position_latent, expected.raw_position_latent)
    np.testing.assert_array_equal(
        actual.action.target_positions_normalized,
        expected.action.target_positions_normalized,
    )


def test_initial_placement_modes_are_exact_and_inherited_stale_is_recorded():
    config = load_continuous_stage1_config()
    expected = {
        "full_aperture_uniform": [0.0, 8.0, 16.0, 24.0],
        "compact_left": [0.0, 0.5, 1.0, 1.5],
        "compact_center": [11.25, 11.75, 12.25, 12.75],
    }
    for mode, row in expected.items():
        first = continuous_initial_placement(mode, config)
        second = continuous_initial_placement(mode, config)
        assert first.shape == (128, 4)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(first[0] / config.wavelength, row, atol=1.0e-14)
        validate_continuous_positions(first, config)

    mini = _mini_continuous_config()
    env = make_scenario9_offset_env(
        mini,
        1,
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_center",
        stale_warmup_steps=2,
    )
    np.testing.assert_array_equal(
        env.current_positions_meters,
        continuous_initial_placement("compact_center", mini),
    )
    metadata = env.continuous_initialization_metadata
    assert metadata["mode"] == "inherited_stale"
    assert metadata["source_placement_mode"] == "compact_center"
    assert metadata["inherited_stale_warmup_steps"] == 2
    assert metadata["trajectory_offset_warmup_steps"] == 1
    assert metadata["warmup_duration_fast_intervals"] == 2
    assert metadata["scenario_seed"] == SCENARIO9_SEED
    assert metadata["warmup_elapsed_time_seconds"] == pytest.approx(
        3 * 2 * (mini.pilot_time + mini.data_time)
    )


def test_state_combination_hashes_keep_train_and_validation_disjoint():
    train = build_state_combinations((0, 4), CONTINUOUS_INITIAL_PLACEMENT_MODES)
    validation = build_state_combinations((2, 6), CONTINUOUS_INITIAL_PLACEMENT_MODES)
    train_keys = {
        (row["trajectory_offset_slow_steps"], row["initial_placement_mode"])
        for row in train
    }
    validation_keys = {
        (row["trajectory_offset_slow_steps"], row["initial_placement_mode"])
        for row in validation
    }
    assert train_keys.isdisjoint(validation_keys)
    assert state_combinations_hash(train) == state_combinations_hash(train)
    assert state_combinations_hash(train) != state_combinations_hash(validation)


def test_heldout_evaluator_forks_identical_rng_then_runs_continuous_trajectories():
    config = _mini_continuous_config()
    env = make_stage1_env(config, make_stage1_scenario(config, SCENARIO9_SEED))
    encoder = PermutationAwareTopStateEncoder(config)
    encoded = encoder.encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config, encoded.features.size, encoded.fa_embeddings.shape[1], random_seed=97
    )
    policy._params["stay_bias"][0] = -100.0
    policy._params["position_bias"][:] = 0.2
    snapshot = env.get_full_snapshot()
    identity = heuristic_layer2_checksum(env.scheduler, config)
    trained = _run_branch(
        env,
        snapshot,
        encoder,
        policy,
        identity,
        branch="trained_greedy",
        steps=2,
    )
    stay = _run_branch(
        env,
        snapshot,
        encoder,
        policy,
        identity,
        branch="always_stay",
        steps=2,
    )
    assert len(trained) == len(stay) == 2
    assert all(not row["stay"] for row in trained)
    assert all(row["stay"] for row in stay)
    assert all(row["scientifically_valid"] for row in trained + stay)
    assert (
        trained[0]["branch_initial_snapshot_hash"]
        == stay[0]["branch_initial_snapshot_hash"]
    )
    assert trained[1]["target_position_mean_m"] != trained[0][
        "target_position_mean_m"
    ]
    for row in trained + stay:
        assert 0.0 <= row["stay_probability"] <= 1.0
        assert row["stay_probability_margin"] == pytest.approx(
            abs(row["stay_probability"] - 0.5)
        )
        assert len(row["duration_logits"]) == len(config.top_duration_choices)
        assert len(row["duration_probabilities"]) == len(
            config.top_duration_choices
        )
        assert np.sum(row["duration_probabilities"]) == pytest.approx(1.0)
        assert row["maximum_greedy_displacement_m"] >= 0.0
        assert row["median_greedy_displacement_m"] >= 0.0
        assert 0.0 <= row["moved_FA_fraction"] <= 1.0
        assert 0.0 <= row["moved_element_fraction"] <= 1.0


def test_state_class_labels_and_gate_f_are_measured_not_hard_coded():
    stay_rows = _state_class_rows(
        "compact_left", [-1.0] * 10
    )
    movement_rows = _state_class_rows(
        "full_aperture_uniform", [2.0, 1.0] + [-1.0] * 8
    )
    neutral_rows = _state_class_rows(
        "compact_center", [0.0] * 10
    )
    stay = classify_state_class_rows(stay_rows, numerical_tolerance=1.0e-10)
    movement = classify_state_class_rows(
        movement_rows, numerical_tolerance=1.0e-10
    )
    assert stay["stay_favorable"]
    assert not stay["movement_rich"]
    assert movement["movement_rich"]
    assert not movement["stay_favorable"]
    assert movement["positive_move_count"] == 2
    assert movement["positive_current_centered_actor_candidate"]

    summary = summarize_state_class_probe(
        stay_rows + movement_rows + neutral_rows,
        _mini_continuous_config(),
    )
    assert summary["readiness_gate_E_movement_signal"]
    assert summary["readiness_gate_F_stay_signal"]
    assert summary["measured_stay_favorable_classes"] == ["compact_left"]
    assert summary["measured_movement_rich_classes"] == [
        "full_aperture_uniform"
    ]
    assert summary["state_class_labels_are_measured_not_named"]


def _state_class_rows(mode: str, deltas: list[float]) -> list[dict[str, object]]:
    candidate_types = (
        "actor_greedy_nonstay",
        "actor_stochastic_small",
        "actor_stochastic_medium",
        "actor_stochastic_large",
        "deterministic_0",
        "deterministic_1",
        "deterministic_2",
        "deterministic_3",
        "deterministic_4",
        "deterministic_5",
    )
    rows = []
    for candidate_type, delta in zip(candidate_types, deltas, strict=True):
        rows.append(
            {
                "comparison_valid": True,
                "initial_placement_mode": mode,
                "candidate_type": candidate_type,
                "delta_reward": float(delta),
                "reward_reconciliation_error": 0.0,
                "moved_element_count": 1,
                "maximum_displacement_wavelengths": 0.1,
                "left_clearance_wavelengths": 1.0,
                "right_clearance_wavelengths": 1.0,
                "communication_coverage_every_interval": True,
                "stay_communication_coverage_every_interval": True,
                "sensing_coverage_every_interval": True,
                "stay_sensing_coverage_every_interval": True,
                "communication_cap_every_interval": True,
                "sensing_cap_every_interval": True,
                "assigned_rho_cs_max": 0.2,
                "scheduler_active_correlation_threshold_by_interval": [0.3],
                "per_user_queue_before_by_interval_bits": [[2.0, 1.0]],
                "per_user_rb_counts_by_interval": [[2.0, 1.0]],
                "sensing_contribution_delta": 0.4 * float(delta),
                "rate_contribution_delta": 0.3 * float(delta),
                "queue_contribution_delta": 0.2 * float(delta),
                "switching_contribution_delta": 0.1 * float(delta),
            }
        )
    return rows


def _transition(encoded, sample, reward, value, next_value):
    return {
        "features": encoded.features.copy(),
        "fa_embeddings": encoded.fa_embeddings.copy(),
        "raw_position_latent": sample.raw_position_latent.copy(),
        "current_feasible_positions_normalized": (
            encoded.current_feasible_positions_normalized.copy()
        ),
        "executed_target_normalized": (
            sample.action.target_positions_normalized.copy()
        ),
        "stay_action": sample.stay_index,
        "duration_action": sample.action.duration,
        "duration_index": sample.duration_index,
        "action_log_probability": sample.log_probability,
        "policy_entropy": sample.entropy,
        "reward": float(reward),
        "value_estimate": float(value),
        "next_value_estimate": float(next_value),
        "terminated": True,
        "truncated": False,
        "selected_duration": sample.action.duration,
        "episode_index": 0,
        "global_step": 0,
    }


def _synthetic_rollout(policy, critic, encoded):
    output = policy.forward(encoded.features, encoded.fa_embeddings)
    value = critic.value(encoded)
    rollout = OnPolicyRolloutBuffer()
    rewards = (1.0, -0.25, 2.0, 0.5)
    stays = (0, 1, 0, 1)
    durations = (0, 1, 2, 3)
    for index, (reward, stay, duration_index) in enumerate(
        zip(rewards, stays, durations, strict=True)
    ):
        raw = output.position_logits[0] + (0.05 + 0.02 * index)
        rollout.append(
            {
                "features": encoded.features.copy(),
                "fa_embeddings": encoded.fa_embeddings.copy(),
                "raw_position_latent": raw,
                "current_feasible_positions_normalized": (
                    encoded.current_feasible_positions_normalized.copy()
                ),
                "executed_target_normalized": (
                    encoded.current_feasible_positions_normalized.copy()
                ),
                "stay_action": stay,
                "duration_action": policy.duration_choices[duration_index],
                "duration_index": duration_index,
                "action_log_probability": -1.0 - index,
                "policy_entropy": 1.0,
                "reward": reward,
                "value_estimate": value,
                "next_value_estimate": 0.0,
                "terminated": index == 3,
                "truncated": False,
                "selected_duration": policy.duration_choices[duration_index],
                "episode_index": 0,
                "global_step": index,
            }
        )
    return rollout


def _mini_continuous_config():
    base = load_continuous_stage1_config()
    return dataclasses.replace(
        base,
        num_rb=2,
        num_users=1,
        num_objects=1,
        num_fa=2,
        num_active_ports_per_fa=2,
        num_active_ports=4,
        num_rf_chains=1,
        rb_frequencies=np.asarray([27.95e9, 28.05e9]),
        total_bandwidth=200.0e6,
        rb_bandwidth=100.0e6,
        fa_length_lambda=4.0,
        movement_speed=10.0,
        movement_power=0.001,
        noise_power_comm=1.0e-9,
        noise_power_sensing=1.0e-9,
        traffic_arrival_lambda=600.0,
        initial_queue_bits=100_000.0,
        scientific_rate_min=10_000_000.0,
        g_max=1,
        u_max=1,
        num_scene_scatterers=0,
        comm_paths_per_link=1,
        sensing_paths_per_link=1,
        max_moved_fas_per_epoch=2,
        max_moved_active_ports_per_fa=2,
        reduced_fd_max_dimension=2,
        hbf_fas_per_cluster=2,
        hbf_rf_chains_per_cluster=1,
        hbf_num_rf_chains=1,
        hbf_elements_per_ttd=2,
    )
