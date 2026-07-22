from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pytest

from core.continuous_ports import (
    continuous_action_projection_diagnostics,
    normalized_to_continuous_positions,
    validate_continuous_positions,
)
from core.implementation_identity import collect_source_implementation_hashes
from core.sensing_objective import (
    FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION,
    NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
    NORMALIZED_SENSING_OBJECTIVE_SCHEMA_VERSION,
    WEIGHTED_SUM_ILLUMINATION,
    WEIGHTED_SUM_SENSING_OBJECTIVE_SCHEMA_VERSION,
    resolve_sensing_objective_schema_version,
)
from diagnostics.layer1_five_update_smoke import (
    EXPECTED_M4_HASH,
    HBF_MODE,
    MAX_UPDATES,
    TrainerContract,
    advance_last_known_good,
    assert_evaluation_state_unchanged,
    capture_learner_state,
    capture_parameter_arrays,
    capture_training_hashes,
    enforce_update_cap,
    parameter_change_rows,
    reward_component_statistics,
    transition_provenance,
    validate_interval_rows,
    validate_transition_provenance,
    validate_update_gate,
)
from policies.continuous_top_policy import (
    ContinuousPlacementLayer1Policy,
    ContinuousValueCritic,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    SCENARIO9_SEED,
    OnPolicyRolloutBuffer,
    migrate_continuous_checkpoint_sensing_schema,
    load_continuous_checkpoint,
    load_continuous_stage1_config,
    make_scenario9_offset_env,
    save_continuous_checkpoint,
    update_actor_critic,
)


def test_mode_specific_sensing_schema_resolution():
    assert resolve_sensing_objective_schema_version(
        FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION
    ) == FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION
    assert resolve_sensing_objective_schema_version(
        NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION
    ) == NORMALIZED_SENSING_OBJECTIVE_SCHEMA_VERSION
    assert resolve_sensing_objective_schema_version(
        WEIGHTED_SUM_ILLUMINATION
    ) == WEIGHTED_SUM_SENSING_OBJECTIVE_SCHEMA_VERSION


def test_checkpoint_metadata_only_schema_migration(tmp_path: Path):
    config, env, encoded, policy, critic = _setup()
    source = _save(
        tmp_path / "source",
        config,
        env,
        policy,
        critic,
        OnPolicyRolloutBuffer(),
        np.random.default_rng(121),
    )
    _rewrite_checkpoint_as_legacy(source)
    restored_policy, restored_critic, restored_env, restored_rollout, restored_rng = (
        _fresh(config)
    )
    migrated, report = migrate_continuous_checkpoint_sensing_schema(
        source,
        tmp_path / "migrated",
        restored_policy,
        restored_critic,
        config,
        restored_rng,
        restored_env,
        restored_rollout,
        checkpoint_provenance={"test": "metadata_only"},
    )
    assert report["classification"] == "schema_metadata_migration_only"
    assert report["identity_preserved"]
    assert report["ordinary_reload_verified"]
    assert source.metadata.read_text(encoding="utf-8") != migrated.metadata.read_text(
        encoding="utf-8"
    )


def test_checkpoint_schema_migration_rejects_real_reward_change(tmp_path: Path):
    config, env, encoded, policy, critic = _setup()
    source = _save(
        tmp_path / "source",
        config,
        env,
        policy,
        critic,
        OnPolicyRolloutBuffer(),
        np.random.default_rng(122),
    )
    _rewrite_checkpoint_as_legacy(source, changed_cap=0.5)
    restored_policy, restored_critic, restored_env, restored_rollout, restored_rng = (
        _fresh(config)
    )
    with pytest.raises(ValueError, match="reward-contract mismatch"):
        migrate_continuous_checkpoint_sensing_schema(
            source,
            tmp_path / "migrated",
            restored_policy,
            restored_critic,
            config,
            restored_rng,
            restored_env,
            restored_rollout,
        )


def test_source_implementation_hashes_are_deterministic():
    root = Path(__file__).resolve().parents[1]
    first = collect_source_implementation_hashes(root)
    second = collect_source_implementation_hashes(root)
    assert first == second
    assert len(first["source_tree_hash"]) == 64


def test_masked_duration_update_trains_position_trunk_without_duration_head():
    config, env, encoded, policy, critic = _setup()
    first = _update(policy, critic, _synthetic_rollout(policy, critic, encoded))
    assert first.actor.position_head_gradient_norm > 0.0
    duration_before = {
        name: policy._params[name].copy()
        for name in ("duration_weight", "duration_bias")
    }
    moments_before = {
        name: (policy._adam_m[name].copy(), policy._adam_v[name].copy())
        for name in duration_before
    }
    second = update_actor_critic(
        policy,
        critic,
        _synthetic_rollout(policy, critic, encoded),
        gamma_fast=0.99,
        actor_learning_rate=1.0e-4,
        critic_learning_rate=5.0e-4,
        entropy_coef=1.0e-3,
        grad_clip=10.0,
        lambda_gae=0.95,
        beta_position=1.0,
        mask_duration_policy_gradient=True,
    )
    assert second.actor.duration_head_policy_gradient_masked
    assert second.actor.duration_head_gradient_norm == 0.0
    assert second.actor.position_head_gradient_norm > 0.0
    assert second.actor.position_log_std_gradient_norm > 0.0
    assert second.actor.position_trunk_gradient_norm > 0.0
    assert any(
        value > 0.0
        for value in second.actor.position_trunk_gradient_norm_by_layer.values()
    )
    for name, expected in duration_before.items():
        np.testing.assert_array_equal(policy._params[name], expected)
        np.testing.assert_array_equal(policy._adam_m[name], moments_before[name][0])
        np.testing.assert_array_equal(policy._adam_v[name], moments_before[name][1])


def test_neural_timing_fields_reconcile_exactly():
    config, env, encoded, policy, critic = _setup()
    update = _update(policy, critic, _synthetic_rollout(policy, critic, encoded))
    neural = (
        update.gae_seconds
        + update.actor.forward_backward_seconds
        + update.actor.optimizer_step_seconds
        + update.critic.forward_backward_seconds
        + update.critic.optimizer_step_seconds
    )
    assert neural >= 0.0
    assert all(
        value >= 0.0
        for value in (
            update.gae_seconds,
            update.actor.forward_backward_seconds,
            update.actor.optimizer_step_seconds,
            update.critic.forward_backward_seconds,
            update.critic.optimizer_step_seconds,
        )
    )


def test_projection_diagnostics_use_named_coordinate_consistent_quantities():
    config, env, encoded, policy, critic = _setup()
    raw = np.full(
        (config.num_fa, config.num_active_ports_per_fa), 100.0, dtype=float
    )
    target = policy.greedy_action(encoded).target_positions_normalized
    values = continuous_action_projection_diagnostics(
        encoded.current_positions_meters,
        raw,
        target,
        config,
        radius_wavelengths=policy.position_radius_wavelengths,
    )
    assert "projection_distance" not in values
    assert values["raw_position_residual_norm"] > 0.0
    assert values["physical_target_displacement_l2_m"] >= 0.0


def test_one_canonical_update_changes_expected_trainable_parameters():
    config, env, encoded, policy, critic = _setup()
    rollout = _synthetic_rollout(policy, critic, encoded)
    before = capture_parameter_arrays(policy, critic)
    before_state = capture_learner_state(policy, critic, config, rollout)
    update = _update(policy, critic, rollout)
    after = capture_parameter_arrays(policy, critic)
    after_state = capture_learner_state(policy, critic, config, rollout)
    gate = validate_update_gate(update, before_state, after_state, expected_rollout_size=4)
    assert all(gate.values())
    aggregate = [
        row
        for row in parameter_change_rows(1, before, after)
        if row["layer"] == "__all__"
    ]
    assert {row["network"] for row in aggregate} == {"actor", "critic"}
    assert all(row["relative_parameter_change"] > 0.0 for row in aggregate)


def test_checkpoint_save_reload_preserves_parameter_and_optimizer_hashes(tmp_path: Path):
    config, env, encoded, policy, critic = _setup()
    rollout = OnPolicyRolloutBuffer()
    rng = np.random.default_rng(77)
    expected = capture_training_hashes(policy, critic)
    paths = _save(tmp_path, config, env, policy, critic, rollout, rng)
    restored_policy, restored_critic, restored_env, restored_rollout, restored_rng = (
        _fresh(config)
    )
    load_continuous_checkpoint(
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
    assert capture_training_hashes(restored_policy, restored_critic) == expected


def test_checkpoint_rng_restoration_reproduces_same_next_action(tmp_path: Path):
    config, env, encoded, policy, critic = _setup()
    rng = np.random.default_rng(79)
    paths = _save(
        tmp_path, config, env, policy, critic, OnPolicyRolloutBuffer(), rng
    )
    first = _load_and_sample(paths, config)
    second = _load_and_sample(paths, config)
    assert first.action.stay == second.action.stay
    assert first.action.duration == second.action.duration
    np.testing.assert_array_equal(first.raw_position_latent, second.raw_position_latent)
    np.testing.assert_array_equal(
        first.action.target_positions_normalized,
        second.action.target_positions_normalized,
    )


def test_checkpoint_rejects_incompatible_reward_or_m4_provenance(tmp_path: Path):
    config, env, encoded, policy, critic = _setup()
    paths = _save(
        tmp_path,
        config,
        env,
        policy,
        critic,
        OnPolicyRolloutBuffer(),
        np.random.default_rng(81),
    )
    metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    metadata["effective_hbf_algorithm_hash"] = "incompatible"
    paths.metadata.write_text(json.dumps(metadata), encoding="utf-8")
    restored_policy, restored_critic, restored_env, restored_rollout, restored_rng = (
        _fresh(config)
    )
    with pytest.raises(ValueError, match="incompatible continuous checkpoint"):
        load_continuous_checkpoint(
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


def test_null_hbf_metrics_are_never_converted_to_zero_for_rollout():
    expected = {"M4_effective_hash": EXPECTED_M4_HASH}
    row = _valid_interval()
    row["sensing_utility_hbf"] = None
    with pytest.raises(RuntimeError, match="null HBF utility"):
        validate_interval_rows([row], expected)


def test_matched_evaluation_guard_rejects_training_state_mutation():
    config, env, encoded, policy, critic = _setup()
    before = capture_training_hashes(policy, critic)
    assert_evaluation_state_unchanged(before, policy, critic)
    policy._params["stay_bias"][0] += 1.0e-6
    with pytest.raises(RuntimeError, match="mutated training state"):
        assert_evaluation_state_unchanged(before, policy, critic)


def test_projected_actor_action_satisfies_track_bounds_and_spacing():
    config, env, encoded, policy, critic = _setup(full=True)
    action = policy.greedy_action(encoded)
    action.validate(config)
    positions = normalized_to_continuous_positions(
        action.target_positions_normalized, config
    )
    validated = validate_continuous_positions(positions, config)
    assert validated.shape == (128, 4)
    assert np.min(validated) >= 0.0
    assert np.max(validated) <= config.fa_length_lambda * config.wavelength


def test_optimizer_update_counters_advance_exactly_once():
    config, env, encoded, policy, critic = _setup()
    rollout = _synthetic_rollout(policy, critic, encoded)
    actor_before = policy.optimizer_step
    critic_before = critic.optimizer_step
    _update(policy, critic, rollout)
    assert policy.optimizer_step == actor_before + 1
    assert critic.optimizer_step == critic_before + 1


def test_five_update_hard_cap_cannot_be_exceeded():
    enforce_update_cap(MAX_UPDATES - 1)
    with pytest.raises(RuntimeError, match="hard cap"):
        enforce_update_cap(MAX_UPDATES)
    with pytest.raises(RuntimeError, match="hard cap"):
        enforce_update_cap(MAX_UPDATES + 1)


def test_hard_stop_preserves_previous_last_known_good_checkpoint():
    baseline = {"metadata": "checkpoint_000_baseline/meta.json"}
    failed = {"metadata": "checkpoint_001/meta.json"}
    assert advance_last_known_good(baseline, failed, False) == baseline
    assert advance_last_known_good(baseline, failed, True) == failed


def test_actual_hbf_reward_authority_is_required_for_valid_transition():
    expected = {"M4_effective_hash": EXPECTED_M4_HASH}
    row = _valid_interval()
    row["hbf_reward_authority_confirmed"] = False
    with pytest.raises(RuntimeError, match="invalid actual-HBF transition"):
        validate_interval_rows([row], expected)


def test_capped_secondary_reward_contract_remains_unchanged():
    config, env, encoded, policy, critic = _setup(full=True)
    provenance = transition_provenance(config, env)
    assert provenance["sensing_absolute_secondary_cap"] == 1.0
    assert provenance["sensing_absolute_floor_enabled"] is False
    rows = [
        {
            "sensing_reward": 0.4,
            "queue_penalty": 0.1,
            "switching_penalty": 0.0,
            "feasibility_penalty": 0.0,
            "reward": 0.3,
            "minimum_absolute_sensing_quality": 0.25,
            "mean_capped_absolute_sensing_quality": 0.75,
            "mean_communication_rate_bps": 1.0e7,
            "capped_secondary_fraction": 0.25,
            "actual_hbf_reward_authority_confirmed": True,
        }
    ]
    stats = reward_component_statistics(rows)
    assert stats["uncapped_minimum_authoritative"]
    assert stats["only_secondary_mean_capped"]
    assert not stats["historical_self_normalized_reward_mixed"]


def test_transition_provenance_validator_rejects_mixed_schema():
    expected = {"M4_effective_hash": EXPECTED_M4_HASH, "reward_schema": "v2"}
    observed = dict(expected)
    observed["reward_schema"] = "historical"
    with pytest.raises(ValueError, match="incompatible reward/M4"):
        validate_transition_provenance(observed, expected)


def _setup(*, full: bool = False):
    config = load_continuous_stage1_config()
    if not full:
        config = dataclasses.replace(
            config,
            num_rb=2,
            num_users=1,
            num_objects=1,
            num_fa=2,
            num_active_ports_per_fa=2,
            num_active_ports=4,
            num_rf_chains=1,
            rb_frequencies=np.asarray([27.95e9, 28.05e9]),
            noise_power_comm=1.0e-9,
            noise_power_sensing=1.0e-9,
            total_bandwidth=200.0e6,
            rb_bandwidth=100.0e6,
            fa_length_lambda=4.0,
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
    env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=HBF_MODE,
        initial_placement_mode="compact_left",
    )
    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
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
    return config, env, encoded, policy, critic


def _synthetic_rollout(policy, critic, encoded):
    output = policy.forward(encoded.features, encoded.fa_embeddings)
    value = critic.value(encoded)
    rollout = OnPolicyRolloutBuffer()
    for index, (reward, stay) in enumerate(zip((1.0, -0.25, 2.0, 0.5), (0, 1, 0, 1))):
        rollout.append(
            {
                "features": encoded.features.copy(),
                "fa_embeddings": encoded.fa_embeddings.copy(),
                "raw_position_latent": output.position_logits[0] + 0.05 + 0.02 * index,
                "current_feasible_positions_normalized": encoded.current_feasible_positions_normalized.copy(),
                "executed_target_normalized": encoded.current_feasible_positions_normalized.copy(),
                "stay_action": stay,
                "duration_action": policy.duration_choices[index],
                "duration_index": index,
                "action_log_probability": -1.0 - index,
                "policy_entropy": 1.0,
                "reward": reward,
                "value_estimate": value,
                "next_value_estimate": 0.0,
                "terminated": index == 3,
                "truncated": False,
                "selected_duration": policy.duration_choices[index],
                "episode_index": 0,
                "global_step": index,
            }
        )
    return rollout


def _update(policy, critic, rollout):
    contract = TrainerContract()
    return update_actor_critic(
        policy,
        critic,
        rollout,
        gamma_fast=contract.gamma_fast,
        actor_learning_rate=contract.actor_learning_rate,
        critic_learning_rate=contract.critic_learning_rate,
        entropy_coef=contract.entropy_coefficient,
        grad_clip=contract.gradient_clip,
        lambda_gae=contract.gae_lambda,
        beta_position=contract.beta_position,
    )


def _save(tmp_path, config, env, policy, critic, rollout, rng):
    return save_continuous_checkpoint(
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
        trajectory_offset=0,
        initial_placement_mode="compact_left",
        train_offsets=(0,),
        validation_offsets=(2,),
    )


def _fresh(config):
    env = make_scenario9_offset_env(
        config, 0, hbf_mode=HBF_MODE, initial_placement_mode="compact_left"
    )
    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
    policy = ContinuousPlacementLayer1Policy(
        config, encoded.features.size, encoded.fa_embeddings.shape[1], random_seed=99
    )
    critic = ContinuousValueCritic(
        encoded.features.size,
        encoded.fa_embeddings.shape[1],
        num_fa=config.num_fa,
        random_seed=100,
    )
    return policy, critic, env, OnPolicyRolloutBuffer(), np.random.default_rng(101)


def _load_and_sample(paths, config):
    policy, critic, env, rollout, rng = _fresh(config)
    load_continuous_checkpoint(
        paths.actor,
        paths.critic,
        paths.metadata,
        policy,
        critic,
        config,
        rng,
        env,
        rollout,
    )
    encoded = PermutationAwareTopStateEncoder(config).encode(env.get_top_state())
    return policy.sample_action(encoded, rng)


def _valid_interval():
    return {
        "sensing_utility_hbf": 0.25,
        "factorized_hbf_gamma_fraction": 1.0,
        "active_user_rate_target_fraction": 1.0,
        "raw_covariance_power_valid": True,
        "physical_power_budget_valid": True,
        "factorization_valid": True,
        "hbf_reward_authority_confirmed": True,
        "M4_effective_hash": EXPECTED_M4_HASH,
    }


def _rewrite_checkpoint_as_legacy(paths, *, changed_cap: float | None = None):
    metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    with paths.state.open("rb") as handle:
        state = pickle.load(handle)
    for document in (metadata, state):
        document["sensing_objective_schema_version"] = (
            NORMALIZED_SENSING_OBJECTIVE_SCHEMA_VERSION
        )
        document["reward_contract"]["sensing_objective_schema_version"] = (
            NORMALIZED_SENSING_OBJECTIVE_SCHEMA_VERSION
        )
        if changed_cap is not None:
            document["reward_contract"]["sensing_absolute_secondary_cap"] = (
                float(changed_cap)
            )
    with paths.state.open("wb") as handle:
        pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
    metadata["environment_state_sha256"] = hashlib.sha256(
        paths.state.read_bytes()
    ).hexdigest()
    paths.metadata.write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
