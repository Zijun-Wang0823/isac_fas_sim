from __future__ import annotations

import dataclasses
from functools import partial
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.structured_top_action import structured_action_to_top_action
from policies.structured_top_action import sample_structured_local_move
from policies.structured_top_policy import StructuredLayer1Policy
from policies.top_state_encoder import (
    PermutationAwareTopStateEncoder,
    top_observation_normalization_schema,
)
from train.stage1_common import (
    DEFAULT_STAGE1_CONFIG,
    heuristic_layer2_checksum,
    load_stage1_checkpoint,
    load_stage1_resume_checkpoint,
    load_stage1_config,
    make_stage1_env,
    make_stage1_scenario,
    save_stage1_checkpoint,
)


make_stage1_env = partial(
    make_stage1_env,
    hbf_mode="fixed_direction_rank_one_communication_repair",
)
from train.train_hierarchical import build_subprocess_command
import train.train_layer1_frozen_heuristic as stage1


def _config():
    return load_stage1_config(DEFAULT_STAGE1_CONFIG, seed=101)


def _policy_fixture():
    config = _config()
    env = make_stage1_env(config, make_stage1_scenario(config, 901))
    encoder = PermutationAwareTopStateEncoder(config)
    features = encoder.encode(env.get_top_state()).features
    policy = StructuredLayer1Policy(
        config, features.size, hidden_dim=16, random_seed=902
    )
    return config, env, encoder, features, policy


def _exact_resume_state(env, rng, *, update: int = 1):
    return {
        "schema_version": "stage1_training_continuation_v1",
        "global_update_count": update,
        "next_episode_index": 0,
        "next_slow_step_index": update,
        "exploration_schedule_position": update,
        "entropy_schedule_position": update,
        "validation_schedule_position": 4,
        "rng_state": rng.bit_generator.state,
        "environment_continuation_state": env.get_continuation_state(),
        "training_rows": [{"update": row} for row in range(1, update + 1)],
        "validation_rows": [],
        "best_checkpoint_update": None,
        "phase": "pilot",
        "seed": 101,
        "episodes": 2,
        "steps_per_episode": 4,
        "target_updates": 8,
        "validation_every": 4,
        "validation_scenarios": 1,
    }


def test_stage1_fixed_config_and_traffic_are_exact():
    config = _config()

    assert (config.num_users, config.num_objects) == (10, 6)
    assert (config.num_fa, config.num_active_ports) == (128, 1024)
    assert config.num_rf_chains == config.hbf_num_rf_chains == 32
    assert config.hbf_architecture == "grouped_ttd"
    assert config.hbf_elements_per_ttd == 2
    assert config.scientific_gamma_min == 0.1
    assert np.all(config.scientific_rate_min == 10_000_000.0)
    assert np.all(config.traffic_arrival_lambda == 600.0)
    assert config.packet_size_bits == 12_000.0
    assert config.traffic_arrival_lambda[0] * config.packet_size_bits == 7.2e6
    assert np.all(config.movement_speed == 10.0)
    assert np.all(config.movement_power == 0.001)
    assert config.movement_power[0] / config.movement_speed[0] == pytest.approx(
        1.0e-4
    )
    assert config.reduced_fd_allow_power_lp_fallback is False


def test_layer1_subprocess_propagates_config_and_hbf_without_none():
    args = SimpleNamespace(
        seed=101,
        config=DEFAULT_STAGE1_CONFIG,
        solver_max_iters=None,
        use_hbf=None,
        hbf_mode="fixed_direction_rank_one_communication_repair",
    )
    command = build_subprocess_command(
        "train.train_layer1_frozen_heuristic",
        args,
        ["--phase", "all", "--use-hbf"],
        propagate_system_overrides=False,
    )
    rendered = " ".join(command)

    assert command.count("--config") == 1
    assert str(DEFAULT_STAGE1_CONFIG) in command
    assert command.count("--use-hbf") == 1
    assert command.count("--hbf-mode") == 1
    assert "None" not in rendered
    assert "--rate-min" not in command


def test_subprocess_propagates_explicit_original_movement_values():
    args = SimpleNamespace(
        seed=101,
        config=DEFAULT_STAGE1_CONFIG,
        solver_max_iters=None,
        use_hbf=True,
        hbf_mode="channel_aware",
        port_movement_speed=10.0,
        port_movement_power=0.001,
    )
    command = build_subprocess_command(
        "train.train_full_model", args, [], propagate_system_overrides=True
    )

    assert command[command.index("--port-movement-speed") + 1] == "10.0"
    assert command[command.index("--port-movement-power") + 1] == "0.001"
    assert command.count("--use-hbf") == 1
    assert command[command.index("--hbf-mode") + 1] == "channel_aware"


def test_stage1_environment_helper_has_no_implicit_m3_default():
    signature = inspect.signature(stage1.make_stage1_env)
    assert signature.parameters["hbf_mode"].default is inspect.Parameter.empty


def test_stage1_uses_only_frozen_heuristic_scheduler_with_hbf():
    config = _config()
    scheduler = HeuristicCSIAwareScheduler(config)
    before = heuristic_layer2_checksum(scheduler, config)
    env = make_stage1_env(config, make_stage1_scenario(config, 903), scheduler=scheduler)

    assert type(env.scheduler) is HeuristicCSIAwareScheduler
    assert env.use_hbf is True
    assert heuristic_layer2_checksum(scheduler, config) == before
    source = inspect.getsource(stage1)
    assert "NeuralScheduler" not in source
    assert "pretrain_scheduler" not in source
    assert ".supervised_update(" not in source


def test_structured_policy_sample_is_valid_and_log_probability_is_exact():
    config, env, _, features, policy = _policy_fixture()
    rng = np.random.default_rng(904)

    for _ in range(100):
        sample = policy.sample_action(
            features,
            env.previous_indices,
            rng,
            move_exploration_probability=0.3,
        )
        sample.action.validate(config)
        top_action = structured_action_to_top_action(
            env.previous_indices, sample.action, config
        )
        assert top_action.duration in config.top_duration_choices
        assert np.all((top_action.port_indices >= 0) & (top_action.port_indices < 96))
        assert all(np.unique(row).size == 8 for row in top_action.port_indices)
        assert sample.action.moved_fas.size <= 32
        assert all(slots.size <= 4 for slots in sample.action.moved_port_slots)
        assert all(
            int(delta) in config.top_move_deltas
            for deltas in sample.action.delta_ports
            for delta in deltas
        )
        recomputed = policy.log_probability(
            features,
            env.previous_indices,
            sample.action,
            move_exploration_probability=0.3,
        )
        assert recomputed == pytest.approx(sample.log_probability, abs=1.0e-12)


def test_structured_policy_duration_prior_keeps_all_choices_trainable():
    config, _, _, features, policy = _policy_fixture()
    logits = policy.forward(features).duration_logits

    assert logits.shape == (len(config.top_duration_choices),)
    assert np.all(np.isfinite(logits))
    assert np.argmax(logits) == 0
    assert policy.action_schema()["duration_choices"] == list(
        config.top_duration_choices
    )


def test_forced_structured_local_moves_never_convert_to_stay():
    config, env, _, _, _ = _policy_fixture()
    previous = env.previous_indices.copy()
    for seed in (101, 202, 303, 404):
        rng = np.random.default_rng(seed + 777)
        for _ in range(32):
            structured = sample_structured_local_move(
                previous, config, rng, force_move=True, duration=2
            )
            physical = structured_action_to_top_action(previous, structured, config)
            assert not np.array_equal(previous, physical.port_indices)


def test_normalized_layer1_state_is_bounded_reproducible_and_gap_blind():
    config, env, encoder, features, _ = _policy_fixture()
    repeated = encoder.encode(env.get_top_state()).features
    schema = top_observation_normalization_schema(config)

    assert np.array_equal(features, repeated)
    assert np.all(np.isfinite(features))
    assert np.min(features) >= -1.0
    assert np.max(features) <= 4.0
    assert schema["test_statistics_fitted"] is False
    assert schema["port_index_divisor"] == 95
    state = env.get_top_state()
    state["fd_hbf_gap"] = np.zeros(1)
    with pytest.raises(ValueError, match="Layer-2"):
        encoder.encode(state)


def test_checkpoint_reload_preserves_policy_logits_and_greedy_action(tmp_path: Path):
    config, env, _, features, policy = _policy_fixture()
    scheduler_hash = heuristic_layer2_checksum(env.scheduler, config)
    expected_logits = policy.forward(features)
    expected_action = structured_action_to_top_action(
        env.previous_indices, policy.greedy_action(features, env.previous_indices), config
    )
    model, metadata = save_stage1_checkpoint(
        tmp_path,
        policy,
        config,
        DEFAULT_STAGE1_CONFIG,
        np.random.default_rng(905),
        seed=101,
        update_count=7,
        best_validation_score=1.25,
        scheduler_checksum=scheduler_hash,
    )
    reloaded = StructuredLayer1Policy(
        config, features.size, hidden_dim=16, random_seed=999
    )
    loaded_metadata = load_stage1_checkpoint(
        model, metadata, reloaded, config, scheduler_hash
    )
    actual_logits = reloaded.forward(features)
    actual_action = structured_action_to_top_action(
        env.previous_indices,
        reloaded.greedy_action(features, env.previous_indices),
        config,
    )

    for name in (
        "gate_logits",
        "fa_logits",
        "slot_logits",
        "delta_logits",
        "duration_logits",
    ):
        assert np.array_equal(getattr(expected_logits, name), getattr(actual_logits, name))
    assert np.array_equal(expected_action.port_indices, actual_action.port_indices)
    assert expected_action.duration == actual_action.duration
    assert loaded_metadata["stage"] == "layer1_with_frozen_heuristic_layer2"
    assert loaded_metadata["normalization_schema"]["test_statistics_fitted"] is False


def test_exact_checkpoint_after_update_one_resumes_at_update_two(tmp_path: Path):
    config, env, _, features, policy = _policy_fixture()
    rng = np.random.default_rng(1905)
    scheduler_hash = heuristic_layer2_checksum(env.scheduler, config)
    state = _exact_resume_state(env, rng)
    model, metadata = save_stage1_checkpoint(
        tmp_path,
        policy,
        config,
        DEFAULT_STAGE1_CONFIG,
        rng,
        seed=101,
        update_count=1,
        best_validation_score=-1.0e300,
        scheduler_checksum=scheduler_hash,
        training_state=state,
    )
    reloaded = StructuredLayer1Policy(
        config, features.size, hidden_dim=16, random_seed=1906
    )

    loaded, restored, state_path = load_stage1_resume_checkpoint(
        model, metadata, reloaded, config, scheduler_hash
    )
    next_position = next(
        stage1._remaining_training_positions(
            2,
            4,
            8,
            start_episode=restored["next_episode_index"],
            start_slow_step=restored["next_slow_step_index"],
            completed_updates=restored["global_update_count"],
        )
    )

    assert next_position == (0, 1, 2)
    assert loaded["optimizer_state"] == {"type": "sgd", "step": 1}
    assert state_path.name == "layer1_update_00001.state.pkl"


def test_exact_checkpoint_restores_rng_next_action_identically(tmp_path: Path):
    config, env, _, features, policy = _policy_fixture()
    rng = np.random.default_rng(2905)
    rng.random(7)
    scheduler_hash = heuristic_layer2_checksum(env.scheduler, config)
    model, metadata = save_stage1_checkpoint(
        tmp_path,
        policy,
        config,
        DEFAULT_STAGE1_CONFIG,
        rng,
        seed=101,
        update_count=1,
        best_validation_score=-1.0e300,
        scheduler_checksum=scheduler_hash,
        training_state=_exact_resume_state(env, rng),
    )
    expected = policy.sample_action(
        features, env.previous_indices, rng, move_exploration_probability=0.4
    )
    reloaded = StructuredLayer1Policy(
        config, features.size, hidden_dim=16, random_seed=2906
    )
    loaded, _, _ = load_stage1_resume_checkpoint(
        model, metadata, reloaded, config, scheduler_hash
    )
    restored_rng = np.random.default_rng()
    restored_rng.bit_generator.state = loaded["rng_state"]
    actual = reloaded.sample_action(
        features,
        env.previous_indices,
        restored_rng,
        move_exploration_probability=0.4,
    )
    expected_top = structured_action_to_top_action(
        env.previous_indices, expected.action, config
    )
    actual_top = structured_action_to_top_action(
        env.previous_indices, actual.action, config
    )

    assert np.array_equal(actual_top.port_indices, expected_top.port_indices)
    assert actual_top.duration == expected_top.duration
    assert actual.log_probability == pytest.approx(expected.log_probability, abs=0.0)


def test_resume_csv_reconciliation_never_duplicates_completed_update(tmp_path: Path):
    csv_path = tmp_path / "training_metrics.csv"
    rows = [{"update": 1, "reward": 2.0}]
    stage1._append_csv_row(csv_path, rows[0])

    stage1._reconcile_csv(csv_path, rows, "update")
    stage1._reconcile_csv(csv_path, rows, "update")

    assert csv_path.read_text(encoding="utf-8").count("1,2.0") == 1


def test_exact_checkpoint_rejects_frozen_layer2_hash_mismatch(tmp_path: Path):
    config, env, _, features, policy = _policy_fixture()
    rng = np.random.default_rng(3905)
    scheduler_hash = heuristic_layer2_checksum(env.scheduler, config)
    model, metadata = save_stage1_checkpoint(
        tmp_path,
        policy,
        config,
        DEFAULT_STAGE1_CONFIG,
        rng,
        seed=101,
        update_count=1,
        best_validation_score=-1.0e300,
        scheduler_checksum=scheduler_hash,
        training_state=_exact_resume_state(env, rng),
    )
    reloaded = StructuredLayer1Policy(
        config, features.size, hidden_dim=16, random_seed=3906
    )

    with pytest.raises(ValueError, match="incompatible Stage-1 checkpoint"):
        load_stage1_resume_checkpoint(
            model, metadata, reloaded, config, "different-frozen-layer2-hash"
        )


def test_exact_checkpoint_rejects_config_hash_tampering(tmp_path: Path):
    config, env, _, features, policy = _policy_fixture()
    rng = np.random.default_rng(4905)
    scheduler_hash = heuristic_layer2_checksum(env.scheduler, config)
    model, metadata = save_stage1_checkpoint(
        tmp_path,
        policy,
        config,
        DEFAULT_STAGE1_CONFIG,
        rng,
        seed=101,
        update_count=1,
        best_validation_score=-1.0e300,
        scheduler_checksum=scheduler_hash,
        training_state=_exact_resume_state(env, rng),
    )
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    payload["config_hash"] = "tampered"
    metadata.write_text(json.dumps(payload), encoding="utf-8")
    reloaded = StructuredLayer1Policy(
        config, features.size, hidden_dim=16, random_seed=4906
    )

    with pytest.raises(ValueError, match="incompatible Stage-1 checkpoint"):
        load_stage1_resume_checkpoint(
            model, metadata, reloaded, config, scheduler_hash
        )


def test_protocol_continuation_state_restores_next_decision_inputs():
    config, env, _, _, _ = _policy_fixture()
    env.queue_lengths += np.arange(config.num_users)
    env.previous_realized_gap_summary[:] = 0.25
    expected = env.get_top_state()
    continuation = env.get_continuation_state()
    env.queue_lengths[:] = 0.0
    env.previous_indices[:] = 0

    env.restore_continuation_state(continuation)
    actual = env.get_top_state()

    for key in expected:
        assert np.array_equal(actual[key], expected[key])


def test_tiny_training_position_loop_reaches_target_and_does_not_stop_at_one():
    positions = list(stage1._remaining_training_positions(2, 3, 6))

    assert [row[2] for row in positions] == [1, 2, 3, 4, 5, 6]
    assert positions[-1] == (1, 2, 6)
    assert len(list(stage1._remaining_training_positions(1, 4, 1))) == 1


def test_pilot_launcher_is_detached_unbuffered_and_publishes_actual_pid():
    path = Path(
        "runs/layer1_heuristic_32rf/20260712_183213/pilot/run_pilot_resume.ps1"
    )
    if not path.is_file():
        pytest.skip("untracked historical pilot launcher is unavailable")
    launcher = path.read_text(encoding="utf-8")

    assert 'OMP_NUM_THREADS = "1"' in launcher
    assert 'MKL_NUM_THREADS = "1"' in launcher
    assert 'OPENBLAS_NUM_THREADS = "1"' in launcher
    assert '"-u"' in launcher
    assert "Start-Process" in launcher
    assert "-PassThru" in launcher
    assert "-WindowStyle Hidden" in launcher
    assert "pilot_stdout.log" in launcher
    assert "pilot_stderr.log" in launcher
    assert "pilot.pid" in launcher


def test_pilot_status_and_failure_traceback_writes_are_atomic(tmp_path: Path):
    status_path = tmp_path / "pilot_status.json"
    stage1._write_pilot_status(
        status_path,
        process_id=123,
        start_time="start",
        last_completed_update=1,
        target_update=200,
        current_episode=0,
        current_slow_step=1,
        latest_checkpoint="checkpoint.npz",
        config_hash_value="fixed",
        current_state="running",
    )
    stage1._record_runner_failure(tmp_path, "complete traceback")
    status = json.loads(status_path.read_text(encoding="utf-8"))

    assert status["last_completed_update"] == 1
    assert status["current_state"] == "failed"
    assert (tmp_path / "pilot_traceback.log").read_text(encoding="utf-8") == (
        "complete traceback"
    )
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize(
    ("field", "value"),
    (("movement_speed", 40.0), ("movement_power", 0.004)),
)
def test_checkpoint_rejects_incompatible_movement_config(
    tmp_path: Path, field: str, value: float
):
    config, env, _, features, policy = _policy_fixture()
    scheduler_hash = heuristic_layer2_checksum(env.scheduler, config)
    model, metadata = save_stage1_checkpoint(
        tmp_path,
        policy,
        config,
        DEFAULT_STAGE1_CONFIG,
        np.random.default_rng(907),
        seed=101,
        update_count=3,
        best_validation_score=0.0,
        scheduler_checksum=scheduler_hash,
    )
    raw = dataclasses.asdict(config)
    raw[field] = value
    incompatible = type(config).from_dict(raw)
    incompatible_scheduler = HeuristicCSIAwareScheduler(incompatible)
    reloaded = StructuredLayer1Policy(
        incompatible, features.size, hidden_dim=16, random_seed=908
    )

    with pytest.raises(ValueError, match="incompatible Stage-1 checkpoint"):
        load_stage1_checkpoint(
            model,
            metadata,
            reloaded,
            incompatible,
            heuristic_layer2_checksum(incompatible_scheduler, incompatible),
        )


def test_checkpoint_selection_and_validation_are_matched_by_construction():
    training_source = inspect.getsource(stage1.run_training)
    validation_source = inspect.getsource(stage1.matched_validation)
    scenario_source = inspect.getsource(stage1._evaluate_matched_validation_scenario)

    assert 'validation_row["trained_mean_top_reward"] > best_validation' in training_source
    assert "actual.reward" not in training_source.split("if validation", 1)[1].split(
        "print", 1
    )[0]
    assert "snapshot = base.get_full_snapshot()" in scenario_source
    assert "base.restore_full_snapshot(snapshot)" in scenario_source
    assert '"stay"' in scenario_source
    assert '"random"' in scenario_source
    assert '"trained"' in scenario_source
    assert "scenario_rows[scenario_idx]" in validation_source


def test_readiness_isac_utility_supports_current_wallclock_breakdown():
    breakdown = {
        "reward_top": -97.9,
        "top_energy_penalty": 99.0,
    }

    assert stage1._isac_utility_from_breakdown(breakdown) == pytest.approx(1.1)


def test_full_snapshot_restore_removes_rollout_created_transient_state():
    config = _config()
    env = make_stage1_env(config, make_stage1_scenario(config, 906))
    snapshot = env.get_full_snapshot()
    expected_hash = stage1._snapshot_hash(snapshot)
    env._last_switch_arrivals = np.ones(config.num_users)
    env.rollout_created_probe = {"value": 1}

    env.restore_full_snapshot(snapshot)

    assert not hasattr(env, "_last_switch_arrivals")
    assert not hasattr(env, "rollout_created_probe")
    assert stage1._snapshot_hash(env.get_full_snapshot()) == expected_hash
