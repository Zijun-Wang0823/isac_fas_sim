import csv
from types import SimpleNamespace

import numpy as np

from core.ports import default_port_indices
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from train.train_full_model import (
    _local_port_mutation,
    build_training_config,
    make_env,
    mutate_port_action,
    random_nonstay_port_indices,
    run_port_sweep_diagnostics,
    sample_scenario,
    top_entropy_weight_for_step,
    top_move_explore_probability_for_step,
)


def args(**overrides):
    values = {
        "num_rb": 1,
        "num_users": 3,
        "num_objects": 2,
        "num_fa": 4,
        "num_candidate_ports": 7,
        "active_ports_per_fa": 2,
        "num_rf_chains": 4,
        "duration_max": 2,
        "g_max": 2,
        "u_max": 1,
        "fa_length_lambda": 3.0,
        "port_movement_speed": 0.5,
        "port_movement_power": 0.02,
        "p_max": 2.0,
        "traffic_arrival_lambda": 200.0,
        "packet_size_bits": 12000.0,
        "queue_max_bits": 1.0e6,
        "reward_lambda_rate": 1.0e-7,
        "reward_lambda_queue": 0.02,
        "reward_lambda_switch_power": 0.01,
        "reward_lambda_switch_delay": 0.01,
        "seed": 11,
        "gamma_min": 0.01,
        "rate_min": 2.0e5,
        "solver_max_iters": 25,
        "fd_backend": "large_array",
        "top_local_candidates": 2,
        "top_local_mutation_fraction": 0.25,
        "top_random_nonstay_candidates": 1,
        "top_nonstay_resample_attempts": 4,
        "top_local_max_mutated_fas": 2,
        "top_local_max_step": 2,
        "use_hbf": True,
        "hbf_mode": "fixed_direction_rank_one_communication_repair",
        "scatterers_per_link": 2,
        "initial_queue_load_max": 0.25,
        "user_speed_mps": 1.2,
        "target_speed_mps": 0.5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_training_config_supports_multi_active_ports_and_queue_penalty():
    config = build_training_config(args())

    assert config.num_active_ports_per_fa == 2
    assert config.num_active_ports == config.num_fa * 2
    assert config.num_users == 3
    assert config.num_objects == 2
    assert config.g_max == 2
    assert config.fa_length_lambda == 3.0
    assert np.allclose(config.movement_speed, 0.5)
    assert np.allclose(config.movement_power, 0.02)
    assert config.reward_lambda_rate == 1.0e-7
    assert config.reward_lambda_queue > 0.0


def test_final_training_config_preserves_large_physical_setup_and_scene():
    parsed = args(
        config="configs/nearfield_wideband_hierarchical.yaml",
        num_rb=None,
        num_users=None,
        num_objects=None,
        num_fa=None,
        num_candidate_ports=None,
        active_ports_per_fa=None,
        num_rf_chains=None,
        duration_max=None,
        g_max=None,
        u_max=None,
        fa_length_lambda=None,
        port_movement_speed=None,
        port_movement_power=None,
        p_max=None,
        fd_backend=None,
        path_gain_mode=None,
    )

    config = build_training_config(parsed)
    scenario = sample_scenario(config, np.random.default_rng(31))

    assert config.num_users == 10
    assert config.num_objects == 6
    assert config.num_fa == 128
    assert config.num_active_ports_per_fa == 8
    assert config.num_active_ports == 1024
    assert config.num_rb == 24
    assert config.fd_backend == "large_array_reduced_sdp"
    assert scenario["scene_scatterer_positions"].shape == (32, 3)
    assert scenario["comm_scatterer_indices"].shape == (10, 5)
    assert scenario["sensing_scatterer_indices"].shape == (6, 5)
    assert scenario["scatterer_positions_comm"].shape == (10, 5, 3)
    assert scenario["scatterer_gains_comm"].shape == (10, 5)


def test_sample_scenario_includes_scatterers_queue_and_seed():
    config = build_training_config(args())
    scenario = sample_scenario(
        config,
        np.random.default_rng(3),
        scatterers_per_link=2,
        initial_queue_load_max=0.25,
    )

    assert scenario["scatterer_positions_comm"].shape == (config.num_users, 2, 3)
    assert scenario["scatterer_positions_sensing"].shape == (
        config.num_objects,
        2,
        3,
    )
    assert scenario["initial_queue_bits"].shape == (config.num_users,)
    assert scenario["user_velocities"].shape == (config.num_users, 3)
    assert scenario["object_velocities"].shape == (config.num_objects, 3)
    assert np.all(scenario["initial_queue_bits"] >= 0.0)
    assert np.max(scenario["initial_queue_bits"]) <= 0.25 * config.queue_max_bits
    assert np.max(np.linalg.norm(scenario["user_velocities"], axis=1)) <= 1.2
    assert np.max(np.linalg.norm(scenario["object_velocities"], axis=1)) <= 0.5
    assert isinstance(scenario["channel_seed"], int)


def test_make_env_propagates_hbf_flag_and_initial_queue():
    parsed = args()
    config = build_training_config(parsed)
    scenario = sample_scenario(
        config,
        np.random.default_rng(4),
        scatterers_per_link=1,
        initial_queue_load_max=0.10,
    )
    scheduler = HeuristicCSIAwareScheduler(config)

    env = make_env(config, parsed, scheduler, scenario)

    assert env.use_hbf is True
    assert env.fd_backend == "large_array"
    np.testing.assert_allclose(env.queue_lengths, scenario["initial_queue_bits"])
    np.testing.assert_allclose(env.user_velocities, scenario["user_velocities"])
    np.testing.assert_allclose(env.object_velocities, scenario["object_velocities"])
    assert env.scatterer_positions_comm.shape == (config.num_users, 1, 3)


def test_local_port_mutation_changes_valid_subset_of_ports():
    config = build_training_config(args())
    current = default_port_indices(config)

    mutated = _local_port_mutation(
        current,
        config,
        np.random.default_rng(12),
        mutation_fraction=0.25,
    )

    assert mutated.shape == current.shape
    assert np.any(mutated != current)
    assert np.all(mutated >= 0)
    assert np.all(mutated < config.num_candidate_ports)
    for row in mutated:
        assert np.unique(row).size == config.num_active_ports_per_fa


def test_mutate_port_action_forces_nonstay_without_duplicate_active_ports():
    config = build_training_config(args())
    current = default_port_indices(config)

    mutated = mutate_port_action(
        current,
        config,
        np.random.default_rng(21),
        max_mutated_fas=2,
        max_step=2,
    )

    assert mutated.shape == current.shape
    assert np.any(mutated != current)
    for row in mutated:
        assert np.unique(row).size == config.num_active_ports_per_fa


def test_random_nonstay_port_indices_falls_back_to_valid_motion():
    config = build_training_config(args(num_candidate_ports=3))
    current = default_port_indices(config)

    indices = random_nonstay_port_indices(
        current,
        config,
        np.random.default_rng(22),
        max_attempts=0,
        max_mutated_fas=2,
        max_step=2,
    )

    assert indices.shape == current.shape
    assert np.any(indices != current)
    assert np.all(indices >= 0)
    assert np.all(indices < config.num_candidate_ports)


def test_top_exploration_and_entropy_schedules_decay_to_floor():
    config = build_training_config(args())

    assert top_move_explore_probability_for_step(config, 0) == 0.5
    late_move = top_move_explore_probability_for_step(config, 5000)
    assert 0.05 <= late_move < 0.5
    assert top_entropy_weight_for_step(config, 0) == 0.01
    late_entropy = top_entropy_weight_for_step(config, 5000)
    assert 0.001 <= late_entropy < 0.01


def test_port_sweep_diagnostics_writes_stay_and_nonstay_rows(tmp_path):
    parsed = args(
        num_users=2,
        num_objects=1,
        active_ports_per_fa=1,
        num_rf_chains=4,
        use_hbf=False,
        scatterers_per_link=0,
    )
    config = build_training_config(parsed)
    scenario = sample_scenario(
        config,
        np.random.default_rng(23),
        scatterers_per_link=0,
        initial_queue_load_max=0.0,
    )
    scheduler = HeuristicCSIAwareScheduler(config)
    output_csv = tmp_path / "port_sweep.csv"

    run_port_sweep_diagnostics(
        config,
        parsed,
        scheduler,
        scenario,
        np.random.default_rng(24),
        output_csv,
        num_random_actions=1,
        num_local_mutations=1,
    )

    with output_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["action_source"] == "stay"
    assert rows[0]["delta_reward_vs_stay"] == "0.0"
    assert len(rows) == 3
    assert any(float(row["port_changed"]) > 0.0 for row in rows[1:])
