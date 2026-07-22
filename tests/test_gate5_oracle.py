import dataclasses
from types import SimpleNamespace

import numpy as np

from core.cache_keys import channel_cache_key
from core.config import load_config
from core.ports import compute_switching_cost, default_port_indices, index_to_coordinate
from core.types import SystemConfig
from diagnostics.port_sensitivity_oracle import (
    Candidate,
    channel_delta_row,
    evaluate_candidate,
    fd_result_row,
    generate_oracle_candidates,
    initial_ports,
    sample_scenario,
    subspace_delta_row,
    summarize_gate,
)


def make_config(**overrides):
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 1,
            "num_users": 2,
            "num_objects": 1,
            "num_fa": 2,
            "num_candidate_ports": 8,
            "num_active_ports_per_fa": 2,
            "num_active_ports": 4,
            "num_rf_chains": 2,
            "rb_frequencies": [28.0e9],
            "rb_bandwidth": 1.0e6,
            "p_max": 1.0,
            "duration_min": 1,
            "duration_max": 2,
            "top_duration_choices": None,
            "diagnostic_duration_choices": None,
            "fa_length_lambda": 6.0,
            "movement_speed": 10.0,
            "movement_power": 0.001,
            "noise_power_comm": 1.0e-7,
            "noise_power_sensing": 1.0e-7,
            "g_max": 1,
            "u_max": 1,
            "num_scene_scatterers": 0,
            "comm_paths_per_link": 1,
            "sensing_paths_per_link": 1,
            "fd_backend": "large_array_reduced_sdp",
            "reduced_fd_max_dimension": 3,
            "reduced_fd_solver": "CLARABEL",
            "reduced_fd_allow_power_lp_fallback": False,
            "dense_gram_max_active_ports": 16,
            "traffic_arrival_lambda": 0.0,
            "initial_queue_bits": 0.0,
            "reward_move_time_weight": 0.0,
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def make_candidate(label: str, ports: np.ndarray, *, family: str = "official_sparse_local") -> Candidate:
    return Candidate(
        init_family="clustered",
        search_family=family,
        label=label,
        port_indices=ports,
        diagnostic_only=family != "official_sparse_local",
        training_allowed=family == "official_sparse_local",
    )


def test_permuted_same_port_set_has_same_cache_key_and_no_movement():
    config = make_config(num_fa=1, num_active_ports_per_fa=3, num_active_ports=3, num_rf_chains=2)
    base = np.asarray([[0, 3, 7]], dtype=np.int64)
    permuted = np.asarray([[7, 0, 3]], dtype=np.int64)
    scenario = sample_scenario(config, np.random.default_rng(1), seed=9, rate_min=0.0)

    np.testing.assert_allclose(index_to_coordinate(base, config), index_to_coordinate(permuted, config))
    switching = compute_switching_cost(base, permuted, config)

    assert switching["tau_sw"] == 0.0
    assert switching["e_sw"] == 0.0
    assert channel_cache_key(
        port_indices=base,
        user_positions=scenario.user_positions,
        object_positions=scenario.object_positions,
        scene_scatterer_positions=scenario.scene_scatterer_positions,
        scene_scatterer_coefficients=scenario.scene_scatterer_coefficients,
        comm_scatterer_indices=scenario.comm_scatterer_indices,
        sensing_scatterer_indices=scenario.sensing_scatterer_indices,
        config=config,
    ) == channel_cache_key(
        port_indices=permuted,
        user_positions=scenario.user_positions,
        object_positions=scenario.object_positions,
        scene_scatterer_positions=scenario.scene_scatterer_positions,
        scene_scatterer_coefficients=scenario.scene_scatterer_coefficients,
        comm_scatterer_indices=scenario.comm_scatterer_indices,
        sensing_scatterer_indices=scenario.sensing_scatterer_indices,
        config=config,
    )


def test_moved_port_changes_channel_reduced_basis_and_fd_solution():
    config = make_config()
    rng = np.random.default_rng(3)
    scenario = sample_scenario(config, rng, seed=13, rate_min=0.0)
    base_ports = default_port_indices(config)
    moved_ports = base_ports.copy()
    moved_ports[0] = np.asarray([0, 7], dtype=np.int64)

    stay = evaluate_candidate(
        config,
        scenario,
        make_candidate("stay", base_ports),
        base_ports,
        schedule=None,
        comparison="fixed_schedule",
        gamma_min=0.0,
        duration=2,
    )
    moved = evaluate_candidate(
        config,
        scenario,
        make_candidate("move", moved_ports),
        base_ports,
        schedule=stay.schedule,
        comparison="fixed_schedule",
        gamma_min=0.0,
        duration=2,
    )

    channel_row = channel_delta_row(0, moved, stay, config)
    subspace_row = subspace_delta_row(0, moved, stay)
    fd_row = fd_result_row(0, moved, stay, scenario, config)

    assert moved.coordinate_hash != stay.coordinate_hash
    assert moved.channel_key != stay.channel_key
    assert channel_row["changed_coordinate_rows"] > 0
    assert channel_row["delta_h_max"] > 0.0
    assert channel_row["delta_a_max"] > 0.0
    assert subspace_row["subspace_max"] > 0.0
    assert fd_row["fd_solve_time"] >= 0.0
    assert fd_row["solution_reused_from_stay"] is False


def test_active_utility_ignores_switching_parameters_but_gate5b_uses_them():
    fast_config = make_config(movement_speed=10.0, movement_power=0.001)
    slow_config = make_config(movement_speed=0.1, movement_power=0.5)
    rng = np.random.default_rng(4)
    scenario = sample_scenario(fast_config, rng, seed=17, rate_min=0.0)
    base_ports = default_port_indices(fast_config)
    moved_ports = base_ports.copy()
    moved_ports[1] = np.asarray([2, 7], dtype=np.int64)
    candidate = make_candidate("move", moved_ports)

    fast = evaluate_candidate(
        fast_config,
        scenario,
        candidate,
        base_ports,
        schedule=None,
        comparison="fixed_schedule",
        gamma_min=0.0,
        duration=2,
    )
    slow = evaluate_candidate(
        slow_config,
        scenario,
        candidate,
        base_ports,
        schedule=fast.schedule,
        comparison="fixed_schedule",
        gamma_min=0.0,
        duration=2,
    )

    np.testing.assert_allclose(fast.active_utility, slow.active_utility, rtol=1.0e-8, atol=1.0e-10)
    assert fast.switching["tau_sw"] < slow.switching["tau_sw"]
    assert fast.top_reward_proxy != slow.top_reward_proxy


def test_candidate_families_are_valid_and_training_flags_are_separated():
    config = make_config(num_fa=4, num_active_ports=8, num_rf_chains=4)
    rng = np.random.default_rng(5)
    base_ports = default_port_indices(config)
    args = SimpleNamespace(
        official_actions=2,
        wide_actions=1,
        random_global_actions=1,
    )

    candidates = generate_oracle_candidates(config, "clustered", base_ports, rng, args)

    assert any(candidate.search_family == "official_sparse_local" for candidate in candidates)
    assert any(candidate.search_family == "diagnostic_full_reselection" for candidate in candidates)
    assert any(candidate.search_family == "diagnostic_random_global" for candidate in candidates)
    for candidate in candidates:
        assert candidate.port_indices.shape == (config.num_fa, config.num_active_ports_per_fa)
        assert np.all(candidate.port_indices >= 0)
        assert np.all(candidate.port_indices < config.num_candidate_ports)
        for row in candidate.port_indices:
            assert np.unique(row).size == config.num_active_ports_per_fa
        if candidate.search_family == "official_sparse_local":
            assert candidate.training_allowed is True
            assert candidate.diagnostic_only is False
        else:
            assert candidate.training_allowed is False
            assert candidate.diagnostic_only is True


def test_initialization_families_are_valid_and_distinct():
    config = make_config(num_fa=4, num_active_ports=8, num_rf_chains=4)
    rng = np.random.default_rng(6)
    ports_by_family = {
        family: initial_ports(config, family, rng)
        for family in ("clustered", "uniform", "random", "perturbed_uniform")
    }

    hashes = set()
    for ports in ports_by_family.values():
        assert ports.shape == (config.num_fa, config.num_active_ports_per_fa)
        assert np.all(ports >= 0)
        assert np.all(ports < config.num_candidate_ports)
        for row in ports:
            assert np.unique(row).size == config.num_active_ports_per_fa
        hashes.add(ports.tobytes())
    assert len(hashes) >= 3


def test_gate_summary_reports_a_b_and_d_outcomes():
    base = {
        "comparison": "fixed_schedule",
        "label": "move",
        "delta_u_active": 0.0,
        "delta_top_reward": 0.0,
    }

    rows_a = [
        {**base, "delta_u_active": 1.0e-3, "delta_top_reward": 1.0e-3},
        {**base, "delta_u_active": -1.0e-3, "delta_top_reward": -1.0e-3},
    ]
    rows_b = [{**base, "delta_u_active": 1.0e-3, "delta_top_reward": -1.0e-3}]
    rows_d = [{**base, "delta_u_active": -1.0e-3, "delta_top_reward": -1.0e-3}]

    assert summarize_gate(rows_a, tolerance_factor=1.0)["final_outcome"] == "A"
    assert summarize_gate(rows_b, tolerance_factor=1.0)["final_outcome"] == "B"
    assert summarize_gate(rows_d, tolerance_factor=1.0)["final_outcome"] == "D"
