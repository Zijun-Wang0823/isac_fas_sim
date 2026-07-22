import dataclasses
from types import SimpleNamespace

import numpy as np

from core.config import load_config
from core.ports import candidate_spacing, compute_switching_cost, default_port_indices
from core.types import SystemConfig
from diagnostics.gate5_overhead_analysis import (
    break_even_continuous,
    controlled_sparse_action,
    duration_ablation,
    duration_delta_top,
    gate_summary_for_rows,
    movement_energy_ablation,
    movement_speed_ablation,
    overhead_limited_class,
    pareto_frontier,
    same_action_decomposition,
    select_solver_verification_ids,
    solver_verification,
    wallclock_utility,
)
from diagnostics.port_sensitivity_oracle import (
    Candidate,
    evaluate_candidate,
    sample_scenario,
)


def make_config(**overrides):
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 1,
            "num_users": 1,
            "num_objects": 1,
            "num_fa": 1,
            "num_candidate_ports": 8,
            "num_active_ports_per_fa": 2,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "rb_frequencies": [28.0e9],
            "rb_bandwidth": 1.0e6,
            "p_max": 1.0,
            "duration_min": 1,
            "duration_max": 4,
            "top_duration_choices": None,
            "diagnostic_duration_choices": None,
            "fa_length_lambda": 7.0,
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
            "reduced_fd_max_dimension": 2,
            "reduced_fd_solver": "CLARABEL",
            "reduced_fd_allow_power_lp_fallback": False,
            "dense_gram_max_active_ports": 8,
            "traffic_arrival_lambda": 0.0,
            "initial_queue_bits": 0.0,
            "reward_move_energy_weight": 0.1,
            "reward_move_energy_ref": 1.0,
            "reward_move_time_weight": 0.0,
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def fake_eval(active, ports, config, switching=None):
    metric = SimpleNamespace(
        sensing_score=active,
        rate_per_user=np.zeros(config.num_users),
    )
    fd = SimpleNamespace(
        status="optimal",
        xi=np.zeros((config.num_users, config.num_rb)),
    )
    if switching is None:
        switching = compute_switching_cost(ports, ports, config)
    return SimpleNamespace(
        active_utility=float(active),
        metric=metric,
        fd_result=fd,
        switching=switching,
        candidate=Candidate(
            "unit",
            "unit",
            "unit",
            ports,
            diagnostic_only=True,
            training_allowed=False,
        ),
    )


def fake_record(config, stay_active=10.0, move_active=12.0, duration=4):
    base = default_port_indices(config)
    moved = np.asarray([[0, config.num_candidate_ports - 1]], dtype=np.int64)
    switching = compute_switching_cost(base, moved, config)
    scenario = SimpleNamespace(
        rate_min=np.zeros(config.num_users),
        queue_lengths=np.zeros(config.num_users),
    )
    return {
        "scenario_id": 0,
        "action_id": "a0",
        "scenario": scenario,
        "stay": fake_eval(stay_active, base, config),
        "move": fake_eval(move_active, moved, config, switching=switching),
    }


def test_same_action_decomposition_identity_and_gate5b_once():
    config = make_config()
    row = same_action_decomposition(fake_record(config), config, duration=4, tolerance=1.0e-9)

    assert row["same_action_identity_error"] == 0.0
    expected_top = row["delta_U_wallclock"] - row["energy_penalty"]
    assert row["delta_top_reward"] == expected_top
    expected_time_loss = row["delta_U_active"] - row["delta_U_wallclock"]
    assert row["time_overhead_loss"] == expected_time_loss


def test_gate5a_delta_contains_no_movement_overhead():
    config = make_config()
    base = default_port_indices(config)
    one_step = np.asarray([[0, 3]], dtype=np.int64)
    far_step = np.asarray([[0, 7]], dtype=np.int64)
    scenario = SimpleNamespace(rate_min=np.zeros(1), queue_lengths=np.zeros(1))
    stay = fake_eval(5.0, base, config)
    rec_fast = {
        "scenario_id": 0,
        "action_id": "fast",
        "scenario": scenario,
        "stay": stay,
        "move": fake_eval(6.0, one_step, config, compute_switching_cost(base, one_step, config)),
    }
    rec_slow = {
        "scenario_id": 0,
        "action_id": "slow",
        "scenario": scenario,
        "stay": stay,
        "move": fake_eval(6.0, far_step, config, compute_switching_cost(base, far_step, config)),
    }

    fast = same_action_decomposition(rec_fast, config, duration=4, tolerance=1.0e-9)
    slow = same_action_decomposition(rec_slow, config, duration=4, tolerance=1.0e-9)

    assert fast["delta_U_active"] == slow["delta_U_active"]
    assert fast["delta_top_reward"] != slow["delta_top_reward"]


def test_duration_sweep_holds_non_duration_values_fixed_and_reduces_time_overhead():
    config = make_config()
    row = same_action_decomposition(fake_record(config, stay_active=5.0, move_active=7.0), config, duration=4, tolerance=1.0e-9)

    d4 = duration_delta_top(row, 4, config)
    d16 = duration_delta_top(row, 16, config)

    assert row["switching_time"] > 0.0
    assert row["U_active_move"] == 7.0
    assert d16 > d4
    full_fraction = config.data_time / (config.pilot_time + config.data_time)
    rel_overhead_4 = full_fraction - wallclock_utility(1.0, row["switching_time"], 4, config)
    rel_overhead_16 = full_fraction - wallclock_utility(1.0, row["switching_time"], 16, config)
    assert rel_overhead_16 < rel_overhead_4


def test_break_even_formula_matches_explicit_duration_and_energy_limited_no_break():
    config = make_config(data_time=1.0, pilot_time=1.0)
    exists, continuous, _ = break_even_continuous(
        u_stay=1.0,
        u_move=3.0,
        switching_time=4.0,
        energy_penalty=0.0,
        config=config,
    )

    assert exists
    assert continuous == 1.0
    synthetic = {
        "U_active_stay": 1.0,
        "U_active_move": 3.0,
        "switching_time": 4.0,
        "energy_penalty": 0.0,
    }
    assert duration_delta_top(synthetic, 1, config) == 0.0
    assert duration_delta_top(synthetic, 2, config) > 0.0

    exists, continuous, _ = break_even_continuous(
        u_stay=1.0,
        u_move=1.01,
        switching_time=1.0,
        energy_penalty=10.0,
        config=config,
    )
    assert exists is False
    assert np.isnan(continuous)
    assert overhead_limited_class(0.1, 10.0) == "energy_limited"


def test_movement_units_and_hungarian_permutation_invariance():
    config = make_config(num_active_ports_per_fa=3, num_active_ports=3, num_rf_chains=2)
    base = np.asarray([[0, 2, 7]], dtype=np.int64)
    moved = np.asarray([[0, 3, 7]], dtype=np.int64)
    permuted = np.asarray([[7, 0, 2]], dtype=np.int64)
    spacing = candidate_spacing(config)

    cost = compute_switching_cost(base, moved, config)
    same_set = compute_switching_cost(base, permuted, config)

    assert cost["max_distance"] == spacing
    assert cost["tau_sw"] == spacing / config.movement_speed[0]
    assert cost["e_sw"] == config.movement_power[0] / config.movement_speed[0] * spacing
    assert same_set["tau_sw"] == 0.0
    assert same_set["e_sw"] == 0.0


def test_sparse_action_sweep_preserves_valid_distinct_indices():
    config = make_config(num_fa=4, num_active_ports=8, num_rf_chains=4)
    base = np.tile(np.asarray([0, 3]), (config.num_fa, 1))

    moved = controlled_sparse_action(base, config, moved_fas=3, moved_ports_per_fa=2, step=2)

    assert moved.shape == base.shape
    assert np.all(moved >= 0)
    assert np.all(moved < config.num_candidate_ports)
    for row in moved:
        assert np.unique(row).size == config.num_active_ports_per_fa


def test_pareto_frontier_removes_dominated_actions():
    rows = [
        {"action_id": "good", "delta_U_active": 2.0, "switching_time": 1.0, "switching_energy": 1.0},
        {"action_id": "dominated", "delta_U_active": 1.0, "switching_time": 2.0, "switching_energy": 2.0},
        {"action_id": "tradeoff", "delta_U_active": 3.0, "switching_time": 4.0, "switching_energy": 0.5},
    ]

    frontier = pareto_frontier(rows)

    assert {row["action_id"] for row in frontier} == {"good", "tradeoff"}


def test_ablation_helpers_do_not_overwrite_primary_config_and_compute_fractions():
    config = make_config()
    original_speed = config.movement_speed.copy()
    rows = [
        {
            "delta_U_active": 1.0,
            "delta_top_reward": 0.5,
            "delta_U_wallclock": 0.6,
            "switching_time": 0.1,
            "switching_energy": 0.01,
            "energy_penalty": 0.001,
            "U_active_move": 2.0,
            "U_active_stay": 1.0,
            "holding_duration": 4,
        },
        {
            "delta_U_active": -1.0,
            "delta_top_reward": -0.5,
            "delta_U_wallclock": -0.4,
            "switching_time": 0.2,
            "switching_energy": 0.02,
            "energy_penalty": 0.002,
            "U_active_move": 0.5,
            "U_active_stay": 1.0,
            "holding_duration": 4,
        },
    ]

    summary = gate_summary_for_rows(rows, tolerance=1.0e-9)
    speed_rows = movement_speed_ablation(rows, (2.0,), config, tolerance=1.0e-9)
    energy_rows = movement_energy_ablation(rows, (0.5,), config, tolerance=1.0e-9)
    duration_rows = duration_ablation(rows, (4, 8), config, tolerance=1.0e-9)

    np.testing.assert_allclose(config.movement_speed, original_speed)
    assert summary["positive_net_fraction"] == 0.5
    assert summary["negative_net_fraction"] == 0.5
    assert speed_rows[0]["movement_speed_factor"] == 2.0
    assert energy_rows[0]["movement_energy_factor"] == 0.5
    assert duration_rows[0]["D_max"] == 4


def test_solver_verification_reruns_same_scenario_and_action():
    config = make_config()
    rng = np.random.default_rng(10)
    scenario = sample_scenario(config, rng, seed=10, rate_min=0.0)
    base = default_port_indices(config)
    moved = np.asarray([[0, 7]], dtype=np.int64)
    stay = evaluate_candidate(
        config,
        scenario,
        Candidate("unit", "stay", "stay", base, False, True),
        base,
        schedule=None,
        comparison="fixed_schedule",
        gamma_min=0.0,
        duration=2,
    )
    move = evaluate_candidate(
        config,
        scenario,
        Candidate("unit", "unit", "move", moved, True, False),
        base,
        schedule=stay.schedule,
        comparison="fixed_schedule",
        gamma_min=0.0,
        duration=2,
    )
    record = {
        "scenario_id": 0,
        "action_id": "verify",
        "scenario": scenario,
        "stay": stay,
        "move": move,
    }
    row = same_action_decomposition(record, config, duration=2, tolerance=1.0e-9)
    args = SimpleNamespace(gamma_min=0.0, tolerance=1.0e-9, near_zero_margin=1.0e9)

    selected = select_solver_verification_ids([row], near_zero_margin=1.0e9)
    verified = solver_verification([record], [row], config, args, duration=2)

    assert selected == ["verify"]
    assert verified[0]["same_physical_scenario"] is True
    assert verified[0]["same_action"] is True
    assert "tol_gap_abs" in verified[0]["strict_solver_options"]
