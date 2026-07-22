import dataclasses

import numpy as np

from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.config import load_config
from core.metrics import evaluate_fast_metrics
from core.ports import (
    compute_switching_cost,
    default_port_indices,
    index_to_coordinate,
)
from core.types import ChannelBatch, FDResult, ScheduleAction, SystemConfig
from envs.protocol_env import ProtocolEnv
from policies.structured_top_action import (
    StructuredTopAction,
    sample_structured_local_move,
    structured_action_to_top_action,
)
from policies.top_state_encoder import encode_top_state_setwise
from solvers.fd_reduced_sdp import (
    build_reduced_bases,
    reduced_total_power,
    solve_fd_reduced_sdp,
)


FULL_CONFIG = "configs/nearfield_wideband_hierarchical.yaml"


def make_config(**overrides):
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 1,
            "num_users": 1,
            "num_objects": 1,
            "num_fa": 3,
            "num_candidate_ports": 12,
            "num_active_ports_per_fa": 2,
            "num_active_ports": 6,
            "num_rf_chains": 3,
            "rb_frequencies": [28.0e9],
            "g_max": 1,
            "u_max": 1,
            "p_max": 2.0,
            "movement_speed": 10.0,
            "movement_power": 0.001,
            "noise_power_comm": 1.0e-3,
            "noise_power_sensing": 1.0e-3,
            "num_scene_scatterers": 0,
            "comm_paths_per_link": 1,
            "sensing_paths_per_link": 1,
            "max_moved_fas_per_epoch": 2,
            "max_moved_active_ports_per_fa": 1,
            "fd_backend": "large_array_reduced_sdp",
            "reduced_fd_max_dimension": 4,
            "reduced_fd_solver": "CLARABEL",
            "reduced_fd_allow_power_lp_fallback": False,
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def test_full_config_dimensions_and_distinct_rb_grid():
    config = load_config(FULL_CONFIG)

    assert config.num_fa == 128
    assert config.num_active_ports_per_fa == 8
    assert config.num_active_ports == 1024
    assert config.num_rb == 24
    assert config.num_users == 10
    assert config.num_objects == 6
    assert config.num_candidate_ports == 96
    assert config.num_rf_chains == 128
    assert config.fd_backend == "large_array_reduced_sdp"
    assert config.reduced_fd_allow_power_lp_fallback is False
    assert config.duration_min == 2
    assert config.duration_max == 128
    assert config.top_duration_choices == (2, 4, 8, 16, 32, 64, 128)
    assert config.diagnostic_duration_choices == (2, 4, 8, 16, 32, 64, 128, 256, 512)
    assert config.switching_service_mode == "partial_service_survivors"
    assert config.top_reward_from_raw_wallclock_metrics is True
    assert np.unique(config.rb_frequencies).size == 24
    np.testing.assert_allclose(np.diff(config.rb_frequencies), 100.0e6)
    assert np.mean(config.rb_frequencies) == config.carrier_frequency
    assert (config.rb_frequencies[-1] - config.rb_frequencies[0]) + config.rb_bandwidth == config.total_bandwidth


def test_full_config_default_ports_have_1024_distinct_active_slots_per_fa():
    config = load_config(FULL_CONFIG)
    ports = default_port_indices(config)

    assert ports.shape == (128, 8)
    for row in ports:
        assert np.unique(row).size == 8
        np.testing.assert_array_equal(row, np.sort(row))


def test_permuting_same_eight_port_set_has_zero_switching_cost():
    config = make_config(
        num_fa=1,
        num_active_ports_per_fa=8,
        num_active_ports=8,
        num_rf_chains=4,
        num_candidate_ports=16,
    )
    previous = np.array([[0, 1, 3, 4, 7, 9, 10, 15]])
    current = np.array([[15, 10, 9, 7, 4, 3, 1, 0]])

    cost = compute_switching_cost(previous, current, config)

    assert cost["tau_sw"] == 0.0
    assert cost["e_sw"] == 0.0
    assert cost["moved_active_port_count"] == 0


def test_structured_stay_gate_leaves_ports_unchanged():
    config = make_config(num_active_ports_per_fa=4, num_active_ports=12)
    previous = np.tile(np.array([0, 2, 5, 9]), (config.num_fa, 1))
    action = StructuredTopAction(
        move_gate=0,
        moved_fas=np.zeros(0, dtype=int),
        moved_port_slots=[],
        delta_ports=[],
        duration=config.duration_min,
    )

    top_action = structured_action_to_top_action(previous, action, config)
    cost = compute_switching_cost(previous, top_action.port_indices, config)

    np.testing.assert_array_equal(top_action.port_indices, np.sort(previous, axis=1))
    assert cost["tau_sw"] == 0.0
    assert cost["e_sw"] == 0.0


def test_structured_local_move_respects_caps_bounds_and_uniqueness():
    config = make_config(
        num_fa=6,
        num_active_ports_per_fa=4,
        num_active_ports=24,
        num_rf_chains=4,
        max_moved_fas_per_epoch=3,
        max_moved_active_ports_per_fa=2,
    )
    previous = np.tile(np.array([0, 3, 6, 9]), (config.num_fa, 1))
    rng = np.random.default_rng(3)

    structured = sample_structured_local_move(
        previous,
        config,
        rng,
        force_move=True,
        duration=config.duration_min,
    )
    top_action = structured_action_to_top_action(previous, structured, config)

    assert structured.move_gate == 1
    assert structured.moved_fas.size <= 3
    assert all(slots.size <= 2 for slots in structured.moved_port_slots)
    assert top_action.port_indices.shape == (config.num_fa, config.num_active_ports_per_fa)
    assert np.all(top_action.port_indices >= 0)
    assert np.all(top_action.port_indices < config.num_candidate_ports)
    for row in top_action.port_indices:
        assert np.unique(row).size == config.num_active_ports_per_fa
        np.testing.assert_array_equal(row, np.sort(row))


def test_top_state_set_encoder_is_invariant_to_within_fa_permutation():
    config = make_config(
        num_users=2,
        num_objects=2,
        num_fa=3,
        num_active_ports_per_fa=4,
        num_active_ports=12,
        num_rf_chains=4,
        num_scene_scatterers=4,
        comm_paths_per_link=2,
        sensing_paths_per_link=2,
    )
    env = ProtocolEnv(config=config)
    env.previous_indices = np.array(
        [[0, 2, 5, 8], [1, 3, 6, 9], [2, 4, 7, 10]],
        dtype=int,
    )
    state = env.get_top_state()
    permuted = dict(state)
    permuted["previous_port_indices"] = state["previous_port_indices"].copy()
    permuted["previous_port_indices"][1] = permuted["previous_port_indices"][1, ::-1]

    encoded = encode_top_state_setwise(state, config)
    encoded_permuted = encode_top_state_setwise(permuted, config)

    np.testing.assert_allclose(encoded, encoded_permuted)
    for forbidden in ("h", "a", "H", "A", "csi", "channel"):
        assert forbidden not in state
    assert "scene_scatterer_positions" in state


def test_full_channel_uses_lazy_grams_and_is_deterministic():
    config = load_config(FULL_CONFIG)
    ports = index_to_coordinate(default_port_indices(config), config)
    users = np.column_stack(
        [
            np.linspace(8.0, 80.0, config.num_users),
            np.linspace(-8.0, 8.0, config.num_users),
            np.full(config.num_users, 2.0),
        ]
    )
    objects = np.column_stack(
        [
            np.linspace(6.0, 65.0, config.num_objects),
            np.linspace(-6.0, 6.0, config.num_objects),
            np.full(config.num_objects, 2.5),
        ]
    )

    first = generate_wideband_nearfield_channel(ports, users, objects, config)
    second = generate_wideband_nearfield_channel(ports, users, objects, config)

    assert first.H is None
    assert first.A is None
    assert first.h.shape == (10, 24, 1024)
    assert first.a.shape == (6, 24, 1024)
    np.testing.assert_allclose(first.h, second.h)
    assert not np.allclose(first.h[:, 0, :], first.h[:, -1, :])


def test_reduced_bases_are_orthonormal():
    config = make_config(num_rb=2, rb_frequencies=[28.0e9, 28.1e9])
    rng = np.random.default_rng(5)
    channel = _random_channel(config, rng)
    schedule = ScheduleAction(
        M_c=np.ones((config.num_rb, config.num_users), dtype=bool),
        M_s=np.ones((config.num_rb, config.num_objects), dtype=bool),
    )

    bases = build_reduced_bases(channel, schedule, config, max_dimension=4)

    for basis in bases:
        np.testing.assert_allclose(basis.conjugate().T @ basis, np.eye(basis.shape[1]), atol=1.0e-10)
        assert basis.shape[1] <= 4


def test_reduced_sdp_power_psd_no_fallback_and_metric_equivalence():
    config = make_config()
    rng = np.random.default_rng(11)
    channel = _random_channel(config, rng)
    schedule = ScheduleAction(M_c=np.array([[True]]), M_s=np.array([[True]]))

    reduced = solve_fd_reduced_sdp(
        channel,
        schedule,
        config,
        gamma_min=0.0,
        materialize_dense=True,
    )
    dense_only = FDResult(
        C=reduced.C,
        S=reduced.S,
        xi=reduced.xi,
        objective_value=reduced.objective_value,
        status=reduced.status,
    )

    assert reduced.audit["fd_backend_used"] == "large_array_reduced_sdp"
    assert reduced.audit["fd_fallback_reason"] == ""
    assert reduced_total_power(reduced, config) <= config.p_max + 1.0e-7
    for b in range(config.num_rb):
        assert np.min(np.linalg.eigvalsh(reduced.S_tilde[b])) >= -1.0e-7
        for k in range(config.num_users):
            assert np.min(np.linalg.eigvalsh(reduced.C_tilde[b][k])) >= -1.0e-7

    reduced_metric = evaluate_fast_metrics(channel, reduced, schedule, config)
    dense_metric = evaluate_fast_metrics(channel, dense_only, schedule, config)
    np.testing.assert_allclose(reduced_metric.sinr, dense_metric.sinr, atol=1.0e-6)
    np.testing.assert_allclose(
        reduced_metric.sensing_score,
        dense_metric.sensing_score,
        atol=1.0e-9,
    )


def _random_channel(config, rng):
    h = rng.normal(size=(config.num_users, config.num_rb, config.num_active_ports))
    h = h + 1j * rng.normal(size=h.shape)
    a = rng.normal(size=(config.num_objects, config.num_rb, config.num_active_ports))
    a = a + 1j * rng.normal(size=a.shape)
    H = np.zeros(
        (
            config.num_users,
            config.num_rb,
            config.num_active_ports,
            config.num_active_ports,
        ),
        dtype=complex,
    )
    A = np.zeros(
        (
            config.num_objects,
            config.num_rb,
            config.num_active_ports,
            config.num_active_ports,
        ),
        dtype=complex,
    )
    for k in range(config.num_users):
        for b in range(config.num_rb):
            H[k, b] = np.outer(h[k, b], h[k, b].conjugate())
    for u in range(config.num_objects):
        for b in range(config.num_rb):
            A[u, b] = np.outer(a[u, b], a[u, b].conjugate())
    return ChannelBatch(h=h, a=a, H=H, A=A)
