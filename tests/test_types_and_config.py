import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.types import (
    CSISummaryFeatures,
    ChannelBatch,
    CycleResult,
    FDFactorResult,
    FDResult,
    FastMetrics,
    HBFResult,
    PortConfig,
    ScheduleAction,
    SystemConfig,
    TopAction,
)


def test_default_config_loads_and_validates_required_fields():
    config = load_config()

    assert isinstance(config, SystemConfig)
    assert config.num_active_ports == config.num_fa * config.num_active_ports_per_fa
    assert config.rb_frequencies.shape == (config.num_rb,)
    assert config.movement_speed.shape == (config.num_fa,)
    assert config.movement_power.shape == (config.num_fa,)
    assert config.noise_power_comm.shape == (config.num_users,)
    assert config.noise_power_sensing.shape == (config.num_objects, config.num_rb)
    assert config.traffic_arrival_lambda.shape == (config.num_users,)
    assert config.initial_queue_bits.shape == (config.num_users,)
    assert config.packet_size_bits > 0.0
    assert config.queue_max_bits > 0.0
    assert config.path_gain_mode == "deterministic"
    assert config.reward_sensing_weight == 1.0
    assert config.reward_rate_weight == 5.0
    assert config.reward_queue_weight == 0.1
    assert config.reward_move_time_weight == 0.0
    assert config.reward_move_energy_weight == 0.1
    assert config.reward_sensing_ref == 1.0
    assert config.reward_queue_ref == config.queue_max_bits
    assert config.reward_move_energy_ref == 1.0
    assert config.reward_eps == 1.0e-9
    assert config.top_explore_move_prob_initial == 0.5
    assert config.top_explore_move_prob_final == 0.05
    assert config.top_explore_decay == 0.995
    assert config.top_explore_warmup_steps == 1000
    assert config.top_entropy_weight_initial == 0.01
    assert config.top_entropy_weight_final == 0.001
    assert config.top_entropy_decay == 0.995
    assert config.top_use_stay_baseline_advantage is True
    assert config.top_allow_stay_as_winner_after_warmup is True
    assert config.fast_reward_sensing_weight == 1.0
    assert config.fast_reward_rate_weight == 5.0
    assert config.fast_reward_queue_weight == 0.1
    assert config.fast_reward_slack_weight == 1.0
    assert config.fast_reward_sensing_ref == 1.0
    assert config.fast_reward_slack_ref == 1.0
    assert config.fast_reward_eps == 1.0e-9


def test_system_config_rejects_bad_active_port_count():
    raw = dataclasses.asdict(load_config())
    raw["num_active_ports"] = raw["num_active_ports"] + 1

    with pytest.raises(ValueError, match="num_active_ports"):
        SystemConfig.from_dict(raw)


def test_system_config_rejects_invalid_path_gain_mode():
    raw = dataclasses.asdict(load_config())
    raw["path_gain_mode"] = "stochastic-ish"

    with pytest.raises(ValueError, match="path_gain_mode"):
        SystemConfig.from_dict(raw)


def test_top_duration_choices_must_stay_inside_training_range():
    raw = dataclasses.asdict(load_config())
    raw["duration_min"] = 1
    raw["duration_max"] = 3
    raw["top_duration_choices"] = [1, 4]

    with pytest.raises(ValueError, match="top_duration_choices"):
        SystemConfig.from_dict(raw)


def test_legacy_reward_names_fill_missing_canonical_weights():
    raw = dataclasses.asdict(load_config())
    for key in (
        "reward_rate_weight",
        "reward_queue_weight",
        "reward_move_time_weight",
        "reward_move_energy_weight",
    ):
        raw.pop(key)
    raw["reward_lambda_rate"] = 2.0
    raw["reward_lambda_queue"] = 0.3
    raw["reward_lambda_switch_delay"] = 0.4
    raw["reward_lambda_switch_power"] = 0.5

    config = SystemConfig.from_dict(raw)

    assert config.reward_rate_weight == 2.0
    assert config.reward_queue_weight == 0.3
    assert config.reward_move_time_weight == 0.4
    assert config.reward_move_energy_weight == 0.5


def test_top_action_validates_shape_and_duration():
    config = load_config()
    action = TopAction(
        port_indices=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=int
        ),
        duration=config.duration_min,
    )

    action.validate(config)

    with pytest.raises(ValueError, match="port_indices"):
        TopAction(np.zeros((config.num_fa, config.num_active_ports_per_fa + 1)), 1).validate(
            config
        )

    with pytest.raises(ValueError, match="duration"):
        TopAction(action.port_indices, config.duration_max + 1).validate(config)


def test_top_action_rejects_repeated_ports_for_multi_active_fa():
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_fa": 1,
            "num_candidate_ports": 4,
            "num_active_ports_per_fa": 2,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "movement_speed": [0.08],
            "movement_power": [0.01],
        }
    )
    config = SystemConfig.from_dict(raw)

    with pytest.raises(ValueError, match="repeated"):
        TopAction(np.array([[1, 1]]), config.duration_min).validate(config)


def test_csi_summary_features_validate_required_shapes():
    config = load_config()
    features = CSISummaryFeatures(
        g_c=np.ones((config.num_rb, config.num_users)),
        g_s=np.ones((config.num_rb, config.num_objects)),
        rate0_c=np.ones((config.num_rb, config.num_users)),
        scnr0_s=np.ones((config.num_rb, config.num_objects)),
        rho_cc=np.zeros((config.num_rb, config.num_users, config.num_users)),
        rho_cs=np.zeros((config.num_rb, config.num_users, config.num_objects)),
        rho_ss=np.zeros((config.num_rb, config.num_objects, config.num_objects)),
    )

    features.validate(config)

    bad_features = CSISummaryFeatures(
        g_c=np.ones((config.num_rb, config.num_users + 1)),
        g_s=features.g_s,
        rate0_c=features.rate0_c,
        scnr0_s=features.scnr0_s,
        rho_cc=features.rho_cc,
        rho_cs=features.rho_cs,
        rho_ss=features.rho_ss,
    )
    with pytest.raises(ValueError, match="g_c"):
        bad_features.validate(config)


def test_required_dataclasses_can_be_constructed_minimally():
    config = load_config()
    n_a = config.num_active_ports

    PortConfig(
        np.zeros((config.num_fa, config.num_active_ports_per_fa), dtype=int),
        np.zeros((n_a, 3)),
    ).validate(config)
    ChannelBatch(
        h=np.zeros((config.num_users, config.num_rb, n_a), dtype=complex),
        a=np.zeros((config.num_objects, config.num_rb, n_a), dtype=complex),
        H=np.zeros((config.num_users, config.num_rb, n_a, n_a), dtype=complex),
        A=np.zeros((config.num_objects, config.num_rb, n_a, n_a), dtype=complex),
    ).validate(config)
    ScheduleAction(
        M_c=np.zeros((config.num_rb, config.num_users), dtype=bool),
        M_s=np.zeros((config.num_rb, config.num_objects), dtype=bool),
    ).validate(config)

    FDResult(
        C=np.zeros((config.num_users, config.num_rb, n_a, n_a), dtype=complex),
        S=np.zeros((config.num_rb, n_a, n_a), dtype=complex),
        xi=np.zeros((config.num_users, config.num_rb)),
        objective_value=0.0,
        status="not_solved",
    )
    FDFactorResult(W_fd=np.zeros((config.num_rb, n_a, 0)), column_slices={})
    HBFResult(
        F_RF=np.zeros((n_a, config.num_rf_chains)),
        F_BB=np.zeros((config.num_rb, config.num_rf_chains, 0)),
        W_hbf=np.zeros((config.num_rb, n_a, 0)),
        column_slices={},
        approximation_error=0.0,
    )
    fast = FastMetrics(
        sinr=np.zeros((config.num_rb, config.num_users)),
        rate_per_user=np.zeros(config.num_users),
        sensing_score=0.0,
        total_power=0.0,
    )
    CycleResult(
        reward=0.0,
        duration=config.duration_min,
        tau_sw=0.0,
        e_sw=0.0,
        cycle_time=config.pilot_time + config.data_time,
        rate_avg=np.zeros(config.num_users),
        sensing_avg=0.0,
        energy_total=0.0,
        fast_metrics=[fast],
    )
