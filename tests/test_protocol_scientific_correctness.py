import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.metrics import compute_fast_reward
from core.queue_ledger import apply_queue_interval
from core.scientific_validity import evaluate_scientific_validity, resolve_scientific_qos
from core.switching_service import switching_interval_durations
from core.types import FastMetrics, FDResult, HBFResult, ScheduleAction, ScientificValidityReport, SystemConfig, TopAction
from envs.protocol_env import ProtocolEnv
from policies.csi_aware_scheduler import gap_cost_from_features
from policies.neural_scheduler import NeuralScheduler
from solvers.codeword_gap import factor_gap_dict, phase_invariant_rank_one_gap, procrustes_factor_error
from solvers.fd_large_array import solve_fd_large_array
from train.scheduler_training_utils import make_training_case


def config(**overrides) -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 1,
            "num_users": 1,
            "num_objects": 1,
            "num_fa": 2,
            "num_candidate_ports": 8,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "rb_frequencies": [28.0e9],
            "g_max": 1,
            "u_max": 1,
            "movement_speed": 10.0,
            "movement_power": 0.001,
            "noise_power_comm": 1.0e-6,
            "noise_power_sensing": 1.0e-6,
            "top_duration_choices": [1, 3],
            "diagnostic_duration_choices": [1, 3],
            "duration_min": 1,
            "duration_max": 3,
            "scientific_gamma_min": 0.02,
            "scientific_rate_min": 1.0e6,
            "experiment_mode": "scientific",
        }
    )
    raw.update(overrides)
    return SystemConfig.from_dict(raw)


def test_scientific_qos_cannot_be_silently_zero_and_ablation_is_labeled():
    gamma, rate, audit = resolve_scientific_qos(config(), None, None)
    assert gamma == pytest.approx(0.02)
    np.testing.assert_allclose(rate, [1.0e6])
    assert audit["no_qos_ablation"] is False
    assert audit["qos_source"] == "SystemConfig"

    with pytest.raises(ValueError, match="no_qos_ablation"):
        resolve_scientific_qos(config(), 0.0, 0.0)
    gamma, rate, audit = resolve_scientific_qos(
        config(experiment_mode="no_qos_ablation"), 0.0, 0.0
    )
    assert gamma == 0.0
    assert audit["no_qos_ablation"] is True


def test_failed_or_zero_filled_fd_result_is_scientifically_invalid():
    failed = FDResult(
        C=np.zeros((1, 1, 2, 2), dtype=complex),
        S=np.zeros((1, 2, 2), dtype=complex),
        xi=np.zeros((1, 1)),
        objective_value=np.nan,
        status="error:SolverError",
    )
    report = evaluate_scientific_validity(
        config=config(),
        rollout_complete=True,
        hard_duration_valid=True,
        finite_geometry_channel=True,
        finite_queue_state=True,
        fd_result=failed,
        hbf_result=None,
        require_hbf=False,
        backend_dataflow_pass=True,
        reward_consistency_pass=True,
        queue_conservation_pass=True,
        no_current_gap_leakage=True,
        layer1_gap_blind=True,
    )
    assert isinstance(report, ScientificValidityReport)
    assert report.scientifically_valid is False
    assert report.fd_status_accepted is False
    assert "fd_status" in report.reasons


def test_hbf_status_is_read_directly_and_missing_audit_key_cannot_default_ok():
    cfg = config()
    fd = FDResult(
        C=np.zeros((1, 1, 2, 2), dtype=complex),
        S=np.zeros((1, 2, 2), dtype=complex),
        xi=np.zeros((1, 1)),
        objective_value=0.0,
        status="optimal",
    )
    hbf = HBFResult(
        F_RF=np.eye(2, dtype=complex),
        F_BB=np.zeros((1, 2, 1), dtype=complex),
        W_hbf=np.zeros((1, 2, 1), dtype=complex),
        column_slices={"user_0": slice(0, 1), "sensing": slice(1, 1)},
        approximation_error=0.0,
        audit={
            "hbf_hardware_feasibility_pass": True,
            "hbf_power_match_pass": True,
            "hbf_power_target": 1.0,
            "hbf_factorization_residual": 0.0,
        },
        status="failed",
    )
    report = evaluate_scientific_validity(
        config=cfg,
        rollout_complete=True,
        hard_duration_valid=True,
        finite_geometry_channel=True,
        finite_queue_state=True,
        fd_result=fd,
        hbf_result=hbf,
        require_hbf=True,
        backend_dataflow_pass=True,
        reward_consistency_pass=True,
        queue_conservation_pass=True,
        no_current_gap_leakage=True,
        layer1_gap_blind=True,
    )
    assert report.hbf_status_source == "hbf_result.status"
    assert report.hbf_status_accepted is False
    assert report.scientifically_valid is False
    assert "hbf_status" in report.reasons


def test_repaired_hbf_uses_power_budget_validity_independent_of_exact_match():
    cfg = config()
    fd = FDResult(
        C=np.zeros((1, 1, 2, 2), dtype=complex),
        S=np.zeros((1, 2, 2), dtype=complex),
        xi=np.zeros((1, 1)),
        objective_value=0.0,
        status="optimal",
    )
    hbf = HBFResult(
        F_RF=np.eye(2, dtype=complex),
        F_BB=np.zeros((1, 2, 1), dtype=complex),
        W_hbf=np.zeros((1, 2, 1), dtype=complex),
        column_slices={"user_0": slice(0, 1), "sensing": slice(1, 1)},
        approximation_error=0.0,
        audit={
            "hbf_hardware_feasibility_pass": True,
            "hbf_power_match_pass": False,
            "hbf_power_budget_pass": True,
            "hbf_digital_repair_mode": "qos_repair",
            "hbf_power_target": 1.0,
            "hbf_factorization_residual": 0.0,
        },
        status="ok",
    )

    report = evaluate_scientific_validity(
        config=cfg,
        rollout_complete=True,
        hard_duration_valid=True,
        finite_geometry_channel=True,
        finite_queue_state=True,
        fd_result=fd,
        hbf_result=hbf,
        require_hbf=True,
        backend_dataflow_pass=True,
        reward_consistency_pass=True,
        queue_conservation_pass=True,
        no_current_gap_leakage=True,
        layer1_gap_blind=True,
    )

    assert report.hbf_power_match_pass is True
    assert report.scientifically_valid is True


def test_backend_reward_uses_only_matching_qos_residual():
    cfg = config(fast_reward_sensing_weight=0.0, fast_reward_rate_weight=0.0, fast_reward_queue_weight=0.0, fast_reward_slack_weight=1.0, fast_reward_slack_ref=1.0)
    schedule = ScheduleAction(np.array([[True]]), np.array([[False]]))
    hbf_metric = FastMetrics(
        sinr=np.array([[0.0]]),
        rate_per_user=np.array([0.0]),
        sensing_score=0.0,
        total_power=1.0,
        backend="HBF",
        qos_residual=np.array([[2.0]]),
    )
    reward, terms = compute_fast_reward(
        hbf_metric,
        rate_min=np.zeros(1),
        queue_lengths=np.zeros(1),
        fd_result=None,
        schedule=schedule,
        config=cfg,
    )
    assert reward == pytest.approx(-2.0)
    assert terms["qos_residual_backend"] == "HBF"
    with pytest.raises(ValueError, match="cross-wiring"):
        compute_fast_reward(
            hbf_metric,
            rate_min=np.zeros(1),
            queue_lengths=np.zeros(1),
            fd_result=FDResult(None, None, np.array([[9.0]]), 0.0, "optimal"),
            schedule=schedule,
            config=cfg,
        )


def test_gap_cost_has_documented_monotonic_directions():
    base = np.array([[0.1, 0.1, 0.1, 0.9, 0.5, 0.0]])
    worse_chordal = base.copy(); worse_chordal[0, 0] = 0.8
    better_gain = base.copy(); better_gain[0, 3] = 1.0; better_gain[0, 4] = 0.0
    assert gap_cost_from_features(worse_chordal)[0] > gap_cost_from_features(base)[0]
    assert gap_cost_from_features(better_gain)[0] < gap_cost_from_features(base)[0]


def test_gain_loss_db_distinguishes_orders_of_magnitude():
    fd = np.array([1.0 + 0.0j, 0.0j])
    losses = []
    for ratio in (1.0e-2, 1.0e-3, 1.0e-5):
        hbf = np.sqrt(ratio) * fd
        losses.append(phase_invariant_rank_one_gap(fd, hbf, fd)["gain_loss_db"])
    assert losses[0] < losses[1] < losses[2]


def test_high_rank_gap_is_basis_rotation_invariant():
    rng = np.random.default_rng(7)
    factor = rng.normal(size=(8, 3)) + 1j * rng.normal(size=(8, 3))
    unitary, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    rotated = factor @ unitary
    assert procrustes_factor_error(factor, rotated) < 1.0e-10
    gap = factor_gap_dict(factor, rotated, rng.normal(size=8), 1.0e-12)
    assert gap["primary_gap_kind"] == "high_rank_subspace"
    assert gap["subspace_gap"] < 1.0e-10


def test_queue_ledger_conserves_bits_and_clips_service():
    ledger = apply_queue_interval(
        queue_before=np.array([10.0]),
        arrivals_before_service=np.array([5.0]),
        arrivals_after_service=np.array([3.0]),
        offered_service=np.array([100.0]),
        queue_max_bits=20.0,
        backend="HBF",
        phase="data",
        interval_index=0,
    )
    assert ledger.actual_served[0] == 15.0
    assert ledger.unused_service[0] == 85.0
    assert ledger.queue_after[0] == 3.0
    assert ledger.conservation_pass


def test_sparse_duration_sampling_and_snapshot_round_trip():
    cfg = config()
    env = ProtocolEnv(config=cfg, gamma_min=None, rate_min=None, fd_backend="large_array")
    snapshot = env.get_full_snapshot()
    first = env.step_top(TopAction(np.array([[1], [0]]), 3))
    env.restore_full_snapshot(snapshot)
    second = env.step_top(TopAction(np.array([[1], [0]]), 3))
    assert first.reward == pytest.approx(second.reward)
    np.testing.assert_allclose(first.queue_lengths, second.queue_lengths)
    assert set(cfg.top_duration_choices) == {1, 3}


def test_large_array_backend_does_not_require_dense_grams():
    cfg = config()
    h = np.array([[[1.0 + 0.0j, 0.5j]]])
    a = np.array([[[0.2 + 0.0j, 1.0 + 0.0j]]])
    from core.types import ChannelBatch

    channel = ChannelBatch(h=h, a=a, H=None, A=None)
    schedule = ScheduleAction(np.array([[True]]), np.array([[True]]))
    result = solve_fd_large_array(channel, schedule, cfg, gamma_min=0.02)
    assert result.status == "large_array_power_optimized"
    assert result.C.shape[-1] == 2


def test_switching_is_partitioned_and_each_interval_has_a_conserving_ledger():
    cfg = config(
        movement_speed=1.0,
        switching_service_mode="partial_service_survivors",
        switching_phase_scheduler_mode="adaptive_latest_csi",
        switching_phase_reoptimize_fd=True,
        fd_backend="large_array",
        initial_queue_bits=1.0e7,
        queue_max_bits=2.0e7,
        traffic_arrival_lambda=0.0,
        layer2_gap_input_mode="disabled",
    )
    env = ProtocolEnv(config=cfg, gamma_min=None, rate_min=None, fd_backend="large_array")
    action = TopAction(np.array([[7], [0]]), 1)
    result = env.step_top(action)
    expected = switching_interval_durations(result.tau_sw, cfg)
    assert len(env.last_switching_interval_records) == len(expected)
    assert len(expected) > 1
    np.testing.assert_allclose(
        [row["duration"] for row in env.last_switching_interval_records], expected
    )
    assert all(
        row["queue_ledger"].conservation_pass
        for row in env.last_switching_interval_records
    )
    times = [row["absolute_time"] for row in env.last_switching_interval_records]
    assert np.all(np.diff(times) > 0.0)


def test_gap_enabled_pretraining_contains_nontrivial_gap_and_changes_model_input():
    cfg = config(
        num_fa=4,
        num_active_ports=4,
        num_rf_chains=2,
        hbf_architecture="legacy_fixed_ps",
        hbf_num_rf_chains=2,
        layer2_gap_input_mode="predecision",
    )
    args = type(
        "Args",
        (),
        {
            "scatterers_per_link": 1,
            "initial_queue_load_max": 0.1,
            "user_speed_mps": 0.0,
            "target_speed_mps": 0.0,
            "rate_min": 1.0e6,
        },
    )()
    case = make_training_case(cfg, args, np.random.default_rng(19))
    assert case["pre_gap_comm"] is not None
    assert case["pre_gap_sense"] is not None
    assert np.any(case["pre_gap_comm"] > 1.0e-8) or np.any(
        case["pre_gap_sense"] > 1.0e-8
    )
    assert np.all(case["gap_valid_masks"]["comm"])

    model = NeuralScheduler(cfg, random_seed=3)
    with_gap = model.build_features(
        case["csi"], case["q_buf"], case["rate_violation"], case["sensing_history"]
    )
    csi_no_gap = dataclasses.replace(
        case["csi"], pre_gap_comm=np.zeros_like(case["pre_gap_comm"]),
        pre_gap_sense=np.zeros_like(case["pre_gap_sense"])
    )
    without_gap = model.build_features(
        csi_no_gap, case["q_buf"], case["rate_violation"], case["sensing_history"]
    )
    assert any(not np.allclose(a, b) for a, b in zip(with_gap, without_gap))
