from __future__ import annotations

import dataclasses
import inspect
import json

import numpy as np
import pytest

from core.config import load_config
from core.ports import repair_or_raise_invalid_ports
from core.types import SystemConfig, TopAction
from diagnostics import movement_candidate_coverage_audit as audit
from envs.protocol_env import ProtocolEnv
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from train.stage1_common import (
    DEFAULT_STAGE1_CONFIG,
    config_hash,
    heuristic_layer2_checksum,
    load_stage1_config,
)


def _small_config(*, num_fa: int = 8, active_per_fa: int = 2) -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    active = num_fa * active_per_fa
    raw.update(
        {
            "num_rb": 1,
            "num_users": 2,
            "num_objects": 1,
            "num_fa": num_fa,
            "num_candidate_ports": 24,
            "num_active_ports_per_fa": active_per_fa,
            "num_active_ports": active,
            "num_rf_chains": min(8, active),
            "hbf_num_rf_chains": min(8, active),
            "rb_frequencies": [28.0e9],
            "top_duration_choices": [2],
            "diagnostic_duration_choices": [2],
            "duration_min": 2,
            "duration_max": 2,
            "top_move_deltas": list(audit.DISPLACEMENTS),
            "max_moved_fas_per_epoch": min(4, num_fa),
            "max_moved_active_ports_per_fa": min(2, active_per_fa),
            "g_max": 2,
            "u_max": 1,
            "p_max": 2.0,
            "movement_speed": 10.0,
            "movement_power": 0.001,
            "noise_power_comm": 1.0e-3,
            "noise_power_sensing": 1.0e-3,
        }
    )
    return SystemConfig.from_dict(raw)


def _ranked_universe(config: SystemConfig, base: np.ndarray):
    universe = audit.construct_atomic_universe(base, config)
    ordered = sorted(universe, key=lambda candidate: candidate.final_placement_hash)
    rank = {candidate.candidate_id: index for index, candidate in enumerate(ordered, 1)}
    return [
        dataclasses.replace(
            candidate,
            screening_score=-float(rank[candidate.candidate_id]),
            screening_rank=rank[candidate.candidate_id],
        )
        for candidate in universe
    ]


def test_atomic_universe_is_legal_and_deduplicated():
    config = _small_config(num_fa=8, active_per_fa=2)
    base = np.tile(np.asarray([6, 14], dtype=np.int64), (config.num_fa, 1))

    universe = audit.construct_atomic_universe(base, config)

    assert universe
    assert len({candidate.final_placement_hash for candidate in universe}) == len(universe)
    assert {np.sign(candidate.displacement) for candidate in universe} == {-1, 1}
    for candidate in universe:
        placement = candidate.placement(base, config)
        assert candidate.old_candidate_port_index + candidate.displacement == candidate.new_candidate_port_index
        assert np.count_nonzero(np.any(placement != base, axis=1)) == 1
        assert np.unique(placement[candidate.fa_index]).size == config.num_active_ports_per_fa
        assert np.array_equal(placement, repair_or_raise_invalid_ports(placement, config))
        assert audit.placement_hash(placement) == candidate.final_placement_hash


def test_stratified_selection_is_deterministic_and_covers_all_strata():
    config = _small_config(num_fa=32, active_per_fa=4)
    base = np.tile(np.asarray([4, 9, 14, 19], dtype=np.int64), (config.num_fa, 1))
    universe = _ranked_universe(config, base)

    first = audit.deterministic_stratified_selection(universe)
    second = audit.deterministic_stratified_selection(universe)
    stage_b = audit.selection_coverage(first[:64])
    stage_c = audit.selection_coverage(first)

    assert [row["candidate_id"] for row in first] == [row["candidate_id"] for row in second]
    assert len({row["final_placement_hash"] for row in first}) == 256
    assert stage_b["represented_slots"] == [0, 1, 2, 3]
    assert set(stage_b["represented_displacements"]) == set(audit.DISPLACEMENTS)
    assert stage_b["positive_direction_count"] > 0
    assert stage_b["negative_direction_count"] > 0
    assert stage_b["outside_top_screen_64_count"] > 0
    assert stage_c["represented_fas"] == config.num_fa
    assert stage_c["represented_slots"] == [0, 1, 2, 3]
    assert set(stage_c["represented_displacements"]) == set(audit.DISPLACEMENTS)


def test_coordinated_pairs_change_two_distinct_fas_and_are_unique():
    config = _small_config(num_fa=16, active_per_fa=2)
    base = np.tile(np.asarray([6, 14], dtype=np.int64), (config.num_fa, 1))
    candidates = _ranked_universe(config, base)[:128]
    rows = [
        {
            "candidate_id": candidate.candidate_id,
            "scientifically_valid": True,
            "delta_top_reward": -index / 1000.0,
            "delta_sensing": (index % 17) / 100.0,
            "delta_queue_end": -float(index % 23),
            "switching_time": abs(candidate.displacement),
            "switching_energy": abs(candidate.displacement) / 1000.0,
        }
        for index, candidate in enumerate(candidates)
    ]

    pairs = audit.construct_coordinated_candidates(base, config, candidates, rows, limit=64)

    assert len(pairs) == 64
    assert len({pair.final_placement_hash for pair in pairs}) == len(pairs)
    assert set(pair.selection_basis for pair in pairs) == {
        "exact_reward",
        "sensing_gain",
        "queue_improvement",
        "low_switching_cost",
    }
    for pair in pairs:
        placement = pair.placement(base, config)
        assert pair.first.fa_index != pair.second.fa_index
        assert np.count_nonzero(np.any(placement != base, axis=1)) == 2
        assert audit.placement_hash(placement) == pair.final_placement_hash


def test_snapshot_restore_reproduces_stay_baseline():
    config = _small_config(num_fa=2, active_per_fa=1)
    env = ProtocolEnv(config=config, gamma_min=0.01, use_hbf=False)
    snapshot = env.get_full_snapshot()
    snapshot_hash = audit._snapshot_hash(snapshot)
    stay = TopAction(env.previous_indices.copy(), duration=2)

    first = env.step_top(stay)
    env.restore_full_snapshot(snapshot)
    restored_hash = audit._snapshot_hash(env.get_full_snapshot())
    second = env.step_top(stay)

    assert restored_hash == snapshot_hash
    assert second.reward == pytest.approx(first.reward, abs=1.0e-12)
    assert np.array_equal(second.queue_arrivals, first.queue_arrivals)
    assert np.array_equal(second.queue_lengths, first.queue_lengths)


def test_semantic_snapshot_hashes_ignore_scheduler_config_pickle_identity():
    config = _small_config(num_fa=2, active_per_fa=1)
    first = ProtocolEnv(config=config, gamma_min=0.01, use_hbf=False).get_full_snapshot()
    copied_config = SystemConfig.from_dict(dataclasses.asdict(config))
    second = ProtocolEnv(
        config=copied_config, gamma_min=0.01, use_hbf=False
    ).get_full_snapshot()

    assert audit._snapshot_component_hashes(first) == audit._snapshot_component_hashes(second)


def test_resume_accepts_one_completed_result_without_duplicate_rows(tmp_path):
    result_dir = tmp_path / "scenario_00" / "atomic_results"
    result_dir.mkdir(parents=True)
    result = {
        "scenario": 0,
        "candidate_id": "candidate-a",
        "final_placement_hash": "placement-a",
        "cumulative_index": 1,
        "scientifically_valid": True,
    }
    path = result_dir / "001_candidate-a.json"
    path.write_text(json.dumps(result), encoding="utf-8")

    assert audit._valid_existing_result(path, "candidate-a", "placement-a")
    rows = audit._load_result_rows(tmp_path, "atomic")
    assert len(rows) == 1
    assert rows[0]["candidate_id"] == "candidate-a"


def test_discovery_curve_keeps_original_and_atomic_budgets_separate():
    baseline = [
        {
            "scenario": scenario,
            "delta_top_reward": 0.01 if scenario == 9 else -0.02,
        }
        for scenario in range(audit.SCENARIO_COUNT)
    ]
    atomic_rows = [
        {
            "scenario": 0,
            "candidate_id": "positive-at-64",
            "cumulative_index": 64,
            "delta_top_reward": 0.02,
            "scientifically_valid": True,
        },
        {
            "scenario": 1,
            "candidate_id": "positive-at-128",
            "cumulative_index": 100,
            "delta_top_reward": 0.03,
            "scientifically_valid": True,
        },
    ]

    curve = audit.calculate_discovery_curve(baseline, 128, atomic_rows, [])

    assert curve[0]["positive_scenario_count"] == 1
    assert curve[1]["positive_scenario_count"] == 2
    assert curve[1]["atomic_only_positive_scenario_count"] == 1
    assert curve[1]["valid_original_structured_evaluations"] == 128
    assert curve[1]["valid_new_atomic_evaluations"] == 1
    assert curve[2]["positive_scenario_count"] == 3
    assert curve[2]["new_atomic_candidates_per_scenario"] == 128


def test_frozen_layer2_config_identity_and_no_training_entrypoint():
    config = load_stage1_config(DEFAULT_STAGE1_CONFIG, seed=101)
    before_hash = config_hash(config)
    scheduler = HeuristicCSIAwareScheduler(config)
    before_layer2 = heuristic_layer2_checksum(scheduler, config)
    base = np.tile(
        np.arange(config.num_active_ports_per_fa, dtype=np.int64),
        (config.num_fa, 1),
    )

    universe = audit.construct_atomic_universe(base, config)
    _ = audit.deterministic_stratified_selection(_ranked_universe(config, base))

    assert universe
    assert config_hash(config) == before_hash == audit.EXPECTED_CONFIG_HASH
    assert heuristic_layer2_checksum(scheduler, config) == before_layer2
    source = inspect.getsource(audit)
    assert "run_training(" not in source
    assert "train_layer1_frozen_heuristic" not in source
