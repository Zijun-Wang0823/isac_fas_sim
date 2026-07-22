import numpy as np

from diagnostics.hbf_architecture_search import (
    architecture_candidates,
    assert_unique_rows,
    global_rank_energy,
    local_cluster_rank_energy,
    pareto_front,
    select_architecture,
)
import pytest


def test_global_and_local_rank_energy_known_matrix():
    matrix = np.diag([4.0, 3.0, 0.0]).astype(complex)
    assert global_rank_energy(matrix, 1) == 16.0 / 25.0
    rows = np.vstack([matrix, matrix])
    clusters = np.array([0, 0, 0, 1, 1, 1])
    local = local_cluster_rank_energy(rows, clusters, 1)
    np.testing.assert_allclose(local, [16.0 / 25.0, 16.0 / 25.0])


def test_candidate_manifest_contains_required_rf_and_ttd_options():
    candidates = architecture_candidates(num_fa=128, active_per_fa=8)
    names = {candidate["name"] for candidate in candidates}
    assert {"LEGACY_FIXED_PS_128", "OPTIMIZED_PS_128", "TTD_96_Q2", "TTD_64_CLUSTER4_Q4", "TTD_32_CLUSTER4_Q2"} <= names


def test_pareto_and_selection_choose_smallest_passing_hardware():
    rows = [
        {"name": "a", "num_rf_chains": 128, "num_ttd": 256, "median_rate_ratio": 0.95, "p10_rate_ratio": 0.9, "median_sensing_ratio": 0.9, "p10_sensing_ratio": 0.8, "qos_retention": 1.0, "power_match_pass_rate": 1.0, "solver_success_rate": 1.0, "runtime_s": 3.0, "correctness_pass": True},
        {"name": "b", "num_rf_chains": 64, "num_ttd": 512, "median_rate_ratio": 0.92, "p10_rate_ratio": 0.82, "median_sensing_ratio": 0.87, "p10_sensing_ratio": 0.72, "qos_retention": 0.95, "power_match_pass_rate": 1.0, "solver_success_rate": 1.0, "runtime_s": 2.0, "correctness_pass": True},
        {"name": "c", "num_rf_chains": 64, "num_ttd": 256, "median_rate_ratio": 0.91, "p10_rate_ratio": 0.81, "median_sensing_ratio": 0.86, "p10_sensing_ratio": 0.71, "qos_retention": 0.94, "power_match_pass_rate": 1.0, "solver_success_rate": 1.0, "runtime_s": 1.8, "correctness_pass": True},
        {"name": "d", "num_rf_chains": 32, "num_ttd": 256, "median_rate_ratio": 0.7, "p10_rate_ratio": 0.5, "median_sensing_ratio": 0.7, "p10_sensing_ratio": 0.5, "qos_retention": 0.5, "power_match_pass_rate": 1.0, "solver_success_rate": 1.0, "runtime_s": 1.0, "correctness_pass": True},
    ]

    selected = select_architecture(rows, dataset_is_smoke=False)
    front = pareto_front(rows)

    assert selected["name"] == "c"
    assert "d" in {row["name"] for row in front}


def test_smoke_dataset_never_selects_final_default():
    passing = [{"name": "x", "num_rf_chains": 64, "num_ttd": 256, "median_rate_ratio": 1.0, "p10_rate_ratio": 1.0, "median_sensing_ratio": 1.0, "p10_sensing_ratio": 1.0, "qos_retention": 1.0, "power_match_pass_rate": 1.0, "solver_success_rate": 1.0, "runtime_s": 1.0, "correctness_pass": True}]
    assert select_architecture(passing, dataset_is_smoke=True) is None


def test_duplicate_scientific_rows_raise_instead_of_being_dropped():
    rows = [
        {"split": "search", "snapshot_id": "s0", "name": "candidate"},
        {"split": "search", "snapshot_id": "s0", "name": "candidate"},
    ]
    with pytest.raises(AssertionError, match="duplicate scientific row"):
        assert_unique_rows(rows, ("split", "snapshot_id", "name"), "audit")
