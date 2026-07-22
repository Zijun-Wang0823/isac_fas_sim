from __future__ import annotations

import time

import numpy as np

import diagnostics.layer1_updates_003_004_continuation as continuation

from diagnostics.layer1_updates_003_004_continuation import (
    aggregate_phase1_usage,
    assert_fresh_on_policy_hashes,
    git_artifact_exclusion_reason,
    policy_degradation_guard,
    position_continuity_gate,
    stable_sigmoid,
    update_fits_runtime_budget,
)


def test_phase1_usage_aggregates_zero_slack_direct_success():
    rows = [
        {
            "phase1_invoked": True,
            "phase1_zero_slack": True,
            "phase1_recovery": True,
            "direct_phase2_success": True,
            "cold_retry_status": "not_run",
            "fallback_status": "not_used",
            "phase1_runtime_seconds": 2.0,
            "phase2_runtime_seconds": 4.0,
        },
        {
            "phase1_invoked": True,
            "phase1_zero_slack": True,
            "phase1_recovery": True,
            "direct_phase2_success": True,
            "cold_retry_status": "not_run",
            "fallback_status": "not_used",
            "phase1_runtime_seconds": 4.0,
            "phase2_runtime_seconds": 8.0,
        },
    ]
    result = aggregate_phase1_usage(rows)
    assert result["phase1_invocation_fraction"] == 1.0
    assert result["phase1_zero_slack_fraction"] == 1.0
    assert result["direct_phase2_success_fraction"] == 1.0
    assert result["cold_retry_fraction"] == 0.0
    assert result["fallback_fraction"] == 0.0
    assert result["median_phase1_runtime_seconds"] == 3.0
    assert result["mean_total_m4_runtime_seconds"] == 9.0


def test_fresh_on_policy_hash_gate_rejects_update2_reuse():
    transitions = {3: []}
    with np.testing.assert_raises(RuntimeError):
        assert_fresh_on_policy_hashes(
            3,
            ["old", "b", "c", "d"],
            ["old"],
            transitions,
        )


def test_fresh_on_policy_hash_gate_rejects_update3_reuse_in_update4():
    transitions = {
        3: [
            {"transition_hash": "a"},
            {"transition_hash": "b"},
            {"transition_hash": "c"},
            {"transition_hash": "d"},
        ]
    }
    with np.testing.assert_raises(RuntimeError):
        assert_fresh_on_policy_hashes(
            4,
            ["a", "e", "f", "g"],
            ["old"],
            transitions,
        )


def test_duration_mask_does_not_waive_position_continuity():
    class Actor:
        gradients_finite = True

    class Critic:
        gradients_finite = True

    class Update:
        actor = Actor()
        critic = Critic()

    rows = [
        {"layer": "position_head", "finite": True, "nonzero": True},
        {"layer": "position_log_std", "finite": True, "nonzero": True},
        {"layer": "position_trunk_all", "finite": True, "nonzero": True},
    ]
    assert position_continuity_gate(Update(), 1e-4, rows)["passed"]
    assert not position_continuity_gate(Update(), 0.0, rows)["passed"]


def test_policy_degradation_guard_detects_all_states_below_40_percent():
    evaluations = [
        {"reward_fraction_change_from_checkpoint_002": -0.41},
        {"reward_fraction_change_from_checkpoint_002": -0.60},
    ]
    result = policy_degradation_guard(3, evaluations, [])
    assert result["failed"]
    assert result["all_matched_decline_more_than_40_percent"]


def test_policy_degradation_guard_detects_two_consecutive_mean_declines():
    evaluations = [
        {"reward_fraction_change_from_checkpoint_002": -0.31},
        {"reward_fraction_change_from_checkpoint_002": -0.35},
    ]
    prior = [{"degradation_guard": {"mean_reward_fraction_change": -0.32}}]
    result = policy_degradation_guard(4, evaluations, prior)
    assert result["failed"]
    assert result["consecutive_mean_decline_more_than_30_percent"]


def test_git_artifact_filter_excludes_checkpoints_arrays_and_large_files():
    assert git_artifact_exclusion_reason("checkpoint_004/model.json", 10) == (
        "checkpoint_or_cache"
    )
    assert git_artifact_exclusion_reason("model.npz", 10) == (
        "binary_checkpoint_or_array"
    )
    assert git_artifact_exclusion_reason("report.csv", 26 * 1024 * 1024) == (
        "over_25mb"
    )
    assert git_artifact_exclusion_reason("report.csv", 100) == ""


def test_runtime_forecast_requires_room_for_update4():
    rows = [
        {
            "total_update_cycle_seconds": 1000.0,
            "matched_evaluation_seconds": 300.0,
        }
    ]
    started = time.perf_counter()
    assert update_fits_runtime_budget(4, started, 10000.0, rows, 100.0)
    assert not update_fits_runtime_budget(4, started, 1000.0, rows, 100.0)


def test_stable_sigmoid_handles_large_logits():
    assert stable_sigmoid(1000.0) == 1.0
    assert stable_sigmoid(-1000.0) == 0.0


def test_failed_transition_rate_domain_export_receives_config(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    directory = run_dir / "failed_transitions" / "failure_000"
    directory.mkdir(parents=True)
    package = {
        "fast_records": [],
        "warning_records": [],
        "exception_type": "RuntimeError",
        "exception_message": "synthetic safety failure",
        "update": 4,
        "global_step": 12,
        "state_observation_hash": "state",
    }
    continuation.atomic_write_pickle(directory / "full_replay_package.pkl", package)
    expected_config = object()
    observed = {}

    def fake_rate_rows(records, config):
        observed["records"] = records
        observed["config"] = config
        return []

    monkeypatch.setattr(continuation, "derive_rate_domain_rows", fake_rate_rows)
    monkeypatch.setattr(continuation, "collect_solver_attempts", lambda records: [])
    monkeypatch.setattr(continuation, "relative_path", lambda path: str(path))
    manifest = {
        "schema_version": "layer1_failed_transition_manifest_v1",
        "failures": [],
    }

    summary, phase_rows = continuation.finalize_failed_transition_artifacts(
        run_dir, directory, manifest, package, expected_config
    )

    assert observed == {"records": [], "config": expected_config}
    assert phase_rows == []
    assert summary["exception_message"] == "synthetic safety failure"
    assert manifest["failures"] == [summary]
