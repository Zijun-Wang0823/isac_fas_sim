from __future__ import annotations

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from diagnostics.identity_stage2_update5 import (
    EXPECTED_GAP_SCHEMA,
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    HISTORICAL_CHECKPOINT_005,
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    SOURCE_CHECKPOINT,
    attach_canonical_identity,
    checkpoint_fingerprint,
    fingerprints_match,
    optimizer_summary,
    runtime_solver_audit,
    validate_checkpoint_destination,
    validate_source_checkpoint_path,
)
from diagnostics.finalize_identity_stage2_update5 import (
    complete_fairness_audit,
    merge_solver_audits,
)
from diagnostics.soft_fairness_updates_005_006 import (
    compact_transition_package,
)
from solvers.hbf_communication_preservation import (
    full_covariance_sensing_first_hbf_config,
)
from train.continuous_stage1_common import semantic_value_sha256


def _interval() -> dict:
    return {
        "m4_stage2_parameterization_used": (
            IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
        "M4_effective_hash": EXPECTED_M4_HASH,
        "hbf_algorithm_hash_schema": EXPECTED_M4_SCHEMA,
        "realized_gap_schema_version": EXPECTED_GAP_SCHEMA,
        "gram_basis_hash_by_rb": ["basis"],
        "stage2_candidate_attempt_count": 1,
        "stage2_retry_count": 0,
        "stage2_fallback_used": False,
        "stage2_invalid_candidate_count": 0,
        "hard_postchecks_all_passed": True,
        "raw_covariance_power_valid": True,
        "physical_power_budget_valid": True,
        "factorized_hbf_gamma_fraction": 1.0,
        "active_user_rate_target_fraction": 1.0,
        "factorization_valid": True,
        "actual_hbf_reward_authority_confirmed": True,
        "actual_hbf_metric_available": True,
        "stage2_runtime_seconds": 2.5,
    }


def _canonical() -> dict:
    return {
        "canonical_data_hash": "canonical",
        "finite": True,
        "matrix_shape": [2, 2],
        "matrix_nnz": 2,
    }


def test_explicit_source_checkpoint_selection_rejects_historical_checkpoint():
    validate_source_checkpoint_path(SOURCE_CHECKPOINT)
    with pytest.raises(ValueError, match="explicit migrated checkpoint 004"):
        validate_source_checkpoint_path(HISTORICAL_CHECKPOINT_005)


def test_new_checkpoint_destination_is_run_specific(tmp_path: Path):
    validate_checkpoint_destination(tmp_path / "checkpoint_005")
    with pytest.raises(ValueError, match="historical checkpoint"):
        validate_checkpoint_destination(HISTORICAL_CHECKPOINT_005)
    with pytest.raises(ValueError, match="must be checkpoint_005"):
        validate_checkpoint_destination(tmp_path / "checkpoint_006")


def test_compact_transition_context_uses_the_atomic_helper_contract(tmp_path: Path):
    package = {
        "schema_version": "test",
        "update": 5,
        "transition_offset": 0,
        "global_step": 16,
        "source_checkpoint": str(SOURCE_CHECKPOINT),
        "source_policy_hash": "actor",
        "source_critic_hash": "critic",
        "pre_action_continuation_state": {"step": 16},
        "post_action_state_identifier": "post",
        "policy_rng_state": {"state": 1},
        "numpy_rng_state": ("numpy",),
        "python_rng_state": ("python",),
        "exported_transition": {"transition_hash": "transition"},
        "interval_provenance": [],
        "fairness_diagnostics": [],
        "advisory_audit": [],
        "runtime_breakdown": {},
    }
    compact = compact_transition_package(
        package, tmp_path / "transition.pkl"
    )
    assert compact["transition_offset"] == 0
    assert compact["transition_hash"] == "transition"


def test_atomic_transition_export_preserves_validated_interval_audit():
    source = (
        Path(__file__).resolve().parents[1]
        / "diagnostics"
        / "layer1_updates_003_004_continuation.py"
    ).read_text(encoding="utf-8")
    module = ast.parse(source)
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "collect_forced_duration_transition_atomic"
    )
    exported = next(
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "exported"
            for target in node.targets
        )
        and isinstance(node.value, ast.Dict)
    )
    keys = {
        key.value
        for key in exported.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }
    assert "hbf_interval_audit" in keys


def test_checkpoint_fingerprint_detects_any_byte_change(tmp_path: Path):
    checkpoint = tmp_path / "checkpoint_005"
    checkpoint.mkdir()
    artifact = checkpoint / "metadata.json"
    artifact.write_text("first", encoding="ascii")
    before = checkpoint_fingerprint(checkpoint)
    assert before["eligible_for_automatic_selection"] is False
    assert before["source_learner"] is False
    assert fingerprints_match(before, checkpoint_fingerprint(checkpoint))
    artifact.write_text("second", encoding="ascii")
    assert not fingerprints_match(before, checkpoint_fingerprint(checkpoint))


def test_identity_interval_gate_accepts_one_exact_stage2_solve():
    row = {
        "evaluation_valid": True,
        "hbf_interval_audit": [_interval(), _interval()],
    }
    gate = attach_canonical_identity(row, [_canonical(), _canonical()])
    assert gate["all_checks_pass"]
    assert row["evaluation_valid"]
    assert [
        interval["canonical_stage2_problem_hash"]
        for interval in row["hbf_interval_audit"]
    ] == ["canonical", "canonical"]


def test_identity_interval_gate_tracks_switching_service_separately():
    normal0 = {**_canonical(), "fast_interval": 0}
    normal1 = {
        **_canonical(),
        "fast_interval": 1,
        "canonical_data_hash": "canonical-1",
    }
    switching = {
        **_canonical(),
        "fast_interval": -1,
        "canonical_data_hash": "switching",
    }
    row = {
        "evaluation_valid": True,
        "hbf_interval_audit": [_interval(), _interval()],
    }
    gate = attach_canonical_identity(
        row, [switching, normal0, normal1]
    )
    assert gate["all_checks_pass"]
    assert len(row["normal_stage2_canonical_attempts"]) == 2
    assert len(row["switching_stage2_canonical_attempts"]) == 1


def test_identity_interval_gate_rejects_basis_or_attempt_expansion():
    interval = _interval()
    interval["m4_stage2_parameterization_used"] = "gram_whitened_zero_slack"
    interval["stage2_candidate_attempt_count"] = 2
    interval["stage2_retry_count"] = 1
    row = {"evaluation_valid": True, "hbf_interval_audit": [interval]}
    gate = attach_canonical_identity(row, [_canonical(), _canonical()])
    assert not gate["all_checks_pass"]
    assert not row["evaluation_valid"]
    assert not gate["canonical_attempt_count_equals_interval_count"]
    assert not gate["all_intervals_identity"]
    assert not gate["exactly_one_stage2_attempt_per_interval"]


def test_runtime_audit_counts_stage2_contract_without_accepting_invalid():
    row = {
        "hbf_interval_audit": [_interval()],
        "stage2_canonical_attempts": [_canonical()],
        "invalid_log2_warning_count": 0,
    }
    audit = runtime_solver_audit([row], [], [], [])
    assert audit["valid_interval_count"] == 1
    assert audit["stage2_solver_attempt_count"] == 1
    assert audit["canonical_stage2_solve_count"] == 1
    assert audit["stage2_retry_count"] == 0
    assert audit["stage2_fallback_count"] == 0
    assert audit["invalid_candidate_count"] == 0
    assert audit["accepted_invalid_covariance_count"] == 0


def test_identity_remains_the_static_production_basis():
    config = full_covariance_sensing_first_hbf_config()
    assert (
        config.m4_stage2_parameterization
        == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
    )


def test_identity_gate_does_not_repair_or_normalize_nonfinite_values():
    interval = copy.deepcopy(_interval())
    interval["factorized_hbf_gamma_fraction"] = float("nan")
    row = {"hbf_interval_audit": [interval]}
    gate = attach_canonical_identity(row, [_canonical()])
    assert not gate["hard_physical_checks"]
    assert not gate["all_checks_pass"]


def test_optimizer_summary_uses_parameter_array_schema():
    actor = SimpleNamespace(
        actor_loss=1.0,
        entropy=0.5,
        gradient_norm=0.4,
        position_head_gradient_norm=0.3,
        position_trunk_gradient_norm=0.2,
        position_trunk_gradient_norm_by_layer={"trunk": 0.2},
        stay_head_gradient_norm=0.1,
        duration_head_gradient_norm=0.0,
        duration_head_policy_gradient_masked=True,
        forward_backward_seconds=0.01,
        optimizer_step_seconds=0.02,
    )
    critic = SimpleNamespace(
        critic_loss=2.0,
        gradient_norm=0.6,
        forward_backward_seconds=0.03,
        optimizer_step_seconds=0.04,
    )
    update = SimpleNamespace(
        actor=actor,
        critic=critic,
        returns=np.asarray([1.0]),
        advantages=np.asarray([0.5]),
        normalized_advantages=np.asarray([0.0]),
        bootstrap_values=np.asarray([0.0]),
        advantage_normalization_fallback=False,
        consumed_transitions=4,
        gae_seconds=0.01,
    )
    parameter_rows = [
        {
            "network": "actor",
            "layer": "__all__",
            "absolute_parameter_change_l2": 0.2,
        },
        {
            "network": "actor",
            "layer": "position_weight",
            "absolute_parameter_change_l2": 0.1,
        },
        {
            "network": "actor",
            "layer": "position_bias",
            "absolute_parameter_change_l2": 0.05,
        },
        {
            "network": "critic",
            "layer": "__all__",
            "absolute_parameter_change_l2": 0.3,
        },
    ]
    summary = optimizer_summary(
        update,
        {"all_checks_pass": True},
        [],
        parameter_rows,
        0.12,
        {"actor": {"position_log_std": np.asarray([-1.0, -0.5])}},
        {"actor_optimizer_step": 4, "critic_optimizer_step": 4},
        {"actor_optimizer_step": 5, "critic_optimizer_step": 5},
    )
    assert summary["position_log_std_statistics"] == {
        "minimum": -1.0,
        "median": -0.75,
        "mean": -0.75,
        "maximum": -0.5,
    }
    assert summary["actor_counter_before"] == 4
    assert summary["actor_counter_after"] == 5


def test_semantic_checkpoint_hash_ignores_pickle_alias_layout():
    shared = np.asarray([1.0, 2.0])
    aliased = {"left": shared, "right": shared}
    reconstructed = {
        "right": np.asarray([1.0, 2.0]),
        "left": np.asarray([1.0, 2.0]),
    }
    assert semantic_value_sha256(aliased) == semantic_value_sha256(
        reconstructed
    )


def test_solver_closeout_merges_disjoint_interval_audits():
    left = runtime_solver_audit(
        [
            {
                "hbf_interval_audit": [_interval()],
                "stage2_canonical_attempts": [_canonical()],
                "normal_stage2_canonical_attempts": [_canonical()],
            }
        ],
        [],
        [],
        [],
    )
    right = runtime_solver_audit(
        [],
        [],
        [
            {
                "hbf_interval_audit": [_interval()],
                "stage2_canonical_attempts": [_canonical()],
                "normal_stage2_canonical_attempts": [_canonical()],
            }
        ],
        [],
    )
    merged = merge_solver_audits(left, right)
    assert merged["valid_interval_count"] == 2
    assert merged["stage2_solver_attempt_count"] == 2
    assert merged["normal_canonical_stage2_solve_count"] == 2
    assert merged["stage2_retry_count"] == 0


def test_closeout_fairness_uses_all_pre_rollout_and_post_intervals():
    audit = complete_fairness_audit(
        [
            {
                "fairness_deficit_by_interval": [0.0, 0.0],
                "fairness_penalty_by_interval": [0.0, 0.0],
            }
        ],
        [
            {
                "fairness_deficit_by_fast_interval": [0.0, 0.0],
                "fairness_penalty_by_fast_interval": [0.0, 0.0],
            }
        ],
        [
            {
                "fairness_deficit_by_interval": [0.0, 0.0],
                "fairness_penalty_by_interval": [0.0, 0.0],
            }
        ],
    )
    assert audit["interval_count"] == 6
    assert audit["nonzero_deficit_fraction"] == 0.0
    assert audit["total_reward_reduction"] == 0.0
