from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from diagnostics.identity_stage2_update6 import (
    EXPECTED_ENVIRONMENT_SEMANTIC_HASH,
    MANDATORY_PANEL_IDS,
    SOURCE_CHECKPOINT,
    _encoded_namespace,
    canonical_learner_snapshot_hash,
    advisory_incidence_by_role,
    advisory_role,
    exact_policy_and_critic_diagnostics,
    grouped_parameter_deltas,
    phase_exclusive_runtime,
    reconcile_exclusive_runtime,
    validate_checkpoint_destination,
    validate_source_checkpoint_path,
)
from diagnostics import soft_fairness_updates_005_006 as shared_diagnostics
from envs.protocol_env import _hbf_runtime_components
from train.continuous_stage1_common import semantic_value_sha256


def _learner_row(
    *,
    label: str = "state",
    observation_hash: str = "hash",
    position_mean: np.ndarray | None = None,
    position_std: np.ndarray | None = None,
    stay_probability: float = 0.4,
    critic_value: float = 2.0,
    target: np.ndarray | None = None,
) -> dict:
    target = (
        np.asarray([[0.1, 0.2]], dtype=float)
        if target is None
        else np.asarray(target, dtype=float)
    )
    return {
        "label": label,
        "state_id": 2,
        "observation_hash": observation_hash,
        "position_mean": (
            np.zeros((1, 2), dtype=float)
            if position_mean is None
            else np.asarray(position_mean, dtype=float)
        ),
        "position_std": (
            np.ones((1, 2), dtype=float)
            if position_std is None
            else np.asarray(position_std, dtype=float)
        ),
        "stay_probability": stay_probability,
        "critic_value": critic_value,
        "deterministic_action": {
            "stay": False,
            "target_positions_normalized": target,
            "duration": 2,
        },
        "deterministic_action_hash": "action",
    }


def _advisory(
    phase: str,
    attempt: str,
    fast_interval: int,
    *,
    status: str = "optimal",
    category: str = "none",
    known: bool = True,
    fatal: bool = False,
    runtime: float = 1.0,
) -> dict:
    return {
        "phase": phase,
        "attempt_identifier": attempt,
        "fast_interval": fast_interval,
        "solver_status": status,
        "advisory_category": category,
        "advisory_known": known,
        "advisory_fatal": fatal,
        "normalized_warning_text": "",
        "solver_runtime_seconds": runtime,
        "all_candidate_postchecks_passed": True,
    }


def test_source_and_destination_are_explicit_and_protected(tmp_path: Path):
    validate_source_checkpoint_path(SOURCE_CHECKPOINT)
    with pytest.raises(ValueError, match="explicit checkpoint 005"):
        validate_source_checkpoint_path(tmp_path / "checkpoint_005")
    destination = tmp_path / "new" / "checkpoint_006"
    validate_checkpoint_destination(destination)
    with pytest.raises(ValueError, match="protected artifact"):
        validate_checkpoint_destination(destination, [destination])
    with pytest.raises(ValueError, match="must be checkpoint_006"):
        validate_checkpoint_destination(tmp_path / "checkpoint_007")


def test_frozen_panel_contract_requires_mandatory_order():
    assert MANDATORY_PANEL_IDS == (2, 1)


def test_exact_kl_matches_normal_and_bernoulli_formulas_and_masks_duration():
    before = _learner_row()
    after = _learner_row(
        position_mean=np.asarray([[1.0, 0.0]]),
        position_std=np.asarray([[2.0, 1.0]]),
        stay_probability=0.5,
        critic_value=3.0,
        target=np.asarray([[0.2, 0.2]]),
    )
    diagnostics = exact_policy_and_critic_diagnostics([before], [after])
    row = diagnostics["rows"][0]
    expected_position = (
        np.log(2.0)
        + (1.0 + 1.0) / (2.0 * 4.0)
        - 0.5
    )
    expected_stay = 0.4 * np.log(0.4 / 0.5) + 0.6 * np.log(0.6 / 0.5)
    assert row["position_head_kl_old_to_new"] == pytest.approx(
        expected_position
    )
    assert row["stay_head_kl_old_to_new"] == pytest.approx(expected_stay)
    assert row["combined_active_head_kl_old_to_new"] == pytest.approx(
        expected_position + expected_stay
    )
    assert row["duration_head_kl_old_to_new"] is None
    assert row["duration_head_kl_status"].startswith("N/A")
    assert row["critic_value_absolute_change"] == pytest.approx(1.0)
    assert row["critic_value_relative_change"] == pytest.approx(0.5)
    assert diagnostics["all_finite"]


def test_exact_kl_rejects_mismatched_observations():
    before = _learner_row(observation_hash="old")
    after = _learner_row(observation_hash="new")
    with pytest.raises(ValueError, match="do not match"):
        exact_policy_and_critic_diagnostics([before], [after])


def test_grouped_parameter_deltas_use_required_relative_definition():
    actor = {
        "position_global_weight": np.asarray([3.0]),
        "position_global_bias": np.asarray([4.0]),
        "position_fa_weight": np.asarray([0.0]),
        "position_fa_bias": np.asarray([0.0]),
        "position_weight": np.asarray([1.0]),
        "position_bias": np.asarray([0.0]),
        "position_log_std": np.asarray([0.0]),
        "stay_weight": np.asarray([1.0]),
        "stay_bias": np.asarray([0.0]),
        "duration_weight": np.asarray([1.0]),
        "duration_bias": np.asarray([0.0]),
        "stay_duration_weight": np.asarray([1.0]),
        "stay_duration_bias": np.asarray([0.0]),
    }
    critic = {
        "hidden_weight": np.asarray([1.0]),
        "hidden_bias": np.asarray([0.0]),
        "value_weight": np.asarray([1.0]),
        "value_bias": np.asarray([0.0]),
    }
    before = {"actor": actor, "critic": critic}
    after = copy.deepcopy(before)
    after["actor"]["position_global_weight"] = np.asarray([6.0])
    rows = grouped_parameter_deltas(before, after)
    trunk = next(row for row in rows if row["group"] == "position_trunk")
    assert trunk["parameter_norm_before"] == pytest.approx(5.0)
    assert trunk["absolute_parameter_delta_l2"] == pytest.approx(3.0)
    assert trunk["relative_parameter_delta_l2"] == pytest.approx(0.6)
    assert all(row["finite"] for row in rows)


def test_exclusive_phase_runtime_is_nonoverlapping():
    row = {
        "runtime_breakdown": {
            "channel_build_seconds": 1.0,
            "layer2_scheduler_seconds": 1.0,
            "predecision_qos_fd_seconds": 1.0,
            "reduced_fd_seconds": 1.0,
            "fixed_reference_fd_seconds": 1.0,
            "phase1_1a_seconds": 1.0,
            "m4_stage1_seconds": 1.0,
            "m4_stage2_seconds": 1.0,
            "hbf_factorization_seconds": 1.0,
            "rate_domain_checks_seconds": 0.25,
            "psd_postcheck_repair_seconds": 0.25,
            "actual_hbf_metric_seconds": 0.5,
            "switching_service_protocol_seconds": 1.0,
            "reward_assembly_seconds": 1.0,
            "m4_total_solver_seconds": 99.0,
            "queue_switching_seconds": 99.0,
        },
        "neural_forward_seconds": 1.0,
    }
    ledger = phase_exclusive_runtime(
        phase_wall_seconds=15.0,
        rows=[row],
        phase="test",
    )
    assert ledger["phase1_1a_seconds"] == pytest.approx(1.0)
    assert ledger["stage2_seconds"] == pytest.approx(1.0)
    assert ledger["orchestration_seconds"] == pytest.approx(3.25)
    assert ledger["unattributed_seconds"] == pytest.approx(0.0)
    assert ledger["inclusive_overlapping_timers_seconds"] == {
        "m4_total_solver_seconds": 99.0,
        "queue_switching_seconds": 99.0,
        "rate_domain_checks_seconds": 0.25,
    }


def test_exclusive_phase_runtime_rejects_negative_residual():
    row = {
        "runtime_breakdown": {"channel_build_seconds": 2.0},
        "neural_forward_seconds": 0.0,
    }
    with pytest.raises(ValueError, match="exceed"):
        phase_exclusive_runtime(
            phase_wall_seconds=1.0,
            rows=[row],
            phase="invalid",
        )


def test_top_level_runtime_reconciliation_reports_negative_as_failure():
    valid = reconcile_exclusive_runtime(
        10.0, {"first": 4.0, "second": 5.0}
    )
    assert valid["all_checks_pass"]
    assert valid["unattributed_seconds"] == pytest.approx(1.0)
    invalid = reconcile_exclusive_runtime(
        10.0, {"first": 11.0}
    )
    assert not invalid["all_checks_pass"]
    assert invalid["unattributed_seconds"] < 0.0


def test_advisory_role_mapping_is_explicit_for_all_three_roles():
    normal = _advisory("stage2", "primary", 0)
    switching = _advisory("predecision_qos_fd", "primary", -1)
    other = _advisory("phase1a", "phase1a_warm_primary", 0)
    assert advisory_role(normal) == "normal_stage2"
    assert advisory_role(switching) == "switching_service_stage2"
    assert advisory_role(other) == "phase1_1a_and_other"


def test_advisory_incidence_counts_status_warning_and_runtime_by_role():
    rows = [
        _advisory(
            "stage2",
            "primary",
            0,
            status="optimal_inaccurate",
            category="cvxpy_solution_may_be_inaccurate",
            runtime=2.0,
        ),
        _advisory(
            "predecision_qos_fd",
            "primary",
            -1,
            status="optimal_inaccurate",
            category="cvxpy_solution_may_be_inaccurate",
            runtime=4.0,
        ),
        _advisory("phase1a", "phase1a_warm_primary", 0, runtime=1.0),
    ]
    incidence = advisory_incidence_by_role(rows)
    assert incidence["normal_stage2"]["solve_count"] == 1
    assert incidence["normal_stage2"]["optimal_inaccurate_count"] == 1
    assert incidence["normal_stage2"]["known_advisory_fraction"] == 1.0
    assert incidence["switching_service_stage2"]["maximum_runtime_seconds"] == 4.0
    assert incidence["phase1_1a_and_other"]["optimal_count"] == 1


def test_semantic_snapshot_hash_is_value_based():
    shared = np.asarray([1.0, 2.0])
    aliased = {"left": shared, "right": shared}
    rebuilt = {
        "right": np.asarray([1.0, 2.0]),
        "left": np.asarray([1.0, 2.0]),
    }
    assert semantic_value_sha256(aliased) == semantic_value_sha256(rebuilt)
    assert len(EXPECTED_ENVIRONMENT_SEMANTIC_HASH) == 64


def test_protocol_runtime_instrumentation_contains_required_exclusive_fields():
    source = (
        Path(__file__).resolve().parents[1] / "envs" / "protocol_env.py"
    ).read_text(encoding="utf-8")
    for field in (
        "predecision_qos_fd_seconds",
        "reduced_fd_seconds",
        "fixed_reference_fd_seconds",
        "phase1_1a_seconds",
        "switching_service_protocol_seconds",
    ):
        assert field in source


def test_phase1_runtime_is_recovered_from_existing_audit_without_new_solves():
    runtime = _hbf_runtime_components(
        {
            "phase1_attempts": [
                {"runtime_s": 1.25},
                {"runtime_s": 2.75},
            ],
            "stage2_candidate_attempts": [],
        }
    )
    assert runtime["phase1_1a_seconds"] == pytest.approx(4.0)


def test_reload_worker_uses_semantic_environment_snapshot_hashes():
    source = (
        Path(__file__).resolve().parents[1]
        / "diagnostics"
        / "identity_stage2_update6_reload_worker.py"
    ).read_text(encoding="utf-8")
    assert "semantic_value_sha256" in source
    assert "environment_state_restored_semantically" in source
    assert "raw pickle" not in source.lower()


def test_frozen_evaluator_has_stable_duration_softmax_available():
    probabilities = shared_diagnostics.softmax(np.asarray([0.0, 1.0]))
    assert np.sum(probabilities) == pytest.approx(1.0)


def test_parent_reload_output_comparison_is_value_semantic():
    source = (
        Path(__file__).resolve().parents[1]
        / "diagnostics"
        / "identity_stage2_update6.py"
    ).read_text(encoding="utf-8")
    assert "canonical_learner_snapshot_hash(\n            frozen_after_learner" in source


def test_encoded_observation_dtype_survives_json_style_lists():
    encoded = _encoded_namespace(
        {
            "features": [1.0, 2.0],
            "features_dtype": "float32",
            "fa_embeddings": [[1.0, 2.0]],
            "fa_embeddings_dtype": "float32",
            "current_positions_meters": [[0.1, 0.2]],
            "current_positions_dtype": "float64",
            "current_feasible_positions_normalized": [[0.0, 1.0]],
            "current_feasible_positions_normalized_dtype": "float64",
        }
    )
    assert encoded.features.dtype == np.float32
    assert encoded.fa_embeddings.dtype == np.float32
    assert encoded.current_positions_meters.dtype == np.float64


def test_learner_snapshot_hash_canonicalizes_json_arrays():
    array_row = _learner_row()
    array_row.update(
        {
            "position_std": np.asarray([1.0, 1.0]),
            "duration_logits": np.asarray([0.0, 1.0]),
            "duration_probabilities": np.asarray([0.25, 0.75]),
        }
    )
    list_row = copy.deepcopy(array_row)
    for field in (
        "position_mean",
        "position_std",
        "duration_logits",
        "duration_probabilities",
    ):
        list_row[field] = np.asarray(list_row[field]).tolist()
    list_row["deterministic_action"][
        "target_positions_normalized"
    ] = np.asarray(
        list_row["deterministic_action"][
            "target_positions_normalized"
        ]
    ).tolist()
    assert canonical_learner_snapshot_hash(
        [array_row]
    ) == canonical_learner_snapshot_hash([list_row])


def test_read_only_finalizer_contains_no_training_or_physical_step_calls():
    source = (
        Path(__file__).resolve().parents[1]
        / "diagnostics"
        / "finalize_identity_stage2_update6.py"
    ).read_text(encoding="utf-8")
    assert "update_critic_then_actor(" not in source
    assert ".step_top(" not in source
    assert "save_continuous_checkpoint(" not in source
