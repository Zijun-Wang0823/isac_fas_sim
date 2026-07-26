from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from diagnostics.identity_stage2_minipilot_008_010 import (
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    EXPECTED_SOURCE_HASHES,
    OUTPUT_BRANCH,
    SOURCE_CHECKPOINT,
    SOURCE_COMMIT,
    UPDATES,
    canonical_numeric_value,
    detailed_runtime_profile,
    panel_evidence_hash,
    transaction_payload_hash,
    validate_checkpoint_location,
    validate_update7_source_and_cache,
)


def test_minipilot_source_and_update_contracts_are_exact():
    assert SOURCE_COMMIT == "b37491949e07ff4c60c0b3728bbc36847b4930eb"
    assert SOURCE_CHECKPOINT.name == "checkpoint_007"
    assert OUTPUT_BRANCH == "codex/identity-stage2-minipilot-008-010"
    assert UPDATES == (8, 9, 10)
    assert EXPECTED_M4_SCHEMA == "mode_specific_v8"
    assert EXPECTED_M4_HASH == (
        "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"
    )
    assert set(EXPECTED_SOURCE_HASHES) == {
        "actor",
        "critic",
        "metadata",
        "state",
    }


def test_checkpoint_locations_are_explicit_and_numbered():
    validate_checkpoint_location(SOURCE_CHECKPOINT, 7)
    validate_checkpoint_location(Path("run/update_008/checkpoint_008"), 8)
    with pytest.raises(ValueError):
        validate_checkpoint_location(Path("checkpoint_009"), 8)
    with pytest.raises(ValueError):
        validate_checkpoint_location(SOURCE_CHECKPOINT, 8)


def test_update7_cached_panel_validates_without_physical_rerun():
    audit = validate_update7_source_and_cache()
    assert audit["all_checks_pass"]
    assert audit["cached_panel"]["physical_pre_panel_rerun_count"] == 0
    assert audit["checks"]["tracked_compact_panel_exact"]
    assert audit["checks"]["cached_learner_matches_checkpoint"]


def test_canonical_numeric_value_ignores_array_list_container_layout():
    array_form = {
        "a": np.asarray([1.0, 2.0]),
        "b": (np.float64(3.0), np.int64(4)),
    }
    list_form = {"b": [3.0, 4], "a": [1.0, 2.0]}
    assert canonical_numeric_value(array_form) == canonical_numeric_value(
        list_form
    )


def test_panel_evidence_hash_is_value_semantic():
    kwargs = {
        "checkpoint_hashes": {"actor": "a"},
        "training_hashes": {"actor": "b"},
        "rows": [],
        "snapshots": [],
        "advisories": [{"residual": np.asarray([1.0, 2.0])}],
        "phases": [],
        "actions": [],
    }
    first = panel_evidence_hash(**kwargs)
    changed_layout = copy.deepcopy(kwargs)
    changed_layout["advisories"][0]["residual"] = [1.0, 2.0]
    assert panel_evidence_hash(**changed_layout) == first


def test_transaction_hash_changes_with_update_or_transition():
    package = {
        "schema_version": "identity_stage2_minipilot_transaction_v1",
        "update": 8,
        "source_checkpoint": "checkpoint_007",
        "transition_hashes": ["a", "b", "c", "d"],
        "rollout_state": {"total_consumed": 28},
    }
    first = transaction_payload_hash(package)
    changed = copy.deepcopy(package)
    changed["transition_hashes"][0] = "changed"
    assert transaction_payload_hash(changed) != first
    changed = copy.deepcopy(package)
    changed["update"] = 9
    assert transaction_payload_hash(changed) != first


def test_detailed_runtime_profile_reconciles_exclusive_children():
    row = {
        "runtime_breakdown": {
            "predecision_qos_fd_seconds": 1.0,
            "reduced_fd_seconds": 2.0,
            "fixed_reference_fd_seconds": 1.0,
            "reduced_fd_input_validation_seconds": 0.1,
            "reduced_fd_tensor_matrix_preparation_seconds": 0.1,
            "reduced_fd_cvxpy_expression_problem_construction_seconds": 0.2,
            "reduced_fd_canonicalization_get_problem_data_seconds": 0.0,
            "reduced_fd_decomposition_factorization_seconds": 0.2,
            "reduced_fd_per_rb_solve_search_seconds": 2.0,
            "reduced_fd_result_extraction_seconds": 0.1,
            "reduced_fd_covariance_assembly_seconds": 0.1,
            "reduced_fd_validation_audit_seconds": 0.1,
            "reduced_fd_detailed_python_orchestration_seconds": 0.1,
            "reduced_fd_detailed_unattributed_seconds": 0.0,
            "switching_service_end_to_end_seconds": 3.0,
            "switching_service_target_placement_application_seconds": 0.1,
            "switching_service_movement_distance_time_energy_seconds": 0.1,
            "switching_service_channel_rebuild_seconds": 0.2,
            "switching_service_scheduling_seconds": 0.2,
            "switching_service_reduced_fd_seconds": 0.3,
            "switching_service_phase1_seconds": 0.2,
            "switching_service_stage1_seconds": 0.1,
            "switching_service_detailed_stage2_seconds": 0.5,
            "switching_service_factorization_seconds": 0.2,
            "switching_service_actual_hbf_validation_seconds": 0.2,
            "switching_service_queue_arrival_service_drop_seconds": 0.1,
            "switching_service_reward_contribution_seconds": 0.1,
            "switching_service_hbf_orchestration_seconds": 0.1,
            "switching_service_detailed_orchestration_seconds": 0.6,
            "switching_service_detailed_unattributed_seconds": 0.0,
        }
    }
    profile = detailed_runtime_profile([row])
    assert profile["all_checks_pass"]
    assert profile["reduced_fd"]["accounted_fraction"] == pytest.approx(1.0)
    assert profile["switching_service"]["accounted_fraction"] == pytest.approx(
        1.0
    )


def test_worker_has_one_update_call_and_gates_before_save():
    source = (
        Path(__file__).resolve().parents[1]
        / "diagnostics"
        / "identity_stage2_minipilot_008_010.py"
    ).read_text(encoding="utf-8")
    worker_start = source.index("def run_transaction_worker")
    reload_start = source.index("def run_reload_worker")
    worker = source[worker_start:reload_start]
    assert worker.count("shared.update_critic_then_actor(") == 1
    assert worker.index('if not gate["all_checks_pass"]') < worker.index(
        "save_continuous_checkpoint("
    )
    assert '"update_11_authorized": False' in worker


def test_controller_never_physically_reruns_a_cached_pre_panel():
    source = (
        Path(__file__).resolve().parents[1]
        / "diagnostics"
        / "identity_stage2_minipilot_008_010.py"
    ).read_text(encoding="utf-8")
    controller_start = source.index("def run_one_update")
    controller_end = source.index("def render_local_report")
    controller = source[controller_start:controller_end]
    assert "evaluate_frozen_panel(" not in controller
    assert '"physical_pre_panel_rerun_count": 0' in controller


def test_update11_is_never_in_authorized_update_tuple():
    assert 11 not in UPDATES
