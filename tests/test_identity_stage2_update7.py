from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.solver_advisory import solver_native_diagnostics
from diagnostics.identity_stage2_update7 import (
    EXPECTED_OBSERVATION_HASHES,
    EXPECTED_PANEL_IDS,
    EXPECTED_SOURCE_HASHES,
    PERSISTENCE_THRESHOLDS,
    SOURCE_CHECKPOINT,
    augment_policy_diagnostics,
    critic_calibration_audit,
    persistence_gate,
    runtime_microprofile,
    solver_native_residual_summary,
    transaction_payload_hash,
    validate_checkpoint007_destination,
    validate_source_checkpoint_path,
)
from diagnostics.identity_stage2_update6 import (
    exact_policy_and_critic_diagnostics,
)


def _learner_row(
    *,
    observation_hash: str,
    stay_probability: float,
    critic_value: float,
) -> dict:
    stay = stay_probability >= 0.5
    return {
        "label": observation_hash,
        "state_id": 2,
        "observation_hash": observation_hash,
        "position_mean": np.zeros((1, 2), dtype=float),
        "position_std": np.ones((1, 2), dtype=float),
        "stay_logit": float(
            np.log(stay_probability / (1.0 - stay_probability))
        ),
        "stay_probability": stay_probability,
        "critic_value": critic_value,
        "deterministic_action": {
            "stay": stay,
            "target_positions_normalized": np.asarray([[0.1, 0.2]]),
            "duration": 2,
        },
        "deterministic_action_hash": f"action-{stay}",
    }


def _group_rows(**overrides: float) -> list[dict]:
    defaults = {
        "full_actor": 0.001,
        "full_critic": 0.01,
        "position_trunk": 0.0005,
        "position_head": 0.0005,
        "stay_head": 0.0005,
        "duration_head": 0.0,
    }
    defaults.update(overrides)
    return [
        {
            "group": group,
            "finite": True,
            "relative_parameter_delta_l2": value,
            "absolute_parameter_delta_l2": value,
        }
        for group, value in defaults.items()
    ]


def _policy_diagnostics(*, mean_kl: float, mean_drift: float) -> dict:
    return {
        "mean_combined_active_head_kl_old_to_new": mean_kl,
        "maximum_state_combined_active_head_kl": mean_kl,
        "mean_critic_value_relative_change": mean_drift,
        "maximum_critic_value_relative_change": mean_drift,
    }


def test_update7_source_and_destination_are_explicit():
    validate_source_checkpoint_path(SOURCE_CHECKPOINT)
    validate_checkpoint007_destination(
        SOURCE_CHECKPOINT.parent.parent / "new_run" / "checkpoint_007"
    )
    with pytest.raises(ValueError, match="explicit checkpoint_006"):
        validate_source_checkpoint_path(Path("checkpoint_006"))
    with pytest.raises(ValueError, match="checkpoint_007"):
        validate_checkpoint007_destination(Path("checkpoint_006"))


def test_update7_fixed_source_and_panel_contracts():
    assert set(EXPECTED_SOURCE_HASHES) == {
        "actor",
        "critic",
        "metadata",
        "state",
    }
    assert EXPECTED_PANEL_IDS == (2, 1, 0, 3)
    assert tuple(EXPECTED_OBSERVATION_HASHES) == EXPECTED_PANEL_IDS
    assert all(len(value) == 64 for value in EXPECTED_SOURCE_HASHES.values())


def test_solver_native_diagnostics_extracts_exposed_clarabel_fields():
    stats = SimpleNamespace(
        extra_stats=SimpleNamespace(
            info=SimpleNamespace(
                res_primal=1.0e-8,
                res_dual=2.0e-8,
                gap_abs=3.0e-8,
                gap_rel=4.0e-8,
                status="Solved",
            )
        )
    )
    native = solver_native_diagnostics(stats)
    assert native == {
        "primal_residual": pytest.approx(1.0e-8),
        "dual_residual": pytest.approx(2.0e-8),
        "absolute_gap": pytest.approx(3.0e-8),
        "relative_gap": pytest.approx(4.0e-8),
        "termination_status": "Solved",
    }


def test_solver_native_diagnostics_marks_unavailable_fields_not_exposed():
    native = solver_native_diagnostics(
        SimpleNamespace(extra_stats=None, num_iters=4)
    )
    assert native == {
        "primal_residual": "NOT_EXPOSED",
        "dual_residual": "NOT_EXPOSED",
        "absolute_gap": "NOT_EXPOSED",
        "relative_gap": "NOT_EXPOSED",
        "termination_status": "NOT_EXPOSED",
    }


def test_solver_residual_summary_never_infers_missing_values():
    summary = solver_native_residual_summary(
        [
            {
                "solver_primal_residual": 1.0e-8,
                "solver_dual_residual": "NOT_EXPOSED",
                "solver_absolute_gap": "NOT_EXPOSED",
                "solver_relative_gap": "NOT_EXPOSED",
                "solver_native_termination_status": "Solved",
            },
            {},
        ]
    )
    assert summary["solver_primal_residual"]["exposed_count"] == 1
    assert summary["solver_dual_residual"]["not_exposed_count"] == 2
    assert summary["values_inferred"] is False


def test_critic_calibration_audit_uses_fixed_1p20_gate():
    passing = critic_calibration_audit(
        [0.0, 0.0],
        [1.0, 2.0],
        [0.5, 1.0],
    )
    assert passing["post_mse"] < passing["pre_mse"]
    assert passing["passed"]
    assert passing["threshold"] == 1.20
    failing = critic_calibration_audit(
        [1.0, 2.0],
        [1.0, 2.0],
        [2.0, 4.0],
    )
    assert not failing["passed"]


def test_critic_explained_variance_is_na_for_constant_returns():
    audit = critic_calibration_audit(
        [0.0, 0.0],
        [1.0, 1.0],
        [0.5, 0.5],
    )
    assert audit["pre_explained_variance"] is None
    assert audit["post_explained_variance"] is None


def test_augmented_policy_diagnostics_records_stay_flip_margins():
    before = [_learner_row(
        observation_hash="state",
        stay_probability=0.49,
        critic_value=1.0,
    )]
    after = [_learner_row(
        observation_hash="state",
        stay_probability=0.51,
        critic_value=1.1,
    )]
    diagnostics = augment_policy_diagnostics(
        exact_policy_and_critic_diagnostics(before, after),
        before,
        after,
    )
    assert diagnostics["deterministic_stay_flip_count"] == 1
    flip = diagnostics["deterministic_stay_flips"][0]
    assert flip["threshold_margin_before"] == pytest.approx(-0.01)
    assert flip["threshold_margin_after"] == pytest.approx(0.01)


def test_persistence_gate_passes_all_fixed_thresholds():
    gate = persistence_gate(
        _group_rows(),
        _policy_diagnostics(mean_kl=0.01, mean_drift=0.1),
        _policy_diagnostics(mean_kl=0.01, mean_drift=0.1),
        {"passed": True},
    )
    assert gate["all_checks_pass"]
    assert gate["thresholds"] == PERSISTENCE_THRESHOLDS


@pytest.mark.parametrize(
    ("group", "value"),
    [
        ("full_actor", 0.0051),
        ("full_critic", 0.0501),
        ("position_trunk", 0.0021),
    ],
)
def test_persistence_gate_rejects_parameter_delta_excess(group, value):
    gate = persistence_gate(
        _group_rows(**{group: value}),
        _policy_diagnostics(mean_kl=0.01, mean_drift=0.1),
        _policy_diagnostics(mean_kl=0.01, mean_drift=0.1),
        {"passed": True},
    )
    assert not gate["all_checks_pass"]


def test_runtime_microprofile_reconciles_nested_children_exactly():
    row = {
        "runtime_breakdown": {
            "predecision_qos_fd_seconds": 1.0,
            "reduced_fd_seconds": 2.0,
            "fixed_reference_fd_seconds": 1.0,
            "reduced_fd_matrix_tensor_assembly_seconds": 0.5,
            "reduced_fd_decomposition_factorization_seconds": 0.5,
            "reduced_fd_per_rb_solve_search_seconds": 2.0,
            "reduced_fd_candidate_scoring_seconds": 0.0,
            "reduced_fd_reconstruction_postcheck_seconds": 0.5,
            "reduced_fd_python_orchestration_allocation_seconds": 0.5,
            "reduced_fd_unattributed_seconds": 0.0,
            "switching_service_protocol_seconds": 3.0,
            "switching_service_switch_decision_construction_seconds": 0.2,
            "switching_service_switch_cost_time_evaluation_seconds": 0.0,
            "switching_service_service_queue_update_seconds": 0.3,
            "switching_service_stage2_solve_seconds": 1.0,
            "switching_service_state_mutation_seconds": 0.2,
            "switching_service_protocol_postcheck_seconds": 0.3,
            "switching_service_python_orchestration_serialization_seconds": 1.0,
            "switching_service_unattributed_seconds": 0.0,
        }
    }
    profile = runtime_microprofile([row])
    assert profile["all_checks_pass"]
    assert profile["reduced_fd"]["accounted_fraction"] == pytest.approx(1.0)
    assert profile["switching_service"]["accounted_fraction"] == pytest.approx(
        1.0
    )


def test_runtime_microprofile_rejects_child_overflow():
    row = {
        "runtime_breakdown": {
            "reduced_fd_seconds": 1.0,
            "reduced_fd_per_rb_solve_search_seconds": 2.0,
            "switching_service_protocol_seconds": 1.0,
            "switching_service_stage2_solve_seconds": 2.0,
        }
    }
    assert not runtime_microprofile([row])["all_checks_pass"]


def test_transaction_payload_hash_changes_with_rollout():
    package = {
        "source_checkpoint": "checkpoint_006",
        "source_checkpoint_hashes": EXPECTED_SOURCE_HASHES,
        "source_policy_hash": "policy",
        "source_critic_hash": "critic",
        "rollout_state": {"transitions": [1], "total_consumed": 24},
        "post_rollout_environment_snapshot": {"queue": np.asarray([1.0])},
        "policy_rng_state": {"state": 1},
        "numpy_rng_state": ("MT19937", np.asarray([1], dtype=np.uint32), 0, 0, 0.0),
        "python_rng_state": (3, (1, 2, 3), None),
        "transition_hashes": ["a", "b", "c", "d"],
        "transition_steps": [24, 25, 26, 27],
        "frozen_observations": [
            {"observation_hash": value}
            for value in EXPECTED_OBSERVATION_HASHES.values()
        ],
        "progression": {"next_global_step": 28},
    }
    first = transaction_payload_hash(package)
    changed = copy.deepcopy(package)
    changed["transition_hashes"][0] = "changed"
    assert transaction_payload_hash(changed) != first


def test_transaction_worker_saves_only_after_persistence_gate_in_source():
    source = (
        Path(__file__).resolve().parents[1]
        / "diagnostics"
        / "identity_stage2_update7_transaction_worker.py"
    ).read_text(encoding="utf-8")
    gate_position = source.index('if not gate["all_checks_pass"]')
    save_position = source.index("save_continuous_checkpoint(")
    assert gate_position < save_position
    assert source.count("shared.update_critic_then_actor(") == 1


def test_update7_runner_does_not_call_pre_panel_physical_evaluation():
    source = (
        Path(__file__).resolve().parents[1]
        / "diagnostics"
        / "identity_stage2_update7.py"
    ).read_text(encoding="utf-8")
    assert '"physical_pre_panel_rerun_count": 0' in source
