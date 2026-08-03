from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from diagnostics import stage2_v12_core_effect_update13 as audit
from diagnostics import stage2_v12_update13 as update13
from train.continuous_stage1_common import semantic_value_sha256


def _reward(reward: float, sensing: float, queue: float) -> dict[str, float]:
    return {
        "reward": reward,
        "sensing_reward_term": sensing,
        "rate_violation_penalty": 0.0,
        "queue_backlog_penalty": queue,
        "slack_penalty": 0.0,
        "switching_energy_penalty": 0.0,
        "switching_time_penalty": 0.0,
        "queue_drop_penalty": 0.0,
    }


def _interval() -> dict[str, object]:
    users = [
        {
            "active": True,
            "scheduled_rb_indices": [user],
            "actual_rate_bps": 2.0,
            "rate_margin_bps": 1.0,
            "minimum_gamma_margin": 0.5,
            "gamma_values": [1.5],
            "gamma_required_values": [1.0],
        }
        for user in range(6)
    ]
    objects = [
        {
            "object": index,
            "absolute_floor_margin": None,
        }
        for index in range(4)
    ]
    return {
        "factorized_hbf_gamma_fraction": 1.0,
        "active_user_rate_target_fraction": 1.0,
        "actual_rate_domain_valid": True,
        "physical_power_budget_valid": True,
        "actual_hbf_sensing_quality_valid": True,
        "actual_hbf_authoritative_acceptance_valid": True,
        "actual_hbf_reward_authority_confirmed": True,
        "actual_hbf_q_metrics_finite": True,
        "q_abs_by_object": [0.2] * 4,
        "q_rel_by_object": [0.95] * 4,
        "sensing_absolute_floor_enabled": False,
        "per_user": users,
        "per_object": objects,
        "stage2_total_scs_invocation_count": 0,
        "stage2_fallback_solver_invocation_count": 0,
        "stage2_fallback_reason": "NOT_ELIGIBLE",
    }


def _state_payload() -> dict[str, object]:
    return {
        "physical": {
            "queue_drops_bits": [0.0] * 6,
            "final_queue_bits": [1.0] * 6,
            "queue_capacity_bits_per_user": 10.0,
            "switching_time_seconds": 0.1,
            "switching_energy_joules": 0.01,
            "reward": 0.2,
            "v12_all_checks_pass": True,
        },
        "trace": {"intervals": [_interval(), _interval()]},
    }


def _evaluation_inputs() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    interval = {
        "physical_power_budget_valid": True,
        "actual_rate_domain_valid": True,
        "actual_user_rates_bps": [2.0] * 6,
        "actual_hbf_sensing_quality_valid": True,
        "actual_hbf_q_metrics_finite": True,
        "actual_hbf_authoritative_acceptance_valid": True,
        "actual_hbf_reward_authority_confirmed": True,
        "stage2_fallback_solver_invocation_count": 0,
        "stage2_fallback_reason": "NOT_ELIGIBLE",
        "stage2_total_scs_invocation_count": 0,
    }
    physical = {
        "v12_all_checks_pass": True,
        "physical_gates": {
            "gamma_fraction_one": True,
            "active_user_rate_fraction_one": True,
        },
        "gamma_fraction_margin": 0.0,
        "minimum_active_user_rate_margin_bps": 1.0,
        "queue_drops_bits": [0.0] * 6,
        "final_queue_bits": [1.0] * 6,
        "queue_capacity_bits_per_user": 10.0,
        "switching_time_seconds": 0.1,
        "switching_energy_joules": 0.01,
        "reward": 0.2,
        "q_abs": [[0.2] * 4] * 2,
        "q_rel": [[0.95] * 4] * 2,
        "interval_safety": [copy.deepcopy(interval), copy.deepcopy(interval)],
    }
    baseline_states = [
        {"state_id": state_id, **_reward(0.2, 0.2, 0.0)}
        for state_id in range(1000, 1008)
    ]
    current_states = [
        {
            "state_id": state_id,
            **(
                _reward(0.125, 0.125, 0.0)
                if state_id == 1001
                else _reward(0.21, 0.21, 0.0)
            ),
        }
        for state_id in range(1000, 1008)
    ]
    baseline = {
        "checkpoint": "before",
        "checkpoint_unchanged": True,
        "heldout8_rows": baseline_states,
    }
    current = {
        "checkpoint": "after",
        "checkpoint_unchanged": True,
        "physical_rows": [copy.deepcopy(physical) for _ in range(12)],
        "heldout8_rows": current_states,
    }
    reward_rows = [
        {
            "state_id": state_id,
            "actual_hbf_reward_delta": -0.075 if state_id == 1001 else 0.01,
        }
        for state_id in range(1000, 1008)
    ]
    comparison = {
        "policy_rows": [{} for _ in range(32)],
        "reward_rows": reward_rows,
        "endpoint_mean_kl": 0.006,
        "endpoint_max_kl": 0.007,
    }
    return baseline, current, comparison


def test_reward_decomposition_reconstructs_both_rewards_exactly():
    rows = audit.reward_decomposition_rows(
        _reward(0.235, 0.24, 0.005),
        _reward(0.160, 0.166, 0.006),
    )
    errors = next(row for row in rows if row["term"] == "reconstruction_error")
    assert errors["checkpoint011_signed_contribution"] == pytest.approx(0.0)
    assert errors["checkpoint012_signed_contribution"] == pytest.approx(0.0)


def test_v2_contract_is_stable_and_keeps_single_state_minimum_diagnostic():
    contract = audit._v2_contract()
    unhashed = dict(contract)
    stored = unhashed.pop("contract_hash")
    assert stored == semantic_value_sha256(unhashed)
    assert contract["schema_version"] == audit.V2_SCHEMA
    assert contract["minimum_single_state_reward_delta_fatal"] is False
    assert contract["training_reward_changed"] is False


def test_v2_worst_state_warning_is_nonfatal(monkeypatch):
    baseline, current, comparison = _evaluation_inputs()
    monkeypatch.setattr(
        audit,
        "_compare_core_effect_endpoints",
        lambda *args, **kwargs: comparison,
    )
    result = audit.evaluate_core_effect_v2(baseline, current)
    assert result["all_checks_pass"] is True
    assert result["warning_state_ids"] == [1001]


@pytest.mark.parametrize(
    ("field", "expected_gate"),
    [
        (
            "actual_rate_domain_valid",
            "actual_hbf_gamma_and_rate_valid_every_interval",
        ),
        (
            "actual_hbf_sensing_quality_valid",
            "actual_hbf_sensing_valid_every_interval",
        ),
    ],
)
def test_v2_core_communication_or_sensing_failure_is_fatal(
    monkeypatch, field, expected_gate
):
    baseline, current, comparison = _evaluation_inputs()
    current["physical_rows"][0]["interval_safety"][0][field] = False
    monkeypatch.setattr(
        audit.v12_evaluation,
        "compare_evaluations",
        lambda *args, **kwargs: comparison,
    )
    result = audit.evaluate_core_effect_v2(baseline, current)
    assert result["checks"][expected_gate] is False
    assert result["all_checks_pass"] is False


def test_v2_records_strict_physical_exception_as_hard_failure(monkeypatch):
    baseline, current, comparison = _evaluation_inputs()
    current["physical_rows"][0] = audit._failed_physical_row(
        panel="frozen",
        state_id=0,
        label="checkpoint013",
        error=RuntimeError("null HBF utility cannot enter on-policy rollout"),
        captured_base={
            "hbf_interval_audit": [
                {
                    "stage2_candidate_source": "D2",
                    "actual_hbf_sensing_utility": None,
                    "stage2_total_scs_invocation_count": 0,
                }
            ]
        },
    )
    monkeypatch.setattr(
        audit,
        "_compare_core_effect_endpoints",
        lambda *args, **kwargs: comparison,
    )
    result = audit.evaluate_core_effect_v2(baseline, current)
    assert result["checks"]["all_final_actual_hbf_cases_valid"] is False
    assert result["checks"]["actual_hbf_sensing_valid_every_interval"] is False
    assert result["physical_valid_count"] == 11
    assert result["physical_failure_count"] == 1
    assert result["physical_failure_rows"][0]["state_id"] == 0
    assert result["all_checks_pass"] is False


def test_failed_physical_row_preserves_representation_without_reward():
    row = audit._failed_physical_row(
        panel="frozen",
        state_id=0,
        label="checkpoint013",
        error=TypeError("fairness penalty is null"),
        captured_base={
            "stay": False,
            "executed_duration": 2,
            "executed_target_normalized": [[0.0]],
            "hbf_interval_audit": [
                {
                    "stage2_candidate_source": "D2",
                    "stage2_fallback_solver_invocation_count": 0,
                    "stage2_total_scs_invocation_count": 0,
                }
            ],
        },
    )
    assert row["reward"] is None
    assert row["v12_all_checks_pass"] is False
    assert row["interval_safety"][0]["stage2_candidate_source"] == "D2"
    assert row["interval_safety"][0]["stage2_total_scs_invocation_count"] == 0


def test_state1001_core_checks_extract_absolute_margins_and_all_objects():
    result = audit._state1001_core_checks(_state_payload())
    assert result["communication_pass"] is True
    assert result["sensing_pass"] is True
    assert result["absolute_per_object_sensing_floor_configured"] is False
    broken = _state_payload()
    broken["trace"]["intervals"][0]["per_user"][0]["rate_margin_bps"] = -1.0
    assert audit._state1001_core_checks(broken)["communication_pass"] is False


def test_checkpoint012_v1_artifact_is_byte_immutable():
    digest = hashlib.sha256(audit.TRACKED_V1_COMPARISON.read_bytes()).hexdigest()
    assert digest == audit.TRACKED_V1_FILE_SHA256


def test_update13_authorization_rejects_semantic_hash_tampering(tmp_path):
    payload = {
        "schema_version": "checkpoint012_continuation_authorization_v1",
        "checkpoint": str(update13.SOURCE_CHECKPOINT.resolve()),
        "stage2_numerical_contract_hash": (
            update13.V12_STAGE2_NUMERICAL_CONTRACT_HASH
        ),
        "core_effect_evaluation_schema": audit.V2_SCHEMA,
        "core_effect_evaluation_hash": "evaluation-hash",
        "checks": {
            "checkpoint_012_technically_valid": True,
            "checkpoint_012_core_communication_valid": True,
            "checkpoint_012_core_sensing_valid": True,
            "checkpoint_012_aggregate_heldout_behavior_valid": True,
            "worst_state_composite_reward_warning_acknowledged": True,
            "update_13_authorized": True,
            "checkpoint_012_reload_passed": True,
            "no_pending_partial_batch": True,
        },
    }
    payload["authorization_hash"] = semantic_value_sha256(payload)
    path = tmp_path / "authorization.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert update13._load_authorization(path)[1] == payload["authorization_hash"]
    payload["checks"]["update_13_authorized"] = False
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError):
        update13._load_authorization(path)


def test_no_update14_or_checkpoint014_output_is_defined():
    source_paths = (
        Path(audit.__file__),
        Path(update13.__file__),
    )
    source = "\n".join(path.read_text(encoding="utf-8") for path in source_paths)
    assert "update_014" not in source
    assert "checkpoint_014" not in source
