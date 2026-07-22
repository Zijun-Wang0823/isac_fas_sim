import argparse

import pytest

from diagnostics.gate5_dynamic_hbf_layer2_gap import corrected_summary, summarize_by_duration


def test_incomplete_duration_row_is_excluded_from_scientific_summary():
    rows = [
        {
            "scenario_id": 0,
            "action_id": "a0",
            "protocol": "partial_service_survivors",
            "requested_duration": 8,
            "executed_dynamic_slots": 2,
            "rollout_complete": False,
            "result_scientifically_valid": False,
            "delta_top_reward_fd": 1.0,
            "delta_top_reward_hbf": 1.0,
        }
    ]

    summary_rows = summarize_by_duration(rows)

    row = next(item for item in summary_rows if item["duration"] == 8)
    assert row["scientific_summary"] is False
    assert row["rows"] == 0
    assert row["incomplete_or_invalid_rows"] == 1


def test_classification_rejects_incomplete_inputs():
    rows = [
        {
            "scenario_id": 0,
            "action_id": "a0",
            "protocol": "partial_service_survivors",
            "requested_duration": 8,
            "executed_dynamic_slots": 2,
            "rollout_complete": False,
            "result_scientifically_valid": False,
            "delta_top_reward_fd": 1.0,
            "delta_top_reward_hbf": 1.0,
        }
    ]

    summary = corrected_summary(rows, argparse.Namespace(max_dynamic_slots=2))

    assert summary["final_outcome"] == "A5"
    assert summary["scientific_rows"] == 0
    assert summary["incomplete_or_invalid_rows"] == 1


def test_completed_mixed_hbf_rows_can_classify_a1():
    base = {
        "scenario_id": 0,
        "protocol": "partial_service_survivors",
        "requested_duration": 2,
        "executed_dynamic_slots": 2,
        "rollout_complete": True,
        "result_scientifically_valid": True,
        "delta_top_reward_fd": 0.0,
    }
    rows = [
        {**base, "action_id": "a0", "delta_top_reward_hbf": 0.2},
        {**base, "action_id": "a1", "delta_top_reward_hbf": -0.2},
    ]

    summary = corrected_summary(rows, argparse.Namespace(max_dynamic_slots=2))

    assert summary["final_outcome"] == "A1"
    assert summary["scientific_rows"] == 2


def test_summary_raises_if_incomplete_row_enters_scientific_group():
    rows = [
        {
            "scenario_id": 0,
            "action_id": "a0",
            "protocol": "partial_service_survivors",
            "requested_duration": 2,
            "executed_dynamic_slots": 1,
            "rollout_complete": False,
            "result_scientifically_valid": True,
            "delta_top_reward_fd": 0.0,
            "delta_top_reward_hbf": 0.0,
        }
    ]

    with pytest.raises(AssertionError, match="incomplete duration row"):
        summarize_by_duration(rows)
