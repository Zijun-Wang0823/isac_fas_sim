from __future__ import annotations

import copy

import pytest

from diagnostics.broader_no_update_placement_audit import (
    OFFSETS,
    PLACEMENTS,
    analyze_records,
)


def _records(kind: str = "pass", offsets=OFFSETS):
    factors = {
        "compact_left": 0.92,
        "compact_center": 0.97,
        "full_aperture_uniform": 1.0,
        "compact_right": 1.04,
        "two_edge_split": 1.09,
        "alternating_left_right": 1.15,
    }
    records = []
    for offset_index, offset in enumerate(offsets):
        for placement in PLACEMENTS:
            factor = factors[placement]
            if kind in {"weak", "failure"}:
                factor = 1.0
            if kind == "warning":
                current = 1.0 + 0.002 * ((offset_index + len(placement)) % 3)
                reward = 0.0
            else:
                current = factor * (1.0 + 0.001 * offset_index)
                reward = 2.0 * current if kind == "pass" else 0.0
            valid = not (
                kind == "failure"
                and offset == offsets[0]
                and placement == PLACEMENTS[0]
            )
            top = {
                "offset": offset,
                "placement_name": placement,
                "matched_predecision_state_hash": f"matched_{offset}",
                "mean_hbf_illumination_by_object": [100.0 * factor, 120.0 * factor],
                "mean_sum_only_hbf_illumination": 220.0 * factor,
                "wallclock_current_normalized_sensing_utility": current,
                "top_reward": reward,
                "all_fast_valid": valid,
                "any_fallback": False,
            }
            fast = {
                "fast_interval_valid": valid,
                "fallback_used": False,
                "solver_status": "ok",
                "full_covariance_stage2_status": "full_covariance_optimal",
                "sensing_illumination_hbf_by_object": [
                    100.0 * factor,
                    120.0 * factor,
                ],
            }
            records.append(
                {
                    "top_action": top,
                    "fast_intervals": [fast, copy.deepcopy(fast)],
                }
            )
    return records


def test_broader_audit_passes_action_level_placement_signal():
    analysis = analyze_records(
        _records(), OFFSETS, PLACEMENTS, tie_relative_tolerance=1.0e-3
    )
    assert analysis["summary"]["top_action_count"] == 36
    assert analysis["summary"]["fast_interval_count"] == 72
    assert analysis["verdict"]["verdict"] == "PASS_PLACEMENT_SIGNAL_READY"
    assert analysis["verdict"]["one_update_smoke_authorized_later"] is True


@pytest.mark.parametrize(
    ("kind", "offsets", "expected"),
    [
        (
            "weak",
            OFFSETS,
            "INCONCLUSIVE_INSUFFICIENT_PLACEMENT_EXCITATION",
        ),
        ("failure", OFFSETS, "FAIL_NUMERICAL_OR_FEASIBILITY"),
        (
            "pass",
            OFFSETS[:-1],
            "INCONCLUSIVE_INSUFFICIENT_ACTION_LEVEL_SAMPLES",
        ),
        ("warning", OFFSETS, "WARN_POSSIBLE_OVER_NORMALIZATION"),
    ],
)
def test_broader_audit_verdict_priority_and_names(kind, offsets, expected):
    analysis = analyze_records(
        _records(kind, offsets),
        offsets,
        PLACEMENTS,
        tie_relative_tolerance=1.0e-3,
    )
    assert analysis["verdict"]["verdict"] == expected
    assert analysis["verdict"]["one_update_smoke_authorized_later"] is False
