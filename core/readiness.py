from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np


FOUR_PLACEMENTS = (
    "compact_left",
    "compact_center",
    "full_aperture_uniform",
    "compact_right",
)
FORMAL_THREE_PLACEMENTS = FOUR_PLACEMENTS[:3]


def relative_span(values: Iterable[float]) -> float | None:
    array = np.asarray(list(values), dtype=float)
    if array.size < 2 or not np.all(np.isfinite(array)):
        return None
    return float(
        (np.max(array) - np.min(array))
        / max(abs(float(np.median(array))), 1.0e-12)
    )


def focused_readiness_metrics(
    fast_interval_rows: list[dict[str, Any]],
    top_action_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    fast_valid_count = sum(
        _as_bool(row.get("fast_interval_valid")) for row in fast_interval_rows
    )
    top_valid_count = sum(
        _as_bool(row.get("top_action_valid")) for row in top_action_rows
    )
    fast_total = len(fast_interval_rows)
    top_total = len(top_action_rows)
    fast_fraction = fast_valid_count / fast_total if fast_total else 0.0
    top_fraction = top_valid_count / top_total if top_total else 0.0

    rows_by_offset: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in top_action_rows:
        rows_by_offset[int(row["offset"])][str(row["placement_name"])] = row

    complete_four_spans: dict[str, float] = {}
    complete_formal_spans: dict[str, float] = {}
    valid_pair_spans: dict[str, float] = {}
    incomplete_reasons: dict[str, list[str]] = {}
    for offset, by_placement in sorted(rows_by_offset.items()):
        key = str(offset)
        reasons: list[str] = []
        four_values = _complete_values(
            by_placement, FOUR_PLACEMENTS, reasons, "complete_four"
        )
        if four_values is not None:
            span = relative_span(four_values)
            if span is not None:
                complete_four_spans[key] = span
        formal_reasons: list[str] = []
        formal_values = _complete_values(
            by_placement,
            FORMAL_THREE_PLACEMENTS,
            formal_reasons,
            "complete_formal_three",
        )
        if formal_values is not None:
            span = relative_span(formal_values)
            if span is not None:
                complete_formal_spans[key] = span
        reasons.extend(formal_reasons)
        valid_values = [
            float(row["top_action_sensing_utility"])
            for row in by_placement.values()
            if _as_bool(row.get("top_action_valid"))
            and _finite(row.get("top_action_sensing_utility"))
        ]
        pair_span = relative_span(valid_values)
        if pair_span is not None:
            valid_pair_spans[key] = pair_span
        if reasons:
            incomplete_reasons[key] = sorted(set(reasons))

    valid_fast_rows = [
        row
        for row in fast_interval_rows
        if _as_bool(row.get("fast_interval_valid"))
    ]
    valid_interval_checks = {
        "gamma_fraction": _all_equal_one(
            valid_fast_rows, "factorized_hbf_gamma_fraction"
        ),
        "active_user_rate_fraction": _all_equal_one(
            valid_fast_rows, "active_user_rate_target_fraction"
        ),
        "raw_covariance_power": _all_true(
            valid_fast_rows, "raw_covariance_power_valid"
        ),
        "physical_power": _all_true(
            valid_fast_rows, "physical_power_budget_valid"
        ),
        "factorization": _all_true(valid_fast_rows, "factorization_valid"),
        "actual_hbf_reward_authority": _all_true(
            valid_fast_rows, "actual_hbf_reward_authority_confirmed"
        ),
    }
    no_material_acceptance = bool(
        all(
            not _as_bool(row.get("materially_infeasible_candidate_accepted"))
            for row in fast_interval_rows
        )
    )
    complete_four_median = _median_or_none(complete_four_spans.values())
    complete_formal_median = _median_or_none(complete_formal_spans.values())
    gate_checks = {
        "fast_interval_validity_fraction_at_least_0_95": (
            fast_fraction >= 0.95
        ),
        "top_action_validity_fraction_at_least_0_90": top_fraction >= 0.90,
        "at_least_two_complete_four_offsets": len(complete_four_spans) >= 2,
        "complete_four_median_relative_span_at_least_0_03": bool(
            complete_four_median is not None
            and complete_four_median >= 0.03
        ),
        "all_valid_interval_physical_checks": bool(
            valid_fast_rows and all(valid_interval_checks.values())
        ),
        "no_materially_infeasible_candidate_accepted": no_material_acceptance,
    }
    return {
        "fast_interval_valid_count": fast_valid_count,
        "fast_interval_total_count": fast_total,
        "fast_interval_validity_fraction": fast_fraction,
        "top_action_valid_count": top_valid_count,
        "top_action_total_count": top_total,
        "top_action_validity_fraction": top_fraction,
        "complete_four_offset_count": len(complete_four_spans),
        "complete_four_relative_span_by_offset": complete_four_spans,
        "complete_four_median_relative_span": complete_four_median,
        "complete_formal_three_offset_count": len(complete_formal_spans),
        "complete_formal_three_relative_span_by_offset": complete_formal_spans,
        "complete_formal_three_median_relative_span": complete_formal_median,
        "valid_pair_diagnostic_span_by_offset": valid_pair_spans,
        "incomplete_offset_reasons": incomplete_reasons,
        "valid_interval_checks": valid_interval_checks,
        "no_materially_infeasible_candidate_accepted": no_material_acceptance,
        "focused_readiness_gate_checks": gate_checks,
        "focused_readiness_gate_passed": bool(all(gate_checks.values())),
    }


def _complete_values(
    by_placement: dict[str, dict[str, Any]],
    required: tuple[str, ...],
    reasons: list[str],
    label: str,
) -> list[float] | None:
    values: list[float] = []
    for placement in required:
        row = by_placement.get(placement)
        if row is None:
            reasons.append(f"{label}:missing:{placement}")
            continue
        if not _as_bool(row.get("top_action_valid")):
            reasons.append(f"{label}:invalid:{placement}")
            continue
        utility = row.get("top_action_sensing_utility")
        if not _finite(utility):
            reasons.append(f"{label}:nonfinite_utility:{placement}")
            continue
        values.append(float(utility))
    return values if len(values) == len(required) else None


def _all_equal_one(rows: list[dict[str, Any]], name: str) -> bool:
    return bool(
        rows
        and all(
            _finite(row.get(name))
            and float(row[name]) == 1.0
            for row in rows
        )
    )


def _all_true(rows: list[dict[str, Any]], name: str) -> bool:
    return bool(rows and all(_as_bool(row.get(name)) for row in rows))


def _median_or_none(values: Iterable[float]) -> float | None:
    array = np.asarray(list(values), dtype=float)
    return None if not array.size else float(np.median(array))


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def _finite(value: Any) -> bool:
    if value is None or value == "":
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False
