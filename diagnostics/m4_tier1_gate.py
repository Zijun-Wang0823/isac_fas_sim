from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def evaluate_sensing_retention_gate(
    *,
    identities: Sequence[str],
    statuses: Sequence[str],
    sensing_ratios: Sequence[float | None],
    required_interval_count: int = 18,
    retention_threshold: float = 0.70,
    required_coverage_count: int = 17,
) -> dict[str, Any]:
    if not (len(identities) == len(statuses) == len(sensing_ratios)):
        raise ValueError("identities, statuses, and sensing_ratios must align")
    if required_interval_count <= 0:
        raise ValueError("required_interval_count must be positive")
    if not 0 <= required_coverage_count <= required_interval_count:
        raise ValueError("required_coverage_count must be within interval count")

    finite_ratios = [
        None
        if value is None or not np.isfinite(float(value))
        else float(value)
        for value in sensing_ratios
    ]
    status_ok = [str(status) == "ok" for status in statuses]
    finite_ok = [value is not None for value in finite_ratios]
    interval_count_valid = len(identities) == required_interval_count
    status_ok_count = int(sum(status_ok))
    finite_ratio_count = int(sum(finite_ok))
    valid_metric = [
        bool(status_valid and finite_valid)
        for status_valid, finite_valid in zip(status_ok, finite_ok)
    ]
    valid_metric_count = int(sum(valid_metric))
    engineering_gate_pass = bool(
        interval_count_valid
        and status_ok_count == required_interval_count
        and finite_ratio_count == required_interval_count
    )

    failure_aware_ratios = np.asarray(
        [
            value if valid else 0.0
            for value, valid in zip(finite_ratios, valid_metric)
        ],
        dtype=float,
    )
    valid_only_ratios = np.asarray(
        [
            value
            for value, valid in zip(finite_ratios, valid_metric)
            if valid and value is not None
        ],
        dtype=float,
    )
    coverage_flags = [
        bool(status_valid and value is not None and value >= retention_threshold)
        for status_valid, value in zip(status_ok, finite_ratios)
    ]
    coverage_count = int(sum(coverage_flags))
    coverage = float(coverage_count / required_interval_count)
    below_identities = [
        str(identity)
        for identity, covered in zip(identities, coverage_flags)
        if not covered
    ]
    required_coverage = float(required_coverage_count / required_interval_count)
    sensing_gate_pass = bool(
        engineering_gate_pass and coverage >= required_coverage
    )

    failure_statistics = _statistics(failure_aware_ratios)
    valid_statistics = _statistics(valid_only_ratios)
    return {
        "schema_version": "m4_tier1_empirical_sensing_gate_v1",
        "required_interval_count": int(required_interval_count),
        "observed_interval_count": len(identities),
        "status_ok_count": status_ok_count,
        "finite_ratio_count": finite_ratio_count,
        "status_success_count": status_ok_count,
        "status_success_fraction": float(
            status_ok_count / required_interval_count
        ),
        "finite_metric_count": finite_ratio_count,
        "finite_metric_fraction": float(
            finite_ratio_count / required_interval_count
        ),
        "valid_metric_count": valid_metric_count,
        "valid_metric_fraction": float(
            valid_metric_count / required_interval_count
        ),
        "engineering_gate_pass": engineering_gate_pass,
        "retention_threshold": float(retention_threshold),
        "required_coverage_count": int(required_coverage_count),
        "required_coverage_fraction": required_coverage,
        "retention_coverage_070": coverage,
        "retention_coverage_count_070": coverage_count,
        "count_below_070": len(below_identities),
        "identities_below_070": below_identities,
        "p10_linear": _quantile(failure_aware_ratios, "linear"),
        "p10_lower": _quantile(failure_aware_ratios, "lower"),
        "p10_nearest": _quantile(failure_aware_ratios, "nearest"),
        "backward_comparison_p10_linear_at_least_070": bool(
            failure_aware_ratios.size
            and _quantile(failure_aware_ratios, "linear")
            >= retention_threshold
        ),
        "success_fraction": float(
            valid_metric_count / required_interval_count
        ),
        "failure_count": int(required_interval_count - valid_metric_count),
        "failure_aware_mean": failure_statistics["mean"],
        "failure_aware_median": failure_statistics["median"],
        "failure_aware_p10": failure_statistics["p10"],
        "failure_aware_minimum": failure_statistics["minimum"],
        "valid_only_count": int(valid_only_ratios.size),
        "valid_only_mean": valid_statistics["mean"],
        "valid_only_median": valid_statistics["median"],
        "valid_only_p10": valid_statistics["p10"],
        "valid_only_minimum": valid_statistics["minimum"],
        "sensing_gate_pass": sensing_gate_pass,
        "hard_gate_pass": sensing_gate_pass,
    }


def _quantile(values: np.ndarray, method: str) -> float | None:
    if not values.size:
        return None
    return float(np.quantile(values, 0.10, method=method))


def _statistics(values: np.ndarray) -> dict[str, float | None]:
    if not values.size:
        return {"mean": None, "median": None, "p10": None, "minimum": None}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p10": _quantile(values, "linear"),
        "minimum": float(np.min(values)),
    }
