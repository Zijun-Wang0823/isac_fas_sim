from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from diagnostics.m4_tier1_gate import evaluate_sensing_retention_gate
from diagnostics.qos_aware_hbf_diagnostic import _write_json
from solvers.hbf_full_covariance import is_successful_stage1_status


ROOT = Path(__file__).resolve().parents[1]
M3_MODE = "fixed_direction_rank_one_communication_repair"
M4_MODE = "fixed_analog_full_covariance_sensing_first"
EXPECTED_DISCRETE_HASH = (
    "af2cf5fe1b69111c6b31e293fd751aaf7d9a070c51cd99c8729130d64d3bb184"
)
EXPECTED_CONTINUOUS_HASH = (
    "1f1bdc1b2d3b6d929154c2d52173dff4fa8d01805d86388dd78d01b463ca368f"
)
EXPECTED_M3_HASH = (
    "c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3"
)
EXPECTED_FROZEN_A2_HASH = (
    "50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9"
)
DEFAULT_TIER1 = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260719_m4_stage1_final_tier1"
    / "tier1"
)
DEFAULT_OLD_TIER1 = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260718_m4_analog_refinement_tier1"
    / "tier1"
)
DEFAULT_NUMERICAL_BASELINE = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260716_m4_numerical_fix_tier1"
    / "tier1"
)
DEFAULT_ANALOG_CONFIG = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260718_m4_analog_refinement"
    / "screening"
    / "frozen_analog_config.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit final frozen-A2 M4 Tier-1")
    parser.add_argument("--tier1-dir", type=Path, default=DEFAULT_TIER1)
    parser.add_argument("--old-tier1-dir", type=Path, default=DEFAULT_OLD_TIER1)
    parser.add_argument(
        "--numerical-baseline-dir", type=Path, default=DEFAULT_NUMERICAL_BASELINE
    )
    parser.add_argument("--analog-config", type=Path, default=DEFAULT_ANALOG_CONFIG)
    parser.add_argument("--m4-effective-hash", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verdict, comparison_rows = audit_tier1(
        tier1_dir=args.tier1_dir,
        old_tier1_dir=args.old_tier1_dir,
        numerical_baseline_dir=args.numerical_baseline_dir,
        analog_config_path=args.analog_config,
        expected_m4_hash=args.m4_effective_hash,
    )
    _write_json(args.tier1_dir / "tier1_hard_gate_verdict.json", verdict)
    _write_csv(args.tier1_dir / "old_new_interval_comparison.csv", comparison_rows)
    (args.tier1_dir / "final_tier1_hard_gate_report.md").write_text(
        _markdown_report(verdict), encoding="utf-8"
    )
    print(json.dumps(verdict["hard_gates"], indent=2, sort_keys=True))
    if not verdict["all_hard_gates_pass"]:
        raise RuntimeError("final Tier-1 hard gates failed")


def audit_tier1(
    *,
    tier1_dir: Path,
    old_tier1_dir: Path,
    numerical_baseline_dir: Path,
    analog_config_path: Path,
    expected_m4_hash: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records = _read_json(tier1_dir / "hbf_mode_comparison_full.json")
    old_records = _read_json(old_tier1_dir / "hbf_mode_comparison_full.json")
    baseline_records = _read_json(
        numerical_baseline_dir / "hbf_mode_comparison_full.json"
    )
    summary = _read_json(tier1_dir / "hbf_mode_comparison_summary.json")
    frozen = yaml.safe_load(analog_config_path.read_text(encoding="utf-8"))
    rows = _aligned_interval_rows(records)
    old_rows = {row["identity"]: row for row in _aligned_interval_rows(old_records)}
    baseline_rows = _aligned_interval_rows(baseline_records)
    if len(rows) != 18:
        raise ValueError(f"expected 18 final intervals, found {len(rows)}")

    identities = [row["identity"] for row in rows]
    statuses = [str(row["m4"].get("hbf_status")) for row in rows]
    ratios = [_sensing_ratio(row["m4"]) for row in rows]
    coverage = evaluate_sensing_retention_gate(
        identities=identities,
        statuses=statuses,
        sensing_ratios=ratios,
    )
    comparison_rows = [
        _comparison_row(row, old_rows.get(row["identity"])) for row in rows
    ]

    m4_rows = [row["m4"] for row in rows]
    m3_rows = [row["m3"] for row in rows]
    stage1_statuses = [
        str(row.get("full_covariance_stage1_status")) for row in m4_rows
    ]
    stage2_statuses = [
        str(row.get("full_covariance_stage2_status")) for row in m4_rows
    ]
    stage1_selected = [str(row.get("stage1_selected_solver")) for row in m4_rows]
    stage2_selected = [str(row.get("selected_stage2_solver")) for row in m4_rows]
    stage1_fallback = [bool(row.get("stage1_fallback_used", False)) for row in m4_rows]
    stage2_fallback = [bool(row.get("fallback_used", False)) for row in m4_rows]
    certificate_bypass = [
        bool(row.get("stage1_certificate_bypass", False)) for row in m4_rows
    ]
    successful_stage2 = {"optimal", "optimal_inaccurate"}

    scheduled_pairs = int(sum(int(row["scheduled_pair_count"]) for row in m4_rows))
    gamma_satisfied = int(sum(int(row["gamma_satisfied_count"]) for row in m4_rows))
    rate_valid_count = int(
        sum(
            row.get("active_user_rate_target_fraction") == 1.0
            and row.get("active_user_rate_target_satisfied") is True
            for row in m4_rows
        )
    )
    hardware_valid_count = int(sum(row.get("hardware_valid") is True for row in m4_rows))
    finite_metrics_count = int(sum(_finite_metrics(row) for row in m4_rows))
    m3_certificate_count = int(
        sum(row.get("m3_certificate_valid") is True for row in m4_rows)
    )
    physical_power_count = int(
        sum(row.get("physical_power_budget_valid") is True for row in m4_rows)
    )
    power_consistency_count = int(
        sum(
            row.get("covariance_factor_power_consistency_valid") is True
            for row in m4_rows
        )
    )
    power_finite_count = int(
        sum(row.get("power_accounting_finite") is True for row in m4_rows)
    )
    m4_sensing_ge_m3_count = int(
        sum(
            _not_less(
                _float(row["m4"].get("factorized_hbf_sensing_utility")),
                _float(row["m3"].get("factorized_hbf_sensing_utility")),
            )
            for row in rows
        )
    )
    m4_within_fd_count = int(
        sum(
            _not_greater(
                _float(row["m4"].get("factorized_hbf_sensing_utility")),
                _float(row["m4"].get("fd_upper_sensing_utility")),
            )
            for row in rows
            if row["m4"].get("fd_upper_comparable") is True
        )
    )
    fd_comparable_count = int(
        sum(row.get("fd_upper_comparable") is True for row in m4_rows)
    )
    m4_reward_ge_m3_count = int(
        sum(
            _not_less(
                _float(row["m4"].get("fast_reward")),
                _float(row["m3"].get("fast_reward")),
            )
            for row in rows
        )
    )
    reconciliation_count = int(
        sum(_float(row.get("fast_reward_reconciliation_error")) == 0.0 for row in m4_rows)
    )
    rewards = np.asarray([float(row["fast_reward"]) for row in m4_rows])
    baseline_rewards = np.asarray(
        [float(row["m4"]["fast_reward"]) for row in baseline_rows]
    )
    reward_mean = float(np.mean(rewards))
    reward_median = float(np.median(rewards))
    baseline_reward_mean = float(np.mean(baseline_rewards))
    baseline_reward_median = float(np.median(baseline_rewards))

    manifest_old_hash = _file_hash(old_tier1_dir / "case_selection_manifest.json")
    manifest_new_hash = _file_hash(tier1_dir / "case_selection_manifest.json")
    m3_hashes = sorted({str(row.get("algorithm_hash")) for row in m3_rows})
    m4_hashes = sorted({str(row.get("algorithm_hash")) for row in m4_rows})
    a2_hashes = sorted({str(row.get("analog_algorithm_hash")) for row in m4_rows})
    physical_hashes = sorted({str(row.get("physical_hash")) for row in m4_rows})
    evaluation_statuses_valid = bool(
        all(
            row.get(key) == "evaluated"
            for row in m4_rows
            for key in (
                "gamma_evaluation_status",
                "rate_evaluation_status",
                "power_evaluation_status",
                "sensing_evaluation_status",
                "factorization_evaluation_status",
            )
        )
    )
    no_silent_fallback = bool(
        all(
            (not used)
            or (
                row.get("stage1_fallback_solver") == "SCS"
                and row.get("stage1_fallback_status")
                in {"optimal", "optimal_inaccurate"}
            )
            for row, used in zip(m4_rows, stage1_fallback)
        )
        and all(
            (not used)
            or (
                row.get("fallback_solver") == "SCS"
                and row.get("fallback_status") in {"optimal", "optimal_inaccurate"}
            )
            for row, used in zip(m4_rows, stage2_fallback)
        )
    )
    hard_gates = {
        "engineering_m4_ok_18_of_18": statuses.count("ok") == 18,
        "engineering_hardware_valid_18_of_18": hardware_valid_count == 18,
        "engineering_finite_metrics_18_of_18": finite_metrics_count == 18,
        "engineering_all_evaluations_completed": evaluation_statuses_valid,
        "engineering_no_silent_fallback": no_silent_fallback,
        "stage1_all_final_statuses_successful": all(
            is_successful_stage1_status(status) for status in stage1_statuses
        ),
        "stage1_no_m3_feasible_case_labeled_infeasible": all(
            not (
                row.get("m3_certificate_valid") is True
                and "infeasible" in str(row.get("full_covariance_final_status", ""))
            )
            for row in m4_rows
        ),
        "stage2_all_statuses_successful": all(
            status in successful_stage2 for status in stage2_statuses
        ),
        "communication_factorized_gamma_288_of_288": (
            scheduled_pairs == 288 and gamma_satisfied == 288
        ),
        "communication_active_rate_target_18_of_18": rate_valid_count == 18,
        "communication_m3_certificate_18_of_18": m3_certificate_count == 18,
        "communication_no_near_zero_collapse": all(
            float(row["hbf_rate_bps"]) >= 1.0e6 for row in m4_rows
        ),
        "power_physical_valid_18_of_18": physical_power_count == 18,
        "power_covariance_factor_consistent_18_of_18": power_consistency_count == 18,
        "power_accounting_finite_18_of_18": power_finite_count == 18,
        "sensing_m4_at_least_m3_18_of_18": m4_sensing_ge_m3_count == 18,
        "sensing_m4_within_comparable_fd_upper": (
            fd_comparable_count == 18 and m4_within_fd_count == 18
        ),
        "sensing_engineering_gate": coverage["engineering_gate_pass"],
        "sensing_retention_coverage_17_of_18": coverage["sensing_gate_pass"],
        "reward_m4_at_least_m3_18_of_18": m4_reward_ge_m3_count == 18,
        "reward_mean_at_least_numerical_fix_baseline": (
            _not_less(reward_mean, baseline_reward_mean)
        ),
        "reward_median_at_least_numerical_fix_baseline": (
            _not_less(reward_median, baseline_reward_median)
        ),
        "reward_reconciliation_exact_18_of_18": reconciliation_count == 18,
        "hash_continuous_physical_unchanged": physical_hashes
        == [EXPECTED_CONTINUOUS_HASH],
        "hash_frozen_a2_unchanged": a2_hashes == [EXPECTED_FROZEN_A2_HASH],
        "hash_m3_unchanged": m3_hashes == [EXPECTED_M3_HASH],
        "hash_m4_matches_documented_effective_hash": m4_hashes
        == [expected_m4_hash],
        "manifest_byte_identical": manifest_new_hash == manifest_old_hash,
    }
    verdict = {
        "schema_version": "m4_stage1_final_tier1_hard_gate_v1",
        "tier1_dir": str(tier1_dir),
        "runtime_seconds": float(summary["runtime_seconds"]),
        "case_count": len(records),
        "interval_count": len(rows),
        "counts": {
            "m4_ok": statuses.count("ok"),
            "hardware_valid": hardware_valid_count,
            "finite_metrics": finite_metrics_count,
            "certificate_bypass": int(sum(certificate_bypass)),
            "stage1_selected_solver": dict(sorted(Counter(stage1_selected).items())),
            "primary_stage1_status": dict(
                sorted(Counter(str(row.get("primary_stage1_status")) for row in m4_rows).items())
            ),
            "stage1_fallback_used": int(sum(stage1_fallback)),
            "stage2_selected_solver": dict(sorted(Counter(stage2_selected).items())),
            "stage2_status": dict(sorted(Counter(stage2_statuses).items())),
            "stage2_fallback_used": int(sum(stage2_fallback)),
            "gamma_satisfied": gamma_satisfied,
            "scheduled_pairs": scheduled_pairs,
            "rate_target_valid": rate_valid_count,
            "m3_certificate_valid": m3_certificate_count,
            "physical_power_valid": physical_power_count,
            "power_consistency_valid": power_consistency_count,
            "power_accounting_finite": power_finite_count,
            "m4_sensing_ge_m3": m4_sensing_ge_m3_count,
            "m4_within_fd": m4_within_fd_count,
            "m4_reward_ge_m3": m4_reward_ge_m3_count,
            "reward_reconciliation_exact": reconciliation_count,
        },
        "sensing": coverage,
        "reward": {
            "mean": reward_mean,
            "median": reward_median,
            "numerical_fix_baseline_mean": baseline_reward_mean,
            "numerical_fix_baseline_median": baseline_reward_median,
        },
        "hashes": {
            "discrete_physical": EXPECTED_DISCRETE_HASH,
            "continuous_physical": physical_hashes,
            "frozen_a2": a2_hashes,
            "m3": m3_hashes,
            "old_m4": sorted({str(row["m4"].get("algorithm_hash")) for row in old_rows.values()}),
            "new_m4_effective": m4_hashes,
            "old_manifest_sha256": manifest_old_hash,
            "new_manifest_sha256": manifest_new_hash,
        },
        "hard_gates": hard_gates,
        "all_hard_gates_pass": bool(all(hard_gates.values())),
    }
    return verdict, comparison_rows


def _aligned_interval_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        case = record["case"]
        m3_intervals = record["modes"][M3_MODE]["intervals"]
        m4_intervals = record["modes"][M4_MODE]["intervals"]
        if len(m3_intervals) != len(m4_intervals):
            raise ValueError("M3/M4 interval counts do not align")
        base = "|".join(
            str(value)
            for value in (
                case["placement_mode"],
                case["trajectory_offset"],
                case["user_index"],
                case["assigned_rb_count"],
            )
        )
        for index, (m3, m4) in enumerate(zip(m3_intervals, m4_intervals)):
            rows.append({"identity": f"{base}|{index}", "m3": m3, "m4": m4})
    return rows


def _comparison_row(
    row: dict[str, Any], old: dict[str, Any] | None
) -> dict[str, Any]:
    old_m4 = {} if old is None else old["m4"]
    new_m4 = row["m4"]
    return {
        "identity": row["identity"],
        "old_hbf_status": old_m4.get("hbf_status"),
        "new_hbf_status": new_m4.get("hbf_status"),
        "old_stage1_status": old_m4.get("full_covariance_stage1_status"),
        "new_stage1_status": new_m4.get("full_covariance_stage1_status"),
        "new_stage1_certificate_bypass": new_m4.get("stage1_certificate_bypass"),
        "new_stage1_selected_solver": new_m4.get("stage1_selected_solver"),
        "new_stage1_fallback_used": new_m4.get("stage1_fallback_used"),
        "new_stage2_selected_solver": new_m4.get("selected_stage2_solver"),
        "new_stage2_fallback_used": new_m4.get("fallback_used"),
        "old_m4_over_fd_sensing": _sensing_ratio(old_m4),
        "new_m4_over_fd_sensing": _sensing_ratio(new_m4),
        "old_fast_reward": old_m4.get("fast_reward"),
        "new_fast_reward": new_m4.get("fast_reward"),
        "new_factorized_gamma_fraction": new_m4.get(
            "factorized_hbf_gamma_fraction"
        ),
        "new_active_user_rate_target_fraction": new_m4.get(
            "active_user_rate_target_fraction"
        ),
        "new_physical_power_valid": new_m4.get("physical_power_budget_valid"),
        "new_power_consistency_valid": new_m4.get(
            "covariance_factor_power_consistency_valid"
        ),
    }


def _sensing_ratio(row: dict[str, Any]) -> float | None:
    sensing = _float(row.get("factorized_hbf_sensing_utility"))
    upper = _float(row.get("fd_upper_sensing_utility"))
    if sensing is None or upper in {None, 0.0} or row.get("hbf_status") != "ok":
        return None
    return float(sensing / upper)


def _finite_metrics(row: dict[str, Any]) -> bool:
    required = (
        row.get("hbf_rate_bps"),
        row.get("factorized_hbf_sensing_utility"),
        row.get("total_power_w"),
        row.get("fast_reward"),
        row.get("factorized_hbf_gamma_fraction"),
    )
    return bool(all(_float(value) is not None for value in required))


def _float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _not_less(value: float | None, reference: float | None) -> bool:
    if value is None or reference is None:
        return False
    tolerance = max(1.0e-8, 1.0e-6 * max(abs(reference), 1.0))
    return bool(value + tolerance >= reference)


def _not_greater(value: float | None, reference: float | None) -> bool:
    if value is None or reference is None:
        return False
    tolerance = max(1.0e-8, 1.0e-6 * max(abs(reference), 1.0))
    return bool(value <= reference + tolerance)


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _markdown_report(verdict: dict[str, Any]) -> str:
    counts = verdict["counts"]
    sensing = verdict["sensing"]
    reward = verdict["reward"]
    hashes = verdict["hashes"]
    return "\n".join(
        [
            "# M4 Stage-1 Final Tier-1 Hard-Gate Report",
            "",
            f"- Final verdict: `{'PASS' if verdict['all_hard_gates_pass'] else 'FAIL'}`",
            f"- Tier-1 path: `{verdict['tier1_dir']}`",
            f"- Runtime: `{verdict['runtime_seconds']:.6f} s`",
            f"- M4 status: `{counts['m4_ok']}/18 ok`",
            f"- Stage-1 certificate bypass: `{counts['certificate_bypass']}/18`",
            f"- Stage-1 selected solvers: `{counts['stage1_selected_solver']}`",
            f"- Stage-1 fallback: `{counts['stage1_fallback_used']}/18`",
            f"- Stage-2 selected solvers: `{counts['stage2_selected_solver']}`",
            f"- Stage-2 fallback: `{counts['stage2_fallback_used']}/18`",
            f"- Factorized gamma: `{counts['gamma_satisfied']}/{counts['scheduled_pairs']}`",
            f"- Active-user rate target: `{counts['rate_target_valid']}/18`",
            f"- Physical power: `{counts['physical_power_valid']}/18`",
            f"- Covariance-factor consistency: `{counts['power_consistency_valid']}/18`",
            f"- M4 sensing >= M3: `{counts['m4_sensing_ge_m3']}/18`",
            f"- M4 sensing <= FD upper: `{counts['m4_within_fd']}/18`",
            f"- p10 linear/lower/nearest: `{sensing['p10_linear']:.10f}` / `{sensing['p10_lower']:.10f}` / `{sensing['p10_nearest']:.10f}`",
            f"- Retention coverage >= 0.70: `{sensing['retention_coverage_count_070']}/18`",
            f"- Below 0.70: `{sensing['identities_below_070']}`",
            f"- Reward mean/median: `{reward['mean']:.10f}` / `{reward['median']:.10f}`",
            f"- Numerical-fix baseline mean/median: `{reward['numerical_fix_baseline_mean']:.10f}` / `{reward['numerical_fix_baseline_median']:.10f}`",
            f"- Continuous physical hash: `{hashes['continuous_physical']}`",
            f"- Frozen A2 hash: `{hashes['frozen_a2']}`",
            f"- M3 hash: `{hashes['m3']}`",
            f"- M4 effective hash: `{hashes['new_m4_effective']}`",
            f"- Manifest SHA256: `{hashes['new_manifest_sha256']}`",
            "",
            "Tier-2、calibration 和 RL training 均未运行。",
            "",
        ]
    )


if __name__ == "__main__":
    main()
