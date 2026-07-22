from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from diagnostics.audit_m4_final_tier1 import (
    DEFAULT_TIER1,
    M3_MODE,
    M4_MODE,
    _aligned_interval_rows,
    _float,
    _not_greater,
    _not_less,
    _read_json,
)
from diagnostics.fd_hbf_rate_decomposition_diagnostic import (
    _read_csv,
    _select_tier2,
)
from diagnostics.m4_release_closeout import (
    DEFAULT_ANALOG_CONFIG,
    EXPECTED_M4_HASH,
    TIER2_COMMAND,
    TIER2_RUN_DIR,
    verify_hashes,
)
from diagnostics.m4_tier1_gate import evaluate_sensing_retention_gate
from diagnostics.qos_aware_hbf_diagnostic import (
    AUDIT_SCHEMA_VERSION,
    SOURCE,
    _critical_margin_summary,
    _manifest_key,
    _manifest_keys_from_path,
    _manifest_row,
    _tier2_manifest_document,
    _write_json,
)
from solvers.hbf_analog_refinement import classify_analog_loss
from solvers.hbf_full_covariance import is_successful_stage1_status


OUTPUT_DIR = TIER2_RUN_DIR / "tier2"
MANIFEST_PATH = OUTPUT_DIR / "tier2_case_selection_manifest.json"
PLAN_PATH = OUTPUT_DIR / "tier2_declared_validation_plan.json"
OVERLAP_PATH = OUTPUT_DIR / "tier2_overlap_report.json"
SEMANTIC_HASH_FIELDS = (
    "physical_state_hash",
    "placement_hash",
    "channel_hash",
    "schedule_hash",
    "combined_case_hash",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze or finalize held-out M4 Tier-2")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "finalize"):
        child = subparsers.add_parser(name)
        child.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        result = prepare_tier2(args.output_dir)
        print(json.dumps(result, indent=2, sort_keys=True))
        if result["overlap"]["exact_overlap_count"]:
            raise RuntimeError("Tier-2 exact overlap with Tier-1 is nonzero")
    else:
        verdict = finalize_tier2(args.output_dir)
        print(json.dumps(verdict["hard_gates"], indent=2, sort_keys=True))
        if verdict["verdict"] == "FAIL":
            raise RuntimeError("Tier-2 hard gates failed")


def prepare_tier2(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tier1_keys = _manifest_keys_from_path(
        DEFAULT_TIER1 / "case_selection_manifest.json"
    )
    selected = _select_tier2(
        _read_csv(SOURCE),
        excluded_case_keys=tier1_keys,
    )
    manifest = _tier2_manifest_document([_manifest_row(row) for row in selected])
    manifest_path = output_dir / "tier2_case_selection_manifest.json"
    _write_json(manifest_path, manifest)
    manifest_sha256 = _sha256(manifest_path)
    overlap = build_overlap_report(manifest, tier1_keys)
    overlap["tier2_manifest_sha256"] = manifest_sha256
    _write_json(output_dir / "tier2_overlap_report.json", overlap)
    if overlap["exact_overlap_count"]:
        return {
            "manifest": manifest,
            "manifest_sha256": manifest_sha256,
            "overlap": overlap,
            "plan_created": False,
        }

    hashes = verify_hashes()
    plan = {
        "schema_version": "frozen_m4_tier2_declared_validation_plan_v1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha256,
        "declared_case_count": int(manifest["declared_case_count"]),
        "declared_interval_count": int(manifest["declared_interval_count"]),
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "algorithms": {
            "frozen_a2": "a2_balanced_robust",
            "frozen_a2_hash": hashes["observed"]["frozen_a2"],
            "unchanged_m4_hash": hashes["observed"]["m4_effective"],
            "canonical_m3_hash": hashes["observed"]["m3"],
            "comparable_fd_upper_reference": "unrestricted_fd_same_state",
            "continuous_physical_hash": hashes["observed"]["continuous_physical"],
            "discrete_physical_hash": hashes["observed"]["discrete_physical"],
        },
        "hard_gates": {
            "engineering_success_fraction": 1.0,
            "factorized_gamma_fraction": 1.0,
            "rate_target_valid_fraction": 1.0,
            "raw_power_valid_fraction": 1.0,
            "factorized_power_valid_fraction": 1.0,
            "power_consistency_valid_fraction": 1.0,
            "m4_sensing_at_least_m3_each": True,
            "m4_sensing_at_most_fd_each_comparable": True,
            "retention_threshold": 0.70,
            "retention_required_coverage_fraction": 0.90,
            "catastrophic_retention_minimum": 0.50,
            "reward_mean_at_least_m3": True,
            "reward_median_at_least_m3": True,
            "reward_interval_fraction_at_least_m3": 0.90,
        },
        "summary_metrics": [
            "engineering",
            "communication",
            "power",
            "sensing",
            "reward",
            "solver_margin",
            "power_concentration",
            "rate_overservice",
        ],
        "runtime_metrics": [
            "total",
            "interval",
            "analog_design",
            "stage1",
            "stage2",
        ],
        "failure_handling": (
            "failed intervals use declared failure-aware values and are excluded "
            "from valid-only statistics"
        ),
        "solver_fallback_handling": (
            "fallback must be explicit; every fallback post-check must pass; "
            "otherwise FAIL"
        ),
        "no_retuning_declaration": True,
        "no_replacement_after_execution_starts": True,
        "exact_command": TIER2_COMMAND,
        "calibration_authorized": False,
        "training_authorized": False,
    }
    _write_json(output_dir / "tier2_declared_validation_plan.json", plan)
    return {
        "manifest": manifest,
        "manifest_sha256": manifest_sha256,
        "overlap": overlap,
        "plan_created": True,
    }


def build_overlap_report(
    tier2_manifest: dict[str, Any],
    tier1_keys: set[tuple[str, int, int, int]],
) -> dict[str, Any]:
    tier2_cases = list(tier2_manifest["cases"])
    tier2_keys = {_manifest_key(row) for row in tier2_cases}
    exact = sorted(tier1_keys.intersection(tier2_keys))

    tier1_records = _read_json(DEFAULT_TIER1 / "hbf_mode_comparison_full.json")
    tier1_intervals = _aligned_interval_rows(tier1_records)
    tier1_hash_sets = {
        name: {
            str(aligned["m4"].get(name))
            for aligned in tier1_intervals
            if aligned["m4"].get(name)
        }
        for name in (
            "physical_state_hash",
            "placement_hash",
            "channel_hash",
            "schedule_hash",
            "combined_case_hash",
        )
    }
    partial_rows = []
    for row in tier2_cases:
        matches = []
        source_mapping = {
            "placement_hash": row.get("placement_hash"),
            "schedule_hash": row.get("schedule_hash"),
            "channel_hash": row.get("source_channel_hash"),
            "combined_case_hash": row.get("combined_source_case_hash"),
        }
        for name, value in source_mapping.items():
            if value and str(value) in tier1_hash_sets.get(name, set()):
                matches.append(name)
        if row.get("state_hash") in {
            record["case"].get("snapshot_identity") for record in tier1_records
        }:
            matches.append("state_hash")
        if matches and _manifest_key(row) not in tier1_keys:
            partial_rows.append(
                {"case_identity": row["case_identity"], "matching_hashes": matches}
            )
    return {
        "schema_version": "tier1_tier2_overlap_report_v1",
        "tier1_case_count": len(tier1_keys),
        "tier2_case_count": len(tier2_keys),
        "exact_overlap_count": len(exact),
        "exact_overlap_identities": ["|".join(map(str, key)) for key in exact],
        "partial_overlap_count": len(partial_rows),
        "partial_overlap_cases": partial_rows,
        "unique_tier2_count": len(tier2_keys - tier1_keys),
        "replacement_count": sum(
            bool(row.get("tier2_replacement_reason")) for row in tier2_cases
        ),
        "replacement_identities": [
            row["case_identity"]
            for row in tier2_cases
            if row.get("tier2_replacement_reason")
        ],
        "source_channel_hash_availability": False,
        "actual_interval_channel_hash_check": "deferred_to_frozen_execution",
        "hard_gate_exact_overlap_zero": len(exact) == 0,
    }


def build_actual_interval_overlap_report(
    tier2_rows: list[dict[str, Any]],
    tier1_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    tier1_m4 = [row["m4"] for row in tier1_rows]
    tier2_m4 = [row["m4"] for row in tier2_rows]
    availability = {
        name: {
            "tier1_available_count": sum(bool(row.get(name)) for row in tier1_m4),
            "tier2_available_count": sum(bool(row.get(name)) for row in tier2_m4),
        }
        for name in SEMANTIC_HASH_FIELDS
    }
    comparable_fields = [
        name
        for name in SEMANTIC_HASH_FIELDS
        if availability[name]["tier1_available_count"] == len(tier1_m4)
        and availability[name]["tier2_available_count"] == len(tier2_m4)
    ]
    tier1_hash_sets = {
        name: {str(row[name]) for row in tier1_m4 if row.get(name)}
        for name in SEMANTIC_HASH_FIELDS
    }
    tier1_signatures = {
        tuple(str(row[name]) for name in comparable_fields)
        for row in tier1_m4
        if comparable_fields and all(row.get(name) for name in comparable_fields)
    }

    intervals = []
    for aligned in tier2_rows:
        row = aligned["m4"]
        hashes = {name: row.get(name) for name in SEMANTIC_HASH_FIELDS}
        matching_fields = [
            name
            for name, value in hashes.items()
            if value and str(value) in tier1_hash_sets[name]
        ]
        signature = tuple(str(row[name]) for name in comparable_fields)
        exact_semantic = bool(comparable_fields and signature in tier1_signatures)
        status = "exact" if exact_semantic else "partial" if matching_fields else "unique"
        intervals.append(
            {
                "interval_identity": aligned["identity"],
                "semantic_hashes": hashes,
                "matching_hashes": matching_fields,
                "tier1_overlap_status": status,
            }
        )

    counts = Counter(row["tier1_overlap_status"] for row in intervals)
    field_overlap_counts = {
        name: sum(name in row["matching_hashes"] for row in intervals)
        for name in SEMANTIC_HASH_FIELDS
    }
    return {
        "schema_version": "tier1_tier2_actual_interval_overlap_v1",
        "tier1_interval_count": len(tier1_rows),
        "tier2_interval_count": len(tier2_rows),
        "semantic_hash_availability": availability,
        "exact_signature_fields": comparable_fields,
        "field_overlap_counts": field_overlap_counts,
        "exact_semantic_overlap_count": int(counts["exact"]),
        "partial_semantic_overlap_count": int(counts["partial"]),
        "unique_semantic_interval_count": int(counts["unique"]),
        "intervals": intervals,
    }


def finalize_tier2(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    plan = _read_json(output_dir / "tier2_declared_validation_plan.json")
    manifest_path = output_dir / "tier2_case_selection_manifest.json"
    if _sha256(manifest_path) != plan["manifest_sha256"]:
        raise RuntimeError("Tier-2 manifest hash changed after declaration")
    hashes = verify_hashes()
    declared = plan["algorithms"]
    required_hashes_match = bool(
        hashes["observed"]["frozen_a2"] == declared["frozen_a2_hash"]
        and hashes["observed"]["m4_effective"] == declared["unchanged_m4_hash"]
        and hashes["observed"]["m3"] == declared["canonical_m3_hash"]
        and hashes["observed"]["continuous_physical"]
        == declared["continuous_physical_hash"]
    )
    if not required_hashes_match:
        raise RuntimeError("Tier-2 frozen algorithm or physical hash changed")

    records = _read_json(output_dir / "hbf_mode_comparison_full.json")
    summary = _read_json(output_dir / "hbf_mode_comparison_summary.json")
    rows = _aligned_interval_rows(records)
    overlap = _read_json(output_dir / "tier2_overlap_report.json")
    tier1_rows = _aligned_interval_rows(
        _read_json(DEFAULT_TIER1 / "hbf_mode_comparison_full.json")
    )
    actual_overlap = build_actual_interval_overlap_report(rows, tier1_rows)
    overlap["actual_interval_channel_hash_check"] = "completed"
    overlap["actual_interval_semantic_overlap"] = actual_overlap
    _write_json(output_dir / "tier2_overlap_report.json", overlap)
    required_count = int(plan["declared_interval_count"])
    if len(rows) != required_count:
        raise RuntimeError(
            f"Tier-2 expected {required_count} intervals, found {len(rows)}"
        )
    m3_rows = [row["m3"] for row in rows]
    m4_rows = [row["m4"] for row in rows]
    identities = [row["identity"] for row in rows]
    statuses = [str(row.get("hbf_status")) for row in m4_rows]
    finite = [_finite_interval(row) for row in m4_rows]
    scheduled_pairs = sum(int(row.get("scheduled_pair_count", 0)) for row in m4_rows)
    gamma_satisfied = sum(int(row.get("gamma_satisfied_count", 0)) for row in m4_rows)
    rate_valid = [
        row.get("active_user_rate_target_fraction") == 1.0
        and row.get("active_user_rate_target_satisfied") is True
        for row in m4_rows
    ]
    ratios = [_sensing_ratio(row) for row in m4_rows]
    required_coverage_count = int(math.ceil(0.90 * required_count))
    sensing_gate = evaluate_sensing_retention_gate(
        identities=identities,
        statuses=statuses,
        sensing_ratios=ratios,
        required_interval_count=required_count,
        retention_threshold=0.70,
        required_coverage_count=required_coverage_count,
    )
    m3_sensing = np.asarray(
        [float(row["factorized_hbf_sensing_utility"]) for row in m3_rows]
    )
    m4_sensing = np.asarray(
        [float(row["factorized_hbf_sensing_utility"]) for row in m4_rows]
    )
    fd_sensing = np.asarray(
        [float(row["fd_upper_sensing_utility"]) for row in m4_rows]
    )
    m3_reward = np.asarray([float(row["fast_reward"]) for row in m3_rows])
    m4_reward = np.asarray([float(row["fast_reward"]) for row in m4_rows])
    reward_ge = np.asarray(
        [_not_less(float(a), float(b)) for a, b in zip(m4_reward, m3_reward)]
    )
    stage1_fallback_rows = [
        row for row in m4_rows if bool(row.get("stage1_fallback_used", False))
    ]
    stage2_fallback_rows = [
        row for row in m4_rows if bool(row.get("fallback_used", False))
    ]
    fallback_rows = [*stage1_fallback_rows, *stage2_fallback_rows]
    fallback_postchecks_pass = all(
        row.get("hbf_status") == "ok"
        and row.get("post_factorization_status") == "ok"
        and row.get("post_gamma_status") == "ok"
        and row.get("post_rate_target_status") == "ok"
        and row.get("post_power_status") == "ok"
        for row in fallback_rows
    )
    catastrophic_valid = bool(
        sensing_gate["valid_only_minimum"] is not None
        and sensing_gate["valid_only_minimum"] >= 0.50
    )
    hard_gates = {
        "hashes_frozen": required_hashes_match,
        "manifest_hash_frozen": _sha256(manifest_path) == plan["manifest_sha256"],
        "identity_tier1_exact_case_overlap_zero": (
            overlap["exact_overlap_count"] == 0
        ),
        "engineering_interval_count": len(rows) == required_count,
        "engineering_m4_status_ok_100pct": statuses.count("ok") == required_count,
        "engineering_hardware_valid_100pct": all(
            row.get("hardware_valid") is True for row in m4_rows
        ),
        "engineering_finite_metrics_100pct": all(finite),
        "engineering_queue_conservation_100pct": all(
            row.get("queue_conservation_pass") is True for row in m4_rows
        ),
        "engineering_reward_reconciliation_100pct": all(
            row.get("fast_reward_reconciliation_error") == 0.0 for row in m4_rows
        ),
        "engineering_no_unexplained_exception": all(
            "exception" not in str(row.get("full_covariance_final_status", ""))
            for row in m4_rows
        ),
        "communication_factorized_gamma_all_pairs": (
            scheduled_pairs > 0 and gamma_satisfied == scheduled_pairs
        ),
        "communication_rate_target_100pct": all(rate_valid),
        "communication_no_near_zero_collapse": all(
            float(row["hbf_rate_bps"]) >= 1.0e6 for row in m4_rows
        ),
        "power_raw_covariance_valid_100pct": all(
            row.get("raw_covariance_power_valid") is True for row in m4_rows
        ),
        "power_factorized_valid_100pct": all(
            row.get("physical_power_budget_valid") is True for row in m4_rows
        ),
        "power_covariance_factor_consistent_100pct": all(
            row.get("covariance_factor_power_consistency_valid") is True
            for row in m4_rows
        ),
        "power_finite_100pct": all(
            row.get("power_accounting_finite") is True for row in m4_rows
        ),
        "sensing_m4_at_least_m3_each": all(
            _not_less(float(a), float(b)) for a, b in zip(m4_sensing, m3_sensing)
        ),
        "sensing_m4_at_most_fd_each": all(
            _not_greater(float(a), float(b)) for a, b in zip(m4_sensing, fd_sensing)
        ),
        "sensing_retention_coverage_at_least_90pct": sensing_gate[
            "sensing_gate_pass"
        ],
        "sensing_no_ratio_below_050": catastrophic_valid,
        "reward_mean_at_least_m3": _not_less(
            float(np.mean(m4_reward)), float(np.mean(m3_reward))
        ),
        "reward_median_at_least_m3": _not_less(
            float(np.median(m4_reward)), float(np.median(m3_reward))
        ),
        "reward_interval_fraction_at_least_m3_90pct": (
            float(np.mean(reward_ge)) >= 0.90
        ),
        "solver_all_stage1_statuses_successful": all(
            is_successful_stage1_status(row.get("full_covariance_stage1_status"))
            for row in m4_rows
        ),
        "solver_all_stage2_statuses_successful": all(
            row.get("full_covariance_stage2_status")
            in {"optimal", "optimal_inaccurate"}
            for row in m4_rows
        ),
        "solver_fallback_postchecks_pass": fallback_postchecks_pass,
    }
    scientific_engineering_pass = bool(all(hard_gates.values()))
    if not scientific_engineering_pass:
        final_verdict = "FAIL"
    elif fallback_rows:
        final_verdict = "PASS_WITH_EXPLICIT_FALLBACK_REVIEW"
    else:
        final_verdict = "PASS"

    power_report = _power_concentration_report(rows)
    solver_report = _solver_margin_report(m4_rows)
    low_report = _low_retention_report(rows, ratios)
    runtime_report = _runtime_report(summary, m4_rows)
    overservice = _rate_overservice_report(m4_rows)
    _write_json(output_dir / "tier2_power_concentration_report.json", power_report)
    _write_json(output_dir / "tier2_solver_margin_report.json", solver_report)
    _write_json(output_dir / "tier2_low_retention_report.json", low_report)
    _write_json(output_dir / "tier2_runtime_report.json", runtime_report)
    verdict = {
        "schema_version": "m4_frozen_a2_tier2_hard_gate_v1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "verdict": final_verdict,
        "case_count": len(records),
        "interval_count": len(rows),
        "tier2_manifest_sha256": plan["manifest_sha256"],
        "tier1_overlap": {
            "exact_case_overlap_count": overlap["exact_overlap_count"],
            "partial_case_overlap_count": overlap["partial_overlap_count"],
            "unique_tier2_case_count": overlap["unique_tier2_count"],
            "actual_interval_semantic_overlap": {
                key: value
                for key, value in actual_overlap.items()
                if key != "intervals"
            },
        },
        "hashes": hashes["observed"],
        "counts": {
            "m4_ok": statuses.count("ok"),
            "finite_metrics": int(sum(finite)),
            "scheduled_pairs": int(scheduled_pairs),
            "gamma_satisfied": int(gamma_satisfied),
            "rate_target_valid": int(sum(rate_valid)),
            "stage1_certificate_bypass": int(
                sum(bool(row.get("stage1_certificate_bypass")) for row in m4_rows)
            ),
            "stage1_certificate_exact_zero": int(
                sum(row.get("certificate_exact_zero") is True for row in m4_rows)
            ),
            "stage1_certificate_numerical_zero": int(
                sum(row.get("certificate_numerical_zero") is True for row in m4_rows)
            ),
            "stage1_status": dict(
                sorted(
                    Counter(
                        str(row.get("full_covariance_stage1_status"))
                        for row in m4_rows
                    ).items()
                )
            ),
            "stage1_selected_solver": dict(
                sorted(Counter(str(row.get("stage1_selected_solver")) for row in m4_rows).items())
            ),
            "stage1_fallback": len(stage1_fallback_rows),
            "stage2_status": dict(
                sorted(Counter(str(row.get("full_covariance_stage2_status")) for row in m4_rows).items())
            ),
            "stage2_selected_solver": dict(
                sorted(Counter(str(row.get("selected_stage2_solver")) for row in m4_rows).items())
            ),
            "stage2_fallback": len(stage2_fallback_rows),
        },
        "communication": {
            "minimum_factorized_gamma_margin": _minimum_field(
                m4_rows, "minimum_factorized_hbf_gamma_margin"
            ),
            "minimum_factorized_normalized_gamma_margin": _minimum_field(
                m4_rows, "minimum_factorized_hbf_normalized_gamma_margin"
            ),
            "minimum_rate_margin_bps": _minimum_field(
                m4_rows, "minimum_user_rate_margin_bps"
            ),
            "rate_overservice": overservice,
        },
        "power": {
            "minimum_raw_budget_margin_w": _minimum_field(
                m4_rows, "raw_covariance_power_budget_margin_w"
            ),
            "minimum_factorized_budget_margin_w": _minimum_field(
                m4_rows, "factorized_power_budget_margin_w"
            ),
            "maximum_relative_consistency_difference": _maximum_field(
                m4_rows, "covariance_factor_power_relative_difference"
            ),
        },
        "sensing": {
            **sensing_gate,
            "mean": float(np.mean(np.asarray(ratios, dtype=float))),
            "median": float(np.median(np.asarray(ratios, dtype=float))),
            "m3_mean": float(np.mean(m3_sensing)),
            "m4_mean": float(np.mean(m4_sensing)),
            "fd_mean": float(np.mean(fd_sensing)),
        },
        "reward": {
            "m3_mean": float(np.mean(m3_reward)),
            "m4_mean": float(np.mean(m4_reward)),
            "m3_median": float(np.median(m3_reward)),
            "m4_median": float(np.median(m4_reward)),
            "m4_at_least_m3_count": int(np.sum(reward_ge)),
            "m4_at_least_m3_fraction": float(np.mean(reward_ge)),
        },
        "fallback_intervals": [
            row["interval_identity"] for row in fallback_rows
        ],
        "hard_gates": hard_gates,
        "all_hard_gates_pass": scientific_engineering_pass,
        "calibration_skipped": True,
        "training_skipped": True,
    }
    _write_json(output_dir / "tier2_hard_gate_verdict.json", verdict)
    (output_dir / "FINAL_TIER2_REPORT.md").write_text(
        _final_markdown(verdict, power_report, solver_report, runtime_report),
        encoding="utf-8",
    )
    return verdict


def _power_concentration_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    interval_rows = []
    for aligned in rows:
        row = aligned["m4"]
        power = np.asarray(row.get("per_rb_power_w", []), dtype=float)
        total = float(np.sum(power))
        normalized = power / total if total > 0.0 else np.zeros_like(power)
        interval_rows.append(
            {
                "interval_identity": aligned["identity"],
                "maximum_per_rb_power_fraction": float(
                    np.max(normalized, initial=0.0)
                ),
                "effective_powered_rb_count": float(
                    1.0 / np.sum(normalized**2) if np.any(normalized) else 0.0
                ),
            }
        )
    neff = np.asarray([row["effective_powered_rb_count"] for row in interval_rows])
    concentration = np.asarray(
        [row["maximum_per_rb_power_fraction"] for row in interval_rows]
    )
    return {
        "schema_version": "tier2_power_concentration_v1",
        "effective_powered_rb_count": _distribution(neff),
        "maximum_per_rb_power_fraction": _distribution(concentration),
        "minimum_neff_interval_identity": interval_rows[int(np.argmin(neff))][
            "interval_identity"
        ],
        "maximum_concentration_interval_identity": interval_rows[
            int(np.argmax(concentration))
        ]["interval_identity"],
        "intervals": interval_rows,
    }


def _rate_overservice_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    records = []
    for row in rows:
        actual = _float(row.get("actual_selected_user_rate_bps"))
        target = _float(row.get("target_selected_user_rate_bps"))
        ratio = None if actual is None or target in {None, 0.0} else actual / target
        records.append(
            {"interval_identity": row["interval_identity"], "ratio": ratio}
        )
    valid = [record for record in records if record["ratio"] is not None]
    values = np.asarray([record["ratio"] for record in valid], dtype=float)
    maximum_index = int(np.argmax(values))
    return {
        **_distribution(values),
        "maximum_interval_identity": valid[maximum_index]["interval_identity"],
        "intervals": records,
    }


def _solver_margin_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {}
    for status in ("optimal", "optimal_inaccurate"):
        selected = [
            row for row in rows if row.get("full_covariance_stage2_status") == status
        ]
        groups[status] = {
            "count": len(selected),
            "critical_margins": _critical_margin_summary(selected),
        }
    return {
        "schema_version": "tier2_solver_margin_comparison_v1",
        "by_stage2_status": groups,
    }


def _low_retention_report(
    rows: list[dict[str, Any]], ratios: list[float | None]
) -> dict[str, Any]:
    output = []
    for aligned, ratio in zip(rows, ratios):
        if ratio is None or ratio >= 0.70:
            continue
        row = aligned["m4"]
        metrics = row.get("analog_subspace_metrics")
        classification = None
        if isinstance(metrics, dict) and metrics.get("aggregate"):
            classification = classify_analog_loss(
                metrics,
                fd_sensing=float(row["fd_upper_sensing_utility"]),
                m4_raw_sensing=float(row["raw_covariance_sensing_utility"]),
                m4_factorized_sensing=float(
                    row["factorized_hbf_sensing_utility"]
                ),
                total_power_w=float(row["raw_covariance_power_w"]),
            )
        aggregate = {} if not isinstance(metrics, dict) else metrics.get("aggregate", {})
        output.append(
            {
                "interval_identity": aligned["identity"],
                "placement": row.get("placement_mode"),
                "offset": row.get("trajectory_offset"),
                "selected_user": row.get("user_index"),
                "sensing_object_rb_structure": (
                    row.get("analog_subspace_metrics", {}).get("per_rb", [])
                    if isinstance(row.get("analog_subspace_metrics"), dict)
                    else []
                ),
                "m4_over_fd": ratio,
                "rho_sense": aggregate.get("rho_sense"),
                "eta_sense_cov": aggregate.get("eta_sense_cov"),
                "rho_lambda_sense": aggregate.get("rho_lambda_sense"),
                "digital_qos_efficiency": (
                    None if classification is None else classification["digital_qos_efficiency"]
                ),
                "factorization_efficiency": (
                    None if classification is None else classification["solver_factorization_efficiency"]
                ),
                "classification": _classification_label(classification, row),
                "classification_detail": classification,
            }
        )
    return {
        "schema_version": "tier2_low_retention_structure_v1",
        "threshold": 0.70,
        "count": len(output),
        "intervals": output,
    }


def _classification_label(
    classification: dict[str, Any] | None, row: dict[str, Any]
) -> str:
    if classification is None:
        return "mixed"
    causes = classification["triggered_causes"]
    analog = any("projection" in cause for cause in causes)
    communication = any("communication" in cause for cause in causes)
    factorization = any("factorization" in cause for cause in causes)
    solver = bool(
        row.get("full_covariance_stage2_status") == "optimal_inaccurate"
        and (_float(row.get("stage2_primal_residual")) is not None)
    )
    active = sum((analog, communication, factorization, solver))
    if active != 1:
        return "mixed"
    if analog:
        return "analog projection limited"
    if communication:
        return "communication/QoS limited"
    if solver:
        return "solver limited"
    return "factorization limited"


def _runtime_report(summary: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    interval = _finite_array(rows, "interval_runtime_seconds")
    analog = _finite_array(rows, "analog_design_time_seconds")
    stage1 = _finite_array(rows, "primary_stage1_solve_time")
    stage2 = _finite_array(rows, "stage2_solve_time")
    stage2_median = float(np.median(stage2)) if stage2.size else math.inf
    return {
        "schema_version": "tier2_runtime_v1",
        "total_runtime_seconds": float(summary["runtime_seconds"]),
        "interval": _distribution(interval),
        "analog_design": _distribution(analog),
        "stage1": _distribution(stage1),
        "stage2": _distribution(stage2),
        "suitability_estimate": {
            "every_fast_slot": False,
            "slow_timescale_update": bool(stage2_median <= 60.0),
            "event_triggered_update": bool(stage2_median <= 60.0),
            "offline_calibration_only": bool(stage2_median > 60.0),
            "basis": "measured Tier-2 Stage-2 median solve time; runtime is not a scientific gate",
        },
    }


def _distribution(values: np.ndarray) -> dict[str, Any]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p90": None,
            "minimum": None,
            "maximum": None,
        }
    return {
        "count": int(finite.size),
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "p10": float(np.quantile(finite, 0.10, method="linear")),
        "p90": float(np.quantile(finite, 0.90, method="linear")),
        "minimum": float(np.min(finite)),
        "maximum": float(np.max(finite)),
    }


def _finite_array(rows: list[dict[str, Any]], field: str) -> np.ndarray:
    return np.asarray(
        [value for row in rows if (value := _float(row.get(field))) is not None],
        dtype=float,
    )


def _finite_interval(row: dict[str, Any]) -> bool:
    fields = (
        "hbf_rate_bps",
        "factorized_hbf_sensing_utility",
        "total_power_w",
        "fast_reward",
        "factorized_hbf_gamma_fraction",
    )
    return bool(all(_float(row.get(field)) is not None for field in fields))


def _sensing_ratio(row: dict[str, Any]) -> float | None:
    sensing = _float(row.get("factorized_hbf_sensing_utility"))
    upper = _float(row.get("fd_upper_sensing_utility"))
    if row.get("hbf_status") != "ok" or sensing is None or upper in {None, 0.0}:
        return None
    return float(sensing / upper)


def _minimum_field(rows: list[dict[str, Any]], field: str) -> float | None:
    values = _finite_array(rows, field)
    return None if not values.size else float(np.min(values))


def _maximum_field(rows: list[dict[str, Any]], field: str) -> float | None:
    values = _finite_array(rows, field)
    return None if not values.size else float(np.max(values))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _final_markdown(
    verdict: dict[str, Any],
    power: dict[str, Any],
    solver: dict[str, Any],
    runtime: dict[str, Any],
) -> str:
    sensing = verdict["sensing"]
    reward = verdict["reward"]
    return "\n".join(
        [
            "# Frozen A2 M4 Tier-2 final report",
            "",
            f"Verdict: **{verdict['verdict']}**",
            f"Cases / intervals: `{verdict['case_count']} / {verdict['interval_count']}`",
            f"Manifest SHA256: `{verdict['tier2_manifest_sha256']}`",
            f"Runtime: `{runtime['total_runtime_seconds']:.6f} s`",
            "",
            "## Sensing retention",
            "",
            f"- mean: `{sensing['mean']:.10f}`",
            f"- median: `{sensing['median']:.10f}`",
            f"- p10_linear: `{sensing['p10_linear']:.10f}`",
            f"- p10_lower: `{sensing['p10_lower']:.10f}`",
            f"- p10_nearest: `{sensing['p10_nearest']:.10f}`",
            f"- minimum: `{sensing['valid_only_minimum']:.10f}`",
            f"- coverage >= 0.70: `{sensing['retention_coverage_070']:.10f}`",
            f"- identities below 0.70: `{sensing['identities_below_070']}`",
            "",
            "## Reward",
            "",
            f"- M3 / M4 mean: `{reward['m3_mean']:.10f} / {reward['m4_mean']:.10f}`",
            f"- M3 / M4 median: `{reward['m3_median']:.10f} / {reward['m4_median']:.10f}`",
            f"- M4 >= M3 fraction: `{reward['m4_at_least_m3_fraction']:.10f}`",
            "",
            "## Runtime suitability",
            "",
            f"`{runtime['suitability_estimate']}`",
            "",
            "Calibration was skipped. Training was skipped.",
            "",
        ]
    )


if __name__ == "__main__":
    main()
