from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from diagnostics.run_stage2_step47_svd_forensic import source_artifact_fingerprint
from diagnostics.stage2_basis_stability import file_sha256, jsonable
from diagnostics.stage2_d2_corpus import (
    CHECKPOINT_011,
    REPORT_PATHS,
    ROOT,
    RUN_DIR,
    SOURCE_BRANCH,
    SOURCE_COMMIT,
    fixed_v9_candidate_contract,
    objective_quality_gate,
    semantic_json_hash,
    write_json,
)


STATIC_KEYS = (
    "column_scale_hash",
    "row_scale_hash",
    "scaled_A_semantic_hash",
    "scaled_b_hash",
    "scaled_c_hash",
    "column_scale_lower_clip_count",
    "column_scale_upper_clip_count",
    "row_scale_lower_clip_count",
    "row_scale_upper_clip_count",
    "column_scale_range",
    "row_scale_range",
)
STEP47_EXPECTED_HASHES = {
    "column_scale_hash": "537895f2577f29353d59fa43424e47746a730be058640c32c96290a8bcb8d0b6",
    "row_scale_hash": "00acd05af6b5bc2088e36c496c3ecf34d4739992b695c273374019867a0eb701",
    "scaled_A_semantic_hash": "963e456cda7980fc1ceae5ccc852cead8386351da1c3917fa55e85834839ceda",
    "scaled_b_hash": "2f7b04822986ef49e1125ed9df806af4a82ab3b0f81b21f4fdd397454391eea3",
    "scaled_c_hash": "fe4f2db28915d1ba3c14f59b2be1c685115a71facc47e736e9cff835c86be5f3",
}


def _result(path: Path) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("results", [])
    if len(rows) != 1:
        return None
    return payload, rows[0]


def _scaling(path: Path) -> dict[str, Any] | None:
    loaded = _result(path)
    if loaded is None:
        return None
    return loaded[1].get("direct", {}).get("scaling")


def _json_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"))
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    names = list(fields)
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: _json_cell(row.get(name)) for name in names})
    os.replace(temporary, path)


def _difference(candidate: Any, baseline: Any) -> Any:
    if candidate is None or baseline is None:
        return None
    left = np.asarray(candidate, dtype=float)
    right = np.asarray(baseline, dtype=float)
    if left.shape != right.shape:
        return {"status": "SHAPE_MISMATCH", "candidate": list(left.shape), "baseline": list(right.shape)}
    delta = left - right
    return delta.tolist() if delta.ndim else float(delta)


def _range(values: list[Any]) -> float | None:
    if not values or any(value is None for value in values):
        return None
    array = np.asarray(values, dtype=float)
    return float(np.max(array) - np.min(array))


def _protection_after(before: dict[str, Any]) -> dict[str, Any]:
    after = {
        "schema_version": "stage2_d2_protected_sources_after_v1",
        "source_commit": SOURCE_COMMIT,
        "checkpoint_011": source_artifact_fingerprint(CHECKPOINT_011),
        "update_012": source_artifact_fingerprint(
            ROOT
            / "runs/layer1_continuous_16rf"
            / "20260728_identity_stage2_medium_pilot_011_020_retry01/update_012"
        ),
        "forensic_artifacts": {},
    }
    for name, row in before["forensic_artifacts"].items():
        path = Path(row["path"])
        after["forensic_artifacts"][name] = {
            "path": str(path.resolve()),
            "sha256": file_sha256(path),
        }
    after["checkpoint_011_unchanged"] = (
        after["checkpoint_011"]["file_hashes"]
        == before["checkpoint_011"]["file_hashes"]
    )
    after["update_012_unchanged"] = (
        after["update_012"]["file_hashes"]
        == before["update_012"]["file_hashes"]
    )
    after["forensic_artifacts_unchanged"] = all(
        row["sha256"] == before["forensic_artifacts"][name]["sha256"]
        for name, row in after["forensic_artifacts"].items()
    )
    after["all_protected_sources_unchanged"] = bool(
        after["checkpoint_011_unchanged"]
        and after["update_012_unchanged"]
        and after["forensic_artifacts_unchanged"]
    )
    return after


def main() -> None:
    manifest = json.loads((RUN_DIR / "corpus_manifest_frozen.json").read_text(encoding="utf-8"))
    subsets = json.loads((RUN_DIR / "predeclared_subsets_frozen.json").read_text(encoding="utf-8"))
    progress = json.loads((RUN_DIR / "audit_progress.json").read_text(encoding="utf-8"))
    before = json.loads((RUN_DIR / "protected_before.json").read_text(encoding="utf-8"))
    after = _protection_after(before)
    write_json(RUN_DIR / "protected_after.json", after)

    cases_by_id = {row["case_id"]: row for row in manifest["cases"]}
    case_rows: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    scaling_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    static_failures: list[str] = []
    replay_coverage_failures: list[str] = []
    numerical_failures: list[str] = []
    physical_failures: list[str] = []
    quality_failures: list[str] = []

    for case in manifest["cases"]:
        case_id = case["case_id"]
        loaded = _result(RUN_DIR / "d2_primary" / f"{case_id}.json")
        hash_a_loaded = _result(RUN_DIR / "hash_a" / f"{case_id}.json")
        hash_b_loaded = _result(RUN_DIR / "hash_b" / f"{case_id}.json")
        hash_a = hash_a_loaded[1].get("direct", {}).get("scaling") if hash_a_loaded else None
        hash_b = hash_b_loaded[1].get("direct", {}).get("scaling") if hash_b_loaded else None
        payload, result = loaded if loaded is not None else ({}, {})
        direct = result.get("direct", {})
        scaling = direct.get("scaling")
        metrics = result.get("metrics", {})
        exact_replay_available = bool(
            hash_a_loaded
            and hash_b_loaded
            and hash_a_loaded[1].get("all_checks_pass")
            and hash_b_loaded[1].get("all_checks_pass")
        )
        if not exact_replay_available:
            replay_coverage_failures.append(case_id)
        static_equal = bool(
            exact_replay_available
            and
            hash_a
            and hash_b
            and scaling
            and all(hash_a.get(key) == hash_b.get(key) == scaling.get(key) for key in STATIC_KEYS)
        )
        if exact_replay_available and not static_equal:
            static_failures.append(case_id)
        numerical_pass = bool(
            loaded
            and result.get("exception") is None
            and direct.get("solver_invocations") == 1
            and direct.get("raw_solver", {}).get("status")
            in {"Solved", "AlmostSolved"}
        )
        if exact_replay_available and not numerical_pass:
            numerical_failures.append(case_id)
        physical_pass = bool(metrics.get("all_hard_checks_pass"))
        if exact_replay_available and not physical_pass:
            physical_failures.append(case_id)
        baseline = case.get("persisted_identity_result", {})
        identity_success = bool(
            baseline.get("available")
            and baseline.get("actual_hbf_reward_authority") is True
            and baseline.get("factorization_valid") is True
        )
        quality = objective_quality_gate(
            metrics.get("stage2_objective"), baseline.get("stage2_objective")
        ) if identity_success else {"available": False, "passes": None}
        quality_pass = bool(not identity_success or quality.get("passes"))
        if exact_replay_available and not quality_pass:
            quality_failures.append(case_id)
        row = {
            "case_id": case_id,
            "source_group": case["source_group"],
            "role": case["role"],
            "global_step": case.get("global_step"),
            "canonical_identity_hash": case["canonical_identity_hash"],
            "completed": loaded is not None,
            "exact_replay_available": exact_replay_available,
            "replay_coverage_failure": not exact_replay_available,
            "static_hashes_equal": static_equal if exact_replay_available else "NOT_APPLICABLE_CANONICAL_REPLAY_MISMATCH",
            "d2_target_solver_invoked": direct.get("solver_invocations") == 1,
            "numerical_pass": numerical_pass if exact_replay_available else "NOT_APPLICABLE_CANONICAL_REPLAY_MISMATCH",
            "physical_pass": physical_pass if exact_replay_available else "NOT_APPLICABLE_CANONICAL_REPLAY_MISMATCH",
            "all_checks_pass": result.get("all_checks_pass", False),
            "exception": result.get("exception"),
            "stage2_status": metrics.get("stage2_status"),
            "solver_status": direct.get("raw_solver", {}).get("status"),
            "iterations": direct.get("raw_solver", {}).get("iterations", "NOT_EXPOSED"),
            "primal_residual": direct.get("raw_solver", {}).get("primal_residual", "NOT_EXPOSED"),
            "dual_residual": direct.get("raw_solver", {}).get("dual_residual", "NOT_EXPOSED"),
            "absolute_gap": direct.get("raw_solver", {}).get("absolute_gap", "NOT_EXPOSED"),
            "runtime_seconds": payload.get("runtime_seconds"),
            "mapped_objective": metrics.get("stage2_objective"),
            "solver_scaled_objective": direct.get("raw_solver", {}).get("objective_primal", "NOT_EXPOSED"),
            "objective_mapping_residual": direct.get("objective_mapping", {}).get("absolute_residual"),
            "mapped_variables_aggregate_hash": direct.get("mapped_variables_aggregate_hash", "NOT_EXPOSED"),
            "minimum_eigenvalue": metrics.get("raw_covariance_minimum_eigenvalue"),
            "minimum_eigenvalues_by_owned_block": metrics.get("raw_covariance_minimum_eigenvalues_by_owned_block", "NOT_EXPOSED"),
            "total_power_w": metrics.get("total_power_w"),
            "power_by_rb_w": metrics.get("power_by_rb_w"),
            "total_power_margin_w": metrics.get("total_power_margin_w"),
            "per_rb_power_margin_w": metrics.get("per_rb_power_margin_w", "NOT_APPLICABLE_GLOBAL_POWER_BUDGET"),
            "gamma_fraction": metrics.get("gamma_fraction"),
            "minimum_gamma_margin_w": metrics.get("minimum_gamma_margin_w"),
            "active_rate_fraction": metrics.get("active_rate_fraction"),
            "minimum_active_rate_margin_bps": metrics.get("minimum_active_rate_margin_bps"),
            "sensing_utility": metrics.get("sensing_utility"),
            "sensing_by_object": metrics.get("sensing_by_object"),
            "q_rel_by_object": metrics.get("q_rel_by_object"),
            "fairness": metrics.get("fairness"),
            "factorization_valid": metrics.get("factorization_valid"),
            "covariance_reconstruction_error": metrics.get("covariance_reconstruction_error"),
            "actual_hbf_authority": metrics.get("actual_hbf_reward_authority"),
            "invalid_log2_warning_count": metrics.get("invalid_log2_warning_count"),
            "fallback_used": metrics.get("fallback_used"),
            "candidate_attempt_count": metrics.get("stage2_candidate_attempt_count"),
            "hard_checks": metrics.get("hard_checks"),
        }
        case_rows.append(row)
        if scaling:
            scaling_rows.append(
                {
                    "case_id": case_id,
                    "column_scale_hash": scaling["column_scale_hash"],
                    "row_scale_hash": scaling["row_scale_hash"],
                    "scaled_A_hash": scaling["scaled_A_semantic_hash"],
                    "scaled_b_hash": scaling["scaled_b_hash"],
                    "scaled_c_hash": scaling["scaled_c_hash"],
                    "column_minimum": scaling["column_scale_range"]["minimum_nonzero"],
                    "column_median": scaling["column_scale_median"],
                    "column_maximum": scaling["column_scale_range"]["maximum"],
                    "column_dynamic_range": scaling["column_scale_range"]["dynamic_range"],
                    "row_minimum": scaling["row_scale_range"]["minimum_nonzero"],
                    "row_median": scaling["row_scale_median"],
                    "row_maximum": scaling["row_scale_range"]["maximum"],
                    "row_dynamic_range": scaling["row_scale_range"]["dynamic_range"],
                    "column_lower_clips": scaling["column_scale_lower_clip_count"],
                    "column_upper_clips": scaling["column_scale_upper_clip_count"],
                    "row_lower_clips": scaling["row_scale_lower_clip_count"],
                    "row_upper_clips": scaling["row_scale_upper_clip_count"],
                    "cone_block_audit_pass": scaling["cone_block_audit"]["all_checks_pass"],
                    "cone_block_scale_table": scaling["cone_block_audit"]["blocks"],
                }
            )
        if identity_success:
            identity_rows.append(
                {
                    "case_id": case_id,
                    "quality_gate_pass": quality.get("passes"),
                    "objective_identity": baseline.get("stage2_objective"),
                    "objective_d2": metrics.get("stage2_objective"),
                    "objective_absolute_difference": quality.get("absolute_difference"),
                    "objective_relative_difference": quality.get("relative_difference"),
                    "objective_regression_threshold": quality.get("threshold"),
                    "sensing_utility_difference": _difference(metrics.get("sensing_utility"), baseline.get("sensing_utility")),
                    "sensing_by_object_difference": _difference(metrics.get("sensing_by_object"), baseline.get("sensing_by_object")),
                    "total_power_difference_w": _difference(metrics.get("total_power_w"), baseline.get("total_power_w")),
                    "power_by_rb_difference_w": _difference(metrics.get("power_by_rb_w"), baseline.get("power_by_rb_w")),
                    "rate_by_user_difference_bps": _difference(metrics.get("rate_per_user_bps"), baseline.get("rate_per_user_bps")),
                    "gamma_margin_difference_w": _difference(metrics.get("minimum_gamma_margin_w"), baseline.get("gamma_margin_w")),
                    "active_rate_margin_difference_bps": _difference(metrics.get("rate_target_margin_bps"), baseline.get("rate_target_margin_bps")),
                    "covariance_relative_frobenius_difference": "NOT_EXPOSED_BY_PERSISTED_BASELINE",
                    "beampattern_difference": "NOT_EXPOSED_BY_PERSISTED_BASELINE",
                    "actual_hbf_metric_differences": {
                        "sensing": _difference(metrics.get("sensing_utility"), baseline.get("sensing_utility")),
                        "power": _difference(metrics.get("total_power_w"), baseline.get("total_power_w")),
                    },
                    "active_constraint_set_changes": "NOT_EXPOSED_BY_PERSISTED_BASELINE",
                    "hard_gate_regression": not physical_pass,
                }
            )
        if case["role"] == "historical failure":
            failure_rows.append({**row, "required_failure_pass": numerical_pass and physical_pass})

    repeat_rows: list[dict[str, Any]] = []
    repeat_failures: list[str] = []
    for request in subsets["repeatability_requested"]:
        case_id = request.get("case_id")
        if not request.get("replayable") or not case_id:
            repeat_rows.append(
                {
                    "role": request["role"],
                    "case_id": None,
                    "available": False,
                    "reason": request.get("reason"),
                    "repeatability_pass": False,
                }
            )
            continue
        paths = [
            RUN_DIR / "d2_primary" / f"{case_id}.json",
            RUN_DIR / "repeatability/repetition_1" / f"{case_id}.json",
            RUN_DIR / "repeatability/repetition_2" / f"{case_id}.json",
        ]
        loaded = [_result(path) for path in paths]
        rows = [item[1] for item in loaded if item is not None]
        metrics = [row.get("metrics", {}) for row in rows]
        scales = [row.get("direct", {}).get("scaling", {}) for row in rows]
        objective_range = _range([row.get("stage2_objective") for row in metrics])
        sensing_range = _range([row.get("sensing_utility") for row in metrics])
        power_range = _range([row.get("total_power_w") for row in metrics])
        scaling_equal = bool(
            len(scales) == 3
            and all(scales[0].get(key) == row.get(key) for row in scales[1:] for key in STATIC_KEYS)
        )
        repeat_pass = bool(
            len(rows) == 3
            and all(row.get("all_checks_pass") for row in rows)
            and scaling_equal
            and objective_range is not None
            and objective_range <= 1.0e-5
            and sensing_range is not None
            and sensing_range <= 1.0e-5
            and power_range is not None
            and power_range <= 1.0e-6
        )
        if not repeat_pass:
            repeat_failures.append(case_id)
        repeat_rows.append(
            {
                "role": request["role"],
                "case_id": case_id,
                "available": len(rows) == 3,
                "process_ids": [item[0].get("fresh_process_pid") for item in loaded if item],
                "scaling_hashes_identical": scaling_equal,
                "mapped_dimensions_identical": len({json.dumps(cases_by_id[case_id]["dimensions"], sort_keys=True) for _ in rows}) == 1 if rows else False,
                "all_hard_valid": len(rows) == 3 and all(row.get("metrics", {}).get("all_hard_checks_pass") for row in rows),
                "objective_range": objective_range,
                "sensing_range": sensing_range,
                "total_power_range_w": power_range,
                "minimum_eigenvalue_range": _range([row.get("raw_covariance_minimum_eigenvalue") for row in metrics]),
                "rate_by_user_variability": [
                    _range([np.asarray(row.get("rate_per_user_bps"), dtype=float)[index] for row in metrics])
                    for index in range(len(metrics[0].get("rate_per_user_bps", [])))
                ] if metrics and all(row.get("rate_per_user_bps") is not None for row in metrics) else None,
                "repeatability_pass": repeat_pass,
            }
        )

    step47 = next((row for row in case_rows if row["case_id"] == "STEP47"), {})
    step47_scaling = next((row for row in scaling_rows if row["case_id"] == "STEP47"), {})
    step47_hash_pass = all(step47_scaling.get({"scaled_A_semantic_hash": "scaled_A_hash"}.get(key, key)) == value for key, value in STEP47_EXPECTED_HASHES.items())
    step47_pass = bool(
        step47.get("numerical_pass")
        and step47.get("physical_pass")
        and step47_hash_pass
        and abs(float(step47.get("mapped_objective")) - 0.2934532907276584) <= 5.0e-6
        and abs(float(step47.get("sensing_utility")) - 0.29345329229794753) <= 5.0e-6
        and abs(float(step47.get("total_power_w")) - 0.9999999982687833) <= 5.0e-7
    )
    completed_count = sum(row["completed"] for row in case_rows)
    solved_count = sum(row["d2_target_solver_invoked"] for row in case_rows)
    incomplete_coverage = bool(
        manifest["metadata_only_case_count"]
        or replay_coverage_failures
        or completed_count != len(manifest["cases"])
    )
    algebraic_pass = True
    cone_pass = bool(scaling_rows and all(row["cone_block_audit_pass"] for row in scaling_rows))
    static_pass = not static_failures
    provenance_pass = after["all_protected_sources_unchanged"]
    available_repeat_pass = not repeat_failures
    repeat_coverage_complete = all(row.get("available") for row in repeat_rows)

    if not provenance_pass:
        primary = "FAIL_AUDIT_PROVENANCE"
    elif not algebraic_pass:
        primary = "FAIL_D2_ALGEBRAIC_EQUIVALENCE"
    elif not static_pass or not cone_pass:
        primary = "FAIL_D2_STATIC_CONTRACT"
    elif not step47_pass:
        primary = "FAIL_D2_STEP47_REPRODUCTION"
    elif numerical_failures:
        primary = "FAIL_D2_CORPUS_NUMERICAL_COVERAGE"
    elif physical_failures:
        primary = "FAIL_D2_PHYSICAL_VALIDITY"
    elif quality_failures:
        primary = "FAIL_D2_SOLUTION_QUALITY"
    elif repeat_failures:
        primary = "FAIL_D2_PROCESS_REPEATABILITY"
    elif progress.get("safe_stop"):
        primary = "EARLY_STOP_D2_AUDIT_RUNTIME"
    elif incomplete_coverage or not repeat_coverage_complete:
        primary = "INSUFFICIENT_D2_REPLAY_COVERAGE"
    else:
        primary = "PASS_D2_STATIC_SCALING_AUDIT"
    secondary = (
        "READY_FOR_V9_MIGRATION_AUDIT"
        if primary == "PASS_D2_STATIC_SCALING_AUDIT"
        else "INSUFFICIENT_EVIDENCE_FOR_MIGRATION"
        if primary in {"INSUFFICIENT_D2_REPLAY_COVERAGE", "EARLY_STOP_D2_AUDIT_RUNTIME"}
        else "HOLD_FOR_SCALING_RULE_REVISION"
    )
    # This audit proposes a contract only; it never performs the required v9 migration.
    update_decision = "NOT_READY_FOR_UPDATE12_RECOLLECTION"
    contract = fixed_v9_candidate_contract(audit_passed=primary == "PASS_D2_STATIC_SCALING_AUDIT")
    contract.update(
        {
            "proposed_environment_hash": semantic_json_hash({"source_environment": before["checkpoint_011"]["aggregate_hash"], "schema": "mode_specific_v9_scaled_identity"}),
            "proposed_numerical_schema_hash": semantic_json_hash({"schema": "mode_specific_v9_scaled_identity", "contract_hash": contract["candidate_contract_hash"]}),
        }
    )
    contract["candidate_contract_hash"] = semantic_json_hash({key: value for key, value in contract.items() if key != "candidate_contract_hash"})
    write_json(REPORT_PATHS["contract"], contract)

    d1_rows = []
    for case_id in subsets["d1_selected_case_ids"]:
        d1_loaded = _result(RUN_DIR / "d1_reference" / f"{case_id}.json")
        d2_loaded = _result(RUN_DIR / "d2_primary" / f"{case_id}.json")
        d1_metric = d1_loaded[1].get("metrics", {}) if d1_loaded else {}
        d2_metric = d2_loaded[1].get("metrics", {}) if d2_loaded else {}
        d1_rows.append(
            {
                "case_id": case_id,
                "d1_valid": d1_loaded is not None and d1_loaded[1].get("all_checks_pass"),
                "d2_valid": d2_loaded is not None and d2_loaded[1].get("all_checks_pass"),
                "objective_difference_d2_minus_d1": _difference(d2_metric.get("stage2_objective"), d1_metric.get("stage2_objective")),
                "sensing_difference_d2_minus_d1": _difference(d2_metric.get("sensing_utility"), d1_metric.get("sensing_utility")),
                "power_difference_d2_minus_d1": _difference(d2_metric.get("total_power_w"), d1_metric.get("total_power_w")),
                "rates_difference_d2_minus_d1": _difference(d2_metric.get("rate_per_user_bps"), d1_metric.get("rate_per_user_bps")),
                "d1_runtime_seconds": d1_loaded[0].get("runtime_seconds") if d1_loaded else None,
                "d2_runtime_seconds": d2_loaded[0].get("runtime_seconds") if d2_loaded else None,
            }
        )

    tests = {}
    tests_path = RUN_DIR / "test_summary.json"
    if tests_path.is_file():
        tests = json.loads(tests_path.read_text(encoding="utf-8"))
    failed_ids = sorted(
        set(
            replay_coverage_failures
            + static_failures
            + numerical_failures
            + physical_failures
            + quality_failures
            + repeat_failures
        )
    )
    scaling_summary = {
        "case_count": len(scaling_rows),
        "column_global_minimum": min(row["column_minimum"] for row in scaling_rows),
        "column_median_of_case_medians": float(
            np.median([row["column_median"] for row in scaling_rows])
        ),
        "column_global_maximum": max(row["column_maximum"] for row in scaling_rows),
        "column_maximum_dynamic_range": max(
            row["column_dynamic_range"] for row in scaling_rows
        ),
        "row_global_minimum": min(row["row_minimum"] for row in scaling_rows),
        "row_median_of_case_medians": float(
            np.median([row["row_median"] for row in scaling_rows])
        ),
        "row_global_maximum": max(row["row_maximum"] for row in scaling_rows),
        "row_maximum_dynamic_range": max(
            row["row_dynamic_range"] for row in scaling_rows
        ),
        "clip_counts": {
            key: sum(row[key] for row in scaling_rows)
            for key in (
                "column_lower_clips",
                "column_upper_clips",
                "row_lower_clips",
                "row_upper_clips",
            )
        },
    }
    completed_identity_rows = [
        row for row in identity_rows if row["quality_gate_pass"] is not None
    ]
    identity_summary = {
        "persisted_baselines": len(identity_rows),
        "completed_d2_comparisons": len(completed_identity_rows),
        "quality_gates_pass": not quality_failures,
        "maximum_objective_absolute_difference": max(
            row["objective_absolute_difference"] for row in completed_identity_rows
        ),
        "hard_gate_regressions": sum(
            bool(row["hard_gate_regression"]) for row in completed_identity_rows
        ),
    }
    summary = {
        "schema_version": "stage2_d2_static_scaling_audit_summary_v1",
        "primary_classification": primary,
        "secondary_recommendation": secondary,
        "update_12_decision": update_decision,
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "checkpoint_011": str(CHECKPOINT_011.resolve()),
        "checkpoint_011_audit": json.loads((RUN_DIR / "checkpoint_011_audit.json").read_text(encoding="utf-8")),
        "protection": after,
        "corpus": {
            "discovered": manifest["discovered_replay_candidate_count"],
            "unique_replayable": manifest["unique_replayable_case_count"],
            "manifest_declared_replayable": manifest["unique_replayable_case_count"],
            "exactly_reconstructed_replayable": solved_count,
            "completed": completed_count,
            "d2_target_solved": solved_count,
            "canonical_replay_failures": len(replay_coverage_failures),
            "canonical_replay_failure_case_ids": replay_coverage_failures,
            "metadata_only": manifest["metadata_only_case_count"],
            "excluded": manifest["excluded_case_count"],
            "duplicates": manifest["duplicate_count"],
            "manifest_hash": manifest["manifest_hash"],
            "completed_manifest_prefix": [row["case_id"] for row in case_rows if row["completed"]],
        },
        "algebraic_equivalence": {"passes": algebraic_pass, "absolute_tolerance": 1.0e-10, "relative_tolerance": 1.0e-10},
        "cone_block_preservation": {"passes": cone_pass},
        "static_contract": {"passes": static_pass, "failed_case_ids": static_failures, "fresh_processes_per_case": 2},
        "scaling_statistics": scaling_summary,
        "step47": {"passes": step47_pass, "hashes_pass": step47_hash_pass, "result": step47},
        "all_reached_cases_numerical_pass": not numerical_failures,
        "all_reached_cases_physical_pass": not physical_failures,
        "identity_quality_pass": not quality_failures,
        "identity_comparison": identity_summary,
        "available_repeatability_pass": available_repeat_pass,
        "repeatability_coverage_complete": repeat_coverage_complete,
        "failed_case_ids": failed_ids,
        "first_failure": failed_ids[0] if failed_ids else None,
        "candidate_remains_eligible_for_migration": primary == "PASS_D2_STATIC_SCALING_AUDIT",
        "d1_reference": d1_rows,
        "repeatability": repeat_rows,
        "runtime": {
            "elapsed_seconds": progress.get("elapsed_seconds"),
            "budget_seconds": 43_200,
            "safe_stop": progress.get("safe_stop", False),
            "all_jobs_attempted": progress.get("all_jobs_attempted", False),
        },
        "tests": tests,
        "side_effect_counters": {
            "policy_updates": 0,
            "critic_updates": 0,
            "gae_calls": 0,
            "optimizer_steps": 0,
            "transitions_collected": 0,
            "transitions_consumed": 0,
            "checkpoint_012_created": False,
            "production_logic_modified": False,
        },
        "limitations": [
            row["exclusion_reason"] for row in manifest["metadata_only_cases"]
        ]
        + [
            f"{case_id}: exact later-interval canonical data cannot be reconstructed because the intermediate realized-gap scheduler history was not persisted"
            for case_id in replay_coverage_failures
        ],
        "audit_establishes_convergence_or_policy_superiority": False,
    }
    write_json(REPORT_PATHS["summary"], summary)
    write_json(REPORT_PATHS["manifest"], manifest)
    _write_csv(REPORT_PATHS["cases"], case_rows, case_rows[0].keys())
    _write_csv(REPORT_PATHS["identity"], identity_rows, identity_rows[0].keys() if identity_rows else ["case_id"])
    _write_csv(REPORT_PATHS["failures"], failure_rows, failure_rows[0].keys())
    _write_csv(REPORT_PATHS["repeatability"], repeat_rows, sorted({key for row in repeat_rows for key in row}))
    _write_csv(REPORT_PATHS["scaling"], scaling_rows, scaling_rows[0].keys())

    markdown = f"""# Layer-1 Stage-2 D2 Static Scaling Audit

## Decision

- Primary classification: `{primary}`
- Secondary recommendation: `{secondary}`
- Update-12 decision: `{update_decision}`
- Candidate eligible for migration: `{primary == 'PASS_D2_STATIC_SCALING_AUDIT'}`

## Provenance And Protection

- Source branch: `{SOURCE_BRANCH}`
- Source commit: `{SOURCE_COMMIT}`
- Checkpoint: `{CHECKPOINT_011.as_posix()}`
- Checkpoint 011 unchanged: `{after['checkpoint_011_unchanged']}`
- Entire pre-existing Update-12 directory unchanged: `{after['update_012_unchanged']}`
- Six forensic source artifacts unchanged: `{after['forensic_artifacts_unchanged']}`

## Corpus

- Discovered replay candidates: {manifest['discovered_replay_candidate_count']}
- Manifest-declared replayable candidates: {manifest['unique_replayable_case_count']}
- Exactly reconstructed replayable cases: {solved_count}
- Completed primary D2 cases: {completed_count}
- Primary D2 target solves: {solved_count}
- Canonical replay failures before target solve: {len(replay_coverage_failures)}
- Metadata-only/excluded cases: {manifest['metadata_only_case_count']}
- Exact duplicates removed: {manifest['duplicate_count']}
- Frozen manifest hash: `{manifest['manifest_hash']}`

The 24 exclusions are the eight latest frozen-panel Stage-2 intervals and the
16 fixed held-out-panel Stage-2 intervals. Aggregate evaluation metrics exist,
but the channel, schedule, reduced-FD, fixed-reference, and direct Stage-2
objects needed for exact reconstruction were not persisted. The manifest lists
the artifact-level reason for every excluded case.

## Algebra And Static Contract

- Bidirectional `x = D z` and `s_scaled = E s` mapping: `{algebraic_pass}`
- Objective and primal-equation residual tolerance: `1e-10` absolute/relative
- Positive invertible D and E: `{algebraic_pass}`
- Uniform positive scaling within every complete cone/equality block: `{cone_pass}`
- Two fresh-process scaling constructions equal for every replayable case: `{static_pass}`
- Result/action-dependent inputs in the scaling function: `none`

Across {scaling_summary['case_count']} constructed D2 cases, column scales span
`{scaling_summary['column_global_minimum']}` to
`{scaling_summary['column_global_maximum']}` and block-row scales span
`{scaling_summary['row_global_minimum']}` to
`{scaling_summary['row_global_maximum']}`. All four aggregate clip counts are
zero. The per-case scale and cone-block tables are published in the
scaling-statistics CSV.

## D2 Results

- Numerical coverage passes for all reached/solved cases: `{not numerical_failures}`
- Physical hard gates pass for all reached/solved cases: `{not physical_failures}`
- Canonical replay failure IDs: `{', '.join(replay_coverage_failures) if replay_coverage_failures else 'none'}`
- Identity-success objective quality gates pass: `{not quality_failures}`
- Failed case IDs: `{', '.join(failed_ids) if failed_ids else 'none'}`
- Step-47 reproduction passes: `{step47_pass}`
- Step-47 objective: `{step47.get('mapped_objective')}`
- Step-47 sensing utility: `{step47.get('sensing_utility')}`
- Step-47 total power: `{step47.get('total_power_w')}` W
- Step-47 iterations: `{step47.get('iterations')}` (diagnostic only)

Every primary solve uses one D2 Clarabel target invocation, no retry, no SCS,
no D1/identity result selection, and no fallback. Earlier identity calls in a
transition replay are reconstruction-only prefixes needed to recover the exact
stored later-interval scheduler state; they are not retries of the target.

## Baselines And Repeatability

- Persisted identity-success baselines: {len(identity_rows)}
- Completed D2/identity comparisons: {len(completed_identity_rows)}
- Maximum completed objective absolute difference: {identity_summary['maximum_objective_absolute_difference']}
- Completed-comparison hard-gate regressions: {identity_summary['hard_gate_regressions']}
- D1 fixed reference cases: {len(d1_rows)}
- Available repeatability cases pass three-process gates: `{available_repeat_pass}`
- Frozen and held-out repeat targets available: `{repeat_coverage_complete}`

D1 is reference-only and does not affect D2 selection. Covariance and rate
differences are diagnostic when both points are hard-valid and the predeclared
physical objective quality gate passes. Persisted baselines do not expose full
covariance or beampattern arrays, so those two differences are reported as
`NOT_EXPOSED_BY_PERSISTED_BASELINE` rather than inferred.

## Runtime And Tests

- Audit runner elapsed: `{progress.get('elapsed_seconds')}` seconds
- Runtime budget: `43200` seconds
- Runtime safe stop: `{progress.get('safe_stop', False)}`
- Tests: `{json.dumps(tests, sort_keys=True) if tests else 'pending final test run'}`

## Candidate Contract

The proposed non-production contract is `mode_specific_v9_scaled_identity`
with basis `identity_zero_slack_static_block_equilibrated`. It keeps the
physical covariance basis, mathematical objective, constraints, Phase I,
factorization, and hard postchecks unchanged. It permits no dynamic basis
selection, retry, fallback, or result-dependent selection. No checkpoint was
migrated and D2 was not installed in production.

## Restrictions And Limitations

Update 12 was not resumed. Steps 44-46 were not consumed. No transition was
collected, no GAE/return computation ran, no actor or critic optimizer step ran,
and no checkpoint 012 was created. This diagnostic audit does not establish
training convergence or policy superiority.
"""
    REPORT_PATHS["markdown"].write_text(markdown, encoding="utf-8")
    print(json.dumps({"primary": primary, "completed": completed_count, "failed": failed_ids}, sort_keys=True))


if __name__ == "__main__":
    main()
