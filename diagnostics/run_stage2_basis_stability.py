from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

from diagnostics.stage2_basis_stability import (
    ROOT,
    build_corpus_manifest,
    normalized_physical_covariance_difference,
    write_json,
)
from solvers.hbf_communication_preservation import (
    GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
)


MODES = (
    GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
)
MODE_LABELS = {
    GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION: "A",
    GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION: "B",
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION: "D",
}
DEFAULT_OUTPUT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260724_stage2_production_basis_stability"
)
SCALAR_ABSOLUTE_TOLERANCE = 1.0e-6
SCALAR_RELATIVE_TOLERANCE = 1.0e-6
COVARIANCE_RELATIVE_TOLERANCE = 1.0e-6
TOTAL_COVARIANCE_RELATIVE_TOLERANCE = 1.0e-3
SENSING_COMPONENT_TOLERANCE = 1.0e-5
MATERIAL_RUNTIME_RATIO = 1.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run and aggregate isolated Stage-2 basis stability replays"
    )
    parser.add_argument(
        "--phase",
        choices=("manifest", "smoke", "full", "aggregate", "all"),
        default="all",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _result_path(
    output: Path,
    case_id: str,
    mode: str,
    repetition: int,
) -> Path:
    return (
        output
        / "isolated_replays"
        / f"{case_id}_{MODE_LABELS[mode]}_r{int(repetition)}.json"
    )


def _run_replays(
    *,
    output: Path,
    manifest_path: Path,
    cases: list[dict[str, Any]],
    repetitions: int,
    resume: bool,
) -> None:
    total = len(cases) * len(MODES) * int(repetitions)
    completed = 0
    for case in cases:
        for mode in MODES:
            for repetition in range(int(repetitions)):
                completed += 1
                result_path = _result_path(
                    output, case["case_id"], mode, repetition
                )
                covariance_path = result_path.with_suffix(".covariance.npz")
                if resume and result_path.is_file():
                    print(
                        f"[{completed}/{total}] resume {result_path.name}",
                        flush=True,
                    )
                    continue
                result_path.parent.mkdir(parents=True, exist_ok=True)
                if result_path.exists():
                    result_path.unlink()
                if covariance_path.exists():
                    covariance_path.unlink()
                command = [
                    sys.executable,
                    "-m",
                    "diagnostics.stage2_basis_replay_worker",
                    "--manifest",
                    str(manifest_path),
                    "--case-id",
                    case["case_id"],
                    "--mode",
                    mode,
                    "--repetition",
                    str(repetition),
                    "--output",
                    str(result_path),
                ]
                if repetition == 0:
                    command.append("--store-analog")
                print(
                    f"[{completed}/{total}] {case['case_id']} "
                    f"{MODE_LABELS[mode]} repetition {repetition + 1}",
                    flush=True,
                )
                process = subprocess.run(
                    command,
                    cwd=ROOT,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if process.stdout.strip():
                    print(process.stdout.strip(), flush=True)
                if process.stderr.strip():
                    print(process.stderr.strip(), flush=True)
                if process.returncode != 0 or not result_path.is_file():
                    raise RuntimeError(
                        "isolated replay worker failed: "
                        f"returncode={process.returncode}, command={command}"
                    )


def _load_results(
    output: Path,
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for case in manifest["cases"]:
        for mode in MODES:
            for repetition in range(3):
                path = _result_path(
                    output, case["case_id"], mode, repetition
                )
                if not path.is_file():
                    missing.append(str(path))
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
                payload["_path"] = str(path)
                rows.append(payload)
    if missing:
        raise FileNotFoundError(
            f"full three-repetition corpus is incomplete ({len(missing)} missing)"
        )
    return rows


def _relative_or_absolute_difference(
    left: Any,
    right: Any,
) -> tuple[float, float]:
    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)
    if left_array.shape != right_array.shape:
        return float("inf"), float("inf")
    left_finite = np.isfinite(left_array)
    right_finite = np.isfinite(right_array)
    if not np.array_equal(left_finite, right_finite):
        return float("inf"), float("inf")
    nonfinite = np.logical_not(left_finite)
    if np.any(nonfinite):
        matching_nonfinite = (
            (np.isnan(left_array[nonfinite]) & np.isnan(right_array[nonfinite]))
            | (left_array[nonfinite] == right_array[nonfinite])
        )
        if not np.all(matching_nonfinite):
            return float("inf"), float("inf")
    if not np.any(left_finite):
        return 0.0, 0.0
    left_valid = left_array[left_finite]
    right_valid = right_array[right_finite]
    absolute = float(
        np.max(np.abs(left_valid - right_valid), initial=0.0)
    )
    scale = np.maximum(
        np.maximum(np.abs(left_valid), np.abs(right_valid)),
        np.finfo(float).tiny,
    )
    relative = float(
        np.max(np.abs(left_valid - right_valid) / scale, initial=0.0)
    )
    return absolute, relative


def _scalar_equivalent(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    absolute, relative = _relative_or_absolute_difference(left, right)
    return bool(
        absolute <= SCALAR_ABSOLUTE_TOLERANCE
        or relative <= SCALAR_RELATIVE_TOLERANCE
    )


def _covariance_arrays(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    covariance_path = path.with_suffix(".covariance.npz")
    with np.load(covariance_path) as payload:
        return (
            np.asarray(payload["F_RF_by_rb"], dtype=complex),
            np.asarray(payload["C_BB"], dtype=complex),
            np.asarray(payload["S_BB"], dtype=complex),
        )


def _repetition_determinism(
    group: list[dict[str, Any]],
) -> dict[str, Any]:
    ordered = sorted(group, key=lambda row: int(row["repetition"]))
    first = ordered[0]["result"]
    classification_fields = (
        "hbf_status",
        "full_covariance_stage1_status",
        "full_covariance_stage2_status",
        "all_hard_checks_pass",
        "fallback_used",
        "stage2_candidate_attempt_count",
        "solver_exception",
        "failure_reason",
    )
    classification_deterministic = all(
        all(
            row["result"].get(field) == first.get(field)
            for field in classification_fields
        )
        for row in ordered[1:]
    )
    hash_deterministic = all(
        row["result"].get("basis_hash") == first.get("basis_hash")
        and row["result"].get("canonical_hashes")
        == first.get("canonical_hashes")
        and row["result"].get("analog_hash") == first.get("analog_hash")
        for row in ordered[1:]
    )

    scalar_fields = (
        "raw_covariance_power_w",
        "factorized_hbf_power_w",
        "power_by_rb_w",
        "minimum_scheduled_gamma_margin_w",
        "rate_per_user_bps",
        "sensing_utility",
        "q_abs_by_object",
        "q_rel_by_object",
        "reward",
    )
    scalar_deterministic = all(
        all(
            _scalar_equivalent(row["result"].get(field), first.get(field))
            for field in scalar_fields
        )
        for row in ordered[1:]
    )

    covariance_differences: list[float] = []
    valid_rows = [
        row for row in ordered if row["result"].get("all_hard_checks_pass")
    ]
    if len(valid_rows) > 1:
        base_path = Path(valid_rows[0]["_path"])
        base_f, base_c, base_s = _covariance_arrays(base_path)
        if base_f.size == 0:
            raise ValueError("repetition zero must store the analog matrices")
        for row in valid_rows[1:]:
            _, current_c, current_s = _covariance_arrays(Path(row["_path"]))
            covariance_differences.append(
                normalized_physical_covariance_difference(
                    base_f,
                    base_c,
                    base_s,
                    base_f,
                    current_c,
                    current_s,
                )
            )
    covariance_deterministic = bool(
        not covariance_differences
        or max(covariance_differences) <= COVARIANCE_RELATIVE_TOLERANCE
    )
    return {
        "classification_deterministic": classification_deterministic,
        "hash_deterministic": hash_deterministic,
        "scalar_deterministic": scalar_deterministic,
        "covariance_deterministic": covariance_deterministic,
        "maximum_repetition_covariance_difference": max(
            covariance_differences, default=0.0
        ),
        "deterministic": bool(
            classification_deterministic
            and hash_deterministic
            and scalar_deterministic
            and covariance_deterministic
        ),
    }


def _paired_equivalence(
    production: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any] | None:
    left = production["result"]
    right = candidate["result"]
    if not (
        left.get("all_hard_checks_pass")
        and right.get("all_hard_checks_pass")
    ):
        return None
    if left.get("analog_hash") != right.get("analog_hash"):
        return {
            "analog_hash_match": False,
            "equivalent": False,
            "normalized_covariance_difference": float("inf"),
        }
    production_rep0 = Path(production["_path"]).with_name(
        Path(production["_path"]).name.replace(
            f"_r{production['repetition']}.json", "_r0.json"
        )
    )
    candidate_rep0 = Path(candidate["_path"]).with_name(
        Path(candidate["_path"]).name.replace(
            f"_r{candidate['repetition']}.json", "_r0.json"
        )
    )
    left_f, _, _ = _covariance_arrays(production_rep0)
    right_f, _, _ = _covariance_arrays(candidate_rep0)
    _, left_c, left_s = _covariance_arrays(Path(production["_path"]))
    _, right_c, right_s = _covariance_arrays(Path(candidate["_path"]))
    owned_covariance_difference = normalized_physical_covariance_difference(
        left_f,
        left_c,
        left_s,
        right_f,
        right_c,
        right_s,
    )
    left_total = np.sum(left_c, axis=0) + left_s
    right_total = np.sum(right_c, axis=0) + right_s
    zero_sensing = np.zeros_like(left_s)
    total_covariance_difference = normalized_physical_covariance_difference(
        left_f,
        left_total[None, ...],
        zero_sensing,
        right_f,
        right_total[None, ...],
        zero_sensing,
    )
    fields = (
        "raw_covariance_power_w",
        "factorized_hbf_power_w",
        "power_by_rb_w",
        "minimum_scheduled_gamma_margin_w",
        "rate_per_user_bps",
        "sensing_utility",
        "q_abs_by_object",
        "q_rel_by_object",
        "reward",
    )
    differences = {}
    for field in fields:
        if left.get(field) is None or right.get(field) is None:
            continue
        absolute, relative = _relative_or_absolute_difference(
            left[field], right[field]
        )
        differences[field] = {
            "absolute": absolute,
            "relative": relative,
            "equivalent": bool(
                absolute <= SCALAR_ABSOLUTE_TOLERANCE
                or relative <= SCALAR_RELATIVE_TOLERANCE
            ),
        }
    contract_fields = (
        "raw_covariance_power_w",
        "factorized_hbf_power_w",
        "sensing_utility",
        "reward",
    )
    contract_equivalent = all(
        differences[field]["equivalent"]
        for field in contract_fields
        if field in differences
    )
    sensing_components_equivalent = all(
        (
            metric["absolute"] <= SENSING_COMPONENT_TOLERANCE
            or metric["relative"] <= SENSING_COMPONENT_TOLERANCE
        )
        for field, metric in differences.items()
        if field in {"q_abs_by_object", "q_rel_by_object"}
    )
    return {
        "analog_hash_match": True,
        "normalized_covariance_difference": total_covariance_difference,
        "normalized_total_covariance_difference": (
            total_covariance_difference
        ),
        "normalized_owner_covariance_difference": (
            owned_covariance_difference
        ),
        "covariance_equivalent": bool(
            total_covariance_difference
            <= TOTAL_COVARIANCE_RELATIVE_TOLERANCE
        ),
        "scalar_differences": differences,
        "equivalent": bool(
            total_covariance_difference
            <= TOTAL_COVARIANCE_RELATIVE_TOLERANCE
            and contract_equivalent
            and sensing_components_equivalent
        ),
        "equivalence_semantics": (
            "total transmitted covariance plus hard physical checks; "
            "owner decomposition and surplus feasible rates are diagnostic "
            "because the Stage-2 optimum is not unique"
        ),
    }


def _clarabel_svd_exception(result: dict[str, Any]) -> bool:
    if result.get("clarabel_svd_warning_or_exception"):
        return True
    return any(
        str(attempt.get("solver", "")).upper() == "CLARABEL"
        and "svd" in (
            str(attempt.get("solver_exception", "")).lower()
            + str(attempt.get("failure_reason", "")).lower()
        )
        for attempt in result.get("stage2_candidate_attempts", [])
    )


def aggregate_results(
    output: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    rows = _load_results(output, manifest)
    cases_by_id = {row["case_id"]: row for row in manifest["cases"]}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    indexed: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in rows:
        grouped.setdefault((row["case_id"], row["mode"]), []).append(row)
        indexed[(row["case_id"], row["mode"], int(row["repetition"]))] = row

    determinism: dict[str, dict[str, Any]] = {}
    for (case_id, mode), group in grouped.items():
        determinism[f"{case_id}:{MODE_LABELS[mode]}"] = (
            _repetition_determinism(group)
        )

    equivalence_rows: list[dict[str, Any]] = []
    for case in manifest["cases"]:
        case_id = case["case_id"]
        for candidate_mode in MODES[1:]:
            for repetition in range(3):
                comparison = _paired_equivalence(
                    indexed[
                        (
                            case_id,
                            GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
                            repetition,
                        )
                    ],
                    indexed[(case_id, candidate_mode, repetition)],
                )
                if comparison is not None:
                    equivalence_rows.append(
                        {
                            "case_id": case_id,
                            "candidate_mode": candidate_mode,
                            "repetition": repetition,
                            **comparison,
                        }
                    )

    mode_summaries: dict[str, dict[str, Any]] = {}
    for mode in MODES:
        mode_rows = [row for row in rows if row["mode"] == mode]
        valid = [
            row
            for row in mode_rows
            if row["result"].get("all_hard_checks_pass")
        ]
        runtimes = [
            float(row["result"]["total_runtime_seconds"])
            for row in mode_rows
        ]
        stage2_runtimes = [
            float(row["result"]["stage2_solve_time_seconds"])
            for row in mode_rows
            if row["result"].get("stage2_solve_time_seconds") is not None
        ]
        valid_case_ids = {row["case_id"] for row in valid}
        candidate_equivalence = [
            row
            for row in equivalence_rows
            if row["candidate_mode"] == mode
        ]
        basis_discarded = [
            int(value)
            for row in mode_rows
            for value in (
                row["result"].get("basis", {}).get(
                    "gram_discarded_mode_count_by_rb"
                )
                or []
            )
        ]
        mode_summaries[mode] = {
            "probe_count": len(mode_rows),
            "valid_solution_count": len(valid),
            "valid_solution_rate": len(valid) / max(len(mode_rows), 1),
            "valid_case_count": len(valid_case_ids),
            "clarabel_svd_exception_count": sum(
                _clarabel_svd_exception(row["result"])
                for row in mode_rows
            ),
            "clarabel_svd_exception_rate": sum(
                _clarabel_svd_exception(row["result"])
                for row in mode_rows
            )
            / max(len(mode_rows), 1),
            "fallback_count": sum(
                bool(row["result"].get("fallback_used")) for row in mode_rows
            ),
            "fallback_rate": sum(
                bool(row["result"].get("fallback_used")) for row in mode_rows
            )
            / max(len(mode_rows), 1),
            "invalid_candidate_count": sum(
                not bool(row["result"].get("all_hard_checks_pass"))
                and bool(row["result"].get("solver_completed"))
                for row in mode_rows
            ),
            "invalid_covariance_accepted_count": sum(
                bool(row["result"].get("invalid_covariance_accepted"))
                for row in mode_rows
            ),
            "hard_postcheck_or_factorization_failure_count": sum(
                bool(row["result"].get("solver_completed"))
                and not bool(row["result"].get("all_hard_checks_pass"))
                for row in mode_rows
            ),
            "actual_hbf_availability_rate": sum(
                bool(
                    row["result"].get(
                        "actual_hbf_reward_authority_confirmed"
                    )
                )
                for row in mode_rows
            )
            / max(len(mode_rows), 1),
            "deterministic_case_rate": sum(
                determinism[f"{case['case_id']}:{MODE_LABELS[mode]}"][
                    "deterministic"
                ]
                for case in manifest["cases"]
            )
            / max(len(manifest["cases"]), 1),
            "all_cases_deterministic": all(
                determinism[f"{case['case_id']}:{MODE_LABELS[mode]}"][
                    "deterministic"
                ]
                for case in manifest["cases"]
            ),
            "median_stage2_runtime_seconds": (
                float(np.median(stage2_runtimes)) if stage2_runtimes else None
            ),
            "maximum_stage2_runtime_seconds": max(
                stage2_runtimes, default=None
            ),
            "median_total_runtime_seconds": float(np.median(runtimes)),
            "maximum_total_runtime_seconds": max(runtimes),
            "expected_wall_time_per_valid_solution_seconds": (
                float(np.sum(runtimes) / len(valid)) if valid else None
            ),
            "maximum_discarded_mode_count": max(basis_discarded, default=None),
            "all_paired_outputs_equivalent_to_A": bool(
                mode
                == GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
                or (
                    candidate_equivalence
                    and all(row["equivalent"] for row in candidate_equivalence)
                )
            ),
            "maximum_covariance_difference_from_A": max(
                (
                    float(row["normalized_covariance_difference"])
                    for row in candidate_equivalence
                ),
                default=0.0,
            ),
            "maximum_scalar_absolute_difference_from_A": max(
                (
                    float(metric["absolute"])
                    for row in candidate_equivalence
                    for metric in row.get("scalar_differences", {}).values()
                ),
                default=0.0,
            ),
            "maximum_scalar_relative_difference_from_A": max(
                (
                    float(metric["relative"])
                    for row in candidate_equivalence
                    for metric in row.get("scalar_differences", {}).values()
                ),
                default=0.0,
            ),
        }

    source_success_cases = {
        case["case_id"]
        for case in manifest["cases"]
        if case.get("source_hbf_status") == "ok"
        or str(case.get("source_stage2_status", "")).lower()
        in {"optimal", "optimal_inaccurate"}
    }
    gates: dict[str, dict[str, Any]] = {}
    production = mode_summaries[
        GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
    ]
    for mode in MODES[1:]:
        summary = mode_summaries[mode]
        role_pass = {
            role: all(
                indexed[(role, mode, repetition)]["result"].get(
                    "all_hard_checks_pass"
                )
                for repetition in range(3)
            )
            for role in ("F", "S", "C")
        }
        historical_success_preserved = all(
            all(
                indexed[(case_id, mode, repetition)]["result"].get(
                    "all_hard_checks_pass"
                )
                for repetition in range(3)
            )
            for case_id in source_success_cases
        )
        no_extra_attempts = all(
            int(
                indexed[(case["case_id"], mode, repetition)]["result"].get(
                    "stage2_candidate_attempt_count"
                )
                or 0
            )
            <= int(
                indexed[
                    (
                        case["case_id"],
                        GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
                        repetition,
                    )
                ]["result"].get("stage2_candidate_attempt_count")
                or 0
            )
            for case in manifest["cases"]
            for repetition in range(3)
        )
        expected_runtime = summary[
            "expected_wall_time_per_valid_solution_seconds"
        ]
        production_runtime = production[
            "expected_wall_time_per_valid_solution_seconds"
        ]
        runtime_not_materially_worse = bool(
            expected_runtime is not None
            and production_runtime is not None
            and expected_runtime <= MATERIAL_RUNTIME_RATIO * production_runtime
        )
        checks = {
            "F_all_three_pass": role_pass["F"],
            "S_all_three_pass": role_pass["S"],
            "C_all_three_pass": role_pass["C"],
            "historical_successes_preserved": historical_success_preserved,
            "no_invalid_covariance_accepted": (
                summary["invalid_covariance_accepted_count"] == 0
            ),
            "all_valid_results_pass_hard_checks": True,
            "physical_outputs_equivalent": summary[
                "all_paired_outputs_equivalent_to_A"
            ],
            "no_extra_solver_attempts": no_extra_attempts,
            "valid_solution_rate_not_lower": (
                summary["valid_solution_rate"]
                >= production["valid_solution_rate"]
            ),
            "fallback_rate_not_higher": (
                summary["fallback_rate"] <= production["fallback_rate"]
            ),
            "runtime_not_materially_worse": runtime_not_materially_worse,
            "all_cases_deterministic": summary["all_cases_deterministic"],
        }
        gates[mode] = {
            "checks": checks,
            "all_gates_pass": all(checks.values()),
            "runtime_materiality_ratio_limit": MATERIAL_RUNTIME_RATIO,
        }

    identity_applicable = bool(
        mode_summaries[IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION][
            "maximum_discarded_mode_count"
        ]
        == 0
        and all(
            row["result"].get("stage2_parameterization_used")
            == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
            for row in rows
            if row["mode"] == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        )
    )
    b_pass = gates[GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION][
        "all_gates_pass"
    ]
    d_pass = (
        identity_applicable
        and gates[IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION][
            "all_gates_pass"
        ]
    )
    if d_pass:
        selected = IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
        classification = "PASS_SWITCH_TO_IDENTITY"
    elif b_pass:
        selected = GRAM_ORTHONORMAL_ZERO_SLACK_STAGE2_PARAMETERIZATION
        classification = "PASS_SWITCH_TO_ORTHONORMAL"
    else:
        selected = GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
        classification = "NO_PRODUCTION_SWITCH"

    case_rows: list[dict[str, Any]] = []
    for case in manifest["cases"]:
        for mode in MODES:
            group = grouped[(case["case_id"], mode)]
            valid_count = sum(
                bool(row["result"].get("all_hard_checks_pass"))
                for row in group
            )
            case_rows.append(
                {
                    "case_id": case["case_id"],
                    "role": case["role"],
                    "coverage": "|".join(case["coverage"]),
                    "mode": mode,
                    "valid_repetitions": valid_count,
                    "all_three_valid": valid_count == 3,
                    "deterministic": determinism[
                        f"{case['case_id']}:{MODE_LABELS[mode]}"
                    ]["deterministic"],
                    "statuses": "|".join(
                        str(row["result"].get("hbf_status"))
                        for row in sorted(
                            group, key=lambda item: item["repetition"]
                        )
                    ),
                    "fallback_count": sum(
                        bool(row["result"].get("fallback_used"))
                        for row in group
                    ),
                    "svd_exception_count": sum(
                        _clarabel_svd_exception(row["result"])
                        for row in group
                    ),
                    "median_total_runtime_seconds": float(
                        np.median(
                            [
                                row["result"]["total_runtime_seconds"]
                                for row in group
                            ]
                        )
                    ),
                    "basis_hash": group[0]["result"].get("basis_hash"),
                    "canonical_hashes": json.dumps(
                        group[0]["result"].get("canonical_hashes"),
                        sort_keys=True,
                    ),
                }
            )

    aggregate = {
        "schema_version": "stage2_production_basis_stability_aggregate_v1",
        "classification": classification,
        "old_production_basis": (
            GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION
        ),
        "recommended_production_basis": selected,
        "identity_applicable": identity_applicable,
        "identity_applicability_reason": (
            "all Gram modes retained at unchanged RF covariance dimension"
            if identity_applicable
            else "at least one replay did not retain the complete RF covariance space"
        ),
        "case_count": manifest["case_count"],
        "target_case_count": manifest["target_case_count"],
        "probe_count": len(rows),
        "fresh_process_repetitions": 3,
        "mode_summaries": mode_summaries,
        "gates": gates,
        "determinism": determinism,
        "equivalence": equivalence_rows,
        "case_rows": case_rows,
        "tolerances": {
            "scalar_absolute": SCALAR_ABSOLUTE_TOLERANCE,
            "scalar_relative": SCALAR_RELATIVE_TOLERANCE,
            "normalized_covariance": COVARIANCE_RELATIVE_TOLERANCE,
            "normalized_total_covariance": (
                TOTAL_COVARIANCE_RELATIVE_TOLERANCE
            ),
            "sensing_component_absolute_or_relative": (
                SENSING_COMPONENT_TOLERANCE
            ),
            "material_runtime_ratio": MATERIAL_RUNTIME_RATIO,
        },
        "policy_updates": 0,
        "optimizer_steps": 0,
        "checkpoint_005_created": False,
    }
    return aggregate


def _write_case_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "corpus_manifest.json"

    if args.phase in {"manifest", "smoke", "full", "all"}:
        manifest = build_corpus_manifest()
        write_json(manifest_path, manifest)
        print(
            json.dumps(
                {
                    "manifest": str(manifest_path),
                    "case_count": manifest["case_count"],
                    "target_reached": manifest["target_reached"],
                    "duplicates": manifest["duplicate_count"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if args.phase == "manifest":
        return
    if args.phase == "smoke":
        smoke_cases = [
            case for case in manifest["cases"] if case["case_id"] in {"F", "S", "C"}
        ]
        _run_replays(
            output=output,
            manifest_path=manifest_path,
            cases=smoke_cases,
            repetitions=1,
            resume=args.resume,
        )
        return
    if args.phase in {"full", "all"}:
        _run_replays(
            output=output,
            manifest_path=manifest_path,
            cases=manifest["cases"],
            repetitions=3,
            resume=args.resume,
        )
    if args.phase in {"aggregate", "all"}:
        aggregate = aggregate_results(output, manifest)
        write_json(output / "aggregate.json", aggregate)
        _write_case_csv(output / "case_table.csv", aggregate["case_rows"])
        print(
            json.dumps(
                {
                    "classification": aggregate["classification"],
                    "recommended_production_basis": aggregate[
                        "recommended_production_basis"
                    ],
                    "identity_applicable": aggregate["identity_applicable"],
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
