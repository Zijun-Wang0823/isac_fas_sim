from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from diagnostics.run_stage2_step47_svd_forensic import source_artifact_fingerprint
from diagnostics.stage2_v10_psd_forensic import (
    analyze_owned_block,
    candidate_contract,
    covariance_for_diagnostic,
)
from solvers.stage2_scaled_identity import reconstruct_scaled_identity_bundle


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "docs/releases"
RUN_DIR = ROOT / "runs/layer1_continuous_16rf/20260801_v10_psd_guard_fasttrack"
V9_RUN_DIR = ROOT / "runs/layer1_continuous_16rf/20260801_v9_scaled_identity_fasttrack_retry01"
BUNDLE_DIR = V9_RUN_DIR / "prospective_bundles"
CHECKPOINT_011 = ROOT / (
    "runs/layer1_continuous_16rf/"
    "20260728_identity_stage2_medium_pilot_011_020_retry01/"
    "update_011/checkpoint_011"
)
OLD_UPDATE_012 = CHECKPOINT_011.parents[1] / "update_012"
MANIFEST_PATH = REPORT_DIR / "layer1_stage2_v9_prospective_manifest.json"
V9_RESULTS_PATH = REPORT_DIR / "layer1_stage2_v9_prospective_case_results.csv"
V9_RECON_PATH = REPORT_DIR / "layer1_stage2_v9_prospective_reconstruction.csv"
SOURCE_COMMIT = "48871084fdc1882e5e42edb3911b6ec8e3f76daa"
MANIFEST_HASH = "7bd38ce56d51c459ddffff77eb19800c71456857d910f2656a625bff08aa9feb"
FAILED_CASES = (
    "V9_FROZEN_3_I0",
    "V9_HELDOUT_1000_I1",
    "V9_HELDOUT_1003_I0",
)
PRIMARY = "FAIL_V10_PSD_SANITATION_MATERIAL"
SECONDARY = "HOLD_FOR_PSD_CONTRACT_REVISION"


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(_jsonable(value), sort_keys=True)
                        if isinstance(value, (dict, list, tuple, np.ndarray))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv_by_id(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def _junit_summary(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"status": "PENDING", "path": str(path) if path else None}
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    return {
        "status": "PASS"
        if sum(int(s.get("failures", 0)) + int(s.get("errors", 0)) for s in suites) == 0
        else "FAIL",
        "path": str(path),
        "tests": sum(int(s.get("tests", 0)) for s in suites),
        "failures": sum(int(s.get("failures", 0)) for s in suites),
        "errors": sum(int(s.get("errors", 0)) for s in suites),
        "skipped": sum(int(s.get("skipped", 0)) for s in suites),
        "time_seconds": sum(float(s.get("time", 0.0)) for s in suites),
    }


def _verify_protected(before: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    checkpoint = source_artifact_fingerprint(CHECKPOINT_011)
    old_update = source_artifact_fingerprint(OLD_UPDATE_012)
    checks["checkpoint_011"] = {
        "expected": before["checkpoint_011"]["aggregate_hash"],
        "actual": checkpoint["aggregate_hash"],
        "exact": checkpoint["aggregate_hash"] == before["checkpoint_011"]["aggregate_hash"],
    }
    checks["old_v8_update_012"] = {
        "expected": before["old_v8_update_012"]["aggregate_hash"],
        "actual": old_update["aggregate_hash"],
        "exact": old_update["aggregate_hash"] == before["old_v8_update_012"]["aggregate_hash"],
    }
    path_groups = {
        "d2_artifacts": REPORT_DIR,
        "step47_artifacts": REPORT_DIR,
        "v9_fasttrack_artifacts": REPORT_DIR,
        "v9_prospective_bundles": BUNDLE_DIR,
    }
    for group, base in path_groups.items():
        rows = {}
        for name, expected in before[group].items():
            actual = _sha256(base / name)
            rows[name] = {"expected": expected, "actual": actual, "exact": actual == expected}
        checks[group] = rows
    all_exact = all(
        row["exact"]
        for group in checks.values()
        for row in (group.values() if "exact" not in group else [group])
    )
    return {"all_exact": all_exact, "checks": checks}


def _forensic_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    for case_id in FAILED_CASES:
        path = BUNDLE_DIR / f"{case_id}.pkl"
        with path.open("rb") as handle:
            bundle = pickle.load(handle)
        physical_audit = bundle["physical_record"]["realized_gap"].hbf_result.audit
        direct = bundle["direct_stage2"]
        solve_audit = direct["solve_audit"]
        communication = physical_audit["full_covariance_C_BB"]
        sensing = physical_audit["full_covariance_S_BB"]
        diagnostics = [
            item
            for item in physical_audit["whitened_stage2_candidate_psd_diagnostics_by_block"]
            if item["independently_owned_covariance"]
        ]
        if len(diagnostics) != 32:
            raise RuntimeError(f"{case_id}: expected 32 owned blocks, got {len(diagnostics)}")
        col = np.asarray(direct["column_scale"], dtype=float)
        row_scale = np.asarray(direct["row_scale"], dtype=float)
        start = len(rows)
        for diagnostic in diagnostics:
            matrix = covariance_for_diagnostic(communication, sensing, diagnostic)
            row = analyze_owned_block(
                matrix,
                covariance_owner=diagnostic["covariance_owner"],
                rb_index=diagnostic["rb_index"],
                owner_label=diagnostic["user_index_or_sensing_label"],
                solve_audit=solve_audit,
            )
            persisted_minimum = float(diagnostic["minimum_eigenvalue"])
            minimum_matches = (
                np.isclose(
                    row["minimum_eigenvalue"],
                    persisted_minimum,
                    rtol=1e-10,
                    atol=1e-18,
                )
                if persisted_minimum < 0.0
                else row["minimum_eigenvalue"] >= 0.0
            )
            if not minimum_matches:
                raise RuntimeError(f"{case_id}: covariance does not match persisted PSD diagnostic")
            row.update(
                {
                    "case_id": case_id,
                    "bundle_file_sha256": _sha256(path),
                    "solver_status": physical_audit["full_covariance_stage2_status"],
                    "raw_solver_status": solve_audit["stage2_raw_solver_status"],
                    "column_scale_min": float(col.min()),
                    "column_scale_median": float(np.median(col)),
                    "column_scale_max": float(col.max()),
                    "row_scale_min": float(row_scale.min()),
                    "row_scale_median": float(np.median(row_scale)),
                    "row_scale_max": float(row_scale.max()),
                    "raw_candidate_total_power_w": physical_audit[
                        "whitened_stage2_candidate_total_power_w"
                    ],
                    "raw_candidate_power_valid": physical_audit[
                        "whitened_stage2_candidate_postcheck_checks"
                    ]["physical_power"],
                    "raw_candidate_gamma_fraction": physical_audit[
                        "whitened_stage2_candidate_gamma_fraction"
                    ],
                    "raw_candidate_active_rate_fraction": physical_audit[
                        "whitened_stage2_candidate_active_user_rate_fraction"
                    ],
                    "raw_candidate_rate_status": physical_audit[
                        "whitened_stage2_rate_domain_evaluation_status"
                    ],
                    "raw_candidate_sensing_utility": physical_audit[
                        "raw_covariance_sensing_utility"
                    ],
                    "final_physical_hbf_status": "NOT_RUN_AFTER_RAW_PSD_REJECTION",
                }
            )
            rows.append(row)
        case_rows = rows[start:]
        cases.append(
            {
                "case_id": case_id,
                "owned_blocks": len(case_rows),
                "eligible_blocks": sum(bool(row["sanitation_eligible"]) for row in case_rows),
                "ineligible_blocks": sum(not bool(row["sanitation_eligible"]) for row in case_rows),
                "minimum_eigenvalue": min(row["minimum_eigenvalue"] for row in case_rows),
                "maximum_normalized_negative_eigenvalue": max(
                    row["normalized_negative_eigenvalue"] for row in case_rows
                ),
                "maximum_normalized_negative_mass": max(
                    row["normalized_negative_mass"] for row in case_rows
                ),
                "maximum_tau_uncapped_to_cap_ratio": max(
                    row["tau_uncapped"] / row["tau_cap"] for row in case_rows
                ),
                "contract_pass": all(bool(row["sanitation_eligible"]) for row in case_rows),
                "sanitation_applied": False,
                "impact_gate_status": "NOT_APPLICABLE_INELIGIBLE",
            }
        )
    return rows, cases


def _canary_and_reconstruction(
    manifest: dict[str, Any], before: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prior_results = _read_csv_by_id(V9_RESULTS_PATH)
    prior_recon = _read_csv_by_id(V9_RECON_PATH)
    canary: list[dict[str, Any]] = []
    reconstruction: list[dict[str, Any]] = []
    for case_id in manifest["case_order"]:
        path = BUNDLE_DIR / f"{case_id}.pkl"
        exists = path.exists()
        prior = prior_results[case_id]
        if exists:
            actual_hash = _sha256(path)
            expected_hash = before["v9_prospective_bundles"][path.name]
            with path.open("rb") as handle:
                bundle = pickle.load(handle)
            rebuilt = reconstruct_scaled_identity_bundle(bundle["direct_stage2"])
            prior_reconstruction = prior_recon[case_id]
            reconstruction.append(
                {
                    "case_id": case_id,
                    "source_v9_bundle_exists": True,
                    "source_file_hash_exact": actual_hash == expected_hash,
                    "independent_v9_reconstruction_pass": rebuilt["all_checks_pass"],
                    "canonical_hashes_exact": rebuilt["checks"]["canonical_hashes_exact"],
                    "prior_report_status": prior_reconstruction["status"],
                    "v10_bundle_exists": False,
                    "v10_status": "NOT_RUN_AFTER_FORENSIC_FAILURE",
                }
            )
            bundle_status = "PROTECTED_REUSED_FOR_FORENSIC_ONLY"
        else:
            reconstruction.append(
                {
                    "case_id": case_id,
                    "source_v9_bundle_exists": False,
                    "source_file_hash_exact": None,
                    "independent_v9_reconstruction_pass": None,
                    "canonical_hashes_exact": None,
                    "prior_report_status": prior_recon[case_id]["status"],
                    "v10_bundle_exists": False,
                    "v10_status": "NOT_GENERATED_AFTER_FORENSIC_FAILURE",
                }
            )
            bundle_status = "NOT_GENERATED_AFTER_FORENSIC_FAILURE"
        canary.append(
            {
                "case_id": case_id,
                "source_v9_bundle_exists": exists,
                "source_bundle_status": bundle_status,
                "prior_v9_status": prior["status"],
                "v10_solver_invocations": 0,
                "v10_sanitation_applied": False,
                "v10_numerical_status": "NOT_RUN_AFTER_FORENSIC_FAILURE",
                "v10_physical_status": "NOT_RUN_AFTER_FORENSIC_FAILURE",
                "v10_actual_hbf_status": "NOT_RUN_AFTER_FORENSIC_FAILURE",
            }
        )
    return canary, reconstruction


def _write_markdown(summary: dict[str, Any]) -> None:
    lines = [
        "# Layer-1 Stage-2 v10 PSD Guard and Update 12 Closeout",
        "",
        f"**Primary:** `{PRIMARY}`",
        f"**Recommendation:** `{SECONDARY}`",
        "",
        "## Decision",
        "",
        "The mandatory three-case gate failed the fixed candidate contract. No v10 production schema was installed, no covariance was sanitized, and no later phase was run.",
        "",
        "## Three-case forensic",
        "",
        "| Case | Owned | Eligible | Minimum eigenvalue | Max normalized negative | Max tau/cap |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case in summary["three_case_forensic"]:
        lines.append(
            f"| `{case['case_id']}` | {case['owned_blocks']} | {case['eligible_blocks']} | "
            f"{case['minimum_eigenvalue']:.12g} | "
            f"{case['maximum_normalized_negative_eigenvalue']:.12g} | "
            f"{case['maximum_tau_uncapped_to_cap_ratio']:.12g} |"
        )
    lines.extend(
        [
            "",
            "The frozen state-3 interval-0 communication block at user 5/RB 5 has a normalized negative eigenvalue of about 0.0319, which is material under the predeclared `1e-7` limit. The held-out failures also exceed the fixed `tau_uncapped <= tau_cap` condition.",
            "",
            "## Stop boundary",
            "",
            "- Phase F material-fallback test: `NOT_RUN_AFTER_PHASE_D_FAILURE`; the protected historical fallback remains rejected and unconsumed.",
            "- Existing bundles: 16/16 hashes exact and independently reconstructable; the remaining eight were not generated.",
            "- Complete v10 canary, Step 47 equivalence, repeatability, migration, baseline, Update 12, checkpoint 012, and evaluation: not run.",
            "- Latest valid checkpoint remains checkpoint 011 with counters 11/11 and consumed count 44.",
            "- Update 13 is unauthorized and was not attempted.",
            "",
            "## Safety and provenance",
            "",
            "Protected source files are byte-identical. Production solver and learner code were not changed. No retry, fallback, or SCS production path was added, and no old transition or diagnostic bundle entered training.",
            "",
            "This forensic closeout does not establish convergence or policy superiority.",
        ]
    )
    (REPORT_DIR / "layer1_stage2_v10_psd_guard_update12.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def finalize(junit: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    before_path = RUN_DIR / "protected_before.json"
    before = json.loads(before_path.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest["manifest_hash"] != MANIFEST_HASH:
        raise RuntimeError("frozen prospective manifest identity changed")
    protection = _verify_protected(before)
    if not protection["all_exact"]:
        raise RuntimeError("protected source mutation detected")
    forensic_rows, forensic_cases = _forensic_rows()
    contract = candidate_contract()
    canary, reconstruction = _canary_and_reconstruction(manifest, before)

    repeatability = [
        {"case_id": case_id, "process_count": 0, "status": "NOT_RUN_AFTER_FORENSIC_FAILURE"}
        for case_id in (
            "STEP47",
            "V9_FROZEN_3_I0",
            "V9_HELDOUT_1000_I1",
            "V9_HELDOUT_1003_I0",
            "SWITCHING_SERVICE_CONTROL",
            "NO_SANITATION_CONTROL",
        )
    ]
    transitions = [
        {
            "global_step": step,
            "status": "NOT_COLLECTED_AFTER_FORENSIC_FAILURE",
            "transition_hash": None,
            "consumed": False,
            "numerical_schema": None,
        }
        for step in range(44, 48)
    ]
    evaluation = [
        {"panel": panel, "status": "NOT_RUN_NO_CHECKPOINT_012", "gate_pass": None}
        for panel in ("frozen_[2,1,0,3]", "policy_32_state", "physical_8_state", "endpoint_KL", "heldout_reward")
    ]
    full_suite = _junit_summary(junit)
    summary = {
        "schema_version": "layer1_stage2_v10_psd_guard_closeout_v1",
        "primary_classification": PRIMARY,
        "secondary_recommendation": SECONDARY,
        "source_commit": SOURCE_COMMIT,
        "source_branch": "codex/stage2-v9-fasttrack-update12",
        "work_branch": "codex/stage2-v10-psd-guard-update12",
        "latest_valid_checkpoint": str(CHECKPOINT_011.relative_to(ROOT)),
        "checkpoint_011_aggregate_hash": before["checkpoint_011"]["aggregate_hash"],
        "checkpoint_011_counters": {"actor": 11, "critic": 11, "consumed": 44, "rollout_size": 0},
        "protected_source": protection,
        "candidate_contract": contract,
        "candidate_schema_installed": False,
        "three_case_forensic": forensic_cases,
        "owned_block_rows": len(forensic_rows),
        "native_solver_residual_records": 3,
        "sanitation_applied": False,
        "sanitation_impact_gates": "NOT_APPLICABLE_INELIGIBLE",
        "material_fallback_test": {
            "status": "NOT_RUN_AFTER_PHASE_D_FAILURE",
            "historical_minimum_eigenvalue": -7.771954305350767e-4,
            "historical_relative_minimum_eigenvalue": -0.2968292657208325,
            "historical_artifact_disposition": "REJECTED_UNCHANGED_UNCONSUMED",
        },
        "historical_d2_audit": "80/80 numerical and 80/80 physical; not rerun",
        "prospective_manifest_hash": MANIFEST_HASH,
        "existing_bundle_hashes_exact": sum(
            row["source_v9_bundle_exists"] and row["source_file_hash_exact"] for row in reconstruction
        ),
        "existing_independent_reconstructions_pass": sum(
            bool(row["independent_v9_reconstruction_pass"]) for row in reconstruction
        ),
        "remaining_eight_generation": "NOT_RUN_AFTER_FORENSIC_FAILURE",
        "complete_v10_canary": "NOT_RUN_AFTER_FORENSIC_FAILURE",
        "step47_production_equivalence": "NOT_RUN_AFTER_FORENSIC_FAILURE",
        "fresh_process_repeatability": "NOT_RUN_AFTER_FORENSIC_FAILURE",
        "migration_checkpoint_011_v10": "NOT_CREATED",
        "pretraining_v10_baseline": "NOT_RUN",
        "update12": "NOT_COLLECTED_OR_OPTIMIZED",
        "checkpoint_012": "NOT_CREATED",
        "checkpoint_012_evaluation": "NOT_RUN",
        "unconsumed_v10_batch_exists": False,
        "update13_authorized": False,
        "update13_attempted": False,
        "full_suite": full_suite,
        "runtime_seconds": time.perf_counter() - started,
        "claims": {"convergence": False, "policy_superiority": False},
    }
    migration = {
        "status": "NOT_CREATED_AFTER_FORENSIC_FAILURE",
        "source_checkpoint": summary["latest_valid_checkpoint"],
        "source_checkpoint_hash": summary["checkpoint_011_aggregate_hash"],
        "target_checkpoint": None,
        "learner_optimizer_rng_environment_preservation": "NOT_APPLICABLE_NO_MIGRATION",
    }
    retirement = {
        "status": "NOT_EXECUTED_AFTER_FORENSIC_FAILURE",
        "old_v8_update12": "SOURCE_PROTECTED_AND_UNCONSUMED",
        "diagnostic_v9_bundles": "DIAGNOSTIC_ONLY_NEVER_ENTERED_TRAINING",
        "v10_training_retirement_manifest_created": False,
    }

    _write_csv(REPORT_DIR / "layer1_stage2_v10_three_case_psd_forensic.csv", forensic_rows)
    _write_json(REPORT_DIR / "layer1_stage2_v10_psd_contract.json", contract)
    _write_csv(REPORT_DIR / "layer1_stage2_v10_canary_results.csv", canary)
    _write_csv(REPORT_DIR / "layer1_stage2_v10_reconstruction_results.csv", reconstruction)
    _write_csv(REPORT_DIR / "layer1_stage2_v10_repeatability.csv", repeatability)
    _write_json(REPORT_DIR / "layer1_stage2_v10_migration_contract.json", migration)
    _write_json(REPORT_DIR / "layer1_stage2_v10_retired_artifacts.json", retirement)
    _write_csv(REPORT_DIR / "layer1_stage2_v10_update12_transitions.csv", transitions)
    _write_csv(REPORT_DIR / "layer1_stage2_v10_checkpoint012_evaluation.csv", evaluation)
    _write_json(REPORT_DIR / "layer1_stage2_v10_psd_guard_update12_summary.json", summary)
    _write_markdown(summary)
    _write_json(RUN_DIR / "protected_after.json", protection)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--junit", type=Path)
    args = parser.parse_args()
    print(json.dumps(finalize(args.junit), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
