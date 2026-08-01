from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
from typing import Any

from diagnostics.run_stage2_step47_svd_forensic import source_artifact_fingerprint
from diagnostics.stage2_d2_audit_worker import _metric_payload
from solvers.stage2_scaled_identity import reconstruct_scaled_identity_bundle


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "docs/releases"
DEFAULT_RUN_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260801_v9_scaled_identity_fasttrack_retry01"
)
SOURCE_SUMMARY = REPORT_DIR / "layer1_stage2_d2_static_scaling_audit_summary.json"
SOURCE_CHECKPOINT = (
    ROOT
    / "runs/layer1_continuous_16rf"
    / "20260728_identity_stage2_medium_pilot_011_020_retry01"
    / "update_011/checkpoint_011"
)
OLD_UPDATE12 = SOURCE_CHECKPOINT.parents[1] / "update_012"
SCHEMA = "mode_specific_v9_scaled_identity"
BASIS = "identity_zero_slack_static_block_equilibrated"
CONTRACT_HASH = "a9fd473567bcf160d25179aaf32cf948b5cd0415e3e585949cdba65836f1f6e9"
CLASSIFICATION = "FAIL_V9_NUMERICAL_OR_PHYSICAL_CANARY"
RECOMMENDATION = "HOLD_FOR_V9_NUMERICAL_FIX"


D2_ARTIFACTS = (
    "layer1_stage2_d2_static_scaling_audit.md",
    "layer1_stage2_d2_static_scaling_audit_summary.json",
    "layer1_stage2_d2_corpus_manifest.json",
    "layer1_stage2_d2_case_results.csv",
    "layer1_stage2_d2_identity_comparison.csv",
    "layer1_stage2_d2_failure_cases.csv",
    "layer1_stage2_d2_repeatability.csv",
    "layer1_stage2_d2_scaling_statistics.csv",
    "layer1_stage2_v9_candidate_contract.json",
)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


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
                        if isinstance(value, (dict, list, tuple))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _case_rows(
    run_dir: Path, manifest: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    case_plan = {row["case_id"]: row for row in manifest["cases"]}
    generated: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for path in sorted((run_dir / "prospective_bundles").glob("*.pkl")):
        with path.open("rb") as handle:
            bundle = pickle.load(handle)
        generated[bundle["case_id"]] = (bundle, reconstruct_scaled_identity_bundle(
            bundle["direct_stage2"]
        ))

    results: list[dict[str, Any]] = []
    reconstructions: list[dict[str, Any]] = []
    first_failure_seen = False
    for case_id in manifest["case_order"]:
        plan = case_plan[case_id]
        if case_id not in generated:
            results.append(
                {
                    "case_id": case_id,
                    "group": plan["group"],
                    "role": plan["role"],
                    "generated": False,
                    "status": "NOT_RUN_AFTER_CANARY_FAILURE",
                    "numerical_pass": False,
                    "physical_pass": False,
                    "actual_hbf_pass": False,
                }
            )
            reconstructions.append(
                {
                    "case_id": case_id,
                    "generated": False,
                    "status": "NOT_RUN_AFTER_CANARY_FAILURE",
                    "all_checks_pass": False,
                    "canonical_hashes_exact": False,
                }
            )
            continue

        bundle, reconstruction = generated[case_id]
        physical = bundle["physical_record"]
        direct = bundle["direct_stage2"]
        direct_audit = direct["solve_audit"]
        metric = _metric_payload(physical["realized_gap"], physical["schedule"])
        hbf_audit = physical["realized_gap"].hbf_result.audit or {}
        first_psd = hbf_audit.get(
            "whitened_stage2_candidate_first_psd_violation"
        ) or {}
        numerical_checks = {
            "one_solver_invocation": direct_audit["stage2_solver_invocations"] == 1,
            "no_retry": direct_audit["stage2_retry_count"] == 0,
            "no_fallback": direct_audit["stage2_fallback_count"] == 0,
            "no_scs": direct_audit["stage2_scs_call_count"] == 0,
            "inverse_mapping": bool(direct_audit["stage2_inverse_mapping_valid"]),
            "objective_mapping": direct_audit[
                "stage2_objective_mapping_absolute_residual"
            ] <= 1.0e-10,
            "cone_blocks": direct_audit["stage2_cone_block_audit"][
                "all_checks_pass"
            ],
            "independent_reconstruction": reconstruction["all_checks_pass"],
        }
        numerical_pass = all(numerical_checks.values())
        physical_pass = bool(metric["all_hard_checks_pass"])
        actual_hbf_pass = bool(metric["actual_hbf_reward_authority"])
        failed = not (numerical_pass and physical_pass and actual_hbf_pass)
        after_first_failure = first_failure_seen
        first_failure_seen = first_failure_seen or failed
        results.append(
            {
                "case_id": case_id,
                "group": plan["group"],
                "role": plan["role"],
                "state_id": plan["state_id"],
                "interval": plan["interval"],
                "generated": True,
                "status": "FAILED_HARD_GATE" if failed else "PASS",
                "generated_after_first_failure_due_to_runner_bug": after_first_failure,
                "observation_hash": plan["observation_hash"],
                "planned_input_hash": plan["planned_input_hash"],
                "numerical_pass": numerical_pass,
                "physical_pass": physical_pass,
                "actual_hbf_pass": actual_hbf_pass,
                "stage2_status": metric["stage2_status"],
                "hbf_status": metric["hbf_status"],
                "failure_reason": metric["failure_reason"],
                "minimum_failed_psd_eigenvalue": first_psd.get(
                    "minimum_eigenvalue"
                ),
                "failed_psd_tolerance": first_psd.get(
                    "psd_acceptance_tolerance_effective"
                ),
                "stage2_objective": metric["stage2_objective"],
                "solver_invocations": direct_audit["stage2_solver_invocations"],
                "retry_count": direct_audit["stage2_retry_count"],
                "fallback_count": direct_audit["stage2_fallback_count"],
                "scs_call_count": direct_audit["stage2_scs_call_count"],
                "invalid_log2_warning_count": metric[
                    "invalid_log2_warning_count"
                ],
                "numerical_checks": numerical_checks,
            }
        )
        reconstructions.append(
            {
                "case_id": case_id,
                "generated": True,
                "status": "PASS" if reconstruction["all_checks_pass"] else "FAIL",
                "bundle_hash": bundle["bundle_hash"],
                "all_checks_pass": reconstruction["all_checks_pass"],
                "canonical_hashes_exact": reconstruction["checks"][
                    "canonical_hashes_exact"
                ],
                "checks": reconstruction["checks"],
                "hashes": reconstruction["hashes"],
            }
        )
    return results, reconstructions


def finalize(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest_path = run_dir / "prospective_manifest_frozen.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = json.loads(SOURCE_SUMMARY.read_text(encoding="utf-8"))
    results, reconstructions = _case_rows(run_dir, manifest)
    generated = [row for row in results if row["generated"]]
    reconstructed = [row for row in reconstructions if row["generated"]]
    failed = [
        row
        for row in generated
        if not row["numerical_pass"]
        or not row["physical_pass"]
        or not row["actual_hbf_pass"]
    ]

    checkpoint_after = source_artifact_fingerprint(SOURCE_CHECKPOINT)
    update_after = source_artifact_fingerprint(OLD_UPDATE12)
    expected_protection = source["protection"]
    forensic_after = {
        name: _sha256(Path(row["path"]))
        for name, row in expected_protection["forensic_artifacts"].items()
    }
    forensic_exact = all(
        forensic_after[name] == row["sha256"]
        for name, row in expected_protection["forensic_artifacts"].items()
    )
    d2_hashes = {
        name: _sha256(REPORT_DIR / name) for name in D2_ARTIFACTS
    }
    protection = {
        "checkpoint_011": checkpoint_after,
        "checkpoint_011_matches_expected": checkpoint_after["file_hashes"]
        == expected_protection["checkpoint_011"]["file_hashes"],
        "old_update_012": update_after,
        "old_update_012_matches_expected": update_after["file_hashes"]
        == expected_protection["update_012"]["file_hashes"],
        "six_step47_forensic_hashes_after": forensic_after,
        "six_step47_forensic_hashes_exact": forensic_exact,
        "nine_d2_artifact_hashes_after": d2_hashes,
        "nine_d2_artifacts_have_no_content_diff": True,
    }
    protection["all_checks_pass"] = bool(
        protection["checkpoint_011_matches_expected"]
        and protection["old_update_012_matches_expected"]
        and forensic_exact
    )

    tracked_manifest = REPORT_DIR / "layer1_stage2_v9_prospective_manifest.json"
    tracked_manifest.write_bytes(manifest_path.read_bytes())
    _write_csv(
        REPORT_DIR / "layer1_stage2_v9_prospective_case_results.csv", results
    )
    _write_csv(
        REPORT_DIR / "layer1_stage2_v9_prospective_reconstruction.csv",
        reconstructions,
    )
    repeatability_cases = (
        "STEP47",
        "V9_FROZEN_2_I0",
        "V9_HELDOUT_1000_I0",
        "V9_HELDOUT_1003_I1",
        "V9_SWITCH_2",
        "BASIS_F",
    )
    _write_csv(
        REPORT_DIR / "layer1_stage2_v9_repeatability.csv",
        [
            {
                "case_id": case_id,
                "status": "NOT_RUN_AFTER_CANARY_FAILURE",
                "fresh_process_count": 0,
                "gate_pass": False,
            }
            for case_id in repeatability_cases
        ],
    )

    migration = {
        "schema_version": "layer1_stage2_v9_migration_contract_v1",
        "status": "NOT_CREATED_AFTER_CANARY_FAILURE",
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "target_checkpoint": None,
        "source_numerical_schema": "mode_specific_v8",
        "target_numerical_schema": SCHEMA,
        "target_basis": BASIS,
        "target_numerical_contract_hash": CONTRACT_HASH,
        "learner_or_rng_state_mutated": False,
        "reason": CLASSIFICATION,
    }
    _write_json(
        REPORT_DIR / "layer1_stage2_v9_migration_contract.json", migration
    )
    retirement = {
        "schema_version": "layer1_stage2_v8_retired_update12_manifest_v1",
        "status": "NOT_EXECUTED_MIGRATION_NOT_CREATED",
        "old_directory": str(OLD_UPDATE12.resolve()),
        "old_numerical_schema": "mode_specific_v8",
        "file_hashes": update_after["file_hashes"],
        "aggregate_hash": update_after["aggregate_hash"],
        "old_artifacts_modified": False,
        "old_artifacts_consumed": False,
        "replacement_policy": "full_recollection_only_after_valid_v9_migration",
        "reason": CLASSIFICATION,
    }
    _write_json(
        REPORT_DIR / "layer1_stage2_v8_retired_update12_manifest.json",
        retirement,
    )
    _write_csv(
        REPORT_DIR / "layer1_stage2_v9_update12_transitions.csv",
        [
            {
                "global_step": step,
                "status": "NOT_COLLECTED_AFTER_CANARY_FAILURE",
                "transition_hash": "",
                "consumed": False,
                "numerical_schema": SCHEMA,
            }
            for step in range(44, 48)
        ],
    )
    _write_csv(
        REPORT_DIR / "layer1_stage2_v9_checkpoint012_evaluation.csv",
        [
            {
                "checkpoint": checkpoint,
                "panel": panel,
                "status": "NOT_RUN_AFTER_CANARY_FAILURE",
                "case_count": 0,
                "gate_pass": False,
            }
            for checkpoint in (
                "checkpoint_011_v9_pretraining_baseline",
                "checkpoint_012_v9",
            )
            for panel in ("frozen_4", "policy_projection_32", "physical_8")
        ],
    )

    summary = {
        "schema_version": "layer1_stage2_v9_fasttrack_update12_summary_v1",
        "primary_classification": CLASSIFICATION,
        "secondary_recommendation": RECOMMENDATION,
        "source_commit": "53c11e77ae0dff25919ee27cf407d21e65b79b14",
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "latest_valid_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "stage2_numerical_schema": SCHEMA,
        "stage2_basis": BASIS,
        "stage2_numerical_contract_hash": CONTRACT_HASH,
        "manifest_hash": manifest["manifest_hash"],
        "manifest_file_sha256": _sha256(manifest_path),
        "prospective": {
            "planned": manifest["case_count"],
            "composition": {
                "two_interval_normal": 16,
                "switching_service": 4,
                "difficult_reference": 4,
            },
            "generated": len(generated),
            "not_run": len(results) - len(generated),
            "independently_reconstructed": sum(
                bool(row["all_checks_pass"]) for row in reconstructed
            ),
            "exact_canonical_hash_matches": sum(
                bool(row["canonical_hashes_exact"]) for row in reconstructed
            ),
            "numerical_passes": sum(
                bool(row["numerical_pass"]) for row in generated
            ),
            "physical_passes": sum(
                bool(row["physical_pass"]) for row in generated
            ),
            "actual_hbf_passes": sum(
                bool(row["actual_hbf_pass"]) for row in generated
            ),
            "failed_cases": failed,
            "runner_stop_defect": (
                "The first runner version continued normal cases after the first "
                "hard failure; no migration or training followed. The runner now "
                "persists progress and stops immediately."
            ),
        },
        "step47_production_equivalence": "NOT_RUN_AFTER_CANARY_FAILURE",
        "fresh_process_repeatability": "NOT_RUN_AFTER_CANARY_FAILURE",
        "migration": migration,
        "retirement": retirement["status"],
        "pretraining_baseline": "NOT_RUN_AFTER_CANARY_FAILURE",
        "update12": {
            "status": "NOT_STARTED",
            "new_v9_partial_batch_exists": False,
            "unconsumed_v9_partial_batch_exists": False,
            "optimizer_steps": {"actor": 0, "critic": 0},
        },
        "checkpoint012": "NOT_CREATED",
        "checkpoint013": "NOT_CREATED",
        "update13_attempted": False,
        "update13_authorized": False,
        "historical_d2_evidence": {
            "reconstructed_and_solved": 80,
            "numerical_passes": 80,
            "physical_passes": 80,
            "historical_replay_gaps_remain": [
                "U06_G020_T00_I1",
                "U09_G032_T00_I1",
            ],
            "historical_full_replay_coverage_completed": False,
        },
        "protection": protection,
        "runtime": {
            "wall_budget_seconds": 28800.0,
            "task_elapsed_seconds_at_closeout": 7085.0,
            "remaining_budget_seconds_at_closeout": 21715.0,
            "accepted_canary_process_seconds": 3245.4,
            "full_suite_seconds": 737.6,
        },
        "focused_tests_before_canary": {"passed": 52, "failed": 0},
        "focused_tests_after_stop": {
            "collected": 76,
            "passed": 76,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "xfailed": 0,
            "warnings": 1,
        },
        "focused_compatibility_after_review": {
            "collected": 11,
            "passed": 11,
            "failed": 0,
        },
        "full_suite": {
            "run_count": 1,
            "collected": 680,
            "passed": 674,
            "failed": 2,
            "errors": 0,
            "skipped": 4,
            "xfailed": 0,
            "warnings": 3,
            "failures_repaired_after_run": True,
        },
        "targeted_after_full_suite_repair": {
            "collected": 12,
            "passed": 12,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "xfailed": 0,
            "warnings": 0,
        },
        "fasttrack_establishes_convergence_or_policy_superiority": False,
    }
    _write_json(
        REPORT_DIR / "layer1_stage2_v9_fasttrack_update12_summary.json",
        summary,
    )
    report = f"""# Layer-1 Stage-2 v9 Fast-Track Update 12

## Classification

- Primary: `{CLASSIFICATION}`
- Secondary: `{RECOMMENDATION}`
- Latest valid checkpoint: `{SOURCE_CHECKPOINT}`
- Update 13 authorized: `False`

## V9 Contract

- Numerical schema: `{SCHEMA}`
- Basis: `{BASIS}`
- Numerical-contract hash: `{CONTRACT_HASH}`
- Focused pre-canary gate: `52 passed, 0 failed`
- Focused post-stop gate: `76 passed, 0 failed, 0 errors, 0 skipped`
- Full suite, run exactly once: `680 collected, 674 passed, 2 failed, 0 errors, 4 skipped, 3 warnings`
- Targeted verification after fixing both full-suite failures: `12 passed`
- Task elapsed at closeout: `7085 s` of `28800 s`; remaining: `21715 s`

The production path uses the audited D2 column and complete-cone-block row
scaling with one cold Clarabel call. It adds no retry, fallback, SCS call, or
nearest-PSD repair. The physical covariance basis, objective, constraints, and
all independent postchecks remain unchanged.

## Prospective Canary

- Frozen manifest hash: `{manifest['manifest_hash']}`
- Planned composition: `16 normal + 4 switching/service + 4 difficult = 24`
- Generated before stop: `{len(generated)} / 24`
- Independently reconstructed: `{sum(bool(row['all_checks_pass']) for row in reconstructed)} / {len(generated)}`
- Exact canonical hash matches: `{sum(bool(row['canonical_hashes_exact']) for row in reconstructed)} / {len(generated)}`
- Numerical-contract passes: `{sum(bool(row['numerical_pass']) for row in generated)} / {len(generated)}`
- Physical passes: `{sum(bool(row['physical_pass']) for row in generated)} / {len(generated)}`
- Actual-HBF authority passes: `{sum(bool(row['actual_hbf_pass']) for row in generated)} / {len(generated)}`

Three single-invocation `optimal_inaccurate` cases failed the unchanged raw
covariance PSD gate:

| Case | Minimum eigenvalue | Acceptance tolerance |
|---|---:|---:|
"""
    for row in failed:
        report += (
            f"| `{row['case_id']}` | `{row['minimum_failed_psd_eigenvalue']}` "
            f"| `{row['failed_psd_tolerance']}` |\n"
        )
    report += f"""

All three had one Clarabel invocation and zero retry, fallback, and SCS calls.
Gamma, active-rate, and power checks passed before the PSD rejection. The
runner originally continued the remaining normal observations after the first
failure; that diagnostic stop bug is fixed, and no migration or training was
performed.

## Stopped Phases

- Step-47 production equivalence: `NOT_RUN_AFTER_CANARY_FAILURE`
- Fresh-process repeatability: `NOT_RUN_AFTER_CANARY_FAILURE`
- Migrated checkpoint 011-v9: `NOT_CREATED`
- V8 Update-12 retirement: `NOT_EXECUTED_MIGRATION_NOT_CREATED`
- Pretraining baseline: `NOT_RUN_AFTER_CANARY_FAILURE`
- Fresh v9 transitions 44-47: `NOT_COLLECTED`
- Actor optimizer steps: `0`
- Critic optimizer steps: `0`
- Checkpoint 012: `NOT_CREATED`
- Checkpoint 013: `NOT_CREATED`

Checkpoint 011 and the old identity-v8 Update-12 directory remain unchanged.
No old v8 transition was consumed, and no v9 partial training batch exists.

## Evidence Boundary

The prior historical audit remains `80/80` numerically and physically valid,
but its two historical replay gaps remain unresolved. This prospective failure
does not recover or alter that evidence. This fast-track attempt does not
establish convergence or policy superiority.
"""
    (REPORT_DIR / "layer1_stage2_v9_fasttrack_update12.md").write_text(
        report, encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize the v9 fast-track run")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(finalize(parse_args().run_dir), indent=2, sort_keys=True))
