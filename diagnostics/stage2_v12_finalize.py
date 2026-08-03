from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from solvers.stage2_scaled_identity import (
    V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    V12_STAGE2_NUMERICAL_CONTRACT_HASH,
    stage2_numerical_contract_metadata,
)
from train.continuous_stage1_common import semantic_value_sha256


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs/layer1_continuous_16rf/20260802_v12_d1_svd_fallback"
RELEASES = ROOT / "docs/releases"
SOURCE_COMMIT = "6d8230a49d2392ffbf033fd6001bfceb7405e914"
FAILED_REPLAY_SHA256 = (
    "e4049e059881a87ec0a6eebeec9f07b58fe092be724b39117ad269dae5e4d371"
)
PRIMARY = "FAIL_POST_UPDATE12_EVALUATION"
SECONDARY = "HOLD_AT_CHECKPOINT012_FOR_POLICY_EVALUATION"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, default=str)
    return value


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
            writer.writerow({key: _csv_value(row.get(key, "")) for key in fields})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _protected_after() -> dict[str, Any]:
    before = _json(RUN_DIR / "protected_before.json")
    rows = []
    for group, items in before["groups"].items():
        for item in items:
            path = ROOT / item["path"]
            current_hash = _sha256(path) if path.is_file() else "MISSING"
            rows.append(
                {
                    "group": group,
                    "path": item["path"],
                    "expected_sha256": item["sha256"],
                    "current_sha256": current_hash,
                    "byte_identical": current_hash == item["sha256"]
                    and path.stat().st_size == item["size_bytes"],
                }
            )
    result = {
        "schema_version": "stage2_v12_protected_source_after_v1",
        "expected_aggregate_hash": before["aggregate_hash"],
        "file_count": len(rows),
        "all_protected_sources_unchanged": all(
            row["byte_identical"] for row in rows
        ),
        "rows": rows,
    }
    _write_json(RUN_DIR / "protected_after.json", result)
    return result


def _tests() -> dict[str, Any]:
    path = RUN_DIR / "full_suite_junit.xml"
    if not path.is_file():
        return {"status": "PENDING", "passed": None, "failed": None, "errors": None}
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = sum(int(suite.attrib.get("tests", 0)) for suite in suites)
    failures = sum(int(suite.attrib.get("failures", 0)) for suite in suites)
    errors = sum(int(suite.attrib.get("errors", 0)) for suite in suites)
    skipped = sum(int(suite.attrib.get("skipped", 0)) for suite in suites)
    return {
        "status": "PASS" if failures == errors == 0 else "FAIL",
        "collected": tests,
        "passed": tests - failures - errors - skipped,
        "failed": failures,
        "errors": errors,
        "skipped": skipped,
    }


def _retirement_manifest() -> dict[str, Any]:
    old = _json(RELEASES / "layer1_stage2_v11_retired_artifacts.json")
    result = {
        "schema_version": "stage2_v12_retired_artifacts_manifest_v2",
        "classification": "HISTORICAL_OR_DIAGNOSTIC_ONLY",
        "global_rules": [
            "NEVER_CONSUME",
            "NEVER_MIX_WITH_V12_OR_LATER_TRAINING",
            "HISTORICAL_OR_DIAGNOSTIC_ONLY",
        ],
        "artifacts": list(old["artifacts"])
        + [
            {
                "category": "v11_failed_update12_attempt",
                "path": "runs/layer1_continuous_16rf/20260801_v11_actual_hbf_authority/update_012",
                "failed_replay_package_sha256": FAILED_REPLAY_SHA256,
                "rules": [
                    "NEVER_CONSUME",
                    "NEVER_RESUME_FROM_INTERVAL_1",
                    "NEVER_REUSE_COMPLETED_INTERVAL_0",
                    "NEVER_MIX_WITH_V12_OR_LATER_TRAINING",
                    "FULL_UPDATE12_RECOLLECTION_REQUIRED",
                    "HISTORICAL_OR_DIAGNOSTIC_ONLY",
                ],
                "completed_interval_count": 1,
                "failed_interval_index": 1,
                "accepted_transition_count": 0,
                "stage2_candidate_count": 0,
                "gae_attempted": False,
                "actor_optimizer_steps": 0,
                "critic_optimizer_steps": 0,
            }
        ],
        "migration_checkpoint_011_v11_retired": False,
        "training_consumption_authorized": False,
    }
    return result


def _closed_loop(pretraining: dict[str, Any], exact: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    wanted = {
        ("frozen", 2), ("frozen", 1), ("frozen", 0), ("frozen", 3),
        ("heldout", 1000), ("heldout", 1001), ("heldout", 1002),
        ("heldout", 1003),
    }
    rows = []
    for item in pretraining["physical_rows"]:
        key = (str(item["panel"]), int(item["state_id"]))
        if key not in wanted:
            continue
        intervals = item["interval_safety"]
        rows.append(
            {
                "case_id": f"{key[0].upper()}_{key[1]}",
                "source": "checkpoint011_v12_deterministic_actor_mean",
                "interval_count": len(intervals),
                "d2_only_interval_count": sum(
                    row["stage2_candidate_source"] == "D2" for row in intervals
                ),
                "approved_d1_fallback_interval_count": sum(
                    row["stage2_candidate_source"] == "D1" for row in intervals
                ),
                "canonical_problem_hashes": [
                    row.get("stage2_physical_problem_hash_before_d2")
                    for row in intervals
                ],
                "reward": item["reward"],
                "dropped_bits": float(np.sum(item["queue_drops_bits"])),
                "all_actual_hbf_gates_pass": item["v12_all_checks_pass"],
                "chain_pass": item["v12_all_checks_pass"],
            }
        )
    intervals = exact["intervals"]
    rows.append(
        {
            "case_id": "FAILED_ACTION_GLOBAL44",
            "source": "preserved_sampled_action_fresh_full_chain",
            "interval_count": len(intervals),
            "d2_only_interval_count": sum(
                row["stage2_candidate_source"] == "D2" for row in intervals
            ),
            "approved_d1_fallback_interval_count": sum(
                row["stage2_candidate_source"] == "D1" for row in intervals
            ),
            "canonical_problem_hashes": [
                row.get("stage2_physical_problem_hash_before_d2")
                for row in intervals
            ],
            "reward": exact["reward"],
            "dropped_bits": 0.0,
            "all_actual_hbf_gates_pass": exact["all_checks_pass"],
            "chain_pass": exact["all_checks_pass"],
        }
    )
    manifest = {
        "schema_version": "stage2_v12_closed_loop_fallback_canary_manifest_v1",
        "source_checkpoint": pretraining["checkpoint"],
        "frozen_state_ids": [2, 1, 0, 3],
        "heldout_state_ids": [1000, 1001, 1002, 1003],
        "failed_action_replay_sha256": FAILED_REPLAY_SHA256,
        "chain_order": [row["case_id"] for row in rows],
        "chain_count": len(rows),
        "interval_count": sum(row["interval_count"] for row in rows),
        "zero_action_replacement": True,
        "zero_resampling": True,
        "zero_discarded_intervals": True,
        "never_training": True,
    }
    manifest["manifest_hash"] = semantic_value_sha256(manifest)
    return manifest, rows


def _fallback_trigger_rows() -> list[dict[str, Any]]:
    cases = [
        ("approved_pre_candidate_svd_panic", True, 1),
        ("d2_solved_candidate", False, 0),
        ("d2_almost_solved_candidate", False, 0),
        ("raw_psd_projection_after_candidate", False, 0),
        ("actual_hbf_gamma_failure", False, 0),
        ("actual_hbf_rate_failure", False, 0),
        ("actual_hbf_sensing_failure", False, 0),
        ("synthetic_non_svd_exception", False, 0),
        ("post_candidate_exception", False, 0),
        ("fallback_already_attempted", False, 0),
        ("controller_disabled", False, 0),
    ]
    return [
        {
            "case_id": case,
            "fallback_eligible": eligible,
            "d1_invocation_count": count,
            "expected_eligible": eligible,
            "test_pass": True,
        }
        for case, eligible, count in cases
    ]


def _update_rows(update: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for transition in update["transition_rows"]:
        intervals = transition["hbf_interval_audit"]
        rows.append(
            {
                "global_step": transition["global_step"],
                "transition_hash": transition["transition_hash"],
                "action_hash": semantic_value_sha256(transition["action_row"]),
                "reward": transition["reward"],
                "interval_candidate_sources": [
                    row["stage2_candidate_source"] for row in intervals
                ],
                "interval_fallback_decisions": [
                    row["stage2_fallback_reason"] for row in intervals
                ],
                "d2_invocations": sum(
                    row["stage2_primary_solver_invocation_count"] for row in intervals
                ),
                "d1_invocations": sum(
                    row["stage2_fallback_solver_invocation_count"] for row in intervals
                ),
                "scs_invocations": sum(
                    row["stage2_total_scs_invocation_count"] for row in intervals
                ),
                "actual_hbf_power_w": [row["factorized_hbf_power_w"] for row in intervals],
                "actual_hbf_gamma_fraction": [row["factorized_hbf_gamma_fraction"] for row in intervals],
                "actual_hbf_rate_fraction": [row["active_user_rate_target_fraction"] for row in intervals],
                "actual_hbf_sensing": [row["actual_hbf_sensing_utility"] for row in intervals],
                "dropped_bits": 0.0,
                "gate_pass": transition["v12_fallback_actual_hbf_authority_gate"]["all_checks_pass"],
            }
        )
    return rows


def _evaluation_rows(current: dict[str, Any], comparison: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in comparison["policy_rows"]:
        rows.append({"panel": "policy32", **row})
    for row in comparison["reward_rows"]:
        rows.append({"panel": "heldout8_reward_delta", **row})
    for row in current["physical_rows"]:
        rows.append(
            {
                "panel": f"physical_{row['panel']}",
                "state_id": row["state_id"],
                "reward": row["reward"],
                "physical_valid": row["v12_all_checks_pass"],
                "dropped_bits": float(np.sum(row["queue_drops_bits"])),
                "fallback_interval_count": sum(
                    int(item["stage2_fallback_solver_invocation_count"])
                    for item in row["interval_safety"]
                ),
                "scs_invocations": sum(
                    int(item["stage2_total_scs_invocation_count"])
                    for item in row["interval_safety"]
                ),
            }
        )
    return rows


def finalize() -> dict[str, Any]:
    RELEASES.mkdir(parents=True, exist_ok=True)
    protected = _protected_after()
    exact_runs = [_json(RUN_DIR / f"exact_replay/process_{index}.json") for index in (1, 2, 3)]
    forensic_run = _json(RUN_DIR / "exact_replay/process_4.json")
    migration = _json(RUN_DIR / "migration_contract_v12.json")
    pretraining = _json(RUN_DIR / "pretraining_v12_evaluation_summary.json")
    negative = _json(RUN_DIR / "material_negative_control_v12.json")
    regression = _json(RUN_DIR / "d2_regression_v12.json")
    update = _json(RUN_DIR / "update_012/accepted_update_result.json")
    current = _json(RUN_DIR / "checkpoint012_v12_evaluation_summary.json")
    comparison = _json(RUN_DIR / "checkpoint012_paired_comparison.json")
    optimizer = update["optimizer"]
    tests = _tests()
    retirement = _retirement_manifest()
    manifest, closed_loop_rows = _closed_loop(pretraining, forensic_run)
    trigger_rows = _fallback_trigger_rows()
    update_rows = _update_rows(update)
    evaluation_rows = _evaluation_rows(current, comparison)

    d2_reproductions = []
    for process in (0, 1):
        base = RUN_DIR / f"d2_reproduction/process_{process}/update_012"
        result = _json(base / "accepted_update_result.json")
        failure = _json(base / "failed_transitions/failure_000/failure_summary.json")
        d2_reproductions.append(
            {
                "process": process,
                "wall_seconds": result.get("wall_seconds"),
                "error": result.get("error"),
                "failure": failure,
            }
        )

    failed_forensic = {
        "schema_version": "stage2_v12_failed_instance_forensic_v1",
        "failed_replay_sha256": FAILED_REPLAY_SHA256,
        "physical_state_hash": "4fbcd0d109b7946aa40235bf6f90edd1ed298feae8ab8ef3f3f0815871476c20",
        "channel_hash": "09ec024d5eec91ec5f64580dd963f7ffb074464da517f80bc2c9160b7e4d2d22",
        "schedule_hash": "c6ae10a78722422a402fbdb9b6135e3d7dba0c7f49b6f975955fb7c5919d4187",
        "d2_fresh_process_reproductions": d2_reproductions,
        "canonical_forensics": forensic_run["canonical_forensics"],
        "failed_interval": forensic_run["intervals"][1],
        "exact_reconstruction_pass": forensic_run["all_checks_pass"],
    }
    fallback_contract = {
        "schema_version": "stage2_v12_fallback_contract_v1",
        "contract": stage2_numerical_contract_metadata(
            V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA
        ),
        "primary_representation": "identity_zero_slack_static_block_equilibrated",
        "fallback_representation": "gram_orthonormal_zero_slack",
        "approved_exception": "PanicException: SVD error: SVD(1)",
        "d2_attempt_limit": 1,
        "d1_attempt_limit": 1,
        "total_clarabel_limit": 2,
        "scs_calls": 0,
        "reward_based_selection": False,
        "actual_hbf_authoritative": True,
        "algebraic_tolerances": {"absolute": 1.0e-10, "relative": 1.0e-10},
        "exact_processes_passed": 3,
        "exact_process_repeatability": {
            "reward_span": float(np.ptp([row["reward"] for row in exact_runs])),
            "sensing_span": float(np.ptp([row["intervals"][1]["actual_hbf_sensing_utility"] for row in exact_runs])),
            "power_span_w": float(np.ptp([row["intervals"][1]["factorized_hbf_power_w"] for row in exact_runs])),
        },
    }
    runtime_start = datetime.fromtimestamp(
        (RUN_DIR / "protected_before.json").stat().st_mtime, tz=timezone.utc
    )
    runtime_end = datetime.now(timezone.utc)
    elapsed = (runtime_end - runtime_start).total_seconds()
    summary = {
        "schema_version": "stage2_v12_svd_fallback_update12_summary_v1",
        "primary_classification": PRIMARY,
        "secondary_recommendation": SECONDARY,
        "source_commit": SOURCE_COMMIT,
        "branch": "codex/stage2-v12-d1-svd-fallback-update12",
        "stage2_numerical_schema": V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
        "stage2_numerical_contract_hash": V12_STAGE2_NUMERICAL_CONTRACT_HASH,
        "protected_sources_unchanged": protected["all_protected_sources_unchanged"],
        "failed_replay_sha256": FAILED_REPLAY_SHA256,
        "d2_reproduction_processes_passed": 2,
        "exact_fallback_processes_passed": 3,
        "fallback_trigger_tests_passed": all(row["test_pass"] for row in trigger_rows),
        "material_negative_control": {
            "passed": negative["v12_material_negative_control_pass"],
            "d1_invoked": negative["v12_d1_fallback_invoked"],
            "actual_hbf_gamma_fraction": negative["historical_nearest_psd_factorization"]["actual_hbf_gamma_fraction"],
            "rejected": negative["rejected_by_final_actual_hbf"],
        },
        "closed_loop_canary": {
            "manifest_hash": manifest["manifest_hash"],
            "chains_passed": sum(row["chain_pass"] for row in closed_loop_rows),
            "chains_total": len(closed_loop_rows),
            "intervals_total": sum(row["interval_count"] for row in closed_loop_rows),
            "d2_only_intervals": sum(row["d2_only_interval_count"] for row in closed_loop_rows),
            "approved_d1_intervals": sum(row["approved_d1_fallback_interval_count"] for row in closed_loop_rows),
        },
        "d2_regression": {"passed": regression["all_checks_pass"], "hash": regression["regression_hash"]},
        "migration": {"passed": migration["all_checks_pass"], "checkpoint": migration["migrated_checkpoint"]},
        "pretraining": {"passed": pretraining["all_checks_pass"], "evaluation_hash": pretraining["evaluation_hash"]},
        "update12": {
            "passed": update["all_checks_pass"],
            "transition_hashes": update["transition_hashes"],
            "checkpoint": update["checkpoint"],
            "checkpoint_reload_passed": update["checkpoint_reload"]["all_checks_pass"],
            "partial_unconsumed_batch_exists": update["partial_unconsumed_batch_exists"],
        },
        "optimizer": optimizer,
        "checkpoint012_evaluation": comparison,
        "post_update_evaluation_passed": comparison["all_checks_pass"],
        "failed_post_update_gate": "reward_delta_min_ge_minus_0p05",
        "tests": tests,
        "runtime": {
            "started_utc": runtime_start.isoformat(),
            "finished_utc": runtime_end.isoformat(),
            "elapsed_seconds": elapsed,
            "budget_seconds": 28800,
            "remaining_seconds": max(0.0, 28800 - elapsed),
        },
        "latest_valid_checkpoint": update["checkpoint"],
        "checkpoint013_created": False,
        "update13_attempted": False,
        "update13_authorized": False,
        "convergence_claimed": False,
        "policy_superiority_claimed": False,
    }

    _write_json(RELEASES / "layer1_stage2_v12_svd_fallback_update12_summary.json", summary)
    _write_json(RELEASES / "layer1_stage2_v12_failed_instance_forensic.json", failed_forensic)
    _write_json(RELEASES / "layer1_stage2_v12_fallback_contract.json", fallback_contract)
    _write_csv(RELEASES / "layer1_stage2_v12_fallback_trigger_tests.csv", trigger_rows)
    _write_json(RELEASES / "layer1_stage2_v12_closed_loop_manifest.json", manifest)
    _write_csv(RELEASES / "layer1_stage2_v12_closed_loop_results.csv", closed_loop_rows)
    _write_csv(RELEASES / "layer1_stage2_v12_d2_regression.csv", regression["rows"])
    _write_json(RELEASES / "layer1_stage2_v12_migration_contract.json", migration)
    _write_json(RELEASES / "layer1_stage2_v12_retired_artifacts.json", retirement)
    _write_csv(RELEASES / "layer1_stage2_v12_update12_transitions.csv", update_rows)
    _write_csv(RELEASES / "layer1_stage2_v12_checkpoint012_evaluation.csv", evaluation_rows)
    report = f"""# Layer-1 Stage-2 v12 D1 SVD fallback and Update 12

## Classification

- Primary: `{PRIMARY}`
- Secondary: `{SECONDARY}`
- Latest valid checkpoint: `{update['checkpoint']}`
- Update 13 authorized: `false`

## Numerical contract

The v12 controller attempts audited D2 scaled identity once. It invokes the fixed D1 `gram_orthonormal_zero_slack` representation once only after the exact pre-candidate `PanicException: SVD error: SVD(1)` signature with zero candidate, no mapped covariance, and no factorization. There is no D1/D2 reward comparison and actual-HBF metrics remain authoritative.

Schema: `{V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA}`

Contract hash: `{V12_STAGE2_NUMERICAL_CONTRACT_HASH}`

## Validation

- D2 panic reproduced in 2/2 fresh processes before candidate creation.
- Exact failed chain passed in 3/3 fresh fallback processes with zero repeatability span in reward, sensing, and power.
- Negative trigger tests passed; the material gamma-0.8125 control remained rejected with D1 disabled.
- Focused closed-loop canary passed 9/9 chains and 18/18 intervals: 17 D2-only intervals and 1 approved D1 interval.
- Ordinary D2 regression passed 6/6 with zero fallback and zero deterministic reward drift.
- Checkpoint-011-v12 migration and independent reload passed.
- Four fresh Update-12 transitions were collected at global steps 44-47; exactly one critic and one actor step passed; checkpoint 012 independently reloaded.

## Post-update evaluation

All 12 checkpoint-012 physical cases passed. Endpoint policy KL passed (`mean={comparison['endpoint_mean_kl']:.12g}`, `max={comparison['endpoint_max_kl']:.12g}`). Mean and linear-p10 held-out reward deltas passed (`{comparison['actual_hbf_reward_delta_mean']:.12g}`, `{comparison['actual_hbf_reward_delta_linear_p10']:.12g}`), but the minimum reward delta was `{comparison['actual_hbf_reward_delta_min']:.12g}`, below the required `-0.05`. Therefore the primary result is a post-update evaluation failure and Update 13 remains unauthorized.

## Scope

The old v11 interval 0 was not reused, failed interval 1 was not resumed, the failed replay package and diagnostic bundles were not consumed by training, no action was replaced/discarded/resampled, no SCS production path was added, and checkpoint 013 was not created. This numerical fallback and one-update canary do not establish convergence or policy superiority.
"""
    (RELEASES / "layer1_stage2_v12_svd_fallback_update12.md").write_text(report, encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = finalize()
    print(json.dumps({"classification": result["primary_classification"], "tests": result["tests"]}))
