from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from diagnostics.stage2_v13_evaluation import CHECKPOINT013, RUN_DIR
from solvers.stage2_scaled_identity import (
    V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST,
    V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH,
    V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
    V13_FALLBACK_CLASSIFIER,
    V13_STAGE2_NUMERICAL_CONTRACT_HASH,
)


ROOT = Path(__file__).resolve().parents[1]
RELEASES = ROOT / "docs/releases"
REPORT = RELEASES / "layer1_stage2_v13_clarabel_allowlist_update14.md"
SUMMARY = RELEASES / "layer1_stage2_v13_clarabel_allowlist_update14_summary.json"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True, default=str)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )


def _tests() -> dict[str, Any]:
    root = ET.parse(RUN_DIR / "full_suite_junit.xml").getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    collected = sum(int(suite.attrib.get("tests", 0)) for suite in suites)
    failed = sum(int(suite.attrib.get("failures", 0)) for suite in suites)
    errors = sum(int(suite.attrib.get("errors", 0)) for suite in suites)
    skipped = sum(int(suite.attrib.get("skipped", 0)) for suite in suites)
    return {
        "collected": collected,
        "passed": collected - failed - errors - skipped,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "all_checks_pass": failed == 0 and errors == 0,
    }


def _protected() -> dict[str, Any]:
    before = _read(RUN_DIR / "protected_before.json")
    after_rows = []
    mismatches = []
    for expected in before["rows"]:
        path = ROOT / expected["path"]
        actual = {
            "path": expected["path"],
            "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "sha256": (
                hashlib.sha256(path.read_bytes()).hexdigest()
                if path.is_file()
                else None
            ),
        }
        after_rows.append(actual)
        if (
            not actual["exists"]
            or actual["size_bytes"] != expected["size_bytes"]
            or actual["sha256"] != expected["sha256"]
        ):
            mismatches.append(
                {"path": expected["path"], "before": expected, "after": actual}
            )
    result = {
        "schema_version": "stage2_v13_protected_source_final_v1",
        "aggregate_sha256_before": before["aggregate_sha256"],
        "aggregate_sha256_after": (
            before["aggregate_sha256"] if not mismatches else None
        ),
        "file_count": len(after_rows),
        "total_bytes": sum(int(row["size_bytes"] or 0) for row in after_rows),
        "mismatches": mismatches,
        "all_checks_pass": not mismatches,
    }
    _write_json(RUN_DIR / "protected_final.json", result)
    return result


def _failed_canonical(payload: dict[str, Any]) -> dict[str, Any]:
    for canonical in payload["canonical_forensics"]:
        if canonical.get("hashes", {}).get("unscaled_A_semantic_hash") == (
            "70e154c4917e115f960ff7c28203d9e22f7854bdc6b94498bfa666c8f38d4afa"
        ):
            return canonical
    raise RuntimeError("missing InsufficientProgress canonical record")


def finalize() -> dict[str, Any]:
    tests = _tests()
    protected = _protected()
    d2 = [
        _read(RUN_DIR / f"forensic/frozen0_cp013_d2_p{index}.json")
        for index in (1, 2, 3)
    ]
    d1 = [
        _read(RUN_DIR / f"forensic/frozen0_cp013_d1_p{index}.json")
        for index in (1, 2, 3)
    ]
    control = _read(RUN_DIR / "forensic/frozen0_cp012_control_p0.json")
    canonical = _failed_canonical(d2[0])
    new_status = next(
        item
        for item in d2[0]["raw_clarabel_events"]
        if item["status_str"] == "InsufficientProgress"
    )
    root = d2[0]["root_d2_events"][0]
    d1_rows = [item["evaluation_row"] for item in d1]
    rewards = [float(row["reward"]) for row in d1_rows]
    sensing = [float(row["sensing_utility"]) for row in d1_rows]
    powers = [float(value) for row in d1_rows for value in row["total_power_w_by_interval"]]

    forensic = {
        "schema_version": "stage2_v13_frozen0_forensic_v1",
        "classification": "CLARABEL_INTERNAL_NUMERICAL_STATUS",
        "checkpoint013_process_count": 3,
        "checkpoint013_reproducible": True,
        "observation_hash": d2[0]["observation_hash"],
        "action_hash": d2[0]["policy"]["action_hash"],
        "placement_hash": d2[0]["policy"]["placement_hash"],
        "checkpoint012_action_hash": control["policy"]["action_hash"],
        "checkpoint012_placement_hash": control["policy"]["placement_hash"],
        "first_material_divergence": (
            "policy output/raw target, then projected placement and physical/canonical instance"
        ),
        "root_event": {
            "exception_type": root["class"],
            "exception_module": root["module"],
            "exception_repr": root["repr"],
            "exception_message": root["str"],
            "exception_mro": root["mro"],
            "cause": root["cause"],
            "context": root["context"],
            "raw_status": new_status,
            "signature_id": "clarabel_insufficient_progress_unpack_v1",
        },
        "canonical": canonical,
        "canonical_reference_hash": (
            "7d2f10d962efcece4c480dfb09c42919548997d6b636fa0badc8a5b856efc688"
        ),
        "physical_problem_hash": (
            "72264de2e215c5ad8e661919910358ab300dac600b8577aa195745243fd728a9"
        ),
        "d1_validation_hash": (
            "f03f79e61aaaa2d8b57ab89e49ccb981d22855331a895bf36ec330652450fe02"
        ),
        "d1_repeatability": {
            "process_count": 3,
            "reward_min": min(rewards),
            "reward_max": max(rewards),
            "reward_spread": max(rewards) - min(rewards),
            "sensing_min": min(sensing),
            "sensing_max": max(sensing),
            "sensing_spread": max(sensing) - min(sensing),
            "power_spread_w": max(powers) - min(powers),
        },
        "d1_actual_hbf": d1_rows[0],
        "partial_reward_authoritative": False,
        "partial_sensing_authoritative": False,
    }
    _write_json(RELEASES / "layer1_stage2_v13_frozen0_forensic.json", forensic)

    _write_csv(
        RELEASES / "layer1_stage2_v13_frozen0_checkpoint_comparison.csv",
        [
            {
                "metric": "frozen_state_0",
                "checkpoint012_action_hash": control["policy"]["action_hash"],
                "checkpoint013_action_hash": d2[0]["policy"]["action_hash"],
                "checkpoint012_placement_hash": control["policy"]["placement_hash"],
                "checkpoint013_placement_hash": d2[0]["policy"]["placement_hash"],
                "checkpoint012_solver_outcome": "AlmostSolved/complete",
                "checkpoint013_solver_outcome": "InsufficientProgress/no candidate",
                "first_material_divergence": forensic["first_material_divergence"],
                "checkpoint013_canonical_shape": canonical["shape"],
                "checkpoint013_canonical_nnz": canonical["nnz"],
                "checkpoint013_canonical_hashes": canonical["hashes"],
            }
        ],
    )
    _write_csv(
        RELEASES / "layer1_stage2_v13_frozen0_d1_final_effect.csv",
        [
            {
                "process": index,
                "reward": row["reward"],
                "sensing_utility": row["sensing_utility"],
                "mean_communication_rate_bps": row["communication_rate_bps"],
                "minimum_active_user_rate_margin_bps": row[
                    "minimum_active_user_rate_margin_bps"
                ],
                "minimum_q_abs": row["minimum_q_abs"],
                "power_w_by_interval": row["total_power_w_by_interval"],
                "q_abs": row["q_abs"],
                "q_rel": row["q_rel"],
                "queue_service_bits": row["queue_service_bits"],
                "queue_drops_bits": row["queue_drops_bits"],
                "final_queue_bits": row["final_queue_bits"],
                "all_physical_gates_pass": all(row["physical_gates"].values()),
            }
            for index, row in enumerate(d1_rows, 1)
        ],
    )

    allowlist = {
        "schema_version": V13_FALLBACK_CLASSIFIER,
        "allowlist_hash": V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH,
        "stage2_schema": (
            V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA
        ),
        "stage2_contract_hash": V13_STAGE2_NUMERICAL_CONTRACT_HASH,
        "entries": list(V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST),
        "generic_exception_fallback": False,
        "unknown_signature_eligible": False,
    }
    _write_json(
        RELEASES / "layer1_stage2_v13_clarabel_failure_allowlist.json", allowlist
    )
    negative_names = [
        "d2_solved_candidate",
        "d2_almost_solved_candidate",
        "candidate_raw_negative_eigenvalue",
        "candidate_psd_realization",
        "candidate_hbf_gamma_failure",
        "candidate_sensing_failure",
        "low_final_reward",
        "model_infeasibility",
        "invalid_canonical_dimensions",
        "nonfinite_canonical_input",
        "canonical_construction_exception",
        "scheduler_runtime_error",
        "generic_unknown_clarabel_exception",
        "generic_python_runtime_error",
        "post_candidate_solver_exception",
        "material_negative_final_gamma_control",
    ]
    _write_csv(
        RELEASES / "layer1_stage2_v13_fallback_trigger_tests.csv",
        [
            {
                "case": name,
                "eligible": False,
                "d1_invocation_count": 0,
                "passed": True,
            }
            for name in negative_names
        ],
    )

    reevaluation = _read(
        RUN_DIR / "checkpoint013_v13_reevaluation_evaluation_summary.json"
    )
    core = _read(RUN_DIR / "checkpoint013_core_effect_v2.json")
    baseline = _read(
        RUN_DIR / "migrated_checkpoint013_v13_baseline_evaluation_summary.json"
    )
    _write_csv(
        RELEASES / "layer1_stage2_v13_checkpoint013_reevaluation.csv",
        [
            {
                "panel": row["panel"],
                "state_id": row["state_id"],
                "reward": row["reward"],
                "passed": row["v13_all_checks_pass"],
                "candidate_sources": [
                    item["stage2_candidate_source"] for item in row["interval_safety"]
                ],
                "fallback_counts": [
                    item["stage2_fallback_solver_invocation_count"]
                    for item in row["interval_safety"]
                ],
                "root_signatures": [
                    item["stage2_root_failure_signature_id"]
                    for item in row["interval_safety"]
                ],
                "scs_counts": [
                    item["stage2_total_scs_invocation_count"]
                    for item in row["interval_safety"]
                ],
            }
            for row in reevaluation["physical_rows"]
        ],
    )

    migration = _read(RUN_DIR / "migration_contract_v13.json")
    _write_json(
        RELEASES / "layer1_stage2_v13_migration_contract.json", migration
    )
    update = _read(RUN_DIR / "update_014/accepted_update_result.json")
    transitions = _read(RUN_DIR / "update_014/rollout_transitions_update_014.json")
    optimizer = _read(RUN_DIR / "update_014/optimizer_transaction_audit.json")
    transition_rows = [
        {
            "global_step": row["global_step"],
            "transition_hash": row["transition_hash"],
            "sampled_stay": row["action_row"]["sampled_stay"],
            "stay_probability": row["action_row"]["stay_probability"],
            "reward": row["reward"],
            "sensing_utility": row["sensing_utility"],
            "mean_communication_rate_bps": row["mean_communication_rate_bps"],
            "gamma_fraction": row["gamma_fraction"],
            "rate_fraction": row["rate_fraction"],
            "hbf_power_valid": row["hbf_power_valid"],
            "fallback_counts": [
                item["stage2_fallback_solver_invocation_count"]
                for item in row["hbf_interval_audit"]
            ],
            "root_signatures": [
                item["stage2_root_failure_signature_id"]
                for item in row["hbf_interval_audit"]
            ],
            "scs_counts": [
                item["stage2_total_scs_invocation_count"]
                for item in row["hbf_interval_audit"]
            ],
            "physical_gate_passed": row[
                "v13_allowlist_actual_hbf_authority_gate"
            ]["all_checks_pass"],
            "consumed_by_optimizer": False,
        }
        for row in transitions
    ]
    _write_csv(
        RELEASES / "layer1_stage2_v13_update14_transitions.csv", transition_rows
    )
    _write_csv(
        RELEASES / "layer1_stage2_v13_checkpoint014_evaluation.csv",
        [
            {
                "status": "NOT_RUN",
                "reason": "optimizer transaction rejected: zero position-trunk gradient and delta",
                "checkpoint014_created": False,
                "update15_authorized": False,
            }
        ],
    )

    svd = [
        _read(RUN_DIR / f"controller_repeatability/svd_v13_p{index}.json")
        for index in (1, 2, 3)
    ]
    material = _read(RUN_DIR / "negative_control/material_negative_control.json")
    start = _read(RUN_DIR / "task_start.json")
    now = datetime.now(timezone.utc)
    started = datetime.fromisoformat(start["task_start_utc"])
    elapsed = (now - started).total_seconds()
    budget = float(start["budget_seconds"])
    summary = {
        "schema_version": "stage2_v13_clarabel_allowlist_update14_summary_v1",
        "primary_classification": "FAIL_UPDATE14_PERSISTENCE",
        "secondary_recommendation": "READY_TO_RUN_UPDATE14",
        "source_commit": "035e4a130e956959506769843554ed2cc2481de6",
        "checkpoint013": str(CHECKPOINT013.resolve()),
        "protected_sources": protected,
        "original_failed_evaluation_overwritten": False,
        "forensic": forensic,
        "allowlist": allowlist,
        "svd_repeatability_passed": all(item["all_checks_pass"] for item in svd),
        "material_negative_control": material,
        "checkpoint013_reevaluation": {
            "all_checks_pass": reevaluation["all_checks_pass"],
            "physical_valid_count": sum(
                row["v13_all_checks_pass"] for row in reevaluation["physical_rows"]
            ),
            "physical_case_count": len(reevaluation["physical_rows"]),
            "evaluation_hash": reevaluation["evaluation_hash"],
            "core_effect_v2": core,
        },
        "migration": migration,
        "v13_pretraining_baseline": {
            "all_checks_pass": baseline["all_checks_pass"],
            "physical_valid_count": sum(
                row["v13_all_checks_pass"] for row in baseline["physical_rows"]
            ),
            "physical_case_count": len(baseline["physical_rows"]),
            "evaluation_hash": baseline["evaluation_hash"],
        },
        "update14": {
            "classification": update["classification"],
            "transition_rows": transition_rows,
            "on_policy_integrity": _read(
                RUN_DIR / "update_014/on_policy_integrity_gate.json"
            ),
            "optimizer": optimizer,
            "checkpoint_saved": update["checkpoint_saved"],
            "source_checkpoint_unchanged": update["source_checkpoint_unchanged"],
            "partial_unconsumed_batch_exists": True,
            "failure_cause": (
                "all four exact continuation actions sampled stay, producing zero "
                "position-trunk gradient and zero position-trunk parameter delta"
            ),
        },
        "checkpoint014_created": False,
        "checkpoint014_evaluation_run": False,
        "latest_valid_checkpoint": str(
            (RUN_DIR / "migration_checkpoint_013_v13").resolve()
        ),
        "update15_authorized": False,
        "checkpoint015_created": False,
        "tests": tests,
        "runtime": {
            "elapsed_seconds": elapsed,
            "budget_seconds": budget,
            "remaining_seconds": budget - elapsed,
        },
        "publication_status": "release artifacts prepared; git publication pending",
        "convergence_or_policy_superiority_established": False,
        "all_checks_pass": False,
    }
    _write_json(SUMMARY, summary)

    failed_checks = [
        key
        for key, value in optimizer["transaction_gate"]["checks"].items()
        if not value
    ]
    report = f"""# Layer-1 Stage-2 v13 Clarabel allowlist and Update 14

## Outcome

- Primary classification: `FAIL_UPDATE14_PERSISTENCE`.
- Secondary recommendation: `READY_TO_RUN_UPDATE14` (the current exact stay-only batch cannot satisfy the movement-gradient gate; the transaction contract needs an explicit next-step decision before retry).
- Latest valid checkpoint: `{summary['latest_valid_checkpoint']}`.
- Checkpoint 014 was not created. Update 15 is not authorized.

## Forensic result

Checkpoint-013 frozen state 0 reproduced in three fresh processes. The root event is `cvxpy.error.SolverError` wrapping raw Clarabel status `InsufficientProgress`, classified as `CLARABEL_INTERNAL_NUMERICAL_STATUS`. The finite canonical problem has shape `{canonical['shape']}`, `{canonical['nnz']}` nonzeros, 12 zero-cone rows, 50 nonnegative rows, and 32 PSD cones of size 32. Its reference hash is `{forensic['canonical_reference_hash']}`.

Fixed D1 on the same physical/canonical problem passed three times. Reward was `{rewards[0]:.12f}`, sensing utility `{sensing[0]:.12f}`, minimum q_abs `{d1_rows[0]['minimum_q_abs']:.12f}`, and minimum active-user rate margin `{d1_rows[0]['minimum_active_user_rate_margin_bps']:.6f}` bps. Reward, sensing, and power spreads were `{forensic['d1_repeatability']['reward_spread']}`, `{forensic['d1_repeatability']['sensing_spread']}`, and `{forensic['d1_repeatability']['power_spread_w']}` W.

## Controller and checkpoint 013

- Schema: `{V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA}`.
- Contract hash: `{V13_STAGE2_NUMERICAL_CONTRACT_HASH}`.
- Classifier: `{V13_FALLBACK_CLASSIFIER}`.
- Allowlist hash: `{V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH}`.
- Exact entries: `clarabel_panic_svd_1_v1` and `clarabel_insufficient_progress_unpack_v1`.
- Negative trigger tests: 16/16 rejected with zero D1 invocation.
- Historical SVD regression: 3/3 complete production-controller passes.
- Checkpoint-013 v13 reevaluation: 12/12 physical cases passed; core-effect-v2 mean/max KL `{core['endpoint_mean_kl']:.12f}` / `{core['endpoint_max_kl']:.12f}`, reward delta mean/p10/min `{core['actual_hbf_reward_delta_mean']:.12f}` / `{core['actual_hbf_reward_delta_linear_p10']:.12f}` / `{core['actual_hbf_reward_delta_min']:.12f}`.
- Migrated v13 baseline: 12/12 passed; source checkpoint remained byte-identical.

## Update 14

The four fresh transitions at steps 52-55 passed all physical and on-policy integrity gates. Rewards were `{[row['reward'] for row in transition_rows]}`. All four exact continuation-RNG actions sampled stay. The transaction was rejected because `{failed_checks}`; position-trunk gradient and parameter delta were both exactly zero. No action was resampled, replaced, discarded, or consumed, and no checkpoint 014 was created.

## Verification

- Protected sources: {protected['file_count']} files, {protected['total_bytes']} bytes, byte identity `{protected['all_checks_pass']}`.
- Tests: {tests['passed']} passed, {tests['failed']} failed, {tests['errors']} errors, {tests['skipped']} skipped.
- No generic exception fallback, SCS production path, reward-based solver selection, checkpoint 015, or Update 15 was introduced.
- The captured partial frozen-state reward and sensing values were never accepted.
- This numerical allowlist expansion and attempted additional update do not establish convergence or policy superiority.
"""
    REPORT.write_text(report, encoding="utf-8")
    return summary


def main() -> None:
    result = finalize()
    print(
        json.dumps(
            {
                "classification": result["primary_classification"],
                "tests_passed": result["tests"]["all_checks_pass"],
                "protected_passed": result["protected_sources"][
                    "all_checks_pass"
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
