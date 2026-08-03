from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from diagnostics import stage2_v11_actual_hbf_authority as legacy
from diagnostics import stage2_v11_canary as canary
from diagnostics.stage2_v12_migration import RUN_DIR
from diagnostics.stage2_v9_fasttrack import DIFFICULT_IDS
from solvers.hbf_communication_preservation import scaled_identity_v12_hbf_config
from solvers.stage2_scaled_identity import (
    V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    V12_STAGE2_NUMERICAL_CONTRACT_HASH,
)
from train.continuous_stage1_common import make_scenario9_offset_env, semantic_value_sha256


ROOT = Path(__file__).resolve().parents[1]
BASELINE_CSV = ROOT / "docs/releases/layer1_stage2_v11_canary_results.csv"
CASE_IDS = (
    "STEP47",
    "V9_FROZEN_3_I0",
    "V9_HELDOUT_1000_I1",
    "V9_HELDOUT_1003_I0",
    "V9_SWITCH_2",
    "BASIS_F",
)
V11_ADDED_BUNDLE_DIR = (
    ROOT
    / "runs/layer1_continuous_16rf/20260801_v11_actual_hbf_authority"
    / "prospective_bundles_v11_missing8"
)


def _baseline_rows() -> dict[str, dict[str, str]]:
    with BASELINE_CSV.open("r", encoding="utf-8", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def run_regression(run_dir: Path = RUN_DIR) -> dict[str, Any]:
    legacy.scaled_identity_v11_hbf_config = scaled_identity_v12_hbf_config
    canary.scaled_identity_v11_hbf_config = scaled_identity_v12_hbf_config
    config, *_ = legacy.engine.load_components(legacy.SOURCE_CHECKPOINT)
    env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=scaled_identity_v12_hbf_config(),
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
    )
    baseline = _baseline_rows()
    manifest = json.loads(canary.MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_cases = {row["case_id"]: row for row in manifest["cases"]}
    _, canary_runtime = canary.build_prospective_plan(
        run_dir / "d2_regression_plan"
    )
    output_path = run_dir / "d2_regression_v12.json"
    rows = []
    if output_path.is_file():
        prior = json.loads(output_path.read_text(encoding="utf-8"))
        rows = [row for row in prior.get("rows", []) if row["all_checks_pass"]]
    completed_ids = {row["case_id"] for row in rows}
    for case_id in CASE_IDS:
        if case_id in completed_ids:
            continue
        source_case = manifest_cases[case_id]
        if case_id in DIFFICULT_IDS or source_case["group"] == "switching_service":
            case = {
                **source_case,
                "case_order": manifest["case_order"].index(case_id),
            }
            if source_case["group"] == "switching_service":
                physical, direct, generated = canary._generate_switching_case(
                    case,
                    runtime=canary_runtime,
                    config=config,
                    env=env,
                )
            else:
                physical, direct, generated = canary._generate_difficult_case(case)
            row = canary._canary_row(
                case,
                physical,
                direct,
                generated["reconstruction"],
                generated=True,
            )
            audit = physical["realized_gap"].hbf_result.audit or {}
            source_bundle_sha256 = "GENERATED_FROM_TRACKED_DIRECT_LOCATOR"
            channel_hash = row["channel_hash"]
            schedule_hash = row["schedule_hash"]
            projection_applied = bool(row["projection_applied"])
            actual_hbf_valid = bool(row["actual_hbf_authority_pass"])
            final_reward = float(row["final_reward"])
            authoritative_acceptance = bool(row["final_effect_pass"])
        else:
            bundle_path = legacy.SOURCE_BUNDLE_DIR / f"{case_id}.pkl"
            if not bundle_path.is_file():
                bundle_path = V11_ADDED_BUNDLE_DIR / f"{case_id}.pkl"
            row, package = legacy.replay_bundle(
                bundle_path,
                config=config,
                env=env,
            )
            audit = package["v11_realized_gap"].hbf_result.audit or {}
            source_bundle_sha256 = row["source_bundle_file_sha256"]
            channel_hash = row["source_channel_hash"]
            schedule_hash = row["source_schedule_hash"]
            projection_applied = bool(row["projection_applied"])
            actual_hbf_valid = bool(row["actual_hbf_valid"])
            final_reward = float(row["final_reward"])
            authoritative_acceptance = bool(
                row["authoritative_acceptance_passed"]
            )
        expected = baseline[case_id]
        reward_delta = final_reward - float(expected["final_reward"])
        checks = {
            "v12_schema": audit.get("stage2_numerical_schema")
            == V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
            "v12_contract": audit.get("stage2_numerical_contract_hash")
            == V12_STAGE2_NUMERICAL_CONTRACT_HASH,
            "one_d2": audit.get("stage2_primary_solver_invocation_count") == 1,
            "zero_d1": audit.get("stage2_fallback_solver_invocation_count") == 0,
            "candidate_source_d2": audit.get("stage2_candidate_source") == "D2",
            "zero_scs": audit.get("stage2_total_scs_invocation_count") == 0,
            "projection_matches_v11": projection_applied
            == (expected["projection_applied"] == "True"),
            "actual_hbf_valid_matches_v11": actual_hbf_valid
            == (expected["actual_hbf_authority_pass"] == "True"),
            "reward_abs_difference_le_1e_6": abs(reward_delta) <= 1.0e-6,
            "authoritative_acceptance": authoritative_acceptance,
        }
        rows.append(
            {
                "case_id": case_id,
                "role": (
                    "raw_psd_valid_direct"
                    if case_id == "BASIS_F"
                    else "ordinary_d2_regression"
                ),
                "source_bundle_sha256": source_bundle_sha256,
                "channel_hash": channel_hash,
                "schedule_hash": schedule_hash,
                "projection_applied": projection_applied,
                "actual_hbf_valid": actual_hbf_valid,
                "v11_reward": float(expected["final_reward"]),
                "v12_reward": final_reward,
                "reward_delta": reward_delta,
                "d2_invocations": audit.get("stage2_primary_solver_invocation_count"),
                "d1_invocations": audit.get("stage2_fallback_solver_invocation_count"),
                "candidate_source": audit.get("stage2_candidate_source"),
                "scs_invocations": audit.get("stage2_total_scs_invocation_count"),
                "checks": checks,
                "all_checks_pass": all(checks.values()),
            }
        )
        if not rows[-1]["all_checks_pass"]:
            break
    summary = {
        "schema_version": "stage2_v12_ordinary_d2_regression_v1",
        "case_ids": list(CASE_IDS),
        "rows": rows,
        "all_checks_pass": len(rows) == len(CASE_IDS)
        and all(row["all_checks_pass"] for row in rows),
    }
    summary["regression_hash"] = semantic_value_sha256(summary)
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "cases": len(rows),
                "all_checks_pass": summary["all_checks_pass"],
                "regression_hash": summary["regression_hash"],
            }
        )
    )
    return summary


if __name__ == "__main__":
    result = run_regression()
    if not result["all_checks_pass"]:
        raise SystemExit(1)
