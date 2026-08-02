from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

from diagnostics import identity_stage2_minipilot_008_010 as engine
from diagnostics.stage2_v11_actual_hbf_authority import (
    DEFAULT_RUN_DIR,
    SOURCE_BUNDLE_DIR,
    _array_sha256,
    _write_csv,
    _write_json,
    replay_bundle,
)
from diagnostics.stage2_v11_canary import (
    MANIFEST_PATH,
    _canary_row,
    _generate_difficult_case,
)
from diagnostics.stage2_v9_fasttrack import DIFFICULT_IDS
from solvers.stage2_scaled_identity import V11_STAGE2_NUMERICAL_CONTRACT_HASH
from solvers.hbf_communication_preservation import scaled_identity_v11_hbf_config
from train.continuous_stage1_common import make_scenario9_offset_env


REPEATABILITY_CASES = (
    "STEP47",
    "V9_FROZEN_3_I0",
    "V9_HELDOUT_1000_I1",
    "V9_HELDOUT_1003_I0",
    "V9_SWITCH_2",
    "V9_FROZEN_2_I0",
)
GENERATED_BUNDLE_DIR = (
    DEFAULT_RUN_DIR / "prospective_bundles_v11_missing8"
)


def _bundle_path(case_id: str) -> Path:
    generated = GENERATED_BUNDLE_DIR / f"{case_id}.pkl"
    return generated if generated.is_file() else SOURCE_BUNDLE_DIR / f"{case_id}.pkl"


def run_worker(case_id: str, output: Path) -> None:
    if case_id not in REPEATABILITY_CASES:
        raise ValueError(f"unknown repeatability case: {case_id}")
    config, *_ = engine.load_components(engine.SOURCE_CHECKPOINT)
    env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=scaled_identity_v11_hbf_config(),
        trajectory_warmup_duration=2,
        initial_placement_mode="compact_left",
        stale_warmup_steps=0,
    )
    if case_id in DIFFICULT_IDS:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        source_case = next(
            row for row in manifest["cases"] if row["case_id"] == case_id
        )
        case = {
            **source_case,
            "case_order": manifest["case_order"].index(case_id),
        }
        physical, direct, generated = _generate_difficult_case(case)
        reconstruction = generated["reconstruction"]
        canary = _canary_row(
            case,
            physical,
            direct,
            reconstruction,
            generated=True,
        )
        audit = physical["realized_gap"].hbf_result.audit or {}
        canonical = reconstruction["hashes"]
        final_reward = float(physical["fast_reward"])
        final_effect_pass = bool(canary["final_effect_pass"])
    else:
        row, package = replay_bundle(
            _bundle_path(case_id), config=config, env=env
        )
        audit = package["v11_realized_gap"].hbf_result.audit or {}
        direct = package["v11_direct_stage2"]
        canonical = row["canonical_hashes"]
        final_reward = float(row["final_reward"])
        final_effect_pass = bool(row["authoritative_acceptance_passed"])
    payload = {
        "schema_version": "stage2_v11_fresh_process_repeatability_worker_v1",
        "case_id": case_id,
        "canonical_hashes": canonical,
        "d2_scale_hashes": {
            "row": canonical["stage2_row_scale_hash"],
            "column": canonical["stage2_column_scale_hash"],
        },
        "projection_applied": bool(audit["projection_applied"]),
        "realized_communication_hash": _array_sha256(
            np.asarray(audit["realized_covariance_C_BB"], dtype=complex)
        ),
        "realized_sensing_hash": _array_sha256(
            np.asarray(audit["realized_covariance_S_BB"], dtype=complex)
        ),
        "factorization_mode": str(
            audit.get("factorization_mode", "grouped_ttd_full_covariance")
        ),
        "final_reward": final_reward,
        "actual_hbf_sensing": float(audit["actual_hbf_sensing_utility"]),
        "actual_hbf_power_w": float(audit["post_factorization_exact_power_w"]),
        "solver_invocations": int(
            direct["solve_audit"]["stage2_solver_invocations"]
        ),
        "retry_count": int(direct["solve_audit"]["stage2_retry_count"]),
        "fallback_count": int(direct["solve_audit"]["stage2_fallback_count"]),
        "scs_call_count": int(direct["solve_audit"]["stage2_scs_call_count"]),
        "contract_hash": audit["stage2_numerical_contract_hash"],
        "final_effect_pass": final_effect_pass,
    }
    payload["all_checks_pass"] = bool(
        payload["final_effect_pass"]
        and payload["solver_invocations"] == 1
        and payload["retry_count"] == 0
        and payload["fallback_count"] == 0
        and payload["scs_call_count"] == 0
        and payload["contract_hash"] == V11_STAGE2_NUMERICAL_CONTRACT_HASH
    )
    _write_json(output, payload)
    print(json.dumps({"case_id": case_id, "passed": payload["all_checks_pass"]}))


def run_repeatability(run_dir: Path) -> dict[str, Any]:
    output_dir = run_dir / "repeatability"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for repetition in range(1, 4):
        for case_id in REPEATABILITY_CASES:
            output = output_dir / f"repetition_{repetition}_{case_id}.json"
            if not output.is_file():
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "diagnostics.stage2_v11_repeatability",
                        "--mode",
                        "worker",
                        "--case-id",
                        case_id,
                        "--output",
                        str(output),
                    ],
                    cwd=Path(__file__).resolve().parents[1],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                (output_dir / f"repetition_{repetition}_{case_id}.stdout.log").write_text(
                    completed.stdout, encoding="utf-8"
                )
                (output_dir / f"repetition_{repetition}_{case_id}.stderr.log").write_text(
                    completed.stderr, encoding="utf-8"
                )
                if completed.returncode != 0 or not output.is_file():
                    raise RuntimeError(
                        f"fresh repeatability worker failed: {case_id} repetition {repetition}"
                    )
            payload = json.loads(output.read_text(encoding="utf-8"))
            row = {"repetition": repetition, **payload}
            rows.append(row)
            _write_csv(output_dir / "repeatability.partial.csv", rows)
            print(
                json.dumps(
                    {
                        "repetition": repetition,
                        "case_id": case_id,
                        "passed": payload["all_checks_pass"],
                    }
                ),
                flush=True,
            )

    case_summaries = []
    for case_id in REPEATABILITY_CASES:
        case_rows = [row for row in rows if row["case_id"] == case_id]
        identity_fields = (
            "canonical_hashes",
            "d2_scale_hashes",
            "projection_applied",
            "realized_communication_hash",
            "realized_sensing_hash",
            "factorization_mode",
        )
        identities_match = all(
            all(row[field] == case_rows[0][field] for field in identity_fields)
            for row in case_rows[1:]
        )
        reward_span = float(
            np.ptp([float(row["final_reward"]) for row in case_rows])
        )
        sensing_span = float(
            np.ptp([float(row["actual_hbf_sensing"]) for row in case_rows])
        )
        power_span = float(
            np.ptp([float(row["actual_hbf_power_w"]) for row in case_rows])
        )
        passed = bool(
            len(case_rows) == 3
            and all(row["all_checks_pass"] for row in case_rows)
            and identities_match
            and reward_span <= 1.0e-6
            and sensing_span <= 1.0e-5
            and power_span <= 1.0e-6
        )
        case_summaries.append(
            {
                "case_id": case_id,
                "identities_match": identities_match,
                "reward_max_minus_min": reward_span,
                "sensing_max_minus_min": sensing_span,
                "power_max_minus_min_w": power_span,
                "repeatability_pass": passed,
            }
        )
    summary = {
        "schema_version": "stage2_v11_fresh_process_repeatability_v1",
        "process_count": len(rows),
        "case_count": len(case_summaries),
        "rows": rows,
        "case_summaries": case_summaries,
        "all_checks_pass": bool(
            len(rows) == 18
            and all(row["repeatability_pass"] for row in case_summaries)
        ),
    }
    _write_csv(run_dir / "repeatability.csv", rows)
    _write_json(run_dir / "repeatability_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("worker", "run"), default="run")
    parser.add_argument("--case-id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "worker":
        if args.case_id is None or args.output is None:
            raise ValueError("worker mode requires --case-id and --output")
        run_worker(args.case_id, args.output.resolve())
    else:
        summary = run_repeatability(args.run_dir.resolve())
        if not summary["all_checks_pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
