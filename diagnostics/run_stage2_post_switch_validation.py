from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from diagnostics.stage2_basis_stability import ROOT, write_json
from solvers.hbf_communication_preservation import (
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    full_covariance_sensing_first_hbf_config,
)


DEFAULT_OUTPUT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260724_stage2_production_basis_stability"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Revalidate the switched Stage-2 production default"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _output_path(output: Path, case_id: str, repetition: int) -> Path:
    return output / "post_switch_replays" / f"{case_id}_r{repetition}.json"


def _reference_path(output: Path, case_id: str, repetition: int) -> Path:
    return (
        output
        / "isolated_replays"
        / f"{case_id}_D_r{repetition}.json"
    )


def _run_worker(
    *,
    manifest_path: Path,
    output_path: Path,
    case_id: str,
    repetition: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "diagnostics.stage2_basis_replay_worker",
        "--manifest",
        str(manifest_path),
        "--case-id",
        case_id,
        "--mode",
        "production_default",
        "--repetition",
        str(repetition),
        "--output",
        str(output_path),
    ]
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
    if process.returncode != 0 or not output_path.is_file():
        raise RuntimeError(
            f"post-switch worker failed for {case_id} repetition {repetition}"
        )


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    manifest_path = output / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    production = full_covariance_sensing_first_hbf_config()
    if (
        production.m4_stage2_parameterization
        != IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION
    ):
        raise RuntimeError("post-switch validation requires identity production")

    jobs: list[tuple[str, int]] = []
    for case in manifest["cases"]:
        repetitions = 3 if case["case_id"] in {"F", "S", "C"} else 1
        jobs.extend(
            (case["case_id"], repetition)
            for repetition in range(repetitions)
        )
    for index, (case_id, repetition) in enumerate(jobs, start=1):
        path = _output_path(output, case_id, repetition)
        if args.resume and path.is_file():
            print(f"[{index}/{len(jobs)}] resume {path.name}", flush=True)
            continue
        print(
            f"[{index}/{len(jobs)}] production {case_id} "
            f"repetition {repetition + 1}",
            flush=True,
        )
        _run_worker(
            manifest_path=manifest_path,
            output_path=path,
            case_id=case_id,
            repetition=repetition,
        )

    rows: list[dict[str, Any]] = []
    for case_id, repetition in jobs:
        current_path = _output_path(output, case_id, repetition)
        reference_path = _reference_path(output, case_id, repetition)
        current = json.loads(current_path.read_text(encoding="utf-8"))
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        result = current["result"]
        prior = reference["result"]
        checks = {
            "production_default_requested": current.get(
                "production_default_requested"
            )
            is True,
            "identity_mode_used": result.get(
                "stage2_parameterization_used"
            )
            == IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
            "all_hard_checks_pass": result.get("all_hard_checks_pass") is True,
            "no_fallback": result.get("fallback_used") is False,
            "no_invalid_covariance_accepted": result.get(
                "invalid_covariance_accepted"
            )
            is False,
            "actual_hbf_authority": result.get(
                "actual_hbf_reward_authority_confirmed"
            )
            is True,
            "no_invalid_log2_warning": result.get(
                "invalid_log2_warning_count"
            )
            == 0,
            "basis_hash_matches_gated_replay": (
                result.get("basis_hash") == prior.get("basis_hash")
            ),
            "canonical_hash_matches_gated_replay": (
                result.get("canonical_hashes")
                == prior.get("canonical_hashes")
            ),
            "physical_covariance_hash_matches_gated_replay": (
                result.get("physical_covariance_hash")
                == prior.get("physical_covariance_hash")
            ),
        }
        rows.append(
            {
                "case_id": case_id,
                "repetition": repetition,
                "checks": checks,
                "all_checks_pass": all(checks.values()),
                "hbf_status": result.get("hbf_status"),
                "runtime_seconds": result.get("total_runtime_seconds"),
                "sensing_utility": result.get("sensing_utility"),
                "reward": result.get("reward"),
                "basis_hash": result.get("basis_hash"),
                "canonical_hashes": result.get("canonical_hashes"),
                "physical_covariance_hash": result.get(
                    "physical_covariance_hash"
                ),
            }
        )

    summary = {
        "schema_version": "stage2_identity_post_switch_validation_v1",
        "production_basis": production.m4_stage2_parameterization,
        "case_count": manifest["case_count"],
        "probe_count": len(rows),
        "F_S_C_repetitions": 3,
        "all_cases_replayed": len({row["case_id"] for row in rows})
        == manifest["case_count"],
        "all_checks_pass": all(row["all_checks_pass"] for row in rows),
        "rows": rows,
        "policy_updates": 0,
        "optimizer_steps": 0,
        "checkpoint_005_created": False,
    }
    write_json(output / "post_switch_validation.json", summary)
    print(
        json.dumps(
            {
                "production_basis": summary["production_basis"],
                "probe_count": summary["probe_count"],
                "all_checks_pass": summary["all_checks_pass"],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
