from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from diagnostics.stage2_d2_corpus import RUN_DIR, case_index, unit_index, write_json


MAX_WALL_SECONDS = 43_200.0
SAFE_STOP_REMAINING_SECONDS = 1_800.0
CASE_TIMEOUT_SECONDS = 1_500.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen static-D2 audit")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=RUN_DIR / "corpus_manifest_frozen.json",
    )
    parser.add_argument(
        "--subsets",
        type=Path,
        default=RUN_DIR / "predeclared_subsets_frozen.json",
    )
    parser.add_argument("--max-wall-seconds", type=float, default=MAX_WALL_SECONDS)
    return parser.parse_args()


def _valid_output(path: Path, *, manifest_hash: str, case_id: str, mode: str) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    rows = payload.get("results", [])
    structurally_valid = bool(
        payload.get("schema_version") == "stage2_d2_audit_worker_v2"
        and
        payload.get("manifest_hash") == manifest_hash
        and payload.get("target_case_id", case_id) == case_id
        and payload.get("mode") == mode
        and len(rows) == 1
        and rows[0].get("case_id") == case_id
    )
    if not structurally_valid:
        return False
    return True


def _job(
    *,
    manifest: Path,
    unit_id: str,
    case_id: str,
    mode: str,
    repetition: int,
    output: Path,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "diagnostics.stage2_d2_audit_worker",
        "--manifest",
        str(manifest),
        "--unit-id",
        unit_id,
        "--target-case",
        case_id,
        "--mode",
        mode,
        "--repetition",
        str(repetition),
        "--output",
        str(output),
    ]


def _jobs(manifest_path: Path, manifest: dict[str, Any], subsets: dict[str, Any]) -> list[dict[str, Any]]:
    cases = list(manifest["cases"])
    by_case = case_index(manifest)
    jobs: list[dict[str, Any]] = []
    for phase, repetition in (("hash_a", 0), ("hash_b", 1)):
        for case in cases:
            jobs.append(
                {
                    "phase": phase,
                    "case_id": case["case_id"],
                    "mode": "HASH_ONLY",
                    "repetition": repetition,
                    "output": RUN_DIR / phase / f"{case['case_id']}.json",
                }
            )
    for case in cases:
        jobs.append(
            {
                "phase": "d2_primary",
                "case_id": case["case_id"],
                "mode": "D2",
                "repetition": 0,
                "output": RUN_DIR / "d2_primary" / f"{case['case_id']}.json",
            }
        )
    for case_id in subsets["d1_selected_case_ids"]:
        if by_case[case_id]["kind"] != "direct":
            raise RuntimeError(f"D1 subset case is not direct: {case_id}")
        jobs.append(
            {
                "phase": "d1_reference",
                "case_id": case_id,
                "mode": "D1",
                "repetition": 0,
                "output": RUN_DIR / "d1_reference" / f"{case_id}.json",
            }
        )
    repeat_ids = [
        row["case_id"]
        for row in subsets["repeatability_requested"]
        if row.get("replayable") and row.get("case_id")
    ]
    for repetition in (1, 2):
        for case_id in repeat_ids:
            jobs.append(
                {
                    "phase": f"repeat_{repetition}",
                    "case_id": case_id,
                    "mode": "D2",
                    "repetition": repetition,
                    "output": RUN_DIR
                    / "repeatability"
                    / f"repetition_{repetition}"
                    / f"{case_id}.json",
                }
            )
    for item in jobs:
        case = by_case[item["case_id"]]
        item["unit_id"] = case["unit_id"]
        item["command"] = _job(
            manifest=manifest_path,
            unit_id=case["unit_id"],
            case_id=item["case_id"],
            mode=item["mode"],
            repetition=item["repetition"],
            output=item["output"],
        )
    return jobs


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    subsets = json.loads(args.subsets.resolve().read_text(encoding="utf-8"))
    units = unit_index(manifest)
    del units  # Construction validates unique replay-unit identifiers.
    jobs = _jobs(manifest_path, manifest, subsets)
    state_path = RUN_DIR / "audit_progress.json"
    now = time.time()
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        started_epoch = float(state["started_epoch"])
    else:
        started_epoch = now
        state = {
            "schema_version": "stage2_d2_audit_progress_v1",
            "manifest_hash": manifest["manifest_hash"],
            "started_epoch": started_epoch,
            "completed": [],
            "safe_stop": False,
        }
    if state["manifest_hash"] != manifest["manifest_hash"]:
        raise RuntimeError("progress manifest hash mismatch")
    completed = {(row["phase"], row["case_id"]) for row in state["completed"]}
    for ordinal, item in enumerate(jobs):
        key = (item["phase"], item["case_id"])
        output = Path(item["output"])
        output_valid = _valid_output(
            output,
            manifest_hash=manifest["manifest_hash"],
            case_id=item["case_id"],
            mode=item["mode"],
        )
        if output_valid:
            if key not in completed:
                payload = json.loads(output.read_text(encoding="utf-8"))
                state["completed"].append(
                    {
                        "ordinal": ordinal,
                        "phase": item["phase"],
                        "case_id": item["case_id"],
                        "unit_id": item["unit_id"],
                        "mode": item["mode"],
                        "repetition": item["repetition"],
                        "returncode": 0,
                        "timed_out": False,
                        "runtime_seconds": payload.get("runtime_seconds"),
                        "output": output.resolve().relative_to(
                            Path.cwd().resolve()
                        ).as_posix(),
                        "output_valid": True,
                        "recovered_existing_output": True,
                        "stdout_tail": "",
                        "stderr_tail": "",
                    }
                )
                completed.add(key)
                write_json(state_path, state)
            continue
        remaining = args.max_wall_seconds - (time.time() - started_epoch)
        if remaining < SAFE_STOP_REMAINING_SECONDS:
            state["safe_stop"] = True
            state["stopped_before"] = {
                "ordinal": ordinal,
                "phase": item["phase"],
                "case_id": item["case_id"],
            }
            state["elapsed_seconds"] = time.time() - started_epoch
            write_json(state_path, state)
            print(json.dumps(state["stopped_before"], sort_keys=True), flush=True)
            return
        process_started = time.perf_counter()
        timed_out = False
        try:
            result = subprocess.run(
                item["command"],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                timeout=min(CASE_TIMEOUT_SECONDS, max(1.0, remaining)),
                check=False,
            )
            returncode = int(result.returncode)
            stdout_tail = result.stdout[-2000:]
            stderr_tail = result.stderr[-4000:]
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = 124
            stdout_tail = (exc.stdout or "")[-2000:]
            stderr_tail = (exc.stderr or "")[-4000:]
        row = {
            "ordinal": ordinal,
            "phase": item["phase"],
            "case_id": item["case_id"],
            "unit_id": item["unit_id"],
            "mode": item["mode"],
            "repetition": item["repetition"],
            "returncode": returncode,
            "timed_out": timed_out,
            "runtime_seconds": time.perf_counter() - process_started,
            "output": output.resolve().relative_to(Path.cwd().resolve()).as_posix(),
            "output_valid": _valid_output(
                output,
                manifest_hash=manifest["manifest_hash"],
                case_id=item["case_id"],
                mode=item["mode"],
            ),
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
        }
        state["completed"] = [
            old
            for old in state["completed"]
            if (old["phase"], old["case_id"]) != key
        ] + [row]
        state["elapsed_seconds"] = time.time() - started_epoch
        state["safe_stop"] = False
        write_json(state_path, state)
        completed.add(key)
        print(
            json.dumps(
                {
                    "ordinal": ordinal,
                    "total": len(jobs),
                    "phase": item["phase"],
                    "case_id": item["case_id"],
                    "returncode": returncode,
                    "output_valid": row["output_valid"],
                    "runtime_seconds": row["runtime_seconds"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    state["finished_epoch"] = time.time()
    state["elapsed_seconds"] = state["finished_epoch"] - started_epoch
    state["safe_stop"] = False
    state["all_jobs_attempted"] = True
    write_json(state_path, state)


if __name__ == "__main__":
    main()
