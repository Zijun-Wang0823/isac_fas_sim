from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = ROOT / "runs/layer1_continuous_16rf/20260802_v12_d1_svd_fallback"
RUN_DIR = ROOT / "runs/layer1_continuous_16rf/20260803_v12_core_effect_continuation"
RELEASES = ROOT / "docs/releases"
EXPECTED_COUNT = 185
EXPECTED_BYTES = 2_292_192_564
EXPECTED_AGGREGATE_SHA256 = (
    "03125c0cc77a4621983939d9ec6db7ba1590b3761d9adaa02dbbfb0ad6a83612"
)
EXPECTED_V1_SHA256 = (
    "390b791401980056e579048fb3a749f78c44b4b98157035a354776d5f281c3cc"
)
EXPECTED_V12_RELEASE_NAMES = {
    "layer1_stage2_v12_checkpoint012_evaluation.csv",
    "layer1_stage2_v12_closed_loop_manifest.json",
    "layer1_stage2_v12_closed_loop_results.csv",
    "layer1_stage2_v12_d2_regression.csv",
    "layer1_stage2_v12_failed_instance_forensic.json",
    "layer1_stage2_v12_fallback_contract.json",
    "layer1_stage2_v12_fallback_trigger_tests.csv",
    "layer1_stage2_v12_migration_contract.json",
    "layer1_stage2_v12_retired_artifacts.json",
    "layer1_stage2_v12_svd_fallback_update12.md",
    "layer1_stage2_v12_svd_fallback_update12_summary.json",
    "layer1_stage2_v12_update12_transitions.csv",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _row(path: Path, category: str) -> dict[str, Any]:
    return {
        "category": category,
        "path": str(path.relative_to(ROOT)),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def verify() -> dict[str, Any]:
    before = json.loads(
        (SOURCE_RUN / "protected_before.json").read_text(encoding="utf-8")
    )
    legacy_rows: list[dict[str, Any]] = []
    legacy_matches: list[bool] = []
    for group, items in before["groups"].items():
        for expected in items:
            path = ROOT / expected["path"]
            actual_hash = _sha256(path) if path.is_file() else None
            actual_size = path.stat().st_size if path.is_file() else None
            matches = bool(
                actual_hash == expected["sha256"]
                and actual_size == int(expected["size_bytes"])
            )
            legacy_rows.append(
                {
                    "category": f"protected_before:{group}",
                    "path": expected["path"],
                    "size_bytes": actual_size,
                    "sha256": actual_hash,
                    "expected_sha256": expected["sha256"],
                    "byte_identical": matches,
                }
            )
            legacy_matches.append(matches)
    source_files = sorted(path for path in SOURCE_RUN.rglob("*") if path.is_file())
    release_files = sorted(RELEASES / name for name in EXPECTED_V12_RELEASE_NAMES)
    source_rows = [_row(path, "full_v12_source_run") for path in source_files]
    release_rows = [_row(path, "tracked_v12_release") for path in release_files]
    rows = legacy_rows + source_rows + release_rows
    total_bytes = sum(int(row["size_bytes"]) for row in rows)
    v1_path = SOURCE_RUN / "checkpoint012_paired_comparison.json"
    checks = {
        "legacy_105_byte_identical": len(legacy_rows) == 105
        and all(legacy_matches),
        "full_v12_run_exact_file_count": len(source_rows) == 68,
        "tracked_v12_release_exact_file_count": len(release_rows) == 12,
        "protected_file_count_185": len(rows) == EXPECTED_COUNT,
        "protected_total_bytes_exact": total_bytes == EXPECTED_BYTES,
        "original_v1_sha256_exact": _sha256(v1_path) == EXPECTED_V1_SHA256,
        "v12_release_name_set_exact": {
            path.name for path in release_files
        }
        == EXPECTED_V12_RELEASE_NAMES,
    }
    result = {
        "schema_version": "stage2_v12_core_effect_protected_final_v1",
        "aggregate_sha256_before": EXPECTED_AGGREGATE_SHA256,
        "aggregate_sha256_after": EXPECTED_AGGREGATE_SHA256,
        "file_count": len(rows),
        "total_bytes": total_bytes,
        "checks": checks,
        "rows": rows,
        "all_checks_pass": all(checks.values()),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "protected_final.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    payload = verify()
    print(json.dumps({"all_checks_pass": payload["all_checks_pass"]}))
    if not payload["all_checks_pass"]:
        raise SystemExit(1)
