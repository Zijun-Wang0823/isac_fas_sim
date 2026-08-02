from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from diagnostics.layer1_updates_003_004_continuation import atomic_write_json
from diagnostics.stage2_v11_actual_hbf_authority import DEFAULT_RUN_DIR


ROOT = Path(__file__).resolve().parents[1]
RELEASES = ROOT / "docs" / "releases"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_named_files(
    *, root: Path, expected: dict[str, str], category: str
) -> list[dict[str, Any]]:
    rows = []
    for name, expected_hash in expected.items():
        path = root / name
        actual_hash = _sha256(path) if path.is_file() else None
        rows.append(
            {
                "category": category,
                "path": str(path.resolve()),
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
                "matches": actual_hash == expected_hash,
            }
        )
    return rows


def verify(run_dir: Path = DEFAULT_RUN_DIR) -> dict[str, Any]:
    before_path = run_dir / "protected_before.json"
    before = json.loads(before_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for category in ("checkpoint_011", "old_v8_update_012"):
        entry = before[category]
        rows.extend(
            _verify_named_files(
                root=Path(entry["directory"]),
                expected=entry["file_hashes"],
                category=category,
            )
        )
    for category in (
        "step47_artifacts",
        "d2_artifacts",
        "v9_fasttrack_artifacts",
        "v10_closeout_artifacts",
    ):
        rows.extend(
            _verify_named_files(
                root=RELEASES,
                expected=before[category],
                category=category,
            )
        )
    prospective_roots = sorted(
        ROOT.glob(
            "runs/layer1_continuous_16rf/*v9*fasttrack*/prospective_bundles"
        )
    )
    selected_root = next(
        (
            root
            for root in prospective_roots
            if all((root / name).is_file() for name in before["v9_prospective_bundles"])
        ),
        None,
    )
    if selected_root is None:
        raise FileNotFoundError("protected v9 prospective bundle root not found")
    rows.extend(
        _verify_named_files(
            root=selected_root,
            expected=before["v9_prospective_bundles"],
            category="v9_prospective_bundles",
        )
    )
    all_match = bool(rows and all(row["matches"] for row in rows))
    audit = {
        "schema_version": "stage2_v11_protected_sources_after_audit_v1",
        "protected_before": str(before_path.resolve()),
        "checked_file_count": len(rows),
        "rows": rows,
        "all_checks_pass": all_match,
    }
    atomic_write_json(run_dir / "protected_after_audit.json", audit)
    if not all_match:
        failed = [row["path"] for row in rows if not row["matches"]]
        raise RuntimeError(f"FAIL_V11_PROVENANCE: protected files changed: {failed}")
    atomic_write_json(run_dir / "protected_after.json", before)
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = verify(args.run_dir.resolve())
    print(json.dumps({"protected_sources_passed": result["all_checks_pass"]}))


if __name__ == "__main__":
    main()
