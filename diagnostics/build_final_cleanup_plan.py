from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FINAL_TIER1 = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260719_m4_stage1_final_tier1"
    / "tier1"
)
REPLAY_ROOT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260719_m4_stage1_final_replays"
)
AUTHORITATIVE_PATHS = [
    "runs/layer1_continuous_16rf/20260716_m4_completion_retry2/tier1",
    "runs/layer1_continuous_16rf/20260716_m4_numerical_fix_tier1/tier1",
    "runs/layer1_continuous_16rf/20260718_m4_analog_refinement/screening",
    "runs/layer1_continuous_16rf/20260718_m4_analog_refinement_tier1/tier1",
    "runs/layer1_continuous_16rf/20260719_m4_stage1_final_tier1/tier1",
    "runs/layer1_continuous_16rf/20260719_m4_stage1_final_replays",
    "tests/fixtures",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or report final cleanup")
    parser.add_argument("--report-execution", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan_path = FINAL_TIER1 / "cleanup_plan.json"
    if args.report_execution:
        report_execution(plan_path)
    else:
        build_plan(plan_path)


def build_plan(plan_path: Path) -> None:
    candidates: list[dict[str, Any]] = []
    excluded_roots = {".git", ".venv", "runs"}
    for path in ROOT.rglob("__pycache__"):
        relative = path.relative_to(ROOT)
        if relative.parts and relative.parts[0] in excluded_roots:
            continue
        candidates.append(
            _candidate(
                path,
                category="python_cache",
                reason="Python bytecode cache; source files are retained",
                regeneration_command=(
                    r".\.venv\Scripts\python.exe -m pytest -q"
                ),
                retained_replacement=ROOT,
            )
        )
    pytest_cache = ROOT / ".pytest_cache"
    if pytest_cache.exists():
        candidates.append(
            _candidate(
                pytest_cache,
                category="pytest_cache",
                reason="pytest cache after the completed 378-test suite",
                regeneration_command=(
                    r".\.venv\Scripts\python.exe -m pytest -q"
                ),
                retained_replacement=ROOT / "tests",
            )
        )

    progress_replacements = {
        FINAL_TIER1 / "progress.json": FINAL_TIER1 / "hbf_mode_comparison_full.json",
        REPLAY_ROOT
        / "compact_left_0_0_1_1"
        / "comparison"
        / "progress.json": REPLAY_ROOT
        / "compact_left_0_0_1_1"
        / "comparison"
        / "hbf_mode_comparison_full.json",
        REPLAY_ROOT
        / "full_aperture_uniform_1_2_2_0"
        / "comparison"
        / "progress.json": REPLAY_ROOT
        / "full_aperture_uniform_1_2_2_0"
        / "comparison"
        / "hbf_mode_comparison_full.json",
        REPLAY_ROOT
        / "compact_center_0_3_4_0"
        / "comparison"
        / "progress.json": REPLAY_ROOT
        / "compact_center_0_3_4_0"
        / "comparison"
        / "hbf_mode_comparison_full.json",
    }
    for path, replacement in progress_replacements.items():
        if not path.exists():
            continue
        candidates.append(
            _candidate(
                path,
                category="superseded_progress_snapshot",
                reason=(
                    "Per-case progress snapshot duplicated by the completed full JSON"
                ),
                regeneration_command=(
                    "rerun the exact command recorded in the final Tier-1 report"
                ),
                retained_replacement=replacement,
            )
        )

    candidates.sort(key=lambda row: (row["category"], -row["size_bytes"], row["path"]))
    plan = {
        "schema_version": "final_task_cleanup_plan_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "workspace_root": str(ROOT),
        "policy": "whitelist_only_dry_run_before_execution",
        "authoritative_retained_paths": [str(ROOT / path) for path in AUTHORITATIVE_PATHS],
        "candidates": candidates,
        "total_candidate_count": len(candidates),
        "total_reclaimable_bytes": int(sum(row["size_bytes"] for row in candidates if row["delete_approved"])),
        "all_retained_replacements_exist": all(
            row["retained_replacement_exists"] for row in candidates
        ),
        "all_approved_candidates_unreferenced": all(
            not row["exact_reference_matches"]
            for row in candidates
            if row["delete_approved"]
        ),
    }
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    dry_run_path = plan_path.with_name("cleanup_dry_run.txt")
    lines = [
        "FINAL TASK CLEANUP DRY RUN",
        f"candidate_count={plan['total_candidate_count']}",
        f"reclaimable_bytes={plan['total_reclaimable_bytes']}",
        "",
        "category | size_bytes | approved | path | retained_replacement",
    ]
    lines.extend(
        " | ".join(
            (
                row["category"],
                str(row["size_bytes"]),
                str(row["delete_approved"]).lower(),
                row["path"],
                row["retained_replacement"],
            )
        )
        for row in candidates
    )
    dry_run_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(dry_run_path)
    print(
        json.dumps(
            {
                "candidate_count": plan["total_candidate_count"],
                "reclaimable_bytes": plan["total_reclaimable_bytes"],
                "replacements_exist": plan["all_retained_replacements_exist"],
                "approved_candidates_unreferenced": plan[
                    "all_approved_candidates_unreferenced"
                ],
            },
            indent=2,
        )
    )


def report_execution(plan_path: Path) -> None:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    deleted = []
    skipped = []
    retained = []
    reclaimed = 0
    for row in plan["candidates"]:
        exists = Path(row["path"]).exists()
        if row["delete_approved"] and not exists:
            deleted.append(row["path"])
            reclaimed += int(row["size_bytes"])
        elif row["delete_approved"]:
            skipped.append(
                {"path": row["path"], "reason": "approved candidate still exists"}
            )
        else:
            retained.append(row["path"])
    report = {
        "schema_version": "final_task_cleanup_execution_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_path": str(plan_path),
        "deleted_paths": deleted,
        "reclaimed_bytes": reclaimed,
        "retained_paths": retained + plan["authoritative_retained_paths"],
        "skipped_paths": skipped,
        "all_approved_candidates_deleted": not skipped,
    }
    report_path = plan_path.with_name("cleanup_execution_report.json")
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    markdown = [
        "# Cleanup Execution Report",
        "",
        f"- Deleted paths: `{len(deleted)}`",
        f"- Reclaimed bytes: `{reclaimed}`",
        f"- Skipped approved paths: `{len(skipped)}`",
        "",
        "## Deleted",
        "",
        *(f"- `{path}`" for path in deleted),
        "",
        "## Retained Authoritative Artifacts",
        "",
        *(f"- `{path}`" for path in plan["authoritative_retained_paths"]),
        "",
    ]
    plan_path.with_name("cleanup_execution_report.md").write_text(
        "\n".join(markdown), encoding="utf-8"
    )
    print(report_path)
    print(json.dumps({"deleted": len(deleted), "reclaimed_bytes": reclaimed, "skipped": len(skipped)}, indent=2))


def _candidate(
    path: Path,
    *,
    category: str,
    reason: str,
    regeneration_command: str,
    retained_replacement: Path,
) -> dict[str, Any]:
    resolved = path.resolve()
    replacement = retained_replacement.resolve()
    references = _exact_references(resolved)
    replacement_exists = replacement.exists()
    return {
        "path": str(resolved),
        "size_bytes": _path_size(resolved),
        "last_write_time": datetime.fromtimestamp(
            resolved.stat().st_mtime, timezone.utc
        ).isoformat(),
        "category": category,
        "reason": reason,
        "regeneration_command": regeneration_command,
        "retained_replacement": str(replacement),
        "retained_replacement_exists": replacement_exists,
        "exact_reference_matches": references,
        "delete_approved": bool(replacement_exists and not references),
    }


def _path_size(path: Path) -> int:
    if path.is_file():
        return int(path.stat().st_size)
    return int(sum(item.stat().st_size for item in path.rglob("*") if item.is_file()))


def _exact_references(path: Path) -> list[str]:
    relative = path.relative_to(ROOT).as_posix()
    if path.name in {"__pycache__", ".pytest_cache"}:
        return []
    matches: list[str] = []
    roots = [ROOT / "README.md", ROOT / "docs", ROOT / "tests", ROOT / "diagnostics"]
    for root in roots:
        files = [root] if root.is_file() else list(root.rglob("*"))
        for candidate in files:
            if not candidate.is_file() or candidate.suffix.lower() not in {
                ".py",
                ".md",
                ".txt",
                ".yaml",
                ".yml",
                ".json",
            }:
                continue
            try:
                text = candidate.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if relative in text or str(path) in text:
                matches.append(str(candidate.relative_to(ROOT)))
    return sorted(set(matches))


if __name__ == "__main__":
    main()
