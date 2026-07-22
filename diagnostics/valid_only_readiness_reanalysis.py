from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from diagnostics.broader_no_update_placement_audit import (
    OFFSETS,
    PLACEMENTS,
    validity_separated_signal_analysis,
)
from diagnostics.replay_failed_hbf_intervals import write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_broader_normalized_reward_sensitivity_audit"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_failed_interval_repair"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reanalyze historical placement signal using valid actions only"
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tie-relative-tolerance", type=float, default=1.0e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = reanalyze(
        args.source_dir.resolve(),
        args.output_dir.resolve(),
        tie_relative_tolerance=args.tie_relative_tolerance,
    )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


def reanalyze(
    source_dir: Path,
    output_dir: Path,
    *,
    tie_relative_tolerance: float,
) -> dict[str, Any]:
    source_csv = source_dir / "reward_sensitivity_per_top_action.csv"
    source_verdict_path = source_dir / "training_readiness_verdict.json"
    source_provenance_path = source_dir / "hash_schema_provenance.json"
    rows = load_top_action_rows(source_csv)
    analysis = validity_separated_signal_analysis(
        rows,
        OFFSETS,
        PLACEMENTS,
        tie_relative_tolerance=tie_relative_tolerance,
    )
    source_verdict = json.loads(source_verdict_path.read_text(encoding="utf-8"))
    provenance = json.loads(source_provenance_path.read_text(encoding="utf-8"))
    analysis.update(
        {
            "schema_version": "historical_valid_only_readiness_reanalysis_v1",
            "source_run_dir": str(source_dir),
            "source_top_action_csv": str(source_csv),
            "source_top_action_count": len(rows),
            "source_verdict": source_verdict,
            "corrected_historical_readiness_verdict": (
                "PASS_PLACEMENT_SIGNAL_READY"
                if analysis["numerical_validity_gate_pass"]
                else "FAIL_NUMERICAL_OR_FEASIBILITY"
            ),
            "historical_numerical_verdict_unchanged": (
                not analysis["numerical_validity_gate_pass"]
                and source_verdict.get("verdict")
                == "FAIL_NUMERICAL_OR_FEASIBILITY"
            ),
            "one_update_policy_smoke_authorized": False,
            "full_36_action_rerun_performed": False,
            "hash_schema_provenance": provenance,
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "analyzer_valid_only_reanalysis.json", analysis)
    (output_dir / "analyzer_valid_only_reanalysis.md").write_text(
        render_markdown(analysis), encoding="utf-8"
    )
    return analysis


def load_top_action_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    parsed: list[dict[str, Any]] = []
    for row in rows:
        parsed.append(
            {
                **row,
                "offset": int(row["offset"]),
                "all_fast_valid": parse_bool(row["all_fast_valid"]),
                "any_fallback": parse_bool(row["any_fallback"]),
                "wallclock_current_normalized_sensing_utility": float(
                    row["wallclock_current_normalized_sensing_utility"]
                ),
                "top_reward": float(row["top_reward"]),
            }
        )
    return parsed


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"not a serialized boolean: {value!r}")
    return normalized == "true"


def render_markdown(result: dict[str, Any]) -> str:
    failed = result["failed_actions_excluded_from_signal_analysis"]
    failed_text = ", ".join(
        f"offset {row['offset']} / {row['placement_name']}" for row in failed
    )
    return f"""# Valid-Only Historical Readiness Reanalysis

- Corrected historical verdict: `{result['corrected_historical_readiness_verdict']}`
- Numerical gate uses all 36 actions: `{result['numerical_validity_gate_pass']}`
- Failed actions excluded only from signal metrics: {failed_text}
- Complete valid six-placement offsets: {result['valid_only_signal_metrics']['included_offsets']}
- Complete formal-three offsets: {result['formal_placement_signal_metrics']['included_offsets']}
- Complete audit-only-three offsets: {result['audit_only_extreme_placement_signal_metrics']['included_offsets']}
- Valid six-placement offset count: {result['valid_complete_six_offset_count']}
- Valid formal-three offset count: {result['valid_formal_three_offset_count']}
- Valid audit-only-three offset count: {result['valid_audit_three_offset_count']}
- Current-utility all-action span summary: `{json.dumps(result['current_utility_span_all_actions'], sort_keys=True)}`
- Current-utility valid-only span summary: `{json.dumps(result['current_utility_span_valid_only'], sort_keys=True)}`
- Current-utility formal-only span summary: `{json.dumps(result['current_utility_span_formal_only'], sort_keys=True)}`
- Current-utility audit-only span summary: `{json.dumps(result['current_utility_span_audit_only'], sort_keys=True)}`
- Top-reward all-action span summary: `{json.dumps(result['top_reward_span_all_actions'], sort_keys=True)}`
- Top-reward valid-only span summary: `{json.dumps(result['top_reward_span_valid_only'], sort_keys=True)}`
- Top-reward formal-only span summary: `{json.dumps(result['top_reward_span_formal_only'], sort_keys=True)}`
- Top-reward audit-only span summary: `{json.dumps(result['top_reward_span_audit_only'], sort_keys=True)}`
- One-update policy smoke authorized: `{result['one_update_policy_smoke_authorized']}`
- Full 36-action rerun performed: `{result['full_36_action_rerun_performed']}`
"""


if __name__ == "__main__":
    main()
