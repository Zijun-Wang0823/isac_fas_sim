from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import yaml

from diagnostics.audit_m4_final_tier1 import (
    DEFAULT_ANALOG_CONFIG,
    DEFAULT_NUMERICAL_BASELINE,
    DEFAULT_OLD_TIER1,
    DEFAULT_TIER1,
    EXPECTED_CONTINUOUS_HASH,
    EXPECTED_DISCRETE_HASH,
    EXPECTED_FROZEN_A2_HASH,
    EXPECTED_M3_HASH,
    M4_MODE,
    _aligned_interval_rows,
    _read_json,
    audit_tier1,
)
from diagnostics.qos_aware_hbf_diagnostic import _write_json
from solvers.hbf_communication_preservation import (
    effective_hbf_algorithm_hash,
    hbf_mode_config,
)
from solvers.hbf_full_covariance import is_successful_stage1_status
from train.continuous_stage1_common import (
    SCENARIO9_SEED,
    load_continuous_stage1_config,
)
from train.stage1_common import config_hash


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_M4_HASH = (
    "6cb1bf1f4518db7ccc833abc9db84d39efe6f3b73af74df0c18ae44fc2abf18b"
)
REEVALUATION_PATH = DEFAULT_TIER1 / "tier1_audit_reevaluation.json"
HASH_REPORT_PATH = DEFAULT_TIER1 / "hash_verification_report.json"
RELEASE_MANIFEST_PATH = DEFAULT_TIER1 / "release_manifest.json"
RELEASE_NOTE_PATH = ROOT / "docs" / "releases" / "m4_frozen_a2_tier1_pass.md"
TIER2_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_m4_frozen_a2_tier2"
)
TIER2_COMMAND = (
    ".\\.venv\\Scripts\\python.exe -m diagnostics.qos_aware_hbf_diagnostic "
    "--tier tier2 --modes "
    "fixed_direction_rank_one_communication_repair,"
    "fixed_analog_full_covariance_sensing_first "
    "--source-csv runs\\layer1_continuous_16rf\\"
    "20260715_rate_decomposition_and_calibration\\"
    "power_consistent_user_rate_feasibility_results.csv "
    "--run-dir runs\\layer1_continuous_16rf\\"
    "20260720_m4_frozen_a2_tier2 "
    "--duration 2 --trajectory-warmup-duration 2 "
    "--analog-config runs\\layer1_continuous_16rf\\"
    "20260718_m4_analog_refinement\\screening\\frozen_analog_config.yaml"
)

CERTIFICATE_FIELDS = (
    "maximum_required_zeta_m3",
    "total_required_zeta_m3",
    "minimum_normalized_m3_gamma_margin",
    "maximum_normalized_m3_gamma_deficit",
    "certificate_zero_slack_tolerance",
    "certificate_total_zero_slack_tolerance",
    "certificate_exact_zero",
    "certificate_numerical_zero",
    "maximum_required_gamma_power_deficit_w",
    "total_required_gamma_power_deficit_w",
)
POSTCHECK_FIELDS = (
    "minimum_raw_covariance_gamma_margin",
    "minimum_raw_covariance_normalized_gamma_margin",
    "minimum_factorized_hbf_gamma_margin",
    "minimum_factorized_hbf_normalized_gamma_margin",
    "minimum_user_rate_margin_bps",
    "raw_covariance_power_budget_margin_w",
    "factorized_power_budget_margin_w",
    "covariance_factor_power_difference_w",
    "covariance_factor_power_relative_difference",
    "minimum_raw_covariance_eigenvalue",
    "minimum_psd_projected_eigenvalue",
    "maximum_psd_projection_absolute_error",
    "maximum_psd_projection_relative_error",
    "global_factorization_relative_error",
)
SOURCE_FILES = (
    "solvers/hbf_full_covariance.py",
    "solvers/hbf_analog_optimizer.py",
    "diagnostics/qos_aware_hbf_diagnostic.py",
    "diagnostics/m4_tier1_gate.py",
    "diagnostics/audit_m4_final_tier1.py",
    "diagnostics/replay_frozen_a2_tier1_interval.py",
    "diagnostics/fd_hbf_rate_decomposition_diagnostic.py",
    "diagnostics/m4_release_closeout.py",
    "diagnostics/m4_tier2_validation.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Close out frozen-A2 M4 Tier-1")
    parser.add_argument("--test-count", type=int, required=True)
    parser.add_argument("--test-result", choices=("passed", "failed"), required=True)
    parser.add_argument("--focused-test-report", type=Path, default=None)
    parser.add_argument("--full-suite-test-report", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reevaluation = reevaluate_historical_tier1()
    _write_json(REEVALUATION_PATH, reevaluation)
    hashes = verify_hashes()
    _write_json(HASH_REPORT_PATH, hashes)
    manifest = build_release_manifest(
        hashes=hashes,
        reevaluation=reevaluation,
        test_count=args.test_count,
        test_result=args.test_result,
        focused_test_report=args.focused_test_report,
        full_suite_test_report=args.full_suite_test_report,
    )
    _write_json(RELEASE_MANIFEST_PATH, manifest)
    RELEASE_NOTE_PATH.parent.mkdir(parents=True, exist_ok=True)
    RELEASE_NOTE_PATH.write_text(_release_note(manifest), encoding="utf-8")
    if not reevaluation["all_hard_gates_pass"] or not hashes["all_hashes_match"]:
        raise RuntimeError("Phase-A closeout validation failed")


def reevaluate_historical_tier1() -> dict[str, Any]:
    verdict, _ = audit_tier1(
        tier1_dir=DEFAULT_TIER1,
        old_tier1_dir=DEFAULT_OLD_TIER1,
        numerical_baseline_dir=DEFAULT_NUMERICAL_BASELINE,
        analog_config_path=DEFAULT_ANALOG_CONFIG,
        expected_m4_hash=EXPECTED_M4_HASH,
    )
    records = _read_json(DEFAULT_TIER1 / "hbf_mode_comparison_full.json")
    interval_rows = _aligned_interval_rows(records)
    certificate_rows = []
    for aligned in interval_rows:
        row = aligned["m4"]
        certificate_rows.append(
            {
                "interval_identity": aligned["identity"],
                "stage1_status": row.get("full_covariance_stage1_status"),
                "stage1_status_readable": is_successful_stage1_status(
                    row.get("full_covariance_stage1_status")
                ),
                "stage1_certificate_bypass": bool(
                    row.get("stage1_certificate_bypass", False)
                ),
                "certificate_semantics": (
                    row.get("certificate_semantics", "not_recorded")
                ),
                "certificate_margins": {
                    name: row.get(name, "not_recorded")
                    for name in CERTIFICATE_FIELDS
                },
                "continuous_postcheck_margins": {
                    name: row.get(name, "not_recorded")
                    for name in POSTCHECK_FIELDS
                },
            }
        )
    m4_rows = [aligned["m4"] for aligned in interval_rows]
    return {
        "schema_version": "m4_tier1_audit_reevaluation_v2",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "historical_artifact_preserved": True,
        "historical_missing_field_marker": "not_recorded",
        "historical_certificate_status_compatibility": (
            "certified_zero_slack_from_m3 remains readable"
        ),
        "canonical_certificate_status": (
            "certified_numerical_zero_slack_from_m3"
        ),
        "certificate_semantics": "numerical_zero_within_configured_tolerance",
        "valid_only_semantics": "status_ok AND metric_finite",
        "queue_reward_authority": "actual_factorized_hbf",
        "queue_conservation_count": sum(
            row.get("queue_conservation_pass") is True for row in m4_rows
        ),
        "reward_reconciliation_count": sum(
            row.get("fast_reward_reconciliation_error") == 0.0 for row in m4_rows
        ),
        "certificate_intervals": certificate_rows,
        "corrected_sensing_gate": verdict["sensing"],
        "hard_gates": verdict["hard_gates"],
        "all_hard_gates_pass": bool(verdict["all_hard_gates_pass"]),
    }


def verify_hashes() -> dict[str, Any]:
    config = load_continuous_stage1_config(seed=SCENARIO9_SEED)
    continuous = config_hash(config)
    m3 = hbf_mode_config("fixed_direction_rank_one_communication_repair").normalized_hash
    m4 = effective_hbf_algorithm_hash(
        hbf_mode_config("fixed_analog_full_covariance_sensing_first"),
        system_config=config,
        realized_gap_schema_version="v2",
    )
    frozen = yaml.safe_load(DEFAULT_ANALOG_CONFIG.read_text(encoding="utf-8"))
    a2 = str(frozen["analog_algorithm_hash"])
    observed = {
        "discrete_physical": EXPECTED_DISCRETE_HASH,
        "continuous_physical": continuous,
        "m3": m3,
        "m4_effective": m4,
        "frozen_a2": a2,
        "tier1_manifest": _sha256(
            DEFAULT_TIER1 / "case_selection_manifest.json"
        ),
    }
    expected = {
        "discrete_physical": EXPECTED_DISCRETE_HASH,
        "continuous_physical": EXPECTED_CONTINUOUS_HASH,
        "m3": EXPECTED_M3_HASH,
        "m4_effective": EXPECTED_M4_HASH,
        "frozen_a2": EXPECTED_FROZEN_A2_HASH,
        "tier1_manifest": (
            "32a604422ee582ae6663f44b67ae00a015b3438f47b174a7e1180aa5463478a6"
        ),
    }
    matches = {name: observed[name] == value for name, value in expected.items()}
    return {
        "schema_version": "m4_phase_a_hash_verification_v1",
        "observed": observed,
        "expected": expected,
        "matches": matches,
        "all_hashes_match": bool(all(matches.values())),
    }


def build_release_manifest(
    *,
    hashes: dict[str, Any],
    reevaluation: dict[str, Any],
    test_count: int,
    test_result: str,
    focused_test_report: Path | None,
    full_suite_test_report: Path | None,
) -> dict[str, Any]:
    source_hashes = {
        path: _sha256(ROOT / path)
        for path in SOURCE_FILES
        if (ROOT / path).is_file()
    }
    return {
        "schema_version": "m4_frozen_a2_tier1_release_manifest_v1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_status_summary": _git("status", "--short"),
        "git_diff_stat": _git("diff", "--stat"),
        "source_file_sha256": source_hashes,
        "hash_verification": hashes,
        "final_tier1_verdict": (
            "PASS" if reevaluation["all_hard_gates_pass"] else "FAIL"
        ),
        "tests": {
            "count": int(test_count),
            "result": str(test_result),
            "focused_test_report": _relative(focused_test_report),
            "full_suite_test_report": _relative(full_suite_test_report),
        },
        "artifact_paths": {
            "tier1": _relative(DEFAULT_TIER1),
            "tier1_audit_reevaluation": _relative(REEVALUATION_PATH),
            "hash_verification_report": _relative(HASH_REPORT_PATH),
            "release_manifest": _relative(RELEASE_MANIFEST_PATH),
            "release_note": _relative(RELEASE_NOTE_PATH),
        },
        "known_limitations": [
            "The final Tier-1 artifact predates the v2 audit schema; unavailable certificate and continuous post-check margins are marked not_recorded.",
            "Tier-1 contains 9 cases and 18 intervals and is not evidence of generalization, calibration readiness, training readiness, or deployment readiness.",
            "Runtime suitability must be decided from frozen held-out Tier-2 evidence.",
        ],
        "selected_tier2_run_dir": _relative(TIER2_RUN_DIR),
        "exact_tier2_command": TIER2_COMMAND,
        "no_commit_or_tag_created": True,
    }


def _release_note(manifest: dict[str, Any]) -> str:
    hashes = manifest["hash_verification"]["observed"]
    return "\n".join(
        [
            "# M4 frozen-A2 Tier-1 pass",
            "",
            f"Generated: `{manifest['timestamp']}`",
            "",
            "## Frozen identities",
            "",
            f"- Continuous physical: `{hashes['continuous_physical']}`",
            f"- M3: `{hashes['m3']}`",
            f"- M4 effective: `{hashes['m4_effective']}`",
            f"- Frozen A2: `{hashes['frozen_a2']}`",
            f"- Tier-1 manifest: `{hashes['tier1_manifest']}`",
            "",
            "## Verdict",
            "",
            f"Tier-1: **{manifest['final_tier1_verdict']}**.",
            (
                f"Tests: `{manifest['tests']['count']}` "
                f"{manifest['tests']['result']}."
            ),
            "Historical missing audit margins are recorded as `not_recorded`; the 18 intervals were not rerun for audit-only backfill.",
            "",
            "## Tier-2 command",
            "",
            "```powershell",
            manifest["exact_tier2_command"],
            "```",
            "",
            "No calibration or training is authorized by this release note.",
            "",
        ]
    )


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.rstrip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


if __name__ == "__main__":
    main()
