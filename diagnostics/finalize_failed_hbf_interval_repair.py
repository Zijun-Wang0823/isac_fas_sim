from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from diagnostics.replay_failed_hbf_intervals import write_json


ROOT = Path(__file__).resolve().parents[1]
REPAIR_ROOT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_failed_interval_repair"
)
SOURCE_ROOT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_broader_normalized_reward_sensitivity_audit"
)
CASES = {
    "failure_A": {
        "offset": 0,
        "placement_name": "alternating_left_right",
        "fast_interval_index": 1,
        "identity": "ae8eb73ec341b4a225b9711e6cce96e42bab9f9f322f800f1cadb6f7413db7e9",
    },
    "failure_B": {
        "offset": 2,
        "placement_name": "compact_right",
        "fast_interval_index": 0,
        "identity": "bc8c6508a4cfad7b54225cc368bf982f6f6f8bbef62df6718ed9553e78bd36f8",
    },
}
TARGETED_ACTIONS = (
    (0, "alternating_left_right"),
    (0, "compact_center"),
    (2, "compact_right"),
    (2, "compact_center"),
)
PROFILE_SETTINGS = {
    "cold_equilibrated_qdldl_v1": {
        "warm_start": False,
        "equilibrate_enable": True,
        "direct_solve_method": "qdldl",
        "chordal_decomposition_enable": True,
    },
    "cold_equilibrated_faer_v1": {
        "warm_start": False,
        "equilibrate_enable": True,
        "direct_solve_method": "faer",
        "chordal_decomposition_enable": True,
    },
    "cold_equilibrated_faer_no_chordal_v1": {
        "warm_start": False,
        "equilibrate_enable": True,
        "direct_solve_method": "faer",
        "chordal_decomposition_enable": False,
    },
    "cold_no_equilibration_faer_no_chordal_v1": {
        "warm_start": False,
        "equilibrate_enable": False,
        "direct_solve_method": "faer",
        "chordal_decomposition_enable": False,
    },
}


def main() -> None:
    analyzer = load_json(REPAIR_ROOT / "analyzer_valid_only_reanalysis.json")
    comparisons = [case_comparison(name, details) for name, details in CASES.items()]
    write_csv(REPAIR_ROOT / "baseline_vs_repaired.csv", comparisons)
    write_targeted_placeholders()
    provenance = build_provenance()
    write_json(REPAIR_ROOT / "hash_provenance.json", provenance)
    replay_manifest = build_replay_manifest(comparisons)
    write_json(REPAIR_ROOT / "replay_manifest.json", replay_manifest)
    write_exact_commands()
    write_focused_test_results()
    summary = build_summary(comparisons, analyzer, provenance, replay_manifest)
    write_json(REPAIR_ROOT / "failure_repair_summary.json", summary)
    (REPAIR_ROOT / "FAILURE_REPAIR_REPORT.md").write_text(
        render_report(summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def case_comparison(name: str, details: dict[str, Any]) -> dict[str, Any]:
    baseline_dir = REPAIR_ROOT / "baseline" / name
    repaired_dir = REPAIR_ROOT / "repaired" / name
    baseline = load_json(baseline_dir / "replay_result.json")
    repaired = load_json(repaired_dir / "replay_result.json")
    baseline_interval = baseline["historical_interval"]
    baseline_trace = baseline["solver_trace_summary"]
    repaired_trace = repaired["solver_trace_summary"]
    baseline_raw = np.load(
        baseline_dir / "raw_covariance_diagnostics.npz", allow_pickle=True
    )
    repaired_raw = np.load(
        repaired_dir / "raw_covariance_diagnostics.npz", allow_pickle=True
    )
    baseline_factor = np.load(
        baseline_dir / "factorization_diagnostics.npz", allow_pickle=True
    )
    repaired_factor = np.load(
        repaired_dir / "factorization_diagnostics.npz", allow_pickle=True
    )
    baseline_raw_power = scalar(baseline_raw, "raw_physical_power")
    repaired_raw_power = repaired.get("raw_covariance_power_w")
    return {
        "case": name,
        **details,
        "identity_asserted_before_hbf_solve": baseline[
            "identity_asserted_before_hbf_solve"
        ],
        "baseline_primary_solver_status": baseline_trace["primary_solver_status"],
        "baseline_primary_exception_type": baseline_trace[
            "primary_solver_exception_type"
        ],
        "baseline_fallback_status": baseline_trace["fallback_solver_status"],
        "baseline_fallback_returned": baseline_trace["fallback_returned"],
        "baseline_fallback_passed_all_postchecks": baseline_trace[
            "fallback_passed_all_postchecks"
        ],
        "baseline_final_status": "factorization_failed",
        "baseline_minimum_covariance_eigenvalue": float(
            np.nanmin(baseline_raw["minimum_eigenvalue_before_projection"])
        ),
        "baseline_negative_eigenvalue_mass": float(
            np.nansum(baseline_raw["negative_eigenvalue_mass"])
        ),
        "baseline_maximum_normalized_constraint_violation": scalar(
            baseline_raw, "maximum_constraint_violation"
        ),
        "baseline_raw_covariance_power_valid": baseline_interval[
            "raw_covariance_power_valid"
        ],
        "baseline_raw_covariance_power_w": baseline_raw_power,
        "baseline_factorized_hbf_power_valid": baseline_interval[
            "post_factorization_power_valid"
        ],
        "baseline_factorized_hbf_power_w": scalar(
            baseline_factor, "repair_power_after"
        ),
        "baseline_factorization_valid": baseline_interval["factorization_valid"],
        "baseline_gamma_fraction": baseline_interval[
            "factorized_hbf_gamma_fraction"
        ],
        "baseline_active_user_rate_fraction": baseline_interval[
            "active_user_rate_target_fraction"
        ],
        "baseline_sensing_utility_hbf": baseline_interval[
            "sensing_utility_hbf"
        ],
        "repaired_primary_solver_status": repaired_trace["primary_solver_status"],
        "repaired_primary_exception_type": repaired_trace[
            "primary_solver_exception_type"
        ],
        "repaired_fallback_status": repaired_trace["fallback_solver_status"],
        "repaired_fallback_returned": repaired_trace["fallback_returned"],
        "repaired_fallback_passed_raw_postchecks": repaired_trace[
            "fallback_passed_raw_postchecks"
        ],
        "repaired_raw_postcheck_failures": repaired_trace[
            "raw_candidate_postcheck_failures"
        ],
        "repaired_final_status": repaired["full_covariance_final_status"],
        "repaired_minimum_covariance_eigenvalue": float(
            np.nanmin(repaired_raw["minimum_eigenvalue_before_projection"])
        ),
        "repaired_negative_eigenvalue_mass": float(
            np.nansum(repaired_raw["negative_eigenvalue_mass"])
        ),
        "repaired_maximum_normalized_constraint_violation": scalar(
            repaired_raw, "maximum_constraint_violation"
        ),
        "repaired_raw_covariance_power_valid": repaired[
            "raw_covariance_power_valid"
        ],
        "repaired_raw_covariance_power_w": repaired_raw_power,
        "repaired_factorized_hbf_power_valid": repaired[
            "post_factorization_power_valid"
        ],
        "repaired_factorized_hbf_power_w": repaired[
            "factorized_hbf_power_w"
        ],
        "repaired_factorization_valid": repaired["factorization_valid"],
        "repaired_gamma_fraction": repaired["factorized_hbf_gamma_fraction"],
        "repaired_active_user_rate_fraction": repaired[
            "active_user_rate_target_fraction"
        ],
        "repaired_sensing_utility_hbf": repaired["sensing_utility_hbf"],
        "repaired_factorization_not_reached": bool(
            scalar(repaired_factor, "factorization_not_reached")
        ),
        "first_failed_invariant_before": baseline["first_failed_invariant"],
        "first_failed_invariant_after": repaired["first_failed_invariant"],
        "service_repair_pass": repaired["all_repaired_checks_pass"],
        "baseline_runtime_seconds": baseline["runtime_seconds"],
        "repaired_runtime_seconds": repaired["runtime_seconds"],
    }


def build_provenance() -> dict[str, Any]:
    progress = load_json(SOURCE_ROOT / "progress_manifest.json")
    source_provenance = load_json(SOURCE_ROOT / "hash_schema_provenance.json")
    expected = {
        "physical": "1f1bdc1b2d3b6d929154c2d52173dff4fa8d01805d86388dd78d01b463ca368f",
        "M3": "c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3",
        "frozen_A2": "50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9",
    }
    observed = progress["preflight"]["hashes"]
    return {
        "schema_version": "failed_interval_repair_hash_provenance_v1",
        "expected_frozen_hashes": expected,
        "observed_frozen_hashes": observed,
        "frozen_hashes_match": observed == expected,
        "normalized_M4": source_provenance["normalized_M4"],
        "historical_weighted_sum": source_provenance["historical_weighted_sum"],
        "all_current_normalized_paths_agree": source_provenance[
            "all_current_normalized_paths_agree"
        ],
        "historical_artifacts_rewritten": False,
    }


def build_replay_manifest(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    artifact_paths = []
    for phase in ("baseline", "repaired", "solver_inputs"):
        for case in CASES:
            directory = REPAIR_ROOT / phase / case
            if directory.exists():
                for path in sorted(directory.glob("*")):
                    if path.is_file() and path.name != "predecision_snapshot.pkl":
                        artifact_paths.append(path)
    profile_probes = []
    profile_root = REPAIR_ROOT / "profile_probes"
    for directory in sorted(profile_root.glob("failure_A_*")):
        result_path = directory / "replay_result.json"
        manifest_path = directory / "replay_manifest.json"
        if not result_path.exists():
            continue
        result = load_json(result_path)
        manifest = load_json(manifest_path)
        requested = manifest.get("requested_stage2_profile")
        if requested is None:
            requested = result.get("solver_trace_summary", {}).get(
                "stage2_numerical_profile"
            )
        profile_probes.append(
            {
                "directory": str(directory),
                "requested_profile": requested,
                "settings": PROFILE_SETTINGS.get(requested),
                "fallback_disabled": manifest.get(
                    "fallback_disabled_for_profile_probe", False
                ),
                "primary_status": result["solver_trace_summary"][
                    "primary_solver_status"
                ],
                "final_status": result["full_covariance_final_status"],
                "all_checks_pass": result["all_repaired_checks_pass"],
                "runtime_seconds": result["runtime_seconds"],
            }
        )
    return {
        "schema_version": "failed_interval_repair_aggregate_replay_manifest_v1",
        "exact_replay_cases": comparisons,
        "profile_probes": profile_probes,
        "artifact_sha256": {
            str(path.relative_to(REPAIR_ROOT)): sha256(path)
            for path in artifact_paths
        },
        "policy_updates": 0,
        "full_36_action_rerun": False,
        "targeted_four_action_confirmation": "not_run_exact_repair_stop_condition",
    }


def build_summary(
    comparisons: list[dict[str, Any]],
    analyzer: dict[str, Any],
    provenance: dict[str, Any],
    replay_manifest: dict[str, Any],
) -> dict[str, Any]:
    measured_runtime = sum(
        float(row["baseline_runtime_seconds"])
        + float(row["repaired_runtime_seconds"])
        for row in comparisons
    ) + sum(
        float(row["runtime_seconds"])
        for row in replay_manifest["profile_probes"]
    )
    return {
        "schema_version": "failed_interval_repair_summary_v1",
        "overall_outcome": "STOPPED_EXACT_REPAIRED_CANDIDATES_STILL_FAIL",
        "service_repair_success": False,
        "safety_repair_success": True,
        "exact_baseline_replay_success": all(
            row["identity_asserted_before_hbf_solve"] for row in comparisons
        ),
        "exact_repaired_replay_success": False,
        "failure_cases": comparisons,
        "common_root_cause": (
            "Clarabel primary failure followed by an SCS optimal_inaccurate "
            "candidate with material PSD, Stage-1 lock, gamma, and rate violations"
        ),
        "repair_implemented": (
            "Mandatory finite/Hermitian/PSD/power/Stage-1-lock/gamma/rate/sensing "
            "raw-covariance postcheck before factorization, explicit fallback-returned "
            "versus fallback-accepted status, nonfinite-safe PSD diagnostics, and "
            "diagnostics-only deterministic Clarabel profile probes"
        ),
        "formulation_changed": False,
        "tolerances_loosened": False,
        "m3_substitution_used": False,
        "targeted_confirmation_status": "NOT_RUN_STOP_CONDITION",
        "full_36_action_rerun_performed": False,
        "analyzer_reanalysis": analyzer,
        "corrected_readiness_verdict": analyzer[
            "corrected_historical_readiness_verdict"
        ],
        "one_update_policy_smoke_authorized": False,
        "hash_provenance": provenance,
        "focused_tests": {
            "final_passed": 18,
            "final_failed": 0,
            "warnings": 1,
            "full_pytest_run": False,
        },
        "measured_replay_and_profile_runtime_seconds": measured_runtime,
        "tier1_run": False,
        "tier2_run": False,
        "calibration_run": False,
        "screening_run": False,
        "policy_update_count": 0,
        "training_run": False,
        "next_command": None,
    }


def write_targeted_placeholders() -> None:
    top_rows = []
    fast_rows = []
    reason = "not_run_exact_repair_stop_condition"
    for offset, placement in TARGETED_ACTIONS:
        action_id = f"offset_{offset:03d}__{placement}"
        top_rows.append(
            {
                "offset": offset,
                "placement_name": placement,
                "duration": 2,
                "top_action_id": action_id,
                "executed": False,
                "status": reason,
            }
        )
        for fast_index in range(2):
            fast_rows.append(
                {
                    "offset": offset,
                    "placement_name": placement,
                    "duration": 2,
                    "top_action_id": action_id,
                    "fast_interval_index": fast_index,
                    "executed": False,
                    "status": reason,
                }
            )
    write_csv(REPAIR_ROOT / "targeted_confirmation_per_top_action.csv", top_rows)
    write_csv(REPAIR_ROOT / "targeted_confirmation_per_fast_interval.csv", fast_rows)


def write_exact_commands() -> None:
    commands = r"""# Exact failed-interval repair commands
.\.venv\Scripts\python.exe -m diagnostics.replay_failed_hbf_intervals --run-dir runs\layer1_continuous_16rf\20260720_broader_normalized_reward_sensitivity_audit --interval-identity ae8eb73ec341b4a225b9711e6cce96e42bab9f9f322f800f1cadb6f7413db7e9 --output-dir runs\layer1_continuous_16rf\20260720_failed_interval_repair\baseline\failure_A
.\.venv\Scripts\python.exe -m diagnostics.replay_failed_hbf_intervals --run-dir runs\layer1_continuous_16rf\20260720_broader_normalized_reward_sensitivity_audit --interval-identity bc8c6508a4cfad7b54225cc368bf982f6f6f8bbef62df6718ed9553e78bd36f8 --output-dir runs\layer1_continuous_16rf\20260720_failed_interval_repair\baseline\failure_B
.\.venv\Scripts\python.exe -m diagnostics.capture_failed_hbf_solver_input --run-dir runs\layer1_continuous_16rf\20260720_broader_normalized_reward_sensitivity_audit --interval-identity ae8eb73ec341b4a225b9711e6cce96e42bab9f9f322f800f1cadb6f7413db7e9 --snapshot-from runs\layer1_continuous_16rf\20260720_failed_interval_repair\baseline\failure_A\predecision_snapshot.pkl --output-dir runs\layer1_continuous_16rf\20260720_failed_interval_repair\solver_inputs\failure_A
.\.venv\Scripts\python.exe -m diagnostics.capture_failed_hbf_solver_input --run-dir runs\layer1_continuous_16rf\20260720_broader_normalized_reward_sensitivity_audit --interval-identity bc8c6508a4cfad7b54225cc368bf982f6f6f8bbef62df6718ed9553e78bd36f8 --snapshot-from runs\layer1_continuous_16rf\20260720_failed_interval_repair\baseline\failure_B\predecision_snapshot.pkl --output-dir runs\layer1_continuous_16rf\20260720_failed_interval_repair\solver_inputs\failure_B
.\.venv\Scripts\python.exe -m diagnostics.replay_exact_hbf_solver_input --solver-input runs\layer1_continuous_16rf\20260720_failed_interval_repair\solver_inputs\failure_A\exact_solver_input.pkl --output-dir runs\layer1_continuous_16rf\20260720_failed_interval_repair\repaired\failure_A
.\.venv\Scripts\python.exe -m diagnostics.replay_exact_hbf_solver_input --solver-input runs\layer1_continuous_16rf\20260720_failed_interval_repair\solver_inputs\failure_B\exact_solver_input.pkl --output-dir runs\layer1_continuous_16rf\20260720_failed_interval_repair\repaired\failure_B
.\.venv\Scripts\python.exe -m diagnostics.replay_exact_hbf_solver_input --solver-input runs\layer1_continuous_16rf\20260720_failed_interval_repair\solver_inputs\failure_A\exact_solver_input.pkl --output-dir runs\layer1_continuous_16rf\20260720_failed_interval_repair\profile_probes\failure_A_cold_equilibrated_qdldl --stage2-profile cold_equilibrated_qdldl_v1 --disable-fallback
.\.venv\Scripts\python.exe -m diagnostics.replay_exact_hbf_solver_input --solver-input runs\layer1_continuous_16rf\20260720_failed_interval_repair\solver_inputs\failure_A\exact_solver_input.pkl --output-dir runs\layer1_continuous_16rf\20260720_failed_interval_repair\profile_probes\failure_A_cold_equilibrated_faer --stage2-profile cold_equilibrated_faer_v1 --disable-fallback
.\.venv\Scripts\python.exe -m diagnostics.replay_exact_hbf_solver_input --solver-input runs\layer1_continuous_16rf\20260720_failed_interval_repair\solver_inputs\failure_A\exact_solver_input.pkl --output-dir runs\layer1_continuous_16rf\20260720_failed_interval_repair\profile_probes\failure_A_cold_equilibrated_faer_no_chordal --stage2-profile cold_equilibrated_faer_no_chordal_v1 --disable-fallback
.\.venv\Scripts\python.exe -m diagnostics.replay_exact_hbf_solver_input --solver-input runs\layer1_continuous_16rf\20260720_failed_interval_repair\solver_inputs\failure_A\exact_solver_input.pkl --output-dir runs\layer1_continuous_16rf\20260720_failed_interval_repair\profile_probes\failure_A_cold_no_equilibration_faer_no_chordal --stage2-profile cold_no_equilibration_faer_no_chordal_v1 --disable-fallback
.\.venv\Scripts\python.exe -m diagnostics.valid_only_readiness_reanalysis --source-dir runs\layer1_continuous_16rf\20260720_broader_normalized_reward_sensitivity_audit --output-dir runs\layer1_continuous_16rf\20260720_failed_interval_repair --tie-relative-tolerance 0.001
.\.venv\Scripts\python.exe -m pytest tests\test_failed_hbf_interval_repair.py tests\test_hbf_full_covariance.py::test_stage2_panic_like_base_exception_uses_explicit_fallback tests\test_hbf_full_covariance.py::test_raw_and_factorized_gamma_are_separate_and_guard_is_hash_sensitive tests\test_hbf.py::test_hbf_scales_up_to_match_fd_used_power_when_projection_underuses_power tests\test_hbf_provenance_paths.py -q
.\.venv\Scripts\python.exe -m pytest tests\test_broader_no_update_placement_audit.py tests\test_sensing_objective.py::test_normalized_objective_changes_only_m4_effective_identity -q
git diff --check
"""
    (REPAIR_ROOT / "exact_commands.txt").write_text(commands, encoding="utf-8")


def write_focused_test_results() -> None:
    text = """Focused repair tests

Final repair/provenance command: 12 passed, 0 failed, 1 existing CVXPY nested-list warning.
Final broader-analyzer command: 6 passed, 0 failed.
Final focused total: 18 passed, 0 failed.
An earlier development run exposed 3 fixture/assertion failures; the genuinely infeasible toy fixture was corrected without changing production tolerances, then the exact command passed.
Full pytest was intentionally not run.
"""
    (REPAIR_ROOT / "focused_test_results.txt").write_text(text, encoding="utf-8")


def render_report(summary: dict[str, Any]) -> str:
    a, b = summary["failure_cases"]
    analyzer = summary["analyzer_reanalysis"]
    hashes = summary["hash_provenance"]
    modified = (
        "`envs/protocol_env.py`, `solvers/hbf_full_covariance.py`, "
        "`diagnostics/broader_no_update_placement_audit.py`, "
        "`diagnostics/replay_failed_hbf_intervals.py`, "
        "`diagnostics/capture_failed_hbf_solver_input.py`, "
        "`diagnostics/replay_exact_hbf_solver_input.py`, "
        "`diagnostics/valid_only_readiness_reanalysis.py`, "
        "`diagnostics/finalize_failed_hbf_interval_repair.py`, "
        "`tests/test_hbf_full_covariance.py`, and "
        "`tests/test_failed_hbf_interval_repair.py`."
    )
    lines = [
        "# Deterministic Failed-HBF-Interval Repair Closeout",
        "",
        "1. Initial worktree/process status: authoritative dirty research worktree preserved; no pre-existing repository Python, pytest, diagnostic, or training process was active.",
        f"2. Files modified: {modified}",
        "3. Exact baseline replay success: both requested interval identities were asserted before HBF solving, with physical, placement, channel, schedule, normalized-M4 hash, and schema agreement.",
        f"4. Failure A root cause: Clarabel raised `SolverError`; SCS stopped at 20,000 iterations with maximum normalized constraint violation {a['repaired_maximum_normalized_constraint_violation']:.9g} and minimum covariance eigenvalue {a['repaired_minimum_covariance_eigenvalue']:.9g}, then the historical path factorized an infeasible covariance.",
        f"5. Failure B root cause: Clarabel raised caught `PanicException: SVD error: SVD(1)`; SCS stopped at 20,000 iterations with maximum normalized violation {b['repaired_maximum_normalized_constraint_violation']:.9g} and minimum covariance eigenvalue {b['repaired_minimum_covariance_eigenvalue']:.9g}, then the historical path factorized an infeasible covariance.",
        "6. Root-cause comparison: yes, both share the same chain of primary backend failure followed by a materially infeasible `optimal_inaccurate` fallback candidate; only the primary exception type differs.",
        "7. Primary solver behavior: configured Clarabel failed for A and emitted a caught Rust PSD-cone SVD panic for B; four unchanged-formulation A probes covering equilibration, `qdldl`/`faer`, and chordal on/off also failed.",
        "8. Fallback solver behavior: SCS returned candidates in both cases but failed PSD, Stage-1 total lock, locked communication margin, scheduled gamma, and active-user rate postchecks; returned is now distinct from accepted.",
        "9. First failed invariant: PSD cleanup/fallback raw-covariance validity for both A and B; factorization is no longer entered after that failure.",
        "10. Numerical repair implemented: mandatory finite, Hermitian, tolerance-aware PSD, physical-power, Stage-1-lock, gamma, rate, and normalized-sensing checks before factorization; explicit candidate-returned/accepted fields; nonfinite-safe eig diagnostics; deterministic profile-probe export.",
        "11. Formulation preservation: objective, variables, constraints, normalized sensing, reward authority, gamma/rate targets, physical power, and all configured tolerances are unchanged; no M3 substitution or projection of material infeasibility was used.",
        f"12. Raw covariance before/after: candidates are numerically identical; A power {a['baseline_raw_covariance_power_w']:.9g} W and B power {b['baseline_raw_covariance_power_w']:.9g} W remain budget-valid, while material PSD/constraint failures are now rejected explicitly.",
        "13. Factorization before/after: baseline attempted factorization and failed both cases; repaired execution stops before factorization, exported as `factorization_not_reached=true`.",
        f"14. Gamma fractions before/after: baseline A {a['baseline_gamma_fraction']} and B {b['baseline_gamma_fraction']}; repaired factorized fractions are unavailable because raw gamma checks fail and factorization is prohibited.",
        f"15. Active-user rate fractions before/after: baseline A {a['baseline_active_user_rate_fraction']} and B {b['baseline_active_user_rate_fraction']}; repaired factorized fractions are unavailable because raw active-user target checks fail.",
        f"16. Physical power before/after: raw powers remain A {a['repaired_raw_covariance_power_w']:.9g} W and B {b['repaired_raw_covariance_power_w']:.9g} W; no repaired factorized power exists.",
        f"17. Sensing utility before/after: historical invalid factorized values were A {a['baseline_sensing_utility_hbf']:.9g} and B {b['baseline_sensing_utility_hbf']:.9g}; repaired result has no valid realized-HBF utility, and its failure placeholder is 0.0.",
        "18. Repaired statuses: both exact replays are `stage2_fallback_candidate_failed_raw_postchecks`; safety repair passed, service repair failed, and the task stop condition was reached.",
        "19. Targeted four-action confirmation: not run because both deterministic repaired interval replays did not pass; placeholder CSV rows are marked `executed=false`.",
        f"20. Analyzer metrics: valid complete-six offsets {analyzer['valid_complete_six_offset_count']}, formal-three {analyzer['valid_formal_three_offset_count']}, audit-only-three {analyzer['valid_audit_three_offset_count']}; valid-only current-utility median span {analyzer['current_utility_span_valid_only']['median']:.9g}, formal {analyzer['current_utility_span_formal_only']['median']:.9g}, audit-only {analyzer['current_utility_span_audit_only']['median']:.9g}.",
        f"21. Corrected historical readiness verdict: `{summary['corrected_readiness_verdict']}` using the existing 36-action artifacts; invalid actions remain in the numerical gate and are excluded only from signal spans/rankings.",
        "22. Full 36-action rerun: not necessary to establish the current failed verdict and not authorized under the stop condition; a refresh becomes relevant only after exact and targeted repairs pass.",
        "23. One-update policy smoke: not authorized for the next task because the numerical gate remains failed.",
        f"24. Hash confirmation: physical/M3/A2 match is `{hashes['frozen_hashes_match']}`; normalized M4 is `{hashes['normalized_M4']['effective_hbf_algorithm_hash']}` / `{hashes['normalized_M4']['hbf_algorithm_hash_schema']}`; historical weighted M4 remains v2 and untouched.",
        "25. Focused tests: 18 passed, 0 failed; one existing CVXPY warning; full pytest intentionally not run.",
        "26. Exact commands: recorded in `exact_commands.txt`, including baseline/capture/repaired replays, profile probes, analyzer reanalysis, focused tests, and diff check.",
        "27. `git diff --check`: passed; only existing LF-to-CRLF conversion warnings were emitted by Git.",
        f"28. Runtime: measured baseline, repaired, and profile replay runtime {summary['measured_replay_and_profile_runtime_seconds']:.3f} seconds; this excludes code reading/editing and focused-test wall time.",
        "29. Scope confirmation: no Tier-1, Tier-2, calibration, screening, policy update, RL training, commit, or tag was run.",
        "30. Next command: none. The prerequisite that both deterministic replays and all four targeted actions pass is false.",
    ]
    return "\n".join(lines) + "\n"


def scalar(archive: Any, key: str) -> Any:
    if key not in archive.files:
        return None
    value = archive[key]
    if value.size != 1:
        return value.tolist()
    result = value.reshape(()).item()
    return result.item() if isinstance(result, np.generic) else result


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True)
                    if isinstance(value, (list, dict))
                    else value
                    for key, value in row.items()
                }
            )


if __name__ == "__main__":
    main()
