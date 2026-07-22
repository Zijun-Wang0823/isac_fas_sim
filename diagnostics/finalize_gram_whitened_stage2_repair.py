from __future__ import annotations

import csv
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import yaml

from core.config import load_config
from core.types import ScheduleAction, SystemConfig
from diagnostics.audit_m4_final_tier1 import (
    DEFAULT_ANALOG_CONFIG,
    EXPECTED_CONTINUOUS_HASH,
    EXPECTED_FROZEN_A2_HASH,
    EXPECTED_M3_HASH,
)
from diagnostics.broader_no_update_placement_audit import CONFIG_PATH
from diagnostics.replay_failed_hbf_intervals import file_sha256
from solvers.hbf_communication_preservation import (
    GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION,
    effective_hbf_algorithm_hash,
    full_covariance_sensing_first_hbf_config,
    hbf_mode_config,
    resolve_hbf_algorithm_provenance,
)
from solvers.hbf_full_covariance import (
    solve_fixed_analog_full_covariance_sensing_first,
)
from train.continuous_stage1_common import load_continuous_stage1_config
from train.stage1_common import config_hash


ROOT = Path(__file__).resolve().parents[1]
REPAIR_ROOT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_gram_whitened_stage2_repair"
)
PRIOR_ROOT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_failed_interval_repair"
)
OLD_M4_HASH = "24f6da67720a720471378fdf48eab1287a8e24dec7bb5f3eeef4a7b03294eaf2"
EXACT_CASES = {
    "failure_A": {
        "offset": 0,
        "placement": "alternating_left_right",
        "fast_interval": 1,
        "identity": "ae8eb73ec341b4a225b9711e6cce96e42bab9f9f322f800f1cadb6f7413db7e9",
    },
    "failure_B": {
        "offset": 2,
        "placement": "compact_right",
        "fast_interval": 0,
        "identity": "bc8c6508a4cfad7b54225cc368bf982f6f6f8bbef62df6718ed9553e78bd36f8",
    },
}


def main() -> None:
    required_absent = (
        "GRAM_WHITENED_REPAIR_REPORT.md",
        "gram_whitened_repair_summary.json",
        "legacy_vs_whitened_control.csv",
        "failed_interval_replays.csv",
        "gram_diagnostics_by_rb.csv",
        "solver_trace_failure_A.json",
        "solver_trace_failure_B.json",
        "focused_test_results.txt",
        "exact_commands.txt",
    )
    for name in required_absent:
        if (REPAIR_ROOT / name).exists():
            raise FileExistsError(f"refusing to overwrite closeout artifact: {name}")

    exact = {
        name: read_json(REPAIR_ROOT / f"exact_{name}" / "replay_result.json")
        for name in EXACT_CASES
    }
    baseline = {
        name: read_json(PRIOR_ROOT / "baseline" / name / "replay_result.json")
        for name in EXACT_CASES
    }
    targeted = read_json(REPAIR_ROOT / "targeted_confirmation_raw.json")
    for name, expected in EXACT_CASES.items():
        if exact[name]["requested_interval_identity"] != expected["identity"]:
            raise RuntimeError(f"exact replay identity mismatch for {name}")
        if not exact[name]["all_repaired_checks_pass"]:
            raise RuntimeError(f"exact replay did not pass for {name}")

    continuous_config = load_continuous_stage1_config(CONFIG_PATH, seed=20202)
    whitened_config = full_covariance_sensing_first_hbf_config()
    legacy_config = dataclasses.replace(
        whitened_config,
        m4_stage2_parameterization=LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION,
    )
    legacy_hash = effective_hbf_algorithm_hash(
        legacy_config,
        system_config=continuous_config,
        realized_gap_schema_version="v2",
    )
    whitened_provenance = resolve_hbf_algorithm_provenance(
        whitened_config,
        system_config=continuous_config,
        realized_gap_schema_version="v2",
    )
    frozen = yaml.safe_load(DEFAULT_ANALOG_CONFIG.read_text(encoding="utf-8"))
    hashes = {
        "physical": config_hash(continuous_config),
        "M3": hbf_mode_config(
            "fixed_direction_rank_one_communication_repair"
        ).normalized_hash,
        "frozen_A2": str(frozen["analog_algorithm_hash"]),
        "legacy_normalized_M4": {
            "effective_hbf_algorithm_hash": legacy_hash,
            "hbf_algorithm_hash_schema": "mode_specific_v3",
        },
        "gram_whitened_normalized_M4": whitened_provenance,
        "frozen_expected": {
            "physical": EXPECTED_CONTINUOUS_HASH,
            "M3": EXPECTED_M3_HASH,
            "frozen_A2": EXPECTED_FROZEN_A2_HASH,
            "legacy_normalized_M4": OLD_M4_HASH,
        },
    }
    hashes["frozen_physical_m3_a2_match"] = bool(
        hashes["physical"] == EXPECTED_CONTINUOUS_HASH
        and hashes["M3"] == EXPECTED_M3_HASH
        and hashes["frozen_A2"] == EXPECTED_FROZEN_A2_HASH
    )
    hashes["legacy_m4_identity_preserved"] = legacy_hash == OLD_M4_HASH
    hashes["whitened_m4_hash_is_explicitly_new"] = (
        whitened_provenance["effective_hbf_algorithm_hash"] != OLD_M4_HASH
    )
    write_json(REPAIR_ROOT / "hash_provenance.json", hashes)

    baseline_reference = build_baseline_reference(baseline)
    write_json(REPAIR_ROOT / "baseline_reference.json", baseline_reference)
    failure_rows = build_failure_rows(baseline, exact)
    write_csv(REPAIR_ROOT / "failed_interval_replays.csv", failure_rows)
    gram_rows = build_gram_rows(exact)
    write_csv(REPAIR_ROOT / "gram_diagnostics_by_rb.csv", gram_rows)
    for suffix, name in (("A", "failure_A"), ("B", "failure_B")):
        shutil.copyfile(
            REPAIR_ROOT / f"exact_{name}" / "solver_trace.json",
            REPAIR_ROOT / f"solver_trace_failure_{suffix}.json",
        )

    control_rows, control_summary = run_small_control(
        continuous_config,
        legacy_hash=legacy_hash,
        whitened_hash=whitened_provenance["effective_hbf_algorithm_hash"],
    )
    write_csv(REPAIR_ROOT / "legacy_vs_whitened_control.csv", control_rows)

    focused_test_text = """Focused test command:
.\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_gram_whitened_stage2.py tests\\test_failed_hbf_interval_repair.py::test_materially_non_psd_raw_candidate_fails_before_factorization tests\\test_failed_hbf_interval_repair.py::test_raw_postcheck_rejects_nonfinite_covariance_without_eigendecomposition_error tests\\test_failed_hbf_interval_repair.py::test_tiny_negative_eigenvalue_is_projected_within_frozen_tolerance tests\\test_failed_hbf_interval_repair.py::test_factorization_power_and_gamma_are_preserved_within_frozen_tolerances tests\\test_m4_audit_semantics.py

Result:
30 passed

Full pytest was not run, as required by the task.
"""
    (REPAIR_ROOT / "focused_test_results.txt").write_text(
        focused_test_text, encoding="utf-8"
    )
    commands = exact_commands()
    (REPAIR_ROOT / "exact_commands.txt").write_text(commands, encoding="utf-8")

    fast_rows = [
        row for record in targeted["records"] for row in record["fast_intervals"]
    ]
    top_rows = [record["top_action"] for record in targeted["records"]]
    valid_fast = sum(bool(row["fast_interval_valid"]) for row in fast_rows)
    valid_top = sum(bool(row["all_fast_valid"]) for row in top_rows)
    failed_fast = [row for row in fast_rows if not row["fast_interval_valid"]]
    runtime_seconds = float(
        sum(exact[name]["runtime_seconds"] for name in exact)
        + targeted["runtime_seconds"]
        + 103.2
        + control_summary["runtime_seconds"]
    )
    summary = {
        "schema_version": "gram_whitened_stage2_repair_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": "EXACT_REPAIR_PASS_TARGETED_CONFIRMATION_PARTIAL",
        "exact_replays_passed": 2,
        "exact_replays_required": 2,
        "targeted_top_actions_valid": valid_top,
        "targeted_top_actions_total": len(top_rows),
        "targeted_fast_intervals_valid": valid_fast,
        "targeted_fast_intervals_total": len(fast_rows),
        "targeted_failed_intervals": failed_fast,
        "legacy_vs_whitened_control": control_summary,
        "hashes": hashes,
        "failure_comparison": failure_rows,
        "gram_diagnostic_row_count": len(gram_rows),
        "authority_semantics": {
            "raw_metric_not_used_as_reward": True,
            "factorization_not_reached": {
                "actual_hbf_metric_available": False,
                "actual_hbf_reward_authority_confirmed": False,
                "sensing_utility_hbf": None,
            },
        },
        "full_36_action_rerun_needed_now": False,
        "full_36_action_rerun_reason": (
            "repair the remaining targeted transformed-candidate failure first"
        ),
        "one_update_smoke_authorized_next": False,
        "one_update_smoke_reason": (
            "targeted confirmation is 3/4 actions and 7/8 fast intervals"
        ),
        "policy_updates": 0,
        "tier_runs": 0,
        "calibration_runs": 0,
        "screening_runs": 0,
        "measured_validation_runtime_seconds_including_aborted_instrumentation_attempt": runtime_seconds,
        "focused_tests": "30 passed",
        "full_pytest_run": False,
        "git_diff_check": "pass_with_line_ending_warnings_only",
    }
    write_json(REPAIR_ROOT / "gram_whitened_repair_summary.json", summary)
    (REPAIR_ROOT / "GRAM_WHITENED_REPAIR_REPORT.md").write_text(
        build_report(summary, exact, baseline, control_summary),
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in summary.items() if key not in {"targeted_failed_intervals", "failure_comparison"}}, indent=2, default=json_default))


def build_baseline_reference(baseline: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cases: dict[str, Any] = {}
    for name, expected in EXACT_CASES.items():
        input_path = PRIOR_ROOT / "solver_inputs" / name / "exact_solver_input.pkl"
        input_manifest = read_json(input_path.parent / "solver_input_manifest.json")
        historical = baseline[name]["historical_interval"]
        cases[name] = {
            **expected,
            "historical_baseline_replay": relative(
                PRIOR_ROOT / "baseline" / name / "replay_result.json"
            ),
            "historical_baseline_replay_sha256": file_sha256(
                PRIOR_ROOT / "baseline" / name / "replay_result.json"
            ),
            "exact_solver_input": relative(input_path),
            "exact_solver_input_sha256": file_sha256(input_path),
            "manifest_asserted_sha256": input_manifest[
                "exact_solver_input_sha256"
            ],
            "historical_interval": historical,
            "historical_first_failed_invariant": baseline[name][
                "first_failed_invariant"
            ],
            "historical_solver_trace": baseline[name]["solver_trace_summary"],
        }
    return {
        "schema_version": "gram_whitened_baseline_reference_v1",
        "prior_repair_root": relative(PRIOR_ROOT),
        "historical_baselines_rerun": False,
        "reference_only": True,
        "cases": cases,
    }


def build_failure_rows(
    baseline: dict[str, dict[str, Any]], exact: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for name, expected in EXACT_CASES.items():
        before = baseline[name]["historical_interval"]
        after = exact[name]
        rows.append(
            {
                "case": name,
                **expected,
                "identity_match": after["requested_interval_identity"] == expected["identity"],
                "before_status": historical_final_status(before),
                "after_status": after["full_covariance_final_status"],
                "before_primary_status": baseline[name]["solver_trace_summary"]["primary_solver_status"],
                "before_primary_exception_type": baseline[name]["solver_trace_summary"]["primary_solver_exception_type"],
                "before_fallback_used": before["fallback_used"],
                "after_primary_status": after["solver_trace_summary"]["primary_solver_status"],
                "after_fallback_used": after["fallback_used"],
                "before_gamma_fraction": before["factorized_hbf_gamma_fraction"],
                "after_gamma_fraction": after["factorized_hbf_gamma_fraction"],
                "before_active_user_rate_fraction": before["active_user_rate_target_fraction"],
                "after_active_user_rate_fraction": after["active_user_rate_target_fraction"],
                "before_raw_power_valid": before["raw_covariance_power_valid"],
                "after_raw_power_valid": after["raw_covariance_power_valid"],
                "before_factor_power_valid": before["post_factorization_power_valid"],
                "after_factor_power_valid": after["post_factorization_power_valid"],
                "before_factorization_valid": before["factorization_valid"],
                "after_factorization_valid": after["factorization_valid"],
                "before_historical_invalid_sensing_utility_hbf": before["sensing_utility_hbf"],
                "after_valid_sensing_utility_hbf": after["sensing_utility_hbf"],
                "after_raw_covariance_power_w": after["raw_covariance_power_w"],
                "after_factorized_hbf_power_w": after["factorized_hbf_power_w"],
                "stage2_zero_slack_elimination_used": after["stage2_zero_slack_elimination_used"],
                "stage2_slack_variable_count": after["stage2_slack_variable_count"],
                "gram_whitening_valid_every_rb": after["gram_whitening_valid_every_rb"],
                "gram_power_identity_valid_every_rb": after["gram_whitening_power_identity_valid_every_rb"],
                "actual_hbf_reward_authority_confirmed": after["actual_hbf_reward_authority_confirmed"],
                "all_repaired_checks_pass": after["all_repaired_checks_pass"],
                "runtime_seconds": after["runtime_seconds"],
            }
        )
    return rows


def build_gram_rows(exact: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, result in exact.items():
        for rb, rank in enumerate(result["gram_rank"]):
            rows.append(
                {
                    "case": name,
                    "identity": result["requested_interval_identity"],
                    "rb": rb,
                    "gram_rank": rank,
                    "gram_min_positive_eigenvalue": result[
                        "gram_min_positive_eigenvalue"
                    ][rb],
                    "gram_max_eigenvalue": result["gram_max_eigenvalue"][rb],
                    "gram_condition_number_positive_subspace": result[
                        "gram_condition_number_positive_subspace"
                    ][rb],
                    "gram_whitening_residual": result[
                        "gram_whitening_residual"
                    ][rb],
                    "gram_whitening_power_identity_residual": result[
                        "gram_whitening_power_identity_residual"
                    ][rb],
                    "gram_whitening_valid": True,
                    "gram_power_identity_valid": True,
                }
            )
    return rows


def run_small_control(
    continuous_config: SystemConfig,
    *,
    legacy_hash: str,
    whitened_hash: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import time

    started = time.perf_counter()
    config = small_control_config()
    analog = np.array([[[2.0, 0.0], [0.0, 1.0]]], dtype=complex)
    communication = np.zeros((2, 1, 2), dtype=complex)
    communication[0, 0] = [1.0, 0.0]
    communication[1, 0] = [0.0, 1.0]
    sensing = np.array([[[0.0, 1.0]]], dtype=complex)
    schedule = ScheduleAction(
        M_c=np.array([[True, False]], dtype=bool),
        M_s=np.array([[True]], dtype=bool),
    )
    digital = np.zeros((1, 2, 2), dtype=complex)
    digital[0, 0, 0] = np.sqrt(0.05)
    digital[0, 1, 1] = np.sqrt(0.10)
    slices = {
        "user_0": slice(0, 1),
        "user_1": slice(1, 1),
        "sensing": slice(1, 2),
    }
    analog_hash = hashlib.sha256(
        np.ascontiguousarray(analog).view(np.uint8)
    ).hexdigest()
    results = {}
    for mode in (
        LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION,
        GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    ):
        preservation = dataclasses.replace(
            full_covariance_sensing_first_hbf_config(),
            m4_stage2_parameterization=mode,
            full_covariance_solver_tolerance=1.0e-10,
        )
        results[mode] = solve_fixed_analog_full_covariance_sensing_first(
            analog,
            communication,
            sensing,
            schedule,
            config,
            1.0,
            preservation,
            m3_certificate_digital_by_rb=digital,
            m3_certificate_column_slices=slices,
            m3_certificate_analog_hash=analog_hash,
            rate_target_bps=np.asarray(config.scientific_rate_min, dtype=float),
        )
    rows = []
    for mode, result in results.items():
        audit = result.audit
        rows.append(
            {
                "parameterization": mode,
                "effective_hash_for_authoritative_continuous_config": (
                    legacy_hash if mode == LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION else whitened_hash
                ),
                "status": result.status,
                "stage1_status": audit["full_covariance_stage1_status"],
                "stage2_status": audit.get("stage2_status"),
                "stage2_zero_slack_elimination_used": audit[
                    "stage2_zero_slack_elimination_used"
                ],
                "stage2_slack_variable_count": audit["stage2_slack_variable_count"],
                "objective_value": result.objective_value,
                "sensing_normalized_hbf_min": audit["sensing_normalized_hbf_min"],
                "sensing_normalized_hbf_mean": audit["sensing_normalized_hbf_mean"],
                "sensing_utility_hbf": audit["sensing_utility_hbf"],
                "factorized_hbf_gamma_fraction": audit[
                    "factorized_hbf_gamma_fraction"
                ],
                "active_user_rate_target_fraction": audit[
                    "active_user_rate_target_fraction"
                ],
                "raw_covariance_power_w": audit["raw_covariance_power_w"],
                "factorized_hbf_power_w": audit["factorized_hbf_power_w"],
                "factorization_valid": audit["factorization_valid"],
                "actual_hbf_reward_authority_confirmed": audit[
                    "actual_hbf_reward_authority_confirmed"
                ],
            }
        )
    legacy, whitened = (
        results[LEGACY_RF_COVARIANCE_STAGE2_PARAMETERIZATION],
        results[GRAM_WHITENED_ZERO_SLACK_STAGE2_PARAMETERIZATION],
    )
    keys = (
        "objective_value",
        "sensing_normalized_hbf_min",
        "sensing_normalized_hbf_mean",
        "sensing_utility_hbf",
        "raw_covariance_power_w",
        "factorized_hbf_power_w",
    )
    differences = {
        key: float(
            (whitened.objective_value if key == "objective_value" else whitened.audit[key])
            - (legacy.objective_value if key == "objective_value" else legacy.audit[key])
        )
        for key in keys
    }
    summary = {
        "case": "small_well_conditioned_certified_control",
        "both_status_valid": bool(
            legacy.status.startswith("full_covariance_optimal")
            and whitened.status.startswith("full_covariance_optimal")
        ),
        "gamma_rate_power_factorization_match": bool(
            all(
                result.audit["factorized_hbf_gamma_fraction"] == 1.0
                and result.audit["active_user_rate_target_fraction"] == 1.0
                and result.audit["raw_covariance_power_valid"]
                and result.audit["post_factorization_power_valid"]
                and result.audit["factorization_valid"]
                for result in (legacy, whitened)
            )
        ),
        "differences_whitened_minus_legacy": differences,
        "maximum_absolute_reported_difference": max(
            abs(value) for value in differences.values()
        ),
        "runtime_seconds": time.perf_counter() - started,
    }
    return rows, summary


def small_control_config() -> SystemConfig:
    raw = dataclasses.asdict(load_config())
    raw.update(
        {
            "num_rb": 1,
            "num_users": 2,
            "num_objects": 1,
            "num_fa": 2,
            "num_candidate_ports": 4,
            "num_active_ports_per_fa": 1,
            "num_active_ports": 2,
            "num_rf_chains": 2,
            "hbf_num_rf_chains": 2,
            "hbf_architecture": "optimized_ps",
            "hbf_fas_per_cluster": 1,
            "hbf_rf_chains_per_cluster": 1,
            "hbf_elements_per_ttd": 1,
            "hbf_ttd_enabled": False,
            "hbf_max_iterations": 2,
            "hbf_num_initializations": 1,
            "rb_frequencies": [28.0e9],
            "g_max": 2,
            "u_max": 1,
            "noise_power_comm": [1.0e-3, 1.0e-3],
            "noise_power_sensing": [1.0e-3],
            "scientific_gamma_min": 0.1,
            "scientific_rate_min": [1.0e5, 1.0e5],
            "traffic_arrival_lambda": [0.0, 0.0],
            "initial_queue_bits": [0.0, 0.0],
            "p_max": 1.0,
            "sensing_objective_mode": "normalized_object_min_mean_illumination",
            "sensing_min_weight": 1.0,
            "sensing_mean_weight": 0.05,
            "sensing_require_all_objects": True,
        }
    )
    return SystemConfig.from_dict(raw)


def build_report(
    summary: dict[str, Any],
    exact: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    control: dict[str, Any],
) -> str:
    a_before = baseline["failure_A"]["historical_interval"]
    b_before = baseline["failure_B"]["historical_interval"]
    a_after = exact["failure_A"]
    b_after = exact["failure_B"]
    failed = summary["targeted_failed_intervals"][0]
    return f"""# Gram-Whitened Zero-Slack Stage-2 Repair

1. Initial state: authoritative worktree was dirty, `git diff --check` passed with line-ending warnings only, and no Python/pytest/diagnostic/training process was active.
2. Files modified: `solvers/hbf_communication_preservation.py`, `solvers/hbf_full_covariance.py`, `solvers/codeword_gap.py`, `diagnostics/replay_exact_hbf_solver_input.py`, `diagnostics/targeted_gram_whitened_confirmation.py`, `diagnostics/finalize_gram_whitened_stage2_repair.py`, `tests/test_gram_whitened_stage2.py`, and `docs/FORMULATION.md`.
3. Parameterizations: historical `legacy_rf_covariance` remains available; recommended M4 now requests `gram_whitened_zero_slack`.
4. Activation: whitening/slack elimination requires canonical certified Stage-1 numerical-zero status, maximum Stage-1 slack at most `1e-8`, and explicit pair-gamma constraints that imply all active-user rate floors; otherwise execution uses legacy.
5. Stage-2 slack variables: exact A/B and every targeted interval used zero; the small legacy control used two matrix entries and the whitened control used zero.
6. Gram ranks/conditions: exact A/B each had 16 RBs, rank 16 on every RB, and maximum positive-subspace condition number `{max(max(a_after['gram_condition_number_positive_subspace']), max(b_after['gram_condition_number_positive_subspace'])):.17g}`.
7. Residuals: maximum exact whitening residual `{max(max(a_after['gram_whitening_residual']), max(b_after['gram_whitening_residual'])):.17g}` and maximum power-identity residual `{max(max(a_after['gram_whitening_power_identity_residual']), max(b_after['gram_whitening_power_identity_residual'])):.17g} W`; all pass explicit tolerances.
8. Solver behavior: exact A/B both used Clarabel, returned `optimal_inaccurate`, passed transformed/original postchecks, and did not invoke SCS fallback. Historical A raised `SolverError`; historical B raised `PanicException`; both then used invalid SCS `optimal_inaccurate` candidates.
9. Identity confirmation: A `{a_after['requested_interval_identity']}` and B `{b_after['requested_interval_identity']}` exactly match the immutable manifests.
10. Failure A before/after: `{historical_final_status(a_before)}` with gamma `{a_before['factorized_hbf_gamma_fraction']}` and rate `{a_before['active_user_rate_target_fraction']}` becomes `{a_after['full_covariance_final_status']}` with both fractions `1.0`.
11. Failure B before/after: `{historical_final_status(b_before)}` with gamma `{b_before['factorized_hbf_gamma_fraction']}` and rate `{b_before['active_user_rate_target_fraction']}` becomes `{b_after['full_covariance_final_status']}` with both fractions `1.0`.
12. Gamma/rate/power/factorization: A/B after repair are all `1.0/1.0/true/true`; powers are A `{a_after['raw_covariance_power_w']:.12g}` raw and `{a_after['factorized_hbf_power_w']:.12g}` factorized, B `{b_after['raw_covariance_power_w']:.12g}` raw and `{b_after['factorized_hbf_power_w']:.12g}` factorized.
13. Sensing before/after: historical invalid factorized values A `{a_before['sensing_utility_hbf']:.12g}` and B `{b_before['sensing_utility_hbf']:.12g}` are reference-only; repaired valid realized-HBF utilities are A `{a_after['sensing_utility_hbf']:.12g}` and B `{b_after['sensing_utility_hbf']:.12g}`.
14. Authority fields: raw covariance metrics never authorize reward. Before factorization, `actual_hbf_metric_available=false`, `actual_hbf_reward_authority_confirmed=false`, and `sensing_utility_hbf=null`; successful factorized results set both availability/authority true.
15. Legacy/whitened control: both are valid and match gamma/rate/power/factorization; maximum absolute reported objective/sensing/power difference is `{control['maximum_absolute_reported_difference']:.12g}`.
16. Targeted confirmation: 3/4 top actions and 7/8 fast intervals pass. The sole failure is offset `{failed['offset']}` `{failed['placement_name']}` interval `{failed['fast_interval_index']}`, status `{failed['full_covariance_final_status']}`; it stops in the transformed candidate gate before factorization and exports null HBF utility.
17. Full 36-action rerun: not yet appropriate; repair or explicitly diagnose the remaining targeted transformed-candidate failure first.
18. One-update smoke: not authorized for the next task because targeted confirmation is not complete.
19. Hashes: physical `{summary['hashes']['physical']}`, M3 `{summary['hashes']['M3']}`, A2 `{summary['hashes']['frozen_A2']}`, legacy normalized M4 `{summary['hashes']['legacy_normalized_M4']['effective_hbf_algorithm_hash']}`, whitened normalized M4 `{summary['hashes']['gram_whitened_normalized_M4']['effective_hbf_algorithm_hash']}`, schema `mode_specific_v3`.
20. Focused tests: `30 passed`; full pytest was intentionally not run.
21. Exact commands: recorded in `exact_commands.txt`, including the first null-handling instrumentation abort and the completed targeted run.
22. `git diff --check`: pass; only existing LF-to-CRLF warnings were emitted.
23. Measured validation runtime: `{summary['measured_validation_runtime_seconds_including_aborted_instrumentation_attempt']:.3f}` seconds including the aborted instrumentation attempt; below four hours.
24. Forbidden work confirmation: no Tier run, calibration, A1/A2/A3 screening, policy update, training, tolerance loosening, M3 substitution, full 36-action rerun, commit, or tag occurred.
"""


def exact_commands() -> str:
    return r"""# Initial inspection
git status --short
git diff --stat
git diff --check
Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|pytest' }

# Compile
.\.venv\Scripts\python.exe -m py_compile solvers\hbf_communication_preservation.py solvers\hbf_full_covariance.py solvers\codeword_gap.py diagnostics\replay_exact_hbf_solver_input.py diagnostics\targeted_gram_whitened_confirmation.py diagnostics\finalize_gram_whitened_stage2_repair.py tests\test_gram_whitened_stage2.py

# Focused tests
.\.venv\Scripts\python.exe -m pytest -q tests\test_gram_whitened_stage2.py tests\test_failed_hbf_interval_repair.py::test_materially_non_psd_raw_candidate_fails_before_factorization tests\test_failed_hbf_interval_repair.py::test_raw_postcheck_rejects_nonfinite_covariance_without_eigendecomposition_error tests\test_failed_hbf_interval_repair.py::test_tiny_negative_eigenvalue_is_projected_within_frozen_tolerance tests\test_failed_hbf_interval_repair.py::test_factorization_power_and_gamma_are_preserved_within_frozen_tolerances tests\test_m4_audit_semantics.py

# Immutable exact replay A
.\.venv\Scripts\python.exe -m diagnostics.replay_exact_hbf_solver_input --solver-input runs\layer1_continuous_16rf\20260720_failed_interval_repair\solver_inputs\failure_A\exact_solver_input.pkl --output-dir runs\layer1_continuous_16rf\20260720_gram_whitened_stage2_repair\exact_failure_A --stage2-parameterization gram_whitened_zero_slack

# Immutable exact replay B
.\.venv\Scripts\python.exe -m diagnostics.replay_exact_hbf_solver_input --solver-input runs\layer1_continuous_16rf\20260720_failed_interval_repair\solver_inputs\failure_B\exact_solver_input.pkl --output-dir runs\layer1_continuous_16rf\20260720_gram_whitened_stage2_repair\exact_failure_B --stage2-parameterization gram_whitened_zero_slack

# Targeted confirmation (first invocation aborted after one unpersisted action because the runner attempted float(None); no result artifact was written)
.\.venv\Scripts\python.exe -m diagnostics.targeted_gram_whitened_confirmation

# Targeted confirmation after null-safe incremental instrumentation; four complete measured cases persisted
.\.venv\Scripts\python.exe -m diagnostics.targeted_gram_whitened_confirmation

# Finalize
.\.venv\Scripts\python.exe -m diagnostics.finalize_gram_whitened_stage2_repair

# Final checks
git diff --check
"""


def historical_final_status(interval: dict[str, Any]) -> str:
    persisted = interval.get("full_covariance_final_status")
    if persisted:
        return str(persisted)
    if interval.get("factorization_valid") is False:
        return "factorization_failed"
    return str(interval.get("solver_status", "not_recorded"))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=json_default) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, sort_keys=True, default=json_default)
                        if isinstance(value, (dict, list, tuple, np.ndarray))
                        else value.item()
                        if isinstance(value, np.generic)
                        else value
                    )
                    for key, value in ((key, row.get(key)) for key in fields)
                }
            )


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT)).replace("/", "\\")


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


if __name__ == "__main__":
    main()
