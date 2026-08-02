from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from diagnostics.layer1_updates_003_004_continuation import atomic_write_json
from diagnostics.stage2_v11_actual_hbf_authority import DEFAULT_RUN_DIR
from solvers.stage2_scaled_identity import (
    V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
    V11_STAGE2_NUMERICAL_CONTRACT_HASH,
)


ROOT = Path(__file__).resolve().parents[1]
RELEASES = ROOT / "docs" / "releases"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for source in rows:
            row = {}
            for key in fields:
                value = source.get(key)
                row[key] = (
                    json.dumps(value, sort_keys=True)
                    if isinstance(value, (dict, list, tuple))
                    else value
                )
            writer.writerow(row)


def _fingerprints_equal(before: Any, after: Any) -> bool:
    return before == after


def _realization_contract(
    three: dict[str, Any], canary: dict[str, Any], negative: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": "stage2_v11_actual_hbf_realization_contract_v1",
        "stage2_numerical_schema": (
            V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA
        ),
        "stage2_numerical_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
        "covariance_basis": "identity_zero_slack_static_block_equilibrated",
        "stage2_scaling": "exact_audited_D2_fixed_diagonal_scaling",
        "realization_mapping": "actual_hbf_authoritative_psd_projection_v1",
        "provisional_covariance_authority": "diagnostic_design_object",
        "realized_covariance_authority": "factorization_input",
        "final_metric_and_reward_authority": "actual_hbf_only",
        "mapping": [
            "Hermitian symmetrization",
            "eigendecomposition",
            "deterministic zero clipping of every negative eigenvalue",
            "grouped-TTD factorization of realized covariance only"
        ],
        "dynamic_candidate_selection": False,
        "solver_retry": False,
        "fallback_solver": False,
        "scs_production_path": False,
        "actual_hbf_sensing_quality_gate": (
            "actual >= provisional - max(0.01, 0.05*abs(provisional))"
        ),
        "three_case_final_effect_passed": three["all_three_passed"],
        "historical_material_negative_control_rejected_by_final_use_gate": (
            negative["negative_control_passed"]
        ),
        "canary_24_of_24_passed": canary["all_24_passed"]
    }


def _checkpoint_evaluation_rows(
    baseline: dict[str, Any], current: dict[str, Any], comparison: dict[str, Any]
) -> list[dict[str, Any]]:
    before = {
        (row["panel"], int(row["state_id"])): row
        for row in baseline["physical_rows"]
    }
    after = {
        (row["panel"], int(row["state_id"])): row
        for row in current["physical_rows"]
    }
    reward_delta = {
        int(row["state_id"]): row for row in comparison["reward_rows"]
    }
    kl = {int(row["state_id"]): row for row in comparison["policy_rows"]}
    rows = []
    for key in before:
        old = before[key]
        new = after[key]
        state_id = key[1]
        rows.append(
            {
                "panel": key[0],
                "state_id": state_id,
                "checkpoint011_v11_reward": old["reward"],
                "checkpoint012_reward": new["reward"],
                "actual_hbf_reward_delta": (
                    reward_delta.get(state_id, {}).get(
                        "actual_hbf_reward_delta",
                        float(new["reward"]) - float(old["reward"]),
                    )
                ),
                "combined_active_head_kl": kl.get(state_id, {}).get(
                    "combined_active_head_kl"
                ),
                "checkpoint011_action_hash": old["action_hash"],
                "checkpoint012_action_hash": new["action_hash"],
                "checkpoint012_actual_hbf_valid": new[
                    "v11_all_checks_pass"
                ],
                "checkpoint012_retry_count": new["retry_count"],
                "checkpoint012_fallback_count": new["fallback_count"],
                "checkpoint012_svd_count": new["svd_count"],
                "checkpoint012_dropped_bits": float(
                    np.sum(np.asarray(new["queue_drops_bits"], dtype=float))
                ),
            }
        )
    return rows


def _markdown(summary: dict[str, Any]) -> str:
    canary = summary["canary"]
    comparison = summary["checkpoint012_evaluation"]
    optimizer = summary["update12"]["optimizer"]
    migration = summary["migration"]
    return f"""# Layer-1 Stage-2 v11 Actual-HBF Authority and Update 12

## Classification

- Primary: `{summary['primary_classification']}`
- Recommendation: `{summary['secondary_recommendation']}`
- Numerical schema: `{summary['stage2_numerical_schema']}`
- Realization mapping: `{summary['covariance_realization_mapping']}`
- Contract hash: `{summary['stage2_numerical_contract_hash']}`

## Physical Validation

The Stage-2 covariance is provisional. Every independently owned covariance is
Hermitianized and deterministically projected to the PSD cone before grouped-TTD
factorization. Final acceptance, environment metrics, and reward use actual-HBF
results only. Raw covariance PSD is diagnostic and cannot override a valid final
implementation.

- Three previously rejected prospective cases: {summary['three_case']['passed']} / {summary['three_case']['planned']} final-effect passes.
- Historical material negative control: rejected by unchanged final actual-HBF gates.
- Complete canary: {canary['actual_hbf_authority_passes']} / {canary['planned']} authority passes.
- Raw PSD passes: {canary['raw_psd_passes']} / {canary['planned']}; projected cases: {canary['projection_required']}.
- Existing prospective bundles protected: `{canary['existing_source_bundles_byte_identical']}`.
- Independent reconstructions: {canary['independent_reconstruction_passes']} / {canary['planned']}.
- Fresh-process repeatability: `{summary['repeatability']['all_checks_pass']}`.
- Step-47 production equivalence: `{summary['step47_equivalence_passed']}`.

## Migration and Update 12

- Migrated checkpoint: `{migration['migrated_checkpoint']}`.
- Migration and independent reload: `{migration['all_checks_pass']}`.
- Fresh transition hashes: `{', '.join(summary['update12']['transition_hashes'])}`.
- Actor loss: `{optimizer['actor_loss']}`; critic loss: `{optimizer['critic_loss']}`.
- Rollout mean active-head KL: `{optimizer['policy_diagnostics']['mean_combined_active_head_kl_old_to_new']}`.
- Critic post/pre MSE ratio: `{optimizer['critic_calibration']['post_to_pre_mse_ratio']}`.
- Checkpoint 012 reload: `{summary['update12']['checkpoint_reload']['all_checks_pass']}`.

## Paired Evaluation

- Endpoint mean/max KL: `{comparison['endpoint_mean_kl']}` / `{comparison['endpoint_max_kl']}`.
- Actual-HBF reward delta mean/min/linear-p10: `{comparison['actual_hbf_reward_delta_mean']}` / `{comparison['actual_hbf_reward_delta_min']}` / `{comparison['actual_hbf_reward_delta_linear_p10']}`.
- All paired gates passed: `{comparison['all_checks_pass']}`.

## Verification

- Protected sources byte-identical: `{summary['protected_sources_unchanged']}`.
- Final pytest: {summary['tests']['passed']} passed, {summary['tests']['failed']} failed, {summary['tests']['errors']} errors, {summary['tests']['skipped']} skipped.
- `git diff --check`: `{summary['git_diff_check_passed']}`.
- Checkpoint 013 created: `false`.
- Update 13 attempted: `false`.

This numerical realization migration and one-update canary do not establish
training convergence or policy superiority.
"""


def _failure_markdown(summary: dict[str, Any]) -> str:
    failure = summary["update12_failure"]
    return f"""# Layer-1 Stage-2 v11 Actual-HBF Authority and Update 12

## Classification

- Primary: `{summary['primary_classification']}`
- Recommendation: `{summary['secondary_recommendation']}`
- Numerical schema: `{summary['stage2_numerical_schema']}`
- Realization mapping: `{summary['covariance_realization_mapping']}`
- Contract hash: `{summary['stage2_numerical_contract_hash']}`

## Completed Validation

- Three formerly raw-PSD-rejected cases: 3 / 3 final actual-HBF passes.
- Historical material negative control: rejected by final actual-HBF gates.
- Complete canary: 24 / 24 final-effect passes.
- Independent reconstruction: 24 / 24.
- Fresh-process repeatability: 18 / 18.
- Checkpoint-011-v11 migration and fresh reload: passed.
- Pretraining baseline: 32 policy states, four frozen physical states, and eight held-out physical states passed with the checkpoint unchanged.

## Update-12 Stop

Fresh collection began from migrated checkpoint 011 with its preserved RNG at
global step 44. Interval 0 completed with one cold Clarabel solve and valid
actual HBF. Interval 1 produced a Clarabel `PanicException` before any Stage-2
candidate existed:

- Failure: `{failure['exception_type']}: {failure['exception_message']}`
- Failed physical-state hash: `{failure['failed_physical_state_hash']}`
- Failed channel hash: `{failure['failed_channel_hash']}`
- Failed schedule hash: `{failure['failed_schedule_hash']}`
- Failed replay package SHA-256: `{failure['full_package_sha256']}`

The exact physical state and channel existed historically, but v11 interval-0
feedback produced a new second-interval schedule. That new canonical problem
was not one of the protected D2 audit cases. The controller preserved the
failed action and stopped with no replacement, no GAE, no optimizer step, and
no checkpoint 012.

## Verification

- Migrated checkpoint unchanged: `{summary['migrated_checkpoint_unchanged']}`.
- Protected sources byte-identical: `{summary['protected_sources_unchanged']}`.
- Final pytest: {summary['tests']['passed']} passed, {summary['tests']['failed']} failed, {summary['tests']['errors']} errors, {summary['tests']['skipped']} skipped.
- `git diff --check`: `{summary['git_diff_check_passed']}`.
- Latest valid checkpoint: `{summary['latest_valid_checkpoint']}`.
- Checkpoint 012 created: `false`.
- Checkpoint 013 created: `false`.
- Update 13 attempted or authorized: `false`.

This numerical realization migration and failed one-update canary do not
establish training convergence or policy superiority.
"""


def _finalize_update12_failure(
    *,
    run_dir: Path,
    tests: dict[str, Any],
    three: dict[str, Any],
    negative: dict[str, Any],
    canary: dict[str, Any],
    repeatability: dict[str, Any],
    migration: dict[str, Any],
    baseline: dict[str, Any],
    update12: dict[str, Any],
    protected_before: dict[str, Any],
    protected_after: dict[str, Any],
) -> dict[str, Any]:
    failure_dir = run_dir / "update_012/failed_transitions/failure_000"
    failure = _json(failure_dir / "failure_summary.json")
    attempts = _json(failure_dir / "solver_attempts.json")
    failed_interval = next(row for row in attempts if row["hbf_status"] == "failed")
    complete_intervals = [row for row in attempts if row["hbf_status"] == "ok"]
    protected_unchanged = _fingerprints_equal(
        protected_before, protected_after
    )
    no_checkpoint012 = not (run_dir / "update_012/checkpoint_012").exists()
    no_checkpoint013 = not (run_dir / "update_013/checkpoint_013").exists()
    no_update13 = not (run_dir / "update_013").exists()
    closeout_checks = {
        "three_case_passed": three["all_three_passed"],
        "negative_control_passed": negative["negative_control_passed"],
        "canary_passed": canary["all_24_passed"],
        "repeatability_passed": repeatability["all_checks_pass"],
        "migration_passed": migration["all_checks_pass"],
        "baseline_passed": baseline["all_checks_pass"],
        "failure_classification_exact": (
            update12["classification"] == "FAIL_UPDATE12_V11_FINAL_EFFECT"
        ),
        "optimizer_not_attempted": update12["optimizer_attempted"] is False,
        "checkpoint_not_saved": update12["checkpoint_saved"] is False,
        "migrated_checkpoint_unchanged": update12[
            "source_checkpoint_unchanged"
        ] is True,
        "failed_action_preserved": failure["optimizer_step_forbidden"] is True,
        "no_checkpoint012": no_checkpoint012,
        "no_checkpoint013": no_checkpoint013,
        "no_update13": no_update13,
        "protected_sources_unchanged": protected_unchanged,
        "full_suite_passed": tests["failed"] == 0 and tests["errors"] == 0,
        "git_diff_check_passed": tests["git_diff_check_passed"] is True,
    }
    if not all(closeout_checks.values()):
        failed = [name for name, passed in closeout_checks.items() if not passed]
        raise RuntimeError(f"v11 failure closeout gates failed: {failed}")
    failed_attempts = failed_interval.get("stage2_candidate_attempts", [])
    failure_detail = {
        "global_step": failure["global_step"],
        "completed_interval_count": len(complete_intervals),
        "failed_interval_index": failed_interval["interval_index"],
        "exception_type": "PanicException",
        "exception_message": failed_interval["first_failed_invariant"],
        "failed_physical_state_hash": failed_interval["physical_state_hash"],
        "failed_channel_hash": failed_interval["channel_hash"],
        "failed_schedule_hash": failed_interval["schedule_hash"],
        "stage2_candidate_count": len(failed_attempts),
        "accepted_transition_count": 0,
        "full_package_sha256": failure["full_package_sha256"],
        "full_package_path": str(
            (failure_dir / "full_replay_package.pkl").resolve()
        ),
        "failed_action_discarded": False,
        "replacement_collected": False,
        "gae_attempted": False,
        "actor_optimizer_steps": 0,
        "critic_optimizer_steps": 0,
    }
    summary = {
        "schema_version": "stage2_v11_actual_hbf_update12_failure_closeout_v1",
        "primary_classification": "FAIL_UPDATE12_V11_FINAL_EFFECT",
        "secondary_recommendation": "HOLD_FOR_V11_NUMERICAL_FIX",
        "source_commit": "1475e198e07065d1c9db6ca804c078a58796a2a9",
        "checkpoint011_aggregate_hash": "92538056254a7577d3c03e843bbe3451f01326a1903f545e9bd0ddad5b4d1645",
        "stage2_numerical_schema": V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
        "covariance_realization_mapping": "actual_hbf_authoritative_psd_projection_v1",
        "stage2_numerical_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
        "three_case_passed": True,
        "negative_control_passed": True,
        "canary_24_of_24_passed": True,
        "reconstruction_24_of_24_passed": True,
        "repeatability_18_of_18_passed": True,
        "migration_passed": True,
        "pretraining_baseline": {
            "checkpoint": baseline["checkpoint"],
            "policy32_count": baseline["policy32_count"],
            "frozen_count": baseline["frozen_count"],
            "heldout8_count": baseline["heldout8_count"],
            "evaluation_hash": baseline["evaluation_hash"],
            "checkpoint_unchanged": baseline["checkpoint_unchanged"],
        },
        "update12_failure": failure_detail,
        "migrated_checkpoint_unchanged": True,
        "protected_sources_unchanged": True,
        "tests": tests,
        "git_diff_check_passed": True,
        "latest_valid_checkpoint": migration["migrated_checkpoint"],
        "complete_unconsumed_v11_transition_count": 0,
        "failed_v11_replay_package_exists": True,
        "checkpoint012_created": False,
        "checkpoint013_created": False,
        "update13_authorized": False,
        "update13_attempted": False,
        "convergence_claimed": False,
        "policy_superiority_claimed": False,
        "closeout_checks": closeout_checks,
        "closeout_checks_pass": True,
        "task_passed": False,
    }

    _copy(
        run_dir / "three_case_final_effect.csv",
        RELEASES / "layer1_stage2_v11_three_case_final_effect.csv",
    )
    _copy(
        run_dir / "canary_results.csv",
        RELEASES / "layer1_stage2_v11_canary_results.csv",
    )
    _copy(
        run_dir / "reconstruction_results.csv",
        RELEASES / "layer1_stage2_v11_reconstruction_results.csv",
    )
    _copy(
        run_dir / "repeatability.csv",
        RELEASES / "layer1_stage2_v11_repeatability.csv",
    )
    _copy(
        run_dir / "migration_contract.json",
        RELEASES / "layer1_stage2_v11_migration_contract.json",
    )
    atomic_write_json(
        RELEASES / "layer1_stage2_v11_realization_contract.json",
        _realization_contract(three, canary, negative),
    )
    _write_csv(
        RELEASES / "layer1_stage2_v11_update12_transitions.csv",
        [
            {
                "global_step": failure_detail["global_step"],
                "status": "FAILED_BEFORE_TRANSITION_ACCEPTANCE",
                "completed_interval_count": failure_detail[
                    "completed_interval_count"
                ],
                "failed_interval_index": failure_detail[
                    "failed_interval_index"
                ],
                "failed_physical_state_hash": failure_detail[
                    "failed_physical_state_hash"
                ],
                "failed_channel_hash": failure_detail["failed_channel_hash"],
                "failed_schedule_hash": failure_detail["failed_schedule_hash"],
                "exception": failure_detail["exception_message"],
                "accepted_transition_count": 0,
                "optimizer_attempted": False,
                "checkpoint012_created": False,
            }
        ],
    )
    _write_csv(
        RELEASES / "layer1_stage2_v11_checkpoint012_evaluation.csv",
        [
            {
                "status": "NOT_RUN_NO_CHECKPOINT012",
                "reason": "Update-12 failed at global step 44 interval 1",
                "checkpoint012_created": False,
                "update13_authorized": False,
            }
        ],
    )
    atomic_write_json(
        RELEASES / "layer1_stage2_v11_actual_hbf_update12_summary.json",
        summary,
    )
    (RELEASES / "layer1_stage2_v11_actual_hbf_update12.md").write_text(
        _failure_markdown(summary), encoding="utf-8"
    )
    atomic_write_json(run_dir / "final_summary.json", summary)
    return summary


def finalize(run_dir: Path, tests_path: Path) -> dict[str, Any]:
    three = _json(run_dir / "three_case_final_effect_summary.json")
    negative = _json(run_dir / "material_negative_control.json")
    canary = _json(run_dir / "canary_summary.json")
    repeatability = _json(run_dir / "repeatability_summary.json")
    migration = _json(run_dir / "migration_contract.json")
    update12 = _json(run_dir / "update_012/accepted_update_result.json")
    baseline = _json(run_dir / "pretraining_v11_evaluation_summary.json")
    protected_before = _json(run_dir / "protected_before.json")
    protected_after = _json(run_dir / "protected_after.json")
    tests = _json(tests_path)
    if not update12["all_checks_pass"]:
        return _finalize_update12_failure(
            run_dir=run_dir,
            tests=tests,
            three=three,
            negative=negative,
            canary=canary,
            repeatability=repeatability,
            migration=migration,
            baseline=baseline,
            update12=update12,
            protected_before=protected_before,
            protected_after=protected_after,
        )
    current = _json(run_dir / "checkpoint012_evaluation_summary.json")
    comparison = _json(run_dir / "checkpoint012_paired_comparison.json")
    protected_unchanged = _fingerprints_equal(
        protected_before, protected_after
    )
    checks = {
        "three_case": three["all_three_passed"],
        "negative_control": negative["negative_control_passed"],
        "canary": canary["all_24_passed"],
        "repeatability": repeatability["all_checks_pass"],
        "migration": migration["all_checks_pass"],
        "pretraining_evaluation": baseline["all_checks_pass"],
        "update12": update12["all_checks_pass"],
        "checkpoint012_evaluation": current["all_checks_pass"],
        "paired_comparison": comparison["all_checks_pass"],
        "protected_sources": protected_unchanged,
        "full_suite": tests["failed"] == 0 and tests["errors"] == 0,
        "git_diff_check": tests["git_diff_check_passed"] is True,
        "no_checkpoint013": not (run_dir / "update_013/checkpoint_013").exists(),
        "no_update13": not (run_dir / "update_013").exists(),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"v11 finalization gates failed: {failed}")
    three_compact = {key: value for key, value in three.items() if key != "rows"}
    three_compact["case_results"] = [
        {
            key: row[key]
            for key in (
                "case_id",
                "raw_minimum_eigenvalue",
                "raw_negative_spectral_mass",
                "aggregate_projection_correction",
                "provisional_sensing",
                "actual_hbf_sensing",
                "actual_hbf_power_w",
                "actual_hbf_gamma_fraction",
                "actual_hbf_active_rate_fraction",
                "final_reward",
                "authoritative_acceptance_passed",
            )
        }
        for row in three["rows"]
    ]
    canary_compact = {
        key: value
        for key, value in canary.items()
        if key not in {"rows", "reconstruction_rows"}
    }
    repeatability_compact = {
        key: value for key, value in repeatability.items() if key != "rows"
    }
    migration_compact = {
        "schema_version": migration["schema_version"],
        "source_checkpoint": migration["source_checkpoint"],
        "migrated_checkpoint": migration["migrated_checkpoint"],
        "checks": migration["checks"],
        "source_checkpoint_unchanged": migration["checks"][
            "source_checkpoint_unchanged"
        ],
        "fresh_reload_checks": migration["fresh_reload"]["checks"],
        "file_hashes": migration["fresh_reload"]["file_hashes"],
        "actor_parameter_hash": migration["fresh_reload"][
            "actor_parameter_hash"
        ],
        "critic_parameter_hash": migration["fresh_reload"][
            "critic_parameter_hash"
        ],
        "scheduler_calibration_hash": migration["fresh_reload"][
            "scheduler_calibration_hash"
        ],
        "all_checks_pass": migration["all_checks_pass"],
    }
    baseline_compact = {
        key: baseline[key]
        for key in (
            "schema_version",
            "checkpoint",
            "checkpoint_file_hashes",
            "checkpoint_unchanged",
            "heldout_manifest_hash",
            "policy32_count",
            "frozen_count",
            "heldout8_count",
            "evaluation_hash",
            "all_checks_pass",
        )
    }
    update12_compact = {
        key: update12[key]
        for key in (
            "schema_version",
            "classification",
            "checkpoint_saved",
            "checkpoint",
            "checkpoint_file_hashes",
            "transition_hashes",
            "on_policy_integrity",
            "optimizer",
            "checkpoint_reload",
            "partial_unconsumed_batch_exists",
            "source_checkpoint_unchanged",
            "wall_seconds",
            "all_checks_pass",
        )
    }
    comparison_compact = {
        key: value
        for key, value in comparison.items()
        if key not in {"policy_rows", "reward_rows"}
    }
    summary = {
        "schema_version": "stage2_v11_actual_hbf_update12_closeout_v1",
        "primary_classification": "PASS_V11_ACTUAL_HBF_AUTHORITY_AND_UPDATE12",
        "secondary_recommendation": "READY_TO_RESUME_MEDIUM_PILOT_AT_UPDATE13",
        "source_commit": "1475e198e07065d1c9db6ca804c078a58796a2a9",
        "checkpoint011_aggregate_hash": "92538056254a7577d3c03e843bbe3451f01326a1903f545e9bd0ddad5b4d1645",
        "stage2_numerical_schema": V11_ACTUAL_HBF_AUTHORITY_STAGE2_NUMERICAL_SCHEMA,
        "covariance_realization_mapping": "actual_hbf_authoritative_psd_projection_v1",
        "stage2_numerical_contract_hash": V11_STAGE2_NUMERICAL_CONTRACT_HASH,
        "three_case": three_compact,
        "historical_negative_control": negative,
        "canary": canary_compact,
        "repeatability": repeatability_compact,
        "step47_equivalence_passed": next(
            row["repeatability_pass"]
            for row in repeatability["case_summaries"]
            if row["case_id"] == "STEP47"
        ),
        "migration": migration_compact,
        "pretraining_evaluation": baseline_compact,
        "update12": update12_compact,
        "checkpoint012_evaluation": comparison_compact,
        "protected_sources_unchanged": protected_unchanged,
        "retired_artifact_manifest": (
            "docs/releases/layer1_stage2_v11_retired_artifacts.json"
        ),
        "tests": tests,
        "git_diff_check_passed": True,
        "latest_valid_checkpoint": update12["checkpoint"],
        "partial_unconsumed_v11_batch_exists": False,
        "update13_authorized_by_this_task": False,
        "checkpoint013_created": False,
        "update13_attempted": False,
        "convergence_claimed": False,
        "policy_superiority_claimed": False,
        "checks": checks,
        "all_checks_pass": True,
    }

    _copy(
        run_dir / "three_case_final_effect.csv",
        RELEASES / "layer1_stage2_v11_three_case_final_effect.csv",
    )
    _copy(
        run_dir / "canary_results.csv",
        RELEASES / "layer1_stage2_v11_canary_results.csv",
    )
    _copy(
        run_dir / "reconstruction_results.csv",
        RELEASES / "layer1_stage2_v11_reconstruction_results.csv",
    )
    _copy(
        run_dir / "repeatability.csv",
        RELEASES / "layer1_stage2_v11_repeatability.csv",
    )
    _copy(
        run_dir / "migration_contract.json",
        RELEASES / "layer1_stage2_v11_migration_contract.json",
    )
    _copy(
        run_dir / "update_012/rollout_transitions_update_012.csv",
        RELEASES / "layer1_stage2_v11_update12_transitions.csv",
    )
    _write_csv(
        RELEASES / "layer1_stage2_v11_checkpoint012_evaluation.csv",
        _checkpoint_evaluation_rows(baseline, current, comparison),
    )
    atomic_write_json(
        RELEASES / "layer1_stage2_v11_realization_contract.json",
        _realization_contract(three, canary, negative),
    )
    atomic_write_json(
        RELEASES / "layer1_stage2_v11_actual_hbf_update12_summary.json",
        summary,
    )
    (RELEASES / "layer1_stage2_v11_actual_hbf_update12.md").write_text(
        _markdown(summary), encoding="utf-8"
    )
    atomic_write_json(run_dir / "final_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--tests", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = finalize(args.run_dir.resolve(), args.tests.resolve())
    checks_pass = summary.get(
        "all_checks_pass", summary.get("closeout_checks_pass", False)
    )
    print(
        json.dumps(
            {
                "classification": summary["primary_classification"],
                "closeout_checks_pass": checks_pass,
                "task_passed": summary.get("task_passed", checks_pass),
            }
        )
    )


if __name__ == "__main__":
    main()
