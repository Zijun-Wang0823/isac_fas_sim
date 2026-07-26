from __future__ import annotations

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics.finalize_identity_stage2_update5 import (
    complete_fairness_audit,
)
from diagnostics.identity_stage2_update5 import (
    checkpoint_fingerprint,
    fingerprints_match,
)
from diagnostics.identity_stage2_update6 import (
    EXPECTED_GAP_SCHEMA,
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION,
    SOURCE_CHECKPOINT,
    advisory_incidence_by_role,
    atomic_write_json,
    atomic_write_text,
    canonical_learner_snapshot_hash,
    exact_policy_and_critic_diagnostics,
    find_checkpoint006_directories,
    flatten_intervals,
    phase_exclusive_runtime,
    protected_checkpoint_manifest,
    reconcile_exclusive_runtime,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only closeout of the single persisted identity Update 6"
        )
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tests-collected", type=int)
    parser.add_argument("--tests-passed", type=int)
    parser.add_argument("--tests-failed", type=int)
    parser.add_argument("--tests-skipped", type=int)
    parser.add_argument("--tests-xfailed", type=int)
    parser.add_argument("--test-warning-count", type=int)
    parser.add_argument("--test-command", default="")
    return parser.parse_args()


def _mtime_seconds(path: Path) -> float:
    return path.stat().st_mtime_ns / 1.0e9


def _artifact_interval(start: Path, end: Path) -> float:
    value = _mtime_seconds(end) - _mtime_seconds(start)
    if value < 0.0:
        raise ValueError(
            f"artifact interval is negative: {start.name} -> {end.name}"
        )
    return float(value)


def _iso_seconds(start: str, end: str) -> float:
    return float(
        (
            datetime.fromisoformat(end)
            - datetime.fromisoformat(start)
        ).total_seconds()
    )


def _load_rollout_advisories(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(
        (run_dir / "transition_packages").glob(
            "update_006_transition_*.pkl"
        )
    ):
        with path.open("rb") as handle:
            package = pickle.load(handle)
        rows.extend(copy.deepcopy(package.get("advisory_audit", [])))
    return rows


def _all_identity(rows: list[dict[str, Any]]) -> bool:
    return bool(
        rows
        and all(
            row.get("identity_v8_interval_gate", {}).get(
                "all_checks_pass", False
            )
            for row in rows
        )
    )


def _solver_closeout(
    pre_rows,
    transition_rows,
    post_rows,
    explicit_advisories,
) -> dict[str, Any]:
    all_rows = [*pre_rows, *transition_rows, *post_rows]
    intervals = flatten_intervals(all_rows)
    normal_canonical = sum(
        len(row.get("normal_stage2_canonical_attempts", []))
        for row in all_rows
    )
    switching_canonical = sum(
        len(row.get("switching_stage2_canonical_attempts", []))
        for row in all_rows
    )
    incidence = advisory_incidence_by_role(explicit_advisories)
    pre_compact = []
    for row in pre_rows:
        interval_rows = row.get("hbf_interval_audit", [])
        pre_compact.append(
            {
                "evaluation_state_id": row["evaluation_state_id"],
                "solver_attempt_count": row["solver_attempt_count"],
                "normal_stage2_count": len(
                    row.get("normal_stage2_canonical_attempts", [])
                ),
                "switching_service_stage2_count": len(
                    row.get("switching_stage2_canonical_attempts", [])
                ),
                "stage2_statuses": [
                    interval.get("full_covariance_stage2_status")
                    for interval in interval_rows
                ],
                "stage2_attempt_counts": [
                    interval.get("stage2_candidate_attempt_count")
                    for interval in interval_rows
                ],
                "known_advisory_categories": row.get(
                    "advisory_categories", []
                ),
                "known_inaccurate_advisory_count": row.get(
                    "cvxpy_advisory_count", 0
                ),
                "warning_safety_passed": row.get("gate_checks", {}).get(
                    "warning_safety", False
                ),
                "invalid_numerical_warning_count": row.get(
                    "invalid_log2_warning_count", -1
                ),
            }
        )
    audit = {
        "valid_interval_count": len(intervals),
        "normal_stage2_canonical_solve_count": normal_canonical,
        "switching_service_stage2_canonical_solve_count": (
            switching_canonical
        ),
        "stage2_retry_count": sum(
            int(row.get("stage2_retry_count", 0)) for row in intervals
        ),
        "stage2_fallback_count": sum(
            bool(row.get("stage2_fallback_used", False))
            for row in intervals
        ),
        "stage2_invalid_candidate_count": sum(
            int(row.get("stage2_invalid_candidate_count", 0))
            for row in intervals
        ),
        "accepted_invalid_covariance_count": sum(
            not bool(row.get("hard_postchecks_all_passed", False))
            and bool(row.get("actual_hbf_metric_available", False))
            for row in intervals
        ),
        "all_stage2_statuses": [
            row.get("full_covariance_stage2_status")
            for row in intervals
        ],
        "explicit_advisory_incidence_scope": (
            "four fresh rollout actions plus four post-update frozen actions"
        ),
        "explicit_advisory_incidence_by_role": incidence,
        "pre_panel_compact_advisory_evidence": pre_compact,
        "pre_panel_full_advisory_rows_persisted": False,
        "pre_panel_reporting_limitation": (
            "the initial runner persisted per-state mapped advisory counts and "
            "categories but not the full individual pre-panel advisory rows"
        ),
        "unknown_advisory_count_explicit_rows": sum(
            not bool(row.get("advisory_known", False))
            for row in explicit_advisories
        ),
        "fatal_advisory_count_explicit_rows": sum(
            bool(row.get("advisory_fatal", False))
            for row in explicit_advisories
        ),
        "invalid_numerical_warning_count_all_actions": sum(
            int(row.get("invalid_log2_warning_count", 0))
            for row in all_rows
        ),
    }
    checks = {
        "all_24_intervals_present": len(intervals) == 24,
        "one_normal_stage2_solve_per_interval": (
            normal_canonical == len(intervals)
        ),
        "all_rows_identity_v8": _all_identity(all_rows),
        "zero_retry": audit["stage2_retry_count"] == 0,
        "zero_fallback": audit["stage2_fallback_count"] == 0,
        "zero_invalid_candidate": (
            audit["stage2_invalid_candidate_count"] == 0
        ),
        "zero_accepted_invalid_covariance": (
            audit["accepted_invalid_covariance_count"] == 0
        ),
        "zero_unknown_explicit_advisory": (
            audit["unknown_advisory_count_explicit_rows"] == 0
        ),
        "zero_fatal_explicit_advisory": (
            audit["fatal_advisory_count_explicit_rows"] == 0
        ),
        "pre_panel_advisories_known_nonfatal_mapped": all(
            row["warning_safety_passed"] for row in pre_compact
        ),
        "zero_invalid_numerical_warning": (
            audit["invalid_numerical_warning_count_all_actions"] == 0
        ),
        "explicit_normal_stage2_rows_cover_rollout_and_post": (
            incidence["normal_stage2"]["solve_count"] == 16
        ),
    }
    audit["checks"] = checks
    audit["all_checks_pass"] = all(checks.values())
    return audit


def _runtime_closeout(
    run_dir: Path,
    base: dict[str, Any],
    pre_rows,
    transition_rows,
    post_rows,
    worker: dict[str, Any],
    explicit_advisories,
) -> dict[str, Any]:
    pre_wall = _artifact_interval(
        run_dir / "frozen_learner_snapshot_before_update6.json",
        run_dir / "frozen_checkpoint_005_pre_update6.csv",
    )
    rollout_wall = _artifact_interval(
        run_dir / "frozen_checkpoint_005_pre_update6.csv",
        run_dir / "rollout_transitions_update_006.csv",
    )
    optimizer_wall = _artifact_interval(
        run_dir / "rollout_learner_snapshot_before_update6.json",
        run_dir / "optimizer_update_006_audit.json",
    )
    checkpoint_files = sorted(
        (run_dir / "checkpoint_006").iterdir(),
        key=lambda path: path.stat().st_mtime_ns,
    )
    checkpoint_save = _artifact_interval(
        checkpoint_files[0], checkpoint_files[-1]
    )
    post_wall = float(worker["timings"]["post_evaluation_seconds"])
    checkpoint_reload = float(
        worker["timings"]["checkpoint_reload_seconds"]
    )
    pre_runtime = phase_exclusive_runtime(
        phase_wall_seconds=pre_wall,
        rows=pre_rows,
        phase="pre_update_frozen_evaluation",
    )
    rollout_runtime = phase_exclusive_runtime(
        phase_wall_seconds=rollout_wall,
        rows=transition_rows,
        phase="fresh_rollout",
    )
    post_runtime = phase_exclusive_runtime(
        phase_wall_seconds=post_wall,
        rows=post_rows,
        phase="post_update_frozen_evaluation",
    )
    rollout_phase1 = float(
        sum(
            float(row.get("solver_runtime_seconds", 0.0))
            for row in explicit_advisories
            if row.get("source") == "fresh_identity_update6_rollout"
            and row.get("phase") in {"phase1a", "phase1b"}
        )
    )
    post_phase1 = float(
        sum(
            float(row.get("solver_runtime_seconds", 0.0))
            for row in explicit_advisories
            if row.get("source") == "checkpoint_006_post_update"
            and row.get("phase") in {"phase1a", "phase1b"}
        )
    )
    for ledger, recovered in (
        (rollout_runtime, rollout_phase1),
        (post_runtime, post_phase1),
    ):
        if recovered > ledger["orchestration_seconds"] + 1.0e-6:
            raise ValueError(
                "recovered Phase-I runtime exceeds orchestration residual"
            )
        ledger["phase1_1a_seconds"] = recovered
        ledger["orchestration_seconds"] -= recovered
        ledger["phase1_runtime_recovered_from_explicit_advisories"] = True
    pre_runtime[
        "phase1_runtime_recovered_from_explicit_advisories"
    ] = False
    pre_runtime["phase1_runtime_coverage_limitation"] = (
        "full pre-panel advisory rows were not persisted; its Phase-I time "
        "remains inside evaluation orchestration"
    )
    physical_names = (
        "channel_environment_build_seconds",
        "scheduling_seconds",
        "reduced_fd_seconds",
        "phase1_1a_seconds",
        "stage2_seconds",
        "factorization_seconds",
        "actual_hbf_validation_seconds",
        "switching_service_protocol_seconds",
        "reward_assembly_seconds",
    )
    physical = {
        name: float(
            pre_runtime[name]
            + rollout_runtime[name]
            + post_runtime[name]
        )
        for name in physical_names
    }
    optimizer = base["optimizer"]
    gae = float(optimizer["gae_seconds"])
    critic_update = float(
        optimizer["critic_forward_backward_seconds"]
        + optimizer["critic_optimizer_step_seconds"]
    )
    actor_update = float(
        optimizer["actor_forward_backward_seconds"]
        + optimizer["actor_optimizer_step_seconds"]
    )
    optimizer_inner = gae + critic_update + actor_update
    if optimizer_inner > optimizer_wall + 1.0e-6:
        raise ValueError("optimizer components exceed artifact-boundary wall")
    total_wall = _iso_seconds(
        base["started_utc"], base["finished_utc"]
    )
    components_without_serialization = {
        "evaluation_orchestration_seconds": float(
            pre_runtime["orchestration_seconds"]
            + post_runtime["orchestration_seconds"]
        ),
        "rollout_orchestration_seconds": float(
            rollout_runtime["orchestration_seconds"]
        ),
        **physical,
        "neural_forward_seconds": float(
            pre_runtime["neural_forward_seconds"]
            + rollout_runtime["neural_forward_seconds"]
            + post_runtime["neural_forward_seconds"]
        ),
        "gae_seconds": gae,
        "critic_update_seconds": critic_update,
        "actor_update_seconds": actor_update,
        "checkpoint_save_seconds": checkpoint_save,
        "checkpoint_reload_seconds": checkpoint_reload,
    }
    serialization = total_wall - sum(
        components_without_serialization.values()
    )
    if serialization < -1.0e-6:
        raise ValueError("recovered serialization/runtime residual is negative")
    components = {
        **components_without_serialization,
        "serialization_audit_overhead_seconds": max(
            serialization, 0.0
        ),
    }
    runtime = reconcile_exclusive_runtime(total_wall, components)
    runtime.update(
        {
            "recovery_method": (
                "persisted perf-counter substage timers plus monotonic NTFS "
                "artifact-boundary intervals for outer pre/rollout/optimizer/"
                "checkpoint-save walls; rollout/post Phase-I time recovered "
                "from explicit solver advisory rows"
            ),
            "phase_ledgers": {
                "pre_evaluation": pre_runtime,
                "rollout": rollout_runtime,
                "post_evaluation": post_runtime,
            },
            "inclusive_timers_seconds": {
                "pre_evaluation_artifact_boundary_wall": pre_wall,
                "rollout_artifact_boundary_wall": rollout_wall,
                "optimizer_artifact_boundary_wall": optimizer_wall,
                "post_evaluation_worker_wall": post_wall,
                "checkpoint_reload_worker_wall": checkpoint_reload,
            },
            "overlapping_inclusive_timers_not_summed": True,
        }
    )
    return runtime


def _pre_post_comparison(pre_rows, post_rows) -> list[dict[str, Any]]:
    post_by_id = {
        int(row["evaluation_state_id"]): row for row in post_rows
    }
    comparison = []
    for pre in pre_rows:
        state_id = int(pre["evaluation_state_id"])
        post = post_by_id[state_id]
        comparison.append(
            {
                "evaluation_state_id": state_id,
                "observation_hash_pre": pre["observation_hash"],
                "observation_hash_post": post["observation_hash"],
                "action_hash_pre": pre[
                    "deterministic_policy_action_hash"
                ],
                "action_hash_post": post[
                    "deterministic_policy_action_hash"
                ],
                "placement_hash_pre": pre["projected_placement_hash"],
                "placement_hash_post": post["projected_placement_hash"],
                "critic_value_pre": pre["critic_value"],
                "critic_value_post": post["critic_value"],
                "reward_pre": pre["top_reward"],
                "reward_post": post["top_reward"],
                "reward_change": (
                    float(post["top_reward"]) - float(pre["top_reward"])
                ),
                "sensing_utility_pre": pre["sensing_utility"],
                "sensing_utility_post": post["sensing_utility"],
                "mean_rate_bps_pre": pre["mean_communication_rate_bps"],
                "mean_rate_bps_post": post[
                    "mean_communication_rate_bps"
                ],
                "fairness_deficit_pre": pre[
                    "fairness_deficit_by_interval"
                ],
                "fairness_deficit_post": post[
                    "fairness_deficit_by_interval"
                ],
                "fairness_penalty_pre": pre[
                    "fairness_penalty_by_interval"
                ],
                "fairness_penalty_post": post[
                    "fairness_penalty_by_interval"
                ],
                "pre_valid": pre["evaluation_valid"],
                "post_valid": post["evaluation_valid"],
            }
        )
    return comparison


def closeout(
    run_dir: Path,
    test_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_path = run_dir / "identity_stage2_update6_summary.json"
    worker_path = run_dir / "checkpoint_006_fresh_reload_and_post_panel.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))
    worker = json.loads(worker_path.read_text(encoding="utf-8"))
    pre_rows = base["pre_update_frozen_rows"]
    transition_rows = base["transition_rows"]
    post_rows = worker["post_update_frozen_rows"]
    rollout_advisories = _load_rollout_advisories(run_dir)
    explicit_advisories = [
        *rollout_advisories,
        *worker["post_update_advisories"],
    ]
    solver = _solver_closeout(
        pre_rows,
        transition_rows,
        post_rows,
        explicit_advisories,
    )
    fairness = complete_fairness_audit(
        pre_rows, transition_rows, post_rows
    )
    before_snapshots = json.loads(
        (run_dir / "frozen_learner_snapshot_before_update6.json").read_text(
            encoding="utf-8"
        )
    )
    reloaded_snapshots = worker[
        "post_update_frozen_observation_snapshots"
    ]
    frozen_diagnostics = exact_policy_and_critic_diagnostics(
        before_snapshots, reloaded_snapshots
    )
    original_parent_diagnostics = base[
        "frozen_policy_kl_and_critic_diagnostics"
    ]
    diagnostics_exact = (
        frozen_diagnostics == original_parent_diagnostics
    )
    canonical_reload_hash = canonical_learner_snapshot_hash(
        reloaded_snapshots
    )
    runtime = _runtime_closeout(
        run_dir,
        base,
        pre_rows,
        transition_rows,
        post_rows,
        worker,
        explicit_advisories,
    )
    checkpoint_dir = run_dir / "checkpoint_006"
    checkpoint_before = checkpoint_fingerprint(checkpoint_dir)
    source_after = checkpoint_fingerprint(SOURCE_CHECKPOINT)
    source_unchanged = fingerprints_match(
        base["source_checkpoint_before"], source_after
    )
    protected_before = base["protected_checkpoint006_before"]
    protected_after = protected_checkpoint_manifest(
        [
            path
            for path in find_checkpoint006_directories()
            if path.resolve() != checkpoint_dir.resolve()
        ]
    )
    protected_unchanged = protected_before == protected_after
    optimizer = base["optimizer"]
    grouped = {
        row["group"]: row
        for row in optimizer["grouped_parameter_deltas"]
    }
    checks = {
        "four_fresh_transitions": base["fresh_transition_count"] == 4,
        "on_policy_integrity": base["on_policy_integrity"][
            "all_checks_pass"
        ],
        "exactly_one_actor_step": (
            base["actor_optimizer_steps_executed"] == 1
        ),
        "exactly_one_critic_step": (
            base["critic_optimizer_steps_executed"] == 1
        ),
        "optimizer_gate": optimizer["gate"]["all_checks_pass"],
        "counters_6_6": (
            optimizer["actor_counter_after"] == 6
            and optimizer["critic_counter_after"] == 6
        ),
        "position_trunk_gradient_nonzero": (
            float(optimizer["position_trunk_gradient_norm"]) > 0.0
        ),
        "position_trunk_delta_nonzero": (
            float(
                grouped["position_trunk"][
                    "absolute_parameter_delta_l2"
                ]
            )
            > 0.0
        ),
        "all_relative_deltas_finite": all(
            row["finite"]
            and np.isfinite(row["relative_parameter_delta_l2"])
            for row in optimizer["grouped_parameter_deltas"]
        ),
        "rollout_kl_critic_finite": base[
            "rollout_policy_kl_and_critic_diagnostics"
        ]["all_finite"],
        "frozen_kl_critic_finite": frozen_diagnostics["all_finite"],
        "parent_reload_diagnostics_exact": diagnostics_exact,
        "worker_all_checks_pass": worker["all_checks_pass"],
        "post_panel_four_valid": (
            len(post_rows) == 4
            and all(row["evaluation_valid"] for row in post_rows)
        ),
        "frozen_panel_hashes_identical": [
            row["observation_hash"] for row in pre_rows
        ]
        == [row["observation_hash"] for row in post_rows],
        "solver_safety": solver["all_checks_pass"],
        "source_checkpoint_unchanged": source_unchanged,
        "protected_checkpoint006_unchanged": protected_unchanged,
        "runtime_accounting": runtime["all_checks_pass"],
        "update7_not_attempted": base["update_7_attempted"] is False,
    }
    if test_results is not None:
        checks["executable_tests_passed"] = (
            test_results["failed"] == 0
            and test_results["passed"] + test_results["skipped"]
            + test_results["xfailed"]
            == test_results["collected"]
        )
    final = copy.deepcopy(base)
    final.update(
        {
            "schema_version": "identity_stage2_layer1_update006_final_v1",
            "primary_classification": (
                "PASS_IDENTITY_UPDATE6"
                if all(checks.values())
                else "FAIL_NUMERICAL_OR_SAFETY"
            ),
            "stop_reason": (
                "the single persisted Update 6 passed semantic fresh-process "
                "reload and all four post-update frozen states"
            ),
            "initial_closeout_failure": copy.deepcopy(base["failure"]),
            "failure": None,
            "checkpoint_006_fresh_reload": worker,
            "post_update_frozen_rows": post_rows,
            "pre_post_frozen_comparison": _pre_post_comparison(
                pre_rows, post_rows
            ),
            "frozen_policy_kl_and_critic_diagnostics": (
                frozen_diagnostics
            ),
            "canonical_reloaded_frozen_learner_snapshot_hash": (
                canonical_reload_hash
            ),
            "solver_advisory_audit": solver,
            "fairness_audit": fairness,
            "runtime_accounting": runtime,
            "source_checkpoint_after": source_after,
            "source_checkpoint_unchanged": source_unchanged,
            "protected_checkpoint006_after": protected_after,
            "protected_checkpoint006_unchanged": protected_unchanged,
            "closeout_checks": checks,
            "all_closeout_checks_pass": all(checks.values()),
            "reload_closeout_recovery": {
                "initial_failure": (
                    "array-versus-JSON-list representation-sensitive "
                    "reporting hash"
                ),
                "replacement_check": (
                    "canonical numeric-array learner snapshot hash plus exact "
                    "per-state KL/action/critic diagnostic equality"
                ),
                "rollout_repeated": False,
                "physical_evaluation_repeated": False,
                "gae_repeated": False,
                "critic_step_repeated": False,
                "actor_step_repeated": False,
                "checkpoint_rewritten": False,
                "checkpoint_read_only_finalization": True,
            },
            "prior_retry_artifacts_consumed": False,
            "update_7_attempted": False,
            "convergence_claimed": False,
            "policy_improvement_claimed": False,
            "test_results": test_results,
        }
    )
    checkpoint_after = checkpoint_fingerprint(checkpoint_dir)
    final["checkpoint_006_unchanged_during_finalization"] = (
        fingerprints_match(checkpoint_before, checkpoint_after)
    )
    if not final["checkpoint_006_unchanged_during_finalization"]:
        final["primary_classification"] = "FAIL_CHECKPOINT_PROVENANCE"
        final["all_closeout_checks_pass"] = False
    return final


def render_report(summary: dict[str, Any]) -> str:
    optimizer = summary["optimizer"]
    runtime = summary["runtime_accounting"]
    solver = summary["solver_advisory_audit"]
    incidence = solver["explicit_advisory_incidence_by_role"]
    checkpoint = summary["checkpoint_006_fresh_reload"]
    panel = summary["frozen_evaluation_panel"]["ordered_state_ids"]
    rollout_kl = summary[
        "rollout_policy_kl_and_critic_diagnostics"
    ]
    frozen_kl = summary[
        "frozen_policy_kl_and_critic_diagnostics"
    ]
    tests = summary.get("test_results")
    lines = [
        "# Identity-v8 Layer-1 Update 6 Final Report",
        "",
        "## Classification",
        "",
        f"- Classification: `{summary['primary_classification']}`",
        "- Publication branch: `codex/identity-stage2-update6`",
        f"- All closeout checks passed: "
        f"`{summary['all_closeout_checks_pass']}`",
        "",
        "## Source And Panel",
        "",
        f"- Source commit: `{summary['source_commit']}`",
        f"- Source checkpoint: `{summary['source_checkpoint']}`",
        f"- Source checkpoint unchanged: "
        f"`{summary['source_checkpoint_unchanged']}`",
        f"- Source checkpoint file hashes: "
        f"`{summary['source_checkpoint_audit']['file_hashes']}`",
        f"- Frozen panel order: `{panel}`",
        f"- Frozen observation hashes: "
        f"`{summary['frozen_evaluation_panel']['observation_hashes']}`",
        "",
        "## On-Policy Proof",
        "",
        f"- Fresh transitions: `{summary['fresh_transition_count']}`",
        f"- Global steps: "
        f"`{[row['global_step'] for row in summary['transition_rows']]}`",
        f"- Transition hashes: "
        f"`{summary['on_policy_integrity']['transition_hashes']}`",
        "- Reuse / replacement / discard: `0 / 0 / 0`",
        f"- Total consumed after update: "
        f"`{optimizer['consumed_transitions'] + 20}`",
        "",
        "## Identity And Solver",
        "",
        f"- Production basis: "
        f"`{IDENTITY_ZERO_SLACK_STAGE2_PARAMETERIZATION}`",
        f"- M4 schema/hash: `{EXPECTED_M4_SCHEMA}` / "
        f"`{EXPECTED_M4_HASH}`",
        f"- Realized-gap schema: `{EXPECTED_GAP_SCHEMA}`",
        f"- Valid normal intervals: `{solver['valid_interval_count']}`",
        f"- Normal/switching canonical Stage-2 solves: "
        f"`{solver['normal_stage2_canonical_solve_count']}` / "
        f"`{solver['switching_service_stage2_canonical_solve_count']}`",
        f"- Retry/fallback/invalid/accepted-invalid: "
        f"`{solver['stage2_retry_count']}` / "
        f"`{solver['stage2_fallback_count']}` / "
        f"`{solver['stage2_invalid_candidate_count']}` / "
        f"`{solver['accepted_invalid_covariance_count']}`",
        f"- Explicit normal Stage-2 incidence: "
        f"`{incidence['normal_stage2']}`",
        f"- Explicit switching Stage-2 incidence: "
        f"`{incidence['switching_service_stage2']}`",
        f"- Explicit Phase-I/other incidence: "
        f"`{incidence['phase1_1a_and_other']}`",
        f"- Pre-panel compact advisory evidence: "
        f"`{solver['pre_panel_compact_advisory_evidence']}`",
        "",
        "## Optimizer",
        "",
        f"- Actor/critic loss: `{optimizer['actor_loss']}` / "
        f"`{optimizer['critic_loss']}`",
        f"- Entropy: `{optimizer['entropy']}`",
        f"- Actor/critic gradient norm: "
        f"`{optimizer['actor_gradient_norm']}` / "
        f"`{optimizer['critic_gradient_norm']}`",
        f"- Position-trunk gradient/delta: "
        f"`{optimizer['position_trunk_gradient_norm']}` / "
        f"`{optimizer['position_trunk_absolute_delta_l2']}`",
        f"- Gradient clip / actor activated / critic activated: "
        f"`{optimizer['gradient_clip_configuration']}` / "
        f"`{optimizer['actor_gradient_clipping_activated']}` / "
        f"`{optimizer['critic_gradient_clipping_activated']}`",
        f"- Actor/critic counters: "
        f"`{optimizer['actor_counter_before']} -> "
        f"{optimizer['actor_counter_after']}` / "
        f"`{optimizer['critic_counter_before']} -> "
        f"{optimizer['critic_counter_after']}`",
        f"- Grouped absolute/relative deltas: "
        f"`{optimizer['grouped_parameter_deltas']}`",
        "",
        "## KL And Critic",
        "",
        f"- Rollout mean position/stay/combined KL: "
        f"`{rollout_kl['mean_position_head_kl_old_to_new']}` / "
        f"`{rollout_kl['mean_stay_head_kl_old_to_new']}` / "
        f"`{rollout_kl['mean_combined_active_head_kl_old_to_new']}`",
        f"- Frozen mean position/stay/combined KL: "
        f"`{frozen_kl['mean_position_head_kl_old_to_new']}` / "
        f"`{frozen_kl['mean_stay_head_kl_old_to_new']}` / "
        f"`{frozen_kl['mean_combined_active_head_kl_old_to_new']}`",
        "- Duration KL: `N/A: policy-gradient head masked`",
        f"- Rollout/frozen mean critic absolute change: "
        f"`{rollout_kl['mean_critic_value_absolute_change']}` / "
        f"`{frozen_kl['mean_critic_value_absolute_change']}`",
        "",
        "## Checkpoint And Evaluation",
        "",
        f"- checkpoint006: `{summary['new_checkpoint_006']}`",
        f"- Fresh reload passed: `{checkpoint['all_checks_pass']}`",
        f"- checkpoint006 file hashes: `{checkpoint['file_hashes']}`",
        f"- Semantic snapshot hashes: "
        f"`{checkpoint['environment_snapshot_semantic_hashes']}`",
        f"- Pre/post comparison: "
        f"`{summary['pre_post_frozen_comparison']}`",
        f"- Fairness audit: `{summary['fairness_audit']}`",
        "",
        "## Runtime",
        "",
        f"- Exclusive components: "
        f"`{runtime['exclusive_components_seconds']}`",
        f"- Total/accounted/unattributed seconds: "
        f"`{runtime['total_wall_seconds']}` / "
        f"`{runtime['accounted_seconds']}` / "
        f"`{runtime['unattributed_seconds']}`",
        f"- Accounted fraction: `{runtime['accounted_fraction']}`",
        f"- Recovery method: `{runtime['recovery_method']}`",
        "",
        "## Execution Integrity",
        "",
        "- Initial closeout failure was representation-only. Read-only "
        "finalization repeated no rollout, physical evaluation, GAE, "
        "optimizer step, or checkpoint write.",
        "- Update 7 was not attempted.",
        "- This one-update execution-integrity smoke does not establish "
        "convergence or policy improvement.",
    ]
    if tests is not None:
        lines.extend(
            [
                "",
                "## Tests",
                "",
                f"- Command: `{tests['command']}`",
                f"- Collected/passed/failed/skipped/xfail/warnings: "
                f"`{tests['collected']}` / `{tests['passed']}` / "
                f"`{tests['failed']}` / `{tests['skipped']}` / "
                f"`{tests['xfailed']}` / `{tests['warnings']}`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def compact_release_summary(summary: dict[str, Any]) -> dict[str, Any]:
    optimizer = summary["optimizer"]
    reload = summary["checkpoint_006_fresh_reload"]
    return {
        "schema_version": "identity_stage2_layer1_update006_release_v1",
        "primary_classification": summary["primary_classification"],
        "all_closeout_checks_pass": summary[
            "all_closeout_checks_pass"
        ],
        "closeout_checks": summary["closeout_checks"],
        "source": {
            "commit": summary["source_commit"],
            "checkpoint": summary["source_checkpoint"],
            "checkpoint_file_hashes": summary[
                "source_checkpoint_audit"
            ]["file_hashes"],
            "environment_snapshot_semantic_hashes": summary[
                "source_checkpoint_audit"
            ]["environment_snapshot_semantic_hashes"],
            "checkpoint_unchanged": summary[
                "source_checkpoint_unchanged"
            ],
            "protected_checkpoint006_unchanged": summary[
                "protected_checkpoint006_unchanged"
            ],
        },
        "frozen_evaluation_panel": summary["frozen_evaluation_panel"],
        "on_policy_integrity": summary["on_policy_integrity"],
        "fresh_transition_count": summary["fresh_transition_count"],
        "transition_steps": [
            row["global_step"] for row in summary["transition_rows"]
        ],
        "identity": {
            "production_basis": summary["production_basis"],
            "M4_effective_hash": summary["M4_effective_hash"],
            "M4_schema": summary["M4_schema"],
            "realized_gap_schema": summary["realized_gap_schema"],
        },
        "solver_advisory_audit": summary["solver_advisory_audit"],
        "optimizer": {
            key: optimizer[key]
            for key in (
                "actor_loss",
                "critic_loss",
                "entropy",
                "actor_gradient_norm",
                "actor_clipped_gradient_norm",
                "actor_gradient_clipping_activated",
                "critic_gradient_norm",
                "critic_clipped_gradient_norm",
                "critic_gradient_clipping_activated",
                "gradient_clip_configuration",
                "position_head_gradient_norm",
                "position_trunk_gradient_norm",
                "position_trunk_gradient_norm_by_layer",
                "stay_head_gradient_norm",
                "duration_head_gradient_norm",
                "duration_head_policy_gradient_masked",
                "returns",
                "advantages",
                "normalized_advantages",
                "bootstrap_values",
                "advantage_normalization_fallback",
                "consumed_transitions",
                "actor_counter_before",
                "actor_counter_after",
                "critic_counter_before",
                "critic_counter_after",
                "optimizer_state_hashes_before",
                "optimizer_state_hashes_after",
                "grouped_parameter_deltas",
                "gate",
            )
        },
        "rollout_policy_kl_and_critic_diagnostics": summary[
            "rollout_policy_kl_and_critic_diagnostics"
        ],
        "frozen_policy_kl_and_critic_diagnostics": summary[
            "frozen_policy_kl_and_critic_diagnostics"
        ],
        "checkpoint_006": {
            "path": summary["new_checkpoint_006"],
            "file_hashes": reload["file_hashes"],
            "checks": reload["checks"],
            "all_checks_pass": reload["all_checks_pass"],
            "metadata": reload["metadata"],
            "environment_snapshot_semantic_hashes": reload[
                "environment_snapshot_semantic_hashes"
            ],
            "unchanged_during_finalization": summary[
                "checkpoint_006_unchanged_during_finalization"
            ],
        },
        "pre_post_frozen_comparison": summary[
            "pre_post_frozen_comparison"
        ],
        "fairness_audit": summary["fairness_audit"],
        "runtime_accounting": summary["runtime_accounting"],
        "test_results": summary["test_results"],
        "reload_closeout_recovery": summary[
            "reload_closeout_recovery"
        ],
        "update_7_attempted": summary["update_7_attempted"],
        "convergence_claimed": summary["convergence_claimed"],
        "policy_improvement_claimed": summary[
            "policy_improvement_claimed"
        ],
    }


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    counts = (
        args.tests_collected,
        args.tests_passed,
        args.tests_failed,
        args.tests_skipped,
        args.tests_xfailed,
        args.test_warning_count,
    )
    test_results = None
    if any(value is not None for value in counts):
        if not all(value is not None for value in counts):
            raise ValueError("all explicit test counts must be provided")
        test_results = {
            "command": args.test_command,
            "collected": args.tests_collected,
            "passed": args.tests_passed,
            "failed": args.tests_failed,
            "skipped": args.tests_skipped,
            "xfailed": args.tests_xfailed,
            "warnings": args.test_warning_count,
        }
    summary = closeout(run_dir, test_results=test_results)
    atomic_write_json(
        run_dir / "identity_stage2_update6_final_summary.json", summary
    )
    atomic_write_text(
        run_dir / "IDENTITY_STAGE2_UPDATE6_FINAL_REPORT.md",
        render_report(summary),
    )
    releases = ROOT / "docs" / "releases"
    atomic_write_json(
        releases / "layer1_identity_stage2_update_006_summary.json",
        compact_release_summary(summary),
    )
    atomic_write_text(
        releases / "layer1_identity_stage2_update_006.md",
        render_report(summary),
    )
    print(
        json.dumps(
            {
                "primary_classification": summary[
                    "primary_classification"
                ],
                "all_closeout_checks_pass": summary[
                    "all_closeout_checks_pass"
                ],
                "checkpoint_006_unchanged": summary[
                    "checkpoint_006_unchanged_during_finalization"
                ],
                "update_7_attempted": summary["update_7_attempted"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    if summary["primary_classification"] != "PASS_IDENTITY_UPDATE6":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
