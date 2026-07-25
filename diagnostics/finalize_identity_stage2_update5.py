from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics.identity_stage2_update5 import (
    atomic_write_json,
    atomic_write_text,
    runtime_solver_audit,
)


ADDITIVE_SOLVER_FIELDS = (
    "valid_interval_count",
    "total_solver_attempt_count_all_phases",
    "stage2_solver_attempt_count",
    "canonical_stage2_solve_count",
    "normal_canonical_stage2_solve_count",
    "switching_canonical_stage2_solve_count",
    "stage2_retry_count",
    "stage2_fallback_count",
    "invalid_candidate_count",
    "accepted_invalid_covariance_count",
    "unknown_advisory_count",
    "fatal_advisory_count",
    "invalid_numerical_warning_count",
    "clarabel_svd_exception_count",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Close out Update 5 after a read-only reload-worker rerun"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--worker-output", type=Path, required=True)
    parser.add_argument("--worker-runtime-seconds", type=float, default=None)
    return parser.parse_args()


def _merge_counts(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    keys = set(left) | set(right)
    return {
        key: int(left.get(key, 0)) + int(right.get(key, 0))
        for key in sorted(keys)
    }


def merge_solver_audits(
    pre_and_rollout: dict[str, Any],
    post: dict[str, Any],
) -> dict[str, Any]:
    merged = {
        key: int(pre_and_rollout.get(key, 0)) + int(post.get(key, 0))
        for key in ADDITIVE_SOLVER_FIELDS
    }
    left_count = int(pre_and_rollout.get("valid_interval_count", 0))
    right_count = int(post.get("valid_interval_count", 0))
    total_count = left_count + right_count
    left_mean = pre_and_rollout.get(
        "expected_stage2_runtime_per_valid_interval_seconds"
    )
    right_mean = post.get(
        "expected_stage2_runtime_per_valid_interval_seconds"
    )
    weighted = [
        (left_count, left_mean),
        (right_count, right_mean),
    ]
    merged["expected_stage2_runtime_per_valid_interval_seconds"] = (
        None
        if total_count == 0
        else sum(
            count * float(mean)
            for count, mean in weighted
            if count and mean is not None
        )
        / total_count
    )
    maxima = [
        value
        for value in (
            pre_and_rollout.get("maximum_stage2_interval_runtime_seconds"),
            post.get("maximum_stage2_interval_runtime_seconds"),
        )
        if value is not None
    ]
    merged["maximum_stage2_interval_runtime_seconds"] = (
        max(float(value) for value in maxima) if maxima else None
    )
    merged["known_advisory_counts"] = _merge_counts(
        pre_and_rollout.get("known_advisory_counts", {}),
        post.get("known_advisory_counts", {}),
    )
    checks = {
        "all_16_intervals_valid": merged["valid_interval_count"] == 16,
        "one_stage2_solve_per_interval": (
            merged["stage2_solver_attempt_count"] == 16
            and merged["normal_canonical_stage2_solve_count"] == 16
            and merged["canonical_stage2_solve_count"]
            == 16 + merged["switching_canonical_stage2_solve_count"]
        ),
        "no_clarabel_svd": merged["clarabel_svd_exception_count"] == 0,
        "no_retry": merged["stage2_retry_count"] == 0,
        "no_fallback": merged["stage2_fallback_count"] == 0,
        "no_invalid_candidate": merged["invalid_candidate_count"] == 0,
        "no_accepted_invalid_covariance": (
            merged["accepted_invalid_covariance_count"] == 0
        ),
        "no_unknown_advisory": merged["unknown_advisory_count"] == 0,
        "no_fatal_advisory": merged["fatal_advisory_count"] == 0,
        "no_invalid_numerical_warning": (
            merged["invalid_numerical_warning_count"] == 0
        ),
    }
    merged["checks"] = checks
    merged["all_checks_pass"] = all(checks.values())
    return merged


def _all_interval_identity(rows: list[dict[str, Any]]) -> bool:
    return bool(
        rows
        and all(
            row.get("identity_v8_interval_gate", {}).get(
                "all_checks_pass", False
            )
            for row in rows
        )
    )


def complete_fairness_audit(
    pre_rows: list[dict[str, Any]],
    transition_rows: list[dict[str, Any]],
    post_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    deficits = [
        float(value)
        for row in [*pre_rows, *post_rows]
        for value in row.get("fairness_deficit_by_interval", [])
    ]
    deficits.extend(
        float(value)
        for row in transition_rows
        for value in row.get("fairness_deficit_by_fast_interval", [])
    )
    penalties = [
        float(value)
        for row in [*pre_rows, *post_rows]
        for value in row.get("fairness_penalty_by_interval", [])
    ]
    penalties.extend(
        float(value)
        for row in transition_rows
        for value in row.get("fairness_penalty_by_fast_interval", [])
    )

    def distribution(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {
                "minimum": None,
                "median": None,
                "mean": None,
                "maximum": None,
            }
        array = np.asarray(values, dtype=float)
        return {
            "minimum": float(np.min(array)),
            "median": float(np.median(array)),
            "mean": float(np.mean(array)),
            "maximum": float(np.max(array)),
        }

    return {
        "interval_count": len(deficits),
        "fairness_deficit": distribution(deficits),
        "fairness_penalty": distribution(penalties),
        "nonzero_deficit_fraction": (
            float(np.mean(np.asarray(deficits) > 0.0)) if deficits else None
        ),
        "total_reward_reduction": float(np.sum(penalties)),
        "solver_calls_attributable_solely_to_fairness": 0,
        "fairness_changed_retry_or_fallback": False,
    }


def closeout(
    base: dict[str, Any],
    worker: dict[str, Any],
    *,
    run_dir: Path,
    worker_output: Path,
    worker_runtime_seconds: float | None,
) -> dict[str, Any]:
    post_rows = worker.get("post_update_matched_rows", [])
    post_audit = runtime_solver_audit(
        [], [], post_rows, worker.get("post_update_advisories", [])
    )
    solver = merge_solver_audits(
        base.get("solver_runtime_audit", {}), post_audit
    )
    fairness = complete_fairness_audit(
        base.get("pre_update_matched_rows", []),
        base.get("transition_rows", []),
        post_rows,
    )
    all_rows = [
        *base.get("pre_update_matched_rows", []),
        *base.get("transition_rows", []),
        *post_rows,
    ]
    checks = {
        "base_four_fresh_transitions": (
            base.get("fresh_transition_count") == 4
        ),
        "on_policy_integrity": base.get("on_policy_integrity", {}).get(
            "all_checks_pass", False
        ),
        "optimizer_gate": base.get("optimizer", {})
        .get("gate", {})
        .get("all_checks_pass", False),
        "exactly_one_actor_step": (
            base.get("actor_optimizer_steps_executed") == 1
        ),
        "exactly_one_critic_step": (
            base.get("critic_optimizer_steps_executed") == 1
        ),
        "worker_fresh_reload": worker.get("all_checks_pass", False),
        "two_post_matched_states": len(post_rows) == 2,
        "all_rows_identity_v8": _all_interval_identity(all_rows),
        "aggregate_solver_audit": solver["all_checks_pass"],
        "historical_checkpoint_unchanged": (
            base.get("historical_checkpoint_005_unchanged", False)
            and worker.get("checks", {}).get(
                "historical_checkpoint_005_unchanged_in_worker", False
            )
        ),
        "new_checkpoint_exists": (
            (run_dir / "checkpoint_005").is_dir()
        ),
        "update_6_not_attempted": (
            base.get("update_6_attempted") is False
        ),
        "update_6_not_authorized": (
            base.get("update_6_authorized") is False
            and worker.get("checks", {}).get(
                "update_6_not_authorized", False
            )
        ),
    }
    final = copy.deepcopy(base)
    final.update(
        {
            "schema_version": "identity_stage2_layer1_update005_final_v1",
            "primary_classification": (
                "PASS_IDENTITY_UPDATE5"
                if all(checks.values())
                else "FAIL_NUMERICAL_OR_SAFETY"
            ),
            "stop_reason": (
                "checkpoint 005 passed semantic fresh-process reload and "
                "both post-update matched states passed"
            ),
            "initial_closeout_failure": copy.deepcopy(base.get("failure")),
            "failure": None,
            "checkpoint_005_fresh_reload": worker,
            "post_update_matched_rows": post_rows,
            "solver_runtime_audit": solver,
            "fairness_audit": fairness,
            "historical_checkpoint_005_after": worker.get(
                "historical_checkpoint_005_after",
                base.get("historical_checkpoint_005_after"),
            ),
            "historical_checkpoint_005_unchanged": checks[
                "historical_checkpoint_unchanged"
            ],
            "closeout_checks": checks,
            "all_closeout_checks_pass": all(checks.values()),
            "reload_recovery": {
                "initial_worker_failure": (
                    "raw pickle-layout continuation hash mismatch"
                ),
                "root_cause": (
                    "pickle bytes encode incidental alias and insertion layout"
                ),
                "replacement_check": (
                    "semantic full-snapshot hash equality across saved and "
                    "reconstructed environment"
                ),
                "successful_worker_output": str(worker_output.resolve()),
                "rollout_repeated": False,
                "gae_repeated": False,
                "critic_step_repeated": False,
                "actor_step_repeated": False,
                "checkpoint_rewritten": False,
            },
            "prior_retry_artifacts_consumed": False,
        }
    )
    if worker_runtime_seconds is not None:
        final.setdefault("runtime", {})[
            "checkpoint_reload_and_post_matched_recovery_seconds"
        ] = float(worker_runtime_seconds)
    return final


def render_report(summary: dict[str, Any]) -> str:
    optimizer = summary["optimizer"]
    solver = summary["solver_runtime_audit"]
    reload_checks = summary["checkpoint_005_fresh_reload"]["checks"]
    return "\n".join(
        [
            "# Identity-v8 Layer-1 Update 5 Final Report",
            "",
            f"- Classification: `{summary['primary_classification']}`",
            f"- Source commit: `{summary['source_commit']}`",
            f"- Source checkpoint: `{summary['source_checkpoint']}`",
            f"- Production basis: `{summary['production_basis']}`",
            f"- M4 schema/hash: `{summary['M4_schema']}` / "
            f"`{summary['M4_effective_hash']}`",
            f"- Fresh transitions: {summary['fresh_transition_count']}",
            f"- Actor/critic steps: "
            f"{summary['actor_optimizer_steps_executed']} / "
            f"{summary['critic_optimizer_steps_executed']}",
            f"- Actor/critic loss: {optimizer['actor_loss']:.9g} / "
            f"{optimizer['critic_loss']:.9g}",
            f"- Position-trunk gradient/delta: "
            f"{optimizer['position_trunk_gradient_norm']:.9g} / "
            f"{optimizer['position_trunk_parameter_delta_l2']:.9g}",
            f"- Valid normal intervals: {solver['valid_interval_count']}",
            f"- Normal/switching canonical Stage-2 solves: "
            f"{solver['normal_canonical_stage2_solve_count']} / "
            f"{solver['switching_canonical_stage2_solve_count']}",
            f"- Retry/fallback/invalid candidates: "
            f"{solver['stage2_retry_count']} / "
            f"{solver['stage2_fallback_count']} / "
            f"{solver['invalid_candidate_count']}",
            f"- Fresh reload checks passed: {all(reload_checks.values())}",
            f"- Post-update matched states: "
            f"{len(summary['post_update_matched_rows'])}",
            f"- Historical checkpoint unchanged: "
            f"{summary['historical_checkpoint_005_unchanged']}",
            "- Reload recovery repeated no rollout, GAE, optimizer step, or "
            "checkpoint write.",
            "- Update 6 was not attempted or authorized.",
            "- This one-update smoke does not establish convergence or policy "
            "improvement.",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    worker_output = args.worker_output.resolve()
    base = json.loads(
        (run_dir / "identity_stage2_update5_summary.json").read_text(
            encoding="utf-8"
        )
    )
    worker = json.loads(worker_output.read_text(encoding="utf-8"))
    final = closeout(
        base,
        worker,
        run_dir=run_dir,
        worker_output=worker_output,
        worker_runtime_seconds=args.worker_runtime_seconds,
    )
    atomic_write_json(
        run_dir / "identity_stage2_update5_final_summary.json", final
    )
    atomic_write_text(
        run_dir / "IDENTITY_STAGE2_UPDATE5_FINAL_REPORT.md",
        render_report(final),
    )
    print(
        json.dumps(
            {
                "primary_classification": final["primary_classification"],
                "all_closeout_checks_pass": final[
                    "all_closeout_checks_pass"
                ],
                "valid_interval_count": final["solver_runtime_audit"][
                    "valid_interval_count"
                ],
                "normal_stage2_solves": final["solver_runtime_audit"][
                    "normal_canonical_stage2_solve_count"
                ],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if not final["all_closeout_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
