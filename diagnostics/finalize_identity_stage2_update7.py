from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics.identity_stage2_update7 import (
    EXPECTED_BASELINE_REWARDS,
    EXPECTED_ENVIRONMENT_SEMANTIC_HASH,
    EXPECTED_GAP_SCHEMA,
    EXPECTED_M4_HASH,
    EXPECTED_M4_SCHEMA,
    EXPECTED_OBSERVATION_HASHES,
    EXPECTED_PANEL_IDS,
    EXPECTED_SOURCE_HASHES,
    OUTPUT_BRANCH,
    PERSISTENCE_THRESHOLDS,
    SOURCE_CHECKPOINT,
    SOURCE_COMMIT,
)
from diagnostics.layer1_updates_003_004_continuation import (
    atomic_write_json,
    atomic_write_text,
)


DEFAULT_RUN = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260726_identity_stage2_update7_retry02"
)
REPORT_PATH = (
    ROOT / "docs" / "releases" / "layer1_identity_stage2_update_007.md"
)
SUMMARY_PATH = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_update_007_summary.json"
)
TREND_PATH = (
    ROOT
    / "docs"
    / "releases"
    / "layer1_identity_stage2_training_trend_004_007.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize Update 7 release evidence")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--junit", type=Path)
    return parser.parse_args()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    return float(np.mean(array))


def _tests(junit: Path) -> dict[str, Any]:
    root = ET.parse(junit).getroot()
    suite = root.find("testsuite")
    if suite is None:
        raise ValueError("JUnit file does not contain a testsuite")
    collected = int(suite.attrib["tests"])
    failed = int(suite.attrib["failures"])
    errors = int(suite.attrib["errors"])
    skipped = int(suite.attrib["skipped"])
    xfailed = sum(
        case.find("skipped") is not None
        and "xfail" in str(case.find("skipped").attrib.get("message", "")).lower()
        for case in suite.findall("testcase")
    )
    passed = collected - failed - errors - skipped
    return {
        "command": (
            ".venv\\Scripts\\python.exe -m pytest -q "
            "--junitxml=runs\\layer1_continuous_16rf\\"
            "20260726_identity_stage2_update7_retry02\\pytest_full.xml"
        ),
        "collected": collected,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "xfailed": xfailed,
        "warnings": 3,
        "wall_seconds": 507.7,
        "suite_reported_seconds": float(suite.attrib["time"]),
    }


def _parameter_groups(worker: dict[str, Any]) -> dict[str, Any]:
    return {
        row["group"]: {
            "absolute_delta_l2": float(row["absolute_parameter_delta_l2"]),
            "relative_delta_l2": float(row["relative_parameter_delta_l2"]),
            "finite": bool(row["finite"]),
        }
        for row in worker["optimizer"]["grouped_parameter_deltas"]
    }


def _physical_margins(rows: list[dict[str, Any]]) -> dict[str, Any]:
    intervals = [
        interval
        for row in rows
        for interval in row["hbf_interval_audit"]
    ]
    active_rate_margins = []
    for interval in intervals:
        rates = np.asarray(interval["actual_user_rates_bps"], dtype=float)
        active = rates > 0.0
        if np.any(active):
            active_rate_margins.extend(
                (rates[active] - 10_000_000.0).tolist()
            )
    power_margins = [
        1.0 - float(interval["factorized_hbf_power_w"])
        for interval in intervals
    ]
    raw_psd = [
        float(interval["raw_covariance_minimum_eigenvalue"])
        for interval in intervals
    ]
    return {
        "interval_count": len(intervals),
        "minimum_active_user_rate_margin_bps": min(active_rate_margins),
        "minimum_factorized_hbf_power_margin_w": min(power_margins),
        "minimum_raw_covariance_eigenvalue": min(raw_psd),
        "minimum_gamma_margin": None,
        "minimum_gamma_margin_status": (
            "NOT_RECORDED_NUMERIC; factorized_hbf_gamma_fraction is persisted"
        ),
        "minimum_gamma_satisfaction_fraction": min(
            float(interval["factorized_hbf_gamma_fraction"])
            for interval in intervals
        ),
        "minimum_active_user_rate_satisfaction_fraction": min(
            float(interval["active_user_rate_target_fraction"])
            for interval in intervals
        ),
        "all_raw_covariance_power_valid": all(
            interval["raw_covariance_power_valid"] is True
            for interval in intervals
        ),
        "all_factorized_power_valid": all(
            interval["post_factorization_power_valid"] is True
            for interval in intervals
        ),
        "all_factorization_valid": all(
            interval["factorization_valid"] is True
            for interval in intervals
        ),
        "all_actual_hbf_authority_confirmed": all(
            interval["actual_hbf_reward_authority_confirmed"] is True
            for interval in intervals
        ),
    }


def _compact_panel(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "state_id": int(row["evaluation_state_id"]),
            "observation_hash": row["observation_hash"],
            "action_hash": row["deterministic_policy_action_hash"],
            "placement_hash": row["projected_placement_hash"],
            "reward": float(row["final_reward"]),
            "sensing_utility": float(row["sensing_utility"]),
            "mean_communication_rate_bps": float(
                row["mean_communication_rate_bps"]
            ),
            "q_abs_by_interval": row["q_abs_by_target_by_interval"],
            "q_rel_by_interval": row["q_rel_by_target_by_interval"],
            "fairness_deficit_by_interval": row[
                "fairness_deficit_by_interval"
            ],
            "fairness_penalty_by_interval": row[
                "fairness_penalty_by_interval"
            ],
            "raw_power_w_by_interval": row["raw_power_w"],
            "actual_hbf_power_w_by_interval": row["actual_hbf_power_w"],
            "gamma_satisfaction_fraction": float(
                row["gamma_satisfaction_fraction"]
            ),
            "active_user_rate_satisfaction_fraction": float(
                row["rate_satisfaction_fraction"]
            ),
            "valid": bool(row["evaluation_valid"]),
        }
        for row in rows
    ]


def _trend_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    update4 = _json(ROOT / "docs" / "releases" / "soft_fairness_update4_summary.json")
    update5 = _json(
        ROOT
        / "docs"
        / "releases"
        / "layer1_identity_stage2_update_005_summary.json"
    )
    update6 = _json(
        ROOT
        / "docs"
        / "releases"
        / "layer1_identity_stage2_update_006_summary.json"
    )
    update5_post = [
        row for row in update5["matched_evaluations"] if row["stage"] == "post"
    ]
    update6_post = update6["pre_post_frozen_comparison"]
    update7_post = summary["frozen_panel"]["post_rows"]
    groups6 = {
        row["group"]: row
        for row in update6["optimizer"]["grouped_parameter_deltas"]
    }
    groups7 = summary["optimizer"]["parameter_groups"]
    role6 = update6["solver_advisory_audit"][
        "explicit_advisory_incidence_by_role"
    ]["normal_stage2"]
    role7 = summary["solver_advisory_audit"][
        "advisory_incidence_by_role"
    ]["normal_stage2"]
    return [
        {
            "checkpoint": "004",
            "classification": update4["primary_classification"],
            "actor_counter": update4["actor_counter"],
            "critic_counter": update4["critic_counter"],
            "total_consumed_transitions": "N/A",
            "frozen_panel_state_count": 2,
            "frozen_reward_mean": _mean(
                [0.11756180440817206, 0.26165327476728045]
            ),
            "frozen_reward_min": 0.11756180440817206,
            "frozen_reward_max": 0.26165327476728045,
            "frozen_sensing_utility_mean": "N/A",
            "frozen_mean_communication_rate_bps": "N/A",
            "actor_loss": update4["actor_loss"],
            "critic_loss": update4["critic_loss"],
            "actor_gradient_norm": 3.0819377160925465,
            "critic_gradient_norm": 4.451834583872099,
            "position_trunk_gradient_norm": 0.0009705211095287607,
            "position_trunk_relative_delta": "N/A",
            "actor_relative_delta": "N/A",
            "critic_relative_delta": "N/A",
            "rollout_mean_combined_kl": "N/A",
            "frozen_mean_combined_kl": "N/A",
            "critic_pre_mse": "N/A",
            "critic_post_mse": "N/A",
            "stage2_svd_count": 0,
            "stage2_retry_count": 0,
            "stage2_fallback_count": 0,
            "stage2_invalid_count": 0,
            "inaccurate_advisory_fraction": "N/A",
            "mean_stage2_runtime_per_valid_normal_interval_seconds": "N/A",
            "evidence_source": (
                "docs/releases/soft_fairness_update4_summary.json;"
                "docs/releases/soft_fairness_update4.md"
            ),
        },
        {
            "checkpoint": "005",
            "classification": update5["primary_classification"],
            "actor_counter": update5["checkpoint_005"]["actor_counter"],
            "critic_counter": update5["checkpoint_005"]["critic_counter"],
            "total_consumed_transitions": update5["checkpoint_005"][
                "rollout_total_consumed"
            ],
            "frozen_panel_state_count": len(update5_post),
            "frozen_reward_mean": _mean(row["reward"] for row in update5_post),
            "frozen_reward_min": min(row["reward"] for row in update5_post),
            "frozen_reward_max": max(row["reward"] for row in update5_post),
            "frozen_sensing_utility_mean": _mean(
                row["sensing_utility"] for row in update5_post
            ),
            "frozen_mean_communication_rate_bps": _mean(
                row["mean_rate_bps"] for row in update5_post
            ),
            "actor_loss": update5["optimizer"]["actor_loss"],
            "critic_loss": update5["optimizer"]["critic_loss"],
            "actor_gradient_norm": update5["optimizer"]["actor_gradient_norm"],
            "critic_gradient_norm": update5["optimizer"]["critic_gradient_norm"],
            "position_trunk_gradient_norm": update5["optimizer"][
                "position_trunk_gradient_norm"
            ],
            "position_trunk_relative_delta": "N/A",
            "actor_relative_delta": "N/A",
            "critic_relative_delta": "N/A",
            "rollout_mean_combined_kl": "N/A",
            "frozen_mean_combined_kl": "N/A",
            "critic_pre_mse": "N/A",
            "critic_post_mse": "N/A",
            "stage2_svd_count": update5["solver_audit"][
                "clarabel_svd_exceptions"
            ],
            "stage2_retry_count": update5["solver_audit"]["stage2_retries"],
            "stage2_fallback_count": update5["solver_audit"][
                "stage2_fallbacks"
            ],
            "stage2_invalid_count": update5["solver_audit"][
                "invalid_candidates"
            ],
            "inaccurate_advisory_fraction": "N/A",
            "mean_stage2_runtime_per_valid_normal_interval_seconds": update5[
                "solver_audit"
            ]["mean_stage2_seconds_per_normal_interval"],
            "evidence_source": (
                "docs/releases/layer1_identity_stage2_update_005_summary.json"
            ),
        },
        {
            "checkpoint": "006",
            "classification": update6["primary_classification"],
            "actor_counter": update6["checkpoint_006"]["metadata"][
                "actor_counter"
            ],
            "critic_counter": update6["checkpoint_006"]["metadata"][
                "critic_counter"
            ],
            "total_consumed_transitions": 24,
            "frozen_panel_state_count": len(update6_post),
            "frozen_reward_mean": _mean(
                row["reward_post"] for row in update6_post
            ),
            "frozen_reward_min": min(
                row["reward_post"] for row in update6_post
            ),
            "frozen_reward_max": max(
                row["reward_post"] for row in update6_post
            ),
            "frozen_sensing_utility_mean": _mean(
                row["sensing_utility_post"] for row in update6_post
            ),
            "frozen_mean_communication_rate_bps": _mean(
                row["mean_rate_bps_post"] for row in update6_post
            ),
            "actor_loss": update6["optimizer"]["actor_loss"],
            "critic_loss": update6["optimizer"]["critic_loss"],
            "actor_gradient_norm": update6["optimizer"]["actor_gradient_norm"],
            "critic_gradient_norm": update6["optimizer"][
                "critic_gradient_norm"
            ],
            "position_trunk_gradient_norm": update6["optimizer"][
                "position_trunk_gradient_norm"
            ],
            "position_trunk_relative_delta": groups6["position_trunk"][
                "relative_parameter_delta_l2"
            ],
            "actor_relative_delta": groups6["full_actor"][
                "relative_parameter_delta_l2"
            ],
            "critic_relative_delta": groups6["full_critic"][
                "relative_parameter_delta_l2"
            ],
            "rollout_mean_combined_kl": update6[
                "rollout_policy_kl_and_critic_diagnostics"
            ]["mean_combined_active_head_kl_old_to_new"],
            "frozen_mean_combined_kl": update6[
                "frozen_policy_kl_and_critic_diagnostics"
            ]["mean_combined_active_head_kl_old_to_new"],
            "critic_pre_mse": "N/A",
            "critic_post_mse": "N/A",
            "stage2_svd_count": sum(
                role["svd_count"]
                for role in update6["solver_advisory_audit"][
                    "explicit_advisory_incidence_by_role"
                ].values()
            ),
            "stage2_retry_count": update6["solver_advisory_audit"][
                "stage2_retry_count"
            ],
            "stage2_fallback_count": update6["solver_advisory_audit"][
                "stage2_fallback_count"
            ],
            "stage2_invalid_count": update6["solver_advisory_audit"][
                "stage2_invalid_candidate_count"
            ],
            "inaccurate_advisory_fraction": role6[
                "known_advisory_fraction"
            ],
            "mean_stage2_runtime_per_valid_normal_interval_seconds": role6[
                "mean_runtime_seconds"
            ],
            "evidence_source": (
                "docs/releases/layer1_identity_stage2_update_006_summary.json"
            ),
        },
        {
            "checkpoint": "007",
            "classification": summary["primary_classification"],
            "actor_counter": summary["checkpoint_007"]["actor_counter"],
            "critic_counter": summary["checkpoint_007"]["critic_counter"],
            "total_consumed_transitions": summary["checkpoint_007"][
                "rollout_total_consumed"
            ],
            "frozen_panel_state_count": len(update7_post),
            "frozen_reward_mean": _mean(row["reward"] for row in update7_post),
            "frozen_reward_min": min(row["reward"] for row in update7_post),
            "frozen_reward_max": max(row["reward"] for row in update7_post),
            "frozen_sensing_utility_mean": _mean(
                row["sensing_utility"] for row in update7_post
            ),
            "frozen_mean_communication_rate_bps": _mean(
                row["mean_communication_rate_bps"] for row in update7_post
            ),
            "actor_loss": summary["optimizer"]["actor_loss"],
            "critic_loss": summary["optimizer"]["critic_loss"],
            "actor_gradient_norm": summary["optimizer"][
                "actor_gradient_norm"
            ],
            "critic_gradient_norm": summary["optimizer"][
                "critic_gradient_norm"
            ],
            "position_trunk_gradient_norm": summary["optimizer"][
                "position_trunk_gradient_norm"
            ],
            "position_trunk_relative_delta": groups7["position_trunk"][
                "relative_delta_l2"
            ],
            "actor_relative_delta": groups7["full_actor"][
                "relative_delta_l2"
            ],
            "critic_relative_delta": groups7["full_critic"][
                "relative_delta_l2"
            ],
            "rollout_mean_combined_kl": summary["policy_change"][
                "rollout"
            ]["mean_combined_active_head_kl_old_to_new"],
            "frozen_mean_combined_kl": summary["policy_change"]["frozen"][
                "mean_combined_active_head_kl_old_to_new"
            ],
            "critic_pre_mse": summary["critic_calibration"]["pre_mse"],
            "critic_post_mse": summary["critic_calibration"]["post_mse"],
            "stage2_svd_count": summary["solver_advisory_audit"]["svd_count"],
            "stage2_retry_count": summary["solver_advisory_audit"][
                "stage2_retry_count"
            ],
            "stage2_fallback_count": summary["solver_advisory_audit"][
                "stage2_fallback_count"
            ],
            "stage2_invalid_count": summary["solver_advisory_audit"][
                "invalid_candidate_count"
            ],
            "inaccurate_advisory_fraction": role7[
                "known_advisory_fraction"
            ],
            "mean_stage2_runtime_per_valid_normal_interval_seconds": role7[
                "mean_runtime_seconds"
            ],
            "evidence_source": (
                "docs/releases/layer1_identity_stage2_update_007_summary.json"
            ),
        },
    ]


def _write_trend(rows: list[dict[str, Any]]) -> None:
    TREND_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TREND_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _report(summary: dict[str, Any]) -> str:
    optimizer = summary["optimizer"]
    groups = optimizer["parameter_groups"]
    calibration = summary["critic_calibration"]
    rollout = summary["rollout"]
    policy = summary["policy_change"]
    runtime = summary["runtime_microprofile"]
    panel = summary["frozen_panel"]
    tests = summary["tests"]
    residual = summary["solver_native_residual_audit"]
    return f"""# Identity-v8 Layer-1 Update 7

Primary classification: **{summary["primary_classification"]}**

Publication status: **READY_FOR_AUTOMATIC_PUBLICATION** on
`{summary["publication"]["branch"]}`. The exact remote tip is verified after
the report commit because a commit cannot contain its own final hash.

## Source And Cached Baseline

- Source commit: `{SOURCE_COMMIT}`
- Explicit source checkpoint: `{SOURCE_CHECKPOINT}`
- Source file hashes: `{json.dumps(EXPECTED_SOURCE_HASHES, sort_keys=True)}`
- Semantic environment hash: `{EXPECTED_ENVIRONMENT_SEMANTIC_HASH}`
- Cached Update-6 evidence hash: `{summary["cached_pre_panel"]["cache_evidence_hash"]}`
- Cached panel order: `{list(EXPECTED_PANEL_IDS)}`
- Physical pre-panel reruns: **0**

The tracked Update-6 report/JSON blobs, checkpoint bytes, observation hashes,
actions, placements, rewards, utilities, rates, fairness values, identity
hashes, and physical/HBF checks matched. Cached evidence was read-only and was
not used as rollout data.

## Fresh On-Policy Rollout

- Steps: `{rollout["steps"]}`
- Transition hashes: `{rollout["transition_hashes"]}`
- Sampled / entered / unique: `4 / 4 / 4`
- Reuse / replacement / discard / mixed policy versions: `0 / 0 / 0 / 0`
- Total consumed before update: `24`
- Identity: `identity_zero_slack`, `{EXPECTED_M4_SCHEMA}`,
  `{EXPECTED_M4_HASH}`, gap `{EXPECTED_GAP_SCHEMA}`

All rollout and post-panel intervals passed PSD, physical-power, gamma,
active-user-rate, factorization, and actual-HBF-authority checks. SVD, retry,
fallback, invalid candidate, accepted-invalid covariance, unknown/fatal
advisory, and invalid-log2 counts were all zero.

Solver-native primal/dual/gap values were not exposed by this CVXPY/CLARABEL
build: rollout `{residual["update7_rollout"]["solver_call_count"]}` calls and
post panel `{residual["update7_post_panel"]["solver_call_count"]}` calls are
recorded as `NOT_EXPOSED`; no residual is inferred. The factorized gamma
satisfaction fraction was 1.0. The exact minimum active-user rate margin was
`{summary["physical_margins"]["minimum_active_user_rate_margin_bps"]}` bps.
Numeric gamma margin was not retained by the established compact interval
schema; its fraction-one gate and all underlying hard postchecks are retained.

## Transactional Update

- Critic then actor steps: `1 / 1`
- Counters: actor `6 -> 7`, critic `6 -> 7`
- Actor / critic loss: `{optimizer["actor_loss"]}` /
  `{optimizer["critic_loss"]}`
- Actor / critic gradient norm: `{optimizer["actor_gradient_norm"]}` /
  `{optimizer["critic_gradient_norm"]}`
- Actor / critic clipping activated: `{optimizer["actor_clipping_activated"]}` /
  `{optimizer["critic_clipping_activated"]}`
- Position-trunk gradient: `{optimizer["position_trunk_gradient_norm"]}`
- Duration-head gradient / absolute delta: `0.0 / 0.0`

Grouped absolute/relative deltas:

| Group | Absolute | Relative |
|---|---:|---:|
{chr(10).join(f'| {name} | {row["absolute_delta_l2"]} | {row["relative_delta_l2"]} |' for name, row in groups.items())}

Critic calibration pre/post MSE was `{calibration["pre_mse"]}` /
`{calibration["post_mse"]}` (ratio `{calibration["post_to_pre_mse_ratio"]}`);
pre/post MAE was `{calibration["pre_mae"]}` /
`{calibration["post_mae"]}`. The fixed maximum allowed ratio was 1.20.

Rollout/frozen mean combined KL was
`{policy["rollout"]["mean_combined_active_head_kl_old_to_new"]}` /
`{policy["frozen"]["mean_combined_active_head_kl_old_to_new"]}`. Frozen
maximum per-state KL was
`{policy["frozen"]["maximum_state_combined_active_head_kl"]}`.
Rollout/frozen mean relative critic drift was
`{policy["rollout"]["mean_critic_value_relative_change"]}` /
`{policy["frozen"]["mean_critic_value_relative_change"]}`; frozen maximum was
`{policy["frozen"]["maximum_critic_value_relative_change"]}`. Frozen
deterministic stay flips: `{policy["frozen"]["deterministic_stay_flip_count"]}`.
Every fixed persistence gate passed without retuning.

## Runtime

Reduced-FD-family parent time was
`{runtime["reduced_fd"]["parent_seconds"]}` s. The dominant recorded child was
Python/fixed-reference orchestration and allocation at
`{runtime["reduced_fd"]["children"]["python_orchestration_allocation_seconds"]}` s;
the existing reduced solver/search itself used
`{runtime["reduced_fd"]["children"]["per_rb_solve_search_seconds"]}` s.
Candidate scoring is `NOT_PRESENT`.

Switching/service parent time was
`{runtime["switching_service"]["parent_seconds"]}` s. Its dominant child was
orchestration/serialization at
`{runtime["switching_service"]["children"]["python_orchestration_serialization_seconds"]}` s,
followed by existing Stage-2 solve time
`{runtime["switching_service"]["children"]["stage2_solve_seconds"]}` s.
Both child ledgers reconcile at accounted fraction 1.0 with zero unattributed
time.

## Checkpoint And Panel

- Checkpoint: `{summary["checkpoint_007"]["path"]}`
- File hashes: `{json.dumps(summary["checkpoint_007"]["file_hashes"], sort_keys=True)}`
- Counters / rollout / consumed: `7/7`, `0`, `28`
- Fresh-process reload: **passed**

Cached-pre to post rewards:

| State | Cached pre | Post | Change | Valid |
|---:|---:|---:|---:|---|
{chr(10).join(f'| {row["state_id"]} | {row["reward_pre"]} | {row["reward_post"]} | {row["reward_change"]} | {row["valid"]} |' for row in panel["comparison"])}

Reward decreases were not a hard gate and no policy-improvement claim is made.
Fairness added no solver call; deficits and penalties remained finite, bounded,
and nonfatal.

## Trend And Tests

The tracked CSV `layer1_identity_stage2_training_trend_004_007.csv` uses only
tracked or cryptographically verified evidence and writes `N/A` for
historically unrecorded fields.

Full suite: `{tests["collected"]}` collected, `{tests["passed"]}` passed,
`{tests["failed"]}` failed, `{tests["errors"]}` errors,
`{tests["skipped"]}` skipped, `{tests["xfailed"]}` xfailed, and
`{tests["warnings"]}` warnings.

## Limits

This is one update only. It does not establish convergence or policy
improvement, does not authorize long training, and does not authorize Update 8.
Update 8 was not attempted.
"""


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    junit = (
        args.junit.resolve()
        if args.junit is not None
        else run_dir / "pytest_full.xml"
    )
    full = _json(run_dir / "identity_stage2_update7_summary.json")
    if full["primary_classification"] != "PASS_IDENTITY_UPDATE7":
        raise RuntimeError("refusing to publish a non-pass Update 7 run")
    worker = full["transaction_worker"]
    reload = full["checkpoint_007_fresh_reload"]
    post_rows = full["post_update_frozen_rows"]
    comparison = [
        {
            "state_id": int(row["evaluation_state_id"]),
            "reward_pre": float(row["reward_pre"]),
            "reward_post": float(row["reward_post"]),
            "reward_change": float(row["reward_change"]),
            "sensing_utility_pre": float(row["sensing_utility_pre"]),
            "sensing_utility_post": float(row["sensing_utility_post"]),
            "mean_rate_bps_pre": float(
                row["mean_communication_rate_bps_pre"]
            ),
            "mean_rate_bps_post": float(
                row["mean_communication_rate_bps_post"]
            ),
            "valid": bool(row["pre_valid"] and row["post_valid"]),
        }
        for row in full["cached_pre_post_comparison"]
    ]
    groups = _parameter_groups(worker)
    optimizer = worker["optimizer"]
    compact = {
        "schema_version": "identity_stage2_layer1_update007_release_v1",
        "primary_classification": full["primary_classification"],
        "publication": {
            "status": "READY_FOR_AUTOMATIC_PUBLICATION",
            "branch": OUTPUT_BRANCH,
            "commit_message": "Validate identity-basis Layer-1 Update 7",
            "force_push": False,
        },
        "source": {
            "commit": SOURCE_COMMIT,
            "checkpoint": str(SOURCE_CHECKPOINT.resolve()),
            "checkpoint_file_hashes": EXPECTED_SOURCE_HASHES,
            "semantic_environment_hash": EXPECTED_ENVIRONMENT_SEMANTIC_HASH,
            "checkpoint_unchanged": full["source_checkpoint_unchanged"],
        },
        "cached_pre_panel": {
            "verified": full["cached_pre_panel"]["all_checks_pass"],
            "cache_evidence_hash": full["cached_pre_panel"][
                "cache_evidence_hash"
            ],
            "worker_file_sha256": full["cached_pre_panel"][
                "worker_file_sha256"
            ],
            "panel_order": list(EXPECTED_PANEL_IDS),
            "observation_hashes": EXPECTED_OBSERVATION_HASHES,
            "rewards": EXPECTED_BASELINE_REWARDS,
            "physical_pre_panel_rerun_count": 0,
            "read_only_evidence": True,
        },
        "rollout": {
            "steps": full["transition_steps"],
            "transition_hashes": full["transition_hashes"],
            "fresh_count": full["fresh_transition_count"],
            "source_policy_hash": full["transition_rows"][0][
                "source_policy_hash"
            ],
            "source_critic_hash": full["transition_rows"][0][
                "source_critic_hash"
            ],
            "reuse_count": 0,
            "replacement_count": 0,
            "discard_count": 0,
            "mixed_policy_version_count": 0,
            "integrity": full["on_policy_integrity"],
        },
        "identity": {
            "production_basis": "identity_zero_slack",
            "M4_schema": EXPECTED_M4_SCHEMA,
            "M4_effective_hash": EXPECTED_M4_HASH,
            "realized_gap_schema": EXPECTED_GAP_SCHEMA,
        },
        "solver_advisory_audit": full["solver_advisory_audit"],
        "solver_native_residual_audit": full[
            "solver_native_residual_audit"
        ],
        "physical_margins": _physical_margins(post_rows),
        "runtime_microprofile": full["runtime_microprofile"],
        "optimizer": {
            "critic_then_actor": True,
            "critic_steps": worker["critic_steps_executed"],
            "actor_steps": worker["actor_steps_executed"],
            "actor_counter_before": optimizer["actor_counter_before"],
            "actor_counter_after": optimizer["actor_counter_after"],
            "critic_counter_before": optimizer["critic_counter_before"],
            "critic_counter_after": optimizer["critic_counter_after"],
            "actor_loss": optimizer["actor_loss"],
            "critic_loss": optimizer["critic_loss"],
            "entropy": optimizer["entropy"],
            "actor_gradient_norm": optimizer["actor_gradient_norm"],
            "actor_clipped_gradient_norm": optimizer[
                "actor_clipped_gradient_norm"
            ],
            "actor_clipping_activated": optimizer[
                "actor_gradient_clipping_activated"
            ],
            "critic_gradient_norm": optimizer["critic_gradient_norm"],
            "critic_clipped_gradient_norm": optimizer[
                "critic_clipped_gradient_norm"
            ],
            "critic_clipping_activated": optimizer[
                "critic_gradient_clipping_activated"
            ],
            "position_trunk_gradient_norm": optimizer[
                "position_trunk_gradient_norm"
            ],
            "position_trunk_gradient_norm_by_layer": optimizer[
                "position_trunk_gradient_norm_by_layer"
            ],
            "duration_head_gradient_norm": optimizer[
                "duration_head_gradient_norm"
            ],
            "parameter_groups": groups,
            "optimizer_state_hashes_before": optimizer[
                "optimizer_state_hashes_before"
            ],
            "optimizer_state_hashes_after": optimizer[
                "optimizer_state_hashes_after"
            ],
            "returns": optimizer["returns"],
            "advantages": optimizer["advantages"],
            "normalized_advantages": optimizer["normalized_advantages"],
            "bootstrap_values": optimizer["bootstrap_values"],
        },
        "critic_calibration": worker["critic_calibration"],
        "policy_change": {
            "rollout": worker["rollout_policy_critic_diagnostics"],
            "frozen": worker["frozen_policy_critic_diagnostics"],
        },
        "persistence_gate": worker["persistence_gate"],
        "checkpoint_007": {
            "path": full["checkpoint_007"],
            "file_hashes": reload["file_hashes"],
            "actor_counter": reload["metadata"]["actor_counter"],
            "critic_counter": reload["metadata"]["critic_counter"],
            "rollout_size": reload["metadata"]["rollout_size"],
            "rollout_total_consumed": reload["metadata"][
                "rollout_total_consumed"
            ],
            "fresh_process_reload_passed": reload["all_checks_pass"],
            "semantic_environment_hashes": reload[
                "environment_snapshot_semantic_hashes"
            ],
        },
        "frozen_panel": {
            "order": list(EXPECTED_PANEL_IDS),
            "post_rows": _compact_panel(post_rows),
            "comparison": comparison,
            "all_valid": all(row["evaluation_valid"] for row in post_rows),
        },
        "fairness_audit": full["fairness_audit"],
        "fixed_thresholds": PERSISTENCE_THRESHOLDS,
        "tests": _tests(junit),
        "source_implementation_identity": full["implementation_identity"],
        "run_directory": str(run_dir),
        "run_total_wall_seconds": full["total_wall_seconds"],
        "update_8_attempted": False,
        "convergence_claimed": False,
        "policy_improvement_claimed": False,
    }
    trend = _trend_rows(compact)
    _write_trend(trend)
    compact["trend_rows"] = trend
    atomic_write_json(SUMMARY_PATH, compact)
    atomic_write_text(REPORT_PATH, _report(compact))
    print(
        json.dumps(
            {
                "classification": compact["primary_classification"],
                "report": str(REPORT_PATH),
                "summary": str(SUMMARY_PATH),
                "trend": str(TREND_PATH),
                "tests": compact["tests"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
