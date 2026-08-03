from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable

import numpy as np

from diagnostics import identity_stage2_medium_pilot_011_020 as medium
from diagnostics import policy_projection_diagnostic_007_010 as diagnostic
from diagnostics import soft_fairness_updates_005_006 as shared
from diagnostics import stage2_v12_evaluation as v12_evaluation
from diagnostics.identity_stage2_update5 import (
    checkpoint_fingerprint,
    fingerprints_match,
)
from diagnostics.layer1_five_update_smoke import value_hash
from diagnostics.stage2_v12_migration import _load_target
from solvers.stage2_scaled_identity import (
    V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA,
    V12_STAGE2_NUMERICAL_CONTRACT_HASH,
)
from train.continuous_stage1_common import (
    migrate_environment_snapshot_hbf_identity,
    semantic_value_sha256,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "9f90bc6fb746a6fdb66810a4e5078d453d202631"
SOURCE_RUN = (
    ROOT / "runs/layer1_continuous_16rf/20260802_v12_d1_svd_fallback"
)
RUN_DIR = (
    ROOT / "runs/layer1_continuous_16rf/20260803_v12_core_effect_continuation"
)
REPRODUCTION_DIR = RUN_DIR / "reproduction"
TRACE_DIR = RUN_DIR / "state1001_fresh_processes"
RELEASES = ROOT / "docs/releases"
BASELINE_CHECKPOINT = SOURCE_RUN / "migration_checkpoint_011_v12"
CHECKPOINT012 = SOURCE_RUN / "update_012/checkpoint_012"
CHECKPOINT013 = RUN_DIR / "update_013/checkpoint_013"
TRACKED_BASELINE_SUMMARY = SOURCE_RUN / "pretraining_v12_evaluation_summary.json"
TRACKED_CURRENT_SUMMARY = SOURCE_RUN / "checkpoint012_v12_evaluation_summary.json"
TRACKED_V1_COMPARISON = SOURCE_RUN / "checkpoint012_paired_comparison.json"
TRACKED_V1_FILE_SHA256 = (
    "390b791401980056e579048fb3a749f78c44b4b98157035a354776d5f281c3cc"
)
REPRODUCED_BASELINE_SUMMARY = (
    REPRODUCTION_DIR / "checkpoint011_v12_reproduction_evaluation_summary.json"
)
REPRODUCED_CURRENT_SUMMARY = (
    REPRODUCTION_DIR / "checkpoint012_v12_reproduction_evaluation_summary.json"
)
V2_SCHEMA = "post_update_core_effect_evaluation_v2"
V2_CONTRACT_PATH = (
    RELEASES / "layer1_stage2_v12_core_effect_evaluation_contract_v2.json"
)
AUTHORIZATION_PATH = (
    RELEASES / "layer1_stage2_v12_checkpoint012_continuation_authorization.json"
)
REWARD_ABS_TOLERANCE = 1.0e-10
REWARD_REL_TOLERANCE = 1.0e-10


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.resolve().read_text(encoding="utf-8"))


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "__dict__"):
        return _jsonable(vars(value))
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(_jsonable(value), sort_keys=True)
                        if isinstance(value, (dict, list, tuple, np.ndarray))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _finite(values: Any) -> bool:
    try:
        if isinstance(values, str):
            parsed = np.fromstring(
                values.replace("[", " ")
                .replace("]", " ")
                .replace(",", " "),
                sep=" ",
            )
            return bool(parsed.size and np.all(np.isfinite(parsed)))
        return bool(np.all(np.isfinite(np.asarray(values, dtype=float))))
    except (TypeError, ValueError):
        return False


def _true(value: Any) -> bool:
    return value is True or value == "True" or value == 1


def reward_decomposition_rows(
    baseline: dict[str, Any], current: dict[str, Any]
) -> list[dict[str, Any]]:
    terms = (
        ("sensing_reward_term", 1.0),
        ("rate_violation_penalty", -1.0),
        ("queue_backlog_penalty", -1.0),
        ("slack_penalty", -1.0),
        ("switching_energy_penalty", -1.0),
        ("switching_time_penalty", -1.0),
        ("queue_drop_penalty", -1.0),
    )
    total_delta = float(current["reward"]) - float(baseline["reward"])
    rows: list[dict[str, Any]] = []
    for name, sign in terms:
        before_raw = float(baseline.get(name, 0.0))
        after_raw = float(current.get(name, 0.0))
        before = sign * before_raw
        after = sign * after_raw
        delta = after - before
        rows.append(
            {
                "term": name,
                "formula_sign": sign,
                "checkpoint011_raw_value": before_raw,
                "checkpoint012_raw_value": after_raw,
                "checkpoint011_signed_contribution": before,
                "checkpoint012_signed_contribution": after,
                "signed_difference": delta,
                "percent_of_total_reward_difference": (
                    100.0 * delta / total_delta if total_delta != 0.0 else 0.0
                ),
            }
        )
    before_sum = float(sum(row["checkpoint011_signed_contribution"] for row in rows))
    after_sum = float(sum(row["checkpoint012_signed_contribution"] for row in rows))
    before_reward = float(baseline["reward"])
    after_reward = float(current["reward"])
    before_error = before_reward - before_sum
    after_error = after_reward - after_sum
    if not np.isclose(before_error, 0.0, rtol=REWARD_REL_TOLERANCE, atol=REWARD_ABS_TOLERANCE):
        raise RuntimeError("checkpoint-011 reward terms do not reconstruct")
    if not np.isclose(after_error, 0.0, rtol=REWARD_REL_TOLERANCE, atol=REWARD_ABS_TOLERANCE):
        raise RuntimeError("checkpoint-012 reward terms do not reconstruct")
    rows.extend(
        [
            {
                "term": "reconstructed_total",
                "checkpoint011_signed_contribution": before_sum,
                "checkpoint012_signed_contribution": after_sum,
                "signed_difference": after_sum - before_sum,
                "percent_of_total_reward_difference": 100.0,
            },
            {
                "term": "reported_reward",
                "checkpoint011_signed_contribution": before_reward,
                "checkpoint012_signed_contribution": after_reward,
                "signed_difference": total_delta,
                "percent_of_total_reward_difference": 100.0,
            },
            {
                "term": "reconstruction_error",
                "checkpoint011_signed_contribution": before_error,
                "checkpoint012_signed_contribution": after_error,
                "signed_difference": after_error - before_error,
                "percent_of_total_reward_difference": 0.0,
            },
        ]
    )
    return rows


def _v2_contract() -> dict[str, Any]:
    payload = {
        "schema_version": V2_SCHEMA,
        "scope": "prospective_continuation_policy_after_v1_state1001_audit",
        "v1_result_preserved": "FAIL_POST_UPDATE12_EVALUATION",
        "training_reward_changed": False,
        "environment_reward_changed": False,
        "minimum_single_state_reward_delta_fatal": False,
        "warning_threshold": -0.05,
        "hard_thresholds": {
            "endpoint_mean_kl_max": 0.02,
            "endpoint_max_kl_max": 0.18,
            "mean_heldout_reward_delta_min": -0.01,
            "linear_p10_heldout_reward_delta_min": -0.03,
            "gamma_fraction_required": 1.0,
            "active_rate_fraction_required": 1.0,
            "dropped_bits_required": 0.0,
            "unapproved_d1_fallback_required": 0,
            "scs_calls_required": 0,
        },
        "hard_gate_semantics": [
            "all_final_actual_hbf_cases_valid",
            "actual_hbf_power_valid_every_case",
            "actual_hbf_gamma_fraction_one_every_case",
            "actual_hbf_active_rate_fraction_one_every_case",
            "repository_per_user_rate_requirements",
            "repository_per_user_gamma_requirements",
            "repository_sensing_quality_requirements",
            "repository_per_object_sensing_requirements_when_configured",
            "communication_and_sensing_domains_finite",
            "zero_dropped_bits_and_no_queue_overflow",
            "switching_time_and_energy_finite",
            "zero_unapproved_d1_fallback_and_zero_scs",
            "policy_kl_and_aggregate_reward_delta_thresholds",
        ],
        "single_state_warning_fatal_only_on_core_hard_gate_failure": True,
        "per_object_absolute_floor_policy": (
            "use_repository_floor_when_enabled; otherwise do_not_invent_floor"
        ),
        "actual_hbf_metric_authority": True,
    }
    payload["contract_hash"] = semantic_value_sha256(payload)
    return payload


def evaluate_core_effect_v2(
    baseline: dict[str, Any], current: dict[str, Any]
) -> dict[str, Any]:
    comparison = _compare_core_effect_endpoints(baseline, current)
    reward_rows_complete = bool(
        len(comparison["reward_rows"]) == 8
        and all(
            row.get("actual_hbf_reward_delta") is not None
            and np.isfinite(float(row["actual_hbf_reward_delta"]))
            for row in comparison["reward_rows"]
        )
    )
    deltas = np.asarray(
        [
            float(row["actual_hbf_reward_delta"])
            for row in comparison["reward_rows"]
            if row.get("actual_hbf_reward_delta") is not None
            and np.isfinite(float(row["actual_hbf_reward_delta"]))
        ],
        dtype=float,
    )
    reward_mean = float(np.mean(deltas)) if reward_rows_complete else None
    reward_min = float(np.min(deltas)) if reward_rows_complete else None
    reward_p10 = (
        float(np.quantile(deltas, 0.10, method="linear"))
        if reward_rows_complete
        else None
    )
    current_rows = list(current["physical_rows"])
    interval_rows = [
        interval
        for row in current_rows
        for interval in row.get("interval_safety", [])
    ]
    expected_interval_count = 2 * len(current_rows)

    def complete_intervals(predicate: Any) -> bool:
        return bool(
            len(interval_rows) == expected_interval_count
            and all(predicate(interval) for interval in interval_rows)
        )

    def finite_queue(row: dict[str, Any]) -> bool:
        return bool(
            _finite(row.get("queue_drops_bits"))
            and _finite(row.get("final_queue_bits"))
            and row.get("queue_capacity_bits_per_user") is not None
        )

    checks = {
        "policy_panel_exact_32": len(comparison["policy_rows"]) == 32,
        "physical_panel_exact_12": len(current_rows) == 12,
        "heldout_panel_exact_8": reward_rows_complete,
        "endpoint_mean_kl_le_0p02": comparison["endpoint_mean_kl"] <= 0.02,
        "endpoint_max_kl_le_0p18": comparison["endpoint_max_kl"] <= 0.18,
        "reward_delta_mean_ge_minus_0p01": reward_mean is not None
        and reward_mean >= -0.01,
        "reward_delta_linear_p10_ge_minus_0p03": reward_p10 is not None
        and reward_p10 >= -0.03,
        "all_final_actual_hbf_cases_valid": all(
            row.get("v12_all_checks_pass") is True for row in current_rows
        ),
        "actual_hbf_power_valid_every_interval": complete_intervals(
            lambda interval: interval.get("physical_power_budget_valid") is True
        ),
        "actual_hbf_gamma_and_rate_valid_every_interval": complete_intervals(
            lambda interval: interval.get("actual_rate_domain_valid") is True
            and _finite(interval.get("actual_user_rates_bps"))
        ),
        "actual_hbf_gamma_fraction_one_every_case": all(
            _true(row.get("physical_gates", {}).get("gamma_fraction_one"))
            and float(row.get("gamma_fraction_margin", -1.0)) >= 0.0
            for row in current_rows
        ),
        "actual_hbf_active_rate_fraction_one_every_case": all(
            _true(
                row.get("physical_gates", {}).get(
                    "active_user_rate_fraction_one"
                )
            )
            and float(row.get("minimum_active_user_rate_margin_bps", -1.0))
            >= 0.0
            for row in current_rows
        ),
        "actual_hbf_sensing_valid_every_interval": complete_intervals(
            lambda interval: interval.get("actual_hbf_sensing_quality_valid")
            is True
            and interval.get("actual_hbf_q_metrics_finite") is True
        ),
        "actual_hbf_authority_every_interval": complete_intervals(
            lambda interval: interval.get(
                "actual_hbf_authoritative_acceptance_valid"
            )
            is True
            and interval.get("actual_hbf_reward_authority_confirmed") is True
        ),
        "zero_dropped_bits": all(
            finite_queue(row)
            and np.all(
                np.asarray(row.get("queue_drops_bits"), dtype=float) == 0.0
            )
            for row in current_rows
        ),
        "no_queue_overflow": all(
            finite_queue(row)
            and np.all(
                np.asarray(row.get("final_queue_bits"), dtype=float)
                <= float(row.get("queue_capacity_bits_per_user"))
            )
            for row in current_rows
        ),
        "switching_finite": all(
            row.get("switching_time_seconds") is not None
            and row.get("switching_energy_joules") is not None
            and np.isfinite(float(row["switching_time_seconds"]))
            and np.isfinite(float(row["switching_energy_joules"]))
            for row in current_rows
        ),
        "zero_unapproved_d1_fallback": complete_intervals(
            lambda interval: int(
                interval.get("stage2_fallback_solver_invocation_count", -1)
            )
            == 0
            or interval.get("stage2_fallback_reason")
            == "APPROVED_PRE_CANDIDATE_SVD_PANIC"
        ),
        "zero_scs": complete_intervals(
            lambda interval: int(
                interval.get("stage2_total_scs_invocation_count", -1)
            )
            == 0
        ),
        "all_rewards_and_q_metrics_finite": all(
            row.get("reward") is not None
            and np.isfinite(float(row["reward"]))
            and _finite(row.get("q_abs"))
            and _finite(row.get("q_rel"))
            for row in current_rows
        ),
        "both_checkpoints_unchanged": (
            baseline["checkpoint_unchanged"] is True
            and current["checkpoint_unchanged"] is True
        ),
    }
    warning_rows = [
        row for row in comparison["reward_rows"]
        if row.get("actual_hbf_reward_delta") is not None
        and float(row["actual_hbf_reward_delta"]) < -0.05
    ]
    physical_failure_rows = [
        {
            "panel": row.get("panel"),
            "state_id": row.get("state_id"),
            "physical_evaluation_exception_type": row.get(
                "physical_evaluation_exception_type"
            ),
            "physical_evaluation_exception_message": row.get(
                "physical_evaluation_exception_message"
            ),
            "captured_result_row": row.get("captured_result_row"),
            "captured_reward": row.get("captured_reward"),
            "captured_sensing_utility": row.get("captured_sensing_utility"),
            "interval_safety": row.get("interval_safety", []),
        }
        for row in current_rows
        if row.get("v12_all_checks_pass") is not True
    ]
    old_states = _state_rows(baseline)
    new_states = _state_rows(current)
    warning_decompositions = {
        str(int(row["state_id"])): reward_decomposition_rows(
            old_states[int(row["state_id"])],
            new_states[int(row["state_id"])],
        )
        for row in warning_rows
    }
    result = {
        "schema_version": V2_SCHEMA,
        "contract_hash": _v2_contract()["contract_hash"],
        "baseline_checkpoint": baseline["checkpoint"],
        "current_checkpoint": current["checkpoint"],
        "v1_result": "FAIL_POST_UPDATE12_EVALUATION",
        "v2_core_effect_result": "PASS" if all(checks.values()) else "FAIL",
        "policy_rows": comparison["policy_rows"],
        "reward_rows": comparison["reward_rows"],
        "endpoint_mean_kl": comparison["endpoint_mean_kl"],
        "endpoint_max_kl": comparison["endpoint_max_kl"],
        "actual_hbf_reward_delta_mean": reward_mean,
        "actual_hbf_reward_delta_min": reward_min,
        "actual_hbf_reward_delta_linear_p10": reward_p10,
        "warning_state_count": len(warning_rows),
        "warning_state_ids": [int(row["state_id"]) for row in warning_rows],
        "warning_rows": warning_rows,
        "warning_reward_decompositions": warning_decompositions,
        "physical_case_count": len(current_rows),
        "physical_valid_count": len(current_rows) - len(physical_failure_rows),
        "physical_failure_count": len(physical_failure_rows),
        "physical_failure_rows": physical_failure_rows,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    result["evaluation_hash"] = semantic_value_sha256(result)
    return result


def _compare_core_effect_endpoints(
    baseline: dict[str, Any], current: dict[str, Any]
) -> dict[str, Any]:
    current_heldout = list(current.get("heldout8_rows", []))
    if (
        len(current_heldout) == 8
        and all(
            row.get("reward") is not None
            and np.isfinite(float(row["reward"]))
            for row in current_heldout
        )
        and all(
            row.get("v12_all_checks_pass") is True
            for row in current.get("physical_rows", [])
        )
    ):
        return v12_evaluation.compare_evaluations(
            baseline, current, run_dir=RUN_DIR
        )

    old_policy = {int(row["state_id"]): row for row in baseline["policy32"]}
    new_policy = {int(row["state_id"]): row for row in current["policy32"]}
    policy_rows: list[dict[str, Any]] = []
    for state_id in sorted(old_policy):
        old_row = v12_evaluation._decode_policy_arrays(old_policy[state_id])
        new_row = v12_evaluation._decode_policy_arrays(new_policy[state_id])
        policy_rows.append(
            {
                "state_id": state_id,
                "observation_hash": old_policy[state_id]["observation_hash"],
                **v12_evaluation.v11._active_head_kl(old_row, new_row),
            }
        )
    old_physical = {
        int(row["state_id"]): row for row in baseline["heldout8_rows"]
    }
    new_physical = {
        int(row["state_id"]): row for row in current_heldout
    }
    reward_rows: list[dict[str, Any]] = []
    for state_id in sorted(old_physical):
        before = float(old_physical[state_id]["reward"])
        after_row = new_physical.get(state_id, {})
        after_value = after_row.get("reward")
        after = (
            float(after_value)
            if after_value is not None and np.isfinite(float(after_value))
            else None
        )
        reward_rows.append(
            {
                "state_id": state_id,
                "checkpoint011_v12_actual_hbf_reward": before,
                "checkpoint012_actual_hbf_reward": after,
                "actual_hbf_reward_delta": (
                    after - before if after is not None else None
                ),
                "checkpoint011_action_hash": old_physical[state_id][
                    "action_hash"
                ],
                "checkpoint012_action_hash": after_row.get("action_hash"),
                "physical_evaluation_failure": after is None,
                "physical_evaluation_exception_type": after_row.get(
                    "physical_evaluation_exception_type"
                ),
                "physical_evaluation_exception_message": after_row.get(
                    "physical_evaluation_exception_message"
                ),
            }
        )
    kl = np.asarray(
        [row["combined_active_head_kl"] for row in policy_rows], dtype=float
    )
    return {
        "policy_rows": policy_rows,
        "reward_rows": reward_rows,
        "endpoint_mean_kl": float(np.mean(kl)),
        "endpoint_max_kl": float(np.max(kl)),
    }


def _aligned_gamma_arrays(
    sinr: Any, required: Any, schedule_mask: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = np.asarray(schedule_mask, dtype=bool).T
    actual = np.asarray(sinr, dtype=float)
    target = np.asarray(required, dtype=float)
    if actual.shape == mask.T.shape:
        actual = actual.T
    if target.shape == mask.T.shape:
        target = target.T
    if actual.shape != mask.shape or target.shape != mask.shape:
        raise RuntimeError(
            f"gamma shape mismatch: actual={actual.shape}, target={target.shape}, mask={mask.shape}"
        )
    return actual, target, mask


def _interval_trace(record: dict[str, Any], interval_index: int) -> dict[str, Any]:
    schedule = record["schedule"]
    fast = record["fast_metric"]
    ledger = record["queue_ledger"]
    fd_audit = dict(record["fd_result"].audit or {})
    realized_gap = record["realized_gap"]
    hbf = realized_gap.hbf_result
    audit = dict(hbf.audit or {})
    actual_gamma, required_gamma, gamma_mask = _aligned_gamma_arrays(
        fast.sinr, audit["gamma_required"], schedule.M_c
    )
    gamma_margin = actual_gamma - required_gamma
    actual_rate = np.asarray(audit["actual_rate_bps"], dtype=float)
    required_rate = np.asarray(audit["target_rate_bps"], dtype=float)
    rate_margin = actual_rate - required_rate
    active_users = np.asarray(fast.active_users, dtype=bool)
    per_user: list[dict[str, Any]] = []
    for user in range(actual_rate.size):
        scheduled = gamma_mask[user]
        scheduled_margins = gamma_margin[user, scheduled]
        per_user.append(
            {
                "user": user,
                "active": bool(active_users[user]),
                "scheduled_rb_indices": np.flatnonzero(scheduled).tolist(),
                "actual_rate_bps": float(actual_rate[user]),
                "required_rate_bps": float(required_rate[user]),
                "rate_margin_bps": float(rate_margin[user]),
                "minimum_actual_gamma": (
                    float(np.min(actual_gamma[user, scheduled]))
                    if np.any(scheduled)
                    else None
                ),
                "required_gamma": (
                    float(np.max(required_gamma[user, scheduled]))
                    if np.any(scheduled)
                    else None
                ),
                "minimum_gamma_margin": (
                    float(np.min(scheduled_margins))
                    if scheduled_margins.size
                    else None
                ),
                "gamma_values": actual_gamma[user, scheduled].tolist(),
                "gamma_required_values": required_gamma[user, scheduled].tolist(),
            }
        )
    q_abs = np.asarray(audit["q_abs_hbf_by_object"], dtype=float)
    q_rel = np.asarray(audit["q_rel_hbf_by_object"], dtype=float)
    floor_enabled = bool(audit.get("sensing_absolute_floor_enabled", False))
    floor = audit.get("sensing_absolute_floor")
    per_object: list[dict[str, Any]] = []
    for object_index in range(q_abs.size):
        per_object.append(
            {
                "object": object_index,
                "q_abs": float(q_abs[object_index]),
                "q_rel": float(q_rel[object_index]),
                "required_absolute_floor": (
                    float(floor) if floor_enabled and floor is not None else None
                ),
                "absolute_floor_margin": (
                    float(q_abs[object_index] - float(floor))
                    if floor_enabled and floor is not None
                    else None
                ),
                "relative_fairness_required": float(
                    np.asarray(
                        audit["relative_fairness_required_by_object"], dtype=float
                    )[object_index]
                ),
                "relative_fairness_margin": float(
                    np.asarray(
                        audit["relative_fairness_margin_by_object"], dtype=float
                    )[object_index]
                ),
            }
        )
    selected_hashes = {
        key: value for key, value in {**fd_audit, **audit}.items()
        if "hash" in str(key).lower()
        and not isinstance(value, (np.ndarray, list, tuple, dict))
    }
    return {
        "interval_index": interval_index,
        "physical_state_hash": record.get("physical_state_hash"),
        "channel_hash": record.get("channel_hash"),
        "schedule_hash": record.get("schedule_hash"),
        "placement_hash": record.get("placement_hash"),
        "schedule_M_c": np.asarray(schedule.M_c, dtype=int),
        "schedule_M_s": np.asarray(schedule.M_s, dtype=int),
        "scheduled_user_by_rb": np.argmax(schedule.M_c, axis=1),
        "scheduled_object_by_rb": np.argmax(schedule.M_s, axis=1),
        "reduced_fd_hashes": {
            key: value for key, value in fd_audit.items()
            if "hash" in str(key).lower()
        },
        "canonical_stage2_problem_hash": audit.get(
            "canonical_stage2_problem_hash"
        ),
        "stage2_physical_problem_hash_before_d2": audit.get(
            "stage2_physical_problem_hash_before_d2"
        ),
        "stage2_representation": audit.get("stage2_candidate_source"),
        "stage2_primary_representation": audit.get(
            "stage2_primary_representation"
        ),
        "stage2_fallback_representation": audit.get(
            "stage2_fallback_representation"
        ),
        "stage2_fallback_reason": audit.get("stage2_fallback_reason"),
        "stage2_primary_solver_invocation_count": audit.get(
            "stage2_primary_solver_invocation_count"
        ),
        "stage2_fallback_solver_invocation_count": audit.get(
            "stage2_fallback_solver_invocation_count"
        ),
        "stage2_total_scs_invocation_count": audit.get(
            "stage2_total_scs_invocation_count"
        ),
        "solver_status": hbf.status,
        "covariance_realization_mapping": audit.get(
            "covariance_realization_mapping"
        ),
        "covariance_realization_hashes": selected_hashes,
        "actual_hbf_total_power_w": float(fast.total_power),
        "physical_power_budget_valid": audit.get("physical_power_budget_valid"),
        "actual_rate_domain_valid": audit.get(
            "actual_hbf_rate_domain_valid"
        ),
        "actual_hbf_authoritative_acceptance_valid": audit.get(
            "actual_hbf_authoritative_acceptance_valid"
        ),
        "actual_hbf_reward_authority_confirmed": audit.get(
            "actual_hbf_reward_authority_confirmed"
        ),
        "actual_hbf_q_metrics_finite": audit.get(
            "actual_hbf_q_metrics_finite"
        ),
        "actual_hbf_sinr": actual_gamma,
        "required_gamma": required_gamma,
        "gamma_margin": gamma_margin,
        "actual_hbf_rate_per_user_bps": actual_rate,
        "required_rate_per_user_bps": required_rate,
        "rate_margin_per_user_bps": rate_margin,
        "factorized_hbf_gamma_fraction": audit.get(
            "factorized_hbf_gamma_fraction"
        ),
        "active_user_rate_target_fraction": audit.get(
            "active_user_rate_target_fraction"
        ),
        "per_user": per_user,
        "actual_hbf_sensing_utility": audit.get("sensing_utility_hbf"),
        "provisional_covariance_sensing_utility": audit.get(
            "provisional_covariance_sensing_utility"
        ),
        "actual_hbf_sensing_quality_minimum": audit.get(
            "actual_hbf_sensing_quality_minimum"
        ),
        "actual_hbf_sensing_quality_margin": audit.get(
            "actual_hbf_sensing_quality_margin"
        ),
        "actual_hbf_sensing_quality_valid": audit.get(
            "actual_hbf_sensing_quality_valid"
        ),
        "sensing_absolute_floor_enabled": floor_enabled,
        "sensing_absolute_floor": floor,
        "q_abs_by_object": q_abs,
        "q_rel_by_object": q_rel,
        "q_abs_minimum": float(np.min(q_abs)),
        "q_abs_capped_mean": audit.get("q_abs_capped_hbf_mean"),
        "base_sensing_utility_before_fairness_penalty": audit.get(
            "base_sensing_utility_before_fairness_penalty"
        ),
        "fairness_deficit": audit.get("fairness_deficit"),
        "fairness_penalty": audit.get("fairness_penalty"),
        "per_object": per_object,
        "realized_gap_schema_version": getattr(
            realized_gap, "realized_gap_schema_version", None
        ),
        "realized_gap_hash": value_hash(
            {
                "schema": getattr(
                    realized_gap, "realized_gap_schema_version", None
                ),
                "hbf_status": str(hbf.status),
                "hbf_algorithm_hash": audit.get("M4_effective_hash"),
                "candidate_source": audit.get("stage2_candidate_source"),
                "actual_rate_bps": actual_rate,
                "actual_sensing": audit.get("sensing_utility_hbf"),
                "actual_power": float(fast.total_power),
            }
        ),
        "queue_before_bits": np.asarray(ledger.queue_before, dtype=float),
        "queue_arrivals_before_service_bits": np.asarray(
            ledger.arrivals_before_service, dtype=float
        ),
        "queue_arrivals_after_service_bits": np.asarray(
            ledger.arrivals_after_service, dtype=float
        ),
        "queue_offered_service_bits": np.asarray(
            ledger.offered_service, dtype=float
        ),
        "queue_actual_served_bits": np.asarray(ledger.actual_served, dtype=float),
        "queue_after_bits": np.asarray(ledger.queue_after, dtype=float),
        "queue_dropped_bits": np.asarray(ledger.dropped_bits, dtype=float),
        "scheduler_diagnostics": record.get("scheduler_diagnostics"),
        "qos_metrics": record.get("qos_metrics"),
    }


def _deep_trace(
    env: Any,
    result: Any,
    base: dict[str, Any],
    action: Any,
    policy_snapshot: dict[str, Any],
) -> dict[str, Any]:
    switching = dict(env.last_switching)
    return {
        "action": {
            "stay": bool(action.stay),
            "duration": int(action.duration),
            "target_positions_normalized": np.asarray(
                action.target_positions_normalized, dtype=float
            ),
            "action_hash": value_hash(
                {
                    "stay": bool(action.stay),
                    "target": np.asarray(
                        action.target_positions_normalized, dtype=float
                    ),
                    "duration": int(action.duration),
                }
            ),
        },
        "policy": {
            "stay_logit": float(policy_snapshot["stay_logit"]),
            "stay_probability": float(policy_snapshot["stay_probability"]),
            "deterministic_stay": bool(policy_snapshot["deterministic_stay"]),
            "raw_position_targets_normalized": np.asarray(
                policy_snapshot["raw_mean"], dtype=float
            ),
            "projected_position_targets_normalized": np.asarray(
                policy_snapshot["target_normalized"], dtype=float
            ),
            "raw_position_targets_meters": np.asarray(
                policy_snapshot["raw_physical_m"], dtype=float
            ),
            "projected_position_targets_meters": np.asarray(
                policy_snapshot["target_meters"], dtype=float
            ),
            "projection": policy_snapshot["projection"],
        },
        "executed_positions_meters": np.asarray(
            env.current_positions_meters, dtype=float
        ),
        "displacement_meters": np.asarray(
            switching["displacement_meters"], dtype=float
        ),
        "total_displacement_meters": float(
            np.sum(np.asarray(switching["displacement_meters"], dtype=float))
        ),
        "maximum_displacement_meters": float(switching["max_distance"]),
        "switching_time_seconds": float(result.tau_sw),
        "switching_energy_joules": float(result.e_sw),
        "intervals": [
            _interval_trace(record, index)
            for index, record in enumerate(env.last_fast_records)
        ],
        "final_transition": {
            "rate_avg_bps": np.asarray(result.rate_avg, dtype=float),
            "total_communication_service_bits": float(np.sum(result.served_bits)),
            "queue_arrivals_bits": np.asarray(result.queue_arrivals, dtype=float),
            "queue_service_bits": np.asarray(result.served_bits, dtype=float),
            "queue_final_bits": np.asarray(result.queue_lengths, dtype=float),
            "queue_dropped_bits": np.asarray(result.dropped_bits, dtype=float),
            "sensing_utility": float(result.sensing_avg),
            "reward": float(result.reward),
            "reward_breakdown": copy.deepcopy(result.reward_breakdown),
            "canonical_reward_breakdown": {
                key: base[key]
                for key in (
                    "sensing_reward_term",
                    "rate_violation_penalty",
                    "queue_backlog_penalty",
                    "queue_drop_penalty",
                    "slack_penalty",
                    "switching_energy_penalty",
                    "switching_time_penalty",
                    "reward_component_sum",
                    "reward_reconciliation_error",
                )
            },
        },
    }


def _heldout_bundle_and_record(
    checkpoint: Path, update: int, state_id: int
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    v12_evaluation.v11._load_target = _load_target
    bundle = v12_evaluation.v11._bundle(checkpoint, update)
    _manifest, records, observations = medium.restore_heldout_states(
        bundle["config"], bundle["encoder"]
    )
    v12_evaluation._configure_v12_evaluation()
    for record in records.values():
        migrated, migration = migrate_environment_snapshot_hbf_identity(
            record["snapshot"], bundle["env"], bundle["config"]
        )
        record["snapshot"] = migrated
        record["snapshot_migration"] = migration
    observation = next(
        row for row in observations if int(row["state_id"]) == state_id
    )
    return bundle, records[state_id], medium.policy_snapshot(bundle, observation)


def run_state1001_trace(
    checkpoint: Path, *, update: int, label: str, output: Path
) -> dict[str, Any]:
    before = checkpoint_fingerprint(checkpoint)
    bundle, record, policy_snapshot = _heldout_bundle_and_record(
        checkpoint, update, 1001
    )
    captured: list[dict[str, Any]] = []
    original_result_row = shared.result_row

    def capture_result_row(
        env: Any,
        result: Any,
        episode_index: int,
        slow_step_index: int,
        global_step: int,
        action: Any,
        layer2_identity: str,
    ) -> dict[str, Any]:
        base = original_result_row(
            env,
            result,
            episode_index,
            slow_step_index,
            global_step,
            action,
            layer2_identity,
        )
        captured.append(
            _deep_trace(env, result, base, action, policy_snapshot)
        )
        return base

    shared.result_row = capture_result_row
    try:
        physical = diagnostic._physical_row(
            bundle,
            record,
            state_id=1001,
            stage_name=label,
            source_tree_hash=SOURCE_COMMIT,
        )
    finally:
        shared.result_row = original_result_row
    if len(captured) != 1:
        raise RuntimeError("state-1001 trace capture count mismatch")
    physical["v12_checks"] = v12_evaluation._v12_physical_checks(physical)
    physical["v12_all_checks_pass"] = all(physical["v12_checks"].values())
    after = checkpoint_fingerprint(checkpoint)
    payload = {
        "schema_version": "stage2_v12_state1001_fresh_process_trace_v1",
        "label": label,
        "checkpoint": str(checkpoint.resolve()),
        "update": update,
        "state_id": 1001,
        "physical": physical,
        "trace": captured[0],
        "checkpoint_before": before,
        "checkpoint_after": after,
        "checkpoint_unchanged": fingerprints_match(before, after),
    }
    payload["trace_hash"] = semantic_value_sha256(
        {
            "physical": {
                key: value for key, value in physical.items()
                if key != "evaluation_wall_seconds"
            },
            "trace": captured[0],
        }
    )
    payload["all_checks_pass"] = bool(
        physical["v12_all_checks_pass"] and payload["checkpoint_unchanged"]
    )
    _write_json(output, payload)
    return payload


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _state_rows(summary: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(row["state_id"]): row for row in summary["heldout8_rows"]}


def verify_complete_reproduction() -> dict[str, Any]:
    tracked_baseline = _read_json(TRACKED_BASELINE_SUMMARY)
    tracked_current = _read_json(TRACKED_CURRENT_SUMMARY)
    tracked_v1 = _read_json(TRACKED_V1_COMPARISON)
    reproduced_baseline = _read_json(REPRODUCED_BASELINE_SUMMARY)
    reproduced_current = _read_json(REPRODUCED_CURRENT_SUMMARY)
    reproduced_comparison = v12_evaluation.compare_evaluations(
        reproduced_baseline,
        reproduced_current,
        run_dir=REPRODUCTION_DIR,
    )
    old_baseline = _state_rows(tracked_baseline)
    new_baseline = _state_rows(reproduced_baseline)
    old_current = _state_rows(tracked_current)
    new_current = _state_rows(reproduced_current)
    baseline_reward_errors = {
        state_id: float(new_baseline[state_id]["reward"])
        - float(old_baseline[state_id]["reward"])
        for state_id in sorted(old_baseline)
    }
    current_reward_errors = {
        state_id: float(new_current[state_id]["reward"])
        - float(old_current[state_id]["reward"])
        for state_id in sorted(old_current)
    }
    statistic_names = (
        "endpoint_mean_kl",
        "endpoint_max_kl",
        "actual_hbf_reward_delta_mean",
        "actual_hbf_reward_delta_min",
        "actual_hbf_reward_delta_linear_p10",
    )
    statistic_errors = {
        name: float(reproduced_comparison[name]) - float(tracked_v1[name])
        for name in statistic_names
    }
    reproduced_1001 = next(
        row for row in reproduced_comparison["reward_rows"]
        if int(row["state_id"]) == 1001
    )
    checks = {
        "baseline_panel_exact_8": sorted(old_baseline) == sorted(new_baseline),
        "current_panel_exact_8": sorted(old_current) == sorted(new_current),
        "baseline_rewards_match": all(
            abs(value) <= REWARD_ABS_TOLERANCE
            for value in baseline_reward_errors.values()
        ),
        "current_rewards_match": all(
            abs(value) <= REWARD_ABS_TOLERANCE
            for value in current_reward_errors.values()
        ),
        "paired_statistics_match": all(
            abs(value) <= REWARD_ABS_TOLERANCE
            for value in statistic_errors.values()
        ),
        "state1001_baseline_exact": np.isclose(
            float(reproduced_1001["checkpoint011_v12_actual_hbf_reward"]),
            0.2356969910877826,
            rtol=REWARD_REL_TOLERANCE,
            atol=REWARD_ABS_TOLERANCE,
        ),
        "state1001_current_exact": np.isclose(
            float(reproduced_1001["checkpoint012_actual_hbf_reward"]),
            0.16054138331056642,
            rtol=REWARD_REL_TOLERANCE,
            atol=REWARD_ABS_TOLERANCE,
        ),
        "state1001_delta_exact": np.isclose(
            float(reproduced_1001["actual_hbf_reward_delta"]),
            -0.0751556077772162,
            rtol=REWARD_REL_TOLERANCE,
            atol=REWARD_ABS_TOLERANCE,
        ),
        "all_reproduced_physical_cases_valid": (
            reproduced_baseline["all_checks_pass"] is True
            and reproduced_current["all_checks_pass"] is True
        ),
    }
    payload = {
        "schema_version": "stage2_v12_complete_paired_reproduction_v1",
        "tracked_v1_schema": tracked_v1["schema_version"],
        "tracked_v1_comparison_hash": tracked_v1["comparison_hash"],
        "baseline_reward_errors": baseline_reward_errors,
        "current_reward_errors": current_reward_errors,
        "statistic_errors": statistic_errors,
        "state1001": reproduced_1001,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    payload["reproduction_hash"] = semantic_value_sha256(payload)
    _write_json(RUN_DIR / "complete_paired_reproduction.json", payload)
    return payload


def _trace_signature(payload: dict[str, Any]) -> dict[str, Any]:
    physical = payload["physical"]
    trace = payload["trace"]
    return {
        "observation_hash": physical["observation_hash"],
        "action_hash": physical["action_hash"],
        "placement_hash": physical["placement_hash"],
        "policy": trace["policy"],
        "action": trace["action"],
        "executed_positions_meters": trace["executed_positions_meters"],
        "displacement_meters": trace["displacement_meters"],
        "reward": physical["reward"],
        "communication_rate_bps": physical["communication_rate_bps"],
        "q_abs": physical["q_abs"],
        "q_rel": physical["q_rel"],
        "intervals": [
            {
                key: interval[key]
                for key in (
                    "physical_state_hash",
                    "channel_hash",
                    "schedule_hash",
                    "placement_hash",
                    "canonical_stage2_problem_hash",
                    "stage2_physical_problem_hash_before_d2",
                    "stage2_representation",
                    "stage2_fallback_reason",
                    "actual_hbf_total_power_w",
                    "actual_hbf_sinr",
                    "actual_hbf_rate_per_user_bps",
                    "actual_hbf_sensing_utility",
                    "q_abs_by_object",
                    "q_rel_by_object",
                    "realized_gap_hash",
                    "queue_after_bits",
                    "queue_dropped_bits",
                )
            }
            for interval in trace["intervals"]
        ],
    }


def _load_fresh_traces(prefix: str) -> list[dict[str, Any]]:
    paths = sorted(TRACE_DIR.glob(f"state1001_{prefix}_process_*.json"))
    if len(paths) != 3:
        raise RuntimeError(f"expected three fresh {prefix} traces, found {len(paths)}")
    return [_read_json(path) for path in paths]


def verify_state1001_repeatability() -> dict[str, Any]:
    baseline = _load_fresh_traces("checkpoint011")
    current = _load_fresh_traces("checkpoint012")
    groups = {"checkpoint011": baseline, "checkpoint012": current}
    group_results: dict[str, Any] = {}
    checks: dict[str, bool] = {}
    for label, rows in groups.items():
        signatures = [_trace_signature(row) for row in rows]
        signature_hashes = [semantic_value_sha256(value) for value in signatures]
        rewards = np.asarray([row["physical"]["reward"] for row in rows], dtype=float)
        group_results[label] = {
            "trace_paths": [row["label"] for row in rows],
            "trace_hashes": signature_hashes,
            "reward_span": float(np.ptp(rewards)),
            "representative": rows[0],
        }
        checks[f"{label}_three_processes"] = len(rows) == 3
        checks[f"{label}_all_physical_pass"] = all(
            row["all_checks_pass"] is True for row in rows
        )
        checks[f"{label}_signature_repeatable"] = len(set(signature_hashes)) == 1
        checks[f"{label}_reward_repeatable"] = float(np.ptp(rewards)) <= 1.0e-10
    payload = {
        "schema_version": "stage2_v12_state1001_repeatability_v1",
        "groups": group_results,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    payload["repeatability_hash"] = semantic_value_sha256(
        {
            "checkpoint011": group_results["checkpoint011"]["trace_hashes"],
            "checkpoint012": group_results["checkpoint012"]["trace_hashes"],
            "checks": checks,
        }
    )
    _write_json(RUN_DIR / "state1001_repeatability.json", payload)
    return payload


def _trace_comparison_rows(
    baseline: dict[str, Any], current: dict[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base_physical = baseline["physical"]
    current_physical = current["physical"]
    scalar_fields = (
        "reward",
        "sensing_utility",
        "sensing_reward_term",
        "communication_rate_bps",
        "minimum_active_user_rate_margin_bps",
        "minimum_q_abs",
        "mean_clipped_q_abs",
        "movement_distance_m",
        "maximum_movement_distance_m",
        "switching_time_seconds",
        "switching_energy_joules",
        "queue_backlog_penalty",
    )
    for field in scalar_fields:
        before = float(base_physical[field])
        after = float(current_physical[field])
        rows.append(
            {
                "scope": "final_transition",
                "metric": field,
                "checkpoint011": before,
                "checkpoint012": after,
                "difference": after - before,
            }
        )
    for index, (before, after) in enumerate(
        zip(baseline["trace"]["intervals"], current["trace"]["intervals"])
    ):
        for field in (
            "channel_hash",
            "schedule_hash",
            "canonical_stage2_problem_hash",
            "stage2_representation",
            "realized_gap_hash",
            "actual_hbf_total_power_w",
            "actual_hbf_sensing_utility",
            "q_abs_minimum",
            "q_abs_capped_mean",
            "fairness_penalty",
        ):
            old = before[field]
            new = after[field]
            difference = (
                float(new) - float(old)
                if isinstance(old, (int, float)) and isinstance(new, (int, float))
                else None
            )
            rows.append(
                {
                    "scope": f"interval_{index}",
                    "metric": field,
                    "checkpoint011": old,
                    "checkpoint012": new,
                    "difference": difference,
                    "changed": old != new,
                }
            )
    return rows


def _communication_rows(
    baseline: dict[str, Any], current: dict[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for checkpoint, payload in (("checkpoint011", baseline), ("checkpoint012", current)):
        for interval in payload["trace"]["intervals"]:
            for user in interval["per_user"]:
                rows.append(
                    {
                        "checkpoint": checkpoint,
                        "interval": interval["interval_index"],
                        **user,
                    }
                )
    return rows


def _sensing_rows(
    baseline: dict[str, Any], current: dict[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for checkpoint, payload in (("checkpoint011", baseline), ("checkpoint012", current)):
        for interval in payload["trace"]["intervals"]:
            for obj in interval["per_object"]:
                rows.append(
                    {
                        "checkpoint": checkpoint,
                        "interval": interval["interval_index"],
                        "actual_hbf_sensing_utility": interval[
                            "actual_hbf_sensing_utility"
                        ],
                        "provisional_covariance_sensing_utility": interval[
                            "provisional_covariance_sensing_utility"
                        ],
                        "sensing_quality_minimum": interval[
                            "actual_hbf_sensing_quality_minimum"
                        ],
                        "sensing_quality_margin": interval[
                            "actual_hbf_sensing_quality_margin"
                        ],
                        "sensing_quality_valid": interval[
                            "actual_hbf_sensing_quality_valid"
                        ],
                        "sensing_absolute_floor_enabled": interval[
                            "sensing_absolute_floor_enabled"
                        ],
                        "fairness_deficit": interval["fairness_deficit"],
                        "fairness_penalty": interval["fairness_penalty"],
                        **obj,
                    }
                )
    return rows


def _state1001_core_checks(payload: dict[str, Any]) -> dict[str, Any]:
    physical = payload["physical"]
    intervals = payload["trace"]["intervals"]
    users = [user for interval in intervals for user in interval["per_user"]]
    objects = [obj for interval in intervals for obj in interval["per_object"]]
    active_users = [user for user in users if user["active"]]
    scheduled_users = [
        user for user in users if user["scheduled_rb_indices"]
    ]
    communication = {
        "gamma_fraction_one": all(
            float(interval["factorized_hbf_gamma_fraction"]) == 1.0
            for interval in intervals
        ),
        "active_rate_fraction_one": all(
            float(interval["active_user_rate_target_fraction"]) == 1.0
            for interval in intervals
        ),
        "active_rate_margins_nonnegative": bool(active_users)
        and all(float(user["rate_margin_bps"]) >= 0.0 for user in active_users),
        "scheduled_gamma_margins_nonnegative": bool(scheduled_users)
        and all(
            user["minimum_gamma_margin"] is not None
            and float(user["minimum_gamma_margin"]) >= 0.0
            for user in scheduled_users
        ),
        "rate_and_gamma_finite": all(
            _finite(user["actual_rate_bps"])
            and _finite(user["rate_margin_bps"])
            and _finite(user["gamma_values"])
            and _finite(user["gamma_required_values"])
            for user in users
        ),
        "actual_rate_log_domain_valid": all(
            interval["actual_rate_domain_valid"] is True
            for interval in intervals
        ),
        "actual_hbf_power_valid": all(
            interval["physical_power_budget_valid"] is True
            for interval in intervals
        ),
        "zero_dropped_bits": bool(
            np.all(np.asarray(physical["queue_drops_bits"], dtype=float) == 0.0)
        ),
        "no_queue_overflow": bool(
            np.all(
                np.asarray(physical["final_queue_bits"], dtype=float)
                <= float(physical["queue_capacity_bits_per_user"])
            )
        ),
    }
    sensing = {
        "actual_hbf_sensing_quality_gate": all(
            interval["actual_hbf_sensing_quality_valid"] is True
            for interval in intervals
        ),
        "actual_hbf_sensing_authority": all(
            interval["actual_hbf_authoritative_acceptance_valid"] is True
            and interval["actual_hbf_reward_authority_confirmed"] is True
            for interval in intervals
        ),
        "all_four_objects_present_each_interval": len(objects) == 8
        and all(
            sorted(obj["object"] for obj in interval["per_object"])
            == [0, 1, 2, 3]
            for interval in intervals
        ),
        "q_abs_and_q_rel_finite": all(
            interval["actual_hbf_q_metrics_finite"] is True
            and _finite(interval["q_abs_by_object"])
            and _finite(interval["q_rel_by_object"])
            for interval in intervals
        ),
        "configured_absolute_floor_passed": all(
            not interval["sensing_absolute_floor_enabled"]
            or all(
                obj["absolute_floor_margin"] is not None
                and float(obj["absolute_floor_margin"]) >= 0.0
                for obj in interval["per_object"]
            )
            for interval in intervals
        ),
    }
    physical_queue = {
        "v12_physical_checks": physical["v12_all_checks_pass"] is True,
        "switching_finite": np.isfinite(
            float(physical["switching_time_seconds"])
        )
        and np.isfinite(float(physical["switching_energy_joules"])),
        "reward_finite": np.isfinite(float(physical["reward"])),
        "exactly_two_intervals": len(intervals) == 2,
        "zero_scs": all(
            int(interval["stage2_total_scs_invocation_count"]) == 0
            for interval in intervals
        ),
        "approved_fallback_only": all(
            int(interval["stage2_fallback_solver_invocation_count"]) == 0
            or interval["stage2_fallback_reason"]
            == "APPROVED_PRE_CANDIDATE_SVD_PANIC"
            for interval in intervals
        ),
    }
    return {
        "communication": communication,
        "sensing": sensing,
        "physical_queue": physical_queue,
        "communication_pass": all(communication.values()),
        "sensing_pass": all(sensing.values()),
        "physical_queue_pass": all(physical_queue.values()),
        "absolute_per_object_sensing_floor_configured": any(
            interval["sensing_absolute_floor_enabled"] for interval in intervals
        ),
    }


def _first_material_divergence(
    baseline: dict[str, Any], current: dict[str, Any]
) -> dict[str, Any]:
    old_policy = baseline["trace"]["policy"]
    new_policy = current["trace"]["policy"]
    if not np.allclose(
        old_policy["raw_position_targets_normalized"],
        new_policy["raw_position_targets_normalized"],
        rtol=0.0,
        atol=1.0e-12,
    ):
        point = "continuous_target"
    elif not np.allclose(
        old_policy["projected_position_targets_normalized"],
        new_policy["projected_position_targets_normalized"],
        rtol=0.0,
        atol=1.0e-12,
    ):
        point = "legal_position_projection"
    elif baseline["trace"]["intervals"][0]["schedule_hash"] != current["trace"]["intervals"][0]["schedule_hash"]:
        point = "schedule"
    else:
        point = "actual_hbf_physical_realization"
    return {
        "first_material_divergence": point,
        "baseline_raw_target_hash": value_hash(
            old_policy["raw_position_targets_normalized"]
        ),
        "current_raw_target_hash": value_hash(
            new_policy["raw_position_targets_normalized"]
        ),
        "baseline_projected_target_hash": value_hash(
            old_policy["projected_position_targets_normalized"]
        ),
        "current_projected_target_hash": value_hash(
            new_policy["projected_position_targets_normalized"]
        ),
    }


def _primary_cause(
    rows: list[dict[str, Any]], core: dict[str, Any]
) -> str:
    if not core["communication_pass"]:
        return "CORE_COMMUNICATION_FAILURE"
    if not core["sensing_pass"]:
        return "CORE_SENSING_FAILURE"
    contributions = {
        row["term"]: abs(float(row.get("signed_difference", 0.0)))
        for row in rows
        if row["term"] not in {
            "reconstructed_total",
            "reported_reward",
            "reconstruction_error",
        }
    }
    dominant = max(contributions, key=contributions.get)
    if dominant == "sensing_reward_term":
        return "CORE_SENSING_DEGRADATION_WITHIN_ACCEPTED_LIMITS"
    if dominant in {"switching_energy_penalty", "switching_time_penalty"}:
        return "SWITCHING_OR_MOVEMENT_COST"
    return "AUXILIARY_REWARD_TERM_CHANGE"


def _v2_csv_rows(evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    warnings = set(evaluation["warning_state_ids"])
    rows = [
        {
            "record_type": "heldout_state",
            **row,
            "warning_below_minus_0p05": int(row["state_id"]) in warnings,
        }
        for row in evaluation["reward_rows"]
    ]
    rows.extend(
        {
            "record_type": "hard_gate",
            "gate": key,
            "passed": value,
        }
        for key, value in evaluation["checks"].items()
    )
    rows.append(
        {
            "record_type": "summary",
            "endpoint_mean_kl": evaluation["endpoint_mean_kl"],
            "endpoint_max_kl": evaluation["endpoint_max_kl"],
            "reward_delta_mean": evaluation["actual_hbf_reward_delta_mean"],
            "reward_delta_min": evaluation["actual_hbf_reward_delta_min"],
            "reward_delta_linear_p10": evaluation[
                "actual_hbf_reward_delta_linear_p10"
            ],
            "warning_state_ids": evaluation["warning_state_ids"],
            "passed": evaluation["all_checks_pass"],
        }
    )
    return rows


def _fresh_checkpoint012_reload() -> dict[str, Any]:
    output = RUN_DIR / "checkpoint012_pre_update13_reload.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "diagnostics.stage2_v12_update12",
            "--mode",
            "reload",
            "--checkpoint",
            str(CHECKPOINT012),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    (RUN_DIR / "checkpoint012_pre_update13_reload.stdout.log").write_text(
        completed.stdout, encoding="utf-8"
    )
    (RUN_DIR / "checkpoint012_pre_update13_reload.stderr.log").write_text(
        completed.stderr, encoding="utf-8"
    )
    payload = _read_json(output) if output.is_file() else {}
    payload["fresh_process_returncode"] = completed.returncode
    payload["fresh_process_pass"] = bool(
        completed.returncode == 0 and payload.get("all_checks_pass") is True
    )
    return payload


def run_core_audit() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    RELEASES.mkdir(parents=True, exist_ok=True)
    v1_hash_before = _file_sha256(TRACKED_V1_COMPARISON)
    reproduction = verify_complete_reproduction()
    repeatability = verify_state1001_repeatability()
    baseline = repeatability["groups"]["checkpoint011"]["representative"]
    current = repeatability["groups"]["checkpoint012"]["representative"]
    decomposition = reward_decomposition_rows(
        baseline["physical"], current["physical"]
    )
    core = _state1001_core_checks(current)
    divergence = _first_material_divergence(baseline, current)
    cause = _primary_cause(decomposition, core)
    contract = _v2_contract()
    _write_json(V2_CONTRACT_PATH, contract)
    v2 = evaluate_core_effect_v2(
        _read_json(REPRODUCED_BASELINE_SUMMARY),
        _read_json(REPRODUCED_CURRENT_SUMMARY),
    )
    _write_csv(
        RELEASES / "layer1_stage2_v12_checkpoint012_v2_evaluation.csv",
        _v2_csv_rows(v2),
    )
    _write_csv(
        RELEASES / "layer1_stage2_v12_state1001_reward_decomposition.csv",
        decomposition,
    )
    _write_csv(
        RELEASES / "layer1_stage2_v12_state1001_trace_comparison.csv",
        _trace_comparison_rows(baseline, current),
    )
    _write_csv(
        RELEASES / "layer1_stage2_v12_state1001_comm_metrics.csv",
        _communication_rows(baseline, current),
    )
    _write_csv(
        RELEASES / "layer1_stage2_v12_state1001_sensing_metrics.csv",
        _sensing_rows(baseline, current),
    )
    v1_hash_after = _file_sha256(TRACKED_V1_COMPARISON)
    audit_checks = {
        "complete_paired_reproduction": reproduction["all_checks_pass"] is True,
        "state1001_three_fresh_processes_each": repeatability["all_checks_pass"] is True,
        "reward_reconstruction": all(
            abs(float(row["checkpoint011_signed_contribution"])) <= REWARD_ABS_TOLERANCE
            and abs(float(row["checkpoint012_signed_contribution"])) <= REWARD_ABS_TOLERANCE
            for row in decomposition
            if row["term"] == "reconstruction_error"
        ),
        "state1001_core_communication": core["communication_pass"] is True,
        "state1001_core_sensing": core["sensing_pass"] is True,
        "state1001_physical_queue": core["physical_queue_pass"] is True,
        "v2_all_eight_states": v2["all_checks_pass"] is True,
        "v2_warning_exactly_state1001": v2["warning_state_ids"] == [1001],
        "v1_file_immutable": (
            v1_hash_before == v1_hash_after == TRACKED_V1_FILE_SHA256
        ),
    }
    preliminary_pass = all(audit_checks.values())
    reload = _fresh_checkpoint012_reload() if preliminary_pass else {}
    audit_checks["checkpoint012_fresh_reload"] = bool(
        reload.get("fresh_process_pass")
    )
    authorization_checks = {
        "checkpoint_012_technically_valid": all(
            current["physical"]["v12_checks"].values()
        ),
        "checkpoint_012_core_communication_valid": core["communication_pass"],
        "checkpoint_012_core_sensing_valid": core["sensing_pass"],
        "checkpoint_012_aggregate_heldout_behavior_valid": v2[
            "all_checks_pass"
        ],
        "worst_state_composite_reward_warning_acknowledged": (
            v2["warning_state_ids"] == [1001]
        ),
        "update_13_authorized": all(audit_checks.values()),
        "checkpoint_012_reload_passed": bool(reload.get("fresh_process_pass")),
        "no_pending_partial_batch": bool(
            reload.get("checks", {}).get("rollout_empty")
        ),
    }
    authorization = {
        "schema_version": "checkpoint012_continuation_authorization_v1",
        "checkpoint": str(CHECKPOINT012.resolve()),
        "checkpoint_file_hashes": reload.get("file_hashes"),
        "source_commit": SOURCE_COMMIT,
        "stage2_numerical_schema": (
            V12_D2_PRIMARY_D1_SVD_FALLBACK_STAGE2_NUMERICAL_SCHEMA
        ),
        "stage2_numerical_contract_hash": V12_STAGE2_NUMERICAL_CONTRACT_HASH,
        "core_effect_evaluation_schema": V2_SCHEMA,
        "core_effect_evaluation_hash": v2["evaluation_hash"],
        "core_effect_contract_hash": contract["contract_hash"],
        "v1_result": "FAIL_POST_UPDATE12_EVALUATION",
        "v1_file_sha256": v1_hash_after,
        "worst_state_primary_cause": cause,
        "checks": authorization_checks,
    }
    authorization["authorization_hash"] = semantic_value_sha256(authorization)
    if all(authorization_checks.values()):
        _write_json(AUTHORIZATION_PATH, authorization)
    audit = {
        "schema_version": "stage2_v12_state1001_core_effect_audit_v1",
        "classification": (
            "PASS_CORE_EFFECT_AUDIT_AUTHORIZED_ONLY"
            if all(authorization_checks.values())
            else "FAIL_CORE_EFFECT_EVALUATION_V2"
        ),
        "reproduction": reproduction,
        "repeatability_hash": repeatability["repeatability_hash"],
        "reward_decomposition": decomposition,
        "core_checks": core,
        "first_material_divergence": divergence,
        "primary_cause": cause,
        "v1_result": "FAIL_POST_UPDATE12_EVALUATION",
        "v1_file_sha256_before": v1_hash_before,
        "v1_file_sha256_after": v1_hash_after,
        "v2_evaluation": v2,
        "checkpoint012_reload": reload,
        "authorization": authorization,
        "checks": audit_checks,
        "all_checks_pass": all(authorization_checks.values()),
    }
    audit["audit_hash"] = semantic_value_sha256(audit)
    _write_json(RUN_DIR / "core_effect_audit.json", audit)
    return audit


_FAILURE_INTERVAL_KEYS = (
    "M4_effective_hash",
    "actual_hbf_authoritative_acceptance_valid",
    "actual_hbf_q_metrics_finite",
    "actual_hbf_reward_authority_confirmed",
    "actual_hbf_sensing_quality_valid",
    "actual_hbf_sensing_utility",
    "actual_rate_domain_valid",
    "actual_user_rates_bps",
    "all_realized_covariances_finite",
    "all_realized_covariances_hermitian",
    "all_realized_covariances_psd",
    "covariance_reconstruction_valid",
    "factorization_valid",
    "factorized_hbf_gamma_fraction",
    "factorized_hbf_power_w",
    "physical_power_budget_valid",
    "provisional_covariance_sensing_utility",
    "q_abs_by_target",
    "q_rel_by_target",
    "solver_status",
    "stage2_candidate_source",
    "stage2_fallback_reason",
    "stage2_fallback_solver_invocation_count",
    "stage2_numerical_contract_hash",
    "stage2_numerical_schema",
    "stage2_primary_solver_invocation_count",
    "stage2_reward_based_candidate_selection",
    "stage2_total_clarabel_invocation_count",
    "stage2_total_scs_invocation_count",
    "v11_solver_contract_valid",
)


def _failed_physical_row(
    *,
    panel: str,
    state_id: int,
    label: str,
    error: Exception,
    captured_base: dict[str, Any] | None,
) -> dict[str, Any]:
    base = captured_base or {}
    raw_intervals = list(base.get("hbf_interval_audit", []))
    intervals = [
        {key: interval.get(key) for key in _FAILURE_INTERVAL_KEYS}
        for interval in raw_intervals
    ]
    action_identity = {
        "stay": base.get("stay"),
        "duration": base.get("executed_duration"),
        "target": base.get("executed_target_normalized"),
    }
    return {
        "state_id": int(state_id),
        "checkpoint": 13,
        "stage": f"{label}_{panel}",
        "panel": panel,
        "physical_evaluation_completed": False,
        "physical_evaluation_exception_type": type(error).__name__,
        "physical_evaluation_exception_message": str(error),
        "captured_result_row": bool(captured_base),
        "action_hash": (
            value_hash(action_identity) if captured_base is not None else None
        ),
        "reward": None,
        "q_abs": None,
        "q_rel": None,
        "queue_drops_bits": None,
        "final_queue_bits": None,
        "queue_capacity_bits_per_user": None,
        "switching_time_seconds": None,
        "switching_energy_joules": None,
        "minimum_active_user_rate_margin_bps": None,
        "gamma_fraction_margin": None,
        "physical_gates": {
            "gamma_fraction_one": False,
            "active_user_rate_fraction_one": False,
        },
        "interval_safety": intervals,
        "captured_reward": base.get("reward"),
        "captured_sensing_utility": base.get("sensing_utility"),
        "captured_fairness_penalty_by_interval": base.get(
            "fairness_penalty_by_fast_interval"
        ),
        "v12_checks": {
            "strict_physical_row_completed": False,
            "strict_validator_rejected_case": True,
        },
        "v12_all_checks_pass": False,
    }


def _evaluate_checkpoint013_tolerant() -> dict[str, Any]:
    label = "checkpoint013_v12_core_effect"
    checkpoint = CHECKPOINT013
    before = checkpoint_fingerprint(checkpoint)
    v12_evaluation.v11._load_target = _load_target
    bundle = v12_evaluation.v11._bundle(checkpoint, 13)
    manifest, heldout_records, observations = medium.restore_heldout_states(
        bundle["config"], bundle["encoder"]
    )
    v12_evaluation._configure_v12_evaluation()
    for record in heldout_records.values():
        migrated, migration = migrate_environment_snapshot_hbf_identity(
            record["snapshot"], bundle["env"], bundle["config"]
        )
        record["snapshot"] = migrated
        record["snapshot_migration"] = migration
    frozen, frozen_manifest = v12_evaluation.v11.prepare_frozen_panel(
        bundle["config"], bundle["env"]
    )
    policy_rows = [
        v12_evaluation.v11._policy_row(bundle, observation)
        for observation in observations
    ]
    if len(policy_rows) != 32:
        raise RuntimeError("fixed policy panel is not exactly 32 states")
    _write_json(RUN_DIR / f"{label}_policy32.json", policy_rows)
    requests = [
        *(
            ("frozen", state_id, frozen[state_id])
            for state_id in v12_evaluation.v11.FROZEN_IDS
        ),
        *(
            ("heldout", state_id, heldout_records[state_id])
            for state_id in v12_evaluation.v11.HELDOUT_PHYSICAL_IDS
        ),
    ]
    progress_path = RUN_DIR / f"{label}_physical_progress.json"
    physical_rows = (
        json.loads(progress_path.read_text(encoding="utf-8"))
        if progress_path.is_file()
        else []
    )
    for row in physical_rows:
        if "v12_checks" not in row and "v11_checks" in row:
            row["v12_checks"] = row.pop("v11_checks")
        if "v12_all_checks_pass" not in row and "v11_all_checks_pass" in row:
            row["v12_all_checks_pass"] = row.pop("v11_all_checks_pass")
    completed = {
        (str(row["panel"]), int(row["state_id"])) for row in physical_rows
    }
    for panel, state_id, record in requests:
        if (panel, state_id) in completed:
            continue
        captured: list[dict[str, Any]] = []
        original_result_row = shared.result_row

        def capture_result_row(*args: Any, **kwargs: Any) -> dict[str, Any]:
            value = original_result_row(*args, **kwargs)
            captured.append(copy.deepcopy(value))
            return value

        shared.result_row = capture_result_row
        try:
            try:
                row = diagnostic._physical_row(
                    bundle,
                    record,
                    state_id=state_id,
                    stage_name=f"{label}_{panel}",
                    source_tree_hash="v12_core_effect_evaluation",
                )
            except Exception as error:
                row = _failed_physical_row(
                    panel=panel,
                    state_id=state_id,
                    label=label,
                    error=error,
                    captured_base=captured[0] if captured else None,
                )
            else:
                row["panel"] = panel
                row["v12_checks"] = v12_evaluation._v12_physical_checks(row)
                row["v12_all_checks_pass"] = all(row["v12_checks"].values())
        finally:
            shared.result_row = original_result_row
        physical_rows.append(row)
        _write_json(progress_path, physical_rows)
        print(
            json.dumps(
                {
                    "label": label,
                    "panel": panel,
                    "state_id": state_id,
                    "completed": len(physical_rows),
                    "passed": row["v12_all_checks_pass"],
                    "exception": row.get(
                        "physical_evaluation_exception_message"
                    ),
                }
            ),
            flush=True,
        )
    after = checkpoint_fingerprint(checkpoint)
    summary = {
        "schema_version": "stage2_v12_checkpoint_evaluation_v2_tolerant_audit",
        "label": label,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_file_hashes": medium.engine.checkpoint_file_hashes(
            bundle["paths"]
        ),
        "checkpoint_before": before,
        "checkpoint_after": after,
        "checkpoint_unchanged": fingerprints_match(before, after),
        "heldout_manifest_hash": manifest["manifest_hash"],
        "frozen_manifest": frozen_manifest,
        "policy32": policy_rows,
        "physical_rows": physical_rows,
        "frozen_rows": [
            row for row in physical_rows if row["panel"] == "frozen"
        ],
        "heldout8_rows": [
            row for row in physical_rows if row["panel"] == "heldout"
        ],
        "policy32_count": len(policy_rows),
        "frozen_count": sum(
            row["panel"] == "frozen" for row in physical_rows
        ),
        "heldout8_count": sum(
            row["panel"] == "heldout" for row in physical_rows
        ),
        "physical_failure_rows": [
            row
            for row in physical_rows
            if row.get("v12_all_checks_pass") is not True
        ],
        "all_checks_pass": bool(
            len(policy_rows) == 32
            and len(physical_rows) == 12
            and all(
                row.get("v12_all_checks_pass") is True
                for row in physical_rows
            )
            and fingerprints_match(before, after)
        ),
    }
    summary["evaluation_hash"] = semantic_value_sha256(
        {
            "checkpoint": summary["checkpoint_file_hashes"],
            "policy32": policy_rows,
            "physical": physical_rows,
        }
    )
    _write_json(RUN_DIR / f"{label}_evaluation_summary.json", summary)
    return summary


def run_checkpoint013_evaluation() -> dict[str, Any]:
    current = _evaluate_checkpoint013_tolerant()
    baseline = _read_json(REPRODUCED_CURRENT_SUMMARY)
    evaluation = evaluate_core_effect_v2(baseline, current)
    evaluation["v1_result"] = None
    evaluation["comparison_scope"] = "checkpoint012_to_checkpoint013"
    for row in evaluation["reward_rows"]:
        checkpoint012_reward = row.pop(
            "checkpoint011_v12_actual_hbf_reward"
        )
        checkpoint013_reward = row.pop(
            "checkpoint012_actual_hbf_reward"
        )
        checkpoint012_action = row.pop(
            "checkpoint011_action_hash"
        )
        checkpoint013_action = row.pop(
            "checkpoint012_action_hash"
        )
        row["checkpoint012_actual_hbf_reward"] = checkpoint012_reward
        row["checkpoint013_actual_hbf_reward"] = checkpoint013_reward
        row["checkpoint012_action_hash"] = checkpoint012_action
        row["checkpoint013_action_hash"] = checkpoint013_action
    evaluation["evaluation_hash"] = semantic_value_sha256(
        {key: value for key, value in evaluation.items() if key != "evaluation_hash"}
    )
    _write_json(RUN_DIR / "checkpoint013_v2_evaluation.json", evaluation)
    _write_csv(
        RELEASES / "layer1_stage2_v12_checkpoint013_evaluation.csv",
        _v2_csv_rows(evaluation),
    )
    return evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("state1001", "audit", "checkpoint013"),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--update", type=int)
    parser.add_argument("--label")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "state1001":
        if None in (args.checkpoint, args.update, args.label, args.output):
            raise ValueError(
                "state1001 mode requires checkpoint, update, label, and output"
            )
        result = run_state1001_trace(
            args.checkpoint.resolve(),
            update=int(args.update),
            label=str(args.label),
            output=args.output.resolve(),
        )
    elif args.mode == "audit":
        result = run_core_audit()
    else:
        result = run_checkpoint013_evaluation()
    print(
        json.dumps(
            {
                "mode": args.mode,
                "all_checks_pass": result["all_checks_pass"],
                "classification": result.get("classification"),
            }
        )
    )
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
