from __future__ import annotations

import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import time
from typing import Any

import numpy as np
import yaml

from core.types import ContinuousPlacementTopAction
from diagnostics.audit_m4_final_tier1 import (
    DEFAULT_ANALOG_CONFIG,
    EXPECTED_CONTINUOUS_HASH,
    EXPECTED_FROZEN_A2_HASH,
    EXPECTED_M3_HASH,
)
from diagnostics.broader_no_update_placement_audit import (
    CONFIG_PATH,
    M3_MODE,
    M4_MODE,
    placement_catalog,
    top_action_row,
)
from solvers.hbf_communication_preservation import (
    resolve_hbf_algorithm_provenance,
    hbf_mode_config,
)
from train.continuous_stage1_common import (
    load_continuous_stage1_config,
    make_scenario9_offset_env,
)
from train.stage1_common import config_hash
from train.train_continuous_layer1 import (
    canonical_reward_breakdown,
    hbf_interval_audit_rows,
)


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_gram_whitened_stage2_repair"
)
CASES = (
    (0, "alternating_left_right"),
    (0, "compact_center"),
    (2, "compact_right"),
    (2, "compact_center"),
)


def main() -> None:
    run_targeted_confirmation(RUN_DIR)


def run_targeted_confirmation(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    top_path = run_dir / "targeted_confirmation_per_top_action.csv"
    fast_path = run_dir / "targeted_confirmation_per_fast_interval.csv"
    raw_path = run_dir / "targeted_confirmation_raw.json"
    progress_path = run_dir / "targeted_confirmation_progress.jsonl"
    for path in (top_path, fast_path, raw_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite targeted result: {path}")

    started = time.perf_counter()
    config = load_continuous_stage1_config(CONFIG_PATH, seed=20202)
    provenance = resolve_hbf_algorithm_provenance(
        hbf_mode_config(M4_MODE),
        system_config=config,
        realized_gap_schema_version="v2",
    )
    frozen = yaml.safe_load(DEFAULT_ANALOG_CONFIG.read_text(encoding="utf-8"))
    hashes = {
        "physical": config_hash(config),
        "M3": hbf_mode_config(M3_MODE).normalized_hash,
        "frozen_A2": str(frozen["analog_algorithm_hash"]),
        "M4": provenance["effective_hbf_algorithm_hash"],
        "M4_schema": provenance["hbf_algorithm_hash_schema"],
    }
    expected_frozen = {
        "physical": EXPECTED_CONTINUOUS_HASH,
        "M3": EXPECTED_M3_HASH,
        "frozen_A2": EXPECTED_FROZEN_A2_HASH,
    }
    if {key: hashes[key] for key in expected_frozen} != expected_frozen:
        raise RuntimeError("physical, M3, or frozen A2 identity changed")
    if hashes["M4_schema"] != "mode_specific_v3":
        raise RuntimeError("normalized M4 hash schema changed")

    catalog, _ = placement_catalog(config)
    env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=M4_MODE,
        trajectory_warmup_duration=2,
        initial_placement_mode="full_aperture_uniform",
        stale_warmup_steps=0,
    )
    stay = ContinuousPlacementTopAction(
        stay=True,
        target_positions_normalized=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=float
        ),
        duration=2,
    )
    records: list[dict[str, Any]] = []
    if progress_path.exists():
        records = [
            json.loads(line)
            for line in progress_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    completed = {
        (int(record["top_action"]["offset"]), record["top_action"]["placement_name"])
        for record in records
    }
    current_offset = 0
    for offset in (0, 2):
        while current_offset < offset:
            env.step_top(stay)
            current_offset += 1
        snapshot = env.get_full_snapshot()
        matched_hash = matched_predecision_hash(snapshot)
        placements = [name for case_offset, name in CASES if case_offset == offset]
        for placement in placements:
            if (offset, placement) in completed:
                continue
            env.restore_full_snapshot(snapshot)
            env.current_positions_meters = catalog[placement].copy()
            env.continuous_initialization_metadata = {
                "mode": "targeted_gram_whitened_confirmation",
                "source_placement_mode": placement,
                "trajectory_offset_warmup_steps": offset,
                "warmup_duration_fast_intervals": 2,
                "scenario_seed": 20202,
            }
            result = env.step_top(stay)
            reward = canonical_reward_breakdown(env, result)
            fast_rows = hbf_interval_audit_rows(
                env,
                result,
                reward,
                episode_index=0,
                slow_step_index=offset,
                global_step=len(records),
            )
            for row, interval_record in zip(fast_rows, env.last_fast_records):
                audit = dict(
                    interval_record["realized_gap"].hbf_result.audit or {}
                )
                row.update(
                    {
                        "offset": offset,
                        "placement_name": placement,
                        "duration": 2,
                        "top_action_id": f"offset_{offset:03d}__{placement}",
                        "matched_predecision_state_hash": matched_hash,
                        "policy_update": False,
                        "stage2_status": audit.get("stage2_status"),
                        "m4_stage2_parameterization_used": audit.get(
                            "m4_stage2_parameterization_used"
                        ),
                        "stage2_zero_slack_elimination_used": audit.get(
                            "stage2_zero_slack_elimination_used"
                        ),
                        "stage2_slack_variable_count": audit.get(
                            "stage2_slack_variable_count"
                        ),
                        "gram_rank": audit.get("gram_rank"),
                        "gram_condition_number_positive_subspace": audit.get(
                            "gram_condition_number_positive_subspace"
                        ),
                        "gram_whitening_residual": audit.get(
                            "gram_whitening_residual"
                        ),
                        "gram_whitening_power_identity_residual": audit.get(
                            "gram_whitening_power_identity_residual"
                        ),
                        "gram_whitening_valid_every_rb": audit.get(
                            "gram_whitening_valid_every_rb"
                        ),
                        "gram_whitening_power_identity_valid_every_rb": audit.get(
                            "gram_whitening_power_identity_valid_every_rb"
                        ),
                        "raw_stage2_candidate_passed_all_postchecks": audit.get(
                            "raw_stage2_candidate_passed_all_postchecks"
                        ),
                        "whitened_stage2_candidate_postcheck_checks": audit.get(
                            "whitened_stage2_candidate_postcheck_checks"
                        ),
                        "whitened_stage2_candidate_postcheck_failures": audit.get(
                            "whitened_stage2_candidate_postcheck_failures"
                        ),
                        "whitened_stage2_candidate_failure_reason": audit.get(
                            "whitened_stage2_candidate_failure_reason"
                        ),
                        "actual_hbf_metric_available": audit.get(
                            "actual_hbf_metric_available"
                        ),
                        "actual_hbf_reward_authority_confirmed": audit.get(
                            "actual_hbf_reward_authority_confirmed"
                        ),
                    }
                )
                valid, failures = interval_valid(row, hashes["M4"])
                row["fast_interval_valid"] = valid
                row["fast_interval_failures"] = failures
            top = targeted_top_action_row(
                offset,
                placement,
                f"offset_{offset:03d}__{placement}",
                matched_hash,
                result,
                reward,
                fast_rows,
            )
            top["duration"] = 2
            top["M4_effective_hash"] = hashes["M4"]
            top["hbf_algorithm_hash_schema"] = hashes["M4_schema"]
            record = {"top_action": top, "fast_intervals": fast_rows}
            records.append(record)
            completed.add((offset, placement))
            with progress_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(record, sort_keys=True, default=json_default) + "\n"
                )
            print(
                json.dumps(
                    {
                        "offset": offset,
                        "placement": placement,
                        "all_fast_valid": top["all_fast_valid"],
                        "runtime_seconds": time.perf_counter() - started,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        env.restore_full_snapshot(snapshot)

    expected = set(CASES)
    observed = {
        (int(record["top_action"]["offset"]), record["top_action"]["placement_name"])
        for record in records
    }
    if observed != expected:
        raise RuntimeError("targeted runner did not execute exactly the authorized cases")
    matched_by_offset = {
        offset: {
            record["top_action"]["matched_predecision_state_hash"]
            for record in records
            if int(record["top_action"]["offset"]) == offset
        }
        for offset in (0, 2)
    }
    if any(len(values) != 1 for values in matched_by_offset.values()):
        raise RuntimeError("targeted placements do not share matched snapshots")
    top_rows = [record["top_action"] for record in records]
    fast_rows = [row for record in records for row in record["fast_intervals"]]
    write_csv(top_path, top_rows)
    write_csv(fast_path, fast_rows)
    payload = {
        "schema_version": "targeted_gram_whitened_confirmation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorized_cases": [list(case) for case in CASES],
        "executed_case_count": len(records),
        "fast_interval_count": len(fast_rows),
        "matched_predecision_hashes_by_offset": {
            str(key): sorted(value) for key, value in matched_by_offset.items()
        },
        "all_top_actions_valid": bool(
            all(row["all_fast_valid"] for row in top_rows)
        ),
        "all_fast_intervals_valid": bool(
            all(row["fast_interval_valid"] for row in fast_rows)
        ),
        "hashes": hashes,
        "policy_updates": 0,
        "runtime_seconds": time.perf_counter() - started,
        "records": records,
    }
    raw_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=json_default) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in payload.items() if key != "records"}, indent=2))
    return payload


def interval_valid(row: dict[str, Any], expected_m4_hash: str) -> tuple[bool, list[str]]:
    failures: list[str] = []
    required_true = (
        "hbf_reward_authority_confirmed",
        "actual_hbf_metric_available",
        "actual_hbf_reward_authority_confirmed",
        "stage2_zero_slack_elimination_used",
        "gram_whitening_valid_every_rb",
        "gram_whitening_power_identity_valid_every_rb",
        "raw_stage2_candidate_passed_all_postchecks",
        "raw_covariance_power_valid",
        "physical_power_budget_valid",
        "post_factorization_power_valid",
        "post_factorization_constraint_valid",
        "factorization_valid",
        "queue_reward_reconciliation_pass",
    )
    for key in required_true:
        if row.get(key) is not True:
            failures.append(key)
    if str(row.get("solver_status")) != "ok":
        failures.append("solver_status")
    if row.get("full_covariance_stage1_status") != (
        "certified_numerical_zero_slack_from_m3"
    ):
        failures.append("stage1_status")
    if row.get("m4_stage2_parameterization_used") != "gram_whitened_zero_slack":
        failures.append("parameterization")
    if row.get("stage2_slack_variable_count") != 0:
        failures.append("stage2_slack_variable_count")
    if not np.isclose(number(row.get("factorized_hbf_gamma_fraction")), 1.0):
        failures.append("gamma_fraction")
    if not np.isclose(number(row.get("active_user_rate_target_fraction")), 1.0):
        failures.append("active_user_rate")
    if row.get("fallback_used") is not False or row.get("fd_fallback_reason"):
        failures.append("fallback")
    if row.get("M4_effective_hash") != expected_m4_hash:
        failures.append("M4_hash")
    if row.get("hbf_algorithm_hash_schema") != "mode_specific_v3":
        failures.append("hash_schema")
    try:
        if not np.isfinite(float(row["sensing_utility_hbf"])):
            failures.append("finite_sensing")
    except (KeyError, TypeError, ValueError):
        failures.append("finite_sensing")
    return not failures, failures


def targeted_top_action_row(
    offset: int,
    placement: str,
    top_action_id: str,
    matched_hash: str,
    result,
    reward: dict[str, Any],
    fast_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if fast_rows and all(row["fast_interval_valid"] for row in fast_rows):
        return top_action_row(
            offset,
            placement,
            top_action_id,
            matched_hash,
            result,
            reward,
            fast_rows,
        )
    valid_utilities = [
        number(row.get("sensing_utility_hbf"))
        for row in fast_rows
        if np.isfinite(number(row.get("sensing_utility_hbf")))
    ]
    return {
        "offset": int(offset),
        "placement_name": placement,
        "top_action_id": top_action_id,
        "matched_predecision_state_hash": matched_hash,
        "fast_interval_count": len(fast_rows),
        "wall_clock_duration_seconds": float(result.cycle_time),
        "mean_current_normalized_utility": (
            float(np.mean(valid_utilities)) if valid_utilities else None
        ),
        "wallclock_current_normalized_sensing_utility": float(result.sensing_avg),
        "top_reward": float(result.reward),
        "all_fast_valid": False,
        "invalid_fast_interval_count": sum(
            not row["fast_interval_valid"] for row in fast_rows
        ),
        "any_fallback": bool(any(row.get("fallback_used") for row in fast_rows)),
        "policy_update_count": 0,
    }


def matched_predecision_hash(snapshot: dict[str, Any]) -> str:
    matched = copy.deepcopy(snapshot)
    matched.pop("current_positions_meters", None)
    matched.pop("continuous_initialization_metadata", None)
    return hashlib.sha256(pickle.dumps(matched, protocol=5)).hexdigest()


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
                    key: csv_value(row.get(key))
                    for key in fields
                }
            )


def csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return json.dumps(value, sort_keys=True, default=json_default)
    if isinstance(value, np.generic):
        return value.item()
    return value


def number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


if __name__ == "__main__":
    main()
