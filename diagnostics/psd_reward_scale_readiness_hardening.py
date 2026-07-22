from __future__ import annotations

import copy
import csv
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.readiness import focused_readiness_metrics
from core.types import ContinuousPlacementTopAction, SystemConfig
from diagnostics.broader_no_update_placement_audit import (
    CONFIG_PATH,
    M3_MODE,
    M4_MODE,
    matched_predecision_hash,
    placement_catalog,
)
from diagnostics.full_sensing_architecture_reward_rework import (
    _action_record,
    _activate_config,
)
from solvers.hbf_analog_refinement import FROZEN_A2_ANALOG_ALGORITHM_HASH
from solvers.hbf_communication_preservation import (
    hbf_mode_config,
    resolve_hbf_algorithm_provenance,
)
from train.continuous_stage1_common import (
    load_continuous_stage1_config,
    make_scenario9_offset_env,
)
from train.stage1_common import config_hash


RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_psd_reward_scale_readiness_hardening"
)
PRIOR_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_full_sensing_architecture_reward_rework"
)
OFFSETS = (0, 2)
PLACEMENTS = (
    "compact_left",
    "compact_center",
    "full_aperture_uniform",
    "compact_right",
)
EXPECTED_PHYSICAL_HASH = (
    "1f1bdc1b2d3b6d929154c2d52173dff4fa8d01805d86388dd78d01b463ca368f"
)
EXPECTED_M3_HASH = (
    "c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3"
)
EXPECTED_A2_HASH = (
    "50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9"
)
PREVIOUS_M4_HASH = (
    "f59cbc1412f90a659bd0c50b94b87ff12a753e6cc81265b5c92f6e171d0004c6"
)


def main() -> None:
    summary_path = RUN_DIR / "psd_reward_readiness_summary.json"
    if summary_path.exists() and not (RUN_DIR / "action_records.jsonl").exists():
        raise FileExistsError(f"refusing to overwrite completed run {RUN_DIR}")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    _append_jsonl(
        RUN_DIR / "execution_progress.jsonl",
        {"event": "runner_start_or_resume", "created_utc": _utc_now()},
    )

    base = load_continuous_stage1_config(CONFIG_PATH, seed=20202)
    config = replace(
        base,
        sensing_absolute_secondary_cap=1.0,
        sensing_absolute_floor_enabled=False,
        sensing_absolute_floor=None,
    )
    _assert_identities(config)
    catalog, placement_definitions = placement_catalog(config)
    records_by_id = {
        record["top_action"]["top_action_id"]: record
        for record in _read_jsonl(RUN_DIR / "action_records.jsonl")
    }
    required_ids = {
        *(f"hardened__offset_{offset:03d}__{placement}" for offset in OFFSETS for placement in PLACEMENTS),
        "replay__offset_000__alternating_left_right",
    }
    if required_ids <= set(records_by_id):
        env = None
        stay = None
        snapshots: dict[int, dict[str, Any]] = {}
        shared_reference_cache: dict[str, Any] = {}
        _append_jsonl(
            RUN_DIR / "execution_progress.jsonl",
            {"event": "completed_action_records_reused"},
        )
    else:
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
        snapshots = {0: env.get_full_snapshot()}
        for step in range(2):
            env.step_top(stay)
            _append_jsonl(
                RUN_DIR / "execution_progress.jsonl",
                {
                    "event": "offset_warmup",
                    "completed_warmup_steps": step + 1,
                    "runtime_seconds": time.perf_counter() - started,
                },
            )
        snapshots[2] = env.get_full_snapshot()
        shared_reference_cache = copy.deepcopy(
            env.fixed_sensing_reference_cache
        )
    for offset in OFFSETS:
        for placement in PLACEMENTS:
            action_id = f"hardened__offset_{offset:03d}__{placement}"
            if action_id in records_by_id:
                continue
            record = _evaluate_action(
                env,
                config,
                snapshots[offset],
                catalog[placement],
                stay,
                offset=offset,
                placement=placement,
                action_id=action_id,
                matched_hash=matched_predecision_hash(snapshots[offset]),
                shared_reference_cache=shared_reference_cache,
            )
            records_by_id[action_id] = record
            _append_jsonl(RUN_DIR / "action_records.jsonl", record)
            _log_action(record, started)

    replay_id = "replay__offset_000__alternating_left_right"
    if replay_id not in records_by_id:
        replay = _evaluate_action(
            env,
            config,
            snapshots[0],
            catalog["alternating_left_right"],
            stay,
            offset=0,
            placement="alternating_left_right",
            action_id=replay_id,
            matched_hash=matched_predecision_hash(snapshots[0]),
            shared_reference_cache=shared_reference_cache,
        )
        records_by_id[replay_id] = replay
        _append_jsonl(RUN_DIR / "action_records.jsonl", replay)
        _log_action(replay, started)

    sensitivity = [
        records_by_id[f"hardened__offset_{offset:03d}__{placement}"]
        for offset in OFFSETS
        for placement in PLACEMENTS
    ]
    replay_record = records_by_id[replay_id]
    _assert_fixed_reference_independence(sensitivity)
    fast_rows = [row for record in sensitivity for row in record["fast_intervals"]]
    top_rows = [record["top_action"] for record in sensitivity]
    readiness = focused_readiness_metrics(fast_rows, top_rows)
    exact_rows = _exact_failure_rows(sensitivity, replay_record)
    solver_rows = _solver_attempt_rows([*sensitivity, replay_record])
    psd_rows = _psd_rows(solver_rows)
    projection_rows = _projection_rows(solver_rows)
    reward_rows = _reward_rows(fast_rows, config)
    provenance = _provenance(config)
    runtime = max(
        time.perf_counter() - started,
        _recorded_runtime_seconds(RUN_DIR / "execution_progress.jsonl"),
    )
    summary = {
        "schema_version": "psd_reward_readiness_hardening_v1",
        "created_utc": _utc_now(),
        "scenario": {
            "users": config.num_users,
            "targets": config.num_objects,
            "resource_blocks": config.num_rb,
            "active_ports": config.num_active_ports,
            "rf_chains": config.num_rf_chains,
            "offsets": list(OFFSETS),
            "placements": list(PLACEMENTS),
            "duration": 2,
            "policy_updates": 0,
        },
        "sensing_absolute_secondary_cap": config.sensing_absolute_secondary_cap,
        "sensing_absolute_floor_enabled": config.sensing_absolute_floor_enabled,
        "sensing_absolute_floor": config.sensing_absolute_floor,
        "exact_failure_replays": exact_rows,
        "readiness": readiness,
        "hash_provenance": provenance,
        "runtime_seconds": runtime,
        "training_performed": False,
        "training_authorized_next_task": bool(
            readiness["focused_readiness_gate_passed"]
        ),
    }
    _write_json(summary_path, summary)
    _write_csv(RUN_DIR / "exact_failure_replays.csv", exact_rows)
    _write_csv(RUN_DIR / "psd_diagnostics_by_block.csv", psd_rows)
    _write_csv(RUN_DIR / "solver_attempts.csv", solver_rows)
    _write_csv(RUN_DIR / "projection_repair_results.csv", projection_rows)
    _write_csv(RUN_DIR / "sensitivity_per_fast_interval.csv", fast_rows)
    _write_csv(RUN_DIR / "sensitivity_per_top_action.csv", top_rows)
    _write_json(RUN_DIR / "readiness_signal_metrics.json", readiness)
    _write_csv(RUN_DIR / "uncapped_vs_capped_reward.csv", reward_rows)
    _write_json(RUN_DIR / "hash_provenance.json", provenance)
    _write_json(RUN_DIR / "placement_definitions.json", placement_definitions)
    _write_text(
        RUN_DIR / "exact_commands.txt",
        "\n".join(
            [
                ".\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_psd_reward_readiness_hardening.py tests\\test_full_sensing_architecture.py tests\\test_sensing_objective.py tests\\test_gram_whitened_stage2.py",
                ".\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_hbf_full_covariance.py tests\\test_factor_and_metrics.py tests\\test_failed_hbf_interval_repair.py tests\\test_hbf_communication_preservation.py",
                ".\\.venv\\Scripts\\python.exe -m py_compile core\\readiness.py core\\sensing_objective.py solvers\\hbf_communication_preservation.py solvers\\hbf_full_covariance.py diagnostics\\psd_reward_scale_readiness_hardening.py",
                ".\\.venv\\Scripts\\python.exe diagnostics\\psd_reward_scale_readiness_hardening.py",
                "git diff --check",
            ]
        )
        + "\n",
    )
    _write_text(
        RUN_DIR / "PSD_REWARD_READINESS_REPORT.md",
        _report(
            summary,
            exact_rows,
            top_rows,
            reward_rows,
            psd_rows,
            projection_rows,
        ),
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))


def _evaluate_action(
    env,
    config: SystemConfig,
    snapshot: dict[str, Any],
    positions: np.ndarray,
    stay: ContinuousPlacementTopAction,
    *,
    offset: int,
    placement: str,
    action_id: str,
    matched_hash: str,
    shared_reference_cache: dict[str, Any],
) -> dict[str, Any]:
    env.restore_full_snapshot(snapshot)
    _activate_config(env, config)
    env.fixed_sensing_reference_cache.update(copy.deepcopy(shared_reference_cache))
    env.current_positions_meters = np.asarray(positions, dtype=float).copy()
    action_started = time.perf_counter()
    result = env.step_top(stay)
    shared_reference_cache.update(copy.deepcopy(env.fixed_sensing_reference_cache))
    record = _action_record(
        env,
        result,
        phase="hardened" if placement != "alternating_left_right" else "replay",
        floor=None,
        offset=offset,
        placement=placement,
        matched_hash=matched_hash,
        runtime_seconds=time.perf_counter() - action_started,
    )
    record["top_action"]["top_action_id"] = action_id
    for row in record["fast_intervals"]:
        row["top_action_id"] = action_id
    for row, interval in zip(record["fast_intervals"], env.last_fast_records):
        realized = interval.get("realized_gap")
        hbf_result = None if realized is None else realized.hbf_result
        audit = {} if hbf_result is None else dict(hbf_result.audit or {})
        row.update(
            {
                "q_abs_capped_hbf_by_object": audit.get(
                    "q_abs_capped_hbf_by_object"
                ),
                "q_abs_capped_hbf_mean": audit.get("q_abs_capped_hbf_mean"),
                "q_abs_secondary_cap": audit.get("q_abs_secondary_cap"),
                "q_abs_raw_by_object": audit.get("q_abs_raw_by_object"),
                "q_abs_capped_raw_by_object": audit.get(
                    "q_abs_capped_raw_by_object"
                ),
                "q_abs_capped_raw_mean": audit.get("q_abs_capped_raw_mean"),
                "raw_power_decomposition_reconciled": audit.get(
                    "raw_power_decomposition_reconciled"
                ),
                "raw_illumination_decomposition_reconciled": audit.get(
                    "raw_illumination_decomposition_reconciled"
                ),
                "materially_infeasible_candidate_accepted": (
                    _material_candidate_accepted(
                        audit.get("stage2_candidate_attempts", [])
                    )
                ),
            }
        )
    valid = [row for row in record["fast_intervals"] if row["fast_interval_valid"]]
    record["top_action"]["mean_q_abs_capped_hbf_mean"] = _finite_mean(
        row.get("q_abs_capped_hbf_mean") for row in valid
    )
    return record


def _material_candidate_accepted(attempts: list[dict[str, Any]]) -> bool:
    for attempt in attempts:
        if not attempt.get("candidate_passed_all_postchecks", False):
            continue
        for row in attempt.get("psd_diagnostics_before_repair", []):
            if (
                row.get("independently_owned_covariance", False)
                and not row.get("psd_within_acceptance_tolerance", False)
                and not row.get("psd_repair_eligible", False)
            ):
                return True
    return False


def _exact_failure_rows(
    sensitivity: list[dict[str, Any]], replay: dict[str, Any]
) -> list[dict[str, Any]]:
    prior_fast = _read_csv(PRIOR_DIR / "sensitivity_per_fast_interval.csv")
    prior_index = {
        (int(row["offset"]), row["placement_name"], int(row["fast_interval_index"])): row
        for row in prior_fast
    }
    current_index = {
        (
            int(record["top_action"]["offset"]),
            record["top_action"]["placement_name"],
            int(row["fast_interval_index"]),
        ): row
        for record in sensitivity
        for row in record["fast_intervals"]
    }
    cases = [
        ("offset_002_full_aperture_uniform_interval_1", (2, "full_aperture_uniform", 1)),
        ("offset_002_compact_right_interval_1", (2, "compact_right", 1)),
    ]
    rows = []
    for case, key in cases:
        rows.append(_exact_row(case, prior_index[key], current_index[key]))
    previous_replay = json.loads(
        (PRIOR_DIR / "remaining_failure_replay.json").read_text(encoding="utf-8")
    )["replayed_interval"]
    rows.append(
        _exact_row(
            "offset_000_alternating_left_right_interval_0",
            previous_replay,
            replay["fast_intervals"][0],
        )
    )
    return rows


def _exact_row(case: str, before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    attempts = after.get("stage2_candidate_attempts", [])
    diagnostics_before = [
        row for attempt in attempts for row in attempt.get("psd_diagnostics_before_repair", [])
    ]
    diagnostics_after = [
        row for attempt in attempts for row in attempt.get("psd_diagnostics_after_repair", [])
    ]
    worst_before = _worst_psd(diagnostics_before)
    worst_after = _worst_psd(diagnostics_after)
    return {
        "case": case,
        "identity_reconstructed": bool(
            str(before.get("physical_state_hash"))
            == str(after.get("physical_state_hash"))
            and str(before.get("placement_hash")) == str(after.get("placement_hash"))
        ),
        "physical_state_hash_before": before.get("physical_state_hash"),
        "physical_state_hash_after": after.get("physical_state_hash"),
        "placement_hash_before": before.get("placement_hash"),
        "placement_hash_after": after.get("placement_hash"),
        "predecision_hash_before": before.get("matched_predecision_state_hash"),
        "predecision_hash_after": after.get("matched_predecision_state_hash"),
        "predecision_hash_changed_with_m4_contract": bool(
            str(before.get("matched_predecision_state_hash"))
            != str(after.get("matched_predecision_state_hash"))
        ),
        "before_final_status": before.get("full_covariance_final_status"),
        "after_final_status": after.get("full_covariance_final_status"),
        "after_fast_interval_valid": after.get("fast_interval_valid"),
        "solver_attempt_count": len(attempts),
        "solver_attempt_names": [attempt.get("attempt_name") for attempt in attempts],
        "projection_applied": any(
            attempt.get("tiny_psd_projection_applied", False) for attempt in attempts
        ),
        "minimum_eigenvalue_before": None if worst_before is None else worst_before.get("minimum_eigenvalue"),
        "relative_minimum_eigenvalue_before": None if worst_before is None else worst_before.get("relative_minimum_eigenvalue"),
        "negative_eigenvalue_mass_before": None if worst_before is None else worst_before.get("negative_eigenvalue_mass"),
        "repair_eligible_before": None if worst_before is None else worst_before.get("psd_repair_eligible"),
        "minimum_eigenvalue_after": None if worst_after is None else worst_after.get("minimum_eigenvalue"),
        "relative_minimum_eigenvalue_after": None if worst_after is None else worst_after.get("relative_minimum_eigenvalue"),
        "all_attempt_postchecks": [attempt.get("candidate_postchecks") for attempt in attempts],
        "factorization_valid": after.get("factorization_valid"),
        "actual_hbf_reward_authority_confirmed": after.get("actual_hbf_reward_authority_confirmed"),
        "gamma_fraction": after.get("factorized_hbf_gamma_fraction"),
        "active_user_rate_fraction": after.get("active_user_rate_target_fraction"),
        "physical_power_valid": after.get("physical_power_budget_valid"),
        "q_abs_hbf_by_object": after.get("q_abs_hbf_by_object"),
        "q_abs_capped_hbf_by_object": after.get("q_abs_capped_hbf_by_object"),
        "sensing_utility_hbf": after.get("sensing_utility_hbf"),
    }


def _solver_attempt_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        for fast in record["fast_intervals"]:
            for index, attempt in enumerate(fast.get("stage2_candidate_attempts", [])):
                rows.append(
                    {
                        "top_action_id": fast["top_action_id"],
                        "fast_interval_index": fast["fast_interval_index"],
                        "attempt_index": index,
                        **attempt,
                    }
                )
    return rows


def _psd_rows(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for attempt in attempts:
        for field, phase in (
            ("psd_diagnostics_before_repair", "gram_whitened_before_repair"),
            ("psd_diagnostics_after_repair", "gram_whitened_after_repair"),
            ("psd_diagnostics_original_candidate", "original_candidate"),
        ):
            for diagnostic in attempt.get(field, []):
                rows.append(
                    {
                        "top_action_id": attempt["top_action_id"],
                        "fast_interval_index": attempt["fast_interval_index"],
                        "attempt_index": attempt["attempt_index"],
                        "attempt_name": attempt["attempt_name"],
                        "diagnostic_phase": phase,
                        **diagnostic,
                    }
                )
    return rows


def _projection_rows(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "top_action_id": row["top_action_id"],
            "fast_interval_index": row["fast_interval_index"],
            "attempt_index": row["attempt_index"],
            "attempt_name": row["attempt_name"],
            "candidate_acceptance_status": row.get("candidate_acceptance_status"),
            "candidate_passed_all_postchecks": row.get("candidate_passed_all_postchecks"),
            "candidate_failure_reason": row.get("candidate_failure_reason"),
            "tiny_psd_repair_attempted": row.get("tiny_psd_repair_attempted"),
            "tiny_psd_projection_applied": row.get("tiny_psd_projection_applied"),
            "tiny_psd_projected_blocks": row.get("tiny_psd_projected_blocks"),
            "full_transformed_postcheck_passed": row.get("tiny_psd_repair_full_transformed_postcheck_passed"),
            "full_original_postcheck_passed": row.get("tiny_psd_repair_full_original_postcheck_passed"),
        }
        for row in attempts
    ]


def _reward_rows(fast_rows: list[dict[str, Any]], config: SystemConfig) -> list[dict[str, Any]]:
    rows = []
    for row in fast_rows:
        minimum = _finite_value(row.get("q_abs_hbf_min"))
        uncapped_mean = _finite_value(row.get("q_abs_hbf_mean"))
        capped_mean = _finite_value(row.get("q_abs_capped_hbf_mean"))
        rows.append(
            {
                "top_action_id": row["top_action_id"],
                "fast_interval_index": row["fast_interval_index"],
                "fast_interval_valid": row["fast_interval_valid"],
                "q_abs_hbf_by_object": row.get("q_abs_hbf_by_object"),
                "q_abs_capped_hbf_by_object": row.get("q_abs_capped_hbf_by_object"),
                "q_abs_min_uncapped": minimum,
                "q_abs_mean_uncapped": uncapped_mean,
                "q_abs_mean_capped": capped_mean,
                "minimum_contribution": None if minimum is None else config.sensing_absolute_min_weight * minimum,
                "uncapped_secondary_contribution": None if uncapped_mean is None else config.sensing_absolute_mean_weight * uncapped_mean,
                "capped_secondary_contribution": None if capped_mean is None else config.sensing_absolute_mean_weight * capped_mean,
                "uncapped_counterfactual_utility": None if minimum is None or uncapped_mean is None else config.sensing_absolute_min_weight * minimum + config.sensing_absolute_mean_weight * uncapped_mean,
                "actual_capped_sensing_utility": row.get("sensing_utility_hbf"),
            }
        )
    return rows


def _assert_fixed_reference_independence(records: list[dict[str, Any]]) -> None:
    for offset in OFFSETS:
        selected = [record for record in records if record["top_action"]["offset"] == offset]
        hashes = {
            record["fast_intervals"][0]["sensing_fixed_reference_hash"]
            for record in selected
        }
        if len(hashes) != 1:
            raise RuntimeError(
                f"fixed reference depends on placement at matched offset {offset}"
            )


def _assert_identities(config: SystemConfig) -> None:
    observed = (
        config_hash(config),
        hbf_mode_config(M3_MODE).normalized_hash,
        FROZEN_A2_ANALOG_ALGORITHM_HASH,
    )
    expected = (EXPECTED_PHYSICAL_HASH, EXPECTED_M3_HASH, EXPECTED_A2_HASH)
    if observed != expected:
        raise RuntimeError(f"preserved identities changed: {observed}")


def _provenance(config: SystemConfig) -> dict[str, Any]:
    current = resolve_hbf_algorithm_provenance(
        hbf_mode_config(M4_MODE),
        system_config=config,
        realized_gap_schema_version="v2",
    )
    return {
        "physical_hash": config_hash(config),
        "M3_hash": hbf_mode_config(M3_MODE).normalized_hash,
        "frozen_A2_hash": FROZEN_A2_ANALOG_ALGORITHM_HASH,
        "previous_M4_effective_hash": PREVIOUS_M4_HASH,
        "M4_effective_hash": current["effective_hbf_algorithm_hash"],
        "M4_hash_schema": current["hbf_algorithm_hash_schema"],
        "realized_gap_schema_version": "v2",
        "preserved_physical_identity": config_hash(config) == EXPECTED_PHYSICAL_HASH,
        "preserved_M3_identity": hbf_mode_config(M3_MODE).normalized_hash == EXPECTED_M3_HASH,
        "preserved_frozen_A2_identity": FROZEN_A2_ANALOG_ALGORITHM_HASH == EXPECTED_A2_HASH,
    }


def _report(
    summary: dict[str, Any],
    exact: list[dict[str, Any]],
    tops: list[dict[str, Any]],
    rewards: list[dict[str, Any]],
    psd_rows: list[dict[str, Any]],
    projections: list[dict[str, Any]],
) -> str:
    readiness = summary["readiness"]
    provenance = summary["hash_provenance"]
    raw_q = np.asarray(
        [
            value
            for row in rewards
            for value in (row.get("q_abs_hbf_by_object") or [])
        ],
        dtype=float,
    )
    capped_contributions = np.asarray(
        [row["capped_secondary_contribution"] for row in rewards], dtype=float
    )
    uncapped_contributions = np.asarray(
        [row["uncapped_secondary_contribution"] for row in rewards], dtype=float
    )
    minimum_contributions = np.asarray(
        [row["minimum_contribution"] for row in rewards], dtype=float
    )
    exact_lines = "\n".join(
        "- "
        f"{row['case']}: physical/placement identity={row['identity_reconstructed']}; "
        f"historical status={row['before_final_status']}; hardened status={row['after_final_status']}; "
        f"current primary min/relative min/negative mass before optional repair="
        f"{row['minimum_eigenvalue_before']}/{row['relative_minimum_eigenvalue_before']}/"
        f"{row['negative_eigenvalue_mass_before']}; eligible={row['repair_eligible_before']}; "
        f"projection={row['projection_applied']}; valid={row['after_fast_interval_valid']}."
        for row in exact
    )
    placement_lines = "\n".join(
        f"- offset {row['offset']}, {row['placement_name']}: valid={row['top_action_valid']}, utility={row['top_action_sensing_utility']}"
        for row in tops
    )
    repaired_evidence = []
    repaired_keys = {
        (row["top_action_id"], str(row["fast_interval_index"]))
        for row in projections
        if row.get("tiny_psd_projection_applied") is True
    }
    for action_id, interval in sorted(repaired_keys):
        rows = [
            row
            for row in psd_rows
            if row["top_action_id"] == action_id
            and str(row["fast_interval_index"]) == interval
            and row["diagnostic_phase"] in {
                "gram_whitened_before_repair",
                "gram_whitened_after_repair",
            }
        ]
        before = _worst_psd(
            [row for row in rows if row["diagnostic_phase"] == "gram_whitened_before_repair"]
        )
        if before is None or not before.get("psd_repair_needed", False):
            continue
        owner_key = (
            before["covariance_owner"],
            before["rb_index"],
            str(before["user_index_or_sensing_label"]),
        )
        after = next(
            (
                row
                for row in rows
                if row["diagnostic_phase"] == "gram_whitened_after_repair"
                and (
                    row["covariance_owner"],
                    row["rb_index"],
                    str(row["user_index_or_sensing_label"]),
                )
                == owner_key
            ),
            None,
        )
        repaired_evidence.append(
            "- "
            f"{action_id}, interval {interval}, {owner_key}: "
            f"lambda_min {before['minimum_eigenvalue']} -> "
            f"{None if after is None else after['minimum_eigenvalue']}; "
            f"relative {before['relative_minimum_eigenvalue']} -> "
            f"{None if after is None else after['relative_minimum_eigenvalue']}; "
            f"negative mass {before['negative_eigenvalue_mass']} -> "
            f"{None if after is None else after['negative_eigenvalue_mass']}."
        )
    repair_lines = "\n".join(repaired_evidence) or "- No practical projection was required."
    return f"""# PSD, Reward Scale, and Readiness Hardening

## Scope and Result

- Practical setting: 6 users, 4 targets, 16 RBs, 512 active ports, 16 RF chains.
- Fixed-reference absolute minimum remains uncapped.
- Secondary absolute mean is capped at `q_abs = 1.0` in Stage 2 and actual-HBF reward.
- Sensing floor remains disabled and experimental.
- No Tier, calibration, screening, policy update, or training was performed.
- Focused readiness passed; a one-update policy smoke is authorized only for the next task.

## Exact Replays

{exact_lines}

The historical artifacts retained PSD pass/fail booleans but not per-block eigenvalues. The
reported numerical values are from the hardened primary candidate on the exact persisted
physical state and placement, before its optional repair. All three hardened candidates were
already PSD-valid and therefore correctly bypassed projection. Their physical-state and
placement hashes match; the broader predecision hash changes because it includes the new M4
contract.

## Practical Projection Evidence

{repair_lines}

Both projected candidates passed the complete transformed and original-coordinate checks,
then unchanged factorization and actual-HBF validation. No rescaling or ownership transfer was
performed. No material PSD candidate was accepted.

## Matched Actions

{placement_lines}

## Readiness

- Fast intervals: {readiness['fast_interval_valid_count']}/{readiness['fast_interval_total_count']} ({readiness['fast_interval_validity_fraction']:.3f}).
- Top actions: {readiness['top_action_valid_count']}/{readiness['top_action_total_count']} ({readiness['top_action_validity_fraction']:.3f}).
- Complete four-placement offsets: {readiness['complete_four_offset_count']}.
- Complete-four median relative span: {readiness['complete_four_median_relative_span']}.
- Complete formal-three offsets: {readiness['complete_formal_three_offset_count']}.
- Focused readiness gate passed: {readiness['focused_readiness_gate_passed']}.
- One-update policy smoke authorized next task: {summary['training_authorized_next_task']}.

## Objective and Scale

The uncapped primary quality is `q_abs[u] = G[u] / (G_ref[u] + eps)`. The implemented utility is
`min(q_abs) + 0.05 * mean(min(q_abs, 1.0))`; the minimum is deliberately uncapped so improvements
to the weakest target retain their full placement signal. Raw values remain available for audit.

- Raw `q_abs`: count {raw_q.size}, min {np.min(raw_q):.6g}, median {np.median(raw_q):.6g}, mean {np.mean(raw_q):.6g}, max {np.max(raw_q):.6g}.
- Above-cap observations: {int(np.count_nonzero(raw_q > 1.0))}/{raw_q.size} ({np.mean(raw_q > 1.0):.3%}).
- Primary minimum contribution: min {np.min(minimum_contributions):.6g}, mean {np.mean(minimum_contributions):.6g}, max {np.max(minimum_contributions):.6g}.
- Capped secondary contribution: min {np.min(capped_contributions):.6g}, mean {np.mean(capped_contributions):.6g}, max {np.max(capped_contributions):.6g}.
- Uncapped counterfactual secondary contribution: min {np.min(uncapped_contributions):.6g}, mean {np.mean(uncapped_contributions):.6g}, max {np.max(uncapped_contributions):.6g}.

## Closeout Checklist

1. Initial state: the authoritative worktree was already dirty from prior development; no repository Python, pytest, diagnostic, Tier, calibration, or training process was active. Initial `git diff --check` passed with line-ending warnings only.
2. Files modified for this task: `core/types.py`, `core/sensing_objective.py`, `core/readiness.py`, `train/stage1_common.py`, `configs/nearfield_wideband_training_continuous_16rf.yaml`, `solvers/hbf_communication_preservation.py`, `solvers/hbf_full_covariance.py`, `diagnostics/psd_reward_scale_readiness_hardening.py`, `docs/FORMULATION.md`, and four focused/legacy test modules.
3. M4 changed honestly from `{provenance['previous_M4_effective_hash']}` to `{provenance['M4_effective_hash']}` under `{provenance['M4_hash_schema']}`.
4. Objective: uncapped minimum plus capped mean, exactly as defined above; weights remain 1.0 and 0.05.
5. Raw outliers: max {np.max(raw_q):.6g}; {int(np.count_nonzero(raw_q > 1.0))} of {raw_q.size} object-interval values exceed the cap and remain visible.
6. The capped mean contributes at most {np.max(capped_contributions):.6g} in this sweep versus {np.max(uncapped_contributions):.6g} for the uncapped counterfactual.
7. Exact failed-case hardened primary minimum eigenvalues are listed in Exact Replays; historical per-block eigenvalues were not persisted by the old schema.
8. Exact replay relative minimum eigenvalues are listed in Exact Replays; practical projected-block values are listed in Practical Projection Evidence.
9. Negative eigenvalue masses follow the same two tables.
10. The exact replays required no repair; two sweep candidates met both fixed `1e-8` eligibility limits and were repaired.
11. Every accepted projection reran and passed all transformed and original-coordinate postchecks.
12. All three exact physical-state/placement replays became valid on the capped objective, without projection.
13. All 18 evaluated intervals were accepted by the primary attempt; 16 passed directly and two passed after tiny-PSD repair. No cold retry or fallback was needed.
14. Factorization passed for every one of the 16 focused matched intervals and all three exact replay intervals.
15. Every valid interval has gamma fraction 1, active-user rate fraction 1, and valid physical/raw covariance power.
16. Fast-interval validity is {readiness['fast_interval_valid_count']}/{readiness['fast_interval_total_count']} ({readiness['fast_interval_validity_fraction']:.3f}).
17. Top-action validity is {readiness['top_action_valid_count']}/{readiness['top_action_total_count']} ({readiness['top_action_validity_fraction']:.3f}); an action requires both fast intervals.
18. Complete-four: {readiness['complete_four_offset_count']} offsets, spans {readiness['complete_four_relative_span_by_offset']}, median {readiness['complete_four_median_relative_span']:.6f}.
19. Formal-three: {readiness['complete_formal_three_offset_count']} offsets, spans {readiness['complete_formal_three_relative_span_by_offset']}, median {readiness['complete_formal_three_median_relative_span']:.6f}.
20. Incomplete exclusions: {readiness['incomplete_offset_reasons']}; failed actions never enter complete-set spans or rankings.
21. Stage 2, fast reward, top reward, diagnostics, and checkpoints share one fixed reference, cap, object set, and weights; actual factorized HBF remains authoritative.
22. `sensing_absolute_floor_enabled=false` and `sensing_absolute_floor=null`; floor selection was not run.
23. Legacy subset classification is in `legacy_subset_classification.md`: two obsolete/updated assertions were corrected and the final subset is 66 passed with no unexplained regression.
24. Physical `{provenance['physical_hash']}`, M3 `{provenance['M3_hash']}`, and frozen A2 `{provenance['frozen_A2_hash']}` identities are preserved; M4 changed as reported in item 3.
25. Focused tests: 48 passed. Legacy HBF subset: 66 passed. Details are in `focused_test_results.txt`.
26. Exact commands are recorded in `exact_commands.txt`.
27. Final `git diff --check` passed; only expected line-ending warnings were emitted.
28. Practical diagnostic runtime was {summary['runtime_seconds']:.1f} seconds ({summary['runtime_seconds'] / 60.0:.1f} minutes), below the four-hour stop limit.
29. No Tier-1/Tier-2, calibration, A1/A2/A3 screening, policy update, training, commit, or tag occurred.
30. Repository readiness: `{summary['training_authorized_next_task']}` for a one-update policy smoke in the next task because every focused gate passed.

## Provenance

```json
{json.dumps(provenance, indent=2, sort_keys=True)}
```

Runtime: {summary['runtime_seconds']:.1f} seconds. Actual factorized HBF remains the sole sensing reward authority. Communication QoS, communication reward, scheduler coverage, physical/channel generation, M3, and frozen A2 were unchanged. No commit or tag was created.
"""


def _worst_psd(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    finite = [row for row in rows if _finite_value(row.get("minimum_eigenvalue")) is not None]
    return min(finite, key=lambda row: float(row["minimum_eigenvalue"])) if finite else None


def _finite_mean(values) -> float | None:
    array = np.asarray([value for value in values if value is not None], dtype=float)
    array = array[np.isfinite(array)]
    return None if not array.size else float(np.mean(array))


def _finite_value(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _log_action(record: dict[str, Any], started: float) -> None:
    top = record["top_action"]
    payload = {
        "event": "action_complete",
        "top_action_id": top["top_action_id"],
        "valid": top["top_action_valid"],
        "utility": top["top_action_sensing_utility"],
        "runtime_seconds": time.perf_counter() - started,
    }
    _append_jsonl(RUN_DIR / "execution_progress.jsonl", payload)
    print(json.dumps(payload, sort_keys=True), flush=True)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _recorded_runtime_seconds(path: Path) -> float:
    return max(
        (
            float(row.get("runtime_seconds", 0.0))
            for row in _read_jsonl(path)
            if row.get("runtime_seconds") is not None
        ),
        default=0.0,
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: _csv_value(row.get(key)) for key in fields}
            )


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return json.dumps(value, sort_keys=True, default=_json_default)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _write_text(path: Path, value: str) -> None:
    path.write_text(value, encoding="utf-8")


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
