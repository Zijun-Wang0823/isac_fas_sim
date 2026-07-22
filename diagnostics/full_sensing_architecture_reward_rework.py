from __future__ import annotations

import copy
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.types import ContinuousPlacementTopAction, SystemConfig
from diagnostics.broader_no_update_placement_audit import (
    CONFIG_PATH,
    M3_MODE,
    M4_MODE,
    matched_predecision_hash,
    placement_catalog,
)
from solvers.hbf_analog_refinement import (
    FROZEN_A2_ANALOG_ALGORITHM_HASH,
)
from solvers.hbf_communication_preservation import (
    hbf_mode_config,
    resolve_hbf_algorithm_config,
    resolve_hbf_algorithm_provenance,
)
from train.continuous_stage1_common import (
    load_continuous_stage1_config,
    make_scenario9_offset_env,
)
from train.stage1_common import config_hash
from train.train_continuous_layer1 import canonical_reward_breakdown


RUN_DIR = (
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


def main() -> None:
    if (RUN_DIR / "full_sensing_architecture_summary.json").exists():
        raise FileExistsError(f"refusing to overwrite completed run {RUN_DIR}")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    _append_jsonl(
        RUN_DIR / "execution_progress.jsonl",
        {
            "event": "runner_start_or_restart",
            "created_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    started = time.perf_counter()
    base_config = load_continuous_stage1_config(CONFIG_PATH, seed=20202)
    disabled_config = replace(
        base_config,
        sensing_absolute_floor_enabled=False,
        sensing_absolute_floor=None,
    )
    _assert_preserved_identities(disabled_config)
    catalog, placement_definitions = placement_catalog(disabled_config)
    env = make_scenario9_offset_env(
        disabled_config,
        0,
        hbf_mode=M4_MODE,
        trajectory_warmup_duration=2,
        initial_placement_mode="full_aperture_uniform",
        stale_warmup_steps=0,
    )
    stay = ContinuousPlacementTopAction(
        stay=True,
        target_positions_normalized=np.zeros(
            (
                disabled_config.num_fa,
                disabled_config.num_active_ports_per_fa,
            ),
            dtype=float,
        ),
        duration=2,
    )
    snapshots = {0: env.get_full_snapshot()}
    for warmup_step in range(2):
        env.step_top(stay)
        _append_jsonl(
            RUN_DIR / "execution_progress.jsonl",
            {
                "event": "offset_warmup",
                "completed_warmup_steps": warmup_step + 1,
                "runtime_seconds": time.perf_counter() - started,
            },
        )
    snapshots[2] = env.get_full_snapshot()
    shared_reference_cache = copy.deepcopy(
        env.fixed_sensing_reference_cache
    )

    all_records: list[dict[str, Any]] = []
    disabled_records = _evaluate_phase(
        env,
        disabled_config,
        snapshots,
        catalog,
        stay,
        phase="disabled",
        floor=None,
        shared_reference_cache=shared_reference_cache,
        started=started,
        stop_after_first_invalid=False,
    )
    all_records.extend(disabled_records)
    valid_disabled_qmin = [
        float(row["q_abs_hbf_min"])
        for record in disabled_records
        for row in record["fast_intervals"]
        if row["fast_interval_valid"] and row["q_abs_hbf_min"] is not None
    ]
    if not valid_disabled_qmin:
        raise RuntimeError("floor-disabled sweep produced no valid q_abs minima")
    percentile_values = np.percentile(valid_disabled_qmin, [25.0, 50.0, 75.0])
    floor_candidates = {
        "loose": float(percentile_values[0]),
        "medium": float(percentile_values[1]),
        "strict": float(percentile_values[2]),
    }

    candidate_records: dict[str, list[dict[str, Any]]] = {}
    for label, floor in floor_candidates.items():
        phase_config = replace(
            base_config,
            sensing_absolute_floor_enabled=True,
            sensing_absolute_floor=floor,
        )
        records = _evaluate_phase(
            env,
            phase_config,
            snapshots,
            catalog,
            stay,
            phase=label,
            floor=floor,
            shared_reference_cache=shared_reference_cache,
            started=started,
            stop_after_first_invalid=True,
        )
        candidate_records[label] = records
        all_records.extend(records)

    selection_rows = [
        _floor_selection_row(label, floor_candidates[label], records)
        for label, records in candidate_records.items()
    ]
    qualifying = [row for row in selection_rows if row["qualifies"]]
    selected = max(qualifying, key=lambda row: row["floor"]) if qualifying else None
    if selected is None:
        selected_label = "disabled"
        selected_floor = None
        selected_config = disabled_config
        sensitivity_records = disabled_records
    else:
        selected_label = str(selected["phase"])
        selected_floor = float(selected["floor"])
        selected_config = replace(
            base_config,
            sensing_absolute_floor_enabled=True,
            sensing_absolute_floor=selected_floor,
        )
        sensitivity_records = candidate_records[selected_label]

    replay = _evaluate_replay(
        env,
        selected_config,
        snapshots[0],
        catalog["alternating_left_right"],
        stay,
        shared_reference_cache,
        started,
    )
    summary = _finalize(
        base_config=base_config,
        selected_config=selected_config,
        selected_label=selected_label,
        selected_floor=selected_floor,
        floor_candidates=floor_candidates,
        selection_rows=selection_rows,
        all_records=all_records,
        sensitivity_records=sensitivity_records,
        replay=replay,
        placement_definitions=placement_definitions,
        runtime_seconds=time.perf_counter() - started,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))


def _evaluate_phase(
    env,
    config: SystemConfig,
    snapshots: dict[int, dict[str, Any]],
    catalog: dict[str, np.ndarray],
    stay: ContinuousPlacementTopAction,
    *,
    phase: str,
    floor: float | None,
    shared_reference_cache: dict[str, Any],
    started: float,
    stop_after_first_invalid: bool,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for offset in OFFSETS:
        matched_hash = matched_predecision_hash(snapshots[offset])
        for placement in PLACEMENTS:
            env.restore_full_snapshot(snapshots[offset])
            _activate_config(env, config)
            env.fixed_sensing_reference_cache.update(
                copy.deepcopy(shared_reference_cache)
            )
            env.current_positions_meters = catalog[placement].copy()
            env.continuous_initialization_metadata = {
                "mode": "full_sensing_architecture_matched_sweep",
                "source_placement_mode": placement,
                "trajectory_offset_warmup_steps": offset,
                "warmup_duration_fast_intervals": 2,
                "scenario_seed": 20202,
            }
            action_started = time.perf_counter()
            result = env.step_top(stay)
            shared_reference_cache.update(
                copy.deepcopy(env.fixed_sensing_reference_cache)
            )
            record = _action_record(
                env,
                result,
                phase=phase,
                floor=floor,
                offset=offset,
                placement=placement,
                matched_hash=matched_hash,
                runtime_seconds=time.perf_counter() - action_started,
            )
            records.append(record)
            _append_jsonl(
                RUN_DIR / "action_records.jsonl",
                record,
            )
            _append_jsonl(
                RUN_DIR / "execution_progress.jsonl",
                {
                    "event": "floor_sweep_action",
                    "phase": phase,
                    "floor": floor,
                    "offset": offset,
                    "placement": placement,
                    "top_action_valid": record["top_action"]["top_action_valid"],
                    "runtime_seconds": time.perf_counter() - started,
                },
            )
            print(
                json.dumps(
                    {
                        "phase": phase,
                        "floor": floor,
                        "offset": offset,
                        "placement": placement,
                        "valid": record["top_action"]["top_action_valid"],
                        "utility": record["top_action"][
                            "top_action_sensing_utility"
                        ],
                        "runtime_seconds": time.perf_counter() - started,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            if stop_after_first_invalid and not record["top_action"][
                "top_action_valid"
            ]:
                _append_jsonl(
                    RUN_DIR / "execution_progress.jsonl",
                    {
                        "event": "floor_candidate_disqualified_early",
                        "phase": phase,
                        "floor": floor,
                        "offset": offset,
                        "placement": placement,
                        "reason": "all_formal_placements_valid_is_impossible",
                    },
                )
                _assert_fixed_reference_independence(records, phase)
                return records
    _assert_fixed_reference_independence(records, phase)
    return records


def _action_record(
    env,
    result,
    *,
    phase: str,
    floor: float | None,
    offset: int,
    placement: str,
    matched_hash: str,
    runtime_seconds: float,
) -> dict[str, Any]:
    fast_rows: list[dict[str, Any]] = []
    for interval_index, interval in enumerate(env.last_fast_records):
        realized = interval.get("realized_gap")
        hbf_result = None if realized is None else realized.hbf_result
        audit = {} if hbf_result is None else dict(hbf_result.audit or {})
        transformed_passed = audit.get(
            "whitened_stage2_candidate_passed_all_postchecks"
        )
        raw_passed = audit.get("raw_stage2_candidate_passed_all_postchecks")
        valid_checks = {
            "solver_status": bool(hbf_result is not None and hbf_result.status == "ok"),
            "actual_hbf_reward_authority_confirmed": bool(
                audit.get("actual_hbf_reward_authority_confirmed") is True
            ),
            "transformed_candidate_postchecks": bool(transformed_passed is True),
            "raw_candidate_postchecks": bool(raw_passed is True),
            "gamma_fraction": bool(audit.get("factorized_hbf_gamma_fraction") == 1.0),
            "active_user_rate_fraction": bool(
                audit.get("active_user_rate_target_fraction") == 1.0
            ),
            "raw_power": bool(audit.get("raw_covariance_power_valid") is True),
            "physical_power": bool(
                audit.get("physical_power_budget_valid") is True
            ),
            "factorization": bool(audit.get("factorization_valid") is True),
            "hbf_power_decomposition": bool(
                audit.get("hbf_power_decomposition_reconciled") is True
            ),
            "hbf_illumination_decomposition": bool(
                audit.get("hbf_illumination_decomposition_reconciled") is True
            ),
        }
        failures = [name for name, passed in valid_checks.items() if not passed]
        fast_rows.append(
            {
                "phase": phase,
                "sensing_absolute_floor": floor,
                "offset": offset,
                "placement_name": placement,
                "top_action_id": f"{phase}__offset_{offset:03d}__{placement}",
                "fast_interval_index": interval_index,
                "matched_predecision_state_hash": matched_hash,
                "physical_state_hash": interval.get("physical_state_hash"),
                "placement_hash": interval.get("placement_hash"),
                "sensing_fixed_reference_hash": audit.get(
                    "sensing_fixed_reference_hash"
                ),
                "sensing_fixed_reference_by_object": audit.get(
                    "sensing_fixed_reference_by_object"
                ),
                "sensing_current_placement_reference_by_object": audit.get(
                    "sensing_current_placement_reference_by_object"
                ),
                "q_abs_hbf_by_object": audit.get("q_abs_hbf_by_object"),
                "q_abs_hbf_min": audit.get("q_abs_hbf_min"),
                "q_abs_hbf_mean": audit.get("q_abs_hbf_mean"),
                "q_rel_hbf_by_object": audit.get("q_rel_hbf_by_object"),
                "q_rel_hbf_mean": _finite_mean(audit.get("q_rel_hbf_by_object")),
                "relative_fairness_ratio_hbf": audit.get(
                    "relative_fairness_ratio_hbf"
                ),
                "relative_fairness_satisfied_hbf_by_object": audit.get(
                    "relative_fairness_satisfied_hbf_by_object"
                ),
                "absolute_floor_slack_hbf_by_object": audit.get(
                    "absolute_floor_slack_hbf_by_object"
                ),
                "absolute_floor_total_slack_hbf": audit.get(
                    "absolute_floor_total_slack_hbf"
                ),
                "absolute_floor_satisfied_hbf_by_object": audit.get(
                    "absolute_floor_satisfied_hbf_by_object"
                ),
                "sensing_utility_hbf": audit.get("sensing_utility_hbf"),
                "historical_relative_utility": _relative_utility(audit),
                "solver_status": None if hbf_result is None else hbf_result.status,
                "full_covariance_final_status": audit.get(
                    "full_covariance_final_status"
                ),
                "stage2a_status": audit.get("stage2a_status"),
                "stage2a_runtime": audit.get("stage2a_runtime"),
                "stage2b_status": audit.get("stage2b_status"),
                "stage2b_runtime": audit.get("stage2b_runtime"),
                "factorized_hbf_gamma_fraction": audit.get(
                    "factorized_hbf_gamma_fraction"
                ),
                "active_user_rate_target_fraction": audit.get(
                    "active_user_rate_target_fraction"
                ),
                "raw_covariance_power_valid": audit.get(
                    "raw_covariance_power_valid"
                ),
                "physical_power_budget_valid": audit.get(
                    "physical_power_budget_valid"
                ),
                "factorization_valid": audit.get("factorization_valid"),
                "actual_hbf_metric_available": audit.get(
                    "actual_hbf_metric_available"
                ),
                "actual_hbf_reward_authority_confirmed": audit.get(
                    "actual_hbf_reward_authority_confirmed"
                ),
                "fallback_used": audit.get("fallback_used"),
                "stage2_candidate_attempts": audit.get(
                    "stage2_candidate_attempts", []
                ),
                "power_decomposition_by_rb": audit.get(
                    "power_decomposition_by_rb"
                ),
                "power_decomposition_totals": audit.get(
                    "power_decomposition_totals"
                ),
                "illumination_decomposition_by_object": audit.get(
                    "illumination_decomposition_by_object"
                ),
                "fast_sensing_score": float(interval["fast_metric"].sensing_score),
                "fast_sensing_score_valid": bool(
                    interval["fast_metric"].sensing_score_valid
                ),
                "fast_interval_valid": not failures,
                "fast_interval_failures": failures,
            }
        )
    valid_rows = [row for row in fast_rows if row["fast_interval_valid"]]
    top_valid = bool(
        len(valid_rows) == len(fast_rows)
        and result.top_action_valid
        and result.top_action_sensing_utility is not None
    )
    reward = canonical_reward_breakdown(env, result)
    top = {
        "phase": phase,
        "sensing_absolute_floor": floor,
        "offset": offset,
        "placement_name": placement,
        "top_action_id": f"{phase}__offset_{offset:03d}__{placement}",
        "matched_predecision_state_hash": matched_hash,
        "duration": int(result.duration),
        "runtime_seconds": runtime_seconds,
        "valid_fast_interval_count": len(valid_rows),
        "fast_interval_count": len(fast_rows),
        "all_fast_intervals_valid": len(valid_rows) == len(fast_rows),
        "top_action_valid": top_valid,
        "mean_valid_fast_interval_sensing_utility": (
            result.mean_valid_fast_interval_sensing_utility
        ),
        "top_action_sensing_utility": (
            result.top_action_sensing_utility if top_valid else None
        ),
        "mean_q_abs_hbf_min": _finite_mean(
            [row["q_abs_hbf_min"] for row in valid_rows]
        ),
        "mean_q_abs_hbf_mean": _finite_mean(
            [row["q_abs_hbf_mean"] for row in valid_rows]
        ),
        "mean_q_rel_hbf": _finite_mean(
            [row["q_rel_hbf_mean"] for row in valid_rows]
        ),
        "mean_historical_relative_utility": _finite_mean(
            [row["historical_relative_utility"] for row in valid_rows]
        ),
        "top_reward": float(result.reward),
        "reward_breakdown": reward,
        "failure_count": sum(len(row["fast_interval_failures"]) for row in fast_rows),
    }
    return {"top_action": top, "fast_intervals": fast_rows}


def _evaluate_replay(
    env,
    config: SystemConfig,
    snapshot: dict[str, Any],
    positions: np.ndarray,
    stay: ContinuousPlacementTopAction,
    shared_reference_cache: dict[str, Any],
    started: float,
) -> dict[str, Any]:
    env.restore_full_snapshot(snapshot)
    _activate_config(env, config)
    env.fixed_sensing_reference_cache.update(copy.deepcopy(shared_reference_cache))
    env.current_positions_meters = positions.copy()
    result = env.step_top(stay)
    record = _action_record(
        env,
        result,
        phase="remaining_failure_replay",
        floor=config.sensing_absolute_floor,
        offset=0,
        placement="alternating_left_right",
        matched_hash=matched_predecision_hash(snapshot),
        runtime_seconds=time.perf_counter() - started,
    )
    first = record["fast_intervals"][0]
    return {
        "previous_failure_case": "offset_000__alternating_left_right__fast_interval_0",
        "replay_action": record["top_action"],
        "replayed_interval": first,
        "replay_passed": bool(first["fast_interval_valid"]),
        "retry_or_fallback_used": bool(
            len(first.get("stage2_candidate_attempts", [])) > 1
        ),
    }


def _floor_selection_row(
    label: str,
    floor: float,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    tops = [record["top_action"] for record in records]
    fast = [row for record in records for row in record["fast_intervals"]]
    validity_fraction = float(np.mean([row["fast_interval_valid"] for row in fast]))
    all_formal_valid = bool(all(row["top_action_valid"] for row in tops))
    required_checks = bool(
        all(
            row["factorized_hbf_gamma_fraction"] == 1.0
            and row["active_user_rate_target_fraction"] == 1.0
            and row["raw_covariance_power_valid"] is True
            and row["physical_power_budget_valid"] is True
            and row["factorization_valid"] is True
            and row["actual_hbf_reward_authority_confirmed"] is True
            for row in fast
        )
    )
    no_unchecked_fallback = bool(
        all(
            not row["fallback_used"] or row["fast_interval_valid"]
            for row in fast
        )
    )
    qualifies = bool(
        all_formal_valid
        and validity_fraction >= 0.90
        and required_checks
        and no_unchecked_fallback
    )
    return {
        "phase": label,
        "floor": floor,
        "all_formal_placements_valid": all_formal_valid,
        "all_action_validity_fraction": validity_fraction,
        "all_required_physical_checks": required_checks,
        "no_unchecked_fallback": no_unchecked_fallback,
        "qualifies": qualifies,
        "evaluated_top_action_count": len(tops),
        "required_top_action_count": len(OFFSETS) * len(PLACEMENTS),
        "candidate_short_circuited_after_disqualifying_failure": bool(
            len(tops) < len(OFFSETS) * len(PLACEMENTS)
        ),
        "minimum_q_abs_hbf": _finite_min(
            [row["q_abs_hbf_min"] for row in fast]
        ),
        "maximum_floor_slack": _finite_max(
            [row["absolute_floor_total_slack_hbf"] for row in fast]
        ),
    }


def _finalize(
    *,
    base_config: SystemConfig,
    selected_config: SystemConfig,
    selected_label: str,
    selected_floor: float | None,
    floor_candidates: dict[str, float],
    selection_rows: list[dict[str, Any]],
    all_records: list[dict[str, Any]],
    sensitivity_records: list[dict[str, Any]],
    replay: dict[str, Any],
    placement_definitions: dict[str, Any],
    runtime_seconds: float,
) -> dict[str, Any]:
    fast_rows = [
        row for record in sensitivity_records for row in record["fast_intervals"]
    ]
    top_rows = [record["top_action"] for record in sensitivity_records]
    all_fast_valid = bool(all(row["fast_interval_valid"] for row in fast_rows))
    validity_fraction = float(np.mean([row["fast_interval_valid"] for row in fast_rows]))
    spans = []
    old_spans = []
    for offset in OFFSETS:
        values = np.asarray(
            [
                row["top_action_sensing_utility"]
                for row in top_rows
                if row["offset"] == offset
                and row["top_action_sensing_utility"] is not None
            ],
            dtype=float,
        )
        old_values = np.asarray(
            [
                row["mean_historical_relative_utility"]
                for row in top_rows
                if row["offset"] == offset
                and row["mean_historical_relative_utility"] is not None
            ],
            dtype=float,
        )
        spans.append(_relative_span(values))
        old_spans.append(_relative_span(old_values))
    median_span = float(np.median(spans))
    median_old_span = float(np.median(old_spans))
    placement_signal_passed = bool(median_span >= 0.03)
    fixed_reference_rows = _fixed_reference_rows(fast_rows)
    attempts = _solver_attempt_rows(fast_rows)
    power_rows, illumination_rows = _decomposition_rows(fast_rows)
    provenance = _hash_provenance(selected_config)
    summary = {
        "schema_version": "full_sensing_architecture_reward_rework_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scenario": {
            "users": base_config.num_users,
            "targets": base_config.num_objects,
            "resource_blocks": base_config.num_rb,
            "active_ports": base_config.num_active_ports,
            "rf_chains": base_config.num_rf_chains,
            "seed": 20202,
            "offsets": list(OFFSETS),
            "placements": list(PLACEMENTS),
            "duration": 2,
            "policy_updates": 0,
        },
        "objective_mode": base_config.sensing_objective_mode,
        "floor_candidates": floor_candidates,
        "floor_selection": selection_rows,
        "selected_floor_phase": selected_label,
        "selected_floor": selected_floor,
        "floor_enabled": selected_floor is not None,
        "all_formal_placements_valid": bool(
            all(row["top_action_valid"] for row in top_rows)
        ),
        "all_fast_intervals_valid": all_fast_valid,
        "all_action_validity_fraction": validity_fraction,
        "median_within_offset_absolute_utility_placement_span": median_span,
        "median_within_offset_historical_relative_utility_span": median_old_span,
        "placement_signal_gate_threshold": 0.03,
        "placement_signal_gate_passed": placement_signal_passed,
        "remaining_failure_replay_passed": replay["replay_passed"],
        "training_authorized_next_task": bool(
            all_fast_valid
            and validity_fraction >= 0.90
            and placement_signal_passed
            and replay["replay_passed"]
            and selected_floor is not None
        ),
        "training_performed": False,
        "runtime_seconds": runtime_seconds,
        "hash_provenance": provenance,
    }
    _write_json(RUN_DIR / "full_sensing_architecture_summary.json", summary)
    _write_json(RUN_DIR / "fixed_reference_by_state.json", fixed_reference_rows)
    _write_csv(RUN_DIR / "floor_selection_results.csv", selection_rows)
    _write_csv(RUN_DIR / "sensitivity_per_fast_interval.csv", fast_rows)
    _write_csv(RUN_DIR / "sensitivity_per_top_action.csv", top_rows)
    _write_csv(RUN_DIR / "solver_attempts.csv", attempts)
    _write_json(RUN_DIR / "remaining_failure_replay.json", replay)
    _write_csv(RUN_DIR / "power_decomposition_by_case.csv", power_rows)
    _write_csv(
        RUN_DIR / "illumination_decomposition_by_object.csv",
        illumination_rows,
    )
    _write_json(RUN_DIR / "hash_provenance.json", provenance)
    _write_json(RUN_DIR / "placement_definitions.json", placement_definitions)
    _write_text(
        RUN_DIR / "exact_commands.txt",
        "\n".join(
            [
                ".\\.venv\\Scripts\\python.exe -m pytest -q tests\\test_full_sensing_architecture.py tests\\test_sensing_objective.py tests\\test_gram_whitened_stage2.py",
                ".\\.venv\\Scripts\\python.exe diagnostics\\full_sensing_architecture_reward_rework.py",
                "git diff --check",
            ]
        )
        + "\n",
    )
    _write_text(
        RUN_DIR / "FULL_SENSING_ARCHITECTURE_REPORT.md",
        _report(summary, top_rows, replay),
    )
    return summary


def _activate_config(env, config: SystemConfig) -> None:
    env.config = config
    if hasattr(env.scheduler, "config"):
        env.scheduler.config = config
    resolved, metadata = resolve_hbf_algorithm_config(
        env.hbf_preservation_config,
        use_hbf=env.use_hbf,
        layer2_gap_input_mode=config.layer2_gap_input_mode,
        system_config=config,
        realized_gap_schema_version=env.realized_gap_schema_version,
    )
    env.hbf_preservation_config = resolved
    env.hbf_algorithm_metadata = dict(metadata)
    env.hbf_algorithm_hash = str(metadata["effective_hbf_algorithm_hash"])
    env.hbf_algorithm_hash_schema = str(metadata["hbf_algorithm_hash_schema"])
    if hasattr(env.scheduler, "set_active_hbf_runtime"):
        env.scheduler.set_active_hbf_runtime(
            env.hbf_algorithm_hash, env.realized_gap_schema_version
        )


def _assert_fixed_reference_independence(
    records: list[dict[str, Any]], phase: str
) -> None:
    for offset in OFFSETS:
        offset_records = [
            record
            for record in records
            if record["top_action"]["offset"] == offset
        ]
        if not offset_records:
            continue
        first_interval_hashes = {
            record["fast_intervals"][0]["sensing_fixed_reference_hash"]
            for record in offset_records
        }
        first_interval_references = {
            json.dumps(
                record["fast_intervals"][0][
                    "sensing_fixed_reference_by_object"
                ],
                sort_keys=True,
            )
            for record in offset_records
        }
        if len(first_interval_hashes) != 1 or len(first_interval_references) != 1:
            raise RuntimeError(
                f"fixed reference depends on placement in phase={phase}, offset={offset}"
            )


def _assert_preserved_identities(config: SystemConfig) -> None:
    observed = {
        "physical": config_hash(config),
        "M3": hbf_mode_config(M3_MODE).normalized_hash,
        "frozen_A2": FROZEN_A2_ANALOG_ALGORITHM_HASH,
    }
    expected = {
        "physical": EXPECTED_PHYSICAL_HASH,
        "M3": EXPECTED_M3_HASH,
        "frozen_A2": EXPECTED_A2_HASH,
    }
    if observed != expected:
        raise RuntimeError(f"preserved identities changed: {observed}")


def _hash_provenance(config: SystemConfig) -> dict[str, Any]:
    provenance = resolve_hbf_algorithm_provenance(
        hbf_mode_config(M4_MODE),
        system_config=config,
        realized_gap_schema_version="v2",
    )
    return {
        "physical_hash": config_hash(config),
        "M3_hash": hbf_mode_config(M3_MODE).normalized_hash,
        "frozen_A2_hash": FROZEN_A2_ANALOG_ALGORITHM_HASH,
        "M4_effective_hash": provenance["effective_hbf_algorithm_hash"],
        "M4_hash_schema": provenance["hbf_algorithm_hash_schema"],
        "realized_gap_schema_version": "v2",
        "preserved_physical_identity": config_hash(config) == EXPECTED_PHYSICAL_HASH,
        "preserved_M3_identity": (
            hbf_mode_config(M3_MODE).normalized_hash == EXPECTED_M3_HASH
        ),
        "preserved_frozen_A2_identity": (
            FROZEN_A2_ANALOG_ALGORITHM_HASH == EXPECTED_A2_HASH
        ),
    }


def _fixed_reference_rows(fast_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for row in fast_rows:
        key = str(row["physical_state_hash"])
        unique.setdefault(
            key,
            {
                "physical_state_hash": key,
                "matched_predecision_state_hash": row[
                    "matched_predecision_state_hash"
                ],
                "fast_interval_index": row["fast_interval_index"],
                "sensing_fixed_reference_hash": row[
                    "sensing_fixed_reference_hash"
                ],
                "sensing_fixed_reference_by_object": row[
                    "sensing_fixed_reference_by_object"
                ],
            },
        )
    return list(unique.values())


def _solver_attempt_rows(fast_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for fast in fast_rows:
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


def _decomposition_rows(
    fast_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    power_rows = []
    illumination_rows = []
    for fast in fast_rows:
        power = fast.get("power_decomposition_by_rb") or {}
        for rb in range(len(power.get("raw_communication_w", []))):
            power_rows.append(
                {
                    "top_action_id": fast["top_action_id"],
                    "fast_interval_index": fast["fast_interval_index"],
                    "rb": rb,
                    **{key: values[rb] for key, values in power.items()},
                }
            )
        illumination = fast.get("illumination_decomposition_by_object") or {}
        for object_index in range(len(illumination.get("raw_total", []))):
            raw_total = float(illumination["raw_total"][object_index])
            hbf_total = float(illumination["hbf_total"][object_index])
            raw_comm = float(illumination["raw_communication"][object_index])
            hbf_comm = float(illumination["hbf_communication"][object_index])
            illumination_rows.append(
                {
                    "top_action_id": fast["top_action_id"],
                    "fast_interval_index": fast["fast_interval_index"],
                    "object_index": object_index,
                    **{
                        key: values[object_index]
                        for key, values in illumination.items()
                    },
                    "raw_communication_fraction": raw_comm / max(raw_total, 1.0e-12),
                    "raw_dedicated_fraction": 1.0 - raw_comm / max(raw_total, 1.0e-12),
                    "hbf_communication_fraction": hbf_comm / max(hbf_total, 1.0e-12),
                    "hbf_dedicated_fraction": 1.0 - hbf_comm / max(hbf_total, 1.0e-12),
                }
            )
    return power_rows, illumination_rows


def _relative_utility(audit: dict[str, Any]) -> float | None:
    values = audit.get("q_rel_hbf_by_object")
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    if not array.size or not np.all(np.isfinite(array)):
        return None
    return float(np.min(array) + 0.05 * np.mean(array))


def _relative_span(values: np.ndarray) -> float:
    if values.size < 2 or not np.all(np.isfinite(values)):
        return 0.0
    return float((np.max(values) - np.min(values)) / max(abs(np.median(values)), 1.0e-12))


def _finite_mean(values: Any) -> float | None:
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    return None if not array.size else float(np.mean(array))


def _finite_min(values: Any) -> float | None:
    array = np.asarray([value for value in values if value is not None], dtype=float)
    array = array[np.isfinite(array)]
    return None if not array.size else float(np.min(array))


def _finite_max(values: Any) -> float | None:
    array = np.asarray([value for value in values if value is not None], dtype=float)
    array = array[np.isfinite(array)]
    return None if not array.size else float(np.max(array))


def _report(
    summary: dict[str, Any],
    top_rows: list[dict[str, Any]],
    replay: dict[str, Any],
) -> str:
    placement_lines = "\n".join(
        f"- offset {row['offset']}, {row['placement_name']}: "
        f"valid={row['top_action_valid']}, utility={row['top_action_sensing_utility']}, "
        f"reward={row['top_reward']}"
        for row in top_rows
    )
    return f"""# Full Sensing Architecture and Reward Rework

## Execution

- Authoritative dirty worktree preserved; no reset, clean, commit, or tag was used.
- Practical setting: 6 users, 4 targets, 16 RBs, 512 active ports, and 16 RF chains.
- Policy updates and training: 0.
- Runtime: {summary['runtime_seconds']:.1f} seconds.

## Architecture

The canonical mode is `fixed_reference_fair_absolute_illumination`. It uses a
full-aperture-uniform, frozen-A2 reference built once for each matched predecision
state. Absolute quality drives Stage 2B and both rewards. Current-placement
self-normalization remains only in the affine 0.95 relative-fairness constraint
and diagnostics. Historical weighted-sum and self-normalized modes remain
executable.

The floor uses Stage 2A to minimize total nonnegative floor slack, locks that
optimum within the configured tolerance, then Stage 2B maximizes absolute min
plus mean quality. Candidate failures follow primary, cold primary retry, then
fallback, with identical transformed and original postchecks at every attempt.

## Floor Selection

- Candidates: `{json.dumps(summary['floor_candidates'], sort_keys=True)}`
- Selected phase: `{summary['selected_floor_phase']}`
- Selected floor: `{summary['selected_floor']}`
- All formal placements valid: {summary['all_formal_placements_valid']}
- All-action validity: {summary['all_action_validity_fraction']:.3f}

## Placement Signal

- Historical relative-utility median span: {summary['median_within_offset_historical_relative_utility_span']:.6f}
- Absolute-utility median span: {summary['median_within_offset_absolute_utility_placement_span']:.6f}
- Required span: {summary['placement_signal_gate_threshold']:.2%}
- Gate passed: {summary['placement_signal_gate_passed']}

{placement_lines}

## Validity and Replay

- Every final fast interval valid: {summary['all_fast_intervals_valid']}
- Remaining exact replay passed: {replay['replay_passed']}
- Actual HBF metrics are the final reward authority; failed factorization exports
  null HBF sensing values and a failed top action exports null action utility.
- Communication QoS, communication reward, switching, queue, movement, physical
  channel, M3, and frozen A2 semantics were unchanged.

## Provenance

```json
{json.dumps(summary['hash_provenance'], indent=2, sort_keys=True)}
```

Power and illumination ownership are diagnostic only and reconcile in the CSV
artifacts. No Tier run, calibration campaign, policy update, or training was
performed. A one-update training smoke is authorized only when
`training_authorized_next_task` is true in the summary.
"""


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: _csv_value(row.get(key))
                    for key in keys
                }
            )


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return json.dumps(value, sort_keys=True, default=_json_default)
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _write_text(path: Path, value: str) -> None:
    path.write_text(value, encoding="utf-8")


def _append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dict__"):
        return value.__dict__
    return str(value)


if __name__ == "__main__":
    main()
