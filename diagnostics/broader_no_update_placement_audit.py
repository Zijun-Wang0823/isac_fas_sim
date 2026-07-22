from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import time
from typing import Any, Iterable

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr
import yaml

from core.continuous_ports import (
    normalized_to_continuous_positions,
    validate_continuous_positions,
)
from core.types import ContinuousPlacementTopAction, SystemConfig
from diagnostics.audit_m4_final_tier1 import (
    DEFAULT_ANALOG_CONFIG,
    EXPECTED_CONTINUOUS_HASH,
    EXPECTED_FROZEN_A2_HASH,
    EXPECTED_M3_HASH,
)
from solvers.hbf_communication_preservation import (
    hbf_mode_config,
    resolve_hbf_algorithm_provenance,
)
from train.continuous_stage1_common import (
    continuous_initial_placement,
    load_continuous_stage1_config,
    make_scenario9_offset_env,
)
from train.stage1_common import config_hash
from train.train_continuous_layer1 import (
    canonical_reward_breakdown,
    hbf_interval_audit_rows,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_broader_normalized_reward_sensitivity_audit"
)
CONFIG_PATH = ROOT / "configs" / "nearfield_wideband_training_continuous_16rf.yaml"
M4_MODE = "fixed_analog_full_covariance_sensing_first"
M3_MODE = "fixed_direction_rank_one_communication_repair"
OBJECTIVE_MODE = "normalized_object_min_mean_illumination"
EXPECTED_M4_HASH = (
    "24f6da67720a720471378fdf48eab1287a8e24dec7bb5f3eeef4a7b03294eaf2"
)
EXPECTED_HISTORICAL_WEIGHTED_M4_HASH = (
    "6cb1bf1f4518db7ccc833abc9db84d39efe6f3b73af74df0c18ae44fc2abf18b"
)
OFFSETS = (0, 2, 4, 6, 8, 10)
PLACEMENTS = (
    "compact_left",
    "compact_center",
    "full_aperture_uniform",
    "compact_right",
    "two_edge_split",
    "alternating_left_right",
)
FORMAL_PLACEMENTS = (
    "compact_left",
    "compact_center",
    "full_aperture_uniform",
)
AUDIT_ONLY_EXTREME_PLACEMENTS = (
    "compact_right",
    "two_edge_split",
    "alternating_left_right",
)
FINAL_OUTPUTS = (
    "TRAINING_READINESS_REPORT.md",
    "training_readiness_verdict.json",
    "reward_sensitivity_per_fast_interval.csv",
    "reward_sensitivity_per_top_action.csv",
    "reward_sensitivity_by_offset.csv",
    "reward_sensitivity_by_placement.csv",
    "reward_sensitivity_summary.json",
    "executed_offsets.json",
    "audit_only_placements.json",
    "hash_schema_provenance.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Broader matched no-update continuous placement-sensitivity audit"
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--offsets", default=",".join(str(value) for value in OFFSETS))
    parser.add_argument("--duration", type=int, default=2)
    parser.add_argument("--tie-relative-tolerance", type=float, default=1.0e-3)
    parser.add_argument("--max-hours", type=float, default=4.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--focused-test-result", default="not_recorded")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    offsets = parse_offsets(args.offsets)
    if len(offsets) < 6:
        raise ValueError("broader audit requires at least six offsets")
    if args.duration != 2:
        raise ValueError("broader audit duration is frozen at two fast intervals")
    if args.tie_relative_tolerance <= 0.0:
        raise ValueError("tie-relative-tolerance must be positive")
    if args.max_hours <= 0.0:
        raise ValueError("max-hours must be positive")
    if run_dir.exists() and not args.resume:
        raise FileExistsError(f"refusing to overwrite existing audit directory: {run_dir}")
    if not run_dir.exists():
        run_dir.mkdir(parents=True)
    existing_final = [name for name in FINAL_OUTPUTS if (run_dir / name).exists()]
    if existing_final:
        raise FileExistsError(f"audit already has final artifacts: {existing_final}")

    started = time.perf_counter()
    started_utc = utc_now()
    config = load_continuous_stage1_config(CONFIG_PATH, seed=20202)
    preflight = scientific_preflight(config)
    catalog, placement_definitions = placement_catalog(config)
    progress_path = run_dir / "progress_top_actions.jsonl"
    progress = read_jsonl(progress_path)
    completed = {
        (int(record["top_action"]["offset"]), record["top_action"]["placement_name"])
        for record in progress
    }
    command = command_text(args, run_dir)
    atomic_write_json(
        run_dir / "progress_manifest.json",
        {
            "schema_version": "broader_no_update_progress_v1",
            "started_utc": started_utc,
            "command": command,
            "offsets": list(offsets),
            "placements": list(PLACEMENTS),
            "duration": args.duration,
            "policy_updates": 0,
            "preflight": preflight,
        },
    )

    base_env = make_scenario9_offset_env(
        config,
        0,
        hbf_mode=M4_MODE,
        trajectory_warmup_duration=args.duration,
        initial_placement_mode="full_aperture_uniform",
        stale_warmup_steps=0,
    )
    stay = ContinuousPlacementTopAction(
        stay=True,
        target_positions_normalized=np.zeros(
            (config.num_fa, config.num_active_ports_per_fa), dtype=float
        ),
        duration=args.duration,
    )
    current_offset = 0
    executed_offsets: list[int] = []
    stopped_for_runtime = False
    for offset in offsets:
        while current_offset < offset:
            base_env.step_top(stay)
            current_offset += 1
        base_snapshot = base_env.get_full_snapshot()
        matched_hash = matched_predecision_hash(base_snapshot)
        for placement_name in PLACEMENTS:
            key = (offset, placement_name)
            if key in completed:
                continue
            base_env.restore_full_snapshot(base_snapshot)
            base_env.current_positions_meters = catalog[placement_name].copy()
            base_env.continuous_initialization_metadata = {
                "mode": "broader_no_update_audit",
                "source_placement_mode": placement_name,
                "trajectory_offset_warmup_steps": offset,
                "warmup_duration_fast_intervals": args.duration,
                "scenario_seed": 20202,
            }
            result = base_env.step_top(stay)
            reward = canonical_reward_breakdown(base_env, result)
            fast_rows = hbf_interval_audit_rows(
                base_env,
                result,
                reward,
                episode_index=0,
                slow_step_index=offset,
                global_step=len(progress),
            )
            top_action_id = f"offset_{offset:03d}__{placement_name}"
            for row in fast_rows:
                row.update(
                    {
                        "offset": offset,
                        "placement_name": placement_name,
                        "top_action_id": top_action_id,
                        "matched_predecision_state_hash": matched_hash,
                        "policy_update": False,
                    }
                )
                valid, failures = fast_interval_valid(row)
                row["fast_interval_valid"] = valid
                row["fast_interval_failures"] = failures
            top_row = top_action_row(
                offset,
                placement_name,
                top_action_id,
                matched_hash,
                result,
                reward,
                fast_rows,
            )
            record = {"top_action": top_row, "fast_intervals": fast_rows}
            append_jsonl(progress_path, record)
            progress.append(record)
            completed.add(key)
            print(
                json.dumps(
                    {
                        "completed": len(completed),
                        "required": len(offsets) * len(PLACEMENTS),
                        "offset": offset,
                        "placement": placement_name,
                        "valid": top_row["all_fast_valid"],
                        "utility": top_row[
                            "wallclock_current_normalized_sensing_utility"
                        ],
                        "reward": top_row["top_reward"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        base_env.restore_full_snapshot(base_snapshot)
        if all((offset, name) in completed for name in PLACEMENTS):
            executed_offsets.append(offset)
        elapsed_hours = (time.perf_counter() - started) / 3600.0
        if elapsed_hours >= args.max_hours and offset != offsets[-1]:
            stopped_for_runtime = True
            break

    complete_offsets = [
        offset
        for offset in offsets
        if all((offset, name) in completed for name in PLACEMENTS)
    ]
    rectangular = [
        record
        for record in progress
        if int(record["top_action"]["offset"]) in complete_offsets
        and record["top_action"]["placement_name"] in PLACEMENTS
    ]
    if not rectangular:
        raise RuntimeError("no complete rectangular offset-by-placement subset is available")
    finished_utc = utc_now()
    runtime_seconds = time.perf_counter() - started
    analysis = analyze_records(
        rectangular,
        complete_offsets,
        PLACEMENTS,
        tie_relative_tolerance=args.tie_relative_tolerance,
    )
    finalize(
        run_dir,
        analysis,
        placement_definitions,
        preflight,
        requested_offsets=offsets,
        complete_offsets=complete_offsets,
        stopped_for_runtime=stopped_for_runtime,
        command=command,
        started_utc=started_utc,
        finished_utc=finished_utc,
        runtime_seconds=runtime_seconds,
        focused_test_result=args.focused_test_result,
        max_hours=args.max_hours,
    )
    print(json.dumps(analysis["verdict"], indent=2, sort_keys=True), flush=True)


def placement_catalog(
    config: SystemConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    active = config.num_active_ports_per_fa
    normalized: dict[str, np.ndarray] = {
        "compact_right": np.ones((config.num_fa, active), dtype=float),
        "two_edge_split": np.tile(
            np.concatenate(
                [
                    np.zeros(active // 2, dtype=float),
                    np.ones(active - active // 2, dtype=float),
                ]
            ),
            (config.num_fa, 1),
        ),
    }
    alternating = np.zeros((config.num_fa, active), dtype=float)
    alternating[1::2] = 1.0
    normalized["alternating_left_right"] = alternating
    catalog = {
        name: continuous_initial_placement(name, config)
        for name in FORMAL_PLACEMENTS
    }
    catalog.update(
        {
            name: normalized_to_continuous_positions(value, config)
            for name, value in normalized.items()
        }
    )
    definitions: dict[str, Any] = {}
    rules = {
        "compact_left": "all normalized free coordinates are 0",
        "compact_center": "all normalized free coordinates are 0.5",
        "full_aperture_uniform": "normalized free coordinates are linspace(0,1,L)",
        "compact_right": "all normalized free coordinates are 1",
        "two_edge_split": "first floor(L/2) normalized coordinates are 0; remainder are 1",
        "alternating_left_right": "even-index FAs use compact_left; odd-index FAs use compact_right",
    }
    for name in PLACEMENTS:
        positions = validate_continuous_positions(catalog[name], config)
        definitions[name] = {
            "formal_actor_initialization_mode": name in FORMAL_PLACEMENTS,
            "audit_only": name not in FORMAL_PLACEMENTS,
            "coordinate_generation_rule": rules[name],
            "mapping": (
                "x[i]=i*minimum_spacing+free_track*sort(normalized[i])"
            ),
            "minimum_spacing_wavelengths": config.minimum_port_spacing_wavelengths,
            "track_length_wavelengths": config.fa_length_lambda,
            "unique_rows_wavelengths": np.unique(
                np.round(positions / config.wavelength, 12), axis=0
            ).tolist(),
            "position_sha256": stable_array_hash(positions),
            "geometry_valid": True,
            "added_to_actor_action_space": False,
        }
    return catalog, definitions


def top_action_row(
    offset: int,
    placement_name: str,
    top_action_id: str,
    matched_hash: str,
    result,
    reward: dict[str, Any],
    fast_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    illumination = np.asarray(
        [row["sensing_illumination_hbf_by_object"] for row in fast_rows],
        dtype=float,
    )
    raw_breakdown = dict(reward["raw_reward_breakdown"])
    return {
        "offset": int(offset),
        "placement_name": placement_name,
        "top_action_id": top_action_id,
        "matched_predecision_state_hash": matched_hash,
        "fast_interval_count": len(fast_rows),
        "wall_clock_duration_seconds": float(result.cycle_time),
        "mean_sum_only_hbf_illumination": float(
            np.mean(
                [
                    row["historical_sum_only_sensing_illumination_hbf"]
                    for row in fast_rows
                ]
            )
        ),
        "mean_hbf_illumination_by_object": np.mean(illumination, axis=0).tolist(),
        "mean_current_normalized_by_object": np.mean(
            np.asarray(
                [row["sensing_normalized_hbf_by_object"] for row in fast_rows],
                dtype=float,
            ),
            axis=0,
        ).tolist(),
        "mean_current_normalized_min": float(
            np.mean([row["sensing_normalized_hbf_min"] for row in fast_rows])
        ),
        "mean_current_normalized_mean": float(
            np.mean([row["sensing_normalized_hbf_mean"] for row in fast_rows])
        ),
        "mean_current_normalized_utility": float(
            np.mean([row["sensing_utility_hbf"] for row in fast_rows])
        ),
        "wallclock_current_normalized_sensing_utility": float(result.sensing_avg),
        "top_reward": float(result.reward),
        "top_sensing_reward_term": float(reward["sensing_reward_term"]),
        "top_rate_violation_penalty": float(reward["rate_violation_penalty"]),
        "top_queue_backlog_penalty": float(reward["queue_backlog_penalty"]),
        "top_queue_drop_penalty": float(reward["queue_drop_penalty"]),
        "top_switching_time_penalty": float(reward["switching_time_penalty"]),
        "top_switching_energy_penalty": float(reward["switching_energy_penalty"]),
        "top_slack_penalty": float(reward["slack_penalty"]),
        "switching_time_seconds": float(result.tau_sw),
        "switching_energy_joules": float(result.e_sw),
        "queue_backlog_bits": float(reward["queue_backlog_bits"]),
        "queue_drop_bits": float(reward["queue_drop_bits"]),
        "communication_rate_mean_bps": float(np.mean(result.rate_avg)),
        "reward_component_sum": float(reward["reward_component_sum"]),
        "reward_reconciliation_error": float(reward["reward_reconciliation_error"]),
        "raw_reward_breakdown": raw_breakdown,
        "all_fast_valid": bool(
            fast_rows and all(row["fast_interval_valid"] for row in fast_rows)
        ),
        "any_fallback": bool(any(row["fallback_used"] for row in fast_rows)),
        "policy_update_count": 0,
    }


def fast_interval_valid(row: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    required_true = (
        "hbf_reward_authority_confirmed",
        "sensing_required_object_coverage_valid",
        "sensing_reference_valid",
        "sensing_reference_reuse_match",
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
    if row.get("fallback_used") is not False or row.get("fd_fallback_reason"):
        failures.append("fallback")
    if str(row.get("solver_status", "")).lower() != "ok":
        failures.append("solver_status")
    if not np.isclose(number(row.get("factorized_hbf_gamma_fraction")), 1.0):
        failures.append("gamma_fraction")
    if not np.isclose(number(row.get("active_user_rate_target_fraction")), 1.0):
        failures.append("active_user_rate")
    if not finite_values(
        row.get("sensing_illumination_hbf_by_object"),
        row.get("sensing_normalized_hbf_by_object"),
        row.get("sensing_utility_hbf"),
        row.get("fast_reward"),
    ):
        failures.append("finite_metrics")
    if row.get("hbf_algorithm_hash_schema") != "mode_specific_v3":
        failures.append("hash_schema")
    if row.get("M4_effective_hash") != EXPECTED_M4_HASH:
        failures.append("M4_hash")
    return not failures, failures


def analyze_records(
    records: list[dict[str, Any]],
    offsets: Iterable[int],
    placements: Iterable[str],
    *,
    tie_relative_tolerance: float,
) -> dict[str, Any]:
    offsets = tuple(int(value) for value in offsets)
    placements = tuple(str(value) for value in placements)
    expected = {(offset, name) for offset in offsets for name in placements}
    indexed = {
        (int(record["top_action"]["offset"]), record["top_action"]["placement_name"]): copy.deepcopy(record)
        for record in records
    }
    if set(indexed) != expected:
        raise ValueError("analysis records do not form the requested rectangle")
    matched_hashes_by_offset = {
        offset: sorted(
            {
                str(indexed[(offset, placement)]["top_action"][
                    "matched_predecision_state_hash"
                ])
                for placement in placements
            }
        )
        for offset in offsets
    }
    if any(len(hashes) != 1 for hashes in matched_hashes_by_offset.values()):
        raise RuntimeError("placements do not share one matched predecision state per offset")

    for offset in offsets:
        reference = np.asarray(
            indexed[(offset, "full_aperture_uniform")]["top_action"][
                "mean_hbf_illumination_by_object"
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(reference)) or np.any(reference <= 0.0):
            raise RuntimeError("fixed full-aperture reference is not finite and positive")
        for placement in placements:
            record = indexed[(offset, placement)]
            top = record["top_action"]
            q_fixed = np.asarray(top["mean_hbf_illumination_by_object"]) / (
                reference + 1.0e-12
            )
            top.update(
                {
                    "fixed_reference_source": "full_aperture_uniform_same_offset",
                    "fixed_reference_hbf_illumination_by_object": reference.tolist(),
                    "fixed_reference_normalized_by_object": q_fixed.tolist(),
                    "fixed_reference_normalized_min": float(np.min(q_fixed)),
                    "fixed_reference_normalized_mean": float(np.mean(q_fixed)),
                    "fixed_reference_normalized_utility": float(
                        np.min(q_fixed) + 0.05 * np.mean(q_fixed)
                    ),
                }
            )
            for fast in record["fast_intervals"]:
                q_fast = np.asarray(fast["sensing_illumination_hbf_by_object"]) / (
                    reference + 1.0e-12
                )
                fast.update(
                    {
                        "fixed_reference_hbf_illumination_by_object": reference.tolist(),
                        "fixed_reference_normalized_by_object": q_fast.tolist(),
                        "fixed_reference_normalized_min": float(np.min(q_fast)),
                        "fixed_reference_normalized_mean": float(np.mean(q_fast)),
                        "fixed_reference_normalized_utility": float(
                            np.min(q_fast) + 0.05 * np.mean(q_fast)
                        ),
                    }
                )

    metric_fields = {
        "absolute_sum": "mean_sum_only_hbf_illumination",
        "current_normalized_utility": (
            "wallclock_current_normalized_sensing_utility"
        ),
        "fixed_reference_utility": "fixed_reference_normalized_utility",
        "top_reward": "top_reward",
    }
    by_offset: list[dict[str, Any]] = []
    for offset in offsets:
        tops = [indexed[(offset, name)]["top_action"] for name in placements]
        row: dict[str, Any] = {"offset": offset}
        for metric, field in metric_fields.items():
            values = np.asarray([top[field] for top in tops], dtype=float)
            tolerance = relative_tolerance(values, tie_relative_tolerance)
            row[f"{metric}_values"] = values.tolist()
            row[f"{metric}_relative_span"] = relative_span(values)
            row[f"{metric}_tie_tolerance"] = tolerance
            ranking, unique = ranking_with_ties(placements, values, tolerance)
            row[f"{metric}_ranking"] = ranking
            row[f"{metric}_unique_ranking"] = unique
        for metric in (
            "absolute_sum",
            "current_normalized_utility",
            "fixed_reference_utility",
        ):
            values = np.asarray(row[f"{metric}_values"])
            reward_values = np.asarray(row["top_reward_values"])
            row[f"{metric}_vs_top_reward_spearman"] = safe_correlation(
                spearmanr, values, reward_values
            )
            row[f"{metric}_vs_top_reward_kendall"] = safe_correlation(
                kendalltau, values, reward_values
            )
            row[f"{metric}_vs_top_reward_pearson"] = safe_correlation(
                pearsonr, values, reward_values
            )
        by_offset.append(row)

    pairwise = {
        metric: pairwise_win_rates(
            indexed, offsets, placements, field, tie_relative_tolerance
        )
        for metric, field in metric_fields.items()
    }
    span_statistics = {
        metric: distribution_summary(
            [row[f"{metric}_relative_span"] for row in by_offset]
        )
        for metric in metric_fields
    }
    unique_ranking_fraction = {
        metric: float(
            np.mean([row[f"{metric}_unique_ranking"] for row in by_offset])
        )
        for metric in metric_fields
    }
    rank_consistency = {
        metric: rank_consistency_across_offsets(
            indexed, offsets, placements, field
        )
        for metric, field in metric_fields.items()
    }
    pairwise_consistency = {
        metric: minimum_pairwise_consistency(rows)
        for metric, rows in pairwise.items()
    }
    top_reward_non_tie_fraction = float(
        np.mean(
            [
                absolute_span(row["top_reward_values"])
                > row["top_reward_tie_tolerance"]
                for row in by_offset
            ]
        )
    )

    all_tops = [record["top_action"] for record in indexed.values()]
    all_fast = [fast for record in indexed.values() for fast in record["fast_intervals"]]
    validity_separated = validity_separated_signal_analysis(
        all_tops,
        offsets,
        placements,
        tie_relative_tolerance=tie_relative_tolerance,
    )
    numerical_valid = validity_separated["numerical_validity_gate_pass"]
    sample_valid = bool(
        validity_separated["valid_complete_six_offset_count"] >= 6
    )
    valid_only_metrics = validity_separated["valid_only_signal_metrics"]
    current_spans = valid_only_metrics["current_utility_span"]
    placement_signal_conditions = {
        "median_current_span_at_least_3pct": current_spans["median"] >= 0.03,
        "q25_current_span_at_least_1_5pct_and_pairwise_consistency_at_least_70pct": bool(
            current_spans["lower_quartile"] >= 0.015
            and valid_only_metrics["minimum_pairwise_ordering_consistency"][
                "current_utility"
            ]
            >= 0.70
        ),
        "top_reward_non_tie_offset_fraction_at_least_70pct": (
            valid_only_metrics["top_reward_non_tie_offset_fraction"] >= 0.70
        ),
    }
    placement_signal = any(placement_signal_conditions.values())
    consistency_gap = (
        pairwise_consistency["fixed_reference_utility"]
        - pairwise_consistency["current_normalized_utility"]
    )
    over_conditions = {
        "median_absolute_span_at_least_10pct": span_statistics["absolute_sum"][
            "median"
        ]
        >= 0.10,
        "median_fixed_reference_span_at_least_5pct": span_statistics[
            "fixed_reference_utility"
        ]["median"]
        >= 0.05,
        "median_current_span_at_most_2pct": current_spans["median"] <= 0.02,
        "current_ranking_materially_less_consistent": consistency_gap >= 0.10,
    }
    over_warning = all(over_conditions.values())
    if not numerical_valid:
        verdict_name = "FAIL_NUMERICAL_OR_FEASIBILITY"
    elif not sample_valid:
        verdict_name = "INCONCLUSIVE_INSUFFICIENT_ACTION_LEVEL_SAMPLES"
    elif over_warning:
        verdict_name = "WARN_POSSIBLE_OVER_NORMALIZATION"
    elif placement_signal:
        verdict_name = "PASS_PLACEMENT_SIGNAL_READY"
    else:
        verdict_name = "INCONCLUSIVE_INSUFFICIENT_PLACEMENT_EXCITATION"

    by_placement = []
    for placement in placements:
        tops = [indexed[(offset, placement)]["top_action"] for offset in offsets]
        by_placement.append(
            {
                "placement_name": placement,
                "offset_count": len(tops),
                **{
                    f"{metric}_mean": float(np.mean([top[field] for top in tops]))
                    for metric, field in metric_fields.items()
                },
                "all_top_actions_valid": all(top["all_fast_valid"] for top in tops),
                "fallback_count": sum(top["any_fallback"] for top in tops),
            }
        )

    correlation_summary = {}
    for metric in (
        "absolute_sum",
        "current_normalized_utility",
        "fixed_reference_utility",
    ):
        for method in ("spearman", "kendall", "pearson"):
            correlations = [
                row[f"{metric}_vs_top_reward_{method}"] for row in by_offset
            ]
            finite_correlations = [
                value for value in correlations if np.isfinite(value)
            ]
            correlation_summary[f"{metric}_vs_top_reward_{method}_median"] = (
                float(np.median(finite_correlations))
                if finite_correlations
                else float("nan")
            )
    top_rows = [indexed[key]["top_action"] for key in sorted(indexed)]
    fast_rows = [
        fast for key in sorted(indexed) for fast in indexed[key]["fast_intervals"]
    ]
    verdict = {
        "verdict": verdict_name,
        "numerical_validity_gate_pass": numerical_valid,
        "sample_requirement_gate_pass": sample_valid,
        "placement_signal_gate_pass": placement_signal,
        "placement_signal_conditions": placement_signal_conditions,
        "over_normalization_warning": over_warning,
        "over_normalization_conditions": over_conditions,
        "one_update_smoke_authorized_later": verdict_name
        == "PASS_PLACEMENT_SIGNAL_READY",
    }
    return {
        "top_rows": top_rows,
        "fast_rows": fast_rows,
        "by_offset": by_offset,
        "by_placement": by_placement,
        "summary": {
            "schema_version": "broader_reward_sensitivity_summary_v1",
            "offset_count": len(offsets),
            "placement_count": len(placements),
            "top_action_count": len(top_rows),
            "fast_interval_count": len(fast_rows),
            "valid_top_action_count": sum(top["all_fast_valid"] for top in top_rows),
            "valid_fast_interval_count": sum(
                fast["fast_interval_valid"] for fast in fast_rows
            ),
            "fallback_count": sum(fast["fallback_used"] for fast in fast_rows),
            "solver_status_distribution": value_counts(
                fast["solver_status"] for fast in fast_rows
            ),
            "stage2_status_distribution": value_counts(
                fast["full_covariance_stage2_status"] for fast in fast_rows
            ),
            "span_statistics": span_statistics,
            "unique_ranking_fraction": unique_ranking_fraction,
            "pairwise_win_rates": pairwise,
            "minimum_pairwise_ordering_consistency": pairwise_consistency,
            "rank_consistency_across_offsets": rank_consistency,
            "top_reward_non_tie_offset_fraction": top_reward_non_tie_fraction,
            "fixed_minus_current_pairwise_consistency": consistency_gap,
            "correlation_summary": correlation_summary,
            "relative_tie_tolerance": tie_relative_tolerance,
            "matched_predecision_hashes_by_offset": matched_hashes_by_offset,
            "matched_predecision_state_consistency_pass": True,
            "independent_analysis_unit": "one top action per offset-placement pair",
            "fast_intervals_are_diagnostics_only": True,
            "validity_separated_signal_analysis": validity_separated,
        },
        "verdict": verdict,
    }


def validity_separated_signal_analysis(
    top_rows: Iterable[dict[str, Any]],
    offsets: Iterable[int],
    placements: Iterable[str],
    *,
    tie_relative_tolerance: float,
) -> dict[str, Any]:
    rows = [copy.deepcopy(row) for row in top_rows]
    offsets = tuple(int(value) for value in offsets)
    placements = tuple(str(value) for value in placements)
    indexed = {
        (int(row["offset"]), str(row["placement_name"])): row for row in rows
    }
    expected = {(offset, placement) for offset in offsets for placement in placements}
    if set(indexed) != expected:
        raise ValueError("signal-analysis rows do not form the requested rectangle")
    if not set(FORMAL_PLACEMENTS).issubset(placements):
        raise ValueError("formal placement group is incomplete")
    if not set(AUDIT_ONLY_EXTREME_PLACEMENTS).issubset(placements):
        raise ValueError("audit-only placement group is incomplete")

    def group_metrics(
        group_placements: tuple[str, ...], *, require_valid: bool
    ) -> dict[str, Any]:
        included_offsets: list[int] = []
        excluded_offsets: list[dict[str, Any]] = []
        for offset in offsets:
            failed = [
                placement
                for placement in group_placements
                if not bool(indexed[(offset, placement)]["all_fast_valid"])
            ]
            if require_valid and failed:
                excluded_offsets.append(
                    {"offset": offset, "invalid_placements": failed}
                )
            else:
                included_offsets.append(offset)
        nested = {
            key: {"top_action": value}
            for key, value in indexed.items()
            if key[0] in included_offsets and key[1] in group_placements
        }
        metric_fields = {
            "current_utility": "wallclock_current_normalized_sensing_utility",
            "top_reward": "top_reward",
        }
        spans: dict[str, list[float]] = {name: [] for name in metric_fields}
        rankings: dict[str, list[dict[str, Any]]] = {
            name: [] for name in metric_fields
        }
        non_tie: dict[str, list[bool]] = {name: [] for name in metric_fields}
        for offset in included_offsets:
            for metric, field in metric_fields.items():
                values = np.asarray(
                    [indexed[(offset, name)][field] for name in group_placements],
                    dtype=float,
                )
                tolerance = relative_tolerance(values, tie_relative_tolerance)
                ranking, unique = ranking_with_ties(
                    group_placements, values, tolerance
                )
                spans[metric].append(relative_span(values))
                non_tie[metric].append(absolute_span(values) > tolerance)
                rankings[metric].append(
                    {
                        "offset": offset,
                        "ranking": ranking,
                        "unique_ranking": unique,
                        "relative_span": spans[metric][-1],
                        "tie_tolerance": tolerance,
                    }
                )
        summaries = {
            metric: distribution_summary(values)
            if values
            else {
                "median": float("nan"),
                "lower_quartile": float("nan"),
                "minimum": float("nan"),
                "maximum": float("nan"),
                "mean": float("nan"),
            }
            for metric, values in spans.items()
        }
        pairwise_consistency = {}
        for metric, field in metric_fields.items():
            pairwise_rows = (
                pairwise_win_rates(
                    nested,
                    included_offsets,
                    group_placements,
                    field,
                    tie_relative_tolerance,
                )
                if included_offsets
                else []
            )
            pairwise_consistency[metric] = minimum_pairwise_consistency(
                pairwise_rows
            )
        return {
            "placements": list(group_placements),
            "require_all_group_actions_valid": require_valid,
            "included_offsets": included_offsets,
            "excluded_offsets": excluded_offsets,
            "offset_count": len(included_offsets),
            "current_utility_span": summaries["current_utility"],
            "top_reward_span": summaries["top_reward"],
            "current_utility_rankings": rankings["current_utility"],
            "top_reward_rankings": rankings["top_reward"],
            "minimum_pairwise_ordering_consistency": pairwise_consistency,
            "top_reward_non_tie_offset_fraction": float(
                np.mean(non_tie["top_reward"])
            )
            if non_tie["top_reward"]
            else 0.0,
        }

    all_action = group_metrics(placements, require_valid=False)
    valid_only = group_metrics(placements, require_valid=True)
    formal = group_metrics(FORMAL_PLACEMENTS, require_valid=True)
    audit_only = group_metrics(
        AUDIT_ONLY_EXTREME_PLACEMENTS, require_valid=True
    )
    failed_actions = [
        {
            "offset": int(row["offset"]),
            "placement_name": str(row["placement_name"]),
            "top_action_id": row.get("top_action_id"),
        }
        for row in rows
        if not bool(row["all_fast_valid"])
    ]
    numerical_valid = not failed_actions
    return {
        "schema_version": "validity_separated_placement_signal_v1",
        "numerical_validity_gate_pass": numerical_valid,
        "numerical_verdict": (
            "PASS_NUMERICAL_VALIDITY"
            if numerical_valid
            else "FAIL_NUMERICAL_OR_FEASIBILITY"
        ),
        "all_action_signal_metrics": all_action,
        "valid_only_signal_metrics": valid_only,
        "formal_placement_signal_metrics": formal,
        "audit_only_extreme_placement_signal_metrics": audit_only,
        "valid_complete_six_offset_count": valid_only["offset_count"],
        "valid_formal_three_offset_count": formal["offset_count"],
        "valid_audit_three_offset_count": audit_only["offset_count"],
        "current_utility_span_all_actions": all_action["current_utility_span"],
        "current_utility_span_valid_only": valid_only["current_utility_span"],
        "current_utility_span_formal_only": formal["current_utility_span"],
        "current_utility_span_audit_only": audit_only["current_utility_span"],
        "top_reward_span_all_actions": all_action["top_reward_span"],
        "top_reward_span_valid_only": valid_only["top_reward_span"],
        "top_reward_span_formal_only": formal["top_reward_span"],
        "top_reward_span_audit_only": audit_only["top_reward_span"],
        "failed_actions_excluded_from_signal_analysis": failed_actions,
    }


def finalize(
    run_dir: Path,
    analysis: dict[str, Any],
    placements: dict[str, Any],
    preflight: dict[str, Any],
    *,
    requested_offsets: Iterable[int],
    complete_offsets: Iterable[int],
    stopped_for_runtime: bool,
    command: str,
    started_utc: str,
    finished_utc: str,
    runtime_seconds: float,
    focused_test_result: str,
    max_hours: float,
) -> None:
    requested_offsets = list(requested_offsets)
    complete_offsets = list(complete_offsets)
    atomic_write_json(run_dir / "training_readiness_verdict.json", analysis["verdict"])
    write_csv(run_dir / "reward_sensitivity_per_fast_interval.csv", analysis["fast_rows"])
    write_csv(run_dir / "reward_sensitivity_per_top_action.csv", analysis["top_rows"])
    write_csv(run_dir / "reward_sensitivity_by_offset.csv", analysis["by_offset"])
    write_csv(run_dir / "reward_sensitivity_by_placement.csv", analysis["by_placement"])
    atomic_write_json(run_dir / "reward_sensitivity_summary.json", analysis["summary"])
    atomic_write_json(
        run_dir / "executed_offsets.json",
        {
            "requested_offsets": requested_offsets,
            "executed_complete_rectangular_offsets": complete_offsets,
            "replacement_offsets": {},
            "stopped_for_runtime_limit": stopped_for_runtime,
            "max_hours": max_hours,
        },
    )
    atomic_write_json(
        run_dir / "audit_only_placements.json",
        {
            "placements": placements,
            "formal_actor_action_space_unchanged": True,
        },
    )
    schemas = sorted({row["hbf_algorithm_hash_schema"] for row in analysis["fast_rows"]})
    hashes = sorted({row["M4_effective_hash"] for row in analysis["fast_rows"]})
    provenance = {
        **preflight["provenance"],
        "observed_actual_hbf_interval_hashes": hashes,
        "observed_actual_hbf_interval_schemas": schemas,
        "checkpoint_runtime_metadata_uses_same_resolver": True,
        "interval_export_uses_same_resolver_and_rejects_disagreement": True,
        "all_current_normalized_paths_agree": hashes == [EXPECTED_M4_HASH]
        and schemas == ["mode_specific_v3"],
        "historical_artifacts_rewritten": False,
    }
    atomic_write_json(run_dir / "hash_schema_provenance.json", provenance)
    diff_check = subprocess.run(
        ["git", "diff", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    report = render_report(
        analysis,
        placements,
        preflight,
        provenance,
        requested_offsets=requested_offsets,
        complete_offsets=complete_offsets,
        command=command,
        started_utc=started_utc,
        finished_utc=finished_utc,
        runtime_seconds=runtime_seconds,
        focused_test_result=focused_test_result,
        diff_check_pass=diff_check.returncode == 0,
    )
    (run_dir / "TRAINING_READINESS_REPORT.md").write_text(report, encoding="utf-8")


def render_report(
    analysis: dict[str, Any],
    placements: dict[str, Any],
    preflight: dict[str, Any],
    provenance: dict[str, Any],
    *,
    requested_offsets: list[int],
    complete_offsets: list[int],
    command: str,
    started_utc: str,
    finished_utc: str,
    runtime_seconds: float,
    focused_test_result: str,
    diff_check_pass: bool,
) -> str:
    summary = analysis["summary"]
    verdict = analysis["verdict"]
    next_step = (
        one_update_command()
        if verdict["verdict"] == "PASS_PLACEMENT_SIGNAL_READY"
        else (
            "Most likely remaining formulation issue: the action-dependent analog-subspace "
            "reference may compress placement contrast; this audit does not change it."
        )
    )
    return f"""# Broader No-Update Placement-Sensitivity Audit

1. Initial worktree/process state: authoritative dirty research tree; no repository Python/pytest/training process was active.
2. Files changed: canonical provenance resolver/callers, interval power export, verdict names, this broader diagnostic, and focused tests.
3. Provenance bug: grouped-TTD attached the fixed `mode_specific_v2` constant after computing a v3 normalized hash. `resolve_hbf_algorithm_provenance` now returns hash and schema together.
4. Normalized M4 identity: `{EXPECTED_M4_HASH}` with schema `mode_specific_v3`.
5. Checkpoint/interval agreement: `{provenance['all_current_normalized_paths_agree']}`; both consume the canonical resolver and interval export rejects disagreement.
6. Historical weighted-sum provenance: `{json.dumps(preflight['provenance']['historical_weighted_sum'], sort_keys=True)}`; unchanged.
7. Executed offsets: requested `{requested_offsets}`, complete rectangular `{complete_offsets}`.
8. Placements/definitions: `{json.dumps(placements, sort_keys=True)}`.
9. Samples: `{summary['top_action_count']}` independent top actions and `{summary['fast_interval_count']}` diagnostic fast intervals.
10. Validity/fallback/solver status: `{summary['valid_top_action_count']}` valid top actions, `{summary['valid_fast_interval_count']}` valid intervals, `{summary['fallback_count']}` fallbacks, `{json.dumps(summary['solver_status_distribution'], sort_keys=True)}`.
11. Per-placement aggregates: `{json.dumps(analysis['by_placement'], sort_keys=True)}`.
12. Per-offset span statistics: `{json.dumps(summary['span_statistics'], sort_keys=True)}`.
13. Top-reward span/non-tie statistics: `{json.dumps(summary['span_statistics']['top_reward'], sort_keys=True)}`, non-tie offset fraction `{summary['top_reward_non_tie_offset_fraction']}`.
14. Current versus fixed reference: current spans `{json.dumps(summary['span_statistics']['current_normalized_utility'], sort_keys=True)}`; fixed spans `{json.dumps(summary['span_statistics']['fixed_reference_utility'], sort_keys=True)}`.
15. Rank consistency: `{json.dumps(summary['rank_consistency_across_offsets'], sort_keys=True)}`; minimum pairwise consistency `{json.dumps(summary['minimum_pairwise_ordering_consistency'], sort_keys=True)}`.
16. Verdict/gates: **{verdict['verdict']}**; `{json.dumps(verdict, sort_keys=True)}`.
17. Over-normalization warning triggered: `{verdict['over_normalization_warning']}`.
18. Later one-update smoke authorized: `{verdict['one_update_smoke_authorized_later']}`. No update ran here.
19. Runtime/exact commands: `{runtime_seconds:.3f}` seconds from `{started_utc}` to `{finished_utc}`; audit `{command}`; compile `.\\.venv\\Scripts\\python.exe -m py_compile solvers\\hbf_communication_preservation.py solvers\\hbf_grouped_ttd.py train\\train_continuous_layer1.py diagnostics\\training_readiness_sensitivity.py diagnostics\\broader_no_update_placement_audit.py tests\\test_sensing_objective.py tests\\test_hbf_provenance_paths.py tests\\test_broader_no_update_placement_audit.py`; focused tests `.\\.venv\\Scripts\\python.exe -m pytest tests\\test_sensing_objective.py::test_normalized_objective_changes_only_m4_effective_identity tests\\test_hbf_provenance_paths.py tests\\test_broader_no_update_placement_audit.py -q`; final `git diff --check`.
20. Focused tests and diff check: `{focused_test_result}`; `git diff --check={diff_check_pass}`.
21. No Tier-1/Tier-2, calibration, A-screening, policy update, or training was run.
22. Next step: `{next_step}`
"""


def scientific_preflight(config: SystemConfig) -> dict[str, Any]:
    normalized = resolve_hbf_algorithm_provenance(
        hbf_mode_config(M4_MODE),
        system_config=config,
        realized_gap_schema_version="v2",
    )
    weighted_config = replace(
        config,
        sensing_objective_mode="weighted_sum_illumination",
        sensing_require_all_objects=False,
    )
    historical = resolve_hbf_algorithm_provenance(
        hbf_mode_config(M4_MODE),
        system_config=weighted_config,
        realized_gap_schema_version="v2",
    )
    physical = config_hash(config)
    m3 = hbf_mode_config(M3_MODE).normalized_hash
    frozen = yaml.safe_load(DEFAULT_ANALOG_CONFIG.read_text(encoding="utf-8"))
    a2 = str(frozen["analog_algorithm_hash"])
    if normalized != {
        "effective_hbf_algorithm_hash": EXPECTED_M4_HASH,
        "hbf_algorithm_hash_schema": "mode_specific_v3",
    }:
        raise RuntimeError("provenance repair changed normalized M4 identity")
    if historical != {
        "effective_hbf_algorithm_hash": EXPECTED_HISTORICAL_WEIGHTED_M4_HASH,
        "hbf_algorithm_hash_schema": "mode_specific_v2",
    }:
        raise RuntimeError("historical weighted-sum M4 provenance changed")
    if physical != EXPECTED_CONTINUOUS_HASH or m3 != EXPECTED_M3_HASH or a2 != EXPECTED_FROZEN_A2_HASH:
        raise RuntimeError("physical, M3, or frozen A2 identity changed")
    return {
        "hashes": {"physical": physical, "M3": m3, "frozen_A2": a2},
        "provenance": {
            "normalized_M4": normalized,
            "historical_weighted_sum": historical,
        },
        "objective_mode": config.sensing_objective_mode,
        "objective_weights": {
            "minimum": config.sensing_min_weight,
            "mean": config.sensing_mean_weight,
        },
    }


def pairwise_win_rates(
    indexed: dict[tuple[int, str], dict[str, Any]],
    offsets: Iterable[int],
    placements: Iterable[str],
    field: str,
    tie_relative_tolerance: float,
) -> list[dict[str, Any]]:
    offsets = tuple(offsets)
    placements = tuple(placements)
    rows = []
    for left_index, left in enumerate(placements):
        for right in placements[left_index + 1 :]:
            left_wins = right_wins = ties = 0
            for offset in offsets:
                all_values = np.asarray(
                    [indexed[(offset, name)]["top_action"][field] for name in placements]
                )
                tolerance = relative_tolerance(all_values, tie_relative_tolerance)
                delta = (
                    indexed[(offset, left)]["top_action"][field]
                    - indexed[(offset, right)]["top_action"][field]
                )
                if delta > tolerance:
                    left_wins += 1
                elif delta < -tolerance:
                    right_wins += 1
                else:
                    ties += 1
            total = len(offsets)
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "left_wins": left_wins,
                    "right_wins": right_wins,
                    "ties": ties,
                    "left_win_rate": left_wins / total,
                    "right_win_rate": right_wins / total,
                    "directional_consistency": max(left_wins, right_wins) / total,
                }
            )
    return rows


def rank_consistency_across_offsets(
    indexed: dict[tuple[int, str], dict[str, Any]],
    offsets: Iterable[int],
    placements: Iterable[str],
    field: str,
) -> dict[str, Any]:
    offsets = tuple(offsets)
    placements = tuple(placements)
    vectors = [
        np.asarray([indexed[(offset, name)]["top_action"][field] for name in placements])
        for offset in offsets
    ]
    spearman = []
    kendall = []
    for index, left in enumerate(vectors):
        for right in vectors[index + 1 :]:
            spearman.append(safe_correlation(spearmanr, left, right))
            kendall.append(safe_correlation(kendalltau, left, right))
    finite_spearman = [value for value in spearman if np.isfinite(value)]
    finite_kendall = [value for value in kendall if np.isfinite(value)]
    return {
        "mean_pairwise_spearman": (
            float(np.mean(finite_spearman)) if finite_spearman else float("nan")
        ),
        "minimum_pairwise_spearman": (
            float(np.min(finite_spearman)) if finite_spearman else float("nan")
        ),
        "mean_pairwise_kendall": (
            float(np.mean(finite_kendall)) if finite_kendall else float("nan")
        ),
        "minimum_pairwise_kendall": (
            float(np.min(finite_kendall)) if finite_kendall else float("nan")
        ),
    }


def minimum_pairwise_consistency(rows: list[dict[str, Any]]) -> float:
    return float(min((row["directional_consistency"] for row in rows), default=0.0))


def ranking_with_ties(
    labels: Iterable[str], values: np.ndarray, tolerance: float
) -> tuple[list[str], bool]:
    ordered = sorted(zip(labels, values), key=lambda item: (-float(item[1]), item[0]))
    unique = all(
        abs(float(left[1]) - float(right[1])) > tolerance
        for left, right in zip(ordered, ordered[1:])
    )
    return [label for label, _ in ordered], bool(unique)


def distribution_summary(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(tuple(values), dtype=float)
    return {
        "median": float(np.median(array)),
        "lower_quartile": float(np.quantile(array, 0.25)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def relative_span(values: Iterable[float]) -> float:
    array = np.asarray(tuple(values), dtype=float)
    return float((np.max(array) - np.min(array)) / (abs(np.mean(array)) + 1.0e-12))


def absolute_span(values: Iterable[float]) -> float:
    array = np.asarray(tuple(values), dtype=float)
    return float(np.max(array) - np.min(array))


def relative_tolerance(values: Iterable[float], relative: float) -> float:
    array = np.asarray(tuple(values), dtype=float)
    return float(relative * max(abs(float(np.mean(array))), 1.0e-12))


def safe_correlation(function, left: Iterable[float], right: Iterable[float]) -> float:
    x = np.asarray(tuple(left), dtype=float)
    y = np.asarray(tuple(right), dtype=float)
    if x.size < 2 or np.std(x) <= 1.0e-15 or np.std(y) <= 1.0e-15:
        return float("nan")
    result = function(x, y)
    return float(result.statistic if hasattr(result, "statistic") else result[0])


def finite_values(*values: Any) -> bool:
    try:
        return all(np.all(np.isfinite(np.asarray(value, dtype=float))) for value in values)
    except (TypeError, ValueError):
        return False


def number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def value_counts(values: Iterable[Any]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        key = str(value)
        result[key] = result.get(key, 0) + 1
    return result


def matched_predecision_hash(snapshot: dict[str, Any]) -> str:
    matched = copy.deepcopy(snapshot)
    matched.pop("current_positions_meters", None)
    matched.pop("continuous_initialization_metadata", None)
    return hashlib.sha256(pickle.dumps(matched, protocol=5)).hexdigest()


def stable_array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def parse_offsets(value: str) -> tuple[int, ...]:
    offsets = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not offsets or offsets[0] != 0 or any(value < 0 for value in offsets):
        raise ValueError("offsets must be nonnegative and begin at zero")
    if tuple(sorted(set(offsets))) != offsets:
        raise ValueError("offsets must be unique and increasing")
    return offsets


def command_text(args: argparse.Namespace, run_dir: Path) -> str:
    return (
        ".\\.venv\\Scripts\\python.exe -m diagnostics.broader_no_update_placement_audit "
        f"--run-dir {relative_path(run_dir)} --offsets {args.offsets} "
        f"--duration {args.duration} --tie-relative-tolerance {args.tie_relative_tolerance} "
        f"--max-hours {args.max_hours} --focused-test-result \"{args.focused_test_result}\""
    )


def one_update_command() -> str:
    return (
        ".\\.venv\\Scripts\\python.exe -m train.train_continuous_layer1 "
        "--config configs\\nearfield_wideband_training_continuous_16rf.yaml "
        f"--hbf-mode {M4_MODE} "
        "--run-dir runs\\layer1_continuous_16rf\\<NEW_ONE_UPDATE_RUN> "
        "--train-offsets 0 --validation-offsets 2 "
        "--train-initial-placement-modes compact_center "
        "--validation-initial-placement-modes compact_center "
        "--episodes 1 --slow-steps-per-episode 1 --rollout-steps 1"
    )


def relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("/", "\\")
    except ValueError:
        return str(path.resolve())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(jsonable(value), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def atomic_write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(jsonable(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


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
                    key: json.dumps(jsonable(value), sort_keys=True)
                    if isinstance(value, (dict, list, tuple, np.ndarray))
                    else value
                    for key, value in row.items()
                }
            )


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
