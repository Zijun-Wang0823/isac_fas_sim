from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import pickle
from statistics import median
from typing import Any

import numpy as np

from core.continuous_ports import (
    continuous_positions_to_feasible_normalized,
    continuous_track_length_m,
    normalized_to_continuous_positions,
    validate_continuous_positions,
)
from core.types import ContinuousPlacementTopAction
from policies.continuous_top_policy import ContinuousPlacementLayer1Policy
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    CONTINUOUS_INITIAL_PLACEMENT_MODES,
    DEFAULT_CONTINUOUS_CONFIG,
    SCENARIO9_SEED,
    continuous_initial_placement,
    load_continuous_stage1_config,
    make_scenario9_offset_env,
)
from train.stage1_common import config_hash, heuristic_layer2_checksum
from train.train_continuous_layer1 import result_row


SMALL_RADIUS_WAVELENGTHS = 0.25
MEDIUM_RADIUS_WAVELENGTHS = 1.0
LARGE_RADIUS_WAVELENGTHS = 4.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuous initial-placement state-class matched probe"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONTINUOUS_CONFIG)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--scenario-seed", type=int, default=SCENARIO9_SEED)
    parser.add_argument("--trajectory-offsets", default="0,1")
    parser.add_argument("--trajectory-warmup-duration", type=int, default=2)
    parser.add_argument("--stale-warmup-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20202)
    parser.add_argument("--position-std", type=float, default=0.20)
    parser.add_argument("--position-log-std-min", type=float, default=-4.0)
    parser.add_argument("--position-log-std-max", type=float, default=0.5)
    parser.add_argument("--actor-checkpoint", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if int(args.scenario_seed) != SCENARIO9_SEED:
        raise ValueError("Scenario-9 base seed must remain exactly 20202")
    offsets = tuple(int(item.strip()) for item in args.trajectory_offsets.split(","))
    if len(offsets) < 2 or len(set(offsets)) != len(offsets) or min(offsets) < 0:
        raise ValueError("probe requires at least two unique nonnegative offsets")
    run_dir = args.run_dir or (
        Path("runs")
        / "layer1_continuous_16rf"
        / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_state_class_probe")
    )
    run_dir.mkdir(parents=True, exist_ok=args.run_dir is not None)
    config = load_continuous_stage1_config(args.config, seed=SCENARIO9_SEED)
    policy_rng = np.random.default_rng(args.seed)
    rows: list[dict[str, Any]] = []
    snapshot_id = 0
    for initial_mode in CONTINUOUS_INITIAL_PLACEMENT_MODES:
        for offset in offsets:
            env = make_scenario9_offset_env(
                config,
                offset,
                hbf_mode="fixed_direction_rank_one_communication_repair",
                trajectory_warmup_duration=args.trajectory_warmup_duration,
                initial_placement_mode=initial_mode,
                stale_warmup_steps=args.stale_warmup_steps,
            )
            encoder = PermutationAwareTopStateEncoder(config)
            encoded = encoder.encode(env.get_top_state())
            policy = ContinuousPlacementLayer1Policy(
                config,
                encoded.features.size,
                encoded.fa_embeddings.shape[1],
                position_std=args.position_std,
                position_radius_wavelengths=MEDIUM_RADIUS_WAVELENGTHS,
                position_log_std_min=args.position_log_std_min,
                position_log_std_max=args.position_log_std_max,
                random_seed=args.seed,
            )
            if args.actor_checkpoint is not None:
                policy.load(args.actor_checkpoint)
            layer2_identity = heuristic_layer2_checksum(env.scheduler, config)
            rows.extend(
                evaluate_state_class_snapshot(
                    env,
                    encoder,
                    policy,
                    policy_rng,
                    snapshot_id=snapshot_id,
                    initial_placement_mode=initial_mode,
                    trajectory_offset=offset,
                    layer2_identity=layer2_identity,
                )
            )
            snapshot_id += 1
            _write_csv(run_dir / "initial_placement_probe_results.csv", rows)
            _atomic_write_json(
                run_dir / "initial_placement_probe_progress.json",
                {
                    "completed_snapshots": snapshot_id,
                    "expected_snapshots": len(offsets)
                    * len(CONTINUOUS_INITIAL_PLACEMENT_MODES),
                    "completed_move_comparisons": len(rows),
                },
            )
    summary = summarize_state_class_probe(rows, config)
    summary.update(
        {
            "scenario_seed": SCENARIO9_SEED,
            "trajectory_offsets": list(offsets),
            "initial_placement_modes": list(CONTINUOUS_INITIAL_PLACEMENT_MODES),
            "config_hash": config_hash(config),
            "actor_checkpoint": (
                None if args.actor_checkpoint is None else str(args.actor_checkpoint)
            ),
            "diagnostic_only_not_training_data": True,
            "stale_warmup_steps": int(args.stale_warmup_steps),
        }
    )
    _atomic_write_json(run_dir / "initial_placement_probe_summary.json", summary)
    _atomic_write_text(
        run_dir / "initial_placement_probe_report.txt", _report(summary)
    )
    print(json.dumps(_jsonable(summary), indent=2, sort_keys=True), flush=True)


def evaluate_state_class_snapshot(
    env,
    encoder: PermutationAwareTopStateEncoder,
    policy: ContinuousPlacementLayer1Policy,
    policy_rng: np.random.Generator,
    *,
    snapshot_id: int,
    initial_placement_mode: str,
    trajectory_offset: int,
    layer2_identity: str,
) -> list[dict[str, Any]]:
    config = env.config
    duration = min(config.top_duration_choices)
    snapshot = env.get_full_snapshot()
    snapshot_hash = _snapshot_hash(snapshot)
    current_positions = env.current_positions_meters.copy()
    current_mean = float(np.mean(current_positions))
    soft_policy_outputs = policy.soft_policy_outputs(
        encoder.encode(env.get_top_state())
    )
    stay_action = ContinuousPlacementTopAction(
        True,
        np.zeros((config.num_fa, config.num_active_ports_per_fa)),
        duration,
    )
    stay_result = env.step_top(stay_action)
    stay_row = result_row(
        env,
        stay_result,
        snapshot_id,
        0,
        -1,
        stay_action,
        layer2_identity,
    )
    env.restore_full_snapshot(snapshot)
    candidates = build_state_class_candidates(env, encoder, policy, policy_rng)
    rows = []
    for candidate_id, candidate in enumerate(candidates):
        env.restore_full_snapshot(snapshot)
        restored = env.get_full_snapshot()
        restored_hash = _snapshot_hash(restored)
        action = ContinuousPlacementTopAction(
            False,
            np.asarray(candidate["normalized"], dtype=float),
            duration,
        )
        target_positions = normalized_to_continuous_positions(
            action.target_positions_normalized, config
        )
        validate_continuous_positions(target_positions, config)
        result = env.step_top(action)
        row = result_row(
            env,
            result,
            snapshot_id,
            candidate_id,
            candidate_id,
            action,
            layer2_identity,
        )
        valid = bool(
            restored_hash == snapshot_hash
            and row["queue_conservation"]
            and row["scientifically_valid"]
            and row["frozen_layer2_identity"]
            and abs(float(row["reward_reconciliation_error"])) <= 1.0e-10
        )
        row.update(
            {
                "snapshot_id": int(snapshot_id),
                "initial_placement_mode": initial_placement_mode,
                "trajectory_offset": int(trajectory_offset),
                "candidate_id": int(candidate_id),
                "candidate_type": candidate["candidate_type"],
                "exploration_scale": candidate["exploration_scale"],
                "snapshot_hash": snapshot_hash,
                "restored_snapshot_hash": restored_hash,
                "snapshot_identity": restored_hash == snapshot_hash,
                "comparison_valid": valid,
                "stay_reward": float(stay_result.reward),
                "move_reward": float(result.reward),
                "delta_reward": float(result.reward - stay_result.reward),
                "sensing_contribution_delta": float(
                    row["sensing_reward_term"]
                    - stay_row["sensing_reward_term"]
                ),
                "rate_contribution_delta": float(
                    stay_row["rate_violation_penalty"]
                    - row["rate_violation_penalty"]
                ),
                "queue_contribution_delta": float(
                    stay_row["queue_backlog_penalty"]
                    + stay_row["queue_drop_penalty"]
                    - row["queue_backlog_penalty"]
                    - row["queue_drop_penalty"]
                ),
                "switching_contribution_delta": float(
                    stay_row["switching_time_penalty"]
                    + stay_row["switching_energy_penalty"]
                    - row["switching_time_penalty"]
                    - row["switching_energy_penalty"]
                ),
                "slack_contribution_delta": float(
                    stay_row["slack_penalty"] - row["slack_penalty"]
                ),
                "stay_reward_decomposition": stay_row[
                    "raw_reward_breakdown"
                ],
                "stay_communication_coverage_every_interval": stay_row[
                    "communication_coverage_every_interval"
                ],
                "stay_sensing_coverage_every_interval": stay_row[
                    "sensing_coverage_every_interval"
                ],
                "stay_per_user_rb_counts_by_interval": stay_row[
                    "per_user_rb_counts_by_interval"
                ],
                "stay_per_object_rb_counts_by_interval": stay_row[
                    "per_object_rb_counts_by_interval"
                ],
                "stay_assigned_rho_cs_quantiles": stay_row[
                    "assigned_rho_cs_quantiles"
                ],
                "move_reward_decomposition": row["raw_reward_breakdown"],
                "target_mean_shift_m": float(
                    np.mean(target_positions) - current_mean
                ),
                "maximum_displacement_wavelengths": float(
                    row["maximum_displacement_m"] / config.wavelength
                ),
                "left_clearance_wavelengths": float(
                    np.min(current_positions[:, 0]) / config.wavelength
                ),
                "right_clearance_wavelengths": float(
                    (
                        continuous_track_length_m(config)
                        - np.max(current_positions[:, -1])
                    )
                    / config.wavelength
                ),
                **soft_policy_outputs,
            }
        )
        rows.append(row)
    env.restore_full_snapshot(snapshot)
    return rows


def build_state_class_candidates(
    env,
    encoder: PermutationAwareTopStateEncoder,
    policy: ContinuousPlacementLayer1Policy,
    policy_rng: np.random.Generator,
) -> list[dict[str, Any]]:
    config = env.config
    candidates = []
    for mode in CONTINUOUS_INITIAL_PLACEMENT_MODES:
        target = continuous_initial_placement(mode, config)
        candidates.append(
            {
                "candidate_type": mode,
                "exploration_scale": "deterministic_absolute",
                "normalized": continuous_positions_to_feasible_normalized(
                    target, config
                ),
            }
        )
    encoded = encoder.encode(env.get_top_state())
    greedy = policy.greedy_action(encoded)
    candidates.append(
        {
            "candidate_type": "actor_greedy_nonstay",
            "exploration_scale": "zero_residual_greedy",
            "normalized": greedy.target_positions_normalized,
        }
    )
    original_radius = policy.position_radius_wavelengths
    for label, radius in (
        ("actor_stochastic_small", SMALL_RADIUS_WAVELENGTHS),
        ("actor_stochastic_medium", MEDIUM_RADIUS_WAVELENGTHS),
        ("actor_stochastic_large", LARGE_RADIUS_WAVELENGTHS),
    ):
        policy.position_radius_wavelengths = radius
        sample = policy.sample_action(encoded, policy_rng)
        candidates.append(
            {
                "candidate_type": label,
                "exploration_scale": f"{radius}_wavelengths",
                "exploration_radius_meters": radius * config.wavelength,
                "normalized": sample.action.target_positions_normalized,
            }
        )
    policy.position_radius_wavelengths = original_radius
    track = continuous_track_length_m(config)
    intermediate_row = np.linspace(
        0.25 * track,
        0.75 * track,
        config.num_active_ports_per_fa,
        dtype=float,
    )
    intermediate = np.tile(intermediate_row, (config.num_fa, 1))
    validate_continuous_positions(intermediate, config)
    candidates.append(
        {
            "candidate_type": "intermediate_aperture",
            "exploration_scale": "deterministic_intermediate",
            "normalized": continuous_positions_to_feasible_normalized(
                intermediate, config
            ),
        }
    )
    return candidates


def summarize_state_class_probe(rows: list[dict[str, Any]], config) -> dict[str, Any]:
    tolerance = 1.0e-10
    valid = [row for row in rows if bool(row["comparison_valid"])]
    by_mode: dict[str, Any] = {}
    for mode in CONTINUOUS_INITIAL_PLACEMENT_MODES:
        mode_rows = [row for row in valid if row["initial_placement_mode"] == mode]
        by_mode[mode] = classify_state_class_rows(
            mode_rows, numerical_tolerance=tolerance
        )
    by_candidate = {}
    for candidate_type in sorted({row["candidate_type"] for row in valid}):
        candidate_rows = [
            row for row in valid if row["candidate_type"] == candidate_type
        ]
        values = [float(row["delta_reward"]) for row in candidate_rows]
        by_candidate[candidate_type] = {
            "count": len(values),
            "positive_count": sum(value > tolerance for value in values),
            "mean_delta_reward": float(np.mean(values)),
            "best_delta_reward": float(max(values)),
        }
    compact_positive_counts = {
        mode: by_mode[mode]["positive_move_count"]
        for mode in ("compact_left", "compact_center")
    }
    actor_rows = [
        row
        for row in valid
        if str(row["candidate_type"]).startswith("actor_")
    ]
    greedy_rows = [
        row for row in actor_rows if row["candidate_type"] == "actor_greedy_nonstay"
    ]
    small_rows = [
        row for row in actor_rows if row["candidate_type"] == "actor_stochastic_small"
    ]
    center_rows = [
        row for row in valid if row["initial_placement_mode"] == "compact_center"
    ]
    gate_a = len(valid) == len(rows) and all(
        abs(float(row["reward_reconciliation_error"])) <= tolerance for row in valid
    )
    measured_movement_rich = [
        mode for mode, values in by_mode.items() if values["movement_rich"]
    ]
    measured_stay_favorable = [
        mode for mode, values in by_mode.items() if values["stay_favorable"]
    ]
    gate_b = bool(measured_movement_rich)
    gate_c = bool(measured_stay_favorable)
    actor_positive = any(float(row["delta_reward"]) > tolerance for row in actor_rows)
    greedy_close = bool(greedy_rows) and max(
        float(row["maximum_displacement_wavelengths"]) for row in greedy_rows
    ) <= SMALL_RADIUS_WAVELENGTHS + 1.0e-12
    small_safe = bool(small_rows) and max(
        float(row["maximum_displacement_wavelengths"]) for row in small_rows
    ) <= SMALL_RADIUS_WAVELENGTHS + 1.0e-12
    gate_d = greedy_close and small_safe
    communication_coverage = bool(valid) and all(
        bool(row["communication_coverage_every_interval"])
        and bool(row["stay_communication_coverage_every_interval"])
        for row in valid
    )
    sensing_coverage = bool(valid) and all(
        bool(row["sensing_coverage_every_interval"])
        and bool(row["stay_sensing_coverage_every_interval"])
        for row in valid
    )
    communication_caps = bool(valid) and all(
        bool(row["communication_cap_every_interval"]) for row in valid
    )
    sensing_caps = bool(valid) and all(
        bool(row["sensing_cap_every_interval"]) for row in valid
    )
    orthogonality_threshold_pass = bool(valid) and all(
        float(row["assigned_rho_cs_max"])
        <= max(
            row.get("scheduler_active_correlation_threshold_by_interval", [1.0])
        )
        + tolerance
        for row in valid
    )
    queue_pressure_changes_extra_allocation = any(
        _queue_pressure_extra_rb_evidence(row) for row in valid
    )
    return {
        "recorded_move_comparisons": len(rows),
        "valid_move_comparisons": len(valid),
        "invalid_move_comparisons": len(rows) - len(valid),
        "numerical_tolerance": tolerance,
        "results_by_initial_placement_mode": by_mode,
        "results_by_candidate_type": by_candidate,
        "compact_positive_counts": compact_positive_counts,
        "measured_movement_rich_classes": measured_movement_rich,
        "measured_stay_favorable_classes": measured_stay_favorable,
        "state_class_labels_are_measured_not_named": True,
        "compact_center_has_left_and_right_clearance": bool(center_rows)
        and min(float(row["left_clearance_wavelengths"]) for row in center_rows) > 0.0
        and min(float(row["right_clearance_wavelengths"]) for row in center_rows) > 0.0,
        "small_actor_max_displacement_wavelengths": (
            max(float(row["maximum_displacement_wavelengths"]) for row in small_rows)
            if small_rows
            else None
        ),
        "actor_distribution_positive_count": sum(
            float(row["delta_reward"]) > tolerance for row in actor_rows
        ),
        "greedy_current_centered_close": greedy_close,
        "small_radius_actor_safe": small_safe,
        "all_communication_users_covered": communication_coverage,
        "all_sensing_objects_covered": sensing_coverage,
        "communication_caps_pass": communication_caps,
        "sensing_caps_pass": sensing_caps,
        "assigned_pairs_respect_active_rho_threshold": orthogonality_threshold_pass,
        "queue_pressure_changes_extra_rb_allocation": (
            queue_pressure_changes_extra_allocation
        ),
        "probe_engineering_valid": gate_a,
        "readiness_gate_E_movement_signal": gate_b,
        "readiness_gate_F_stay_signal": gate_c,
        "readiness_gate_G_actor_exploration": gate_d,
        "physical_wavelength_m": float(config.wavelength),
    }


def classify_state_class_rows(
    rows: list[dict[str, Any]], *, numerical_tolerance: float
) -> dict[str, Any]:
    tolerance = float(numerical_tolerance)
    deltas = np.asarray([float(row["delta_reward"]) for row in rows], dtype=float)
    positive_mask = deltas > tolerance
    greedy_rows = [
        row for row in rows if row["candidate_type"] == "actor_greedy_nonstay"
    ]
    small_rows = [
        row for row in rows if row["candidate_type"] == "actor_stochastic_small"
    ]
    actor_local_rows = [
        row
        for row in rows
        if str(row["candidate_type"]).startswith("actor_")
    ]
    greedy_delta = (
        max(float(row["delta_reward"]) for row in greedy_rows)
        if greedy_rows
        else None
    )
    small_deltas = np.asarray(
        [float(row["delta_reward"]) for row in small_rows], dtype=float
    )
    small_positive_fraction = (
        float(np.mean(small_deltas > tolerance)) if small_deltas.size else None
    )
    local_positive = any(
        float(row["delta_reward"]) > tolerance for row in actor_local_rows
    )
    positive_fraction = (
        float(np.mean(positive_mask)) if deltas.size else 0.0
    )
    median_delta = float(median(deltas)) if deltas.size else None
    stay_favorable = bool(
        deltas.size
        and greedy_delta is not None
        and small_positive_fraction is not None
        and positive_fraction <= 0.10
        and median_delta < 0.0
        and greedy_delta <= tolerance
        and small_positive_fraction <= 0.10
    )
    movement_rich = bool(
        np.count_nonzero(positive_mask) >= 2 and local_positive
    )
    summary: dict[str, Any] = {
        "valid_comparisons": int(deltas.size),
        "positive_move_count": int(np.count_nonzero(positive_mask)),
        "positive_move_fraction": positive_fraction,
        "best_delta_reward": float(np.max(deltas)) if deltas.size else None,
        "worst_delta_reward": float(np.min(deltas)) if deltas.size else None,
        "mean_delta_reward": float(np.mean(deltas)) if deltas.size else None,
        "median_delta_reward": median_delta,
        "actor_small_radius_delta": (
            float(np.mean(small_deltas)) if small_deltas.size else None
        ),
        "actor_small_radius_positive_fraction": small_positive_fraction,
        "actor_greedy_delta": greedy_delta,
        "positive_current_centered_actor_candidate": local_positive,
        "positive_results_above_numerical_tolerance": bool(
            np.any(positive_mask)
        ),
        "stay_favorable": stay_favorable,
        "movement_rich": movement_rich,
        "classification_rule": {
            "stay_positive_fraction_max": 0.10,
            "stay_median_strictly_negative": True,
            "stay_actor_greedy_max": tolerance,
            "stay_small_radius_positive_fraction_max": 0.10,
            "movement_positive_candidate_min": 2,
            "movement_requires_positive_actor_or_local_direction": True,
        },
    }
    for field in (
        "sensing_contribution_delta",
        "rate_contribution_delta",
        "queue_contribution_delta",
        "switching_contribution_delta",
    ):
        values = [float(row.get(field, 0.0)) for row in rows]
        summary[f"mean_{field}"] = float(np.mean(values)) if values else None
    return summary


def _queue_pressure_extra_rb_evidence(row: dict[str, Any]) -> bool:
    queues = np.asarray(row["per_user_queue_before_by_interval_bits"], dtype=float)
    counts = np.asarray(row["per_user_rb_counts_by_interval"], dtype=float)
    for queue_row, count_row in zip(queues, counts, strict=True):
        if np.max(queue_row) <= np.min(queue_row):
            continue
        if count_row[int(np.argmax(queue_row))] > count_row[int(np.argmin(queue_row))]:
            return True
    return False


def _report(summary: dict[str, Any]) -> str:
    lines = [
        "Continuous initial-placement state-class probe",
        "",
        f"Valid comparisons: {summary['valid_move_comparisons']} / {summary['recorded_move_comparisons']}",
        f"Probe engineering validity: {summary['probe_engineering_valid']}",
        f"Gate E: {summary['readiness_gate_E_movement_signal']}",
        f"Gate F: {summary['readiness_gate_F_stay_signal']}",
        f"Gate G: {summary['readiness_gate_G_actor_exploration']}",
        f"Communication coverage: {summary['all_communication_users_covered']}",
        f"Sensing coverage: {summary['all_sensing_objects_covered']}",
        "",
        "Results by initial-placement class:",
    ]
    for mode, values in summary["results_by_initial_placement_mode"].items():
        lines.append(f"{mode}: {json.dumps(values, sort_keys=True)}")
    lines.extend(
        [
            "",
            "Probe rows are diagnostic only and are not training transitions.",
            "No generalization claim is made from this Scenario-9 probe.",
        ]
    )
    return "\n".join(lines) + "\n"


def _snapshot_hash(snapshot: dict[str, Any]) -> str:
    return hashlib.sha256(pickle.dumps(snapshot, protocol=5)).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(_jsonable(value), sort_keys=True)
                    if isinstance(value, (dict, list, tuple, np.ndarray))
                    else value
                    for key, value in row.items()
                }
            )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_write_json(path: Path, value: Any) -> None:
    _atomic_write_text(path, json.dumps(_jsonable(value), indent=2, sort_keys=True))


def _atomic_write_text(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


if __name__ == "__main__":
    main()
