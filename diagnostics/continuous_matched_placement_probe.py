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
    normalized_to_continuous_positions,
    validate_continuous_positions,
)
from core.types import ContinuousPlacementTopAction
from policies.continuous_top_policy import ContinuousPlacementLayer1Policy
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    SCENARIO9_SEED,
    load_continuous_stage1_config,
    make_scenario9_offset_env,
)
from train.stage1_common import config_hash, heuristic_layer2_checksum
from train.train_continuous_layer1 import result_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Matched continuous-placement diagnostic for Scenario 9"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONTINUOUS_CONFIG)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--scenario-seed", type=int, default=SCENARIO9_SEED)
    parser.add_argument("--snapshot-offsets", default="0,1,2,3")
    parser.add_argument("--trajectory-warmup-duration", type=int, default=2)
    parser.add_argument("--candidates-per-snapshot", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20202)
    parser.add_argument("--position-std", type=float, default=0.20)
    parser.add_argument("--actor-checkpoint", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if int(args.scenario_seed) != SCENARIO9_SEED:
        raise ValueError("Scenario-9 base seed must remain exactly 20202")
    offsets = tuple(int(item.strip()) for item in args.snapshot_offsets.split(","))
    if len(offsets) != 4 or len(set(offsets)) != 4 or min(offsets) < 0:
        raise ValueError("snapshot-offsets must contain four unique nonnegative values")
    if int(args.candidates_per_snapshot) != 8:
        raise ValueError("the required probe uses exactly eight moves per snapshot")
    run_dir = args.run_dir or (
        Path("runs")
        / "layer1_continuous_16rf"
        / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_matched_probe")
    )
    run_dir.mkdir(parents=True, exist_ok=args.run_dir is not None)
    config = load_continuous_stage1_config(args.config, seed=SCENARIO9_SEED)
    probe_rng = np.random.default_rng(args.seed)
    rows: list[dict[str, Any]] = []
    actor_checksum = None
    for snapshot_id, offset in enumerate(offsets):
        env = make_scenario9_offset_env(
            config,
            offset,
            hbf_mode="fixed_direction_rank_one_communication_repair",
            trajectory_warmup_duration=args.trajectory_warmup_duration,
        )
        encoder = PermutationAwareTopStateEncoder(config)
        encoded = encoder.encode(env.get_top_state())
        policy = ContinuousPlacementLayer1Policy(
            config,
            encoded.features.size,
            encoded.fa_embeddings.shape[1],
            position_std=args.position_std,
            random_seed=args.seed,
        )
        if args.actor_checkpoint is not None:
            policy.load(args.actor_checkpoint)
        if actor_checksum is None:
            actor_checksum = policy.checksum()
        elif actor_checksum != policy.checksum():
            raise RuntimeError("probe policy changed between matched snapshots")
        layer2_identity = heuristic_layer2_checksum(env.scheduler, config)
        snapshot_rows = evaluate_matched_snapshot(
            env,
            encoder,
            policy,
            probe_rng,
            snapshot_id=snapshot_id,
            trajectory_offset=offset,
            layer2_identity=layer2_identity,
        )
        rows.extend(snapshot_rows)
        _write_csv(run_dir / "matched_probe_results.csv", rows)
        _atomic_write_json(
            run_dir / "matched_probe_progress.json",
            {
                "completed_snapshots": snapshot_id + 1,
                "completed_comparisons": len(rows),
                "expected_comparisons": 32,
            },
        )

    summary = summarize_probe(rows, numerical_tolerance=1.0e-10)
    summary.update(
        {
            "scenario_seed": SCENARIO9_SEED,
            "snapshot_offsets": list(offsets),
            "trajectory_warmup_duration": int(args.trajectory_warmup_duration),
            "config_hash": config_hash(config),
            "actor_checksum": actor_checksum,
            "actor_checkpoint": (
                None if args.actor_checkpoint is None else str(args.actor_checkpoint)
            ),
            "candidate_count_per_snapshot": 8,
            "diagnostic_only_not_training_data": True,
        }
    )
    _atomic_write_json(run_dir / "matched_probe_summary.json", summary)
    _atomic_write_text(
        run_dir / "matched_probe_report.txt", _probe_report(summary)
    )
    print(json.dumps(_jsonable(summary), indent=2, sort_keys=True), flush=True)


def evaluate_matched_snapshot(
    env,
    encoder: PermutationAwareTopStateEncoder,
    policy: ContinuousPlacementLayer1Policy,
    policy_rng: np.random.Generator,
    *,
    snapshot_id: int,
    trajectory_offset: int,
    layer2_identity: str,
) -> list[dict[str, Any]]:
    config = env.config
    duration = min(config.top_duration_choices)
    snapshot = env.get_full_snapshot()
    snapshot_hash = _snapshot_hash(snapshot)
    arrival_rng_hash = _value_hash(snapshot["traffic_rng_state"])
    scene_rng_hash = _value_hash(snapshot["scene_rng_state"])
    layer2_state_hash = _value_hash(snapshot["scheduler_state"])
    stay_action = ContinuousPlacementTopAction(
        True,
        np.zeros((config.num_fa, config.num_active_ports_per_fa), dtype=float),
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
    candidates = build_continuous_candidates(env, encoder, policy, policy_rng)
    rows = []
    for candidate_id, candidate in enumerate(candidates):
        env.restore_full_snapshot(snapshot)
        restored = env.get_full_snapshot()
        restored_hash = _snapshot_hash(restored)
        restored_arrival_hash = _value_hash(restored["traffic_rng_state"])
        restored_scene_hash = _value_hash(restored["scene_rng_state"])
        restored_layer2_hash = _value_hash(restored["scheduler_state"])
        action = ContinuousPlacementTopAction(
            stay=False,
            target_positions_normalized=candidate["normalized"],
            duration=duration,
        )
        action.validate(config)
        positions = normalized_to_continuous_positions(
            action.target_positions_normalized, config
        )
        validate_continuous_positions(positions, config)
        move_result = env.step_top(action)
        row = result_row(
            env,
            move_result,
            snapshot_id,
            candidate_id,
            candidate_id,
            action,
            layer2_identity,
        )
        comparison_valid = bool(
            restored_hash == snapshot_hash
            and restored_arrival_hash == arrival_rng_hash
            and restored_scene_hash == scene_rng_hash
            and restored_layer2_hash == layer2_state_hash
            and row["frozen_layer2_identity"]
            and row["queue_conservation"]
            and row["scientifically_valid"]
        )
        row.update(
            {
                "snapshot_id": int(snapshot_id),
                "trajectory_offset": int(trajectory_offset),
                "candidate_id": int(candidate_id),
                "candidate_type": candidate["candidate_type"],
                "candidate_scale": candidate["candidate_scale"],
                "snapshot_hash": snapshot_hash,
                "restored_snapshot_hash": restored_hash,
                "snapshot_identity": restored_hash == snapshot_hash,
                "arrival_rng_start_hash": arrival_rng_hash,
                "scene_rng_start_hash": scene_rng_hash,
                "rng_state_identity": (
                    restored_arrival_hash == arrival_rng_hash
                    and restored_scene_hash == scene_rng_hash
                ),
                "layer2_identity": layer2_identity,
                "layer2_state_identity": restored_layer2_hash == layer2_state_hash,
                "candidate_position_hash": _array_hash(positions),
                "stay_reward": float(stay_result.reward),
                "move_reward": float(move_result.reward),
                "delta_reward": float(move_result.reward - stay_result.reward),
                "stay_reward_decomposition": stay_row["raw_reward_breakdown"],
                "move_reward_decomposition": row["raw_reward_breakdown"],
                "stay_fd_status": stay_row["fd_status"],
                "stay_hbf_status": stay_row["hbf_status"],
                "stay_hbf_power_match_error": stay_row[
                    "hbf_power_match_error"
                ],
                "comparison_valid": comparison_valid,
            }
        )
        rows.append(row)
    env.restore_full_snapshot(snapshot)
    return rows


def build_continuous_candidates(
    env,
    encoder: PermutationAwareTopStateEncoder,
    policy: ContinuousPlacementLayer1Policy,
    policy_rng: np.random.Generator,
) -> list[dict[str, Any]]:
    config = env.config
    positions = env.current_positions_meters
    minimum = config.minimum_port_spacing_wavelengths * config.wavelength
    track = config.fa_length_lambda * config.wavelength
    usable = track - (config.num_active_ports_per_fa - 1) * minimum
    offsets = np.arange(config.num_active_ports_per_fa, dtype=float)[None, :] * minimum
    base = np.clip((positions - offsets) / usable, 0.0, 1.0)
    row_phase = np.arange(config.num_fa, dtype=float)[:, None]
    slot_phase = np.arange(config.num_active_ports_per_fa, dtype=float)[None, :]
    perturbations = [
        (
            "small_wave_a",
            "small",
            base + 0.01 * np.sin(0.31 * row_phase + 0.73 * slot_phase),
        ),
        (
            "small_wave_b",
            "small",
            base + 0.02 * np.cos(0.19 * row_phase - 0.41 * slot_phase),
        ),
        (
            "medium_wave_a",
            "medium",
            base + 0.08 * np.sin(0.11 * row_phase + 0.53 * slot_phase),
        ),
        (
            "medium_wave_b",
            "medium",
            base + 0.15 * np.cos(0.07 * row_phase + 0.29 * slot_phase),
        ),
        (
            "large_seeded_uniform",
            "large",
            policy_rng.uniform(
                0.0,
                1.0,
                size=(config.num_fa, config.num_active_ports_per_fa),
            ),
        ),
        (
            "large_rearrangement",
            "large",
            np.mod(base + 0.47 + 0.09 * np.sin(0.13 * row_phase), 1.0),
        ),
    ]
    candidates = [
        {
            "candidate_type": name,
            "candidate_scale": scale,
            "normalized": np.clip(value, 0.0, 1.0),
        }
        for name, scale, value in perturbations
    ]
    encoded = encoder.encode(env.get_top_state())
    stochastic = policy.sample_action(encoded, policy_rng)
    greedy = policy.greedy_action(encoded)
    candidates.extend(
        [
            {
                "candidate_type": "stochastic_policy_placement",
                "candidate_scale": "policy_stochastic",
                "normalized": stochastic.action.target_positions_normalized,
            },
            {
                "candidate_type": "greedy_policy_placement",
                "candidate_scale": "policy_greedy",
                "normalized": greedy.target_positions_normalized,
            },
        ]
    )
    for candidate in candidates:
        mapped = normalized_to_continuous_positions(candidate["normalized"], config)
        validate_continuous_positions(mapped, config)
    return candidates


def summarize_probe(
    rows: list[dict[str, Any]], *, numerical_tolerance: float
) -> dict[str, Any]:
    valid = [row for row in rows if bool(row["comparison_valid"])]
    invalid = [row for row in rows if not bool(row["comparison_valid"])]
    deltas = [float(row["delta_reward"]) for row in valid]
    positive = [value for value in deltas if value > numerical_tolerance]
    by_scale = {}
    for scale in sorted({str(row["candidate_scale"]) for row in valid}):
        values = [
            float(row["delta_reward"])
            for row in valid
            if row["candidate_scale"] == scale
        ]
        by_scale[scale] = {
            "count": len(values),
            "positive_count": sum(value > numerical_tolerance for value in values),
            "mean_delta_reward": float(np.mean(values)),
            "median_delta_reward": float(median(values)),
            "best_delta_reward": float(max(values)),
        }
    return {
        "expected_comparisons": 32,
        "recorded_comparisons": len(rows),
        "valid_comparisons": len(valid),
        "invalid_comparisons": len(invalid),
        "invalid_results_excluded": bool(invalid),
        "probe_valid": len(rows) == 32 and len(valid) == 32,
        "numerical_tolerance": float(numerical_tolerance),
        "positive_delta_count": len(positive),
        "positive_delta_fraction": float(len(positive) / max(len(valid), 1)),
        "best_delta_reward": float(max(deltas)) if deltas else None,
        "mean_delta_reward": float(np.mean(deltas)) if deltas else None,
        "median_delta_reward": float(median(deltas)) if deltas else None,
        "positive_results_exceed_numerical_tolerance": bool(positive),
        "results_by_scale": by_scale,
        "invalid_candidate_ids": [
            [int(row["snapshot_id"]), int(row["candidate_id"])] for row in invalid
        ],
    }


def _probe_report(summary: dict[str, Any]) -> str:
    lines = [
        "Continuous matched-placement probe",
        "",
        f"Valid comparisons: {summary['valid_comparisons']} / {summary['recorded_comparisons']}",
        f"Positive delta_reward count: {summary['positive_delta_count']}",
        f"Positive fraction: {summary['positive_delta_fraction']:.6f}",
        f"Best delta_reward: {summary['best_delta_reward']}",
        f"Mean delta_reward: {summary['mean_delta_reward']}",
        f"Median delta_reward: {summary['median_delta_reward']}",
        (
            "Positive results exceed numerical tolerance: "
            f"{summary['positive_results_exceed_numerical_tolerance']}"
        ),
        f"Invalid result excluded: {summary['invalid_results_excluded']}",
        "",
        "Results by perturbation scale:",
    ]
    for scale, values in summary["results_by_scale"].items():
        lines.append(f"{scale}: {json.dumps(values, sort_keys=True)}")
    lines.extend(
        [
            "",
            "This is a matched diagnostic, not training data.",
            "No performance or generalization claim is made from this probe.",
        ]
    )
    return "\n".join(lines) + "\n"


def _snapshot_hash(snapshot: dict[str, Any]) -> str:
    return hashlib.sha256(pickle.dumps(snapshot, protocol=5)).hexdigest()


def _value_hash(value: Any) -> str:
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def _array_hash(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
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
