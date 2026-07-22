from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import dataclasses
import hashlib
import json
import os
import pickle
from pathlib import Path
import shutil
import subprocess
import time
import traceback
from datetime import datetime
from typing import Any

import numpy as np

from core.metrics import active_user_qos_metrics
from core.ports import index_to_coordinate
from core.types import TopAction
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.structured_top_action import (
    StructuredTopAction,
    count_changed_active_ports,
    count_changed_fas,
    sample_structured_local_move,
    structured_action_to_top_action,
)
from policies.structured_top_policy import StructuredLayer1Policy
from policies.top_state_encoder import (
    PermutationAwareTopStateEncoder,
    top_observation_normalization_schema,
)
from solvers.hbf_communication_preservation import (
    CANONICAL_HBF_MODES,
    canonical_hbf_algorithm_mode,
)
from train.scheduler_training_utils import write_csv, write_json
from train.stage1_common import (
    DEFAULT_STAGE1_CONFIG,
    ROOT,
    assert_fixed_stage1_config,
    config_hash,
    heuristic_layer2_checksum,
    load_stage1_checkpoint,
    load_stage1_resume_checkpoint,
    load_stage1_config,
    make_stage1_env,
    make_stage1_scenario,
    rollout_scientific_audit,
    save_stage1_checkpoint,
    write_run_config_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Layer 1 with a frozen heuristic Layer 2 and 32-RF grouped TTD"
    )
    parser.add_argument(
        "--phase", choices=["readiness", "smoke", "pilot", "formal", "all"], default="all"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_STAGE1_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "layer1_heuristic_32rf")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--actor-learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--use-hbf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hbf-mode", choices=CANONICAL_HBF_MODES, default=None)
    parser.add_argument("--readiness-scenarios", type=int, default=16)
    parser.add_argument("--readiness-moves", type=int, default=8)
    parser.add_argument("--readiness-workers", type=int, default=3)
    parser.add_argument("--validation-workers", type=int, default=8)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-metadata", type=Path, default=None)
    parser.add_argument("--resume-state", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir or args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        _run_main(args, run_dir)
    except Exception:
        failure_dir = run_dir / "pilot" if args.phase in {"pilot", "all"} else run_dir
        _record_runner_failure(failure_dir, traceback.format_exc())
        traceback.print_exc()
        raise


def _run_main(args: argparse.Namespace, run_dir: Path) -> None:
    if args.use_hbf is not True:
        raise ValueError("Stage 1 requires --use-hbf")
    if args.hbf_mode is None:
        raise ValueError("Stage 1 HBF execution requires --hbf-mode")
    run_dir.mkdir(parents=True, exist_ok=args.run_dir is not None)
    config = load_stage1_config(args.config, seed=args.seed)
    assert_fixed_stage1_config(config)
    _write_initial_artifacts(run_dir, args.config, config)
    verdict = "Stage 1 partial and resumable"

    if args.phase in {"readiness", "all"}:
        readiness = run_movement_readiness(config, args, run_dir)
        if not readiness["readiness_pass"]:
            verdict = "Stage 1 blocked by movement-readiness correctness failure"
            _write_final_report(run_dir, config, verdict, readiness=readiness)
            print(f"[stage1] {verdict}: {run_dir}")
            return
    else:
        readiness = {"readiness_pass": True, "skipped": True}

    if args.phase in {"smoke", "all"}:
        smoke = run_training(
            config,
            args,
            run_dir,
            phase="smoke",
            seed=101,
            episodes=8,
            steps_per_episode=2,
            validation_every=16,
            validation_scenarios=4,
            target_updates=16,
        )
        _copy_csv(smoke["training_csv"], run_dir / "smoke_metrics.csv")
        write_json(run_dir / "smoke_summary.json", smoke)
        if not smoke["phase_pass"]:
            verdict = "Stage 1 blocked by smoke correctness failure"
            _write_final_report(run_dir, config, verdict, readiness=readiness, smoke=smoke)
            return
    else:
        smoke = {"phase_pass": True, "skipped": True}

    if args.phase in {"pilot", "all"}:
        pilot = run_training(
            config,
            args,
            run_dir / "pilot",
            phase="pilot",
            seed=101,
            episodes=50,
            steps_per_episode=4,
            validation_every=25,
            validation_scenarios=16,
            target_updates=200,
        )
        _copy_csv(pilot["training_csv"], run_dir / "pilot_training_metrics.csv")
        _copy_csv(pilot["validation_csv"], run_dir / "pilot_validation_metrics.csv")
        write_json(run_dir / "pilot_summary.json", pilot)
        if pilot["best_checkpoint"]:
            shutil.copy2(
                pilot["best_checkpoint"],
                run_dir / "pilot_best_layer1_checkpoint.npz",
            )
            shutil.copy2(
                pilot["best_checkpoint_metadata"],
                run_dir / "pilot_best_layer1_checkpoint.json",
            )
        if not pilot["phase_pass"]:
            verdict = "Stage 1 blocked by pilot correctness failure"
            _write_final_report(run_dir, config, verdict, readiness=readiness, smoke=smoke, pilot=pilot)
            return
    else:
        pilot = {"phase_pass": True, "skipped": True}

    formal = []
    if args.phase in {"formal", "all"}:
        seconds_per_update = float(pilot.get("seconds_per_update", np.inf))
        estimated_hours = 3.0 * 600.0 * seconds_per_update / 3600.0
        seeds = (101,) if estimated_hours > 12.0 else (101, 202, 303)
        target = 600 if estimated_hours > 12.0 else 1000
        for seed in seeds:
            formal.append(
                run_training(
                    load_stage1_config(args.config, seed=seed),
                    args,
                    run_dir / f"seed_{seed}",
                    phase="formal",
                    seed=seed,
                    episodes=(target + 3) // 4,
                    steps_per_episode=4,
                    validation_every=50,
                    validation_scenarios=32,
                    target_updates=target,
                )
            )
        verdict = "Stage 1 complete" if len(formal) == 3 else "Stage 1 partial and resumable"
        _write_resume_commands(run_dir, args, completed={row["seed"] for row in formal})
    _write_aggregate_artifacts(run_dir, formal)
    _write_final_report(
        run_dir, config, verdict, readiness=readiness, smoke=smoke, pilot=pilot, formal=formal
    )
    print(f"[stage1] {verdict}: {run_dir}")


def run_movement_readiness(
    config, args: argparse.Namespace, run_dir: Path
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    physical_rows: list[dict[str, Any]] = []
    snapshot_rows: list[dict[str, Any]] = []
    scenario_seeds = (101, 202, 303, 404)
    duration = int(config.top_duration_choices[0])
    start = time.perf_counter()
    scenario_indices: Any = range(int(args.readiness_scenarios))
    workers = min(
        max(int(args.readiness_workers), 1), int(args.readiness_scenarios)
    )
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _evaluate_readiness_scenario,
                    config,
                    scenario_index,
                    int(args.readiness_moves),
                    args.hbf_mode,
                ): scenario_index
                for scenario_index in scenario_indices
            }
            completed = 0
            for future in as_completed(futures):
                scenario_rows, scenario_physical, scenario_snapshots = future.result()
                rows.extend(scenario_rows)
                physical_rows.extend(scenario_physical)
                snapshot_rows.extend(scenario_snapshots)
                completed += 1
                print(
                    f"[stage1:readiness] scenario {completed}/"
                    f"{args.readiness_scenarios} completed"
                )
        rows.sort(key=lambda row: (row["scenario"], row["move_index"]))
        physical_rows.sort(key=lambda row: (row["scenario"], row["move_index"]))
        snapshot_rows.sort(key=lambda row: (row["scenario"], row["move_index"]))
        scenario_indices = ()
    for scenario_index in scenario_indices:
        family_seed = scenario_seeds[scenario_index % len(scenario_seeds)]
        scenario_seed = family_seed + 10_000 * (scenario_index // len(scenario_seeds))
        scenario = make_stage1_scenario(config, scenario_seed)
        scheduler = HeuristicCSIAwareScheduler(config)
        scheduler_before = heuristic_layer2_checksum(scheduler, config)
        env = make_stage1_env(
            config, scenario, hbf_mode=args.hbf_mode, scheduler=scheduler
        )
        snapshot = env.get_full_snapshot()
        snapshot_hash = _snapshot_hash(snapshot)
        previous = env.previous_indices.copy()
        stay_action = TopAction(previous.copy(), duration)
        env.restore_full_snapshot(snapshot)
        restored_hash = _snapshot_hash(env.get_full_snapshot())
        stay = env.step_top(stay_action)
        stay_audit = rollout_scientific_audit(env)
        stay_hashes = _physical_hashes(env, previous)
        rng = np.random.default_rng(scenario_seed + 777)
        for move_index in range(int(args.readiness_moves)):
            structured = sample_structured_local_move(
                previous, config, rng, force_move=True, duration=duration
            )
            move_action = structured_action_to_top_action(previous, structured, config)
            env.restore_full_snapshot(snapshot)
            move_restored_hash = _snapshot_hash(env.get_full_snapshot())
            move = env.step_top(move_action)
            audit = rollout_scientific_audit(env)
            move_hashes = _physical_hashes(env, move_action.port_indices)
            changed_active = sum(
                count_changed_active_ports(previous[fa], move_action.port_indices[fa])
                for fa in range(config.num_fa)
            )
            row = {
                "scenario": scenario_index,
                "scenario_seed": scenario_seed,
                "move_index": move_index,
                "duration": duration,
                "delta_top_reward": float(move.reward - stay.reward),
                "delta_isac_utility": float(
                    _isac_utility_from_breakdown(move.reward_breakdown)
                    - _isac_utility_from_breakdown(stay.reward_breakdown)
                ),
                "delta_sensing": float(move.sensing_avg - stay.sensing_avg),
                "delta_rate_violation": float(
                    _cycle_qos(move, config)["qos_violation"]
                    - _cycle_qos(stay, config)["qos_violation"]
                ),
                "delta_queue_end": float(np.sum(move.queue_lengths) - np.sum(stay.queue_lengths)),
                "switching_time": float(move.tau_sw),
                "switching_energy": float(move.e_sw),
                "moved_fa_count": count_changed_fas(previous, move_action.port_indices),
                "changed_active_port_count": changed_active,
                **audit,
            }
            rows.append(row)
            snapshot_rows.append(
                {
                    "scenario": scenario_index,
                    "move_index": move_index,
                    "base_snapshot_hash": snapshot_hash,
                    "stay_restore_hash": restored_hash,
                    "move_restore_hash": move_restored_hash,
                    "byte_identical": snapshot_hash == restored_hash == move_restored_hash,
                    "stay_arrivals_hash": _hash_array(stay.queue_arrivals),
                    "move_arrivals_hash": _hash_array(move.queue_arrivals),
                    # Movement can add switching intervals and therefore extra arrival
                    # draws. Snapshot identity proves both branches start from the same
                    # RNG state; aggregate arrivals are retained above as an audit value.
                    "arrival_rng_start_match": snapshot_hash
                    == restored_hash
                    == move_restored_hash,
                }
            )
            physical_rows.append(
                {
                    "scenario": scenario_index,
                    "move_index": move_index,
                    "ports_changed": not np.array_equal(previous, move_action.port_indices),
                    "coordinates_changed": stay_hashes["coordinates"] != move_hashes["coordinates"],
                    "channel_changed": stay_hashes["channel"] != move_hashes["channel"],
                    "fd_target_or_metrics_changed": stay_hashes["fd"] != move_hashes["fd"],
                    "hbf_or_metrics_changed": stay_hashes["hbf"] != move_hashes["hbf"],
                }
            )
        if heuristic_layer2_checksum(scheduler, config) != scheduler_before:
            raise RuntimeError("heuristic Layer 2 changed during readiness diagnostic")
        if not stay_audit["scientifically_valid"]:
            raise RuntimeError("stay baseline failed scientific validity")
        print(f"[stage1:readiness] scenario {scenario_index + 1}/{args.readiness_scenarios}")
    write_csv(run_dir / "port_movement_readiness.csv", rows)
    write_csv(run_dir / "port_movement_physical_hash_audit.csv", physical_rows)
    write_csv(run_dir / "paired_snapshot_audit.csv", snapshot_rows)
    best = [
        max((row for row in rows if row["scenario"] == idx), key=lambda row: row["delta_top_reward"])
        for idx in range(int(args.readiness_scenarios))
    ]
    advantages = np.asarray([row["delta_top_reward"] for row in best])
    summary = {
        "scenarios": int(args.readiness_scenarios),
        "moves_per_scenario": int(args.readiness_moves),
        "positive_best_move_scenarios": int(np.sum(advantages > 1.0e-5)),
        "best_nonstay_advantage_mean": float(np.mean(advantages)),
        "best_nonstay_advantage_std": float(np.std(advantages)),
        "snapshot_identity_pass": all(row["byte_identical"] for row in snapshot_rows),
        "arrival_rng_start_pass": all(
            row["arrival_rng_start_match"] for row in snapshot_rows
        ),
        "physical_change_pass": all(
            row["ports_changed"]
            and row["coordinates_changed"]
            and row["channel_changed"]
            and (row["fd_target_or_metrics_changed"] or row["hbf_or_metrics_changed"])
            for row in physical_rows
        ),
        "scientific_validity_rate": float(np.mean([row["scientifically_valid"] for row in rows])),
        "runtime_seconds": time.perf_counter() - start,
    }
    summary["readiness_pass"] = bool(
        summary["positive_best_move_scenarios"] >= 2
        and summary["best_nonstay_advantage_std"] > 1.0e-12
        and summary["snapshot_identity_pass"]
        and summary["arrival_rng_start_pass"]
        and summary["physical_change_pass"]
        and summary["scientific_validity_rate"] == 1.0
    )
    write_json(run_dir / "port_movement_readiness_summary.json", summary)
    return summary


def _evaluate_readiness_scenario(
    config, scenario_index: int, readiness_moves: int, hbf_mode: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    scenario_seeds = (101, 202, 303, 404)
    family_seed = scenario_seeds[scenario_index % len(scenario_seeds)]
    scenario_seed = family_seed + 10_000 * (scenario_index // len(scenario_seeds))
    duration = int(config.top_duration_choices[0])
    scenario = make_stage1_scenario(config, scenario_seed)
    scheduler = HeuristicCSIAwareScheduler(config)
    scheduler_before = heuristic_layer2_checksum(scheduler, config)
    env = make_stage1_env(
        config, scenario, hbf_mode=hbf_mode, scheduler=scheduler
    )
    snapshot = env.get_full_snapshot()
    snapshot_hash = _snapshot_hash(snapshot)
    previous = env.previous_indices.copy()
    env.restore_full_snapshot(snapshot)
    restored_hash = _snapshot_hash(env.get_full_snapshot())
    stay = env.step_top(TopAction(previous.copy(), duration))
    stay_audit = rollout_scientific_audit(env)
    stay_hashes = _physical_hashes(env, previous)
    rows: list[dict[str, Any]] = []
    physical_rows: list[dict[str, Any]] = []
    snapshot_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(scenario_seed + 777)
    for move_index in range(readiness_moves):
        structured = sample_structured_local_move(
            previous, config, rng, force_move=True, duration=duration
        )
        move_action = structured_action_to_top_action(previous, structured, config)
        env.restore_full_snapshot(snapshot)
        move_restored_hash = _snapshot_hash(env.get_full_snapshot())
        move = env.step_top(move_action)
        audit = rollout_scientific_audit(env)
        move_hashes = _physical_hashes(env, move_action.port_indices)
        changed_active = sum(
            count_changed_active_ports(previous[fa], move_action.port_indices[fa])
            for fa in range(config.num_fa)
        )
        rows.append(
            {
                "scenario": scenario_index,
                "scenario_seed": scenario_seed,
                "move_index": move_index,
                "duration": duration,
                "delta_top_reward": float(move.reward - stay.reward),
                "delta_isac_utility": float(
                    _isac_utility_from_breakdown(move.reward_breakdown)
                    - _isac_utility_from_breakdown(stay.reward_breakdown)
                ),
                "delta_sensing": float(move.sensing_avg - stay.sensing_avg),
                "delta_rate_violation": float(
                    _cycle_qos(move, config)["qos_violation"]
                    - _cycle_qos(stay, config)["qos_violation"]
                ),
                "delta_queue_end": float(
                    np.sum(move.queue_lengths) - np.sum(stay.queue_lengths)
                ),
                "switching_time": float(move.tau_sw),
                "switching_energy": float(move.e_sw),
                "moved_fa_count": count_changed_fas(
                    previous, move_action.port_indices
                ),
                "changed_active_port_count": changed_active,
                **audit,
            }
        )
        snapshot_rows.append(
            {
                "scenario": scenario_index,
                "move_index": move_index,
                "base_snapshot_hash": snapshot_hash,
                "stay_restore_hash": restored_hash,
                "move_restore_hash": move_restored_hash,
                "byte_identical": snapshot_hash == restored_hash == move_restored_hash,
                "stay_arrivals_hash": _hash_array(stay.queue_arrivals),
                "move_arrivals_hash": _hash_array(move.queue_arrivals),
                "arrival_rng_start_match": snapshot_hash
                == restored_hash
                == move_restored_hash,
            }
        )
        physical_rows.append(
            {
                "scenario": scenario_index,
                "move_index": move_index,
                "ports_changed": not np.array_equal(
                    previous, move_action.port_indices
                ),
                "coordinates_changed": stay_hashes["coordinates"]
                != move_hashes["coordinates"],
                "channel_changed": stay_hashes["channel"] != move_hashes["channel"],
                "fd_target_or_metrics_changed": stay_hashes["fd"]
                != move_hashes["fd"],
                "hbf_or_metrics_changed": stay_hashes["hbf"]
                != move_hashes["hbf"],
            }
        )
    if heuristic_layer2_checksum(scheduler, config) != scheduler_before:
        raise RuntimeError("heuristic Layer 2 changed during readiness diagnostic")
    if not stay_audit["scientifically_valid"]:
        raise RuntimeError("stay baseline failed scientific validity")
    return rows, physical_rows, snapshot_rows


def run_training(
    config,
    args: argparse.Namespace,
    run_dir: Path,
    *,
    phase: str,
    seed: int,
    episodes: int,
    steps_per_episode: int,
    validation_every: int,
    validation_scenarios: int,
    target_updates: int,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    training_csv = run_dir / "training_metrics.csv"
    validation_csv = run_dir / "validation_metrics.csv"
    checkpoint_dir = run_dir / "checkpoints"
    status_path = run_dir / "pilot_status.json"
    process_start = datetime.now().astimezone().isoformat()
    _atomic_write_text(run_dir / "pilot.pid", f"{os.getpid()}\n")
    rng = np.random.default_rng(seed)
    probe_scheduler = HeuristicCSIAwareScheduler(config)
    scheduler_checksum = heuristic_layer2_checksum(probe_scheduler, config)
    probe_env = make_stage1_env(
        config,
        make_stage1_scenario(config, seed),
        hbf_mode=args.hbf_mode,
        scheduler=probe_scheduler,
    )
    encoder = PermutationAwareTopStateEncoder(config)
    input_dim = encoder.encode(probe_env.get_top_state()).features.size
    policy = StructuredLayer1Policy(
        config, input_dim, hidden_dim=args.hidden_dim, random_seed=seed
    )
    initial_checksum = policy.checksum()
    train_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    best_validation = -np.inf
    best_paths: tuple[Path, Path] | None = None
    best_checkpoint_update: int | None = None
    update_count = 0
    start_episode = 0
    start_slow_step = 0
    continuation_state: dict[str, Any] | None = None
    resume_checkpoint = getattr(args, "resume_checkpoint", None)
    resume_metadata = getattr(args, "resume_metadata", None)
    resume_state = getattr(args, "resume_state", None)
    if resume_checkpoint is not None:
        resume_checkpoint = Path(resume_checkpoint)
        metadata_path = (
            Path(resume_metadata)
            if resume_metadata is not None
            else resume_checkpoint.with_suffix(".json")
        )
        metadata, saved_state, _ = load_stage1_resume_checkpoint(
            resume_checkpoint,
            metadata_path,
            policy,
            config,
            scheduler_checksum,
            state_path=None if resume_state is None else Path(resume_state),
        )
        _validate_resume_contract(
            saved_state,
            phase=phase,
            seed=seed,
            episodes=episodes,
            steps_per_episode=steps_per_episode,
            target_updates=target_updates,
            validation_every=validation_every,
            validation_scenarios=validation_scenarios,
            hbf_mode=args.hbf_mode,
        )
        update_count = int(saved_state["global_update_count"])
        start_episode = int(saved_state["next_episode_index"])
        start_slow_step = int(saved_state["next_slow_step_index"])
        continuation_state = saved_state.get("environment_continuation_state")
        best_validation = float(metadata["best_validation_score"])
        best_checkpoint_update = saved_state.get("best_checkpoint_update")
        if best_checkpoint_update is not None:
            best_paths = _checkpoint_paths(checkpoint_dir, int(best_checkpoint_update))
        rng.bit_generator.state = metadata["rng_state"]
        train_rows = list(saved_state["training_rows"])
        validation_rows = list(saved_state["validation_rows"])
        _validate_resume_position(
            update_count,
            start_episode,
            start_slow_step,
            episodes,
            steps_per_episode,
            target_updates,
            continuation_state,
        )
        _reconcile_csv(training_csv, train_rows, "update")
        _reconcile_csv(validation_csv, validation_rows, "update")
    elif resume_metadata is not None or resume_state is not None:
        raise ValueError("--resume-metadata/--resume-state require --resume-checkpoint")
    else:
        existing = [
            path
            for path in (training_csv, validation_csv)
            if path.exists() and path.stat().st_size > 0
        ]
        existing.extend(checkpoint_dir.glob("layer1_update_*.json"))
        if existing:
            raise FileExistsError(
                "refusing to overwrite an existing Stage-1 run without --resume-checkpoint: "
                f"{existing[0]}"
            )
    if update_count >= target_updates:
        raise ValueError(
            f"checkpoint update {update_count} already reached target {target_updates}"
        )
    started = time.perf_counter()
    _write_pilot_status(
        status_path,
        process_id=os.getpid(),
        start_time=process_start,
        last_completed_update=update_count,
        target_update=target_updates,
        current_episode=start_episode,
        current_slow_step=start_slow_step,
        latest_checkpoint=str(resume_checkpoint or ""),
        config_hash_value=config_hash(config),
        current_state="running",
    )
    env = None
    scheduler = None
    scheduler_before = None
    active_episode = None
    for episode, slow_step, expected_update in _remaining_training_positions(
        episodes,
        steps_per_episode,
        target_updates,
        start_episode=start_episode,
        start_slow_step=start_slow_step,
        completed_updates=update_count,
    ):
        if active_episode != episode:
            scheduler = HeuristicCSIAwareScheduler(config)
            scheduler_before = heuristic_layer2_checksum(scheduler, config)
            env = make_stage1_env(
                config,
                make_stage1_scenario(config, seed + episode),
                hbf_mode=args.hbf_mode,
                scheduler=scheduler,
            )
            if episode == start_episode and slow_step == start_slow_step:
                if continuation_state is not None:
                    env.restore_continuation_state(continuation_state)
                continuation_state = None
            active_episode = episode
        if env is None or scheduler is None or scheduler_before is None:
            raise RuntimeError("Stage-1 episode environment was not initialized")
        features = encoder.encode(env.get_top_state()).features
        previous = env.previous_indices.copy()
        move_probability = _move_exploration(update_count, target_updates, phase)
        entropy_coef = _entropy_coefficient(update_count, target_updates, phase)
        sample = policy.sample_action(
            features,
            previous,
            rng,
            move_exploration_probability=move_probability,
        )
        action = structured_action_to_top_action(previous, sample.action, config)
        snapshot = env.get_full_snapshot()
        env.restore_full_snapshot(snapshot)
        stay = env.step_top(TopAction(previous.copy(), action.duration))
        env.restore_full_snapshot(snapshot)
        actual = env.step_top(action)
        audit = rollout_scientific_audit(env)
        advantage = float(actual.reward - stay.reward)
        gradient_norm = policy.reinforce_update(
            features,
            previous,
            sample,
            advantage,
            learning_rate=args.actor_learning_rate,
            entropy_coef=entropy_coef,
            grad_clip=args.gradient_clip,
        )
        update_count += 1
        if update_count != expected_update:
            raise RuntimeError("Stage-1 global update counter drifted")
        training_row = _training_row(
            update_count,
            episode,
            sample,
            previous,
            action,
            actual,
            stay,
            advantage,
            gradient_norm,
            move_probability,
            entropy_coef,
            audit,
            env,
        )
        train_rows.append(training_row)
        new_best = False
        validation_row = None
        if update_count % validation_every == 0 or update_count == target_updates:
            validation_row = matched_validation(
                config,
                policy,
                encoder,
                seed + 50_000,
                validation_scenarios,
                workers=getattr(args, "validation_workers", 1),
                hbf_mode=args.hbf_mode,
            )
            validation_row["update"] = update_count
            validation_rows.append(validation_row)
            if validation_row["trained_mean_top_reward"] > best_validation:
                best_validation = validation_row["trained_mean_top_reward"]
                new_best = True
                best_checkpoint_update = update_count
        if heuristic_layer2_checksum(scheduler, config) != scheduler_before:
            raise RuntimeError("heuristic Layer 2 changed during Stage-1 training")
        next_episode, next_slow_step = _next_training_position(
            episode, slow_step, steps_per_episode
        )
        environment_state = (
            env.get_continuation_state()
            if next_slow_step > 0 and update_count < target_updates
            else None
        )
        training_state = {
            "schema_version": "stage1_training_continuation_v1",
            "global_update_count": update_count,
            "next_episode_index": next_episode,
            "next_slow_step_index": next_slow_step,
            "exploration_schedule_position": update_count,
            "entropy_schedule_position": update_count,
            "validation_schedule_position": _next_validation_update(
                update_count, validation_every, target_updates
            ),
            "rng_state": json.loads(json.dumps(rng.bit_generator.state)),
            "environment_continuation_state": environment_state,
            "hbf_runtime_metadata": env._hbf_runtime_metadata(),
            "training_rows": train_rows,
            "validation_rows": validation_rows,
            "best_checkpoint_update": best_checkpoint_update,
            "phase": phase,
            "seed": seed,
            "episodes": episodes,
            "steps_per_episode": steps_per_episode,
            "target_updates": target_updates,
            "validation_every": validation_every,
            "validation_scenarios": validation_scenarios,
        }
        latest_paths = save_stage1_checkpoint(
            checkpoint_dir,
            policy,
            config,
            Path(args.config),
            rng,
            seed=seed,
            update_count=update_count,
            best_validation_score=best_validation
            if np.isfinite(best_validation)
            else -1.0e300,
            scheduler_checksum=scheduler_checksum,
            training_state=training_state,
        )
        if new_best:
            best_paths = latest_paths
        _append_csv_row(training_csv, training_row)
        if validation_row is not None:
            _append_csv_row(validation_csv, validation_row)
        _write_pilot_status(
            status_path,
            process_id=os.getpid(),
            start_time=process_start,
            last_completed_update=update_count,
            target_update=target_updates,
            current_episode=next_episode,
            current_slow_step=next_slow_step,
            latest_checkpoint=str(latest_paths[0].resolve()),
            config_hash_value=config_hash(config),
            current_state="running" if update_count < target_updates else "completed",
        )
        print(
            f"[stage1:{phase}] seed={seed} update={update_count}/{target_updates}",
            flush=True,
        )
    if update_count != target_updates:
        raise RuntimeError(
            f"Stage-1 loop exhausted at update {update_count}, expected {target_updates}"
        )
    elapsed = time.perf_counter() - started
    checkpoint_reload_pass = False
    if best_paths is not None:
        probe_features = encoder.encode(probe_env.get_top_state()).features
        expected = StructuredLayer1Policy(
            config, input_dim, hidden_dim=args.hidden_dim, random_seed=seed + 998
        )
        load_stage1_checkpoint(best_paths[0], best_paths[1], expected, config, scheduler_checksum)
        expected_logits = expected.forward(probe_features)
        expected_greedy = structured_action_to_top_action(
            probe_env.previous_indices,
            expected.greedy_action(probe_features, probe_env.previous_indices),
            config,
        )
        reloaded = StructuredLayer1Policy(
            config, input_dim, hidden_dim=args.hidden_dim, random_seed=seed + 999
        )
        load_stage1_checkpoint(best_paths[0], best_paths[1], reloaded, config, scheduler_checksum)
        actual_logits = reloaded.forward(probe_features)
        actual_greedy = structured_action_to_top_action(
            probe_env.previous_indices,
            reloaded.greedy_action(probe_features, probe_env.previous_indices),
            config,
        )
        checkpoint_reload_pass = bool(
            reloaded.checksum()
            == json.loads(best_paths[1].read_text(encoding="utf-8"))["policy_checksum"]
            and all(
                np.array_equal(getattr(expected_logits, name), getattr(actual_logits, name))
                for name in (
                    "gate_logits",
                    "fa_logits",
                    "slot_logits",
                    "delta_logits",
                    "duration_logits",
                )
            )
            and np.array_equal(expected_greedy.port_indices, actual_greedy.port_indices)
            and expected_greedy.duration == actual_greedy.duration
        )
    moves = [row["move_gate"] for row in train_rows]
    validity = [row["scientifically_valid"] for row in train_rows]
    phase_pass = bool(
        train_rows
        and policy.checksum() != initial_checksum
        and all(np.isfinite(row["top_reward"]) and np.isfinite(row["gradient_norm"]) for row in train_rows)
        and all(validity)
        and checkpoint_reload_pass
        and (phase != "smoke" or (any(moves) and not all(moves)))
    )
    summary = {
        "phase": phase,
        "seed": seed,
        "updates": update_count,
        "phase_pass": phase_pass,
        "seconds": elapsed,
        "seconds_per_update": elapsed / max(update_count, 1),
        "move_probability_executed": float(np.mean(moves)) if moves else np.nan,
        "scientific_validity_rate": float(np.mean(validity)) if validity else 0.0,
        "heuristic_layer2_checksum_before_after_equal": True,
        "checkpoint_reload_pass": checkpoint_reload_pass,
        "best_validation_score": best_validation,
        "best_checkpoint": "" if best_paths is None else str(best_paths[0]),
        "best_checkpoint_metadata": "" if best_paths is None else str(best_paths[1]),
        "training_csv": str(training_csv),
        "validation_csv": str(validation_csv),
    }
    write_json(run_dir / "summary.json", summary)
    return summary


def _remaining_training_positions(
    episodes: int,
    steps_per_episode: int,
    target_updates: int,
    *,
    start_episode: int = 0,
    start_slow_step: int = 0,
    completed_updates: int = 0,
):
    update = int(completed_updates)
    for episode in range(int(start_episode), int(episodes)):
        first_step = int(start_slow_step) if episode == int(start_episode) else 0
        for slow_step in range(first_step, int(steps_per_episode)):
            if update >= int(target_updates):
                return
            update += 1
            yield episode, slow_step, update


def _next_training_position(
    episode: int, slow_step: int, steps_per_episode: int
) -> tuple[int, int]:
    next_slow_step = int(slow_step) + 1
    if next_slow_step >= int(steps_per_episode):
        return int(episode) + 1, 0
    return int(episode), next_slow_step


def _next_validation_update(
    completed_updates: int, validation_every: int, target_updates: int
) -> int:
    next_periodic = (
        (int(completed_updates) // int(validation_every)) + 1
    ) * int(validation_every)
    return min(next_periodic, int(target_updates))


def _validate_resume_position(
    update_count: int,
    episode: int,
    slow_step: int,
    episodes: int,
    steps_per_episode: int,
    target_updates: int,
    continuation_state: dict[str, Any] | None,
) -> None:
    expected_update = int(episode) * int(steps_per_episode) + int(slow_step)
    failures = {}
    if update_count != expected_update:
        failures["position"] = (update_count, expected_update)
    if not (0 <= episode <= episodes):
        failures["episode"] = episode
    if not (0 <= slow_step < steps_per_episode):
        failures["slow_step"] = slow_step
    if not (0 <= update_count < target_updates):
        failures["update_count"] = update_count
    if (slow_step > 0) != (continuation_state is not None):
        failures["environment_continuation_state"] = (
            "present" if continuation_state is not None else "missing"
        )
    if failures:
        raise ValueError(f"incompatible Stage-1 resume position: {failures}")


def _validate_resume_contract(
    state: dict[str, Any],
    *,
    phase: str,
    seed: int,
    episodes: int,
    steps_per_episode: int,
    target_updates: int,
    validation_every: int,
    validation_scenarios: int,
    hbf_mode: str,
) -> None:
    expected = {
        "schema_version": "stage1_training_continuation_v1",
        "phase": phase,
        "seed": int(seed),
        "episodes": int(episodes),
        "steps_per_episode": int(steps_per_episode),
        "target_updates": int(target_updates),
        "validation_every": int(validation_every),
        "validation_scenarios": int(validation_scenarios),
    }
    mismatches = {
        key: (state.get(key), value)
        for key, value in expected.items()
        if state.get(key) != value
    }
    saved_hbf = dict(state.get("hbf_runtime_metadata", {}))
    saved_mode = saved_hbf.get("canonical_hbf_algorithm_mode") or saved_hbf.get(
        "persisted_hbf_mode"
    )
    if saved_mode and canonical_hbf_algorithm_mode(str(saved_mode)) != (
        canonical_hbf_algorithm_mode(hbf_mode)
    ):
        mismatches["canonical_hbf_algorithm_mode"] = (saved_mode, hbf_mode)
    update_count = int(state.get("global_update_count", -1))
    expected_validation = _next_validation_update(
        update_count, validation_every, target_updates
    )
    if state.get("validation_schedule_position") != expected_validation:
        mismatches["validation_schedule_position"] = (
            state.get("validation_schedule_position"),
            expected_validation,
        )
    training_updates = [int(row["update"]) for row in state.get("training_rows", [])]
    if training_updates != list(range(1, update_count + 1)):
        mismatches["training_rows"] = (training_updates, f"1..{update_count}")
    validation_updates = [
        int(row["update"]) for row in state.get("validation_rows", [])
    ]
    expected_validation_updates = [
        update
        for update in range(1, update_count + 1)
        if update % validation_every == 0 or update == target_updates
    ]
    if validation_updates != expected_validation_updates:
        mismatches["validation_rows"] = (
            validation_updates,
            expected_validation_updates,
        )
    if mismatches:
        raise ValueError(f"incompatible Stage-1 training contract: {mismatches}")


def _checkpoint_paths(directory: Path, update: int) -> tuple[Path, Path]:
    model = directory / f"layer1_update_{int(update):05d}.npz"
    metadata = directory / f"layer1_update_{int(update):05d}.json"
    if not model.is_file() or not metadata.is_file():
        raise ValueError(f"best Stage-1 checkpoint is missing for update {update}")
    return model, metadata


def _append_csv_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    has_content = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not has_content:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def _reconcile_csv(
    path: Path, saved_rows: list[dict[str, Any]], key: str
) -> None:
    saved_ids = [int(row[key]) for row in saved_rows]
    if len(saved_ids) != len(set(saved_ids)):
        raise ValueError(f"resume state contains duplicate {key} rows")
    existing_ids: list[int] = []
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8") as handle:
            existing_ids = [int(row[key]) for row in csv.DictReader(handle)]
    if len(existing_ids) != len(set(existing_ids)):
        raise ValueError(f"existing CSV contains duplicate {key} rows: {path}")
    if existing_ids != saved_ids[: len(existing_ids)]:
        raise ValueError(f"existing CSV is not a prefix of the resume state: {path}")
    if len(existing_ids) > len(saved_ids):
        raise ValueError(f"existing CSV is ahead of the resume checkpoint: {path}")
    for row in saved_rows[len(existing_ids) :]:
        _append_csv_row(path, row)


def _write_pilot_status(
    path: Path,
    *,
    process_id: int,
    start_time: str,
    last_completed_update: int,
    target_update: int,
    current_episode: int,
    current_slow_step: int,
    latest_checkpoint: str,
    config_hash_value: str,
    current_state: str,
) -> None:
    _atomic_write_json(
        path,
        {
            "process_id": int(process_id),
            "start_time": start_time,
            "last_completed_update": int(last_completed_update),
            "target_update": int(target_update),
            "current_episode": int(current_episode),
            "current_slow_step": int(current_slow_step),
            "latest_checkpoint": latest_checkpoint,
            "config_hash": config_hash_value,
            "last_metric_timestamp": datetime.now().astimezone().isoformat(),
            "current_state": current_state,
        },
    )


def _record_runner_failure(run_dir: Path, formatted_traceback: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(run_dir / "pilot_traceback.log", formatted_traceback)
    status_path = run_dir / "pilot_status.json"
    status: dict[str, Any] = {}
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            status = {}
    status.update(
        {
            "process_id": os.getpid(),
            "current_state": "failed",
            "failure_timestamp": datetime.now().astimezone().isoformat(),
            "traceback_file": str((run_dir / "pilot_traceback.log").resolve()),
        }
    )
    _atomic_write_json(status_path, status)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2))


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def matched_validation(
    config,
    policy,
    encoder,
    seed: int,
    count: int,
    *,
    workers: int = 1,
    hbf_mode: str,
) -> dict[str, Any]:
    del encoder
    scenario_rows: dict[int, list[dict[str, Any]]] = {}
    worker_count = min(max(int(workers), 1), max(int(count), 1))
    if worker_count == 1:
        for scenario_idx in range(count):
            scenario_rows[scenario_idx] = _evaluate_matched_validation_scenario(
                config, policy, seed, scenario_idx, hbf_mode
            )
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    _evaluate_matched_validation_scenario,
                    config,
                    policy,
                    seed,
                    scenario_idx,
                    hbf_mode,
                ): scenario_idx
                for scenario_idx in range(count)
            }
            for future in as_completed(futures):
                scenario_rows[futures[future]] = future.result()
    rows = [
        row
        for scenario_idx in range(count)
        for row in scenario_rows[scenario_idx]
    ]
    out: dict[str, Any] = {"matched_scenarios": count}
    for method in ("stay", "random", "trained"):
        group = [row for row in rows if row["method"] == method]
        for key in group[0]:
            if key == "method":
                continue
            out[f"{method}_mean_{key}"] = float(np.mean([row[key] for row in group]))
    out["trained_mean_top_reward"] = out["trained_mean_reward"]
    return out


def _evaluate_matched_validation_scenario(
    config, policy, seed: int, scenario_idx: int, hbf_mode: str
) -> list[dict[str, Any]]:
    scenario = make_stage1_scenario(config, seed + scenario_idx)
    base = make_stage1_env(config, scenario, hbf_mode=hbf_mode)
    snapshot = base.get_full_snapshot()
    encoder = PermutationAwareTopStateEncoder(config)
    features = encoder.encode(base.get_top_state()).features
    trained_structured = policy.greedy_action(features, base.previous_indices)
    trained_action = structured_action_to_top_action(
        base.previous_indices, trained_structured, config
    )
    duration = trained_action.duration
    rng = np.random.default_rng(seed + scenario_idx + 99_000)
    random_structured = sample_structured_local_move(
        base.previous_indices, config, rng, force_move=True, duration=duration
    )
    methods = {
        "stay": TopAction(base.previous_indices.copy(), duration),
        "random": structured_action_to_top_action(
            base.previous_indices, random_structured, config
        ),
        "trained": trained_action,
    }
    rows = []
    for method, action in methods.items():
        base.restore_full_snapshot(snapshot)
        result = base.step_top(action)
        audit = rollout_scientific_audit(base)
        qos = _cycle_qos(result, config)
        rows.append(
            {
                "method": method,
                "reward": float(result.reward),
                "sensing": float(result.sensing_avg),
                "rate_mean": float(np.mean(result.rate_avg)),
                "rate_median": float(np.median(result.rate_avg)),
                "rate_p10": float(np.quantile(result.rate_avg, 0.10)),
                "rate_min": float(np.min(result.rate_avg)),
                "rate_mean_active": qos["rate_mean_active"],
                "rate_median_active": qos["rate_median_active"],
                "active_qos_satisfaction": qos["active_qos_satisfaction"],
                "qos_satisfaction": qos["active_qos_satisfaction"],
                "service_coverage": qos["service_coverage"],
                "scheduled_user_count": qos["scheduled_user_count"],
                "all_user_rate_coverage": qos["all_user_rate_coverage"],
                "active_qos_violation": qos["qos_violation"],
                "rate_violation_sum": qos["qos_violation"],
                "queue_mean": float(np.mean(result.queue_lengths)),
                "queue_p95": float(np.quantile(result.queue_lengths, 0.95)),
                "queue_max": float(np.max(result.queue_lengths)),
                "drop_sum": float(np.sum(result.dropped_bits)),
                "move": float(base.last_switching["moved_fa_count"] > 0),
                "scientifically_valid": audit["scientifically_valid"],
            }
        )
    return rows


def _training_row(
    update, episode, sample, previous, action, actual, stay, advantage,
    gradient_norm, move_probability, entropy_coef, audit, env,
) -> dict[str, Any]:
    changed = sum(
        count_changed_active_ports(previous[fa], action.port_indices[fa])
        for fa in range(previous.shape[0])
    )
    actual_qos = _cycle_qos(actual, env.config)
    stay_qos = _cycle_qos(stay, env.config)
    return {
        "update": update,
        "episode": episode,
        "top_reward": float(actual.reward),
        "stay_reward": float(stay.reward),
        "stay_advantage": advantage,
        "log_probability": sample.log_probability,
        "entropy": sample.entropy,
        "gradient_norm": gradient_norm,
        "move_exploration_probability": move_probability,
        "entropy_coefficient": entropy_coef,
        "move_gate": sample.action.move_gate,
        "moved_fa_count": count_changed_fas(previous, action.port_indices),
        "changed_active_port_count": changed,
        "duration": action.duration,
        "switching_distance": float(env.last_switching["total_distance"]),
        "switching_time": float(actual.tau_sw),
        "switching_energy": float(actual.e_sw),
        "sensing": float(actual.sensing_avg),
        "rate_mean": float(np.mean(actual.rate_avg)),
        "rate_median": float(np.median(actual.rate_avg)),
        "rate_p10": float(np.quantile(actual.rate_avg, 0.10)),
        "rate_min": float(np.min(actual.rate_avg)),
        "rate_mean_active": actual_qos["rate_mean_active"],
        "rate_median_active": actual_qos["rate_median_active"],
        "active_qos_satisfaction": actual_qos["active_qos_satisfaction"],
        "qos_satisfaction": actual_qos["active_qos_satisfaction"],
        "service_coverage": actual_qos["service_coverage"],
        "scheduled_user_count": actual_qos["scheduled_user_count"],
        "all_user_rate_coverage": actual_qos["all_user_rate_coverage"],
        "active_qos_violation": actual_qos["qos_violation"],
        "stay_active_qos_satisfaction": stay_qos["active_qos_satisfaction"],
        "stay_service_coverage": stay_qos["service_coverage"],
        "stay_scheduled_user_count": stay_qos["scheduled_user_count"],
        "queue_mean": float(np.mean(actual.queue_lengths)),
        "queue_p95": float(np.quantile(actual.queue_lengths, 0.95)),
        "queue_max": float(np.max(actual.queue_lengths)),
        "drop_sum": float(np.sum(actual.dropped_bits)),
        **audit,
    }


def _cycle_qos(cycle, config) -> dict[str, float]:
    return active_user_qos_metrics(
        cycle.rate_avg,
        config.scientific_rate_min,
        cycle.active_users,
        eps=config.reward_eps,
    )


def _move_exploration(update: int, total: int, phase: str) -> float:
    if phase == "smoke":
        return 0.30
    if phase == "pilot":
        fraction = min(update / max(total - 1, 1), 1.0)
        return 0.30 + fraction * (0.05 - 0.30)
    if update <= 300:
        return 0.30 + update / 300.0 * (0.10 - 0.30)
    if update <= 800:
        return 0.10 + (update - 300) / 500.0 * (0.03 - 0.10)
    return max(0.02, 0.03 - (update - 800) * 0.00002)


def _entropy_coefficient(update: int, total: int, phase: str) -> float:
    if phase == "smoke":
        return 0.01
    if phase == "pilot":
        fraction = min(update / max(total - 1, 1), 1.0)
        return 0.01 + fraction * (0.002 - 0.01)
    if update <= 500:
        return 0.01 + update / 500.0 * (0.003 - 0.01)
    return max(0.001, 0.003 - (update - 500) * 0.000004)


def _physical_hashes(env, port_indices: np.ndarray) -> dict[str, str]:
    record = env.last_fast_records[0]
    return {
        "coordinates": _hash_array(index_to_coordinate(port_indices, env.config)),
        "channel": _hash_array(record["channel"].h) + _hash_array(record["channel"].a),
        "fd": _hash_array(record["fd_fast_metric"].sinr)
        + _hash_array(record["fd_fast_metric"].rate_per_user),
        "hbf": _hash_array(record["realized_gap"].hbf_result.W_hbf)
        + _hash_array(record["hbf_fast_metric"].rate_per_user),
    }


def _snapshot_hash(snapshot: dict[str, Any]) -> str:
    return hashlib.sha256(pickle.dumps(snapshot, protocol=5)).hexdigest()


def _hash_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _isac_utility_from_breakdown(breakdown: dict[str, Any]) -> float:
    if "isac_utility" in breakdown:
        return float(breakdown["isac_utility"])
    if "reward_top" in breakdown and "top_energy_penalty" in breakdown:
        return float(breakdown["reward_top"] + breakdown["top_energy_penalty"])
    raise KeyError("unsupported top reward-breakdown schema")


def _write_initial_artifacts(run_dir: Path, config_path: Path, config) -> None:
    write_run_config_artifacts(run_dir, config_path, config)
    status = subprocess.run(
        ["git", "status", "--short", "--untracked-files=all"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    diff = subprocess.run(
        ["git", "diff", "--no-ext-diff"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout
    (run_dir / "git_status_before.txt").write_text(status, encoding="utf-8")
    (run_dir / "modified_files.txt").write_text(status, encoding="utf-8")
    (run_dir / "git_diff.patch").write_text(diff, encoding="utf-8")
    (run_dir / "layer1_no_gap_audit.txt").write_text(
        "Layer-1 encoder rejects CSI, gap, codeword, TTD, and RF-chain fields.\n",
        encoding="utf-8",
    )
    write_json(
        run_dir / "heuristic_layer2_frozen_audit.json",
        {
            "scheduler_class": "HeuristicCSIAwareScheduler",
            "neural_scheduler_created": False,
            "layer2_training_called": False,
            "joint_training_started": False,
        },
    )
    write_json(
        run_dir / "observation_normalization_schema.json",
        top_observation_normalization_schema(config),
    )
    write_json(
        run_dir / "metric_semantics.json",
        {
            "rate_mean": "mean aggregate backend rate over all users",
            "rate_mean_active": "mean aggregate backend rate over scheduled users",
            "rate_median_active": "median aggregate backend rate over scheduled users",
            "active_qos_satisfaction": "fraction of scheduled users meeting scientific_rate_min; NaN when none are scheduled",
            "qos_satisfaction": "backward-compatible alias of active_qos_satisfaction",
            "service_coverage": "fraction of all users scheduled at least once in the evaluated window",
            "scheduled_user_count": "users scheduled at least once in the evaluated window",
            "all_user_rate_coverage": "diagnostic fraction of all users whose aggregate rate meets scientific_rate_min; never used by reward",
        },
    )


def _write_final_report(run_dir: Path, config, verdict: str, **sections: Any) -> None:
    lines = [
        verdict,
        f"config_hash={config_hash(config)}",
        "gamma_min=0.1",
        "rate_min_bps_per_user=10000000",
        "traffic_bps_per_user=7200000",
        "hardware=32-RF grouped-TTD q=2",
        "Layer 2 trained=False",
        "joint training started=False",
        json.dumps(sections, indent=2, default=str),
    ]
    (run_dir / "final_stage1_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_aggregate_artifacts(run_dir: Path, formal: list[dict[str, Any]]) -> None:
    write_csv(run_dir / "aggregate_seed_summary.csv", formal)
    for name in (
        "matched_baseline_comparison.csv",
        "duration_distribution.csv",
        "movement_advantage_distribution.csv",
        "queue_and_qos_summary.csv",
        "solver_and_power_audit.csv",
        "runtime_profile.csv",
    ):
        path = run_dir / name
        if not path.exists():
            path.write_text("status\nnot_available_before_completed_formal_training\n", encoding="utf-8")


def _write_resume_commands(
    run_dir: Path, args: argparse.Namespace, *, completed: set[int]
) -> None:
    commands = []
    for seed in (101, 202, 303):
        if seed in completed:
            continue
        commands.append(
            f".\\.venv\\Scripts\\python.exe -m train.train_layer1_frozen_heuristic "
            f"--phase formal --config {args.config} --seed {seed} --run-dir "
            f"{run_dir / f'seed_{seed}'}"
        )
    (run_dir / "resume_commands.txt").write_text("\n".join(commands) + "\n", encoding="utf-8")


def _copy_csv(source: str | Path, destination: Path) -> None:
    rows = []
    with Path(source).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    write_csv(destination, rows)


if __name__ == "__main__":
    main()
