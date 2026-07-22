from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from channels.geometry import LIGHT_SPEED
from channels.wideband_nearfield import generate_wideband_nearfield_channel
from core.cache_keys import array_digest, channel_cache_key
from core.config import load_config
from core.scientific_validity import apply_qos_to_args
from core.metrics import (
    active_user_qos_metrics,
    compute_fast_reward,
    evaluate_fast_metrics,
    sensing_reward_value,
)
from core.ports import (
    candidate_spacing,
    compute_switching_cost,
    default_port_indices,
    index_to_coordinate,
    random_port_indices,
    repair_or_raise_invalid_ports,
)
from core.types import ChannelBatch, ScheduleAction, SystemConfig
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.feature_extractors import extract_csi_summary_features
from policies.structured_top_action import (
    StructuredTopAction,
    sample_structured_local_move,
    structured_action_to_top_action,
)
from solvers.fd_reduced_sdp import build_reduced_bases, solve_fd_reduced_sdp


DEFAULT_CONFIG = Path("configs") / "nearfield_wideband_hierarchical.yaml"


@dataclass
class Scenario:
    user_positions: np.ndarray
    object_positions: np.ndarray
    scene_scatterer_positions: np.ndarray
    scene_scatterer_coefficients: np.ndarray
    comm_scatterer_indices: np.ndarray
    sensing_scatterer_indices: np.ndarray
    scatterer_positions_comm: np.ndarray
    scatterer_positions_sensing: np.ndarray
    scatterer_gains_comm: np.ndarray
    scatterer_gains_sensing: np.ndarray
    channel_seed: int
    queue_lengths: np.ndarray
    rate_min: np.ndarray


@dataclass
class Candidate:
    init_family: str
    search_family: str
    label: str
    port_indices: np.ndarray
    diagnostic_only: bool
    training_allowed: bool


@dataclass
class Evaluation:
    candidate: Candidate
    comparison: str
    schedule: ScheduleAction
    channel: ChannelBatch
    bases: list[np.ndarray]
    basis_singular_values: list[np.ndarray]
    fd_result: Any
    metric: Any
    active_utility: float
    active_breakdown: dict[str, float]
    top_reward_proxy: float
    wallclock_utility: float
    switching: dict[str, Any]
    coordinate_hash: str
    channel_key: str
    fd_solution_hash: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expanded Gate-5 port-placement sensitivity oracle."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "gate5_oracle")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--scenarios", type=int, default=1)
    parser.add_argument("--official-actions", type=int, default=3)
    parser.add_argument("--wide-actions", type=int, default=3)
    parser.add_argument("--random-global-actions", type=int, default=3)
    parser.add_argument("--coordinate-steps", type=int, default=2)
    parser.add_argument("--coordinate-children", type=int, default=8)
    parser.add_argument("--beam-width", type=int, default=2)
    parser.add_argument("--beam-depth", type=int, default=1)
    parser.add_argument("--beam-children", type=int, default=4)
    parser.add_argument("--gamma-min", type=float, default=None)
    parser.add_argument("--rate-min", type=float, default=None)
    parser.add_argument("--duration", type=int, default=None)
    parser.add_argument("--tolerance-factor", type=float, default=25.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    apply_qos_to_args(args, config)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    duration = config.duration_max if args.duration is None else int(args.duration)
    rows: list[dict[str, Any]] = []
    channel_rows: list[dict[str, Any]] = []
    subspace_rows: list[dict[str, Any]] = []
    fd_rows: list[dict[str, Any]] = []
    reward_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    cache_lines: list[str] = []

    for scenario_idx in range(max(args.scenarios, 1)):
        scenario = sample_scenario(config, rng, args.seed + scenario_idx, args.rate_min)
        for init_family in ("clustered", "uniform", "random", "perturbed_uniform"):
            base_ports = initial_ports(config, init_family, rng)
            base_candidate = Candidate(
                init_family=init_family,
                search_family="stay",
                label="stay",
                port_indices=base_ports,
                diagnostic_only=False,
                training_allowed=True,
            )
            stay_fixed = evaluate_candidate(
                config,
                scenario,
                base_candidate,
                base_ports,
                schedule=None,
                comparison="fixed_schedule",
                gamma_min=args.gamma_min,
                duration=duration,
            )
            fixed_schedule = stay_fixed.schedule
            stay_rescheduled = evaluate_candidate(
                config,
                scenario,
                base_candidate,
                base_ports,
                schedule=None,
                comparison="rescheduled",
                gamma_min=args.gamma_min,
                duration=duration,
            )
            candidates = generate_oracle_candidates(config, init_family, base_ports, rng, args)
            candidates = [
                candidate
                for candidate in dedupe_candidates(candidates, config)
                if not np.array_equal(candidate.port_indices, base_ports)
            ]
            candidates = [base_candidate, *candidates]
            evals_fixed: list[Evaluation] = [stay_fixed]
            evals_rescheduled: list[Evaluation] = [stay_rescheduled]
            for candidate in candidates[1:]:
                evals_fixed.append(
                    evaluate_candidate(
                        config,
                        scenario,
                        candidate,
                        base_ports,
                        schedule=fixed_schedule,
                        comparison="fixed_schedule",
                        gamma_min=args.gamma_min,
                        duration=duration,
                    )
                )
                evals_rescheduled.append(
                    evaluate_candidate(
                        config,
                        scenario,
                        candidate,
                        base_ports,
                        schedule=None,
                        comparison="rescheduled",
                        gamma_min=args.gamma_min,
                        duration=duration,
                    )
                )
            if args.coordinate_steps > 0:
                evals_fixed.extend(
                    coordinate_greedy_search(
                        config,
                        scenario,
                        init_family,
                        base_ports,
                        fixed_schedule,
                        stay_fixed,
                        rng,
                        args,
                        duration,
                    )
                )
            if args.beam_depth > 0:
                evals_fixed.extend(
                    beam_search(
                        config,
                        scenario,
                        init_family,
                        base_ports,
                        fixed_schedule,
                        rng,
                        args,
                        duration,
                    )
                )

            for comparison, evaluations, stay_eval in (
                ("fixed_schedule", evals_fixed, stay_fixed),
                ("rescheduled", evals_rescheduled, stay_rescheduled),
            ):
                for evaluation in evaluations:
                    pair = pairwise_row(
                        scenario_idx,
                        evaluation,
                        stay_eval,
                        config,
                    )
                    rows.append(pair)
                    action_rows.append(action_audit_row(scenario_idx, evaluation, stay_eval, config))
                    channel_rows.append(channel_delta_row(scenario_idx, evaluation, stay_eval, config))
                    subspace_rows.append(subspace_delta_row(scenario_idx, evaluation, stay_eval))
                    fd_rows.append(fd_result_row(scenario_idx, evaluation, stay_eval, scenario, config))
                    reward_rows.append(reward_breakdown_row(scenario_idx, evaluation, stay_eval, scenario, config))
            cache_lines.extend(cache_audit_lines(config, scenario, base_ports, candidates[:4]))

    gate = summarize_gate(rows, args.tolerance_factor)
    write_csv(output_dir / "gate5_pairwise_actions.csv", rows)
    write_csv(output_dir / "gate5_action_audit.csv", action_rows)
    write_csv(output_dir / "gate5_channel_deltas.csv", channel_rows)
    write_csv(output_dir / "gate5_subspace_deltas.csv", subspace_rows)
    write_csv(output_dir / "gate5_fd_results.csv", fd_rows)
    write_csv(output_dir / "gate5_reward_breakdown.csv", reward_rows)
    write_csv(output_dir / "gate5_initialization_comparison.csv", summarize_by(rows, "init_family"))
    write_csv(output_dir / "gate5_search_family_comparison.csv", summarize_by(rows, "search_family"))
    write_csv(output_dir / "gate5_summary.csv", [gate])
    write_text(output_dir / "gate5_cache_audit.txt", "\n".join(cache_lines) + "\n")
    write_report(output_dir / "gate5_report.txt", gate, rows, channel_rows, subspace_rows)
    write_plots(output_dir, rows, channel_rows, subspace_rows, fd_rows)
    print(f"[gate5] wrote {output_dir}")
    print("[gate5] " + json.dumps(gate, sort_keys=True))


def sample_scenario(
    config: SystemConfig,
    rng: np.random.Generator,
    seed: int,
    rate_min: float,
) -> Scenario:
    users = np.column_stack(
        [
            rng.uniform(config.user_range_min_m, config.user_range_max_m, config.num_users),
            rng.uniform(config.cross_range_min_m, config.cross_range_max_m, config.num_users),
            rng.uniform(config.height_min_m, config.height_max_m, config.num_users),
        ]
    )
    objects = np.column_stack(
        [
            rng.uniform(config.object_range_min_m, config.object_range_max_m, config.num_objects),
            rng.uniform(config.cross_range_min_m, config.cross_range_max_m, config.num_objects),
            rng.uniform(config.height_min_m, config.height_max_m, config.num_objects),
        ]
    )
    scatterers = np.column_stack(
        [
            rng.uniform(
                min(config.user_range_min_m, config.object_range_min_m),
                max(config.user_range_max_m, config.object_range_max_m),
                config.num_scene_scatterers,
            ),
            rng.uniform(config.cross_range_min_m, config.cross_range_max_m, config.num_scene_scatterers),
            rng.uniform(config.height_min_m, config.height_max_m, config.num_scene_scatterers),
        ]
    )
    reflected_paths_comm = max(config.comm_paths_per_link - 1, 0)
    reflected_paths_sensing = max(config.sensing_paths_per_link - 1, 0)
    coeff_scale = 0.25 / np.sqrt(max(reflected_paths_comm, 1))
    if config.path_gain_mode == "deterministic":
        phases = np.linspace(0.0, 2.0 * np.pi, config.num_scene_scatterers, endpoint=False)
    else:
        phases = rng.uniform(0.0, 2.0 * np.pi, config.num_scene_scatterers)
    coeffs = coeff_scale * np.exp(1j * phases)
    comm_idx = scene_indices(config.num_users, reflected_paths_comm, config.num_scene_scatterers, rng)
    sensing_idx = scene_indices(config.num_objects, reflected_paths_sensing, config.num_scene_scatterers, rng)
    queue = np.zeros(config.num_users, dtype=float)
    return Scenario(
        user_positions=users,
        object_positions=objects,
        scene_scatterer_positions=scatterers,
        scene_scatterer_coefficients=coeffs,
        comm_scatterer_indices=comm_idx,
        sensing_scatterer_indices=sensing_idx,
        scatterer_positions_comm=scatterers[comm_idx],
        scatterer_positions_sensing=scatterers[sensing_idx],
        scatterer_gains_comm=coeffs[comm_idx],
        scatterer_gains_sensing=coeffs[sensing_idx],
        channel_seed=int(seed),
        queue_lengths=queue,
        rate_min=np.full(config.num_users, float(rate_min), dtype=float),
    )


def scene_indices(rows: int, cols: int, size: int, rng: np.random.Generator) -> np.ndarray:
    if cols <= 0 or size <= 0:
        return np.zeros((rows, 0), dtype=np.int64)
    out = np.zeros((rows, cols), dtype=np.int64)
    for row in range(rows):
        out[row] = rng.choice(size, size=cols, replace=cols > size)
    return out


def initial_ports(config: SystemConfig, family: str, rng: np.random.Generator) -> np.ndarray:
    if family == "clustered":
        return default_port_indices(config)
    if family == "uniform":
        row = np.rint(np.linspace(0, config.num_candidate_ports - 1, config.num_active_ports_per_fa)).astype(np.int64)
        return np.tile(np.unique(row)[: config.num_active_ports_per_fa], (config.num_fa, 1))
    if family == "random":
        return random_port_indices(config, rng)
    if family == "perturbed_uniform":
        base = initial_ports(config, "uniform", rng)
        return apply_sparse_delta(
            base,
            config,
            moved_fas=np.arange(min(8, config.num_fa), dtype=np.int64),
            slots=np.arange(min(2, config.num_active_ports_per_fa), dtype=np.int64),
            deltas=np.asarray([1, -1], dtype=np.int64),
        )
    raise ValueError(f"unknown initialization family: {family}")


def generate_oracle_candidates(
    config: SystemConfig,
    init_family: str,
    base_ports: np.ndarray,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    for idx in range(args.official_actions):
        structured = sample_structured_local_move(base_ports, config, rng, force_move=True, duration=config.duration_max)
        top = structured_action_to_top_action(base_ports, structured, config)
        candidates.append(Candidate(init_family, "official_sparse_local", f"official_{idx}", top.port_indices, False, True))
    wide_deltas = np.asarray([-32, -24, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 24, 32], dtype=np.int64)
    for idx in range(args.wide_actions):
        candidates.append(
            Candidate(
                init_family,
                "diagnostic_wide_local",
                f"wide_{idx}",
                random_local_delta(base_ports, config, rng, wide_deltas, max_fas=min(64, config.num_fa), max_slots=config.num_active_ports_per_fa),
                True,
                False,
            )
        )
    for count in (1, 4, 8, 16, 32, 64):
        if count > config.num_fa:
            continue
        for mode in ("random", "uniform_offset", "clustered", "geometry_spread"):
            candidates.append(
                Candidate(
                    init_family,
                    "diagnostic_full_reselection",
                    f"reselect_{mode}_{count}",
                    reselect_fas(base_ports, config, rng, count, mode),
                    True,
                    False,
                )
            )
    for idx in range(args.random_global_actions):
        candidates.append(Candidate(init_family, "diagnostic_random_global", f"random_global_{idx}", random_port_indices(config, rng), True, False))
    for offset in (0, 4, 8, 12):
        candidates.append(Candidate(init_family, "diagnostic_geometry_informed", f"phase_diverse_offset_{offset}", phase_diverse_ports(config, offset), True, False))
    return candidates


def random_local_delta(
    base_ports: np.ndarray,
    config: SystemConfig,
    rng: np.random.Generator,
    deltas: np.ndarray,
    *,
    max_fas: int,
    max_slots: int,
) -> np.ndarray:
    num_fas = int(rng.integers(1, max_fas + 1))
    fas = rng.choice(config.num_fa, size=num_fas, replace=False)
    current = repair_or_raise_invalid_ports(base_ports, config)
    for fa in fas:
        slots = rng.choice(config.num_active_ports_per_fa, size=int(rng.integers(1, max_slots + 1)), replace=False)
        for slot in slots:
            current[fa, slot] = nearest_valid(int(current[fa, slot] + rng.choice(deltas)), current[fa], int(slot), config)
        current[fa] = np.sort(current[fa])
    return repair_or_raise_invalid_ports(current, config)


def apply_sparse_delta(
    base_ports: np.ndarray,
    config: SystemConfig,
    moved_fas: np.ndarray,
    slots: np.ndarray,
    deltas: np.ndarray,
) -> np.ndarray:
    current = repair_or_raise_invalid_ports(base_ports, config)
    for fa in moved_fas:
        for idx, slot in enumerate(slots):
            delta = int(deltas[idx % deltas.size])
            current[int(fa), int(slot)] = nearest_valid(int(current[int(fa), int(slot)] + delta), current[int(fa)], int(slot), config)
        current[int(fa)] = np.sort(current[int(fa)])
    return repair_or_raise_invalid_ports(current, config)


def nearest_valid(proposed: int, row: np.ndarray, slot: int, config: SystemConfig) -> int:
    occupied = {int(value) for idx, value in enumerate(row) if idx != slot}
    proposed = int(np.clip(proposed, 0, config.num_candidate_ports - 1))
    if proposed not in occupied:
        return proposed
    for radius in range(1, config.num_candidate_ports):
        for value in (proposed - radius, proposed + radius):
            if 0 <= value < config.num_candidate_ports and value not in occupied:
                return int(value)
    raise ValueError("no valid index remains")


def reselect_fas(
    base_ports: np.ndarray,
    config: SystemConfig,
    rng: np.random.Generator,
    fa_count: int,
    mode: str,
) -> np.ndarray:
    current = repair_or_raise_invalid_ports(base_ports, config)
    fas = np.arange(fa_count, dtype=np.int64)
    for offset, fa in enumerate(fas):
        if mode == "random":
            current[fa] = np.sort(rng.choice(config.num_candidate_ports, size=config.num_active_ports_per_fa, replace=False))
        elif mode == "uniform_offset":
            step = max((config.num_candidate_ports - 1) / max(config.num_active_ports_per_fa - 1, 1), 1.0)
            row = np.rint((np.arange(config.num_active_ports_per_fa) * step + offset) % config.num_candidate_ports).astype(np.int64)
            current[fa] = make_unique_row(row, config)
        elif mode == "clustered":
            start = int((offset * 3) % max(config.num_candidate_ports - config.num_active_ports_per_fa, 1))
            current[fa] = np.arange(start, start + config.num_active_ports_per_fa, dtype=np.int64)
        elif mode == "geometry_spread":
            current[fa] = phase_diverse_row(config, offset * 5)
        else:
            raise ValueError(mode)
    return repair_or_raise_invalid_ports(current, config)


def phase_diverse_ports(config: SystemConfig, offset: int) -> np.ndarray:
    row = phase_diverse_row(config, offset)
    return np.tile(row, (config.num_fa, 1))


def phase_diverse_row(config: SystemConfig, offset: int) -> np.ndarray:
    base = np.rint(np.linspace(0, config.num_candidate_ports - 1, config.num_active_ports_per_fa)).astype(np.int64)
    row = (base + int(offset)) % config.num_candidate_ports
    return make_unique_row(row, config)


def make_unique_row(row: np.ndarray, config: SystemConfig) -> np.ndarray:
    values: list[int] = []
    for value in row:
        candidate = int(np.clip(value, 0, config.num_candidate_ports - 1))
        if candidate in values:
            for radius in range(1, config.num_candidate_ports):
                options = [candidate - radius, candidate + radius]
                found = next((v for v in options if 0 <= v < config.num_candidate_ports and v not in values), None)
                if found is not None:
                    candidate = int(found)
                    break
        values.append(candidate)
    return np.sort(np.asarray(values[: config.num_active_ports_per_fa], dtype=np.int64))


def dedupe_candidates(candidates: list[Candidate], config: SystemConfig) -> list[Candidate]:
    seen: set[str] = set()
    out = []
    for candidate in candidates:
        canonical = repair_or_raise_invalid_ports(candidate.port_indices, config)
        key = array_digest(canonical)
        if key in seen:
            continue
        seen.add(key)
        out.append(Candidate(candidate.init_family, candidate.search_family, candidate.label, canonical, candidate.diagnostic_only, candidate.training_allowed))
    return out


def evaluate_candidate(
    config: SystemConfig,
    scenario: Scenario,
    candidate: Candidate,
    base_ports: np.ndarray,
    *,
    schedule: ScheduleAction | None,
    comparison: str,
    gamma_min: float,
    duration: int,
) -> Evaluation:
    coords = index_to_coordinate(candidate.port_indices, config)
    channel = build_channel(config, scenario, coords)
    if schedule is None:
        csi = extract_csi_summary_features(
            channel.h,
            channel.a,
            config.noise_power_comm,
            config.noise_power_sensing,
            config.reference_power,
            config.epsilon,
        )
        schedule = HeuristicCSIAwareScheduler(config).schedule(
            csi,
            q_buf=scenario.queue_lengths,
            rate_violation=np.zeros(config.num_users),
            sensing_history=np.zeros(config.num_objects),
        )
    bases = build_reduced_bases(channel, schedule, config)
    singular_values = basis_singular_values(channel, schedule, config)
    fd = solve_fd_reduced_sdp(channel, schedule, config, gamma_min=gamma_min, materialize_dense=False)
    metric = evaluate_fast_metrics(channel, fd, schedule, config)
    active, breakdown = compute_fast_reward(
        metric,
        rate_min=scenario.rate_min,
        queue_lengths=scenario.queue_lengths,
        fd_result=fd,
        schedule=schedule,
        config=config,
    )
    switching = compute_switching_cost(base_ports, candidate.port_indices, config)
    cycle_time = switching["tau_sw"] + duration * (config.pilot_time + config.data_time)
    active_time_fraction = duration * config.data_time / max(cycle_time, config.reward_eps)
    sensing_avg = active_time_fraction * metric.sensing_score
    rate_avg = active_time_fraction * metric.rate_per_user
    eps = config.reward_eps
    sensing_term = config.reward_sensing_weight * sensing_reward_value(
        sensing_avg,
        reference=config.reward_sensing_ref,
        eps=eps,
        config=config,
    )
    rate_penalty = config.reward_rate_weight * active_user_qos_metrics(
        rate_avg, scenario.rate_min, metric.active_users, eps=eps
    )["qos_violation"]
    queue_penalty = (
        config.reward_queue_weight
        * float(np.sum(scenario.queue_lengths))
        / (config.num_users * config.reward_queue_ref + eps)
    )
    time_penalty = config.reward_move_time_weight * switching["tau_sw"] / max(cycle_time, eps)
    energy_penalty = (
        config.reward_move_energy_weight
        * switching["e_sw"]
        / (config.reward_move_energy_ref + eps)
    )
    wallclock = sensing_term - rate_penalty - queue_penalty
    top_proxy = wallclock - time_penalty - energy_penalty
    key = channel_cache_key(
        port_indices=candidate.port_indices,
        user_positions=scenario.user_positions,
        object_positions=scenario.object_positions,
        scene_scatterer_positions=scenario.scene_scatterer_positions,
        scene_scatterer_coefficients=scenario.scene_scatterer_coefficients,
        comm_scatterer_indices=scenario.comm_scatterer_indices,
        sensing_scatterer_indices=scenario.sensing_scatterer_indices,
        config=config,
    )
    return Evaluation(
        candidate=candidate,
        comparison=comparison,
        schedule=schedule,
        channel=channel,
        bases=bases,
        basis_singular_values=singular_values,
        fd_result=fd,
        metric=metric,
        active_utility=active,
        active_breakdown=breakdown,
        top_reward_proxy=top_proxy,
        wallclock_utility=wallclock,
        switching=switching,
        coordinate_hash=array_digest(coords, decimals=15),
        channel_key=key,
        fd_solution_hash=fd_hash(fd),
    )


def build_channel(config: SystemConfig, scenario: Scenario, coordinates: np.ndarray) -> ChannelBatch:
    return generate_wideband_nearfield_channel(
        coordinates,
        scenario.user_positions,
        scenario.object_positions,
        config,
        scatterer_positions_comm=scenario.scatterer_positions_comm,
        scatterer_positions_sensing=scenario.scatterer_positions_sensing,
        scatterer_gains_comm=scenario.scatterer_gains_comm,
        scatterer_gains_sensing=scenario.scatterer_gains_sensing,
        random_seed=scenario.channel_seed,
    )


def basis_singular_values(channel: ChannelBatch, schedule: ScheduleAction, config: SystemConfig) -> list[np.ndarray]:
    values = []
    for b in range(config.num_rb):
        vectors = [channel.h[int(k), b] for k in np.flatnonzero(schedule.M_c[b])]
        vectors += [channel.a[int(u), b] for u in np.flatnonzero(schedule.M_s[b])]
        if not vectors:
            values.append(np.asarray([1.0]))
            continue
        matrix = np.column_stack([vec / max(np.linalg.norm(vec), config.epsilon) for vec in vectors])
        values.append(np.linalg.svd(matrix, compute_uv=False))
    return values


def coordinate_greedy_search(
    config: SystemConfig,
    scenario: Scenario,
    init_family: str,
    base_ports: np.ndarray,
    fixed_schedule: ScheduleAction,
    stay_eval: Evaluation,
    rng: np.random.Generator,
    args: argparse.Namespace,
    duration: int,
) -> list[Evaluation]:
    current = base_ports.copy()
    current_score = stay_eval.active_utility
    out: list[Evaluation] = []
    for step in range(args.coordinate_steps):
        best_eval = None
        for child_idx in range(args.coordinate_children):
            proposal = current.copy()
            fa = int(rng.integers(0, config.num_fa))
            slot = int(rng.integers(0, config.num_active_ports_per_fa))
            inactive = [idx for idx in range(config.num_candidate_ports) if idx not in set(proposal[fa])]
            if not inactive:
                continue
            proposal[fa, slot] = int(rng.choice(inactive))
            proposal[fa] = np.sort(proposal[fa])
            candidate = Candidate(init_family, "diagnostic_coordinate_greedy", f"coord_greedy_s{step}_c{child_idx}", repair_or_raise_invalid_ports(proposal, config), True, False)
            evaluation = evaluate_candidate(config, scenario, candidate, base_ports, schedule=fixed_schedule, comparison="fixed_schedule", gamma_min=args.gamma_min, duration=duration)
            if best_eval is None or evaluation.active_utility > best_eval.active_utility:
                best_eval = evaluation
        if best_eval is None:
            break
        out.append(best_eval)
        if best_eval.active_utility >= current_score:
            current = best_eval.candidate.port_indices.copy()
            current_score = best_eval.active_utility
    return out


def beam_search(
    config: SystemConfig,
    scenario: Scenario,
    init_family: str,
    base_ports: np.ndarray,
    fixed_schedule: ScheduleAction,
    rng: np.random.Generator,
    args: argparse.Namespace,
    duration: int,
) -> list[Evaluation]:
    beams = [base_ports.copy()]
    out: list[Evaluation] = []
    deltas = np.asarray(config.top_move_deltas, dtype=np.int64)
    for depth in range(args.beam_depth):
        children = []
        for beam_idx, beam in enumerate(beams):
            for child_idx in range(args.beam_children):
                child = random_local_delta(beam, config, rng, deltas, max_fas=min(8, config.num_fa), max_slots=min(2, config.num_active_ports_per_fa))
                candidate = Candidate(init_family, "diagnostic_beam_search", f"beam_d{depth}_b{beam_idx}_c{child_idx}", child, True, False)
                children.append(evaluate_candidate(config, scenario, candidate, base_ports, schedule=fixed_schedule, comparison="fixed_schedule", gamma_min=args.gamma_min, duration=duration))
        children.sort(key=lambda item: item.active_utility, reverse=True)
        out.extend(children[: args.beam_width])
        beams = [item.candidate.port_indices.copy() for item in children[: args.beam_width]]
    return out


def pairwise_row(scenario_idx: int, evaluation: Evaluation, stay: Evaluation, config: SystemConfig) -> dict[str, Any]:
    return {
        "scenario": scenario_idx,
        "comparison": evaluation.comparison,
        "init_family": evaluation.candidate.init_family,
        "search_family": evaluation.candidate.search_family,
        "label": evaluation.candidate.label,
        "diagnostic_only": evaluation.candidate.diagnostic_only,
        "training_allowed": evaluation.candidate.training_allowed,
        "active_utility": evaluation.active_utility,
        "stay_active_utility": stay.active_utility,
        "delta_u_active": evaluation.active_utility - stay.active_utility,
        "top_reward_proxy": evaluation.top_reward_proxy,
        "stay_top_reward_proxy": stay.top_reward_proxy,
        "delta_top_reward": evaluation.top_reward_proxy - stay.top_reward_proxy,
        "wallclock_utility": evaluation.wallclock_utility,
        "tau_sw": evaluation.switching["tau_sw"],
        "e_sw": evaluation.switching["e_sw"],
        "move_distance_sum": evaluation.switching["total_distance"],
        "move_distance_max": evaluation.switching["max_distance"],
        "moved_fa_count": evaluation.switching["moved_fa_count"],
        "moved_active_port_count": evaluation.switching["moved_active_port_count"],
        "fd_status": evaluation.fd_result.status,
        "fd_objective": evaluation.fd_result.objective_value,
        "fd_total_slack": float(np.sum(np.maximum(evaluation.fd_result.xi, 0.0))),
        "coordinate_hash": evaluation.coordinate_hash,
        "channel_key": evaluation.channel_key,
        "fd_solution_hash": evaluation.fd_solution_hash,
    }


def action_audit_row(scenario_idx: int, evaluation: Evaluation, stay: Evaluation, config: SystemConfig) -> dict[str, Any]:
    indices = evaluation.candidate.port_indices
    return {
        "scenario": scenario_idx,
        "comparison": evaluation.comparison,
        "init_family": evaluation.candidate.init_family,
        "search_family": evaluation.candidate.search_family,
        "label": evaluation.candidate.label,
        "port_shape": str(list(indices.shape)),
        "all_rows_distinct": all(np.unique(row).size == config.num_active_ports_per_fa for row in indices),
        "min_index": int(np.min(indices)),
        "max_index": int(np.max(indices)),
        "differs_from_stay": bool(not np.array_equal(indices, stay.candidate.port_indices)),
        "representative_fa0": json.dumps(indices[0].tolist()),
        "representative_fa_mid": json.dumps(indices[config.num_fa // 2].tolist()),
        "representative_fa_last": json.dumps(indices[-1].tolist()),
    }


def channel_delta_row(scenario_idx: int, evaluation: Evaluation, stay: Evaluation, config: SystemConfig) -> dict[str, Any]:
    stay_coords = index_to_coordinate(stay.candidate.port_indices, config)
    coords = index_to_coordinate(evaluation.candidate.port_indices, config)
    coord_delta = coords - stay_coords
    h_delta = relative_vector_deltas(evaluation.channel.h, stay.channel.h, config.epsilon)
    a_delta = relative_vector_deltas(evaluation.channel.a, stay.channel.a, config.epsilon)
    H_delta = relative_gram_deltas(evaluation.channel.h, stay.channel.h, config.epsilon)
    A_delta = relative_gram_deltas(evaluation.channel.a, stay.channel.a, config.epsilon)
    return {
        "scenario": scenario_idx,
        "comparison": evaluation.comparison,
        "init_family": evaluation.candidate.init_family,
        "search_family": evaluation.candidate.search_family,
        "label": evaluation.candidate.label,
        "coordinate_delta_norm": float(np.linalg.norm(coord_delta)),
        "max_coordinate_delta": float(np.max(np.linalg.norm(coord_delta, axis=1))),
        "changed_coordinate_rows": int(np.count_nonzero(np.linalg.norm(coord_delta, axis=1) > 1.0e-15)),
        **prefixed_stats("delta_h", h_delta),
        **prefixed_stats("delta_a", a_delta),
        **prefixed_stats("delta_H", H_delta),
        **prefixed_stats("delta_A", A_delta),
    }


def subspace_delta_row(scenario_idx: int, evaluation: Evaluation, stay: Evaluation) -> dict[str, Any]:
    deltas = np.asarray([subspace_distance(u, v) for u, v in zip(evaluation.bases, stay.bases)], dtype=float)
    basis_hashes = [array_digest(basis, decimals=12) for basis in evaluation.bases]
    stay_hashes = [array_digest(basis, decimals=12) for basis in stay.bases]
    singular_min = min(float(np.min(values)) for values in evaluation.basis_singular_values if values.size)
    singular_max = max(float(np.max(values)) for values in evaluation.basis_singular_values if values.size)
    return {
        "scenario": scenario_idx,
        "comparison": evaluation.comparison,
        "init_family": evaluation.candidate.init_family,
        "search_family": evaluation.candidate.search_family,
        "label": evaluation.candidate.label,
        **prefixed_stats("subspace", deltas),
        "reduced_dim_min": int(min(basis.shape[1] for basis in evaluation.bases)),
        "reduced_dim_max": int(max(basis.shape[1] for basis in evaluation.bases)),
        "basis_hash_match_rate": float(np.mean([a == b for a, b in zip(basis_hashes, stay_hashes)])),
        "singular_value_min": singular_min,
        "singular_value_max": singular_max,
    }


def fd_result_row(
    scenario_idx: int,
    evaluation: Evaluation,
    stay: Evaluation,
    scenario: Scenario,
    config: SystemConfig,
) -> dict[str, Any]:
    return {
        "scenario": scenario_idx,
        "comparison": evaluation.comparison,
        "init_family": evaluation.candidate.init_family,
        "search_family": evaluation.candidate.search_family,
        "label": evaluation.candidate.label,
        "fd_status": evaluation.fd_result.status,
        "stay_fd_status": stay.fd_result.status,
        "fd_objective": evaluation.fd_result.objective_value,
        "delta_fd_objective": evaluation.fd_result.objective_value - stay.fd_result.objective_value,
        "fd_total_slack": float(np.sum(np.maximum(evaluation.fd_result.xi, 0.0))),
        "rate_mean": float(np.mean(evaluation.metric.rate_per_user)),
        "rate_violation_sum": active_user_qos_metrics(
            evaluation.metric.rate_per_user,
            scenario.rate_min,
            evaluation.metric.active_users,
        )["qos_violation"],
        "sensing_score": float(evaluation.metric.sensing_score),
        "total_power": float(evaluation.metric.total_power),
        "fd_solve_time": float((evaluation.fd_result.audit or {}).get("fd_solve_time", np.nan)),
        "fd_solution_hash": evaluation.fd_solution_hash,
        "solution_reused_from_stay": evaluation.fd_solution_hash == stay.fd_solution_hash and evaluation.candidate.label != "stay",
    }


def reward_breakdown_row(
    scenario_idx: int,
    evaluation: Evaluation,
    stay: Evaluation,
    scenario: Scenario,
    config: SystemConfig,
) -> dict[str, Any]:
    b = evaluation.active_breakdown
    return {
        "scenario": scenario_idx,
        "comparison": evaluation.comparison,
        "init_family": evaluation.candidate.init_family,
        "search_family": evaluation.candidate.search_family,
        "label": evaluation.candidate.label,
        "raw_sensing": float(evaluation.metric.sensing_score),
        "raw_rate_mean": float(np.mean(evaluation.metric.rate_per_user)),
        "raw_fd_slack": float(np.sum(np.maximum(evaluation.fd_result.xi, 0.0))),
        "raw_queue_sum": float(np.sum(scenario.queue_lengths)),
        "normalized_sensing_term": b.get("fast_sensing_term", np.nan),
        "normalized_rate_penalty": b.get("fast_rate_penalty", np.nan),
        "normalized_queue_penalty": b.get("fast_queue_penalty", np.nan),
        "normalized_slack_penalty": b.get("fast_slack_penalty", np.nan),
        "U_active": evaluation.active_utility,
        "delta_U_active": evaluation.active_utility - stay.active_utility,
        "switching_time": evaluation.switching["tau_sw"],
        "switching_energy": evaluation.switching["e_sw"],
        "wallclock_utility": evaluation.wallclock_utility,
        "top_reward_proxy": evaluation.top_reward_proxy,
        "delta_top_reward_proxy": evaluation.top_reward_proxy - stay.top_reward_proxy,
    }


def relative_vector_deltas(current: np.ndarray, stay: np.ndarray, eps: float) -> np.ndarray:
    diff = np.linalg.norm(current - stay, axis=-1)
    denom = np.linalg.norm(stay, axis=-1) + eps
    return diff / denom


def relative_gram_deltas(current: np.ndarray, stay: np.ndarray, eps: float) -> np.ndarray:
    current_norm = np.sum(np.abs(current) ** 2, axis=-1)
    stay_norm = np.sum(np.abs(stay) ** 2, axis=-1)
    inner = np.sum(np.conjugate(current) * stay, axis=-1)
    gram_diff_sq = np.maximum(current_norm**2 + stay_norm**2 - 2.0 * np.abs(inner) ** 2, 0.0)
    return np.sqrt(gram_diff_sq) / (stay_norm + eps)


def subspace_distance(left: np.ndarray, right: np.ndarray) -> float:
    overlap = left.conjugate().T @ right
    value = left.shape[1] + right.shape[1] - 2.0 * float(np.linalg.norm(overlap, "fro") ** 2)
    return float(np.sqrt(max(value, 0.0)))


def fd_hash(fd_result: Any) -> str:
    pieces = []
    for b in range(len(fd_result.S_tilde)):
        pieces.append(array_digest(fd_result.S_tilde[b], decimals=12))
        for matrix in fd_result.C_tilde[b]:
            pieces.append(array_digest(matrix, decimals=12))
    return array_digest(np.asarray(pieces, dtype="U64"))


def prefixed_stats(prefix: str, values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float).ravel()
    return {
        f"{prefix}_min": float(np.min(arr)),
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_max": float(np.max(arr)),
    }


def cache_audit_lines(
    config: SystemConfig,
    scenario: Scenario,
    base_ports: np.ndarray,
    candidates: list[Candidate],
) -> list[str]:
    lines = [
        "Cache audit:",
        "No persistent channel/path/reduced-basis cache is currently used by the production pipeline.",
        "Placement-dependent cache keys are still generated and validated for future cache safety.",
    ]
    base_key = channel_cache_key(
        port_indices=base_ports,
        user_positions=scenario.user_positions,
        object_positions=scenario.object_positions,
        scene_scatterer_positions=scenario.scene_scatterer_positions,
        scene_scatterer_coefficients=scenario.scene_scatterer_coefficients,
        comm_scatterer_indices=scenario.comm_scatterer_indices,
        sensing_scatterer_indices=scenario.sensing_scatterer_indices,
        config=config,
    )
    lines.append(f"base_key={base_key}")
    for candidate in candidates:
        key = channel_cache_key(
            port_indices=candidate.port_indices,
            user_positions=scenario.user_positions,
            object_positions=scenario.object_positions,
            scene_scatterer_positions=scenario.scene_scatterer_positions,
            scene_scatterer_coefficients=scenario.scene_scatterer_coefficients,
            comm_scatterer_indices=scenario.comm_scatterer_indices,
            sensing_scatterer_indices=scenario.sensing_scatterer_indices,
            config=config,
        )
        lines.append(f"{candidate.init_family}/{candidate.search_family}/{candidate.label}: key={key} differs_from_base={key != base_key}")
    return lines


def summarize_gate(rows: list[dict[str, Any]], tolerance_factor: float) -> dict[str, Any]:
    fixed = fixed_true_move_rows(rows)
    active_deltas = np.asarray([row["delta_u_active"] for row in fixed], dtype=float)
    top_deltas = np.asarray([row["delta_top_reward"] for row in fixed], dtype=float)
    tolerance = float(tolerance_factor) * 1.0e-7
    gate5a = bool(active_deltas.size and np.max(active_deltas) > tolerance)
    gate5b = bool(
        top_deltas.size
        and np.max(top_deltas) > tolerance
        and np.min(top_deltas) < -tolerance
    )
    if gate5a and gate5b:
        outcome = "A"
    elif gate5a:
        outcome = "B"
    else:
        outcome = "D"
    return {
        "actions_evaluated": int(len(rows)),
        "fixed_schedule_moves": int(len(fixed)),
        "solver_tolerance": tolerance,
        "gate5a_pass": gate5a,
        "gate5b_pass": gate5b,
        "final_outcome": outcome,
        "best_delta_u_active": float(np.max(active_deltas)) if active_deltas.size else np.nan,
        "median_delta_u_active": float(np.median(active_deltas)) if active_deltas.size else np.nan,
        "best_delta_top_reward": float(np.max(top_deltas)) if top_deltas.size else np.nan,
        "median_delta_top_reward": float(np.median(top_deltas)) if top_deltas.size else np.nan,
    }


def summarize_by(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    out = []
    for value in sorted({row[key] for row in rows}):
        group = [row for row in fixed_true_move_rows(rows) if row[key] == value]
        if not group:
            continue
        active = np.asarray([row["delta_u_active"] for row in group], dtype=float)
        top = np.asarray([row["delta_top_reward"] for row in group], dtype=float)
        out.append(
            {
                key: value,
                "count": len(group),
                "best_delta_u_active": float(np.max(active)),
                "median_delta_u_active": float(np.median(active)),
                "best_delta_top_reward": float(np.max(top)),
                "median_delta_top_reward": float(np.median(top)),
                "positive_active_fraction": float(np.mean(active > 0.0)),
                "positive_top_fraction": float(np.mean(top > 0.0)),
            }
        )
    return out


def fixed_true_move_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["comparison"] == "fixed_schedule"
        and row["label"] != "stay"
        and float(row.get("move_distance_sum", 1.0)) > 0.0
    ]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_report(path: Path, gate: dict[str, Any], rows: list[dict[str, Any]], channel_rows: list[dict[str, Any]], subspace_rows: list[dict[str, Any]]) -> None:
    fixed_moves = fixed_true_move_rows(rows)
    channel_mean = np.asarray([row["delta_h_mean"] for row in channel_rows if row["label"] != "stay"], dtype=float)
    subspace_mean = np.asarray([row["subspace_mean"] for row in subspace_rows if row["label"] != "stay"], dtype=float)
    lines = [
        "Gate-5 port-sensitivity oracle report",
        "",
        f"Gate 5A pass: {gate['gate5a_pass']}",
        f"Gate 5B pass: {gate['gate5b_pass']}",
        f"Final outcome: {gate['final_outcome']}",
        f"Actions evaluated: {gate['actions_evaluated']}",
        f"Best delta U_active: {gate['best_delta_u_active']}",
        f"Median delta U_active: {gate['median_delta_u_active']}",
        f"Best delta top reward: {gate['best_delta_top_reward']}",
        f"Median delta top reward: {gate['median_delta_top_reward']}",
        "",
        "Root-cause note:",
        "The old Gate 5 compared env.step_top rewards with movement energy set to zero, but switching time still entered the wall-clock denominator. Gate 5A now uses active-slot utility only.",
        "",
        f"Channel delta h mean range: {float(np.min(channel_mean)) if channel_mean.size else math.nan} to {float(np.max(channel_mean)) if channel_mean.size else math.nan}",
        f"Subspace delta mean range: {float(np.min(subspace_mean)) if subspace_mean.size else math.nan} to {float(np.max(subspace_mean)) if subspace_mean.size else math.nan}",
        "",
        "Training resumed: no. The script only permits training after Gate 5A and Gate 5B pass.",
    ]
    if fixed_moves:
        best = max(fixed_moves, key=lambda row: row["delta_u_active"])
        lines.extend(
            [
                "",
                "Best fixed-schedule action:",
                json.dumps({key: best[key] for key in ("init_family", "search_family", "label", "delta_u_active", "delta_top_reward", "move_distance_sum")}, indent=2),
            ]
        )
    write_text(path, "\n".join(lines) + "\n")


def write_plots(output_dir: Path, rows: list[dict[str, Any]], channel_rows: list[dict[str, Any]], subspace_rows: list[dict[str, Any]], fd_rows: list[dict[str, Any]]) -> None:
    fixed = fixed_true_move_rows(rows)
    write_hist_svg(output_dir / "gate5_delta_u_active.svg", [row["delta_u_active"] for row in fixed], "U_active(move) - U_active(stay)")
    write_hist_svg(output_dir / "gate5_delta_top_reward.svg", [row["delta_top_reward"] for row in fixed], "top_reward(move) - top_reward(stay)")
    write_scatter_svg(output_dir / "gate5_channel_vs_movement.svg", [row["move_distance_sum"] for row in fixed], [row["delta_h_mean"] for row in channel_rows if row["comparison"] == "fixed_schedule" and row["label"] != "stay"], "movement distance", "relative channel delta")
    write_scatter_svg(output_dir / "gate5_subspace_vs_movement.svg", [row["move_distance_sum"] for row in fixed], [row["subspace_mean"] for row in subspace_rows if row["comparison"] == "fixed_schedule" and row["label"] != "stay"], "movement distance", "subspace delta")
    write_scatter_svg(output_dir / "gate5_fd_objective_vs_movement.svg", [row["move_distance_sum"] for row in fixed], [row["delta_fd_objective"] for row in fd_rows if row["comparison"] == "fixed_schedule" and row["label"] != "stay"], "movement distance", "FD objective delta")
    write_group_svg(output_dir / "gate5_by_initialization.svg", fixed, "init_family")
    write_group_svg(output_dir / "gate5_by_search_family.svg", fixed, "search_family")
    reward = [row for row in rows if row["comparison"] == "fixed_schedule" and row["label"] != "stay"]
    write_scatter_svg(output_dir / "gate5_sensing_vs_rate_violation.svg", [row["delta_u_active"] for row in reward], [row["delta_top_reward"] for row in reward], "delta active utility", "delta top reward")


def write_hist_svg(path: Path, values: list[float], label: str) -> None:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        write_text(path, "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>\n")
        return
    bins = np.linspace(float(np.min(arr)), float(np.max(arr)) + 1.0e-12, 16)
    counts, edges = np.histogram(arr, bins=bins)
    width, height, margin = 760, 320, 44
    max_count = max(int(np.max(counts)), 1)
    rects = []
    for idx, count in enumerate(counts):
        x = margin + idx * (width - 2 * margin) / len(counts)
        bar_w = (width - 2 * margin) / len(counts) * 0.85
        bar_h = count / max_count * (height - 2 * margin)
        y = height - margin - bar_h
        rects.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="#2563eb"><title>{edges[idx]:.4g} to {edges[idx+1]:.4g}: {count}</title></rect>')
    svg = "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="{label}">', '<rect width="100%" height="100%" fill="white"/>', *rects, f'<text x="{width/2}" y="{height-10}" text-anchor="middle" font-size="13">{label}</text>', "</svg>"])
    write_text(path, svg + "\n")


def write_scatter_svg(path: Path, x_values: list[float], y_values: list[float], x_label: str, y_label: str) -> None:
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if x.size == 0 or y.size == 0:
        write_text(path, "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>\n")
        return
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    width, height, margin = 760, 340, 54
    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    x_span = max(x_max - x_min, 1.0e-12)
    y_span = max(y_max - y_min, 1.0e-12)
    circles = []
    for xv, yv in zip(x, y):
        px = margin + (xv - x_min) / x_span * (width - 2 * margin)
        py = height - margin - (yv - y_min) / y_span * (height - 2 * margin)
        circles.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="#2563eb"><title>{xv:.4g}, {yv:.4g}</title></circle>')
    svg = "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="{y_label} versus {x_label}">', '<rect width="100%" height="100%" fill="white"/>', f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#555"/>', f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#555"/>', *circles, f'<text x="{width/2}" y="{height-10}" text-anchor="middle" font-size="13">{x_label}</text>', f'<text x="16" y="{height/2}" text-anchor="middle" transform="rotate(-90 16 {height/2})" font-size="13">{y_label}</text>', "</svg>"])
    write_text(path, svg + "\n")


def write_group_svg(path: Path, rows: list[dict[str, Any]], key: str) -> None:
    summary = summarize_by(rows, key)
    labels = [str(row[key]) for row in summary]
    values = [row["best_delta_u_active"] for row in summary]
    width, height, margin = 840, 360, 70
    if not values:
        write_text(path, "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>\n")
        return
    y_min, y_max = min(0.0, min(values)), max(0.0, max(values))
    span = max(y_max - y_min, 1.0e-12)
    bars = []
    for idx, value in enumerate(values):
        slot = (width - 2 * margin) / len(values)
        x = margin + idx * slot + slot * 0.15
        zero_y = height - margin - (0.0 - y_min) / span * (height - 2 * margin)
        y = height - margin - (value - y_min) / span * (height - 2 * margin)
        bars.append(f'<rect x="{x:.1f}" y="{min(y, zero_y):.1f}" width="{slot*0.7:.1f}" height="{abs(zero_y-y):.1f}" fill="#2563eb"><title>{labels[idx]}: {value:.4g}</title></rect>')
        bars.append(f'<text x="{x+slot*0.35:.1f}" y="{height-margin+16}" text-anchor="middle" font-size="10">{labels[idx][:14]}</text>')
    svg = "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="Best delta U active by {key}">', '<rect width="100%" height="100%" fill="white"/>', *bars, f'<text x="{width/2}" y="{height-10}" text-anchor="middle" font-size="13">best delta U_active by {key}</text>', "</svg>"])
    write_text(path, svg + "\n")


if __name__ == "__main__":
    main()
