from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, TextIO

# Eight independent scientific evaluators are faster and more predictable when
# each process owns one BLAS thread. These are orchestration settings, not model
# parameters.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_variable, "1")

import numpy as np

from channels.geometry import spherical_response
from core.metrics import active_user_qos_metrics
from core.ports import (
    candidate_spacing,
    compute_switching_cost,
    index_to_coordinate,
    repair_or_raise_invalid_ports,
)
from core.types import SystemConfig, TopAction
from policies.csi_aware_scheduler import HeuristicCSIAwareScheduler
from policies.structured_top_action import (
    count_changed_active_ports,
    count_changed_fas,
    sample_structured_local_move,
    structured_action_to_top_action,
)
from train.stage1_common import (
    DEFAULT_STAGE1_CONFIG,
    assert_fixed_stage1_config,
    config_hash,
    heuristic_layer2_checksum,
    load_stage1_config,
    make_stage1_env,
    make_stage1_scenario,
    rollout_scientific_audit,
    write_run_config_artifacts,
)


EXPECTED_CONFIG_HASH = "af2cf5fe1b69111c6b31e293fd751aaf7d9a070c51cd99c8729130d64d3bb184"
SCENARIO_FAMILY_SEEDS = (101, 202, 303, 404)
SCENARIO_COUNT = 16
DURATION = 2
DISPLACEMENTS = (-8, -4, -2, -1, 1, 2, 4, 8)
POSITIVE_TOLERANCE = 1.0e-5
BASELINE_REL_TOLERANCE = 1.0e-8
BASELINE_ABS_TOLERANCE = 1.0e-9


@dataclass(frozen=True)
class AtomicCandidate:
    fa_index: int
    active_slot_index: int
    displacement: int
    old_candidate_port_index: int
    new_candidate_port_index: int
    final_placement_hash: str
    screening_score: float = 0.0
    screening_rank: int = 0

    @property
    def candidate_id(self) -> str:
        sign = "p" if self.displacement > 0 else "m"
        return (
            f"a_f{self.fa_index:03d}_s{self.active_slot_index}_"
            f"d{sign}{abs(self.displacement):02d}_{self.final_placement_hash[:12]}"
        )

    def placement(self, base_ports: np.ndarray, config: SystemConfig) -> np.ndarray:
        placement = np.asarray(base_ports, dtype=np.int64).copy()
        if int(placement[self.fa_index, self.active_slot_index]) != self.old_candidate_port_index:
            raise ValueError("atomic candidate does not match the baseline placement")
        placement[self.fa_index, self.active_slot_index] = self.new_candidate_port_index
        return repair_or_raise_invalid_ports(placement, config)

    def to_dict(self) -> dict[str, Any]:
        return {"candidate_id": self.candidate_id, **dataclasses.asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AtomicCandidate":
        fields = {field.name for field in dataclasses.fields(cls)}
        return cls(**{key: payload[key] for key in fields})


@dataclass(frozen=True)
class CoordinatedCandidate:
    first: AtomicCandidate
    second: AtomicCandidate
    final_placement_hash: str
    selection_basis: str
    pair_score: float

    @property
    def candidate_id(self) -> str:
        return f"c_{self.first.candidate_id}_{self.second.candidate_id}_{self.final_placement_hash[:12]}"

    def placement(self, base_ports: np.ndarray, config: SystemConfig) -> np.ndarray:
        if self.first.fa_index == self.second.fa_index:
            raise ValueError("coordinated candidates must change two distinct FAs")
        placement = self.first.placement(base_ports, config)
        placement = self.second.placement(placement, config)
        return repair_or_raise_invalid_ports(placement, config)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_class": "coordinated_two_fa",
            "first": self.first.to_dict(),
            "second": self.second.to_dict(),
            "final_placement_hash": self.final_placement_hash,
            "selection_basis": self.selection_basis,
            "pair_score": self.pair_score,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CoordinatedCandidate":
        return cls(
            first=AtomicCandidate.from_dict(payload["first"]),
            second=AtomicCandidate.from_dict(payload["second"]),
            final_placement_hash=str(payload["final_placement_hash"]),
            selection_basis=str(payload["selection_basis"]),
            pair_score=float(payload["pair_score"]),
        )


class _TeeStream:
    def __init__(self, primary: TextIO, log_path: Path) -> None:
        self.primary = primary
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log_path.open("a", encoding="utf-8", buffering=1)

    def write(self, value: str) -> int:
        self.primary.write(value)
        self.log.write(value)
        return len(value)

    def flush(self) -> None:
        self.primary.flush()
        self.log.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.primary, "isatty", lambda: False)())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expanded exact movement-candidate coverage audit"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_STAGE1_CONFIG)
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=Path("runs")
        / "layer1_heuristic_32rf"
        / "20260713_142505_active_user_qos_fix",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs") / "layer1_heuristic_32rf",
    )
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def scenario_seed(scenario_index: int) -> int:
    family_seed = SCENARIO_FAMILY_SEEDS[scenario_index % len(SCENARIO_FAMILY_SEEDS)]
    return family_seed + 10_000 * (scenario_index // len(SCENARIO_FAMILY_SEEDS))


def placement_hash(port_indices: np.ndarray) -> str:
    return _hash_array(np.asarray(port_indices, dtype=np.int64))


def construct_atomic_universe(
    base_ports: np.ndarray,
    config: SystemConfig,
    displacements: Iterable[int] = DISPLACEMENTS,
) -> list[AtomicCandidate]:
    base = repair_or_raise_invalid_ports(base_ports, config)
    unique: dict[str, AtomicCandidate] = {}
    for fa_index in range(config.num_fa):
        occupied = set(int(value) for value in base[fa_index])
        for slot_index, old_index in enumerate(base[fa_index]):
            for displacement in displacements:
                new_index = int(old_index) + int(displacement)
                if new_index < 0 or new_index >= config.num_candidate_ports:
                    continue
                if new_index in occupied:
                    continue
                proposal = base.copy()
                proposal[fa_index, slot_index] = new_index
                proposal = repair_or_raise_invalid_ports(proposal, config)
                action = TopAction(proposal, DURATION)
                action.validate(config)
                if count_changed_fas(base, proposal) != 1:
                    continue
                changed = count_changed_active_ports(base[fa_index], proposal[fa_index])
                if changed != 1 or changed > config.max_moved_active_ports_per_fa:
                    continue
                digest = placement_hash(proposal)
                unique.setdefault(
                    digest,
                    AtomicCandidate(
                        fa_index=fa_index,
                        active_slot_index=slot_index,
                        displacement=int(displacement),
                        old_candidate_port_index=int(old_index),
                        new_candidate_port_index=new_index,
                        final_placement_hash=digest,
                    ),
                )
    return sorted(
        unique.values(),
        key=lambda candidate: (
            candidate.fa_index,
            candidate.active_slot_index,
            candidate.displacement,
            candidate.final_placement_hash,
        ),
    )


def score_atomic_universe(
    candidates: list[AtomicCandidate],
    base_ports: np.ndarray,
    config: SystemConfig,
    user_positions: np.ndarray,
    object_positions: np.ndarray,
    queue_lengths: np.ndarray,
) -> list[AtomicCandidate]:
    """Rank candidates with a deterministic LoS coherent-gain surrogate."""

    base_coordinates = index_to_coordinate(base_ports, config)
    endpoints = np.vstack([user_positions, object_positions])
    base_responses = np.asarray(
        [
            spherical_response(base_coordinates, endpoint, config.carrier_frequency)
            for endpoint in endpoints
        ]
    )
    base_sums = np.sum(base_responses, axis=1)
    base_power = np.abs(base_sums) ** 2
    queue = np.asarray(queue_lengths, dtype=float)
    queue_weights = 1.0 + queue / max(float(config.queue_max_bits), config.epsilon)
    endpoint_weights = np.concatenate(
        [queue_weights, np.ones(config.num_objects, dtype=float)]
    )
    spacing = candidate_spacing(config)
    scored: list[AtomicCandidate] = []
    for candidate in candidates:
        flat_index = (
            candidate.fa_index * config.num_active_ports_per_fa
            + candidate.active_slot_index
        )
        new_coordinate = np.asarray(
            [
                candidate.new_candidate_port_index * spacing,
                candidate.fa_index
                * config.fa_spacing_wavelengths
                * config.wavelength,
                0.0,
            ]
        )
        new_response = np.asarray(
            [
                spherical_response(
                    new_coordinate[None, :], endpoint, config.carrier_frequency
                )[0]
                for endpoint in endpoints
            ]
        )
        candidate_sums = (
            base_sums - base_responses[:, flat_index] + new_response
        )
        relative_gain = np.log(
            (np.abs(candidate_sums) ** 2 + config.epsilon)
            / (base_power + config.epsilon)
        )
        physical_score = float(np.average(relative_gain, weights=endpoint_weights))
        movement_regularizer = 1.0e-3 * abs(candidate.displacement) / max(
            max(abs(value) for value in DISPLACEMENTS), 1
        )
        scored.append(
            replace(candidate, screening_score=physical_score - movement_regularizer)
        )
    ranked = sorted(
        scored,
        key=lambda candidate: (
            -candidate.screening_score,
            candidate.final_placement_hash,
        ),
    )
    rank_by_id = {
        candidate.candidate_id: rank for rank, candidate in enumerate(ranked, start=1)
    }
    return [
        replace(candidate, screening_rank=rank_by_id[candidate.candidate_id])
        for candidate in scored
    ]


def deterministic_stratified_selection(
    candidates: list[AtomicCandidate],
    *,
    stage_b_size: int = 64,
    stage_c_size: int = 256,
) -> list[dict[str, Any]]:
    if len(candidates) < stage_c_size:
        raise ValueError(
            f"atomic universe has {len(candidates)} candidates, fewer than {stage_c_size}"
        )
    ranked = sorted(
        candidates,
        key=lambda candidate: (
            candidate.screening_rank,
            -candidate.screening_score,
            candidate.final_placement_hash,
        ),
    )
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    selected: list[AtomicCandidate] = []
    sources: dict[str, str] = {}

    def add(candidate: AtomicCandidate, source: str, limit: int) -> None:
        if len(selected) >= limit or candidate.candidate_id in sources:
            return
        selected.append(candidate)
        sources[candidate.candidate_id] = source

    for candidate in ranked[:8]:
        add(candidate, "stage_b_high_screen", stage_b_size)
    for candidate in _max_min_diversity(candidates, 16, selected):
        add(candidate, "stage_b_max_min_diversity", stage_b_size)
    _coverage_fill(selected, sources, candidates, stage_b_size, "stage_b_coverage")

    for candidate in ranked[:32]:
        add(candidate, "stage_c_high_screen", stage_c_size)
    for candidate in _max_min_diversity(candidates, 48, selected):
        add(candidate, "stage_c_max_min_diversity", stage_c_size)
    _coverage_fill(selected, sources, candidates, stage_c_size, "stage_c_coverage")

    if len(selected) != stage_c_size:
        raise RuntimeError("failed to create the requested cumulative atomic selection")
    records = []
    for cumulative_index, candidate in enumerate(selected, start=1):
        record = candidate.to_dict()
        record.update(
            {
                "candidate_class": "atomic",
                "cumulative_index": cumulative_index,
                "first_stage": "atomic_64" if cumulative_index <= stage_b_size else "atomic_256",
                "selection_source": sources[candidate.candidate_id],
            }
        )
        records.append(record)
    if len({record["final_placement_hash"] for record in records}) != len(records):
        raise RuntimeError("stratified selection contains duplicate physical placements")
    return records


def _candidate_feature(candidate: AtomicCandidate, candidates: list[AtomicCandidate]) -> np.ndarray:
    max_fa = max((value.fa_index for value in candidates), default=1)
    max_slot = max((value.active_slot_index for value in candidates), default=1)
    max_displacement = max((abs(value.displacement) for value in candidates), default=1)
    return np.asarray(
        [
            candidate.fa_index / max(max_fa, 1),
            candidate.active_slot_index / max(max_slot, 1),
            candidate.displacement / max(max_displacement, 1),
        ],
        dtype=float,
    )


def _max_min_diversity(
    candidates: list[AtomicCandidate],
    count: int,
    preselected: list[AtomicCandidate] | None = None,
) -> list[AtomicCandidate]:
    selected = list(preselected or [])
    selected_ids = {candidate.candidate_id for candidate in selected}
    chosen: list[AtomicCandidate] = []
    features = {
        candidate.candidate_id: _candidate_feature(candidate, candidates)
        for candidate in candidates
    }
    while len(chosen) < count and len(selected_ids) < len(candidates):
        remaining = [
            candidate
            for candidate in candidates
            if candidate.candidate_id not in selected_ids
        ]
        if not selected:
            next_candidate = min(
                remaining,
                key=lambda candidate: (
                    candidate.screening_rank,
                    candidate.final_placement_hash,
                ),
            )
        else:
            selected_features = np.asarray(
                [features[candidate.candidate_id] for candidate in selected]
            )

            def diversity_key(candidate: AtomicCandidate) -> tuple[float, int, str]:
                distances = np.linalg.norm(
                    selected_features - features[candidate.candidate_id], axis=1
                )
                return (
                    -float(np.min(distances)),
                    candidate.screening_rank,
                    candidate.final_placement_hash,
                )

            next_candidate = min(remaining, key=diversity_key)
        selected.append(next_candidate)
        chosen.append(next_candidate)
        selected_ids.add(next_candidate.candidate_id)
    return chosen


def _coverage_fill(
    selected: list[AtomicCandidate],
    sources: dict[str, str],
    candidates: list[AtomicCandidate],
    target_size: int,
    source: str,
) -> None:
    while len(selected) < target_size:
        fa_counts: dict[int, int] = {}
        slot_counts: dict[int, int] = {}
        displacement_counts: dict[int, int] = {}
        direction_counts: dict[int, int] = {}
        magnitude_counts: dict[int, int] = {}
        for candidate in selected:
            fa_counts[candidate.fa_index] = fa_counts.get(candidate.fa_index, 0) + 1
            slot_counts[candidate.active_slot_index] = (
                slot_counts.get(candidate.active_slot_index, 0) + 1
            )
            displacement_counts[candidate.displacement] = (
                displacement_counts.get(candidate.displacement, 0) + 1
            )
            direction = int(np.sign(candidate.displacement))
            direction_counts[direction] = direction_counts.get(direction, 0) + 1
            magnitude = abs(candidate.displacement)
            magnitude_counts[magnitude] = magnitude_counts.get(magnitude, 0) + 1
        remaining = [
            candidate
            for candidate in candidates
            if candidate.candidate_id not in sources
        ]
        if not remaining:
            break
        chosen = min(
            remaining,
            key=lambda candidate: (
                fa_counts.get(candidate.fa_index, 0),
                slot_counts.get(candidate.active_slot_index, 0),
                displacement_counts.get(candidate.displacement, 0),
                direction_counts.get(int(np.sign(candidate.displacement)), 0),
                magnitude_counts.get(abs(candidate.displacement), 0),
                candidate.screening_rank,
                candidate.final_placement_hash,
            ),
        )
        selected.append(chosen)
        sources[chosen.candidate_id] = source


def selection_coverage(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "selected_count": len(records),
        "represented_fas": len({int(row["fa_index"]) for row in records}),
        "represented_slots": sorted({int(row["active_slot_index"]) for row in records}),
        "represented_displacements": sorted(
            {int(row["displacement"]) for row in records}
        ),
        "positive_direction_count": sum(int(row["displacement"]) > 0 for row in records),
        "negative_direction_count": sum(int(row["displacement"]) < 0 for row in records),
        "outside_top_screen_64_count": sum(
            int(row["screening_rank"]) > 64 for row in records
        ),
    }


def construct_coordinated_candidates(
    base_ports: np.ndarray,
    config: SystemConfig,
    atomic_candidates: list[AtomicCandidate],
    exact_rows: list[dict[str, Any]],
    *,
    limit: int = 64,
) -> list[CoordinatedCandidate]:
    candidate_by_id = {candidate.candidate_id: candidate for candidate in atomic_candidates}
    valid_rows = [row for row in exact_rows if _as_bool(row.get("scientifically_valid"))]
    if len(valid_rows) < 2:
        return []
    rankings = {
        "exact_reward": sorted(
            valid_rows,
            key=lambda row: (-float(row["delta_top_reward"]), str(row["candidate_id"])),
        ),
        "sensing_gain": sorted(
            valid_rows,
            key=lambda row: (-float(row["delta_sensing"]), str(row["candidate_id"])),
        ),
        "queue_improvement": sorted(
            valid_rows,
            key=lambda row: (float(row["delta_queue_end"]), str(row["candidate_id"])),
        ),
        "low_switching_cost": sorted(
            valid_rows,
            key=lambda row: (
                float(row["switching_time"]),
                float(row["switching_energy"]),
                str(row["candidate_id"]),
            ),
        ),
    }
    alternatives_by_basis: dict[str, list[CoordinatedCandidate]] = {}
    for basis, rows in rankings.items():
        pool = rows[: min(48, len(rows))]
        alternatives = []
        basis_hashes: set[str] = set()
        for first_row, second_row in combinations(pool, 2):
            first = candidate_by_id[str(first_row["candidate_id"])]
            second = candidate_by_id[str(second_row["candidate_id"])]
            if first.fa_index == second.fa_index:
                continue
            ordered = sorted(
                (first, second), key=lambda candidate: candidate.candidate_id
            )
            placement = ordered[0].placement(base_ports, config)
            placement = ordered[1].placement(placement, config)
            if count_changed_fas(base_ports, placement) != 2:
                continue
            digest = placement_hash(placement)
            if digest in basis_hashes:
                continue
            basis_hashes.add(digest)
            pair_score = float(first_row["delta_top_reward"]) + float(
                second_row["delta_top_reward"]
            )
            alternatives.append(
                CoordinatedCandidate(
                    first=ordered[0],
                    second=ordered[1],
                    final_placement_hash=digest,
                    selection_basis=basis,
                    pair_score=pair_score,
                )
            )
        alternatives_by_basis[basis] = alternatives
    selected: list[CoordinatedCandidate] = []
    selected_hashes: set[str] = set()
    basis_names = tuple(rankings)
    cursor = {basis: 0 for basis in basis_names}
    while len(selected) < limit:
        made_progress = False
        for basis in basis_names:
            alternatives = alternatives_by_basis[basis]
            while (
                cursor[basis] < len(alternatives)
                and alternatives[cursor[basis]].final_placement_hash in selected_hashes
            ):
                cursor[basis] += 1
            if cursor[basis] >= len(alternatives):
                continue
            candidate = alternatives[cursor[basis]]
            selected.append(candidate)
            selected_hashes.add(candidate.final_placement_hash)
            cursor[basis] += 1
            made_progress = True
            if len(selected) >= limit:
                break
        if not made_progress:
            break
    if len({candidate.final_placement_hash for candidate in selected}) != len(selected):
        raise RuntimeError("coordinated selection contains duplicate placements")
    return selected


def _snapshot_hash(snapshot: dict[str, Any]) -> str:
    return hashlib.sha256(pickle.dumps(snapshot, protocol=5)).hexdigest()


def _hash_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _hash_value(value: Any) -> str:
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def _snapshot_component_hashes(snapshot: dict[str, Any]) -> dict[str, str]:
    return {
        "queue_state_hash": _hash_array(snapshot["queue_lengths"]),
        "placement_state_hash": _hash_array(snapshot["previous_indices"]),
        "user_state_hash": _hash_array(snapshot["user_positions"]),
        "object_state_hash": _hash_array(snapshot["object_positions"]),
        "scatterer_state_hash": _hash_value(
            (
                snapshot.get("scene_scatterer_positions"),
                snapshot.get("scene_scatterer_coefficients"),
                snapshot.get("comm_scatterer_indices"),
                snapshot.get("sensing_scatterer_indices"),
            )
        ),
        "arrival_rng_start_hash": _hash_value(snapshot["traffic_rng_state"]),
        "scene_rng_start_hash": _hash_value(snapshot["scene_rng_state"]),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _isac_utility(result: Any) -> float:
    breakdown = result.reward_breakdown
    if "isac_utility" in breakdown:
        return float(breakdown["isac_utility"])
    return float(breakdown["reward_top"] + breakdown["top_energy_penalty"])


def _cycle_qos(result: Any, config: SystemConfig) -> dict[str, float]:
    return active_user_qos_metrics(
        result.rate_avg,
        config.scientific_rate_min,
        result.active_users,
        eps=config.reward_eps,
    )


def _exact_pipeline_audit(env: Any) -> dict[str, Any]:
    audit = rollout_scientific_audit(env)
    exact_fd_records = []
    for record in env.last_fast_records:
        fd_audit = record["fd_result"].audit or {}
        exact_fd_records.append(
            fd_audit.get("fd_backend_used") == "large_array_reduced_sdp"
            and str(fd_audit.get("fd_solver", "")).upper() == "CLARABEL"
            and str(fd_audit.get("fd_fallback_reason", "")) == ""
            and fd_audit.get("fd_allow_power_lp_fallback") is False
        )
    exact_fd_pass = bool(exact_fd_records) and all(exact_fd_records)
    switching = env.last_switching_phase_metrics
    if float(env.last_switching["tau_sw"]) <= env.config.epsilon:
        switching_pipeline_pass = True
    else:
        switching_pipeline_pass = bool(
            switching is not None
            and switching.fd_backend == "large_array_reduced_sdp"
            and str(switching.fd_status).lower()
            in set(env.config.accepted_fd_statuses)
            and switching.fd_fallback_reason == ""
            and switching.hbf_backend == "grouped_ttd"
            and switching.hbf_status == "hbf_approx"
            and switching.metric_backend == "HBF"
            and switching.hbf_power_match_pass
        )
    audit["fd_exact_pipeline_pass"] = exact_fd_pass
    audit["switching_exact_pipeline_pass"] = switching_pipeline_pass
    audit["scientifically_valid"] = bool(
        audit["scientifically_valid"] and exact_fd_pass and switching_pipeline_pass
    )
    return audit


def _load_baseline_tables(baseline_dir: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    return (
        _read_csv(baseline_dir / "port_movement_readiness.csv"),
        _read_csv(baseline_dir / "paired_snapshot_audit.csv"),
    )


def _baseline_integrity_worker(
    config: SystemConfig,
    baseline_dir: Path,
    run_dir: Path,
    scenario_index: int,
) -> dict[str, Any]:
    scenario_directory = _scenario_dir(run_dir, scenario_index)
    output_path = scenario_directory / "baseline_integrity.json"
    if output_path.is_file():
        stored = json.loads(output_path.read_text(encoding="utf-8"))
        if (
            stored.get("config_hash") == EXPECTED_CONFIG_HASH
            and int(stored.get("scenario", -1)) == scenario_index
        ):
            return stored
    readiness_rows, snapshot_rows = _load_baseline_tables(baseline_dir)
    old_row = next(
        row
        for row in readiness_rows
        if int(row["scenario"]) == scenario_index and int(row["move_index"]) == 0
    )
    snapshot_row = next(
        row
        for row in snapshot_rows
        if int(row["scenario"]) == scenario_index and int(row["move_index"]) == 0
    )
    seed = scenario_seed(scenario_index)
    scenario = make_stage1_scenario(config, seed)
    scheduler = HeuristicCSIAwareScheduler(config)
    layer2_before = heuristic_layer2_checksum(scheduler, config)
    env = make_stage1_env(
        config,
        scenario,
        hbf_mode="fixed_direction_rank_one_communication_repair",
        scheduler=scheduler,
    )
    snapshot = env.get_full_snapshot()
    reconstructed_hash = _snapshot_hash(snapshot)
    previous = env.previous_indices.copy()
    component_hashes = _snapshot_component_hashes(snapshot)
    env.restore_full_snapshot(snapshot)
    stay_restore_hash = _snapshot_hash(env.get_full_snapshot())
    stay = env.step_top(TopAction(previous.copy(), DURATION))
    stay_audit = _exact_pipeline_audit(env)
    stay_arrivals_hash = _hash_array(stay.queue_arrivals)

    rng = np.random.default_rng(seed + 777)
    structured = sample_structured_local_move(
        previous, config, rng, force_move=True, duration=DURATION
    )
    old_action = structured_action_to_top_action(previous, structured, config)
    env.restore_full_snapshot(snapshot)
    spot_restore_hash = _snapshot_hash(env.get_full_snapshot())
    spot = env.step_top(old_action)
    spot_audit = _exact_pipeline_audit(env)
    layer2_after = heuristic_layer2_checksum(scheduler, config)
    recomputed = {
        "delta_top_reward": float(spot.reward - stay.reward),
        "delta_isac_utility": float(_isac_utility(spot) - _isac_utility(stay)),
        "delta_sensing": float(spot.sensing_avg - stay.sensing_avg),
        "delta_rate_violation": float(
            _cycle_qos(spot, config)["qos_violation"]
            - _cycle_qos(stay, config)["qos_violation"]
        ),
        "delta_queue_end": float(
            np.sum(spot.queue_lengths) - np.sum(stay.queue_lengths)
        ),
        "switching_time": float(spot.tau_sw),
        "switching_energy": float(spot.e_sw),
    }
    numeric_matches = {
        f"spot_{name}_match": bool(
            np.isclose(
                value,
                float(old_row[name]),
                rtol=BASELINE_REL_TOLERANCE,
                atol=BASELINE_ABS_TOLERANCE,
            )
        )
        for name, value in recomputed.items()
    }
    row = {
        "scenario": scenario_index,
        "scenario_seed": seed,
        "stored_scenario_seed": int(old_row["scenario_seed"]),
        "config_hash": config_hash(config),
        "stored_snapshot_hash": snapshot_row["base_snapshot_hash"],
        "reconstructed_snapshot_hash": reconstructed_hash,
        "stay_restore_hash": stay_restore_hash,
        "spot_restore_hash": spot_restore_hash,
        "snapshot_hash_match": reconstructed_hash
        == snapshot_row["base_snapshot_hash"]
        == stay_restore_hash
        == spot_restore_hash,
        "stored_stay_arrivals_hash": snapshot_row["stay_arrivals_hash"],
        "recomputed_stay_arrivals_hash": stay_arrivals_hash,
        "stay_arrivals_match": stay_arrivals_hash == snapshot_row["stay_arrivals_hash"],
        "stay_reward": float(stay.reward),
        "stay_isac_utility": _isac_utility(stay),
        "stay_sensing": float(stay.sensing_avg),
        "stay_rate_violation": float(_cycle_qos(stay, config)["qos_violation"]),
        "stay_queue_end": float(np.sum(stay.queue_lengths)),
        "stay_scientifically_valid": bool(stay_audit["scientifically_valid"]),
        "spot_scientifically_valid": bool(spot_audit["scientifically_valid"]),
        "frozen_layer2_identity_hash": layer2_before,
        "frozen_layer2_identity_pass": layer2_before == layer2_after,
        **component_hashes,
        **recomputed,
        **numeric_matches,
    }
    row["baseline_integrity_pass"] = bool(
        row["config_hash"] == EXPECTED_CONFIG_HASH
        and row["scenario_seed"] == row["stored_scenario_seed"]
        and row["snapshot_hash_match"]
        and row["stay_arrivals_match"]
        and row["stay_scientifically_valid"]
        and row["spot_scientifically_valid"]
        and row["frozen_layer2_identity_pass"]
        and all(numeric_matches.values())
    )
    _atomic_write_json(output_path, row)
    return row


def _prepare_scenario_manifest(
    config: SystemConfig,
    run_dir: Path,
    baseline_row: dict[str, Any],
    scenario_index: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    scenario_directory = _scenario_dir(run_dir, scenario_index)
    selection_path = scenario_directory / "atomic_selection.json"
    universe_path = scenario_directory / "atomic_universe.json"
    if selection_path.is_file() and universe_path.is_file():
        selection_payload = json.loads(selection_path.read_text(encoding="utf-8"))
        universe_payload = json.loads(universe_path.read_text(encoding="utf-8"))
        if (
            selection_payload.get("config_hash") == EXPECTED_CONFIG_HASH
            and selection_payload.get("snapshot_hash")
            == baseline_row["reconstructed_snapshot_hash"]
            and len(selection_payload.get("selected", [])) == 256
        ):
            return selection_payload, universe_payload["summary"]
    seed = scenario_seed(scenario_index)
    scenario = make_stage1_scenario(config, seed)
    env = make_stage1_env(
        config,
        scenario,
        hbf_mode="fixed_direction_rank_one_communication_repair",
    )
    snapshot = env.get_full_snapshot()
    component_hashes = _snapshot_component_hashes(snapshot)
    component_keys = tuple(component_hashes)
    if any(
        component_hashes[key] != baseline_row[key]
        for key in component_keys
    ):
        raise RuntimeError(
            "baseline-state mismatch while constructing atomic universe: "
            "semantic snapshot components differ"
        )
    base_ports = env.previous_indices.copy()
    universe = construct_atomic_universe(base_ports, config)
    scored = score_atomic_universe(
        universe,
        base_ports,
        config,
        env.user_positions,
        env.object_positions,
        env.queue_lengths,
    )
    selected = deterministic_stratified_selection(scored)
    selected_64 = selected[:64]
    summary = {
        "scenario": scenario_index,
        "scenario_seed": seed,
        "legal_atomic_universe_size": len(scored),
        "unique_final_placement_count": len(
            {candidate.final_placement_hash for candidate in scored}
        ),
        "universe_fa_count": len({candidate.fa_index for candidate in scored}),
        "universe_slot_indices": sorted(
            {candidate.active_slot_index for candidate in scored}
        ),
        "universe_displacements": sorted(
            {candidate.displacement for candidate in scored}
        ),
        "stage_b_coverage": selection_coverage(selected_64),
        "stage_c_coverage": selection_coverage(selected),
    }
    universe_payload = {
        "config_hash": EXPECTED_CONFIG_HASH,
        "snapshot_hash": baseline_row["reconstructed_snapshot_hash"],
        "summary": summary,
        "candidates": [candidate.to_dict() for candidate in scored],
    }
    selection_payload = {
        "config_hash": EXPECTED_CONFIG_HASH,
        "snapshot_hash": baseline_row["reconstructed_snapshot_hash"],
        "scenario": scenario_index,
        "scenario_seed": seed,
        "duration": DURATION,
        "selected": selected,
    }
    _atomic_write_json(universe_path, universe_payload)
    _atomic_write_json(selection_path, selection_payload)
    return selection_payload, summary


def _evaluate_atomic_scenario(
    config: SystemConfig,
    run_dir: Path,
    scenario_index: int,
) -> dict[str, Any]:
    scenario_directory = _scenario_dir(run_dir, scenario_index)
    baseline = json.loads(
        (scenario_directory / "baseline_integrity.json").read_text(encoding="utf-8")
    )
    selection = json.loads(
        (scenario_directory / "atomic_selection.json").read_text(encoding="utf-8")
    )["selected"]
    result_dir = scenario_directory / "atomic_results"
    result_dir.mkdir(parents=True, exist_ok=True)
    scheduler = HeuristicCSIAwareScheduler(config)
    expected_layer2 = heuristic_layer2_checksum(scheduler, config)
    env = make_stage1_env(
        config,
        make_stage1_scenario(config, scenario_seed(scenario_index)),
        hbf_mode="fixed_direction_rank_one_communication_repair",
        scheduler=scheduler,
    )
    snapshot = env.get_full_snapshot()
    snapshot_hash = _snapshot_hash(snapshot)
    if snapshot_hash != baseline["reconstructed_snapshot_hash"]:
        raise RuntimeError("audit blocked by baseline-state mismatch")
    previous = env.previous_indices.copy()
    completed = 0
    invalid = 0
    for selected in selection:
        candidate = AtomicCandidate.from_dict(selected)
        result_path = result_dir / f"{int(selected['cumulative_index']):03d}_{candidate.candidate_id}.json"
        if _valid_existing_result(result_path, candidate.candidate_id, candidate.final_placement_hash):
            row = json.loads(result_path.read_text(encoding="utf-8"))
            completed += 1
            invalid += int(not _as_bool(row.get("scientifically_valid")))
            continue
        placement = candidate.placement(previous, config)
        common = {
            **selected,
            "scenario": scenario_index,
            "scenario_seed": scenario_seed(scenario_index),
            "candidate_class": "atomic",
        }
        try:
            row = _evaluate_exact_candidate(
                env,
                snapshot,
                baseline,
                placement,
                common,
                expected_layer2,
            )
        except Exception:
            row = _failed_candidate_row(common, traceback.format_exc())
        _atomic_write_json(result_path, row)
        completed += 1
        invalid += int(not _as_bool(row.get("scientifically_valid")))
        _write_scenario_progress(
            scenario_directory,
            "atomic",
            completed,
            len(selection),
            invalid,
        )
    manifest = {
        "scenario": scenario_index,
        "phase": "atomic",
        "expected": len(selection),
        "completed": completed,
        "invalid": invalid,
        "complete": completed == len(selection),
        "worker_pid": os.getpid(),
        "updated_at": datetime.now().astimezone().isoformat(),
    }
    _atomic_write_json(scenario_directory / "atomic_completion_manifest.json", manifest)
    return manifest


def _evaluate_coordinated_scenario(
    config: SystemConfig,
    run_dir: Path,
    scenario_index: int,
) -> dict[str, Any]:
    scenario_directory = _scenario_dir(run_dir, scenario_index)
    selection_path = scenario_directory / "coordinated_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))["selected"]
    result_dir = scenario_directory / "coordinated_results"
    result_dir.mkdir(parents=True, exist_ok=True)
    if not selection:
        manifest = {
            "scenario": scenario_index,
            "phase": "coordinated",
            "expected": 0,
            "completed": 0,
            "invalid": 0,
            "complete": True,
            "worker_pid": os.getpid(),
            "updated_at": datetime.now().astimezone().isoformat(),
        }
        _atomic_write_json(
            scenario_directory / "coordinated_completion_manifest.json", manifest
        )
        return manifest
    baseline = json.loads(
        (scenario_directory / "baseline_integrity.json").read_text(encoding="utf-8")
    )
    scheduler = HeuristicCSIAwareScheduler(config)
    expected_layer2 = heuristic_layer2_checksum(scheduler, config)
    env = make_stage1_env(
        config,
        make_stage1_scenario(config, scenario_seed(scenario_index)),
        hbf_mode="fixed_direction_rank_one_communication_repair",
        scheduler=scheduler,
    )
    snapshot = env.get_full_snapshot()
    if _snapshot_hash(snapshot) != baseline["reconstructed_snapshot_hash"]:
        raise RuntimeError("audit blocked by baseline-state mismatch")
    previous = env.previous_indices.copy()
    completed = 0
    invalid = 0
    for pair_index, selected in enumerate(selection, start=1):
        candidate = CoordinatedCandidate.from_dict(selected)
        result_path = result_dir / f"{pair_index:03d}_{candidate.candidate_id}.json"
        if _valid_existing_result(result_path, candidate.candidate_id, candidate.final_placement_hash):
            row = json.loads(result_path.read_text(encoding="utf-8"))
            completed += 1
            invalid += int(not _as_bool(row.get("scientifically_valid")))
            continue
        placement = candidate.placement(previous, config)
        common = {
            "scenario": scenario_index,
            "scenario_seed": scenario_seed(scenario_index),
            "candidate_id": candidate.candidate_id,
            "candidate_class": "coordinated_two_fa",
            "pair_index": pair_index,
            "first_atomic_candidate_id": candidate.first.candidate_id,
            "second_atomic_candidate_id": candidate.second.candidate_id,
            "first_fa_index": candidate.first.fa_index,
            "second_fa_index": candidate.second.fa_index,
            "first_displacement": candidate.first.displacement,
            "second_displacement": candidate.second.displacement,
            "final_placement_hash": candidate.final_placement_hash,
            "selection_basis": candidate.selection_basis,
            "pair_score": candidate.pair_score,
        }
        try:
            row = _evaluate_exact_candidate(
                env,
                snapshot,
                baseline,
                placement,
                common,
                expected_layer2,
            )
        except Exception:
            row = _failed_candidate_row(common, traceback.format_exc())
        _atomic_write_json(result_path, row)
        completed += 1
        invalid += int(not _as_bool(row.get("scientifically_valid")))
        _write_scenario_progress(
            scenario_directory,
            "coordinated",
            completed,
            len(selection),
            invalid,
        )
    manifest = {
        "scenario": scenario_index,
        "phase": "coordinated",
        "expected": len(selection),
        "completed": completed,
        "invalid": invalid,
        "complete": completed == len(selection),
        "worker_pid": os.getpid(),
        "updated_at": datetime.now().astimezone().isoformat(),
    }
    _atomic_write_json(
        scenario_directory / "coordinated_completion_manifest.json", manifest
    )
    return manifest


def _evaluate_exact_candidate(
    env: Any,
    snapshot: dict[str, Any],
    baseline: dict[str, Any],
    placement: np.ndarray,
    common: dict[str, Any],
    expected_layer2: str,
) -> dict[str, Any]:
    env.restore_full_snapshot(snapshot)
    restored_hash = _snapshot_hash(env.get_full_snapshot())
    layer2_start = heuristic_layer2_checksum(env.scheduler, env.config)
    result = env.step_top(TopAction(placement, DURATION))
    audit = _exact_pipeline_audit(env)
    layer2_end = heuristic_layer2_checksum(env.scheduler, env.config)
    frozen_pass = expected_layer2 == layer2_start == layer2_end
    snapshot_pass = restored_hash == baseline["reconstructed_snapshot_hash"]
    config_pass = config_hash(env.config) == EXPECTED_CONFIG_HASH
    audit["frozen_layer2_identity_pass"] = frozen_pass
    audit["snapshot_restore_pass"] = snapshot_pass
    audit["config_identity_pass"] = config_pass
    audit["scientifically_valid"] = bool(
        audit["scientifically_valid"] and frozen_pass and snapshot_pass and config_pass
    )
    qos = _cycle_qos(result, env.config)
    switching = compute_switching_cost(
        np.asarray(snapshot["previous_indices"]), placement, env.config
    )
    return {
        **common,
        "duration": DURATION,
        "restored_snapshot_hash": restored_hash,
        "arrival_rng_start_hash": _hash_value(snapshot["traffic_rng_state"]),
        "scene_rng_start_hash": _hash_value(snapshot["scene_rng_state"]),
        "queue_start_hash": _hash_array(snapshot["queue_lengths"]),
        "frozen_layer2_identity_hash": expected_layer2,
        "top_reward": float(result.reward),
        "stay_reward": float(baseline["stay_reward"]),
        "delta_top_reward": float(result.reward - float(baseline["stay_reward"])),
        "isac_utility": _isac_utility(result),
        "delta_isac_utility": float(
            _isac_utility(result) - float(baseline["stay_isac_utility"])
        ),
        "sensing": float(result.sensing_avg),
        "delta_sensing": float(result.sensing_avg - float(baseline["stay_sensing"])),
        "rate_violation": float(qos["qos_violation"]),
        "delta_rate_violation": float(
            qos["qos_violation"] - float(baseline["stay_rate_violation"])
        ),
        "rate_mean": float(np.mean(result.rate_avg)),
        "rate_mean_active": float(qos["rate_mean_active"]),
        "active_qos_satisfaction": float(qos["active_qos_satisfaction"]),
        "service_coverage": float(qos["service_coverage"]),
        "scheduled_user_count": float(qos["scheduled_user_count"]),
        "queue_end": float(np.sum(result.queue_lengths)),
        "delta_queue_end": float(
            np.sum(result.queue_lengths) - float(baseline["stay_queue_end"])
        ),
        "queue_arrivals": float(np.sum(result.queue_arrivals)),
        "served_bits": float(np.sum(result.served_bits)),
        "dropped_bits": float(np.sum(result.dropped_bits)),
        "switching_time": float(result.tau_sw),
        "switching_energy": float(result.e_sw),
        "switching_distance": float(switching["total_distance"]),
        "moved_fa_count": int(switching["moved_fa_count"]),
        "changed_active_port_count": int(switching["moved_active_port_count"]),
        "positive_move": bool(
            audit["scientifically_valid"]
            and result.reward - float(baseline["stay_reward"]) > POSITIVE_TOLERANCE
        ),
        "error": "",
        **audit,
    }


def _failed_candidate_row(common: dict[str, Any], error: str) -> dict[str, Any]:
    flags = {
        "fd_status_pass": False,
        "hbf_status_pass": False,
        "hbf_power_match_pass": False,
        "backend_dataflow_pass": False,
        "queue_conservation_pass": False,
        "finite_metrics": False,
        "layer1_no_gap_pass": False,
        "fd_exact_pipeline_pass": False,
        "switching_exact_pipeline_pass": False,
        "frozen_layer2_identity_pass": False,
        "snapshot_restore_pass": False,
        "config_identity_pass": False,
        "scientifically_valid": False,
        "positive_move": False,
    }
    return {**common, **flags, "error": error}


def _valid_existing_result(path: Path, candidate_id: str, final_hash: str) -> bool:
    if not path.is_file():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("candidate_id") != candidate_id:
        raise RuntimeError(f"resume candidate mismatch in {path}")
    if payload.get("final_placement_hash") != final_hash:
        raise RuntimeError(f"resume placement mismatch in {path}")
    return True


def _write_scenario_progress(
    scenario_directory: Path,
    phase: str,
    completed: int,
    expected: int,
    invalid: int,
) -> None:
    _atomic_write_json(
        scenario_directory / "progress.json",
        {
            "phase": phase,
            "completed": completed,
            "expected": expected,
            "invalid": invalid,
            "worker_pid": os.getpid(),
            "updated_at": datetime.now().astimezone().isoformat(),
        },
    )


def _scenario_dir(run_dir: Path, scenario_index: int) -> Path:
    path = run_dir / f"scenario_{scenario_index:02d}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(_jsonable(payload), indent=2, sort_keys=True))


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_csv_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    if not rows:
        _atomic_write_text(path, "")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(_jsonable(row))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def _load_result_rows(run_dir: Path, result_kind: str) -> list[dict[str, Any]]:
    directory_name = "atomic_results" if result_kind == "atomic" else "coordinated_results"
    rows: list[dict[str, Any]] = []
    keys: set[tuple[int, str]] = set()
    hashes: set[tuple[int, str]] = set()
    for scenario_index in range(SCENARIO_COUNT):
        result_directory = _scenario_dir(run_dir, scenario_index) / directory_name
        if not result_directory.is_dir():
            continue
        for path in sorted(result_directory.glob("*.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            key = (int(row["scenario"]), str(row["candidate_id"]))
            placement_key = (int(row["scenario"]), str(row["final_placement_hash"]))
            if key in keys or placement_key in hashes:
                raise RuntimeError("duplicate candidate row or final placement during resume")
            keys.add(key)
            hashes.add(placement_key)
            rows.append(row)
    index_name = "cumulative_index" if result_kind == "atomic" else "pair_index"
    return sorted(rows, key=lambda row: (int(row["scenario"]), int(row[index_name])))


def _consolidate_results(run_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    atomic_rows = _load_result_rows(run_dir, "atomic")
    coordinated_rows = _load_result_rows(run_dir, "coordinated")
    _write_csv_atomic(run_dir / "exact_candidate_results.csv", atomic_rows)
    _write_csv_atomic(run_dir / "coordinated_pair_results.csv", coordinated_rows)
    return atomic_rows, coordinated_rows


def _progress_counts(run_dir: Path, phase: str) -> tuple[int, int, dict[int, int]]:
    completed = 0
    expected = 0
    pids: dict[int, int] = {}
    for scenario_index in range(SCENARIO_COUNT):
        path = _scenario_dir(run_dir, scenario_index) / "progress.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("phase") != phase:
            continue
        completed += int(payload.get("completed", 0))
        expected += int(payload.get("expected", 0))
        pids[scenario_index] = int(payload.get("worker_pid", 0))
    return completed, expected, pids


def _run_scenario_pool(
    config: SystemConfig,
    run_dir: Path,
    workers: int,
    phase: str,
    scenario_indices: list[int],
) -> list[dict[str, Any]]:
    if not scenario_indices:
        return []
    worker_function = (
        _evaluate_atomic_scenario if phase == "atomic" else _evaluate_coordinated_scenario
    )
    manifests: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(workers, len(scenario_indices))) as executor:
        futures = {
            executor.submit(worker_function, config, run_dir, scenario_index): scenario_index
            for scenario_index in scenario_indices
        }
        last_log = 0.0
        while futures:
            done, _ = wait(tuple(futures), timeout=10.0, return_when=FIRST_COMPLETED)
            for future in done:
                scenario_index = futures.pop(future)
                manifest = future.result()
                manifests.append(manifest)
                print(
                    f"[coverage:{phase}] scenario {scenario_index + 1}/{SCENARIO_COUNT} "
                    f"complete ({manifest['completed']}/{manifest['expected']})",
                    flush=True,
                )
            now = time.monotonic()
            if done or now - last_log >= 60.0:
                atomic_rows, coordinated_rows = _consolidate_results(run_dir)
                completed, expected, pids = _progress_counts(run_dir, phase)
                _atomic_write_json(run_dir / "worker_pids.json", pids)
                _update_status(
                    run_dir,
                    phase=phase,
                    completed_exact_candidates=len(atomic_rows),
                    completed_coordinated_candidates=len(coordinated_rows),
                    current_phase_completed=completed,
                    current_phase_expected=expected,
                )
                print(
                    f"[coverage:{phase}] durable progress {completed}/{expected}; "
                    f"atomic={len(atomic_rows)}, coordinated={len(coordinated_rows)}",
                    flush=True,
                )
                last_log = now
    _consolidate_results(run_dir)
    return manifests


def _baseline_best_rows(baseline_dir: Path) -> list[dict[str, Any]]:
    rows, _ = _load_baseline_tables(baseline_dir)
    best = []
    for scenario_index in range(SCENARIO_COUNT):
        group = [row for row in rows if int(row["scenario"]) == scenario_index]
        valid = [row for row in group if _as_bool(row["scientifically_valid"])]
        winner = max(valid, key=lambda row: float(row["delta_top_reward"]))
        best.append(
            {
                "scenario": scenario_index,
                "candidate_id": f"original_structured_{int(winner['move_index'])}",
                "candidate_class": "original_structured_8",
                "delta_top_reward": float(winner["delta_top_reward"]),
                "scientifically_valid": True,
                "move_index": int(winner["move_index"]),
            }
        )
    return best


def calculate_discovery_curve(
    baseline_best: list[dict[str, Any]],
    baseline_valid_count: int,
    atomic_rows: list[dict[str, Any]],
    coordinated_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    stages = [
        ("original_structured_8", 0, False),
        ("atomic_64", 64, False),
        ("atomic_128", 128, False),
        ("atomic_256", 256, False),
        ("atomic_256_plus_coordinated", 256, True),
    ]
    baseline_by_scenario = {int(row["scenario"]): row for row in baseline_best}
    curve = []
    for stage_name, atomic_budget, include_pairs in stages:
        atomic_subset = [
            row
            for row in atomic_rows
            if int(row.get("cumulative_index", 0)) <= atomic_budget
            and _as_bool(row.get("scientifically_valid"))
        ]
        pair_subset = [
            row
            for row in coordinated_rows
            if include_pairs and _as_bool(row.get("scientifically_valid"))
        ]
        best_advantages = []
        atomic_positive = 0
        cumulative_positive = 0
        for scenario_index in range(SCENARIO_COUNT):
            values = [
                float(baseline_by_scenario[scenario_index]["delta_top_reward"])
            ]
            atomic_values = [
                float(row["delta_top_reward"])
                for row in atomic_subset
                if int(row["scenario"]) == scenario_index
            ]
            pair_values = [
                float(row["delta_top_reward"])
                for row in pair_subset
                if int(row["scenario"]) == scenario_index
            ]
            values.extend(atomic_values)
            values.extend(pair_values)
            advantage = max(values)
            best_advantages.append(advantage)
            atomic_positive += int(
                bool(atomic_values) and max(atomic_values) > POSITIVE_TOLERANCE
            )
            cumulative_positive += int(advantage > POSITIVE_TOLERANCE)
        stats = _advantage_stats(best_advantages)
        curve.append(
            {
                "stage": stage_name,
                "original_structured_candidates_per_scenario": 8,
                "new_atomic_candidates_per_scenario": atomic_budget,
                "coordinated_candidates_included": include_pairs,
                "positive_scenario_count": cumulative_positive,
                "positive_scenario_fraction": cumulative_positive / SCENARIO_COUNT,
                "atomic_only_positive_scenario_count": atomic_positive,
                **stats,
                "valid_original_structured_evaluations": baseline_valid_count,
                "valid_new_atomic_evaluations": len(atomic_subset),
                "valid_coordinated_evaluations": len(pair_subset),
                "number_valid_exact_evaluations": baseline_valid_count
                + len(atomic_subset)
                + len(pair_subset),
            }
        )
    return curve


def _advantage_stats(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {
            "best_move_advantage_mean": np.nan,
            "best_move_advantage_median": np.nan,
            "best_move_advantage_std": np.nan,
            "best_move_advantage_p10": np.nan,
            "best_move_advantage_p90": np.nan,
            "best_move_advantage_maximum": np.nan,
        }
    return {
        "best_move_advantage_mean": float(np.mean(array)),
        "best_move_advantage_median": float(np.median(array)),
        "best_move_advantage_std": float(np.std(array)),
        "best_move_advantage_p10": float(np.quantile(array, 0.10)),
        "best_move_advantage_p90": float(np.quantile(array, 0.90)),
        "best_move_advantage_maximum": float(np.max(array)),
    }


def _first_positive_discoveries(
    baseline_dir: Path,
    atomic_rows: list[dict[str, Any]],
    coordinated_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    old_rows, _ = _load_baseline_tables(baseline_dir)
    discoveries = []
    for scenario_index in range(SCENARIO_COUNT):
        old = sorted(
            (
                row
                for row in old_rows
                if int(row["scenario"]) == scenario_index
                and _as_bool(row["scientifically_valid"])
                and float(row["delta_top_reward"]) > POSITIVE_TOLERANCE
            ),
            key=lambda row: int(row["move_index"]),
        )
        atomic = sorted(
            (
                row
                for row in atomic_rows
                if int(row["scenario"]) == scenario_index
                and _as_bool(row["scientifically_valid"])
                and float(row["delta_top_reward"]) > POSITIVE_TOLERANCE
            ),
            key=lambda row: int(row["cumulative_index"]),
        )
        coordinated = sorted(
            (
                row
                for row in coordinated_rows
                if int(row["scenario"]) == scenario_index
                and _as_bool(row["scientifically_valid"])
                and float(row["delta_top_reward"]) > POSITIVE_TOLERANCE
            ),
            key=lambda row: int(row["pair_index"]),
        )
        if old:
            row = old[0]
            stage = "original_structured_8"
            budget = f"original structured candidate {int(row['move_index']) + 1}/8"
            candidate_id = f"original_structured_{row['move_index']}"
            advantage = float(row["delta_top_reward"])
        elif atomic:
            row = atomic[0]
            index = int(row["cumulative_index"])
            stage = "atomic_64" if index <= 64 else "atomic_256"
            budget = f"{index} atomic candidates/scenario"
            candidate_id = str(row["candidate_id"])
            advantage = float(row["delta_top_reward"])
        elif coordinated:
            row = coordinated[0]
            stage = "atomic_256_plus_coordinated"
            budget = f"256 atomic + {int(row['pair_index'])} coordinated"
            candidate_id = str(row["candidate_id"])
            advantage = float(row["delta_top_reward"])
        else:
            stage = "not_discovered"
            budget = ""
            candidate_id = ""
            advantage = np.nan
        discoveries.append(
            {
                "scenario": scenario_index,
                "first_positive_stage": stage,
                "first_positive_budget": budget,
                "first_positive_candidate_id": candidate_id,
                "first_positive_advantage": advantage,
            }
        )
    return discoveries


def _per_scenario_best_rows(
    baseline_dir: Path,
    atomic_rows: list[dict[str, Any]],
    coordinated_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    discoveries = {
        int(row["scenario"]): row
        for row in _first_positive_discoveries(
            baseline_dir, atomic_rows, coordinated_rows
        )
    }
    baseline_best = {
        int(row["scenario"]): row for row in _baseline_best_rows(baseline_dir)
    }
    rows = []
    for scenario_index in range(SCENARIO_COUNT):
        expanded = [
            row
            for row in (*atomic_rows, *coordinated_rows)
            if int(row["scenario"]) == scenario_index
            and _as_bool(row.get("scientifically_valid"))
        ]
        winner = max(expanded, key=lambda row: float(row["delta_top_reward"]))
        rows.append(
            {
                "scenario": scenario_index,
                "scenario_seed": scenario_seed(scenario_index),
                "best_expanded_candidate_id": winner["candidate_id"],
                "best_expanded_candidate_class": winner["candidate_class"],
                "best_expanded_advantage": float(winner["delta_top_reward"]),
                "best_expanded_delta_sensing": float(winner["delta_sensing"]),
                "best_expanded_delta_queue_end": float(winner["delta_queue_end"]),
                "best_expanded_scientifically_valid": True,
                "original_structured_best_advantage": float(
                    baseline_best[scenario_index]["delta_top_reward"]
                ),
                **{
                    key: value
                    for key, value in discoveries[scenario_index].items()
                    if key != "scenario"
                },
            }
        )
    return rows


def _prepare_coordinated_manifests(
    config: SystemConfig,
    run_dir: Path,
    atomic_rows: list[dict[str, Any]],
) -> dict[int, int]:
    counts: dict[int, int] = {}
    for scenario_index in range(SCENARIO_COUNT):
        scenario_directory = _scenario_dir(run_dir, scenario_index)
        atomic_group = [
            row for row in atomic_rows if int(row["scenario"]) == scenario_index
        ]
        has_positive_atomic = any(
            _as_bool(row.get("scientifically_valid"))
            and float(row["delta_top_reward"]) > POSITIVE_TOLERANCE
            for row in atomic_group
        )
        selection_path = scenario_directory / "coordinated_selection.json"
        if has_positive_atomic:
            selected: list[CoordinatedCandidate] = []
        else:
            atomic_manifest = json.loads(
                (scenario_directory / "atomic_selection.json").read_text(
                    encoding="utf-8"
                )
            )["selected"]
            atomic_candidates = [
                AtomicCandidate.from_dict(row) for row in atomic_manifest
            ]
            scenario = make_stage1_scenario(config, scenario_seed(scenario_index))
            env = make_stage1_env(
                config,
                scenario,
                hbf_mode="fixed_direction_rank_one_communication_repair",
            )
            selected = construct_coordinated_candidates(
                env.previous_indices,
                config,
                atomic_candidates,
                atomic_group,
                limit=64,
            )
        payload = {
            "config_hash": EXPECTED_CONFIG_HASH,
            "scenario": scenario_index,
            "scenario_seed": scenario_seed(scenario_index),
            "skipped_due_positive_atomic": has_positive_atomic,
            "selected": [candidate.to_dict() for candidate in selected],
        }
        _atomic_write_json(selection_path, payload)
        counts[scenario_index] = len(selected)
    return counts


def _scientific_validity_summary(
    baseline_rows: list[dict[str, Any]],
    atomic_rows: list[dict[str, Any]],
    coordinated_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    exact = [*atomic_rows, *coordinated_rows]
    flags = (
        "fd_status_pass",
        "hbf_status_pass",
        "hbf_power_match_pass",
        "backend_dataflow_pass",
        "queue_conservation_pass",
        "finite_metrics",
        "layer1_no_gap_pass",
        "fd_exact_pipeline_pass",
        "switching_exact_pipeline_pass",
        "frozen_layer2_identity_pass",
        "snapshot_restore_pass",
        "config_identity_pass",
        "scientifically_valid",
    )
    return {
        "baseline_integrity_scenarios": len(baseline_rows),
        "baseline_integrity_pass_count": sum(
            _as_bool(row["baseline_integrity_pass"]) for row in baseline_rows
        ),
        "atomic_exact_evaluations": len(atomic_rows),
        "coordinated_exact_evaluations": len(coordinated_rows),
        "total_new_exact_evaluations": len(exact),
        "scientifically_valid_count": sum(
            _as_bool(row.get("scientifically_valid")) for row in exact
        ),
        "scientific_validity_rate": float(
            np.mean([_as_bool(row.get("scientifically_valid")) for row in exact])
        )
        if exact
        else 0.0,
        "flag_pass_rates": {
            flag: float(np.mean([_as_bool(row.get(flag)) for row in exact]))
            if exact
            else 0.0
            for flag in flags
        },
        "maximum_hbf_power_match_error": max(
            (
                float(row.get("max_hbf_power_match_error", 0.0) or 0.0)
                for row in exact
                if _as_bool(row.get("scientifically_valid"))
            ),
            default=0.0,
        ),
    }


def _update_status(run_dir: Path, **updates: Any) -> dict[str, Any]:
    path = run_dir / "audit_status.json"
    status = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    status.update(updates)
    status["updated_at"] = datetime.now().astimezone().isoformat()
    _atomic_write_json(path, status)
    return status


def _validate_baseline_artifacts(baseline_dir: Path) -> None:
    required = (
        "config_hash.txt",
        "port_movement_readiness.csv",
        "paired_snapshot_audit.csv",
        "port_movement_readiness_summary.json",
        "heuristic_layer2_frozen_audit.json",
    )
    missing = [name for name in required if not (baseline_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"baseline artifacts are missing: {missing}")
    if (baseline_dir / "config_hash.txt").read_text(encoding="utf-8").strip() != EXPECTED_CONFIG_HASH:
        raise RuntimeError("audit blocked by baseline-state mismatch: config hash")
    summary = json.loads(
        (baseline_dir / "port_movement_readiness_summary.json").read_text(
            encoding="utf-8"
        )
    )
    expected = {
        "scenarios": 16,
        "moves_per_scenario": 8,
        "positive_best_move_scenarios": 1,
    }
    mismatches = {
        key: (summary.get(key), value)
        for key, value in expected.items()
        if summary.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"audit blocked by baseline-state mismatch: {mismatches}")
    rows, _ = _load_baseline_tables(baseline_dir)
    seeds = {
        int(row["scenario"]): int(row["scenario_seed"])
        for row in rows
    }
    expected_seeds = {
        scenario_index: scenario_seed(scenario_index)
        for scenario_index in range(SCENARIO_COUNT)
    }
    if seeds != expected_seeds:
        raise RuntimeError("audit blocked by baseline-state mismatch: scenario seeds")


def _write_final_outputs(
    config: SystemConfig,
    config_path: Path,
    config_source_hash: str,
    baseline_dir: Path,
    run_dir: Path,
    workers: int,
    started_monotonic: float,
    prior_runtime_seconds: float,
    baseline_rows: list[dict[str, Any]],
    universe_summaries: list[dict[str, Any]],
    atomic_rows: list[dict[str, Any]],
    coordinated_rows: list[dict[str, Any]],
) -> str:
    old_rows, _ = _load_baseline_tables(baseline_dir)
    baseline_valid = sum(_as_bool(row["scientifically_valid"]) for row in old_rows)
    baseline_best = _baseline_best_rows(baseline_dir)
    curve = calculate_discovery_curve(
        baseline_best, baseline_valid, atomic_rows, coordinated_rows
    )
    best_rows = _per_scenario_best_rows(
        baseline_dir, atomic_rows, coordinated_rows
    )
    validity = _scientific_validity_summary(
        baseline_rows, atomic_rows, coordinated_rows
    )
    final_stage = curve[-1]
    if int(final_stage["positive_scenario_count"]) >= 2:
        verdict = "A. original candidate coverage was insufficient"
    else:
        verdict = "B. movement remains rarely useful under expanded coverage"
    discoveries = _first_positive_discoveries(
        baseline_dir, atomic_rows, coordinated_rows
    )
    positive_discoveries = [
        row for row in discoveries if row["first_positive_stage"] != "not_discovered"
    ]
    second_discovery = (
        positive_discoveries[1]["first_positive_budget"]
        if len(positive_discoveries) >= 2
        else "not discovered"
    )
    _write_csv_atomic(run_dir / "per_scenario_best_moves.csv", best_rows)
    _write_csv_atomic(run_dir / "cumulative_discovery_curve.csv", curve)
    _atomic_write_json(run_dir / "scientific_validity_summary.json", validity)
    source_unchanged = _file_sha256(config_path) == config_source_hash
    runtime = {
        "runtime_seconds": prior_runtime_seconds + time.monotonic() - started_monotonic,
        "prior_resumed_runtime_seconds": prior_runtime_seconds,
        "worker_count": workers,
        "baseline_scenarios": len(baseline_rows),
        "new_atomic_exact_evaluations": len(atomic_rows),
        "coordinated_exact_evaluations": len(coordinated_rows),
        "config_source_unchanged": source_unchanged,
        "config_hash_unchanged": config_hash(config) == EXPECTED_CONFIG_HASH,
        "completed_at": datetime.now().astimezone().isoformat(),
    }
    _atomic_write_json(run_dir / "runtime_summary.json", runtime)
    report_lines = [
        "MOVEMENT CANDIDATE COVERAGE AUDIT",
        "",
        f"Run directory: {run_dir.resolve()}",
        f"Accepted baseline: {baseline_dir.resolve()}",
        f"Verdict: {verdict}",
        f"Second positive discovery budget: {second_discovery}",
        "",
        "Integrity",
        f"- Baseline integrity: {sum(row['baseline_integrity_pass'] for row in baseline_rows)}/{SCENARIO_COUNT}",
        f"- Config hash: {config_hash(config)}",
        f"- Config source unchanged: {source_unchanged}",
        "- Frozen Layer 2: HeuristicCSIAwareScheduler",
        "",
        "Coverage",
        f"- Atomic universe sizes: {[row['legal_atomic_universe_size'] for row in universe_summaries]}",
    ]
    for row in curve:
        report_lines.append(
            f"- {row['stage']}: positive={row['positive_scenario_count']}/{SCENARIO_COUNT}, "
            f"atomic-only={row['atomic_only_positive_scenario_count']}/{SCENARIO_COUNT}, "
            f"mean={row['best_move_advantage_mean']}, median={row['best_move_advantage_median']}, "
            f"std={row['best_move_advantage_std']}, p10={row['best_move_advantage_p10']}, "
            f"p90={row['best_move_advantage_p90']}, max={row['best_move_advantage_maximum']}"
        )
    report_lines.extend(
        [
            "",
            "Validity and runtime",
            f"- Scientific validity: {validity['scientifically_valid_count']}/{validity['total_new_exact_evaluations']} "
            f"({validity['scientific_validity_rate']})",
            f"- Runtime seconds: {runtime['runtime_seconds']}",
            f"- Workers: {workers}",
            "",
            "Protocol confirmation",
            "- gamma_min, rate_min, movement, traffic, reward weights, FD, HBF, and frozen Layer 2 were unchanged.",
            "- No smoke, pilot, Layer-1 training, Layer-2 training, joint training, or full old-candidate reproduction ran.",
            "- The old structured-eight and new atomic candidate counts are reported separately.",
        ]
    )
    _atomic_write_text(
        run_dir / "final_coverage_audit_report.txt", "\n".join(report_lines) + "\n"
    )
    return verdict


def run_audit(args: argparse.Namespace) -> tuple[Path, str]:
    started_monotonic = time.monotonic()
    run_dir = args.run_dir or args.output_dir / (
        datetime.now().strftime("%Y%m%d_%H%M%S")
        + "_movement_candidate_coverage_audit"
    )
    run_dir.mkdir(parents=True, exist_ok=args.run_dir is not None)
    sys.stdout = _TeeStream(sys.stdout, run_dir / "stdout.log")
    sys.stderr = _TeeStream(sys.stderr, run_dir / "stderr.log")
    workers = min(max(int(args.workers), 1), 8)
    previous_status_path = run_dir / "audit_status.json"
    previous_status = (
        json.loads(previous_status_path.read_text(encoding="utf-8"))
        if previous_status_path.is_file()
        else {}
    )
    prior_runtime_seconds = float(
        previous_status.get("accumulated_runtime_seconds", 0.0)
    )
    if previous_status.get("started_at") and previous_status.get("updated_at"):
        previous_start = datetime.fromisoformat(str(previous_status["started_at"]))
        previous_end = datetime.fromisoformat(str(previous_status["updated_at"]))
        prior_runtime_seconds += max(
            (previous_end - previous_start).total_seconds(), 0.0
        )
    resume_count = int(previous_status.get("resume_count", 0)) + int(
        bool(previous_status)
    )
    config_path = args.config.resolve()
    baseline_dir = args.baseline_dir.resolve()
    config_source_hash = _file_sha256(config_path)
    config = load_stage1_config(config_path, seed=101)
    assert_fixed_stage1_config(config)
    if config_hash(config) != EXPECTED_CONFIG_HASH:
        raise RuntimeError("fixed configuration hash mismatch")
    _validate_baseline_artifacts(baseline_dir)
    if not (run_dir / "config_hash.txt").is_file():
        write_run_config_artifacts(run_dir, config_path, config)
    _atomic_write_text(run_dir / "audit.pid", f"{os.getpid()}\n")
    _update_status(
        run_dir,
        status="running",
        phase="baseline_integrity",
        parent_pid=os.getpid(),
        worker_count=workers,
        config_hash=EXPECTED_CONFIG_HASH,
        baseline_dir=str(baseline_dir),
        started_at=datetime.now().astimezone().isoformat(),
        accumulated_runtime_seconds=prior_runtime_seconds,
        resume_count=resume_count,
        training_called=False,
        smoke_called=False,
        pilot_called=False,
        joint_training_called=False,
    )
    print(f"[coverage] run directory: {run_dir.resolve()}", flush=True)
    print("[coverage] baseline integrity: one stay + one old spot-check/scenario", flush=True)

    baseline_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _baseline_integrity_worker,
                config,
                baseline_dir,
                run_dir,
                scenario_index,
            ): scenario_index
            for scenario_index in range(SCENARIO_COUNT)
        }
        for future in futures:
            row = future.result()
            baseline_rows.append(row)
            print(
                f"[coverage:baseline] scenario {int(row['scenario']) + 1}/{SCENARIO_COUNT} "
                f"pass={row['baseline_integrity_pass']}",
                flush=True,
            )
    baseline_rows.sort(key=lambda row: int(row["scenario"]))
    _write_csv_atomic(run_dir / "baseline_integrity_check.csv", baseline_rows)
    if not all(_as_bool(row["baseline_integrity_pass"]) for row in baseline_rows):
        verdict = "C. audit blocked by baseline-state mismatch"
        _update_status(run_dir, status="blocked", phase="baseline_integrity", verdict=verdict)
        _atomic_write_text(run_dir / "final_coverage_audit_report.txt", verdict + "\n")
        return run_dir, verdict

    _update_status(run_dir, phase="candidate_manifest")
    print("[coverage] constructing legal atomic universes and selections", flush=True)
    global_manifest: dict[str, Any] = {
        "config_hash": EXPECTED_CONFIG_HASH,
        "duration": DURATION,
        "displacements": list(DISPLACEMENTS),
        "stage_b_candidates_per_scenario": 64,
        "stage_c_candidates_per_scenario": 256,
        "scenarios": [],
    }
    universe_summaries = []
    for scenario_index, baseline_row in enumerate(baseline_rows):
        selection, summary = _prepare_scenario_manifest(
            config, run_dir, baseline_row, scenario_index
        )
        universe_summaries.append(summary)
        global_manifest["scenarios"].append(
            {
                "scenario": scenario_index,
                "scenario_seed": scenario_seed(scenario_index),
                "atomic_universe_file": str(
                    (_scenario_dir(run_dir, scenario_index) / "atomic_universe.json").relative_to(run_dir)
                ),
                "selection_file": str(
                    (_scenario_dir(run_dir, scenario_index) / "atomic_selection.json").relative_to(run_dir)
                ),
                "selected": selection["selected"],
            }
        )
    _atomic_write_json(run_dir / "candidate_selection_manifest.json", global_manifest)
    _write_csv_atomic(run_dir / "atomic_candidate_universe_summary.csv", universe_summaries)
    _write_csv_atomic(run_dir / "exact_candidate_results.csv", [])
    _write_csv_atomic(run_dir / "coordinated_pair_results.csv", [])

    _update_status(run_dir, phase="atomic_exact_evaluation")
    _run_scenario_pool(
        config,
        run_dir,
        workers,
        "atomic",
        list(range(SCENARIO_COUNT)),
    )
    atomic_rows, _ = _consolidate_results(run_dir)
    if len(atomic_rows) != SCENARIO_COUNT * 256:
        raise RuntimeError("atomic exact evaluation did not produce 256 rows/scenario")

    _update_status(run_dir, phase="coordinated_exact_evaluation")
    pair_counts = _prepare_coordinated_manifests(config, run_dir, atomic_rows)
    global_manifest["coordinated_candidate_counts"] = pair_counts
    global_manifest["coordinated_selection_files"] = {
        scenario_index: str(
            (_scenario_dir(run_dir, scenario_index) / "coordinated_selection.json").relative_to(run_dir)
        )
        for scenario_index in range(SCENARIO_COUNT)
    }
    _atomic_write_json(run_dir / "candidate_selection_manifest.json", global_manifest)
    _run_scenario_pool(
        config,
        run_dir,
        workers,
        "coordinated",
        [scenario_index for scenario_index, count in pair_counts.items() if count > 0],
    )
    atomic_rows, coordinated_rows = _consolidate_results(run_dir)

    verdict = _write_final_outputs(
        config,
        config_path,
        config_source_hash,
        baseline_dir,
        run_dir,
        workers,
        started_monotonic,
        prior_runtime_seconds,
        baseline_rows,
        universe_summaries,
        atomic_rows,
        coordinated_rows,
    )
    _update_status(run_dir, status="complete", phase="complete", verdict=verdict)
    print(f"[coverage] {verdict}", flush=True)
    return run_dir, verdict


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    try:
        run_audit(args)
    except Exception:
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(run_dir / "audit_traceback.log", traceback.format_exc())
            _update_status(
                run_dir,
                status="failed",
                phase="failed",
                error=traceback.format_exc(),
            )
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
