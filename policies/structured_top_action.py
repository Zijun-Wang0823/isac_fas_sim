from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from core.ports import repair_or_raise_invalid_ports
from core.types import SystemConfig, TopAction


@dataclass
class StructuredTopAction:
    move_gate: int
    moved_fas: np.ndarray
    moved_port_slots: list[np.ndarray]
    delta_ports: list[np.ndarray]
    duration: int

    def __post_init__(self) -> None:
        self.move_gate = int(self.move_gate)
        self.moved_fas = np.asarray(self.moved_fas, dtype=np.int64)
        self.moved_port_slots = [
            np.asarray(slots, dtype=np.int64) for slots in self.moved_port_slots
        ]
        self.delta_ports = [
            np.asarray(deltas, dtype=np.int64) for deltas in self.delta_ports
        ]
        self.duration = int(self.duration)

    def validate(self, config: SystemConfig) -> None:
        if self.move_gate not in {0, 1}:
            raise ValueError("move_gate must be 0 or 1")
        if int(self.duration) not in set(config.top_duration_choices):
            raise ValueError("duration is outside the configured duration choices")
        if self.move_gate == 0:
            return
        if self.moved_fas.ndim != 1:
            raise ValueError("moved_fas must be a 1D array")
        if self.moved_fas.size == 0:
            raise ValueError("move action must select at least one FA")
        if self.moved_fas.size > config.max_moved_fas_per_epoch:
            raise ValueError("too many FAs selected for movement")
        if np.unique(self.moved_fas).size != self.moved_fas.size:
            raise ValueError("moved_fas must not contain duplicates")
        if np.any(self.moved_fas < 0) or np.any(self.moved_fas >= config.num_fa):
            raise ValueError("moved_fas contains out-of-range indices")
        if len(self.moved_port_slots) != self.moved_fas.size:
            raise ValueError("moved_port_slots length must match moved_fas")
        if len(self.delta_ports) != self.moved_fas.size:
            raise ValueError("delta_ports length must match moved_fas")
        valid_deltas = set(int(x) for x in config.top_move_deltas)
        for slots, deltas in zip(self.moved_port_slots, self.delta_ports):
            if slots.ndim != 1 or deltas.ndim != 1 or slots.size != deltas.size:
                raise ValueError("slot and delta arrays must be 1D with equal length")
            if slots.size == 0:
                raise ValueError("each selected FA must move at least one active port")
            if slots.size > config.max_moved_active_ports_per_fa:
                raise ValueError("too many active ports selected on one FA")
            if np.unique(slots).size != slots.size:
                raise ValueError("moved active-port slots must be unique")
            if np.any(slots < 0) or np.any(slots >= config.num_active_ports_per_fa):
                raise ValueError("moved active-port slot is out of range")
            if any(int(delta) not in valid_deltas for delta in deltas):
                raise ValueError("delta_ports contains an invalid local displacement")


def structured_action_to_top_action(
    previous_indices: np.ndarray,
    action: StructuredTopAction,
    config: SystemConfig,
) -> TopAction:
    action.validate(config)
    previous = repair_or_raise_invalid_ports(previous_indices, config)
    if action.move_gate == 0:
        return TopAction(port_indices=previous.copy(), duration=action.duration)

    current = previous.copy()
    for fa_idx, slots, deltas in zip(
        action.moved_fas, action.moved_port_slots, action.delta_ports
    ):
        row = current[int(fa_idx)].copy()
        for slot, delta in zip(slots, deltas):
            old_value = int(row[int(slot)])
            occupied = {int(value) for idx, value in enumerate(row) if idx != int(slot)}
            proposed = int(np.clip(old_value + int(delta), 0, config.num_candidate_ports - 1))
            row[int(slot)] = _nearest_valid_index(
                proposed,
                occupied,
                config.num_candidate_ports,
            )
        current[int(fa_idx)] = np.sort(row)
    return TopAction(port_indices=repair_or_raise_invalid_ports(current, config), duration=action.duration)


def sample_structured_local_move(
    previous_indices: np.ndarray,
    config: SystemConfig,
    rng: np.random.Generator,
    *,
    force_move: bool = False,
    duration: int | None = None,
) -> StructuredTopAction:
    previous = repair_or_raise_invalid_ports(previous_indices, config)
    duration_choices = np.asarray(config.top_duration_choices, dtype=np.int64)
    chosen_duration = int(rng.choice(duration_choices)) if duration is None else int(duration)
    if not force_move and rng.random() >= config.top_explore_move_prob_initial:
        return StructuredTopAction(
            move_gate=0,
            moved_fas=np.zeros(0, dtype=np.int64),
            moved_port_slots=[],
            delta_ports=[],
            duration=chosen_duration,
        )

    max_fas = min(config.max_moved_fas_per_epoch, config.num_fa)
    num_fas = int(rng.integers(1, max_fas + 1))
    moved_fas = np.sort(rng.choice(config.num_fa, size=num_fas, replace=False))
    moved_port_slots: list[np.ndarray] = []
    delta_ports: list[np.ndarray] = []
    deltas = np.asarray(config.top_move_deltas, dtype=np.int64)
    for fa_idx in moved_fas:
        max_slots = min(
            config.max_moved_active_ports_per_fa,
            config.num_active_ports_per_fa,
        )
        num_slots = int(rng.integers(1, max_slots + 1))
        slots = np.sort(
            rng.choice(config.num_active_ports_per_fa, size=num_slots, replace=False)
        )
        selected_deltas = rng.choice(deltas, size=num_slots, replace=True)
        moved_port_slots.append(slots.astype(np.int64))
        delta_ports.append(selected_deltas.astype(np.int64))

    candidate = StructuredTopAction(
        move_gate=1,
        moved_fas=moved_fas,
        moved_port_slots=moved_port_slots,
        delta_ports=delta_ports,
        duration=chosen_duration,
    )
    top_action = structured_action_to_top_action(previous, candidate, config)
    if force_move and np.array_equal(top_action.port_indices, previous):
        candidate = _first_feasible_single_move(previous, config, chosen_duration)
        repaired = structured_action_to_top_action(previous, candidate, config)
        if np.array_equal(repaired.port_indices, previous):
            raise RuntimeError("forced structured move repaired to a stay action")
    return candidate


def count_changed_fas(previous_indices: np.ndarray, current_indices: np.ndarray) -> int:
    previous = np.sort(np.asarray(previous_indices, dtype=np.int64), axis=1)
    current = np.sort(np.asarray(current_indices, dtype=np.int64), axis=1)
    return int(np.count_nonzero(np.any(previous != current, axis=1)))


def count_changed_active_ports(previous_row: Iterable[int], current_row: Iterable[int]) -> int:
    previous = np.sort(np.asarray(list(previous_row), dtype=np.int64))
    current = np.sort(np.asarray(list(current_row), dtype=np.int64))
    return int(previous.size - np.intersect1d(previous, current).size)


def _nearest_valid_index(
    proposed: int,
    occupied: set[int],
    num_candidate_ports: int,
) -> int:
    proposed = int(np.clip(proposed, 0, num_candidate_ports - 1))
    if proposed not in occupied:
        return proposed
    for radius in range(1, num_candidate_ports):
        lower = proposed - radius
        upper = proposed + radius
        if lower >= 0 and lower not in occupied:
            return lower
        if upper < num_candidate_ports and upper not in occupied:
            return upper
    raise ValueError("no valid candidate index remains after collision resolution")


def _first_feasible_single_move(
    previous: np.ndarray,
    config: SystemConfig,
    duration: int,
) -> StructuredTopAction:
    for fa_idx in range(config.num_fa):
        for slot in range(config.num_active_ports_per_fa):
            old = int(previous[fa_idx, slot])
            for delta in config.top_move_deltas:
                proposed = int(np.clip(old + int(delta), 0, config.num_candidate_ports - 1))
                if proposed != old and proposed not in set(
                    int(v) for i, v in enumerate(previous[fa_idx]) if i != slot
                ):
                    return StructuredTopAction(
                        move_gate=1,
                        moved_fas=np.asarray([fa_idx], dtype=np.int64),
                        moved_port_slots=[np.asarray([slot], dtype=np.int64)],
                        delta_ports=[np.asarray([int(delta)], dtype=np.int64)],
                        duration=duration,
                    )
    raise ValueError("could not find a feasible non-stay local move")
