from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.ports import index_to_coordinate, repair_or_raise_invalid_ports
from core.continuous_ports import (
    continuous_positions_to_coordinates,
    validate_continuous_positions,
)
from core.types import SystemConfig


@dataclass(frozen=True)
class HBFHardwareConfig:
    architecture: str
    num_physical_fas: int
    active_elements_per_fa: int
    fas_per_cluster: int
    rf_chains_per_cluster: int
    num_rf_chains: int
    elements_per_ttd: int
    ttd_enabled: bool
    ttd_grouping: str
    group_to_rf_assignment: str
    phase_shifter_per_element: bool
    ttd_max_delay_s: float
    ttd_resolution_s: float
    phase_resolution_bits: int
    max_iterations: int
    convergence_tolerance: float
    num_initializations: int
    assignment_update_period: int
    allow_empty_rf_chains: bool
    power_match_tolerance: float

    @classmethod
    def from_system_config(cls, config: SystemConfig) -> "HBFHardwareConfig":
        architecture = str(config.hbf_architecture)
        if architecture == "per_fa_subarray":
            architecture = "legacy_fixed_ps"
        num_rf = (
            config.num_rf_chains
            if config.hbf_num_rf_chains is None
            else int(config.hbf_num_rf_chains)
        )
        return cls(
            architecture=architecture,
            num_physical_fas=config.num_fa,
            active_elements_per_fa=config.num_active_ports_per_fa,
            fas_per_cluster=config.hbf_fas_per_cluster,
            rf_chains_per_cluster=config.hbf_rf_chains_per_cluster,
            num_rf_chains=num_rf,
            elements_per_ttd=config.hbf_elements_per_ttd,
            ttd_enabled=config.hbf_ttd_enabled,
            ttd_grouping=config.hbf_ttd_grouping,
            group_to_rf_assignment=config.hbf_group_to_rf_assignment,
            phase_shifter_per_element=config.hbf_phase_shifter_per_element,
            ttd_max_delay_s=config.hbf_ttd_max_delay_s,
            ttd_resolution_s=config.hbf_ttd_resolution_s,
            phase_resolution_bits=config.hbf_phase_resolution_bits,
            max_iterations=config.hbf_max_iterations,
            convergence_tolerance=config.hbf_convergence_tolerance,
            num_initializations=config.hbf_num_initializations,
            assignment_update_period=config.hbf_assignment_update_period,
            allow_empty_rf_chains=config.hbf_allow_empty_rf_chains,
            power_match_tolerance=config.hbf_power_match_tolerance,
        )

    @property
    def num_clusters(self) -> int:
        return self.num_physical_fas // self.fas_per_cluster

    @property
    def ttd_groups_per_fa(self) -> int:
        if not self.ttd_enabled:
            return 1
        return self.active_elements_per_fa // self.elements_per_ttd

    @property
    def total_ttd_full_array(self) -> int:
        return self.num_physical_fas * self.ttd_groups_per_fa

    @property
    def total_phase_shifters_full_array(self) -> int:
        return self.num_physical_fas * self.active_elements_per_fa


@dataclass
class AvailableArrayView:
    original_fa_index: np.ndarray
    branch_index: np.ndarray
    candidate_port_index: np.ndarray
    coordinates: np.ndarray
    full_array_flat_index: np.ndarray
    local_row_index: np.ndarray
    cluster_index: np.ndarray
    ttd_group_index: np.ndarray
    allowed_rf_chain_indices: np.ndarray
    num_physical_fas: int
    full_array_num_elements: int

    def __post_init__(self) -> None:
        for name in (
            "original_fa_index",
            "branch_index",
            "candidate_port_index",
            "full_array_flat_index",
            "local_row_index",
            "cluster_index",
            "ttd_group_index",
            "allowed_rf_chain_indices",
        ):
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.int64))
        self.coordinates = np.asarray(self.coordinates, dtype=float)
        n = self.original_fa_index.size
        for name in (
            "branch_index",
            "candidate_port_index",
            "full_array_flat_index",
            "local_row_index",
            "cluster_index",
            "ttd_group_index",
        ):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have shape [num_available_elements]")
        if self.coordinates.ndim != 2 or self.coordinates.shape[0] != n:
            raise ValueError("coordinates must have shape [num_available_elements, dimension]")
        if self.allowed_rf_chain_indices.ndim != 2 or self.allowed_rf_chain_indices.shape[0] != n:
            raise ValueError(
                "allowed_rf_chain_indices must have shape [num_available_elements, R]"
            )
        if np.unique(self.full_array_flat_index).size != n:
            raise ValueError("full_array_flat_index must be unique")
        if not np.array_equal(self.local_row_index, np.arange(n)):
            raise ValueError("local_row_index must enumerate available rows")
        if np.any(self.original_fa_index < 0) or np.any(
            self.original_fa_index >= self.num_physical_fas
        ):
            raise ValueError("available rows lost original physical FA identity")

    @property
    def num_available_elements(self) -> int:
        return int(self.original_fa_index.size)

    @property
    def active_ttd_groups(self) -> np.ndarray:
        return np.unique(self.ttd_group_index)


@dataclass
class HBFAnalogParameters:
    phase_rad: np.ndarray
    delay_s: np.ndarray
    group_to_rf: np.ndarray

    def __post_init__(self) -> None:
        self.phase_rad = np.asarray(self.phase_rad, dtype=float)
        self.delay_s = np.asarray(self.delay_s, dtype=float)
        self.group_to_rf = np.asarray(self.group_to_rf, dtype=np.int64)

    def copy(self) -> "HBFAnalogParameters":
        return HBFAnalogParameters(
            self.phase_rad.copy(), self.delay_s.copy(), self.group_to_rf.copy()
        )


def build_available_array_view(
    config: SystemConfig,
    port_indices: np.ndarray | None = None,
    *,
    continuous_positions_meters: np.ndarray | None = None,
    coordinates: np.ndarray | None = None,
    available_mask: np.ndarray | None = None,
    full_element_to_group: np.ndarray | None = None,
    original_fa_index: np.ndarray | None = None,
    branch_index: np.ndarray | None = None,
    candidate_port_index: np.ndarray | None = None,
    full_array_flat_index: np.ndarray | None = None,
) -> AvailableArrayView:
    """Build an available-row view without changing the physical system config."""

    if config.port_position_mode == "continuous":
        if continuous_positions_meters is None:
            raise ValueError(
                "continuous mode requires continuous_positions_meters"
            )
        continuous = validate_continuous_positions(
            continuous_positions_meters, config
        )
        ports = np.tile(
            np.arange(config.num_active_ports_per_fa, dtype=np.int64),
            (config.num_fa, 1),
        )
        full_coordinates = continuous_positions_to_coordinates(continuous, config)
    else:
        if continuous_positions_meters is not None:
            raise ValueError(
                "continuous_positions_meters is invalid in discrete mode"
            )
        if port_indices is None:
            raise ValueError("discrete mode requires port_indices")
        ports = repair_or_raise_invalid_ports(port_indices, config)
        full_coordinates = index_to_coordinate(ports, config)
    hardware = HBFHardwareConfig.from_system_config(config)
    n_full = config.num_active_ports
    standard_fa = np.repeat(np.arange(config.num_fa), config.num_active_ports_per_fa)
    standard_branch = np.tile(
        np.arange(config.num_active_ports_per_fa), config.num_fa
    )
    standard_candidate = ports.reshape(-1)
    standard_flat = np.arange(n_full)
    if original_fa_index is None:
        row_fa = standard_fa
        row_branch = standard_branch
        row_candidate = standard_candidate
        row_flat = standard_flat
        row_coordinates = full_coordinates if coordinates is None else np.asarray(coordinates, dtype=float)
    else:
        row_fa = np.asarray(original_fa_index, dtype=np.int64)
        row_branch = np.asarray(branch_index, dtype=np.int64)
        row_candidate = np.asarray(candidate_port_index, dtype=np.int64)
        row_flat = np.asarray(full_array_flat_index, dtype=np.int64)
        if coordinates is None:
            row_coordinates = full_coordinates[row_flat]
        else:
            row_coordinates = np.asarray(coordinates, dtype=float)
    n_rows = row_fa.size
    for name, values in (
        ("branch_index", row_branch),
        ("candidate_port_index", row_candidate),
        ("full_array_flat_index", row_flat),
    ):
        if values.shape != (n_rows,):
            raise ValueError(f"{name} metadata shape mismatch")
    if row_coordinates.ndim != 2 or row_coordinates.shape[0] != n_rows:
        raise ValueError("coordinates metadata shape mismatch")

    if available_mask is None:
        keep = np.ones(n_rows, dtype=bool)
    else:
        mask = np.asarray(available_mask, dtype=bool)
        if mask.shape != (n_full,):
            raise ValueError("available_mask must use full-array row indexing")
        keep = mask[row_flat]
    row_fa = row_fa[keep]
    row_branch = row_branch[keep]
    row_candidate = row_candidate[keep]
    row_flat = row_flat[keep]
    row_coordinates = row_coordinates[keep]

    if full_element_to_group is not None:
        full_groups = np.asarray(full_element_to_group, dtype=np.int64)
        if full_groups.shape != (n_full,):
            raise ValueError("full_element_to_group must have shape [full_array_num_elements]")
        groups = full_groups[row_flat]
    else:
        groups = np.full(row_fa.size, -1, dtype=np.int64)
        groups_per_fa = hardware.ttd_groups_per_fa
        q = hardware.elements_per_ttd if hardware.ttd_enabled else config.num_active_ports_per_fa
        for fa in range(config.num_fa):
            rows = np.flatnonzero(row_fa == fa)
            if not rows.size:
                continue
            if hardware.ttd_grouping == "sorted_physical_position":
                order = np.lexsort((row_branch[rows], row_candidate[rows], row_coordinates[rows, 0]))
            else:
                order = np.argsort(row_candidate[rows], kind="stable")
            sorted_rows = rows[order]
            for rank, row in enumerate(sorted_rows):
                local_group = min(rank // q, groups_per_fa - 1)
                groups[row] = fa * groups_per_fa + local_group

    if hardware.architecture == "fully_connected_upper_bound":
        clusters = np.zeros(row_fa.size, dtype=np.int64)
        allowed = np.repeat(
            np.arange(hardware.num_rf_chains, dtype=np.int64)[None, :],
            row_fa.size,
            axis=0,
        )
    elif hardware.architecture == "legacy_fixed_ps":
        clusters = row_fa.copy()
        allowed = np.minimum(row_fa, hardware.num_rf_chains - 1)[:, None]
    else:
        clusters = row_fa // hardware.fas_per_cluster
        first_rf = clusters * hardware.rf_chains_per_cluster
        allowed = first_rf[:, None] + np.arange(hardware.rf_chains_per_cluster)[None, :]
    if np.any(allowed < 0) or np.any(allowed >= hardware.num_rf_chains):
        raise ValueError("an available element connects outside its physical cluster")
    return AvailableArrayView(
        original_fa_index=row_fa,
        branch_index=row_branch,
        candidate_port_index=row_candidate,
        coordinates=row_coordinates,
        full_array_flat_index=row_flat,
        local_row_index=np.arange(row_fa.size),
        cluster_index=clusters,
        ttd_group_index=groups,
        allowed_rf_chain_indices=allowed,
        num_physical_fas=config.num_fa,
        full_array_num_elements=n_full,
    )


def default_group_to_rf_assignment(
    view: AvailableArrayView, hardware: HBFHardwareConfig
) -> np.ndarray:
    assignment = np.full(hardware.total_ttd_full_array, -1, dtype=np.int64)
    for cluster in range(hardware.num_clusters):
        rows = np.flatnonzero(view.cluster_index == cluster)
        if not rows.size:
            continue
        groups = np.unique(view.ttd_group_index[rows])
        first_chain = cluster * hardware.rf_chains_per_cluster
        for offset, group in enumerate(groups):
            assignment[int(group)] = first_chain + offset % hardware.rf_chains_per_cluster
    validate_group_assignment(view, hardware, assignment)
    return assignment


def validate_group_assignment(
    view: AvailableArrayView,
    hardware: HBFHardwareConfig,
    assignment: np.ndarray,
) -> None:
    values = np.asarray(assignment, dtype=np.int64)
    if values.shape != (hardware.total_ttd_full_array,):
        raise ValueError("group_to_rf has the wrong number of physical TTD groups")
    for group in view.active_ttd_groups:
        rows = np.flatnonzero(view.ttd_group_index == group)
        chain = int(values[int(group)])
        if chain < 0:
            raise ValueError("every nonempty TTD group must be assigned to one RF chain")
        if not np.all(np.any(view.allowed_rf_chain_indices[rows] == chain, axis=1)):
            raise ValueError("TTD group assignment crosses a cluster boundary")
