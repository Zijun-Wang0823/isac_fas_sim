import dataclasses

import numpy as np
import pytest

from core.config import load_config
from core.ports import default_port_indices
from core.switching_service import compute_switching_availability, survivor_phase_config
from core.types import SystemConfig
from solvers.hbf_hardware import HBFHardwareConfig, build_available_array_view


def full_config() -> SystemConfig:
    raw = dataclasses.asdict(load_config("configs/nearfield_wideband_hierarchical.yaml"))
    raw.update(
        {
            "num_users": 6,
            "num_objects": 4,
            "noise_power_comm": 1.0e-9,
            "noise_power_sensing": 1.0e-9,
            "g_max": 2,
            "u_max": 2,
            "hbf_architecture": "grouped_ttd",
            "hbf_fas_per_cluster": 4,
            "hbf_rf_chains_per_cluster": 2,
            "hbf_num_rf_chains": 64,
            "num_rf_chains": 64,
            "hbf_elements_per_ttd": 2,
            "hbf_ttd_enabled": True,
        }
    )
    return SystemConfig.from_dict(raw)


def test_survivor_view_keeps_128_physical_fas_and_original_rows():
    config = full_config()
    previous = default_port_indices(config)
    current = previous.copy()
    current[0] += 16
    current[7, 4:] += 16
    availability = compute_switching_availability(previous, current, config)
    full_view = build_available_array_view(config, previous)
    survivor = build_available_array_view(
        config,
        previous,
        available_mask=availability.survivor_mask,
        full_element_to_group=full_view.ttd_group_index,
    )

    assert config.num_fa == 128
    assert HBFHardwareConfig.from_system_config(config).num_rf_chains == 64
    assert survivor.num_available_elements == availability.num_survivors
    assert not np.any(np.isin(survivor.full_array_flat_index, np.flatnonzero(availability.moving_mask)))
    assert np.all((survivor.original_fa_index >= 0) & (survivor.original_fa_index < 128))
    assert 0 not in survivor.original_fa_index
    assert np.count_nonzero(survivor.original_fa_index == 7) == 4


def test_empty_groups_and_clusters_do_not_create_fake_connections():
    config = full_config()
    previous = default_port_indices(config)
    mask = np.ones(config.num_active_ports, dtype=bool)
    mask[: 4 * config.num_active_ports_per_fa] = False
    full_view = build_available_array_view(config, previous)
    survivor = build_available_array_view(
        config,
        previous,
        available_mask=mask,
        full_element_to_group=full_view.ttd_group_index,
    )

    assert not np.any(survivor.original_fa_index < 4)
    assert not np.any(survivor.cluster_index == 0)
    assert np.all(survivor.allowed_rf_chain_indices >= 2)


def test_old_fake_fa_survivor_config_is_rejected():
    with pytest.raises(RuntimeError, match="fake-FA"):
        survivor_phase_config(full_config(), 1000)
