import dataclasses
from pathlib import Path

import numpy as np
import pytest

from core.config import load_config
from core.sensing_objective import (
    NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
    build_sensing_objective_context,
    generalized_maximum_hermitian_eigenvalue,
    sensing_metrics_from_pair_illumination,
)
from core.types import ScheduleAction
from solvers.hbf_communication_preservation import (
    default_qos_aware_hbf_config,
    effective_hbf_algorithm_hash,
    full_covariance_sensing_first_hbf_config,
    hbf_algorithm_metadata,
    resolve_hbf_algorithm_provenance,
)
from train.stage1_common import config_hash


def _normalized_config():
    return dataclasses.replace(
        load_config(),
        sensing_objective_mode=NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
        sensing_min_weight=1.0,
        sensing_mean_weight=0.05,
        sensing_reference_epsilon=1.0e-12,
        sensing_require_all_objects=True,
    )


def _covered_schedule(config):
    M_c = np.zeros((config.num_rb, config.num_users), dtype=bool)
    M_s = np.zeros((config.num_rb, config.num_objects), dtype=bool)
    M_c[:, 0] = True
    M_s[np.arange(config.num_rb), np.arange(config.num_rb) % config.num_objects] = True
    return ScheduleAction(M_c=M_c, M_s=M_s)


def test_generalized_reference_accounts_for_nonunitary_analog_gram():
    F = np.diag([2.0, 1.0]).astype(complex)
    a = np.asarray([1.0, 0.0], dtype=complex)
    A_eff = F.conjugate().T @ np.outer(a, a.conjugate()) @ F
    G_RF = F.conjugate().T @ F

    rho = generalized_maximum_hermitian_eigenvalue(A_eff, G_RF)

    assert rho == pytest.approx(1.0)
    assert np.max(np.linalg.eigvalsh(A_eff)) == pytest.approx(4.0)


def test_context_and_min_mean_utility_share_per_object_references():
    config = _normalized_config()
    schedule = _covered_schedule(config)
    analog = np.repeat(
        np.eye(config.num_active_ports, config.num_rf_chains, dtype=complex)[None],
        config.num_rb,
        axis=0,
    )
    sensing = np.zeros(
        (config.num_objects, config.num_rb, config.num_active_ports),
        dtype=complex,
    )
    sensing[0, :, 0] = 1.0
    sensing[1, :, 1] = 2.0
    weights = np.ones((config.num_objects, config.num_rb), dtype=float)

    context = build_sensing_objective_context(
        analog, sensing, schedule, weights, 1.0, config
    )
    metrics = sensing_metrics_from_pair_illumination(
        np.asarray(
            [
                [0.25, 0.0, 0.25, 0.0],
                [0.0, 1.0, 0.0, 1.0],
            ]
        ),
        context,
    )

    assert context.valid
    np.testing.assert_array_equal(context.assigned_rb_count_by_object, [2, 2])
    np.testing.assert_allclose(context.reference_by_object, [1.0, 4.0])
    np.testing.assert_allclose(metrics["sensing_normalized_by_object"], [0.5, 0.5])
    assert metrics["sensing_normalized_min"] == pytest.approx(0.5)
    assert metrics["sensing_normalized_mean"] == pytest.approx(0.5)
    assert metrics["sensing_utility"] == pytest.approx(0.525)
    assert metrics["weighted_sum_illumination"] == pytest.approx(2.5)


def test_unassigned_pair_illumination_is_explicitly_masked():
    config = _normalized_config()
    schedule = _covered_schedule(config)
    analog = np.repeat(
        np.eye(config.num_active_ports, config.num_rf_chains, dtype=complex)[None],
        config.num_rb,
        axis=0,
    )
    sensing = np.ones(
        (config.num_objects, config.num_rb, config.num_active_ports),
        dtype=complex,
    )
    context = build_sensing_objective_context(
        analog,
        sensing,
        schedule,
        np.ones((config.num_objects, config.num_rb)),
        1.0,
        config,
    )
    pair_values = np.where(context.assignment_mask, 1.0, 1.0e9)

    metrics = sensing_metrics_from_pair_illumination(pair_values, context)

    np.testing.assert_allclose(
        metrics["sensing_illumination_by_object"],
        context.assigned_rb_count_by_object,
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"sensing_reference_epsilon": 0.0},
        {"sensing_reference_epsilon": np.inf},
        {"sensing_min_weight": -1.0},
        {"sensing_mean_weight": np.nan},
        {"sensing_min_weight": 0.0, "sensing_mean_weight": 0.0},
    ],
)
def test_sensing_objective_configuration_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        dataclasses.replace(load_config(), **overrides)


def test_required_object_coverage_fails_explicitly_at_schedule_boundary():
    config = _normalized_config()
    schedule = _covered_schedule(config)
    schedule.M_s[:, 1] = False

    with pytest.raises(ValueError, match="cover every required sensing object"):
        schedule.validate(config)


def test_sensing_modes_change_only_m4_effective_identity():
    config = load_config(
        Path("configs/nearfield_wideband_training_continuous_16rf.yaml")
    )
    weighted = dataclasses.replace(
        config,
        sensing_objective_mode="weighted_sum_illumination",
        sensing_require_all_objects=False,
    )
    normalized = dataclasses.replace(
        config,
        sensing_objective_mode=NORMALIZED_OBJECT_MIN_MEAN_ILLUMINATION,
    )
    m3 = default_qos_aware_hbf_config()
    m4 = full_covariance_sensing_first_hbf_config()

    assert config_hash(config) == (
        "0504ebdef5e57e2a4f22e964ccc4371ac817de76d11bf79dc9ae8d8512b2232d"
    )
    assert m3.normalized_hash == (
        "c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3"
    )
    assert effective_hbf_algorithm_hash(
        m4, system_config=weighted, realized_gap_schema_version="v2"
    ) == "ed8ec45c8cc77d97ca1ef85ef59cf93dd7334ed6419b0601d04ed0986daba0c5"
    assert effective_hbf_algorithm_hash(
        m4, system_config=normalized, realized_gap_schema_version="v2"
    ) == "2c5a6fe02fc4239ec60e60e07b0a9427132879ff8d0f5be064932d32784cbb10"
    assert effective_hbf_algorithm_hash(
        m4, system_config=config, realized_gap_schema_version="v2"
    ) == "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"
    assert hbf_algorithm_metadata(
        m4, system_config=config, realized_gap_schema_version="v2"
    )["hbf_algorithm_hash_schema"] == "mode_specific_v8"
    assert resolve_hbf_algorithm_provenance(
        m4, system_config=config, realized_gap_schema_version="v2"
    ) == {
        "effective_hbf_algorithm_hash": (
            "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"
        ),
        "hbf_algorithm_hash_schema": "mode_specific_v8",
    }
    assert resolve_hbf_algorithm_provenance(
        m4, system_config=weighted, realized_gap_schema_version="v2"
    ) == {
        "effective_hbf_algorithm_hash": (
            "ed8ec45c8cc77d97ca1ef85ef59cf93dd7334ed6419b0601d04ed0986daba0c5"
        ),
        "hbf_algorithm_hash_schema": "mode_specific_v2",
    }
