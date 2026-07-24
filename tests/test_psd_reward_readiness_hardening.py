import dataclasses
from pathlib import Path

import cvxpy as cp
import numpy as np
import pytest

from core.config import load_config
from core.readiness import focused_readiness_metrics
from core.sensing_objective import (
    FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
    build_fixed_sensing_reference,
    build_sensing_objective_context,
    sensing_metrics_from_pair_illumination,
)
from core.types import ScheduleAction
from solvers.hbf_analog_refinement import FROZEN_A2_ANALOG_ALGORITHM_HASH
from solvers.hbf_communication_preservation import (
    default_qos_aware_hbf_config,
    full_covariance_sensing_first_hbf_config,
    resolve_hbf_algorithm_provenance,
)
from solvers.hbf_full_covariance import (
    _failed_result,
    _only_psd_postcheck_failure,
    _repair_tiny_psd_owned_covariances,
)
from train.stage1_common import config_hash


PHYSICAL_HASH = "0504ebdef5e57e2a4f22e964ccc4371ac817de76d11bf79dc9ae8d8512b2232d"
M3_HASH = "c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3"
A2_HASH = "50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9"
M4_HASH = "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"


def _fixed_metrics(q_abs, *, cap=1.0):
    config = dataclasses.replace(
        load_config(),
        sensing_objective_mode=FIXED_REFERENCE_FAIR_ABSOLUTE_ILLUMINATION,
        sensing_require_all_objects=True,
        sensing_absolute_secondary_cap=cap,
        sensing_absolute_floor_enabled=False,
        sensing_absolute_floor=None,
    )
    communication = np.zeros((config.num_rb, config.num_users), dtype=bool)
    sensing_mask = np.zeros((config.num_rb, config.num_objects), dtype=bool)
    communication[:, 0] = True
    sensing_mask[
        np.arange(config.num_rb),
        np.arange(config.num_rb) % config.num_objects,
    ] = True
    schedule = ScheduleAction(M_c=communication, M_s=sensing_mask)
    analog = np.repeat(
        np.eye(
            config.num_active_ports,
            config.num_rf_chains,
            dtype=complex,
        )[None],
        config.num_rb,
        axis=0,
    )
    channels = np.zeros(
        (config.num_objects, config.num_rb, config.num_active_ports),
        dtype=complex,
    )
    for u in range(config.num_objects):
        channels[u, :, u] = 1.0 + u
    weights = np.ones((config.num_objects, config.num_rb), dtype=float)
    fixed = build_fixed_sensing_reference(
        analog,
        channels,
        config,
        state_hash="cap-test",
        schedule=schedule,
        sensing_weights=weights,
        total_power=1.0,
    )
    context = build_sensing_objective_context(
        analog,
        channels,
        schedule,
        weights,
        1.0,
        config,
        fixed_reference=fixed,
    )
    pair = np.zeros((config.num_objects, config.num_rb), dtype=float)
    requested = np.asarray(q_abs, dtype=float)
    for u in context.required_object_indices:
        rb = int(np.flatnonzero(context.assignment_mask[u])[0])
        pair[u, rb] = requested[u] * (
            context.fixed_reference_by_object[u]
            + context.reference_epsilon
        )
    return config, context, sensing_metrics_from_pair_illumination(pair, context)


def _fast_row(valid=True):
    return {
        "fast_interval_valid": valid,
        "factorized_hbf_gamma_fraction": 1.0 if valid else None,
        "active_user_rate_target_fraction": 1.0 if valid else None,
        "raw_covariance_power_valid": valid,
        "physical_power_budget_valid": valid,
        "factorization_valid": valid,
        "actual_hbf_reward_authority_confirmed": valid,
        "materially_infeasible_candidate_accepted": False,
    }


def _top_rows(offsets=(0, 2), invalid=()):
    rows = []
    for offset in offsets:
        for index, placement in enumerate(
            (
                "compact_left",
                "compact_center",
                "full_aperture_uniform",
                "compact_right",
            )
        ):
            valid = (offset, placement) not in set(invalid)
            rows.append(
                {
                    "offset": offset,
                    "placement_name": placement,
                    "top_action_valid": valid,
                    "top_action_sensing_utility": (
                        0.2 + 0.04 * index + 0.01 * offset if valid else None
                    ),
                }
            )
    return rows


def test_capped_secondary_equals_uncapped_below_cap():
    _, context, metrics = _fixed_metrics([0.3, 0.5])
    assert metrics["q_abs_capped_by_object"] == pytest.approx(
        metrics["q_abs_by_object"]
    )
    assert metrics[
        "base_sensing_utility_before_fairness_penalty"
    ] == pytest.approx(
        context.min_weight * 0.3 + context.mean_weight * 0.4
    )


def test_single_object_outlier_cannot_dominate_capped_mean():
    _, context, metrics = _fixed_metrics([0.25, 50.0])
    assert metrics["q_abs_by_object"][1] == pytest.approx(50.0)
    assert metrics["q_abs_capped_by_object"] == pytest.approx([0.25, 1.0])
    assert metrics["q_abs_capped_mean"] == pytest.approx(0.625)
    assert metrics[
        "base_sensing_utility_before_fairness_penalty"
    ] == pytest.approx(
        0.25 + context.mean_weight * 0.625
    )


def test_primary_minimum_term_remains_uncapped():
    _, context, metrics = _fixed_metrics([2.0, 3.0])
    assert metrics["q_abs_min"] == pytest.approx(2.0)
    assert metrics[
        "base_sensing_utility_before_fairness_penalty"
    ] == pytest.approx(
        context.min_weight * 2.0 + context.mean_weight * 1.0
    )


def test_solver_auxiliary_and_realized_reward_share_cap_formula():
    quality = np.asarray([0.25, 50.0])
    z = cp.Variable(2, nonneg=True)
    tau = cp.Variable()
    problem = cp.Problem(
        cp.Maximize(tau + 0.05 * cp.sum(z) / 2),
        [tau <= quality, z <= quality, z <= 1.0],
    )
    problem.solve(solver="CLARABEL")
    _, _, metrics = _fixed_metrics(quality)
    assert problem.value == pytest.approx(
        metrics["base_sensing_utility_before_fairness_penalty"],
        abs=1.0e-7,
    )


def test_raw_q_abs_diagnostics_are_not_clipped():
    _, _, metrics = _fixed_metrics([0.25, 50.0])
    assert max(metrics["q_abs_by_object"]) == pytest.approx(50.0)
    assert max(metrics["q_abs_capped_by_object"]) == pytest.approx(1.0)


def test_tiny_eligible_psd_negativity_is_projected_per_owner():
    preservation = full_covariance_sensing_first_hbf_config()
    communication = [{0: np.diag([0.4, -1.0e-10]).astype(complex)}]
    sensing = [np.diag([0.2, 0.1]).astype(complex)]
    repaired_c, repaired_s, audit = _repair_tiny_psd_owned_covariances(
        communication_by_rb=communication,
        sensing_by_rb=sensing,
        preservation=preservation,
    )
    assert audit["tiny_psd_projection_applied"]
    assert len(audit["tiny_psd_projected_blocks"]) == 1
    assert np.min(np.linalg.eigvalsh(repaired_c[0][0])) >= -1.0e-15
    np.testing.assert_allclose(repaired_s[0], sensing[0])


def test_material_psd_negativity_is_rejected_without_projection():
    preservation = full_covariance_sensing_first_hbf_config()
    communication = [{0: np.diag([0.4, -1.0e-6]).astype(complex)}]
    sensing = [np.diag([0.2, 0.1]).astype(complex)]
    repaired_c, _, audit = _repair_tiny_psd_owned_covariances(
        communication_by_rb=communication,
        sensing_by_rb=sensing,
        preservation=preservation,
    )
    assert not audit["tiny_psd_repair_all_violating_owned_blocks_eligible"]
    assert not audit["tiny_psd_projection_applied"]
    np.testing.assert_allclose(repaired_c[0][0], communication[0][0])


def test_non_psd_failures_cannot_be_hidden_by_projection_gate():
    assert _only_psd_postcheck_failure(["psd_within_tolerance"])
    assert not _only_psd_postcheck_failure(
        ["psd_within_tolerance", "scheduled_pair_gamma"]
    )
    assert not _only_psd_postcheck_failure(["active_user_rate_targets"])


def test_psd_diagnostics_name_first_owned_block_and_all_required_fields():
    preservation = full_covariance_sensing_first_hbf_config()
    _, _, audit = _repair_tiny_psd_owned_covariances(
        communication_by_rb=[{0: np.diag([0.4, -1.0e-10]).astype(complex)}],
        sensing_by_rb=[np.diag([0.2, 0.1]).astype(complex)],
        preservation=preservation,
    )
    first = audit["psd_diagnostics_before_repair"][0]
    required = {
        "covariance_owner", "rb_index", "user_index_or_sensing_label",
        "matrix_dimension", "hermitian_residual", "minimum_eigenvalue",
        "maximum_eigenvalue", "spectral_norm", "trace",
        "negative_eigenvalue_count", "negative_eigenvalue_mass",
        "relative_minimum_eigenvalue", "psd_acceptance_tolerance_absolute",
        "psd_acceptance_tolerance_relative",
        "psd_repair_eligibility_limit_absolute",
        "psd_repair_eligibility_limit_relative",
        "psd_within_acceptance_tolerance", "psd_repair_eligible",
    }
    assert required <= set(first)
    assert first["covariance_owner"] == "communication"
    assert first["user_index_or_sensing_label"] == 0


def test_projection_preserves_power_and_illumination_ownership_identities():
    preservation = full_covariance_sensing_first_hbf_config()
    communication = [{0: np.diag([0.4, -1.0e-10]).astype(complex)}]
    sensing = [np.diag([0.2, 0.1]).astype(complex)]
    repaired_c, repaired_s, _ = _repair_tiny_psd_owned_covariances(
        communication_by_rb=communication,
        sensing_by_rb=sensing,
        preservation=preservation,
    )
    total = repaired_c[0][0] + repaired_s[0]
    assert np.trace(total).real == pytest.approx(
        np.trace(repaired_c[0][0]).real + np.trace(repaired_s[0]).real
    )
    channel = np.asarray([1.0, 0.3j])
    total_illumination = np.vdot(channel, total @ channel).real
    owned_illumination = (
        np.vdot(channel, repaired_c[0][0] @ channel).real
        + np.vdot(channel, repaired_s[0] @ channel).real
    )
    assert total_illumination == pytest.approx(owned_illumination)


def test_interval_and_top_action_validity_are_distinct():
    fast = [_fast_row(True), _fast_row(False)]
    top = [
        {
            "offset": 0,
            "placement_name": "compact_left",
            "top_action_valid": False,
            "top_action_sensing_utility": None,
        }
    ]
    result = focused_readiness_metrics(fast, top)
    assert result["fast_interval_validity_fraction"] == pytest.approx(0.5)
    assert result["top_action_validity_fraction"] == pytest.approx(0.0)


def test_incomplete_offsets_and_failed_actions_are_excluded_from_signal():
    top = _top_rows(invalid=((2, "compact_right"),))
    result = focused_readiness_metrics([_fast_row()] * 16, top)
    assert result["complete_four_offset_count"] == 1
    assert set(result["complete_four_relative_span_by_offset"]) == {"0"}
    assert "2" in result["valid_pair_diagnostic_span_by_offset"]
    assert any(
        "invalid:compact_right" in reason
        for reason in result["incomplete_offset_reasons"]["2"]
    )


def test_two_complete_offsets_can_pass_signal_gate():
    result = focused_readiness_metrics([_fast_row()] * 16, _top_rows())
    assert result["complete_four_offset_count"] == 2
    assert result["complete_formal_three_offset_count"] == 2
    assert result["complete_four_median_relative_span"] >= 0.03
    assert result["focused_readiness_gate_passed"]


def test_unavailable_hbf_capped_and_uncapped_metrics_are_null():
    config, _, _ = _fixed_metrics([0.2, 0.3])
    failed = _failed_result(config, status="factorization_failed", audit={})
    assert failed.audit["q_abs_hbf_by_object"] is None
    assert failed.audit["q_abs_capped_hbf_by_object"] is None
    assert failed.audit["sensing_utility_hbf"] is None
    assert not failed.audit["actual_hbf_reward_authority_confirmed"]


def test_physical_m3_a2_and_new_m4_provenance_are_coherent():
    config = load_config(
        Path("configs/nearfield_wideband_training_continuous_16rf.yaml")
    )
    provenance = resolve_hbf_algorithm_provenance(
        full_covariance_sensing_first_hbf_config(),
        system_config=config,
        realized_gap_schema_version="v2",
    )
    assert config_hash(config) == PHYSICAL_HASH
    assert default_qos_aware_hbf_config().normalized_hash == M3_HASH
    assert FROZEN_A2_ANALOG_ALGORITHM_HASH == A2_HASH
    assert provenance == {
        "effective_hbf_algorithm_hash": M4_HASH,
        "hbf_algorithm_hash_schema": "mode_specific_v8",
    }
