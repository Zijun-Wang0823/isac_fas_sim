from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from diagnostics import policy_projection_diagnostic_007_010 as diagnostic
from diagnostics.identity_stage2_update5 import (
    checkpoint_fingerprint,
    fingerprints_match,
)
from diagnostics.layer1_five_update_smoke import capture_training_hashes


@pytest.fixture(scope="session")
def bundles():
    return {
        update: diagnostic.load_checkpoint_bundle(update)
        for update in (7, 8, 9, 10)
    }


@pytest.fixture(scope="session")
def state0(bundles):
    observation, audit = diagnostic.reconstruct_state0(bundles[10])
    return observation, audit


@pytest.fixture(scope="session")
def decompositions(bundles, state0):
    values, coordinates, fas = diagnostic.state0_policy_decompositions(
        bundles, state0[0]
    )
    return values, coordinates, fas


def test_all_explicit_checkpoints_are_read_only_and_exact(bundles):
    before = {
        update: checkpoint_fingerprint(path)
        for update, path in diagnostic.CHECKPOINTS.items()
    }
    for update, bundle in bundles.items():
        assert bundle["checkpoint"] == diagnostic.CHECKPOINTS[update].resolve()
        assert bundle["audit"]["all_checks_pass"]
        assert bundle["policy"].optimizer_step == update
        assert bundle["critic"].optimizer_step == update
        assert bundle["rollout"].total_consumed == 4 * update
        assert len(bundle["rollout"]) == 0
    after = {
        update: checkpoint_fingerprint(path)
        for update, path in diagnostic.CHECKPOINTS.items()
    }
    assert all(
        fingerprints_match(before[update], after[update])
        for update in before
    )


def test_state0_reconstruction_uses_exact_observation_hash(state0):
    observation, audit = state0
    assert audit["all_checks_pass"]
    assert observation["state_id"] == 0
    assert (
        observation["observation_hash"]
        == diagnostic.EXPECTED_STATE0_OBSERVATION_HASH
    )
    assert len(set(audit["evidence_observation_hashes"].values())) == 1


def test_full_512_coordinate_policy_and_projection_accounting(
    bundles, decompositions
):
    values, coordinates, fas = decompositions
    assert set(values) == {7, 8, 9, 10}
    assert all(
        row["controlled_coordinate_count"] == 512
        and row["finite_coordinate_count"] == 512
        for row in values.values()
    )
    assert len(coordinates) == 4 * 512
    assert len(fas) == 4 * 128
    assert all(row["clip_count"] >= 0 for row in values.values())
    assert all(
        row["minimum_final_same_fa_spacing_m"]
        >= diagnostic.minimum_continuous_spacing_m(bundle["config"])
        - 1.0e-12
        for row, bundle in zip(
            values.values(), bundles.values(), strict=True
        )
    )


def test_projection_drift_and_finite_difference_sensitivity(
    bundles, state0, decompositions
):
    values = decompositions[0]
    summaries, coordinate_rows = diagnostic.position_drift_analysis(values)
    assert len(summaries) == 4
    assert len(coordinate_rows) == 4 * 512
    rows, summary = diagnostic.projection_sensitivity(
        bundles[10]["config"],
        state0[0]["current_positions_meters"],
        values,
        radius_wavelengths=bundles[10][
            "policy"
        ].position_radius_wavelengths,
    )
    assert len(rows) == 12 * 5
    assert summary["physical_environment_calls"] == 0
    assert summary["classification"] in {
        "locally smooth",
        "boundary-sensitive",
        "sorting-sensitive",
        "collision-sensitive",
        "mixed-sensitive",
    }
    candidates = diagnostic.select_local_physical_candidates(
        rows, values[10]["final_projected_target_normalized"]
    )
    assert 1 <= len(candidates) <= diagnostic.MAX_LOCAL_PHYSICAL_CANDIDATES
    assert candidates[0]["candidate"] == "checkpoint_010_nominal"


def test_individual_gradient_attribution_never_mutates_optimizer_or_actor(
    bundles, state0
):
    bundle = bundles[7]
    package = diagnostic.transition_packages_for_update(8)[0]["package"]
    worker = diagnostic._json(diagnostic.WORKER_RESULTS[8])
    before = capture_training_hashes(bundle["policy"], bundle["critic"])
    gradient = diagnostic.individual_policy_loss_gradient(
        bundle["policy"],
        package["transition"],
        worker["optimizer"]["normalized_advantages"][0],
    )
    after = capture_training_hashes(bundle["policy"], bundle["critic"])
    assert before == after
    assert diagnostic.parameter_group_norm(
        gradient, ("duration_weight", "duration_bias")
    ) == 0.0
    induced = diagnostic.position_mean_jvp(
        bundle["policy"],
        state0[0],
        {name: -value for name, value in gradient.items()},
    )
    assert induced.shape == (128, 4)
    assert np.all(np.isfinite(induced))


def test_heldout_manifest_is_deterministic_unique_and_excludes_training(
    bundles,
):
    first, _records, observations = diagnostic.build_heldout_manifest(
        bundles[10]["config"], bundles[10]["encoder"], count=32
    )
    second, _records2, observations2 = diagnostic.build_heldout_manifest(
        bundles[10]["config"], bundles[10]["encoder"], count=32
    )
    assert first["manifest_hash"] == second["manifest_hash"]
    hashes = [row["observation_hash"] for row in observations]
    assert hashes == [row["observation_hash"] for row in observations2]
    assert len(hashes) == len(set(hashes)) == 32
    frozen = set(first["frozen_observation_hashes_excluded"])
    assert not frozen.intersection(hashes)
    assert all(
        not row["overlaps_training_observation"]
        and not row["overlaps_frozen_observation"]
        for row in first["entries"]
    )
    assert [
        row["evaluation_state_id"] for row in first["entries"][:8]
    ] == list(range(1000, 1008))


def test_heldout_policy_panel_runs_actor_and_projection_only(bundles):
    manifest, _records, observations = diagnostic.build_heldout_manifest(
        bundles[10]["config"], bundles[10]["encoder"], count=3
    )
    repeated = {update: bundles[10] for update in (7, 8, 9, 10)}
    rows, summary = diagnostic.heldout_policy_panel(
        repeated, observations
    )
    assert manifest["available_count"] == 3
    assert len(rows) == 12
    assert summary["physical_solver_calls"] == 0
    assert summary["state_count"] == 3
    assert summary["maximum_adjacent_combined_kl"] == pytest.approx(0.0)


def test_endpoint_pair_summary_and_queue_significance(bundles):
    synthetic = []
    for state_id in range(1000, 1008):
        synthetic.extend(
            [
                {
                    "state_id": state_id,
                    "checkpoint": 7,
                    "reward": 1.0,
                    "sensing_utility": 2.0,
                    "communication_rate_bps": 3.0,
                },
                {
                    "state_id": state_id,
                    "checkpoint": 10,
                    "reward": 1.1,
                    "sensing_utility": 2.2,
                    "communication_rate_bps": 4.0,
                },
            ]
        )
    summary = diagnostic.paired_endpoint_summary(synthetic)
    assert summary["complete_pair_count"] == 8
    assert summary["reward"]["improved"] == 8
    assert not summary["statistical_significance_claimed"]
    queue = diagnostic.queue_significance(bundles[10])
    assert queue["final_queue_bits"][1] == pytest.approx(
        8747.370248630472
    )
    assert queue["queue_capacity_bits_per_user"] == 10_000_000.0
    assert queue["practical_significance"] == "NEGLIGIBLE"


def test_classification_rules_cover_projection_policy_and_coverage():
    protection = {"all_unchanged": True}
    sensitivity = {"classification": "locally smooth"}
    row = {
        "clipping_active_set_change_count": 0,
        "sorting_permutation_change_count": 0,
        "collision_correction_change_count": 0,
        "discontinuity_indicator": False,
        "projection_amplification": 1.0,
    }
    gradient = {
        "transition_count": 12,
        "status": "EXACT_RECONSTRUCTION",
        "same_direction_transitions": [],
    }
    policy = {"state_count": 32}
    local = {"all_physical_valid": True}
    endpoint = {
        "complete_pair_count": 8,
        "all_physical_valid": True,
        "reward": {"mean": 0.0, "degraded": 4},
    }
    result, recommendation, _evidence = diagnostic.diagnostic_decision(
        checkpoint_protection=protection,
        sensitivity=sensitivity,
        sensitivity_rows=[row],
        gradient_summary=gradient,
        policy_panel=policy,
        local_physical=local,
        heldout_physical=endpoint,
        skipped_physical=False,
    )
    assert result == "READY_FOR_MEDIUM_PILOT"
    assert recommendation["updates"] == 10
    insufficient, _recommendation, _evidence = (
        diagnostic.diagnostic_decision(
            checkpoint_protection=protection,
            sensitivity=sensitivity,
            sensitivity_rows=[row],
            gradient_summary=gradient,
            policy_panel=policy,
            local_physical=None,
            heldout_physical=None,
            skipped_physical=True,
        )
    )
    assert insufficient == "INSUFFICIENT_EVALUATION_COVERAGE"


def test_runtime_accounting_survives_resumed_physical_evaluation():
    runtime = diagnostic.runtime_accounting(
        20.0,
        {"total_wall_seconds": 30.0},
        {"total_wall_seconds": 40.0},
    )
    assert runtime["runtime_seconds"] == pytest.approx(70.0)
    assert runtime["invocation_runtime_seconds"] == pytest.approx(20.0)
    assert runtime[
        "cumulative_physical_evaluation_wall_seconds"
    ] == pytest.approx(70.0)
    assert "lower bound" in runtime["runtime_semantics"]


def test_runner_contains_no_training_or_checkpoint011_calls():
    source = inspect.getsource(diagnostic)
    forbidden = (
        ".actor_update(",
        ".critic_update(",
        ".duration_aware_gae(",
        "update_actor_critic(",
        "save_continuous_checkpoint(",
    )
    assert all(token not in source for token in forbidden)
    assert not any(
        path.is_dir()
        for root in (
            diagnostic.CHECKPOINTS[10].parent,
            diagnostic.CHECKPOINTS[10].parent.parent,
        )
        for path in Path(root).glob("checkpoint_011")
    )
