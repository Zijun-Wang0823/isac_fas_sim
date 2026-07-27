from __future__ import annotations

from pathlib import Path

import pytest

from diagnostics import identity_stage2_resume_update10 as resume
from diagnostics.identity_stage2_update5 import (
    checkpoint_fingerprint,
    fingerprints_match,
)
from diagnostics.layer1_five_update_smoke import capture_training_hashes


@pytest.fixture(scope="module")
def verified_source():
    before = checkpoint_fingerprint(resume.SOURCE_CHECKPOINT)
    tracked, bundle, expected, audit = resume.checkpoint009_provenance()
    yield tracked, bundle, expected, audit
    after = checkpoint_fingerprint(resume.SOURCE_CHECKPOINT)
    assert fingerprints_match(before, after)


@pytest.fixture(scope="module")
def verified_packages(verified_source):
    tracked, _bundle, _expected, audit = verified_source
    packages, partial = resume.verify_partial_packages(tracked, audit)
    return packages, partial


def test_source_contract_and_explicit_checkpoint_path(verified_source):
    tracked, _bundle, _expected, audit = verified_source
    assert resume.SOURCE_COMMIT == (
        "ea22702e61055e034595281c9a0b3411f84fad00"
    )
    assert resume.SOURCE_CHECKPOINT == (
        resume.SOURCE_RUN / "update_009" / "checkpoint_009"
    )
    assert Path(
        tracked["partial_update_010"]["checkpoint009"]
    ).resolve() == resume.SOURCE_CHECKPOINT.resolve()
    assert audit["all_checks_pass"]
    assert audit["audit"]["learner_state"]["actor_optimizer_step"] == 9
    assert audit["audit"]["learner_state"]["critic_optimizer_step"] == 9
    assert audit["audit"]["learner_state"]["rollout_size"] == 0
    assert audit["audit"]["learner_state"][
        "rollout_total_consumed"
    ] == 36
    assert not (resume.SOURCE_PARTIAL_DIR / "checkpoint_010").exists()


def test_partial_packages_are_exact_unconsumed_chain(verified_packages):
    packages, audit = verified_packages
    assert audit["all_checks_pass"]
    assert [int(package["global_step"]) for package in packages] == [36, 37]
    assert len(
        {
            package["exported_transition"]["transition_hash"]
            for package in packages
        }
    ) == 2
    assert audit["checks"]["no_consumed_overlap"]
    assert audit["checks"]["post36_equals_pre37"]
    assert all(
        package["transition"]["duration_action"] == 2
        and package["transition"]["duration_head_policy_gradient_masked"]
        is True
        for package in packages
    )


def test_partial_packages_use_identity_v8_and_pass_physical_gates(
    verified_packages,
):
    packages, _audit = verified_packages
    for package in packages:
        exported = package["exported_transition"]
        assert exported["identity_v8_interval_gate"]["all_checks_pass"]
        assert exported["hard_gate_checks"]["all_checks_pass"]
        assert len(exported["hbf_interval_audit"]) == 2
        assert all(
            resume._interval_identity_ok(interval)
            for interval in exported["hbf_interval_audit"]
        )
        assert exported["gamma_fraction"] == pytest.approx(1.0)
        assert exported["rate_fraction"] == pytest.approx(1.0)
        assert exported["raw_power_valid"]
        assert exported["hbf_power_valid"]
        assert exported["factorization_valid"]
        assert exported["actual_hbf_reward_authority_confirmed"]


def test_exact_post_step37_restoration_adds_only_persisted_entries(
    verified_source,
    verified_packages,
):
    _tracked, _bundle, _expected, audit = verified_source
    _tracked2, bundle, _expected2, audit2 = (
        resume.checkpoint009_provenance()
    )
    packages, _partial = verified_packages
    policy_before = capture_training_hashes(
        bundle[-1][0],
        bundle[-1][1],
    )
    restored_bundle, restoration = resume.restore_after_step37(
        bundle,
        packages,
    )
    assert audit["all_checks_pass"] and audit2["all_checks_pass"]
    assert restoration["all_checks_pass"]
    assert restoration["restoration_replay_created_training_entries"] is False
    assert (
        restoration["restoration_replay_incremented_consumed_count"] is False
    )
    loaded = restored_bundle[-1]
    rollout = loaded[4]
    assert [row["global_step"] for row in rollout.transitions] == [36, 37]
    assert rollout.total_consumed == 36
    assert capture_training_hashes(loaded[0], loaded[1]) == policy_before


def test_cached_update9_panel_uses_zero_physical_reruns(verified_source):
    _tracked, bundle, _expected, _audit = verified_source
    config, encoder, _contract, paths, loaded = bundle
    cached, observations, panel = resume.prepare_cached_panel(
        config,
        encoder,
        paths,
        loaded,
    )
    assert panel["audit"]["all_checks_pass"]
    assert cached["physical_pre_panel_rerun_count"] == 0
    assert panel["manifest"]["ordered_state_ids"] == [2, 1, 0, 3]
    assert [row["state_id"] for row in observations] == [2, 1, 0, 3]


def test_ordered_batch_contract_and_no_update11():
    assert resume.EXPECTED_PARTIAL_STEPS == [36, 37]
    assert resume.EXPECTED_BATCH_STEPS == [36, 37, 38, 39]
    assert resume.ROLLOUT_STEPS == 4
    assert resume.EXECUTED_DURATION == 2
    assert "PASS_RESUMED_IDENTITY_UPDATE10" in (
        resume.PRIMARY_CLASSIFICATIONS
    )
    assert not hasattr(resume, "UPDATE_11")


def test_restoration_uses_canonical_environment_semantics(
    verified_source,
    verified_packages,
):
    _tracked, _bundle, _expected, _audit = verified_source
    packages, _audit = verified_packages
    _tracked2, bundle, _expected2, _audit2 = (
        resume.checkpoint009_provenance()
    )
    restored_bundle, restoration = resume.restore_after_step37(
        bundle,
        packages,
    )
    restored_environment = restored_bundle[-1][2].get_continuation_state()
    assert restoration["all_checks_pass"]
    assert resume.semantic_value_sha256(restored_environment) == (
        resume.semantic_value_sha256(
            packages[1]["post_action_continuation_state"]
        )
    )


def test_state0_diagnostic_generator_exports_required_comparison_fields(
    verified_source,
):
    _tracked, bundle, _expected, _audit = verified_source
    config, encoder, _contract, _paths, loaded = bundle
    _cached, observations, panel = resume.prepare_cached_panel(
        config,
        encoder,
        bundle[3],
        loaded,
    )
    assert panel["audit"]["all_checks_pass"]
    checkpoint009_reload = resume._json(resume.SOURCE_POST_PANEL)
    rows, diagnostic = resume._state0_diagnostics(
        config,
        observations,
        checkpoint009_reload,
    )
    assert [row["checkpoint"] for row in rows] == [7, 8, 9, 10]
    assert diagnostic["causality_claimed"] is False
    required = {
        "stay_probability",
        "stay_logit",
        "deterministic_stay",
        "normalized_target_positions",
        "physical_target_positions_m",
        "projection_changed",
        "placement_hash",
        "switching_time_seconds",
        "switching_energy_joules",
        "sensing_utility",
        "final_reward",
        "q_abs",
        "q_rel",
        "minimum_active_rate_margin_bps",
    }
    assert required.issubset(rows[0])
