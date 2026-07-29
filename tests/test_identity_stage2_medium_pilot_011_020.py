from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from diagnostics import identity_stage2_medium_pilot_011_020 as pilot


@pytest.fixture
def configured_engine(monkeypatch):
    names = (
        "SOURCE_COMMIT",
        "SOURCE_BRANCH",
        "OUTPUT_BRANCH",
        "SOURCE_CHECKPOINT",
        "SOURCE_RUN_DIR",
        "SOURCE_EXPECTED_IDENTITY",
        "SOURCE_RELOAD_EVIDENCE",
        "SOURCE_UPDATE",
        "UPDATES",
        "EXPECTED_SOURCE_HASHES",
        "EXPECTED_SOURCE_ENVIRONMENT_HASH",
    )
    for name in names:
        monkeypatch.setattr(
            pilot.engine,
            name,
            getattr(pilot.engine, name),
        )
    pilot.configure_engine()
    yield


def test_fixed_schedule_and_update21_prohibition():
    assert pilot.UPDATES == tuple(range(11, 21))
    assert pilot.EVALUATION_UPDATES == (12, 14, 16, 18, 20)
    assert pilot.GLOBAL_STEPS[11] == [40, 41, 42, 43]
    assert pilot.GLOBAL_STEPS[20] == [76, 77, 78, 79]
    assert 21 not in pilot.UPDATES
    assert pilot.WALL_BUDGET_SECONDS == 43_200.0


def test_engine_configuration_pins_checkpoint010(configured_engine):
    assert pilot.engine.SOURCE_UPDATE == 10
    assert pilot.engine.SOURCE_CHECKPOINT.resolve() == (
        pilot.SOURCE_CHECKPOINT.resolve()
    )
    assert pilot.engine.UPDATES == pilot.UPDATES
    pilot.engine.validate_checkpoint_location(
        pilot.SOURCE_CHECKPOINT,
        10,
    )
    with pytest.raises(ValueError):
        pilot.engine.validate_checkpoint_location(
            pilot.SOURCE_CHECKPOINT,
            11,
        )


def test_source_checkpoint_and_cached_panel(configured_engine):
    source = pilot.source_checkpoint_audit()
    assert source["all_checks_pass"]
    assert all(source["checks"].values())
    cache = pilot.source_cached_panel()
    assert all(cache["checks"].values())


def test_exact_heldout_manifest_and_zero_self_kl(configured_engine):
    bundle = pilot.load_bundle(
        pilot.SOURCE_CHECKPOINT,
        pilot._json(pilot.SOURCE_EXPECTED_IDENTITY),
        10,
    )
    manifest, records, observations = pilot.restore_heldout_states(
        bundle["config"],
        bundle["encoder"],
    )
    assert manifest["manifest_hash"] == (
        "0ebd89bdaa587a10acda0f6b2bdba40f8b20bbfeb7b679bb0fc125308d0ea4fc"
    )
    assert len(records) == len(observations) == 32
    baseline = pilot.cached_policy_baseline()
    assert pilot.verify_policy_baseline(
        bundle, observations, baseline
    )["all_checks_pass"]
    rows, summary = pilot.endpoint_policy_evaluation(
        bundle,
        observations,
        baseline,
    )
    assert len(rows) == 32
    assert summary["endpoint_mean_kl"] == pytest.approx(0.0, abs=1.0e-15)
    assert summary["endpoint_max_kl"] == pytest.approx(0.0, abs=1.0e-15)


def test_cached_physical_baseline_identity(configured_engine):
    bundle = pilot.load_bundle(
        pilot.SOURCE_CHECKPOINT,
        pilot._json(pilot.SOURCE_EXPECTED_IDENTITY),
        10,
    )
    manifest, _records, _observations = pilot.restore_heldout_states(
        bundle["config"],
        bundle["encoder"],
    )
    baseline = pilot.cached_physical_baseline()
    audit = pilot.verify_physical_baseline(manifest, baseline)
    assert audit["all_checks_pass"]
    assert len(baseline) == 8


def test_partial_batch_interval_identity_contract(configured_engine):
    interval = {
        "m4_stage2_parameterization_used": "identity_zero_slack",
        "M4_effective_hash": pilot.diagnostic.EXPECTED_M4_HASH,
        "hbf_algorithm_hash_schema": "mode_specific_v8",
        "realized_gap_schema_version": "v2",
    }
    assert pilot._interval_identity_ok(interval)
    for key, invalid in (
        ("m4_stage2_parameterization_used", "gram_whitened"),
        ("M4_effective_hash", "0" * 64),
        ("hbf_algorithm_hash_schema", "mode_specific_v7"),
        ("realized_gap_schema_version", "v1"),
    ):
        changed = dict(interval)
        changed[key] = invalid
        assert not pilot._interval_identity_ok(changed)


@pytest.mark.parametrize(
    ("policy_values", "physical_values", "expected"),
    (
        (
            {"endpoint_mean_kl": 0.021, "endpoint_max_kl": 0.1},
            {},
            "EARLY_STOP_ENDPOINT_KL",
        ),
        (
            {"endpoint_mean_kl": 0.01, "endpoint_max_kl": 0.1},
            {"mean_reward_delta": -0.011},
            "EARLY_STOP_HELDOUT_MEAN",
        ),
        (
            {"endpoint_mean_kl": 0.01, "endpoint_max_kl": 0.1},
            {"mean_reward_delta": 0.0, "worst_reward_delta": -0.051},
            "EARLY_STOP_HELDOUT_WORST",
        ),
        (
            {"endpoint_mean_kl": 0.01, "endpoint_max_kl": 0.1},
            {
                "mean_reward_delta": 0.0,
                "worst_reward_delta": -0.04,
                "p10_reward_delta": -0.031,
            },
            "EARLY_STOP_HELDOUT_TAIL",
        ),
    ),
)
def test_periodic_gate_classifications(
    policy_values,
    physical_values,
    expected,
):
    policy = {"endpoint_mean_kl": 0.0, "endpoint_max_kl": 0.0}
    policy.update(policy_values)
    physical = {
        "mean_reward_delta": 0.0,
        "worst_reward_delta": 0.0,
        "p10_reward_delta": 0.0,
        "all_physical_valid": True,
        "queue_service_gate": True,
        "solver_safety_gate": True,
    }
    physical.update(physical_values)
    classification, _checks = pilot.periodic_gate(policy, physical)
    assert classification == expected


def test_periodic_gate_pass_and_safety_failure():
    policy = {"endpoint_mean_kl": 0.02, "endpoint_max_kl": 0.18}
    physical = {
        "mean_reward_delta": -0.01,
        "worst_reward_delta": -0.05,
        "p10_reward_delta": -0.03,
        "all_physical_valid": True,
        "queue_service_gate": True,
        "solver_safety_gate": True,
    }
    classification, checks = pilot.periodic_gate(policy, physical)
    assert classification is None
    assert all(checks.values())
    physical["solver_safety_gate"] = False
    classification, _checks = pilot.periodic_gate(policy, physical)
    assert classification == "FAIL_NUMERICAL_OR_SAFETY"


def test_manifest_resume_and_budget_accounting(tmp_path, monkeypatch):
    manifest = pilot.new_manifest(tmp_path)
    assert manifest["resume_update"] == 11
    assert manifest["next_unattempted_update"] == 11
    assert manifest["pending_evaluation_checkpoint"] is None
    assert manifest["resumable"]
    assert not manifest["partial_unconsumed_batch_exists"]
    monkeypatch.setattr(
        pilot.time,
        "time",
        lambda: manifest["pilot_started_epoch_seconds"] + 100.0,
    )
    assert pilot.remaining_budget(manifest) == pytest.approx(43_100.0)


def test_historical_hash_scan_excludes_current_pilot_reports():
    hashes, _manifest = pilot.collect_prior_transition_hashes()
    current_partial_hashes = {
        "066c8c2dd5b0c7a92ef7a1d8908002510ed29e03be97dd8cab224494948c8590",
        "92c1c4d1726ae45c9c82769ce1453f15608fa425f137dc0bff2c561d59089175",
        "3f1de62efd851e85dfec03edce6dc79eeefa54b5d6dfb5ea351282d3bd77ea26",
    }
    assert hashes.isdisjoint(current_partial_hashes)


def test_controller_uses_no_update21_or_physical_model_changes():
    source = inspect.getsource(pilot)
    assert "range(11, 21)" in source
    assert "update_21_attempted" in source
    assert "optimizer.step(" not in source
    assert "save_continuous_checkpoint(" not in source
    assert "range(11, 22)" not in source
    assert Path(pilot.REPORTS["summary"]).parent.name == "releases"
