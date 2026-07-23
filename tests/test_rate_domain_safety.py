from __future__ import annotations

import copy
from pathlib import Path
import warnings

import numpy as np
import pytest

from core.rate_domain import RateDomainTolerances, evaluate_rate_domain
from core.sensing_objective import (
    LEGACY_FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION,
)
from diagnostics.failed_transition_rate_domain_repair_update2 import (
    CHECKPOINT_DIRECTORY,
    SEED,
    TrainerContract,
    WarningCapture,
    build_components,
    checkpoint_paths,
)
from diagnostics.layer1_five_update_smoke import (
    EXPECTED_M4_HASH as HISTORICAL_M4_HASH,
    EXPECTED_M4_SCHEMA as HISTORICAL_M4_SCHEMA,
)
from policies.top_state_encoder import PermutationAwareTopStateEncoder
from train.continuous_stage1_common import (
    DEFAULT_CONTINUOUS_CONFIG,
    legacy_fixed_reference_reward_contract,
    load_continuous_checkpoint,
    load_continuous_stage1_config,
    migrate_continuous_checkpoint_hbf_implementation,
)


def _single_pair(
    useful: complex | float,
    interference: complex | float,
    sensing: complex | float,
    noise: float = 1.0,
):
    return evaluate_rate_domain(
        np.asarray([[useful]], dtype=complex),
        np.asarray([[interference]], dtype=complex),
        np.asarray([[sensing]], dtype=complex),
        np.asarray([noise], dtype=float),
        np.asarray([[True]]),
        1.0,
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_rate_domain_rejects_nonfinite_before_log2(bad: float) -> None:
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = _single_pair(bad, 0.0, 0.0)
    assert not result.valid
    assert not result.rate_domain_finite
    assert result.first_failure["failure_reason"] == "nonfinite_input"
    assert not captured


def test_rate_domain_rejects_nonpositive_denominator() -> None:
    result = _single_pair(0.0, 0.0, 0.0, noise=0.0)
    assert not result.valid
    assert not result.rate_domain_positive_denominator
    assert result.first_failure["failure_reason"] == "nonpositive_denominator"
    assert np.isnan(result.rate_per_pair_bps[0, 0]) or (
        result.rate_per_pair_bps[0, 0] == 0.0
    )


def test_tiny_negative_quadratic_residue_is_repaired_and_audited() -> None:
    result = _single_pair(-5.0e-15, 0.0, 0.0)
    assert result.valid
    assert result.tiny_nonnegative_residue_repaired
    assert result.useful_signal[0, 0] == 0.0
    assert result.rows[0]["useful_signal_original_real"] == -5.0e-15
    assert result.rows[0]["repaired_fields"] == ["useful_signal"]


def test_material_negative_quadratic_form_is_rejected() -> None:
    result = _single_pair(-1.0e-6, 0.0, 0.0)
    assert not result.valid
    assert not result.tiny_nonnegative_residue_repaired
    assert result.first_failure["failure_reason"] == "material_negative_useful_signal"


def test_relative_nonnegative_tolerance_is_explicit() -> None:
    tolerances = RateDomainTolerances(
        nonnegative_absolute=0.0,
        nonnegative_relative=1.0e-6,
        imaginary_absolute=1.0e-14,
        imaginary_relative=0.0,
    )
    result = evaluate_rate_domain(
        [[-5.0e-7]],
        [[0.0]],
        [[0.0]],
        [1.0],
        [[True]],
        1.0,
        tolerances=tolerances,
        quadratic_scale=[[1.0]],
    )
    assert result.valid
    assert result.rows[0]["nonnegative_tolerance"] == pytest.approx(1.0e-6)


def test_no_direct_unsafe_log2_remains_in_m4_hbf_paths() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = (
        root / "solvers" / "hbf_full_covariance.py",
        root / "solvers" / "hbf_grouped_ttd.py",
        root / "solvers" / "codeword_gap.py",
        root / "solvers" / "hbf_communication_preservation.py",
    )
    offenders = [str(path) for path in paths if "np.log2" in path.read_text()]
    assert not offenders


def test_warning_capture_includes_file_line_and_stack() -> None:
    with WarningCapture() as captured:
        warnings.warn("synthetic invalid log2", RuntimeWarning)
    assert len(captured.records) == 1
    row = captured.records[0]
    assert row["category"] == "RuntimeWarning"
    assert row["message"] == "synthetic invalid log2"
    assert row["file"].endswith("test_rate_domain_safety.py")
    assert row["line_number"] > 0
    assert row["stack"]


def test_exact_checkpoint_rng_reproduces_same_sampled_action(tmp_path: Path) -> None:
    if not CHECKPOINT_DIRECTORY.exists():
        pytest.skip("canonical migrated checkpoint is not available")
    config = load_continuous_stage1_config(DEFAULT_CONTINUOUS_CONFIG, seed=SEED)
    encoder = PermutationAwareTopStateEncoder(config)
    policy, critic, env, policy_rng, rollout = build_components(
        config, encoder, TrainerContract()
    )
    paths = checkpoint_paths(CHECKPOINT_DIRECTORY)
    with pytest.raises(ValueError, match="incompatible continuous checkpoint"):
        load_continuous_checkpoint(
            paths.actor,
            paths.critic,
            paths.metadata,
            policy,
            critic,
            config,
            policy_rng,
            env,
            rollout,
            state_path=paths.state,
        )
    paths, report = migrate_continuous_checkpoint_hbf_implementation(
        paths,
        tmp_path / "checkpoint_001_scaled_epigraph_migrated",
        policy,
        critic,
        config,
        policy_rng,
        env,
        rollout,
        expected_source_hbf_hash=HISTORICAL_M4_HASH,
        expected_source_hbf_schema=HISTORICAL_M4_SCHEMA,
        expected_source_config_hash=(
            "1f1bdc1b2d3b6d929154c2d52173dff4fa8d01805d86388dd78d01b463ca368f"
        ),
        expected_source_sensing_schema=(
            LEGACY_FIXED_REFERENCE_SENSING_OBJECTIVE_SCHEMA_VERSION
        ),
        expected_source_reward_contract=(
            legacy_fixed_reference_reward_contract(config)
        ),
        migration_classification=(
            "soft_fairness_and_hbf_metadata_migration_only"
        ),
        checkpoint_provenance={"test": "scaled_epigraph_migration"},
        preserve_scheduler_calibration_on_identity_only_change=True,
    )
    assert report["identity_preserved"] is True
    assert report["environment_snapshot_identity_only_migration"] is True
    assert report["environment_snapshot_migration"][
        "scheduler_calibration_values_preserved"
    ] is True
    assert report["ordinary_reload_verified"] is True
    load_continuous_checkpoint(
        paths.actor,
        paths.critic,
        paths.metadata,
        policy,
        critic,
        config,
        policy_rng,
        env,
        rollout,
        state_path=paths.state,
    )
    encoded = encoder.encode(env.get_top_state())
    state = copy.deepcopy(policy_rng.bit_generator.state)
    first = policy.sample_action(encoded, policy_rng)
    policy_rng.bit_generator.state = copy.deepcopy(state)
    second = policy.sample_action(encoded, policy_rng)
    assert first.stay_index == second.stay_index
    assert first.duration_index == second.duration_index
    assert np.array_equal(first.raw_position_latent, second.raw_position_latent)
    assert np.array_equal(
        first.action.target_positions_normalized,
        second.action.target_positions_normalized,
    )
