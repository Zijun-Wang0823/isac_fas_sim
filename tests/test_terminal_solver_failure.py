import copy
from types import SimpleNamespace

import numpy as np
import pytest

from diagnostics.layer1_five_update_smoke import value_hash
from diagnostics.terminal_solver_failure_update5 import (
    checkpoint_terminal_schemas,
)
from train.continuous_stage1_common import OnPolicyRolloutBuffer
from train.terminal_solver_failure import (
    KNOWN_CVXPY_INACCURATE_TEXT,
    SOLVER_FAILURE_TERMINAL,
    TERMINAL_SOLVER_FAILURE_SCHEMA,
    TerminalSolverFailureContract,
    audit_terminal_solver_failure_eligibility,
    compose_terminal_solver_failure_return,
    reset_environment_after_terminal_failure,
    validate_terminal_transition,
)


class Config:
    def __post_init__(self):
        return None


class Channel:
    def __init__(self):
        self.h = np.ones((1, 1, 2), dtype=complex)
        self.a = np.ones((1, 1, 2), dtype=complex)
        self.H = None
        self.A = None

    def validate(self, config, num_available_elements=None):
        assert num_available_elements == 2


class Schedule:
    def __init__(self):
        self.M_c = np.ones((1, 1), dtype=bool)
        self.M_s = np.ones((1, 1), dtype=bool)

    def validate(self, config):
        return None


class Environment:
    def __init__(self):
        self.state = {"counter": 3, "values": np.arange(3)}

    def get_full_snapshot(self):
        return copy.deepcopy(self.state)

    def restore_full_snapshot(self, snapshot):
        self.state = copy.deepcopy(snapshot)


def _audit(*, successful):
    if successful:
        return {
            "hard_postchecks_all_passed": True,
            "factorization_valid": True,
            "actual_hbf_reward_authority_confirmed": True,
            "finite_metrics": True,
            "physical_power_budget_valid": True,
            "factorized_hbf_gamma_fraction": 1.0,
            "active_user_rate_target_fraction": 1.0,
            "stage2_candidate_attempts": [
                {
                    "attempt_name": "primary",
                    "candidate_passed_all_postchecks": True,
                    "candidate_acceptance_status": "primary_candidate_passed",
                }
            ],
            "fallback_status": "not_used",
            "fallback_used": False,
        }
    return {
        "hard_postchecks_all_passed": False,
        "factorization_valid": None,
        "actual_hbf_reward_authority_confirmed": False,
        "finite_metrics": False,
        "physical_power_budget_valid": False,
        "factorized_hbf_gamma_fraction": 0.0,
        "active_user_rate_target_fraction": 0.0,
        "stage2_status": "fallback_candidate_failed_postchecks",
        "failure_reason": "psd_within_tolerance,physical_power",
        "fallback_status": "optimal_inaccurate",
        "fallback_used": True,
        "stage2_candidate_attempts": [
            {
                "attempt_name": "primary",
                "candidate_passed_all_postchecks": False,
                "candidate_acceptance_status": "solver_failed_before_candidate",
            },
            {
                "attempt_name": "fallback_after_primary_exception",
                "candidate_passed_all_postchecks": False,
                "candidate_acceptance_status": (
                    "candidate_failed_non_psd_postchecks"
                ),
                "candidate_failure_reason": (
                    "psd_within_tolerance,physical_power"
                ),
            },
        ],
    }


def _record(*, successful, reward):
    audit = _audit(successful=successful)
    hbf_result = SimpleNamespace(
        status="ok" if successful else "failed",
        audit=audit,
    )
    fd_result = SimpleNamespace(
        C=np.eye(2, dtype=complex)[None, None],
        S=np.eye(2, dtype=complex)[None],
        xi=np.zeros((1, 1)),
        C_tilde=None,
        S_tilde=None,
        reduced_bases=None,
    )
    return {
        "channel": Channel(),
        "schedule": Schedule(),
        "fd_result": fd_result,
        "realized_gap": SimpleNamespace(hbf_result=hbf_result),
        "fast_reward": reward,
        "physical_state_hash": "1" * 64,
        "placement_hash": "2" * 64,
        "channel_hash": "3" * 64,
        "schedule_hash": "4" * 64,
    }


def _solver_records():
    return [
        {
            "fast_interval": 1,
            "phase": "stage2",
            "attempt_identifier": "primary",
            "solver_status": "exception",
            "exception_type": "PanicException",
            "exception_message": "SVD error: SVD(1)",
        },
        {
            "fast_interval": 1,
            "phase": "stage2",
            "attempt_identifier": "fallback_after_primary_exception",
            "solver_status": "optimal_inaccurate",
            "exception_type": "",
            "exception_message": "",
        },
    ]


def _warning():
    return {
        "category": "UserWarning",
        "message": KNOWN_CVXPY_INACCURATE_TEXT,
    }


def _terminal_transition(**overrides):
    transition = {
        "features": np.zeros(2),
        "fa_embeddings": np.zeros((1, 2)),
        "raw_position_latent": np.zeros(1),
        "current_feasible_positions_normalized": np.zeros(1),
        "executed_target_normalized": np.zeros(1),
        "stay_action": 0,
        "duration_action": 2,
        "duration_index": 0,
        "action_log_probability": -0.5,
        "policy_entropy": 0.2,
        "reward": 0.1,
        "value_estimate": 0.3,
        "next_value_estimate": 0.0,
        "terminated": True,
        "truncated": False,
        "selected_duration": 2,
        "episode_index": 0,
        "global_step": 4,
        "outcome_type": SOLVER_FAILURE_TERMINAL,
        "terminal_transition_schema": TERMINAL_SOLVER_FAILURE_SCHEMA,
        "bootstrap_value": 0.0,
        "discount_to_next_value": 0.0,
        "actual_hbf_metric_available": False,
        "actual_hbf_reward_authority_confirmed": False,
        "invalid_candidate_executed": False,
        "solver_calls_added_by_terminal_contract": 0,
    }
    transition.update(overrides)
    return transition


def test_finite_exhausted_solver_path_is_eligible():
    audit = audit_terminal_solver_failure_eligibility(
        [
            _record(successful=True, reward=0.25),
            _record(successful=False, reward=-30.0),
        ],
        _solver_records(),
        [_warning()],
        config=Config(),
        exception=RuntimeError("null HBF utility after solver exception"),
    )
    assert audit["eligible"] is True
    assert all(audit["checks"].values())
    assert audit["failed_interval_index"] == 1
    assert audit["valid_pre_failure_rewards"] == [0.25]
    assert audit["solver_calls_added_by_terminal_contract"] == 0


def test_nonfinite_solver_input_is_ineligible_and_remains_fatal():
    records = [
        _record(successful=True, reward=0.25),
        _record(successful=False, reward=-30.0),
    ]
    records[1]["channel"].h[0, 0, 0] = np.nan
    audit = audit_terminal_solver_failure_eligibility(
        records,
        _solver_records(),
        [_warning()],
        config=Config(),
        exception=RuntimeError("solver exception"),
    )
    assert audit["eligible"] is False
    assert audit["checks"]["solver_inputs_finite"] is False


def test_unknown_warning_is_ineligible():
    audit = audit_terminal_solver_failure_eligibility(
        [
            _record(successful=True, reward=0.25),
            _record(successful=False, reward=-30.0),
        ],
        _solver_records(),
        [{"category": "UserWarning", "message": "unknown warning"}],
        config=Config(),
        exception=RuntimeError("solver exception"),
    )
    assert audit["eligible"] is False
    assert audit["checks"]["warning_categories_known"] is False


def test_terminal_return_at_interval_zero_is_fixed_penalty():
    assert compose_terminal_solver_failure_return(
        [],
        failed_interval_index=0,
        gamma_fast=0.99,
    ) == pytest.approx(-0.10)


def test_terminal_return_at_interval_one_uses_existing_fast_discount():
    assert compose_terminal_solver_failure_return(
        [0.25],
        failed_interval_index=1,
        gamma_fast=0.99,
    ) == pytest.approx(0.25 + 0.99 * -0.10)


def test_terminal_transition_has_zero_bootstrap_in_duration_aware_gae():
    rollout = OnPolicyRolloutBuffer([_terminal_transition()])
    returns, advantages, _, bootstrap, _ = rollout.duration_aware_gae(
        0.99, 0.95
    )
    assert bootstrap.tolist() == [0.0]
    assert returns.tolist() == pytest.approx([0.1])
    assert advantages.tolist() == pytest.approx([-0.2])


def test_reset_state_equals_pre_action_state():
    env = Environment()
    before = env.get_full_snapshot()
    env.state["counter"] = 99
    audit = reset_environment_after_terminal_failure(
        env, before, state_hash_fn=value_hash
    )
    assert audit["reset_matches_pre_action_state"] is True
    assert value_hash(env.get_full_snapshot()) == value_hash(before)


def test_environment_reset_does_not_rewind_policy_rng():
    env = Environment()
    before = env.get_full_snapshot()
    rng = np.random.default_rng(123)
    rng.random()
    post_sampling = copy.deepcopy(rng.bit_generator.state)
    reset_environment_after_terminal_failure(
        env, before, state_hash_fn=value_hash
    )
    assert value_hash(rng.bit_generator.state) == value_hash(post_sampling)


def test_failed_action_appears_exactly_once_and_counts_toward_batch():
    rollout = OnPolicyRolloutBuffer()
    transitions = [
        _terminal_transition(global_step=index, episode_index=index)
        for index in range(4)
    ]
    for transition in transitions:
        rollout.append(transition)
    assert len(rollout) == 4
    assert [row["global_step"] for row in rollout.transitions] == [0, 1, 2, 3]
    assert len(rollout.consume()) == 4
    assert rollout.total_consumed == 4
    assert len(rollout) == 0


def test_terminal_transition_rejects_fabricated_hbf_authority():
    with pytest.raises(ValueError, match="cannot claim HBF authority"):
        validate_terminal_transition(
            _terminal_transition(
                actual_hbf_reward_authority_confirmed=True
            )
        )


def test_terminal_transition_rejects_added_solver_call():
    with pytest.raises(ValueError, match="added a solver call"):
        validate_terminal_transition(
            _terminal_transition(
                solver_calls_added_by_terminal_contract=1
            )
        )


def test_normal_transition_without_terminal_schema_remains_compatible():
    transition = _terminal_transition(
        outcome_type="normal_hbf_success",
        terminated=False,
        next_value_estimate=0.4,
    )
    for key in (
        "terminal_transition_schema",
        "bootstrap_value",
        "discount_to_next_value",
        "actual_hbf_metric_available",
        "actual_hbf_reward_authority_confirmed",
        "invalid_candidate_executed",
        "solver_calls_added_by_terminal_contract",
    ):
        transition.pop(key)
    rollout = OnPolicyRolloutBuffer([transition])
    assert len(rollout) == 1


def test_checkpoint_terminal_schema_uses_provenance_and_state_stores():
    metadata = {
        "checkpoint_provenance": {
            "terminal_transition_schema": TERMINAL_SOLVER_FAILURE_SCHEMA
        }
    }
    state = {
        "trainer_state": {
            "terminal_transition_schema": TERMINAL_SOLVER_FAILURE_SCHEMA
        }
    }

    assert checkpoint_terminal_schemas(metadata, state) == (
        TERMINAL_SOLVER_FAILURE_SCHEMA,
        TERMINAL_SOLVER_FAILURE_SCHEMA,
    )


def test_terminal_contract_penalty_is_fixed_and_not_tunable():
    assert TerminalSolverFailureContract().penalty == -0.10
    with pytest.raises(ValueError, match="must remain -0.10"):
        TerminalSolverFailureContract(penalty=-0.2)
