from types import SimpleNamespace
import warnings

import numpy as np

from core.solver_advisory import (
    SolverAdvisoryCollector,
    solve_problem_with_advisory_capture,
)
from diagnostics.soft_fairness_updates_005_006 import (
    KNOWN_INACCURATE_TEXT,
    aggregate_advisory_audit,
    build_solver_advisory_rows,
    classify_warning,
    normalize_warning_text,
    update_critic_then_actor,
    validate_fairness_rows,
)


def _record(*, stage2_status="optimal_inaccurate"):
    audit = {
        "hard_postchecks_all_passed": True,
        "factorization_valid": True,
        "actual_hbf_reward_authority_confirmed": True,
        "finite_metrics": True,
        "physical_power_budget_valid": True,
        "factorized_hbf_gamma_fraction": 1.0,
        "active_user_rate_target_fraction": 1.0,
        "phase1_attempts": [
            {
                "phase": "phase1a",
                "attempt_name": "phase1a_warm_primary",
                "solver": "CLARABEL",
                "warm_start": True,
                "status": "optimal",
                "iterations": 7,
                "runtime_s": 1.0,
                "candidate_trustworthy": True,
            }
        ],
        "stage2_candidate_attempts": [
            {
                "attempt_name": "primary",
                "solver": "CLARABEL",
                "warm_start": True,
                "solver_status": stage2_status,
                "iterations": 11,
                "runtime_s": 2.0,
                "candidate_passed_all_postchecks": True,
            }
        ],
    }
    return {
        "fd_status": "optimal",
        "fd_result": SimpleNamespace(
            audit={
                "fd_solver": "CLARABEL",
                "fd_warm_start": True,
                "fd_solve_time": 0.5,
            }
        ),
        "realized_gap": SimpleNamespace(
            hbf_result=SimpleNamespace(audit=audit)
        ),
    }


def _known_warning():
    return {
        "category": "UserWarning",
        "message": (
            "Solution may be inaccurate. Try another solver, adjusting the "
            "solver settings, or solve with verbose=True for more information."
        ),
        "filename": "problem.py",
        "lineno": 1504,
    }


def test_warning_normalization_and_known_advisory_classification():
    warning = classify_warning(_known_warning())
    assert warning["normalized_warning_text"] == KNOWN_INACCURATE_TEXT
    assert warning["advisory_category"] == "cvxpy_solution_may_be_inaccurate"
    assert warning["known_category"] is True
    assert warning["fatal"] is False
    assert normalize_warning_text(" a\n b ") == "a b"


def test_invalid_numerical_warning_is_fatal():
    warning = classify_warning(
        {"category": "RuntimeWarning", "message": "invalid value in log2"}
    )
    assert warning["advisory_category"] == "fatal_numerical_warning"
    assert warning["known_category"] is True
    assert warning["fatal"] is True


def test_previously_unseen_warning_is_fatal():
    warning = classify_warning(
        {"category": "UserWarning", "message": "new solver advisory"}
    )
    assert warning["advisory_category"] == "unseen_warning_category"
    assert warning["known_category"] is False
    assert warning["fatal"] is True


def test_advisory_is_mapped_to_the_exact_inaccurate_attempt_without_new_solve():
    rows = build_solver_advisory_rows(
        [_record()],
        [_known_warning()],
        update=5,
        transition=0,
        source="rollout",
        global_step=16,
    )
    assert len(rows) == 3
    advisory = [
        row
        for row in rows
        if row["advisory_category"]
        == "cvxpy_solution_may_be_inaccurate"
    ]
    assert len(advisory) == 1
    assert advisory[0]["phase"] == "stage2"
    assert advisory[0]["attempt_identifier"] == "primary"
    assert advisory[0]["solver_name"] == "CLARABEL"
    assert advisory[0]["warm_cold_status"] == "warm"
    assert advisory[0]["all_candidate_postchecks_passed"] is True
    assert advisory[0]["factorization_passed"] is True
    assert advisory[0]["actual_hbf_hard_checks_passed"] is True
    assert all(row["advisory_mapping_complete"] for row in rows)


def test_inaccurate_status_without_emitted_warning_is_still_fully_mapped():
    rows = build_solver_advisory_rows(
        [_record()],
        [],
        update=5,
        transition=0,
        source="rollout",
        global_step=16,
    )
    assert all(row["advisory_mapping_complete"] for row in rows)


def test_inaccurate_advisory_without_eligible_attempt_is_mapping_failure():
    rows = build_solver_advisory_rows(
        [_record(stage2_status="optimal")],
        [_known_warning()],
        update=5,
        transition=0,
        source="rollout",
        global_step=16,
    )
    assert not all(row["advisory_mapping_complete"] for row in rows)


def test_fixed_reference_fd_solve_is_an_explicit_advisory_attempt():
    record = _record()
    record["fixed_sensing_reference"] = {
        "cache_hit": False,
        "reference_fd_status": "optimal_inaccurate",
        "reference_fd_audit": {
            "fd_solver": "CLARABEL",
            "fd_warm_start_used": True,
            "fd_solve_time": 0.75,
        },
    }
    rows = build_solver_advisory_rows(
        [record],
        [_known_warning(), _known_warning()],
        update=5,
        transition=0,
        source="rollout",
        global_step=16,
    )
    warned = [
        row
        for row in rows
        if row["advisory_category"]
        == "cvxpy_solution_may_be_inaccurate"
    ]
    assert len(rows) == 4
    assert [row["phase"] for row in warned] == [
        "fixed_reference_fd",
        "stage2",
    ]
    assert all(row["advisory_mapping_complete"] for row in rows)


def test_fairness_rows_preserve_bounded_nonfatal_contract():
    rows = [
        {
            "fairness_deficit": 0.0,
            "fairness_penalty": 0.0,
            "relative_fairness_is_fatal": False,
            "fairness_only_extra_solver_calls": 0,
        },
        {
            "fairness_deficit": 1.0,
            "fairness_penalty": 0.05,
            "relative_fairness_is_fatal": False,
            "fairness_only_extra_solver_calls": 0,
        },
    ]
    assert validate_fairness_rows(rows)
    rows[1]["fairness_penalty"] = 0.0500001
    assert not validate_fairness_rows(rows)


def test_critic_step_occurs_before_actor_step_and_rollout_is_consumed_once():
    order = []
    critic_result = SimpleNamespace(name="critic")
    actor_result = SimpleNamespace(name="actor")

    class Rollout:
        transitions = [{"terminated": False, "truncated": False}]

        def duration_aware_gae(self, gamma, gae_lambda):
            one = np.ones(1)
            return one, one, one, one, False

        def consume(self):
            order.append("consume")
            return list(self.transitions)

    class Critic:
        def critic_update(self, *args, **kwargs):
            order.append("critic")
            return critic_result

    class Policy:
        def actor_update(self, *args, **kwargs):
            order.append("actor")
            assert kwargs["mask_duration_policy_gradient"] is True
            return actor_result

    contract = SimpleNamespace(
        gamma_fast=0.99,
        gae_lambda=0.95,
        critic_learning_rate=5.0e-4,
        actor_learning_rate=1.0e-4,
        entropy_coefficient=1.0e-3,
        gradient_clip=10.0,
        beta_position=1.0,
    )
    result = update_critic_then_actor(
        Policy(), Critic(), Rollout(), contract
    )
    assert order == ["critic", "actor", "consume"]
    assert result.critic is critic_result
    assert result.actor is actor_result
    assert result.consumed_transitions == 1


def test_advisory_aggregate_reports_exact_categories():
    rows = build_solver_advisory_rows(
        [_record()],
        [_known_warning()],
        update=6,
        transition=1,
        source="rollout",
        global_step=21,
    )
    audit = aggregate_advisory_audit(rows)
    assert audit["solver_attempt_count"] == 3
    assert audit["advisory_count"] == 1
    assert audit["categories"] == {
        "cvxpy_solution_may_be_inaccurate": 1
    }
    assert audit["fatal_warning_count"] == 0
    assert audit["unseen_advisory_count"] == 0
    assert audit["mapping_failure_count"] == 0


def test_exact_solve_boundary_capture_does_not_add_a_solver_call():
    calls = []

    class Problem:
        status = "optimal_inaccurate"
        solver_stats = SimpleNamespace(
            solver_name="CLARABEL",
            num_iters=13,
            solve_time=0.25,
        )

        def solve(self, **kwargs):
            calls.append(kwargs)
            warnings.warn(
                "Solution may be inaccurate. Try another solver, adjusting "
                "the solver settings, or solve with verbose=True for more "
                "information.",
                UserWarning,
            )
            return 7

    problem = Problem()
    with SolverAdvisoryCollector(
        update=5,
        transition=0,
        source="unit",
        global_step=16,
    ) as collector:
        with warnings.catch_warnings(record=True) as outer:
            warnings.simplefilter("always")
            result = solve_problem_with_advisory_capture(
                problem,
                solver="CLARABEL",
                warm_start=True,
                phase="stage2",
                attempt_identifier="primary",
                solve_kwargs={"verbose": False},
            )
    assert result == 7
    assert len(calls) == 1
    assert calls[0] == {
        "solver": "CLARABEL",
        "warm_start": True,
        "verbose": False,
    }
    assert len(collector.records) == 1
    assert collector.records[0]["solver_status"] == "optimal_inaccurate"
    assert len(collector.records[0]["warnings"]) == 1
    assert len(outer) == 1


def test_default_warm_start_is_not_added_to_legacy_solver_call():
    calls = []

    class Problem:
        status = "optimal"
        solver_stats = None

        def solve(self, **kwargs):
            calls.append(kwargs)
            return 3

    result = solve_problem_with_advisory_capture(
        Problem(),
        solver=None,
        warm_start=None,
        phase="fd_sdp",
        attempt_identifier="fd_sdp_default_solver",
        solve_kwargs={"eps": 1.0e-5},
    )
    assert result == 3
    assert calls == [{"eps": 1.0e-5}]


def test_exact_advisory_rows_count_each_warning_without_extra_attempts():
    solver_record = {
        "fast_interval": 0,
        "phase": "stage2",
        "attempt_identifier": "primary",
        "solver_name": "CLARABEL",
        "warm_cold_status": "warm",
        "solver_status": "optimal_inaccurate",
        "solver_iterations": 11,
        "solver_runtime_seconds": 2.0,
        "warnings": [_known_warning(), _known_warning()],
    }
    rows = build_solver_advisory_rows(
        [_record()],
        [_known_warning(), _known_warning()],
        update=5,
        transition=0,
        source="rollout",
        global_step=16,
        solver_advisory_records=[solver_record],
    )
    audit = aggregate_advisory_audit(rows)
    assert len(rows) == 1
    assert rows[0]["warning_count"] == 2
    assert rows[0]["exact_solve_boundary_capture"] is True
    assert audit["solver_attempt_count"] == 1
    assert audit["advisory_count"] == 2
    assert audit["categories"] == {
        "cvxpy_solution_may_be_inaccurate": 2
    }
