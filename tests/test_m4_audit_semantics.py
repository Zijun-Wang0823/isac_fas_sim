import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.config import load_config
from diagnostics.fd_hbf_rate_decomposition_diagnostic import _select_tier2
from diagnostics.m4_release_closeout import reevaluate_historical_tier1
from diagnostics.m4_tier2_validation import (
    build_actual_interval_overlap_report,
    prepare_tier2,
)
from diagnostics.qos_aware_hbf_diagnostic import (
    _critical_margin_summary,
    _continuous_postcheck_metadata,
    _failure_aware_valid_only_statistics,
    _solver_residual_metadata,
    _solver_metadata_summary,
    _stage1_solver_metadata,
    _stage2_solver_metadata,
    _write_csv,
    _write_json,
)
from solvers.hbf_communication_preservation import (
    full_covariance_sensing_first_hbf_config,
)
from solvers.hbf_full_covariance import _failed_result


def _stage1_failure():
    return _failed_result(
        load_config(),
        status="fixed_analog_full_covariance_numerical_failure",
        audit={
            "stage1_solver_status": "failed",
            "stage1_final_status": "failed",
            "primary_stage1_solver": "CLARABEL",
            "primary_stage1_status": "exception",
            "primary_stage1_exception_type": "SimulatedPanic",
            "primary_stage1_exception_message": "SVD error: SVD(1)",
            "primary_stage1_traceback": "traceback text",
            "primary_stage1_solver_options": {"tol_feas": 1.0e-8},
            "primary_stage1_solve_time": 0.25,
            "primary_stage1_num_iters": None,
            "primary_stage1_solver_stats": {"solver_name": None},
            "primary_stage1_extra_stats": None,
            "stage1_selected_solver": "SCS",
            "stage1_fallback_solver": "SCS",
            "stage1_fallback_used": True,
            "stage1_fallback_status": "exception",
            "stage1_fallback_solver_options": {"eps": 1.0e-6},
            "stage1_fallback_solve_time": 0.5,
            "stage1_fallback_num_iters": None,
            "stage1_fallback_solver_stats": {"solver_name": None},
            "stage1_fallback_exception_type": "SolverError",
            "stage1_fallback_exception_message": "fallback failed",
            "stage1_fallback_traceback": "fallback traceback",
        },
    )


def test_stage1_failure_marks_all_downstream_evaluations_not_run_and_null():
    audit = _stage1_failure().audit

    assert audit["full_covariance_stage1_status"] == "failed"
    assert audit["full_covariance_stage2_status"] == "not_run"
    assert audit["selected_stage2_solver"] == "not_run"
    for key in (
        "gamma_evaluation_status",
        "rate_evaluation_status",
        "power_evaluation_status",
        "sensing_evaluation_status",
        "factorization_evaluation_status",
    ):
        assert audit[key] == "not_run"
    for key in (
        "raw_covariance_gamma_fraction",
        "factorized_hbf_gamma_fraction",
        "active_user_rate_target_fraction",
        "raw_covariance_power_valid",
        "physical_power_budget_valid",
        "covariance_factor_power_consistency_valid",
        "raw_covariance_sensing_utility",
        "factorized_hbf_sensing_utility",
    ):
        assert audit[key] is None


def test_stage1_and_stage2_metadata_preserve_failure_without_fake_clarabel():
    result = _stage1_failure()
    algorithm = full_covariance_sensing_first_hbf_config()
    row = {
        **_stage1_solver_metadata(result.audit, algorithm),
        **_stage2_solver_metadata(result.audit, algorithm),
    }

    assert row["primary_stage1_exception_type"] == "SimulatedPanic"
    assert row["stage1_fallback_used"] is True
    assert row["stage1_fallback_status"] == "exception"
    assert row["selected_stage2_solver"] == "not_run"
    assert row["primary_stage2_status"] == "not_run"
    summary = _solver_metadata_summary([row])
    assert summary["stage1_fallback_usage_count"] == 1
    assert summary["stage1_fallback_failure_count"] == 1
    assert summary["selected_stage2_solver_counts"] == {}


def test_failure_aware_and_valid_only_statistics_are_not_mixed():
    statistics = _failure_aware_valid_only_statistics(
        [0.9, None, 0.8],
        [True, False, True],
        failure_value=0.0,
    )

    assert statistics["success_fraction"] == pytest.approx(2.0 / 3.0)
    assert statistics["failure_count"] == 1
    assert statistics["status_success_count"] == 2
    assert statistics["status_success_fraction"] == pytest.approx(2.0 / 3.0)
    assert statistics["finite_metric_count"] == 2
    assert statistics["finite_metric_fraction"] == pytest.approx(2.0 / 3.0)
    assert statistics["valid_metric_count"] == 2
    assert statistics["valid_metric_fraction"] == pytest.approx(2.0 / 3.0)
    assert statistics["valid_only_count"] == 2
    assert statistics["failure_aware_mean"] == pytest.approx(1.7 / 3.0)
    assert statistics["valid_only_mean"] == pytest.approx(0.85)
    assert statistics["failure_aware_minimum"] == pytest.approx(0.0)
    assert statistics["valid_only_minimum"] == pytest.approx(0.8)


def test_not_run_gamma_is_failure_aware_zero_but_never_valid_only():
    statistics = _failure_aware_valid_only_statistics(
        [1.0, None],
        [True, False],
        failure_value=0.0,
    )

    assert statistics["failure_aware_mean"] == pytest.approx(0.5)
    assert statistics["valid_only_count"] == 1
    assert statistics["valid_only_mean"] == pytest.approx(1.0)


def test_failed_finite_metric_is_excluded_from_valid_only_statistics():
    statistics = _failure_aware_valid_only_statistics(
        [0.9, 0.4, None],
        [True, False, True],
        failure_value=0.0,
    )

    assert statistics["status_success_count"] == 2
    assert statistics["finite_metric_count"] == 2
    assert statistics["valid_metric_count"] == 1
    assert statistics["valid_only_count"] == 1
    assert statistics["valid_only_mean"] == pytest.approx(0.9)
    assert statistics["failure_count"] == 2
    assert statistics["success_fraction"] == pytest.approx(1.0 / 3.0)


def test_null_solver_residuals_remain_null_and_unavailable():
    metadata = _solver_residual_metadata(None, prefix="stage2")

    assert metadata == {
        "stage2_primal_residual": None,
        "stage2_dual_residual": None,
        "stage2_gap": None,
        "stage2_residual_availability": False,
    }


def test_margin_aggregation_identifies_worst_interval():
    summary = _critical_margin_summary(
        [
            {
                "interval_identity": "case-a|0",
                "minimum_factorized_hbf_normalized_gamma_margin": 0.2,
                "minimum_user_rate_margin_bps": 5.0,
            },
            {
                "interval_identity": "case-b|1",
                "minimum_factorized_hbf_normalized_gamma_margin": -0.1,
                "minimum_user_rate_margin_bps": 8.0,
            },
        ]
    )

    gamma = summary["minimum_factorized_hbf_normalized_gamma_margin"]
    rate = summary["minimum_user_rate_margin_bps"]
    assert gamma["minimum"] == pytest.approx(-0.1)
    assert gamma["worst_interval_identity"] == "case-b|1"
    assert rate["minimum"] == pytest.approx(5.0)
    assert rate["worst_interval_identity"] == "case-a|0"


def test_missing_failure_path_gamma_margins_export_as_null_without_broadcast():
    schedule = SimpleNamespace(M_c=np.ones((2, 3), dtype=bool))
    metadata = _continuous_postcheck_metadata(
        {
            "pair_scale_w": np.ones((3, 2), dtype=float),
            "actual_rate_bps": np.ones(3, dtype=float),
            "target_rate_bps": np.ones(3, dtype=float),
        },
        schedule,
        target_user=0,
    )

    assert metadata["minimum_raw_covariance_gamma_margin"] is None
    assert metadata["minimum_raw_covariance_normalized_gamma_margin"] is None
    assert metadata["minimum_factorized_hbf_gamma_margin"] is None
    assert metadata["minimum_factorized_hbf_normalized_gamma_margin"] is None
    assert metadata["worst_gamma_pair_user"] is None
    assert metadata["worst_gamma_pair_rb"] is None


def test_tier2_overlap_replacement_is_deterministic_and_performance_independent():
    rows = []
    placements = ("compact_center", "compact_left", "full_aperture_uniform")
    for placement in placements:
        for offset in range(2):
            for user in range(6):
                for rb_count in range(1, 5):
                    rows.append(
                        {
                            "placement_mode": placement,
                            "trajectory_offset": str(offset),
                            "user_index": str(user),
                            "assigned_rb_count": str(rb_count),
                            "is_reference_max": str(rb_count == 4),
                            "actual_hbf_rate_bps": str(1.0e12 - rb_count),
                        }
                    )
    excluded = {
        ("compact_center", 0, 3, 4),
        ("compact_center", 0, 4, 4),
        ("compact_center", 1, 1, 4),
    }

    selected = _select_tier2(rows, excluded_case_keys=excluded)
    keys = {
        (
            row["placement_mode"],
            int(row["trajectory_offset"]),
            int(row["user_index"]),
            int(row["assigned_rb_count"]),
        )
        for row in selected
    }

    assert len(selected) == 36
    assert not keys.intersection(excluded)
    assert ("compact_center", 0, 3, 3) in keys
    assert ("compact_center", 0, 4, 3) in keys
    assert ("compact_center", 1, 1, 3) in keys
    replacements = [row for row in selected if row["tier2_replacement_reason"]]
    assert len(replacements) == 3


def test_current_final_tier1_artifact_still_passes_corrected_audit():
    artifact = (
        Path(__file__).resolve().parents[1]
        / "runs"
        / "layer1_continuous_16rf"
        / "20260719_m4_stage1_final_tier1"
        / "tier1"
        / "hbf_mode_comparison_full.json"
    )
    if not artifact.is_file():
        pytest.skip("untracked final Tier-1 audit artifact is unavailable")
    result = reevaluate_historical_tier1()

    assert result["all_hard_gates_pass"] is True
    assert result["corrected_sensing_gate"]["valid_only_count"] == 18
    assert result["corrected_sensing_gate"]["status_success_count"] == 18
    assert result["corrected_sensing_gate"]["finite_metric_count"] == 18
    assert result["queue_conservation_count"] == 18
    assert result["reward_reconciliation_count"] == 18
    assert result["queue_reward_authority"] == "actual_factorized_hbf"
    assert result["certificate_intervals"][0]["certificate_margins"][
        "maximum_required_zeta_m3"
    ] == "not_recorded"


def test_tier2_plan_is_frozen_before_execution_and_has_zero_exact_overlap(tmp_path):
    artifact = (
        Path(__file__).resolve().parents[1]
        / "runs"
        / "layer1_continuous_16rf"
        / "20260719_m4_stage1_final_tier1"
        / "tier1"
        / "case_selection_manifest.json"
    )
    if not artifact.is_file():
        pytest.skip("untracked Tier-1 case manifest is unavailable")
    result = prepare_tier2(tmp_path)
    manifest_path = tmp_path / "tier2_case_selection_manifest.json"
    plan = json.loads(
        (tmp_path / "tier2_declared_validation_plan.json").read_text(
            encoding="utf-8"
        )
    )

    assert result["manifest"]["declared_case_count"] == 36
    assert result["manifest"]["declared_interval_count"] == 72
    assert result["overlap"]["exact_overlap_count"] == 0
    assert result["overlap"]["unique_tier2_count"] == 36
    assert result["overlap"]["replacement_count"] == 3
    assert result["plan_created"] is True
    assert plan["no_retuning_declaration"] is True
    assert plan["calibration_authorized"] is False
    assert plan["training_authorized"] is False
    assert plan["manifest_sha256"] == hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()


def test_actual_interval_overlap_reports_exact_partial_unique_and_availability():
    def aligned(identity, placement, channel, schedule, physical=None):
        return {
            "identity": identity,
            "m4": {
                "placement_hash": placement,
                "channel_hash": channel,
                "schedule_hash": schedule,
                "physical_state_hash": physical,
                "combined_case_hash": None,
            },
        }

    tier1 = [aligned("tier1|0", "p1", "c1", "s1")]
    tier2 = [
        aligned("exact|0", "p1", "c1", "s1", "state-a"),
        aligned("partial|0", "p2", "c1", "s2", "state-b"),
        aligned("unique|0", "p3", "c3", "s3", "state-c"),
    ]

    report = build_actual_interval_overlap_report(tier2, tier1)

    assert report["exact_signature_fields"] == [
        "placement_hash",
        "channel_hash",
        "schedule_hash",
    ]
    assert report["exact_semantic_overlap_count"] == 1
    assert report["partial_semantic_overlap_count"] == 1
    assert report["unique_semantic_interval_count"] == 1
    assert report["field_overlap_counts"]["channel_hash"] == 2
    assert report["semantic_hash_availability"]["physical_state_hash"] == {
        "tier1_available_count": 0,
        "tier2_available_count": 3,
    }
    assert [row["tier1_overlap_status"] for row in report["intervals"]] == [
        "exact",
        "partial",
        "unique",
    ]


def test_json_preserves_null_and_csv_uses_empty_representation(tmp_path):
    rows = [
        {
            "identity": "compact_left|0|0|1|1",
            "factorized_hbf_gamma_fraction": None,
            "physical_power_budget_valid": None,
        }
    ]
    json_path = tmp_path / "audit.json"
    csv_path = tmp_path / "audit.csv"
    _write_json(json_path, rows)
    _write_csv(csv_path, rows)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload[0]["factorized_hbf_gamma_fraction"] is None
    assert payload[0]["physical_power_budget_valid"] is None
    with csv_path.open(newline="", encoding="utf-8") as handle:
        csv_row = next(csv.DictReader(handle))
    assert csv_row["factorized_hbf_gamma_fraction"] == ""
    assert csv_row["physical_power_budget_valid"] == ""
