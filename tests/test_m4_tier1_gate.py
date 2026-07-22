import pytest

from diagnostics.m4_tier1_gate import evaluate_sensing_retention_gate


def _gate(ratios, *, statuses=None):
    count = len(ratios)
    return evaluate_sensing_retention_gate(
        identities=[f"case-{index}" for index in range(count)],
        statuses=["ok"] * count if statuses is None else statuses,
        sensing_ratios=ratios,
        required_interval_count=18,
        required_coverage_count=17,
    )


def test_interpolated_p10_cannot_hide_zero_and_second_subthreshold_interval():
    verdict = _gate([0.0, 0.69] + [1.0] * 16)

    assert verdict["p10_linear"] >= 0.70
    assert verdict["retention_coverage_count_070"] == 16
    assert verdict["retention_coverage_070"] == pytest.approx(16.0 / 18.0)
    assert verdict["sensing_gate_pass"] is False


def test_seventeen_of_eighteen_coverage_passes():
    verdict = _gate([0.69] + [1.0] * 17)

    assert verdict["engineering_gate_pass"] is True
    assert verdict["retention_coverage_070"] == pytest.approx(17.0 / 18.0)
    assert verdict["sensing_gate_pass"] is True


def test_sixteen_of_eighteen_coverage_fails():
    verdict = _gate([0.69, 0.68] + [1.0] * 16)

    assert verdict["retention_coverage_count_070"] == 16
    assert verdict["sensing_gate_pass"] is False


def test_any_non_ok_interval_fails_engineering_gate():
    statuses = ["ok"] * 18
    statuses[7] = "failed"
    verdict = _gate([1.0] * 18, statuses=statuses)

    assert verdict["status_ok_count"] == 17
    assert verdict["status_success_count"] == 17
    assert verdict["finite_metric_count"] == 18
    assert verdict["valid_metric_count"] == 17
    assert verdict["valid_only_count"] == 17
    assert verdict["engineering_gate_pass"] is False
    assert verdict["hard_gate_pass"] is False


def test_failed_interval_with_finite_ratio_is_not_valid_only():
    statuses = ["ok"] * 18
    statuses[4] = "failed"
    ratios = [1.0] * 18
    ratios[4] = 0.4
    verdict = _gate(ratios, statuses=statuses)

    assert verdict["status_success_fraction"] == pytest.approx(17.0 / 18.0)
    assert verdict["finite_metric_fraction"] == pytest.approx(1.0)
    assert verdict["valid_metric_fraction"] == pytest.approx(17.0 / 18.0)
    assert verdict["valid_only_count"] == 17
    assert verdict["valid_only_minimum"] == pytest.approx(1.0)
    assert verdict["failure_aware_minimum"] == pytest.approx(0.0)
    assert verdict["failure_count"] == 1


def test_null_ratio_fails_engineering_and_sensing_gates():
    verdict = _gate([None] + [1.0] * 17)

    assert verdict["finite_ratio_count"] == 17
    assert verdict["engineering_gate_pass"] is False
    assert verdict["sensing_gate_pass"] is False
    assert verdict["failure_count"] == 1
    assert verdict["valid_only_count"] == 17


def test_linear_lower_and_nearest_quantiles_are_distinct_and_persisted():
    verdict = _gate([0.1, 0.2, 0.3] + [1.0] * 15)

    assert verdict["p10_linear"] == pytest.approx(0.27)
    assert verdict["p10_lower"] == pytest.approx(0.2)
    assert verdict["p10_nearest"] == pytest.approx(0.3)
    assert len(
        {verdict["p10_linear"], verdict["p10_lower"], verdict["p10_nearest"]}
    ) == 3


def test_below_threshold_identities_are_exact_and_ordered():
    identities = [f"identity-{index}" for index in range(18)]
    verdict = evaluate_sensing_retention_gate(
        identities=identities,
        statuses=["ok"] * 18,
        sensing_ratios=[1.0, 0.69, None, 0.70] + [1.0] * 14,
    )

    assert verdict["count_below_070"] == 2
    assert verdict["identities_below_070"] == ["identity-1", "identity-2"]
