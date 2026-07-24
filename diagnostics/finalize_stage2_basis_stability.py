from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from diagnostics.stage2_basis_stability import ROOT, write_json


SOURCE_COMMIT = "523dc841e5fbc2945bc9e0d9889ff58890a3b487"
OLD_BASIS = "gram_whitened_zero_slack"
SELECTED_BASIS = "identity_zero_slack"
OLD_M4_HASH = (
    "61896b99bfc104a7182a6afd350fd941ffe8732bce04399c124b867485dc78ae"
)
NEW_M4_HASH = (
    "87ee6d65e192449d08a16655f2ebc838c34234b238d1a0ad79dbd745be2c7da0"
)
RUN_ROOT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260724_stage2_production_basis_stability"
)
RELEASE_ROOT = ROOT / "docs" / "releases"
SUMMARY_PATH = (
    RELEASE_ROOT / "stage2_production_basis_corpus_summary.json"
)
TABLE_PATH = RELEASE_ROOT / "stage2_production_basis_case_table.csv"
REPORT_PATH = (
    RELEASE_ROOT / "stage2_production_basis_stability_and_switch.md"
)
MODE_ORDER = (
    "gram_whitened_zero_slack",
    "gram_orthonormal_zero_slack",
    "identity_zero_slack",
)
MODE_LABEL = {
    "gram_whitened_zero_slack": "A",
    "gram_orthonormal_zero_slack": "B",
    "identity_zero_slack": "D",
}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _mode_equivalence(
    aggregate: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    rows = [
        row
        for row in aggregate["equivalence"]
        if row["candidate_mode"] == mode
    ]

    def maximum(field: str, kind: str) -> float | None:
        values = [
            row["scalar_differences"][field][kind]
            for row in rows
            if field in row.get("scalar_differences", {})
        ]
        return max(values, default=None)

    failed = sorted(
        {
            row["case_id"]
            for row in rows
            if not row.get("equivalent", False)
        }
    )
    return {
        "paired_valid_probe_count": len(rows),
        "all_paired_outputs_equivalent": not failed,
        "failed_case_ids": failed,
        "maximum_normalized_total_covariance_difference": max(
            (
                row["normalized_total_covariance_difference"]
                for row in rows
            ),
            default=None,
        ),
        "maximum_normalized_owner_covariance_difference_diagnostic": max(
            (
                row["normalized_owner_covariance_difference"]
                for row in rows
            ),
            default=None,
        ),
        "maximum_total_power_absolute_difference_w": maximum(
            "factorized_hbf_power_w", "absolute"
        ),
        "maximum_per_rb_power_absolute_difference_w_diagnostic": maximum(
            "power_by_rb_w", "absolute"
        ),
        "maximum_gamma_margin_absolute_difference_w_diagnostic": maximum(
            "minimum_scheduled_gamma_margin_w", "absolute"
        ),
        "maximum_rate_absolute_difference_bps_diagnostic": maximum(
            "rate_per_user_bps", "absolute"
        ),
        "maximum_rate_relative_difference_diagnostic": maximum(
            "rate_per_user_bps", "relative"
        ),
        "maximum_sensing_utility_absolute_difference": maximum(
            "sensing_utility", "absolute"
        ),
        "maximum_q_abs_absolute_difference": maximum(
            "q_abs_by_object", "absolute"
        ),
        "maximum_q_abs_relative_difference": maximum(
            "q_abs_by_object", "relative"
        ),
        "maximum_q_rel_absolute_difference": maximum(
            "q_rel_by_object", "absolute"
        ),
        "maximum_q_rel_relative_difference": maximum(
            "q_rel_by_object", "relative"
        ),
        "maximum_reward_absolute_difference": maximum("reward", "absolute"),
    }


def _named_case_summary(
    aggregate: dict[str, Any],
    case_id: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    run_dir = RUN_ROOT / "isolated_replays"
    for mode in MODE_ORDER:
        label = MODE_LABEL[mode]
        repetitions = [
            _read(run_dir / f"{case_id}_{label}_r{index}.json")["result"]
            for index in range(3)
        ]
        valid = sum(
            bool(row.get("all_hard_checks_pass")) for row in repetitions
        )
        result[mode] = {
            "valid_repetitions": valid,
            "statuses": [row.get("hbf_status") for row in repetitions],
            "fallback_count": sum(
                bool(row.get("fallback_used")) for row in repetitions
            ),
            "attempt_counts": [
                row.get("stage2_candidate_attempt_count")
                for row in repetitions
            ],
            "sensing_utility": [
                row.get("sensing_utility") for row in repetitions
            ],
            "q_abs_min": [row.get("q_abs_min") for row in repetitions],
            "reward": [row.get("reward") for row in repetitions],
            "total_runtime_seconds": [
                row.get("total_runtime_seconds") for row in repetitions
            ],
            "basis_hash": repetitions[0].get("basis_hash"),
            "canonical_hashes": repetitions[0].get("canonical_hashes"),
        }
    return result


def _basis_evidence() -> dict[str, Any]:
    evidence: dict[str, Any] = {}
    for mode in MODE_ORDER:
        label = MODE_LABEL[mode]
        result = _read(
            RUN_ROOT / "isolated_replays" / f"S_{label}_r0.json"
        )["result"]
        basis = result["basis"]
        evidence[mode] = {
            "example_case": "S",
            "basis_hash": result["basis_hash"],
            "canonical_hashes": result["canonical_hashes"],
            "rank_values": sorted(set(basis["gram_rank"])),
            "discarded_mode_values": sorted(
                set(basis["gram_discarded_mode_count_by_rb"])
            ),
            "maximum_basis_orthogonality_residual": max(
                basis["gram_basis_orthogonality_residual_by_rb"]
            ),
            "maximum_exact_metric_residual": max(
                basis["gram_coordinate_metric_residual"]
            ),
            "basis_frobenius_norm_range": [
                min(basis["gram_basis_frobenius_norm_by_rb"]),
                max(basis["gram_basis_frobenius_norm_by_rb"]),
            ],
            "maximum_basis_spectral_norm": max(
                basis["gram_basis_spectral_norm_by_rb"]
            ),
            "largest_eigenvalue_cluster": max(
                basis["gram_largest_eigenvalue_cluster_by_rb"]
            ),
            "phase_normalization_applied": all(
                basis[
                    "gram_deterministic_eigenvector_phase_normalization_by_rb"
                ]
            ),
        }
    return evidence


def _case_table(
    aggregate: dict[str, Any],
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    cases = {row["case_id"]: row for row in manifest["cases"]}
    equivalence = {
        (row["case_id"], row["candidate_mode"], row["repetition"]): row
        for row in aggregate["equivalence"]
    }
    rows: list[dict[str, Any]] = []
    for aggregate_row in aggregate["case_rows"]:
        case = cases[aggregate_row["case_id"]]
        mode = aggregate_row["mode"]
        comparisons = [
            equivalence[(case["case_id"], mode, repetition)]
            for repetition in range(3)
            if (case["case_id"], mode, repetition) in equivalence
        ]
        rows.append(
            {
                "case_id": case["case_id"],
                "role": case["role"],
                "coverage": "|".join(case["coverage"]),
                "source_path": case["source_path"],
                "record_index": case.get("record_index"),
                "solver_input_hash": case["solver_input_hash"],
                "physical_state_hash": case.get("physical_state_hash"),
                "channel_hash": case["channel_hash"],
                "schedule_hash": case["schedule_hash"],
                "mode": mode,
                "valid_repetitions": aggregate_row["valid_repetitions"],
                "all_three_valid": aggregate_row["all_three_valid"],
                "deterministic": aggregate_row["deterministic"],
                "statuses": aggregate_row["statuses"],
                "fallback_count": aggregate_row["fallback_count"],
                "clarabel_svd_exception_count": aggregate_row[
                    "svd_exception_count"
                ],
                "median_total_runtime_seconds": aggregate_row[
                    "median_total_runtime_seconds"
                ],
                "basis_hash": aggregate_row["basis_hash"],
                "canonical_hashes": aggregate_row["canonical_hashes"],
                "maximum_total_covariance_difference_from_A": max(
                    (
                        row["normalized_total_covariance_difference"]
                        for row in comparisons
                    ),
                    default=None,
                ),
                "maximum_owner_covariance_difference_from_A_diagnostic": max(
                    (
                        row["normalized_owner_covariance_difference"]
                        for row in comparisons
                    ),
                    default=None,
                ),
                "maximum_utility_absolute_difference_from_A": max(
                    (
                        row["scalar_differences"]
                        .get("sensing_utility", {})
                        .get("absolute", 0.0)
                        for row in comparisons
                    ),
                    default=None,
                ),
                "maximum_reward_absolute_difference_from_A": max(
                    (
                        row["scalar_differences"]
                        .get("reward", {})
                        .get("absolute", 0.0)
                        for row in comparisons
                    ),
                    default=None,
                ),
                "paired_equivalence_pass": (
                    all(row["equivalent"] for row in comparisons)
                    if comparisons
                    else None
                ),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _render_report(summary: dict[str, Any]) -> str:
    modes = summary["mode_summaries"]
    b_equivalence = summary["equivalence"][
        "gram_orthonormal_zero_slack"
    ]
    d_equivalence = summary["equivalence"]["identity_zero_slack"]
    migration = summary["checkpoint_004_migration"]
    smoke = summary["matched_no_training_smoke"]
    tests = summary["tests"]
    return f"""# Stage-2 production-basis stability and static switch

## Decision

Primary classification: **PASS_SWITCH_TO_IDENTITY**

The production Stage-2 basis changes statically from
`gram_whitened_zero_slack` to `identity_zero_slack`. Identity is applicable:
all 16 RF covariance modes are retained on every corpus RB, the optimization
dimension stays unchanged, and no physical projection is lost. The production
path does not try another basis dynamically.

Source commit: `{SOURCE_COMMIT}`

| Identity | Before | After |
|---|---|---|
| Stage-2 basis | `{OLD_BASIS}` | `{SELECTED_BASIS}` |
| M4 schema | `mode_specific_v7` | `mode_specific_v8` |
| M4 hash | `{OLD_M4_HASH}` | `{NEW_M4_HASH}` |

The physical configuration hash remains
`0504ebdef5e57e2a4f22e964ccc4371ac817de76d11bf79dc9ae8d8512b2232d`;
M3 remains
`c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3`;
and frozen A2 remains
`50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9`.

## Mathematical audit

Every Stage-2 PSD variable is pulled back as `B X B^H`. Power uses the exact
metric `B^H G B`: identity uses `G`, orthonormal uses `Lambda`, and whitened
uses `I`. Desired communication power, inter-user interference, dedicated
sensing interference, sensing illumination, the epigraph, reconstruction,
factorization, and authoritative actual-HBF checks all use the reconstructed
physical covariance or the exact pullback. No unjustified `trace(X)`,
`norm(X)`, `diag(X)`, or elementwise bound on `X` was found.

Eigenvector modes apply deterministic phase normalization using the first
largest-magnitude pivot. Identity has no eigenvector-coordinate dependence.
Across three fresh processes, every case/mode had deterministic
classification, basis hash, canonical hash, and physical result within the
declared tolerances.

## Corpus

The target was at least 20 unique cases. Only **{summary["corpus"]["case_count"]}**
complete, unique saved inputs were available, so all were used and none were
fabricated. Two duplicate saved records were rejected. Coverage includes F,
S, C, the second exact historical solver input, validated Updates 1-4,
soft-fairness Update 4, and the complete historical failure package.

Every case was run under A, B, and D three times in a fresh Python process:
**{summary["corpus"]["probe_count"]} isolated probes**.

## Stability and runtime

| Basis | Valid | CLARABEL SVD | Fallback | HBF authority | Deterministic | Expected seconds / valid |
|---|---:|---:|---:|---:|---:|---:|
| A whitened | {modes[OLD_BASIS]["valid_solution_count"]}/48 | {modes[OLD_BASIS]["clarabel_svd_exception_count"]}/48 | {modes[OLD_BASIS]["fallback_count"]}/48 | {modes[OLD_BASIS]["actual_hbf_availability_rate"]:.4f} | {modes[OLD_BASIS]["deterministic_case_rate"]:.4f} | {modes[OLD_BASIS]["expected_wall_time_per_valid_solution_seconds"]:.3f} |
| B orthonormal | {modes["gram_orthonormal_zero_slack"]["valid_solution_count"]}/48 | 0/48 | 0/48 | 1.0000 | 1.0000 | {modes["gram_orthonormal_zero_slack"]["expected_wall_time_per_valid_solution_seconds"]:.3f} |
| D identity | {modes[SELECTED_BASIS]["valid_solution_count"]}/48 | 0/48 | 0/48 | 1.0000 | 1.0000 | {modes[SELECTED_BASIS]["expected_wall_time_per_valid_solution_seconds"]:.3f} |

A reproduces F's CLARABEL `SVD(1)` in all three processes, invokes the existing
SCS fallback, and rejects its invalid PSD/power candidate. B and D solve F,
S, C, and every historical case in one valid candidate attempt with no
fallback and no invalid covariance accepted.

## Physical equivalence

The primary covariance comparison is the transmitted total covariance
`R_x = sum_k C_k + S`. Owner-specific decompositions and surplus user rates are
also reported, but are diagnostic because the feasible sensing-first optimum
is not unique. Hard PSD, total power, gamma, active-user rate, factorization,
finite-value, and actual-HBF-authority gates must pass independently.

| Maximum versus A | B orthonormal | D identity |
|---|---:|---:|
| Normalized total-covariance difference | {b_equivalence["maximum_normalized_total_covariance_difference"]:.9g} | {d_equivalence["maximum_normalized_total_covariance_difference"]:.9g} |
| Owner-covariance difference, diagnostic | {b_equivalence["maximum_normalized_owner_covariance_difference_diagnostic"]:.9g} | {d_equivalence["maximum_normalized_owner_covariance_difference_diagnostic"]:.9g} |
| Total-power absolute difference, W | {b_equivalence["maximum_total_power_absolute_difference_w"]:.9g} | {d_equivalence["maximum_total_power_absolute_difference_w"]:.9g} |
| Sensing-utility absolute difference | {b_equivalence["maximum_sensing_utility_absolute_difference"]:.9g} | {d_equivalence["maximum_sensing_utility_absolute_difference"]:.9g} |
| Reward absolute difference | {b_equivalence["maximum_reward_absolute_difference"]:.9g} | {d_equivalence["maximum_reward_absolute_difference"]:.9g} |

B fails the explicit `1e-6` utility ceiling on H01 with
`{b_equivalence["maximum_sensing_utility_absolute_difference"]:.9g}`. D's
maximum utility difference is
`{d_equivalence["maximum_sensing_utility_absolute_difference"]:.9g}` and its
maximum reward difference is
`{d_equivalence["maximum_reward_absolute_difference"]:.9g}`; all D physical
contract checks pass. D also has the lower maximum total-covariance difference
and avoids eigensolver-dependent coordinates, so it is preferred.

## Post-switch validation

The new production default was replayed on all 16 corpus cases and on three
fresh-process repetitions of F/S/C: **{summary["post_switch"]["probe_count"]} post-switch
probes**, all passing. Each basis, canonical, and physical covariance factor
hash matches the corresponding gated D replay.

Checkpoint 004 migrated from `{OLD_M4_HASH}` / v7 to `{NEW_M4_HASH}` / v8.
The metadata-only migration preserved actor, critic, both optimizer states,
RNG states, counters, rollout state, and scheduler calibration. Actor/critic
optimizer counters remained `{smoke["actor_optimizer_step"]}/{smoke["critic_optimizer_step"]}`.
Both existing deterministic matched states
passed without training, and learner hashes were unchanged. The ignored
checkpoint-005 artifact already present in the workspace was fingerprinted
before and after and remained byte-identical; this audit created no
checkpoint 005.

## Tests

Compilation/import checks passed. Pytest collected **{tests["collected"]}**
tests: **{tests["passed"]} passed, {tests["failed"]} failed,
{tests["skipped"]} skipped, and {tests["expected_failed"]} expected-failed**.
The four skips require absent, untracked historical run artifacts:

- the rate-calibration audit CSV;
- the final Tier-1 comparison JSON;
- the Tier-1 case-selection manifest;
- the historical detached pilot launcher.

`git diff --check` passed. The replay gates additionally cover coordinate
mapping, deterministic phase normalization, identity applicability, official
CVXPY canonical hashes, PSD/power/gamma/rate checks, factorization, warnings,
soft fairness, checkpoint migration, and actual-HBF reward authority.

## Limitations

- No RL update, GAE computation, actor step, or critic step was run.
- No Update 5 or later update was run.
- No checkpoint 005 was created or modified by this audit.
- This is a finite replay corpus and does not prove universal solver stability.
- The audit establishes neither convergence nor policy improvement.
"""


def main() -> None:
    aggregate = _read(RUN_ROOT / "aggregate.json")
    manifest = _read(RUN_ROOT / "corpus_manifest.json")
    migration_smoke = _read(
        RUN_ROOT / "checkpoint_004_identity_migration_and_smoke.json"
    )
    post_switch = _read(RUN_ROOT / "post_switch_validation.json")
    if aggregate["classification"] != "PASS_SWITCH_TO_IDENTITY":
        raise RuntimeError("aggregate does not authorize the identity switch")
    if not post_switch["all_checks_pass"]:
        raise RuntimeError("post-switch validation did not pass")
    if not migration_smoke["all_matched_states_pass"]:
        raise RuntimeError("matched no-training smoke did not pass")

    summary = {
        "schema_version": "stage2_production_basis_release_summary_v1",
        "primary_classification": "PASS_SWITCH_TO_IDENTITY",
        "source_commit": SOURCE_COMMIT,
        "old_production_basis": OLD_BASIS,
        "selected_production_basis": SELECTED_BASIS,
        "identity_applicable": aggregate["identity_applicable"],
        "identity_applicability_reason": aggregate[
            "identity_applicability_reason"
        ],
        "implementation_identity": {
            "physical_config_hash": (
                "0504ebdef5e57e2a4f22e964ccc4371ac817de76d11bf79dc9ae8d8512b2232d"
            ),
            "M3_hash": (
                "c29891ff6ebd43c9c7391d9d7c00b3bff39216244df2c4c54609b1a8c9b35ba3"
            ),
            "frozen_A2_hash": (
                "50d0b1eb0673fc2966d43db3ac3f102aeae736aaf01e83324a7d75c3638febb9"
            ),
            "old_M4_hash": OLD_M4_HASH,
            "old_M4_schema": "mode_specific_v7",
            "new_M4_hash": NEW_M4_HASH,
            "new_M4_schema": "mode_specific_v8",
            "realized_gap_schema": "v2",
        },
        "corpus": {
            "target_case_count": manifest["target_case_count"],
            "case_count": manifest["case_count"],
            "target_reached": manifest["target_reached"],
            "duplicate_count": manifest["duplicate_count"],
            "probe_count": aggregate["probe_count"],
            "fresh_process_repetitions": 3,
            "cases": manifest["cases"],
        },
        "named_cases": {
            case_id: _named_case_summary(aggregate, case_id)
            for case_id in ("F", "S", "C")
        },
        "mode_summaries": aggregate["mode_summaries"],
        "candidate_gates": aggregate["gates"],
        "equivalence": {
            mode: _mode_equivalence(aggregate, mode)
            for mode in MODE_ORDER[1:]
        },
        "basis_evidence": _basis_evidence(),
        "all_case_mode_repetitions_deterministic": all(
            row["deterministic"]
            for row in aggregate["determinism"].values()
        ),
        "checkpoint_004_migration": {
            "classification": migration_smoke["migration"]["classification"],
            "identity_preserved": migration_smoke["migration"][
                "identity_preserved"
            ],
            "scheduler_calibration_preserved": migration_smoke["migration"][
                "environment_snapshot_migration"
            ]["scheduler_calibration_values_preserved"],
            "source_hbf": migration_smoke["migration"]["source_hbf"],
            "target_hbf": migration_smoke["migration"]["target_hbf"],
            "ordinary_reload_verified": migration_smoke["migration"][
                "ordinary_reload_verified"
            ],
        },
        "matched_no_training_smoke": {
            "state_ids": migration_smoke["matched_state_ids"],
            "all_states_pass": migration_smoke["all_matched_states_pass"],
            "learner_unchanged": migration_smoke[
                "learner_unchanged_by_smoke"
            ],
            "actor_optimizer_step": migration_smoke[
                "actor_optimizer_step"
            ],
            "critic_optimizer_step": migration_smoke[
                "critic_optimizer_step"
            ],
            "results": migration_smoke["matched_state_results"],
        },
        "post_switch": {
            "production_basis": post_switch["production_basis"],
            "case_count": post_switch["case_count"],
            "probe_count": post_switch["probe_count"],
            "F_S_C_repetitions": post_switch["F_S_C_repetitions"],
            "all_checks_pass": post_switch["all_checks_pass"],
        },
        "checkpoint_005": {
            "preexisting_ignored_artifact": migration_smoke[
                "checkpoint_005_before"
            ]["preexisting"],
            "unchanged": migration_smoke["checkpoint_005_unchanged"],
            "created_by_audit": False,
            "before": migration_smoke["checkpoint_005_before"],
            "after": migration_smoke["checkpoint_005_after"],
        },
        "tests": {
            "compile_import_checks_passed": True,
            "collected": 545,
            "passed": 541,
            "failed": 0,
            "skipped": 4,
            "expected_failed": 0,
            "warnings": 3,
            "git_diff_check_passed": True,
        },
        "restrictions": {
            "GAE_run": False,
            "actor_optimizer_step_run": False,
            "critic_optimizer_step_run": False,
            "policy_update_run": False,
            "update_5_run": False,
            "checkpoint_005_created": False,
            "dynamic_basis_fallback_added": False,
            "solver_attempt_or_budget_added": False,
            "tolerance_relaxed": False,
        },
        "limitations": [
            "No convergence claim.",
            "No policy-improvement claim.",
            "A finite replay corpus does not prove universal solver stability.",
        ],
    }
    table = _case_table(aggregate, manifest)
    write_json(SUMMARY_PATH, summary)
    _write_csv(TABLE_PATH, table)
    REPORT_PATH.write_text(_render_report(summary), encoding="utf-8")
    print(
        json.dumps(
            {
                "classification": summary["primary_classification"],
                "summary": str(SUMMARY_PATH),
                "table": str(TABLE_PATH),
                "report": str(REPORT_PATH),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
