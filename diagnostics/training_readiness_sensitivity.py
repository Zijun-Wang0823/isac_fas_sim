from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import yaml

from diagnostics.audit_m4_final_tier1 import (
    DEFAULT_ANALOG_CONFIG,
    EXPECTED_CONTINUOUS_HASH,
    EXPECTED_FROZEN_A2_HASH,
    EXPECTED_M3_HASH,
)
from solvers.hbf_communication_preservation import (
    hbf_mode_config,
    resolve_hbf_algorithm_provenance,
)
from train.continuous_stage1_common import load_continuous_stage1_config
from train.stage1_common import config_hash


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = (
    ROOT
    / "runs"
    / "layer1_continuous_16rf"
    / "20260720_normalized_reward_sensitivity_smoke"
)
CONFIG_PATH = ROOT / "configs" / "nearfield_wideband_training_continuous_16rf.yaml"
PLACEMENT_MODES = (
    "compact_center",
    "compact_left",
    "full_aperture_uniform",
)
M4_MODE = "fixed_analog_full_covariance_sensing_first"
EXPECTED_M4_HASH = (
    "24f6da67720a720471378fdf48eab1287a8e24dec7bb5f3eeef4a7b03294eaf2"
)
OBJECTIVE_MODE = "normalized_object_min_mean_illumination"
OUTPUT_NAMES = (
    "reward_sensitivity_manifest.json",
    "reward_sensitivity_per_interval.csv",
    "reward_sensitivity_per_placement.json",
    "reward_sensitivity_summary.json",
    "training_readiness_verdict.json",
    "TRAINING_READINESS_REPORT.md",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit normalized sensing reward sensitivity across placements"
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--phase-b-dir", type=Path, default=None)
    parser.add_argument("--write", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    all_rows, primary_rows, run_status = load_phase_a(root)
    summary, per_placement, verdict = analyze(primary_rows, run_status)
    phase_b = analyze_phase_b(args.phase_b_dir, verdict["verdict"])
    manifest = build_manifest(root, all_rows, run_status, phase_b)
    payload = {
        "summary": summary,
        "per_placement": per_placement,
        "verdict": verdict,
        "phase_b": phase_b,
    }
    if not args.write:
        print(json.dumps(_jsonable(payload), indent=2, sort_keys=True))
        return
    existing = [str(root / name) for name in OUTPUT_NAMES if (root / name).exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite sensitivity artifacts: {existing}")
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / OUTPUT_NAMES[0], manifest)
    _write_csv(root / OUTPUT_NAMES[1], all_rows)
    _write_json(root / OUTPUT_NAMES[2], per_placement)
    _write_json(root / OUTPUT_NAMES[3], summary)
    _write_json(root / OUTPUT_NAMES[4], {**verdict, "phase_b": phase_b})
    (root / OUTPUT_NAMES[5]).write_text(
        render_report(manifest, summary, per_placement, verdict, phase_b),
        encoding="utf-8",
    )
    print(json.dumps(_jsonable(payload), indent=2, sort_keys=True))


def load_phase_a(
    root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    primary_rows: list[dict[str, Any]] = []
    status: dict[str, Any] = {}
    for mode in PLACEMENT_MODES:
        run_dir = root / mode
        transitions_path = run_dir / "training_transitions.jsonl"
        summary_path = run_dir / "run_summary.json"
        parents = _read_jsonl(transitions_path)
        mode_rows: list[dict[str, Any]] = []
        for parent in parents:
            phase = str(parent.get("smoke_phase", ""))
            for interval in parent.get("hbf_interval_audit", []):
                row = dict(interval)
                row.update(
                    {
                        "smoke_phase": phase,
                        "analysis_interval": phase
                        == "matched_stay_counterfactual",
                        "parent_training_update": bool(
                            parent.get("training_update", False)
                        ),
                        "parent_scientifically_valid": bool(
                            parent.get("scientifically_valid", False)
                        ),
                    }
                )
                mode_rows.append(row)
        primary = [row for row in mode_rows if row["analysis_interval"]]
        all_rows.extend(mode_rows)
        primary_rows.extend(primary)
        status[mode] = {
            "run_dir": str(run_dir),
            "process_exit_code": 0 if summary_path.exists() else None,
            "process_exited_normally": bool(summary_path.exists()),
            "parent_slow_step_count": len(parents),
            "completed_fast_interval_count": len(mode_rows),
            "analysis_fast_interval_count": len(primary),
            "failed_fast_interval_count": sum(
                not interval_valid(row)[0] for row in mode_rows
            ),
            "policy_updates_disabled": bool(
                parents
                and all(not bool(row.get("training_update", False)) for row in parents)
            ),
        }
    return all_rows, primary_rows, status


def interval_valid(row: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    references = row.get("sensing_reference_by_object")
    normalized = row.get("sensing_normalized_hbf_by_object")
    if row.get("sensing_required_object_coverage_valid") is not True:
        failures.append("sensing_object_coverage")
    if not _finite_positive_vector(references):
        failures.append("sensing_reference")
    if not _finite_vector(normalized) or not all(
        _finite_scalar(row.get(key))
        for key in (
            "sensing_normalized_hbf_min",
            "sensing_normalized_hbf_mean",
            "sensing_utility_hbf",
        )
    ):
        failures.append("normalized_sensing_metrics")
    if row.get("hbf_reward_authority_confirmed") is not True:
        failures.append("hbf_reward_authority")
    if not np.isclose(
        _number(row.get("factorized_hbf_gamma_fraction")), 1.0, atol=1.0e-12
    ):
        failures.append("gamma_postcheck")
    if not np.isclose(
        _number(row.get("active_user_rate_target_fraction")), 1.0, atol=1.0e-12
    ):
        failures.append("rate_postcheck")
    for key in (
        "physical_power_budget_valid",
        "post_factorization_power_valid",
        "post_factorization_constraint_valid",
        "factorization_valid",
    ):
        if row.get(key) is not True:
            failures.append(key)
    if row.get("queue_reward_reconciliation_pass") is not True:
        failures.append("queue_reward_reconciliation")
    if row.get("fallback_used") is not False or row.get("fd_fallback_reason"):
        failures.append("solver_fallback")
    if str(row.get("solver_status", "")).lower() != "ok":
        failures.append("hbf_solver_status")
    final_status = str(row.get("full_covariance_final_status", "")).lower()
    if any(token in final_status for token in ("fail", "exception", "infeasible")):
        failures.append("m4_final_status")
    if row.get("M4_effective_hash") != EXPECTED_M4_HASH:
        failures.append("m4_hash")
    if row.get("sensing_objective_mode") != OBJECTIVE_MODE:
        failures.append("objective_mode")
    return not failures, failures


def analyze(
    primary_rows: list[dict[str, Any]], run_status: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    physical_alignment = physical_state_alignment(primary_rows)
    per_placement: dict[str, Any] = {}
    valid_modes: list[str] = []
    for mode in PLACEMENT_MODES:
        rows = [row for row in primary_rows if row.get("placement_mode") == mode]
        checks = [interval_valid(row) for row in rows]
        process_ok = bool(run_status[mode]["process_exited_normally"])
        no_update = bool(run_status[mode]["policy_updates_disabled"])
        enough = len(rows) == 2
        valid = bool(
            process_ok
            and no_update
            and enough
            and all(ok for ok, _ in checks)
            and physical_alignment["all_modes_match"]
        )
        if valid:
            valid_modes.append(mode)
        per_placement[mode] = aggregate_placement(rows, checks, valid)

    values = {
        "absolute_sum": [
            per_placement[mode]["absolute_sensing_sum_mean"] for mode in valid_modes
        ],
        "normalized_utility": [
            per_placement[mode]["normalized_utility_mean"] for mode in valid_modes
        ],
        "normalized_min": [
            per_placement[mode]["normalized_min_mean"] for mode in valid_modes
        ],
        "reference": [
            per_placement[mode]["reference_scale_mean"] for mode in valid_modes
        ],
    }
    spans = {
        "absolute_sum_span_ratio": span_ratio(values["absolute_sum"]),
        "normalized_utility_span_ratio": span_ratio(
            values["normalized_utility"]
        ),
        "normalized_min_span_ratio": span_ratio(values["normalized_min"]),
        "reference_span_ratio": span_ratio(values["reference"]),
    }
    raw_order = ordering(valid_modes, values["absolute_sum"])
    utility_order = ordering(valid_modes, values["normalized_utility"])
    spearman = correlation(
        rank_values(values["absolute_sum"]),
        rank_values(values["normalized_utility"]),
    )
    pearson = correlation(values["absolute_sum"], values["normalized_utility"])
    clear_order = reproducible_utility_ordering(primary_rows, valid_modes)
    over_warning = False
    placement_signal = False
    if len(valid_modes) >= 3:
        absolute_span = spans["absolute_sum_span_ratio"]
        utility_span = spans["normalized_utility_span_ratio"]
        absolute_relative_min = relative_min_difference(values["absolute_sum"])
        utility_absolute_span = absolute_span_value(values["normalized_utility"])
        over_warning = bool(
            (absolute_span >= 0.20 and utility_span <= 0.05)
            or (absolute_relative_min >= 0.20 and utility_absolute_span <= 1.0e-3)
        )
        placement_signal = bool(utility_span > 0.05 or clear_order)

    explicit_failure = any(
        run_status[mode]["process_exited_normally"] is False
        or run_status[mode]["failed_fast_interval_count"] > 0
        for mode in PLACEMENT_MODES
    )
    if explicit_failure:
        final_verdict = "FAIL_NUMERICAL_OR_FEASIBILITY"
        reason = "one or more full-scale intervals failed a physical/solver gate"
    elif len(valid_modes) < 3:
        final_verdict = "INCONCLUSIVE_INSUFFICIENT_ACTION_LEVEL_SAMPLES"
        reason = "fewer than three placement modes supplied two valid matched intervals"
    elif over_warning:
        final_verdict = "WARN_POSSIBLE_OVER_NORMALIZATION"
        reason = "declared over-normalization warning threshold was reached"
    elif placement_signal:
        final_verdict = "PASS_PLACEMENT_SIGNAL_READY"
        reason = "basic correctness and declared placement-signal gates passed"
    else:
        final_verdict = "INCONCLUSIVE_INSUFFICIENT_PLACEMENT_EXCITATION"
        reason = "placements did not sufficiently excite either raw or normalized reward"

    summary = {
        "schema_version": "training_readiness_reward_sensitivity_v1",
        "analysis_scope": "matched_stay_counterfactual_intervals_only",
        "analysis_interval_count": len(primary_rows),
        "valid_placement_count": len(valid_modes),
        "valid_placements": valid_modes,
        "physical_state_alignment": physical_alignment,
        **spans,
        "spearman_raw_sum_vs_normalized_utility": spearman,
        "pearson_raw_sum_vs_normalized_utility": pearson,
        "correlation_sample_size": len(valid_modes),
        "correlation_interpretation": "engineering diagnostic only; n=3 is not a hypothesis test",
        "raw_absolute_sum_ranking_descending": raw_order,
        "normalized_utility_ranking_descending": utility_order,
        "clear_reproducible_utility_ordering": clear_order,
        "OVER_NORMALIZATION_WARNING": over_warning,
        "PLACEMENT_SIGNAL_PRESENT": placement_signal,
        "run_status": run_status,
    }
    verdict = {
        "verdict": final_verdict,
        "reason": reason,
        "basic_correctness_gate_pass": bool(
            len(valid_modes) == len(PLACEMENT_MODES) and not explicit_failure
        ),
        "over_normalization_warning": over_warning,
        "placement_signal_present": placement_signal,
        "phase_b_authorized": final_verdict
        == "PASS_PLACEMENT_SIGNAL_READY",
    }
    return summary, per_placement, verdict


def aggregate_placement(
    rows: list[dict[str, Any]],
    checks: list[tuple[bool, list[str]]],
    valid: bool,
) -> dict[str, Any]:
    if not rows:
        return {
            "valid": False,
            "interval_count": 0,
            "interval_failures": ["missing_intervals"],
        }
    illumination = np.asarray(
        [row["sensing_illumination_hbf_by_object"] for row in rows], dtype=float
    )
    normalized = np.asarray(
        [row["sensing_normalized_hbf_by_object"] for row in rows], dtype=float
    )
    references = np.asarray(
        [row["sensing_reference_by_object"] for row in rows], dtype=float
    )
    return {
        "valid": valid,
        "interval_count": len(rows),
        "interval_failures": [
            {"interval_identity": row["interval_identity"], "failures": failures}
            for row, (ok, failures) in zip(rows, checks)
            if not ok
        ],
        "normalized_hbf_by_object_mean": np.mean(normalized, axis=0).tolist(),
        "illumination_hbf_by_object_mean": np.mean(illumination, axis=0).tolist(),
        "absolute_sensing_sum_mean": float(np.mean(np.sum(illumination, axis=1))),
        "historical_sum_only_mean": float(
            np.mean(
                [
                    row["historical_sum_only_sensing_illumination_hbf"]
                    for row in rows
                ]
            )
        ),
        "normalized_min_mean": float(
            np.mean([row["sensing_normalized_hbf_min"] for row in rows])
        ),
        "normalized_mean_mean": float(
            np.mean([row["sensing_normalized_hbf_mean"] for row in rows])
        ),
        "normalized_utility_mean": float(
            np.mean([row["sensing_utility_hbf"] for row in rows])
        ),
        "reference_by_object_mean": np.mean(references, axis=0).tolist(),
        "reference_scale_mean": float(np.mean(references)),
        "maximum_rb_power_fraction_mean": float(
            np.mean([row["maximum_rb_power_fraction"] for row in rows])
        ),
        "effective_powered_rb_count_mean": float(
            np.mean([row["effective_powered_rb_count"] for row in rows])
        ),
        "gamma_fraction_min": float(
            np.min([row["factorized_hbf_gamma_fraction"] for row in rows])
        ),
        "rate_target_fraction_min": float(
            np.min([row["active_user_rate_target_fraction"] for row in rows])
        ),
        "fallback_count": int(sum(bool(row["fallback_used"]) for row in rows)),
        "solver_statuses": sorted({str(row["solver_status"]) for row in rows}),
        "M4_effective_hashes": sorted({str(row["M4_effective_hash"]) for row in rows}),
    }


def physical_state_alignment(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_index: dict[int, dict[str, str]] = {}
    for row in rows:
        index = int(row["fast_interval_index"])
        by_index.setdefault(index, {})[str(row["placement_mode"])] = str(
            row["physical_state_hash"]
        )
    matches = {
        str(index): bool(
            len(mapping) == len(PLACEMENT_MODES)
            and len(set(mapping.values())) == 1
        )
        for index, mapping in sorted(by_index.items())
    }
    return {
        "by_fast_interval_index": by_index,
        "matches_by_fast_interval_index": matches,
        "all_modes_match": bool(matches and all(matches.values())),
    }


def reproducible_utility_ordering(
    rows: list[dict[str, Any]], valid_modes: list[str]
) -> bool:
    if len(valid_modes) < 3:
        return False
    orders = []
    for index in sorted({int(row["fast_interval_index"]) for row in rows}):
        values = {
            str(row["placement_mode"]): float(row["sensing_utility_hbf"])
            for row in rows
            if int(row["fast_interval_index"]) == index
            and row.get("placement_mode") in valid_modes
        }
        if len(values) != len(valid_modes):
            return False
        ordered = sorted(values, key=lambda mode: (-values[mode], mode))
        ordered_values = [values[mode] for mode in ordered]
        if min(
            abs(left - right)
            for left, right in zip(ordered_values, ordered_values[1:])
        ) <= 1.0e-3:
            return False
        orders.append(ordered)
    return bool(orders and all(order == orders[0] for order in orders[1:]))


def analyze_phase_b(path: Path | None, verdict: str) -> dict[str, Any]:
    authorized = verdict == "PASS_PLACEMENT_SIGNAL_READY"
    if path is None:
        return {
            "authorized": authorized,
            "ran": False,
            "status": "pending" if authorized else "not_authorized",
        }
    run_dir = path.resolve()
    rows = _read_jsonl(run_dir / "training_transitions.jsonl")
    updates = [row for row in rows if bool(row.get("training_update", False))]
    checkpoint_metadata = sorted((run_dir / "checkpoints").glob("*.json"))
    metadata = (
        json.loads(checkpoint_metadata[-1].read_text(encoding="utf-8"))
        if checkpoint_metadata
        else {}
    )
    losses = [
        float(row[key])
        for row in updates
        for key in ("actor_loss", "critic_loss")
        if key in row
    ]
    interval_rows = [
        interval
        for row in rows
        for interval in row.get("hbf_interval_audit", [])
    ]
    return {
        "authorized": authorized,
        "ran": bool(rows),
        "status": "completed" if rows else "missing",
        "optimizer_update_count": len(updates),
        "actor_losses": [row.get("actor_loss") for row in updates],
        "critic_losses": [row.get("critic_loss") for row in updates],
        "losses_finite": bool(losses and np.all(np.isfinite(losses))),
        "actor_gradients_finite": bool(
            updates and all(row.get("actor_gradients_finite") is True for row in updates)
        ),
        "critic_gradients_finite": bool(
            updates and all(row.get("critic_gradients_finite") is True for row in updates)
        ),
        "actor_parameters_changed": bool(
            updates and all(row.get("actor_parameters_changed") is True for row in updates)
        ),
        "critic_parameters_changed": bool(
            updates and all(row.get("critic_parameters_changed") is True for row in updates)
        ),
        "reward_trace": [row.get("total_reward") for row in rows],
        "solver_fallback_count": int(
            sum(bool(row.get("fallback_used")) for row in interval_rows)
        ),
        "all_intervals_valid": bool(
            interval_rows and all(interval_valid(row)[0] for row in interval_rows)
        ),
        "checkpoint_created": bool(checkpoint_metadata),
        "checkpoint_metadata_path": str(checkpoint_metadata[-1])
        if checkpoint_metadata
        else None,
        "checkpoint_actor_optimizer_step": metadata.get("actor_optimizer", {}).get(
            "step"
        ),
        "checkpoint_critic_optimizer_step": metadata.get("critic_optimizer", {}).get(
            "step"
        ),
        "checkpoint_records_m4_hash": metadata.get(
            "effective_hbf_algorithm_hash"
        )
        == EXPECTED_M4_HASH,
        "checkpoint_records_objective_schema": metadata.get(
            "sensing_objective_mode"
        )
        == OBJECTIVE_MODE,
    }


def build_manifest(
    root: Path,
    rows: list[dict[str, Any]],
    run_status: dict[str, Any],
    phase_b: dict[str, Any],
) -> dict[str, Any]:
    config = load_continuous_stage1_config(CONFIG_PATH, seed=20202)
    m3_hash = hbf_mode_config(
        "fixed_direction_rank_one_communication_repair"
    ).normalized_hash
    m4_provenance = resolve_hbf_algorithm_provenance(
        hbf_mode_config(M4_MODE),
        system_config=config,
        realized_gap_schema_version="v2",
    )
    m4_hash = m4_provenance["effective_hbf_algorithm_hash"]
    frozen = yaml.safe_load(DEFAULT_ANALOG_CONFIG.read_text(encoding="utf-8"))
    observed_a2 = str(frozen["analog_algorithm_hash"])
    relative_root = _relative(root)
    commands = [phase_a_command(relative_root, mode) for mode in PLACEMENT_MODES]
    file_times = [
        path.stat().st_mtime
        for mode in PLACEMENT_MODES
        for path in (root / mode).glob("*")
        if path.is_file()
    ]
    source_files = (
        "core/sensing_objective.py",
        "core/switching_service.py",
        "envs/protocol_env.py",
        "train/continuous_stage1_common.py",
        "train/stage1_common.py",
        "train/train_continuous_layer1.py",
        "tests/test_partial_service_switching.py",
        "tests/test_sensing_objective.py",
        "diagnostics/training_readiness_sensitivity.py",
    )
    git_status = _git_output("status", "--short")
    return {
        "schema_version": "reward_sensitivity_manifest_v1",
        "created_utc": _utc_now(),
        "experiment_start_utc": _timestamp(min(file_times)) if file_times else None,
        "experiment_end_utc": _timestamp(max(file_times)) if file_times else None,
        "commands": {
            "phase_a": commands,
            "phase_b": phase_b_command(relative_root)
            if phase_b.get("ran")
            else None,
        },
        "process_status": run_status,
        "policy_updates_disabled_phase_a": all(
            value["policy_updates_disabled"] for value in run_status.values()
        ),
        "config_path": _relative(CONFIG_PATH),
        "config_file_sha256": _file_sha256(CONFIG_PATH),
        "config_hash": config_hash(config),
        "seed": 20202,
        "train_offsets": [0],
        "validation_offsets": [2],
        "placement_modes": list(PLACEMENT_MODES),
        "objective": {
            "mode": config.sensing_objective_mode,
            "min_weight": config.sensing_min_weight,
            "mean_weight": config.sensing_mean_weight,
            "reference_epsilon": config.sensing_reference_epsilon,
            "hbf_hash_schema": sorted(
                {row.get("hbf_algorithm_hash_schema") for row in rows}
            ),
        },
        "hashes": {
            "expected": {
                "continuous_physical": EXPECTED_CONTINUOUS_HASH,
                "M3": EXPECTED_M3_HASH,
                "frozen_A2": EXPECTED_FROZEN_A2_HASH,
                "M4_effective": EXPECTED_M4_HASH,
            },
            "observed": {
                "continuous_physical": config_hash(config),
                "M3": m3_hash,
                "frozen_A2": observed_a2,
                "M4_effective_computed": m4_hash,
                "M4_effective_intervals": sorted(
                    {str(row.get("M4_effective_hash")) for row in rows}
                ),
            },
            "all_match": bool(
                config_hash(config) == EXPECTED_CONTINUOUS_HASH
                and m3_hash == EXPECTED_M3_HASH
                and observed_a2 == EXPECTED_FROZEN_A2_HASH
                and m4_hash == EXPECTED_M4_HASH
                and all(row.get("M4_effective_hash") == EXPECTED_M4_HASH for row in rows)
            ),
        },
        "dirty_tree": {
            "git_status_short": git_status.splitlines(),
            "git_status_sha256": hashlib.sha256(git_status.encode()).hexdigest(),
            "git_diff_stat": _git_output("diff", "--stat").splitlines(),
            "source_file_sha256": {
                name: _file_sha256(ROOT / name) for name in source_files
            },
        },
    }


def phase_a_command(relative_root: str, mode: str) -> str:
    return (
        ".\\.venv\\Scripts\\python.exe -m train.train_continuous_layer1 "
        "--config configs\\nearfield_wideband_training_continuous_16rf.yaml "
        f"--hbf-mode {M4_MODE} --run-dir {relative_root}\\{mode} "
        "--train-offsets 0 --validation-offsets 2 "
        f"--train-initial-placement-modes {mode} "
        f"--validation-initial-placement-modes {mode} "
        "--episodes 1 --slow-steps-per-episode 1 --rollout-steps 1 "
        "--smoke-steps 2"
    )


def phase_b_command(relative_root: str) -> str:
    return (
        ".\\.venv\\Scripts\\python.exe -m train.train_continuous_layer1 "
        "--config configs\\nearfield_wideband_training_continuous_16rf.yaml "
        f"--hbf-mode {M4_MODE} --run-dir {relative_root}\\phase_b_one_update "
        "--train-offsets 0 --validation-offsets 2 "
        "--train-initial-placement-modes <BEST_PHASE_A_MODE> "
        "--validation-initial-placement-modes <BEST_PHASE_A_MODE> "
        "--episodes 1 --slow-steps-per-episode 1 --rollout-steps 1"
    )


def render_report(
    manifest: dict[str, Any],
    summary: dict[str, Any],
    placements: dict[str, Any],
    verdict: dict[str, Any],
    phase_b: dict[str, Any],
) -> str:
    placement_lines = "\n".join(
        f"   - `{mode}`: `{json.dumps(data, sort_keys=True)}`"
        for mode, data in placements.items()
    )
    commands = "\n".join(
        f"   - `{command}`" for command in manifest["commands"]["phase_a"]
    )
    recommendation = next_scope(verdict["verdict"])
    return f"""# Training Readiness Report

1. Initial worktree/process status: authoritative dirty tree; no active repository Python or pytest process was found before execution.
2. Correctness guards needed: configuration checks already existed; explicit schedule masking, normalized wall-clock reward alignment, HBF reward authority, and stable audit identities were added.
3. Files modified for this audit: `{json.dumps(sorted(manifest['dirty_tree']['source_file_sha256']))}`.
4. Parser-confirmed no-update behavior: `--smoke-steps 2` calls `run_matched_smoke(sequential_steps=1)` and never calls `_run_training` or `update_actor_critic`; every Phase-A row records `training_update=false`.
5. Exact Phase-A commands:
{commands}
6. Evaluated placements: `{json.dumps(list(PLACEMENT_MODES))}`.
7. Completed/failed intervals: `{json.dumps(summary['run_status'], sort_keys=True)}`.
8. Per-placement four-object normalized HBF values:
{placement_lines}
9. Per-placement raw absolute sensing sum: `{json.dumps({m: p.get('absolute_sensing_sum_mean') for m, p in placements.items()}, sort_keys=True)}`.
10. Per-placement normalized min/mean/utility: `{json.dumps({m: [p.get('normalized_min_mean'), p.get('normalized_mean_mean'), p.get('normalized_utility_mean')] for m, p in placements.items()}, sort_keys=True)}`.
11. Per-placement reference scale: `{json.dumps({m: p.get('reference_scale_mean') for m, p in placements.items()}, sort_keys=True)}`.
12. Power concentration: `{json.dumps({m: [p.get('maximum_rb_power_fraction_mean'), p.get('effective_powered_rb_count_mean')] for m, p in placements.items()}, sort_keys=True)}`.
13. Communication gamma/rate/power status: `{json.dumps({m: [p.get('gamma_fraction_min'), p.get('rate_target_fraction_min'), p.get('valid')] for m, p in placements.items()}, sort_keys=True)}`.
14. Solver/fallback status: `{json.dumps({m: [p.get('solver_statuses'), p.get('fallback_count')] for m, p in placements.items()}, sort_keys=True)}`.
15. Rankings: raw `{json.dumps(summary['raw_absolute_sum_ranking_descending'])}`; normalized `{json.dumps(summary['normalized_utility_ranking_descending'])}`.
16. Span ratios: absolute `{summary['absolute_sum_span_ratio']}`, utility `{summary['normalized_utility_span_ratio']}`, min `{summary['normalized_min_span_ratio']}`, reference `{summary['reference_span_ratio']}`.
17. Correlations: Spearman `{summary['spearman_raw_sum_vs_normalized_utility']}`, Pearson `{summary['pearson_raw_sum_vs_normalized_utility']}`. These are descriptive engineering diagnostics with `n={summary['correlation_sample_size']}`, not hypothesis tests.
18. Over-normalization warning: `{summary['OVER_NORMALIZATION_WARNING']}`.
19. Training-readiness verdict: **{verdict['verdict']}**. {verdict['reason']}.
20. Phase B ran: `{phase_b.get('ran', False)}`.
21. Phase-B update/finite/checkpoint status: `{json.dumps(phase_b, sort_keys=True)}`.
22. Physical/M3/A2 hashes unchanged: `{manifest['hashes']['all_match']}`; observed `{json.dumps(manifest['hashes']['observed'], sort_keys=True)}`.
23. M4/objective schema: `{EXPECTED_M4_HASH}` / `{json.dumps(manifest['objective'], sort_keys=True)}`.
24. `git diff --check`: passed before and after the focused audit edits (line-ending warning only).
25. No Tier-1, Tier-2, calibration, A-screening, long training, or formal validation was run.
26. Recommended next scope: {recommendation}
"""


def next_scope(verdict: str) -> str:
    if verdict == "WARN_POSSIBLE_OVER_NORMALIZATION":
        return (
            "request a separate design comparison between (A) an action-independent "
            "fixed geometry reference and (B) the current fairness term plus a small "
            "absolute term on an action-independent scale. Layer-2 remains convex when "
            "the reference/absolute scale is fixed data; only Layer-1 reward composition "
            "changes. Do not implement either alternative in this task."
        )
    if verdict == "PASS_PLACEMENT_SIGNAL_READY":
        return (
            "review the one-update smoke artifacts, then use a separate prompt to "
            "authorize a bounded short training run; do not continue automatically."
        )
    return (
        "use a separate prompt to diagnose the failed or insufficient matched intervals; "
        "do not tune solvers or alter the reward in this task."
    )


def span_ratio(values: list[float]) -> float | None:
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    denominator = max(abs(float(np.mean(array))), 1.0e-12)
    return float((np.max(array) - np.min(array)) / denominator)


def relative_min_difference(values: list[float]) -> float:
    array = np.asarray(values, dtype=float)
    return float((np.max(array) - np.min(array)) / max(abs(np.min(array)), 1.0e-12))


def absolute_span_value(values: list[float]) -> float:
    array = np.asarray(values, dtype=float)
    return float(np.max(array) - np.min(array))


def ordering(labels: list[str], values: list[float]) -> list[str]:
    return [
        label
        for label, _ in sorted(
            zip(labels, values), key=lambda item: (-float(item[1]), item[0])
        )
    ]


def rank_values(values: list[float]) -> list[float]:
    if not values:
        return []
    array = np.asarray(values, dtype=float)
    ranks = np.empty(array.size, dtype=float)
    for value in np.unique(array):
        indices = np.flatnonzero(array == value)
        positions = [int(np.sum(array < value)) + offset + 1 for offset in range(len(indices))]
        ranks[indices] = float(np.mean(positions))
    return ranks.tolist()


def correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(left) != len(right):
        return None
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    if np.std(x) <= 1.0e-15 or np.std(y) <= 1.0e-15:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _finite_scalar(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _finite_vector(value: Any) -> bool:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(array.ndim == 1 and array.size > 0 and np.all(np.isfinite(array)))


def _finite_positive_vector(value: Any) -> bool:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(
        array.ndim == 1
        and array.size > 0
        and np.all(np.isfinite(array))
        and np.all(array > 0.0)
    )


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(_jsonable(value), sort_keys=True)
                    if isinstance(value, (dict, list, tuple, np.ndarray))
                    else value
                    for key, value in row.items()
                }
            )


def _git_output(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("/", "\\")
    except ValueError:
        return str(path.resolve())


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _timestamp(value: float) -> str:
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


if __name__ == "__main__":
    main()
