from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

from diagnostics import identity_stage2_medium_pilot_011_020 as medium
from diagnostics import policy_projection_diagnostic_007_010 as diagnostic
from diagnostics import stage2_v11_evaluation as v11
from diagnostics.identity_stage2_update5 import (
    checkpoint_fingerprint,
    fingerprints_match,
)
from diagnostics.identity_stage2_update6 import prepare_frozen_panel
from diagnostics.failed_transition_rate_domain_repair_update2 import checkpoint_paths
from diagnostics.stage2_v12_migration import (
    SOURCE_CHECKPOINT,
    _load_v11,
    _load_target as _load_v12_target,
    _target_environment as _target_v12_environment,
)
from solvers.hbf_communication_preservation import (
    resolve_hbf_algorithm_config,
    scaled_identity_v13_hbf_config,
)
from solvers.stage2_scaled_identity import (
    V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH,
    V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA,
    V13_FALLBACK_CLASSIFIER,
    V13_STAGE2_NUMERICAL_CONTRACT_HASH,
)
from train.continuous_stage1_common import (
    load_continuous_checkpoint,
    migrate_environment_snapshot_hbf_identity,
    semantic_value_sha256,
)


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs/layer1_continuous_16rf/20260803_v13_clarabel_allowlist"
CHECKPOINT013 = (
    ROOT
    / "runs/layer1_continuous_16rf/20260803_v12_core_effect_continuation"
    / "update_013/checkpoint_013"
)
CP012_BASELINE = (
    ROOT
    / "runs/layer1_continuous_16rf/20260803_v12_core_effect_continuation"
    / "reproduction/checkpoint012_v12_reproduction_evaluation_summary.json"
)
FROZEN_IDS = (2, 1, 0, 3)
HELDOUT_IDS = tuple(range(1000, 1008))
APPROVED_REASON_SIGNATURES = {
    "APPROVED_PRE_CANDIDATE_SVD_PANIC": "clarabel_panic_svd_1_v1",
    "APPROVED_PRE_CANDIDATE_CLARABEL_INSUFFICIENT_PROGRESS": (
        "clarabel_insufficient_progress_unpack_v1"
    ),
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def activate_v13_environment(env: Any) -> dict[str, Any]:
    mode = scaled_identity_v13_hbf_config()
    resolved, metadata = resolve_hbf_algorithm_config(
        mode,
        use_hbf=env.use_hbf,
        layer2_gap_input_mode=env.config.layer2_gap_input_mode,
        system_config=env.config,
        realized_gap_schema_version=env.realized_gap_schema_version,
    )
    env.hbf_preservation_config = resolved
    env.hbf_algorithm_metadata = metadata
    env.hbf_algorithm_hash = metadata["effective_hbf_algorithm_hash"]
    env.hbf_mode_source = metadata["hbf_mode_source"]
    env.canonical_hbf_algorithm_mode = metadata["canonical_hbf_algorithm_mode"]
    return env._hbf_runtime_metadata()


def load_v13_target(checkpoint: Path) -> tuple[Any, ...]:
    paths = checkpoint_paths(checkpoint)
    persisted_metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    if persisted_metadata.get("hbf_algorithm_hash_schema") == "mode_specific_v12":
        loaded = list(_load_v12_target(checkpoint))
        activate_v13_environment(loaded[6])
        return tuple(loaded)
    (
        config,
        encoder,
        contract,
        _source_paths,
        policy,
        critic,
        _source_env,
        policy_rng,
        rollout,
        _source_metadata,
        _source_state,
    ) = _load_v11(SOURCE_CHECKPOINT)
    env = _target_v12_environment(config)
    activate_v13_environment(env)
    metadata, state = load_continuous_checkpoint(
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
    return (
        config,
        encoder,
        contract,
        paths,
        policy,
        critic,
        env,
        policy_rng,
        rollout,
        metadata,
        state,
    )


def _configure(bundle: dict[str, Any]) -> dict[str, Any]:
    runtime = activate_v13_environment(bundle["env"])
    diagnostic.shared.HBF_MODE = scaled_identity_v13_hbf_config()
    diagnostic.EXPECTED_M4_HASH = runtime["effective_hbf_algorithm_hash"]
    diagnostic.EXPECTED_M4_SCHEMA = runtime["hbf_algorithm_hash_schema"]
    return runtime


def _bundle(checkpoint: Path, update: int) -> dict[str, Any]:
    v11._load_target = load_v13_target
    return v11._bundle(checkpoint, update)


def _fallback_is_approved(interval: dict[str, Any], count: int) -> bool:
    reason = interval.get("stage2_fallback_reason")
    signature = interval.get("stage2_root_failure_signature_id")
    return count == 0 or APPROVED_REASON_SIGNATURES.get(str(reason)) == signature


def v13_physical_checks(row: dict[str, Any]) -> dict[str, bool]:
    intervals = list(row["interval_safety"])
    counts = [
        int(item.get("stage2_fallback_solver_invocation_count", -1))
        for item in intervals
    ]
    expected_new_fallback = (
        row.get("panel") == "frozen" and int(row["state_id"]) == 0
    )
    fallback_locations = [index for index, count in enumerate(counts) if count]
    return {
        "exactly_two_data_intervals": len(intervals) == 2,
        "v13_schema_every_interval": bool(intervals)
        and all(
            item.get("stage2_numerical_schema")
            == V13_D2_PRIMARY_D1_CLARABEL_ALLOWLIST_STAGE2_NUMERICAL_SCHEMA
            for item in intervals
        ),
        "v13_contract_every_interval": bool(intervals)
        and all(
            item.get("stage2_numerical_contract_hash")
            == V13_STAGE2_NUMERICAL_CONTRACT_HASH
            for item in intervals
        ),
        "classifier_every_interval": bool(intervals)
        and all(
            item.get("stage2_fallback_classifier") == V13_FALLBACK_CLASSIFIER
            for item in intervals
        ),
        "allowlist_hash_every_interval": bool(intervals)
        and all(
            item.get("stage2_failure_allowlist_hash")
            == V13_CLARABEL_NUMERICAL_FAILURE_ALLOWLIST_HASH
            for item in intervals
        ),
        "one_d2_every_interval": bool(intervals)
        and all(
            int(item.get("stage2_primary_solver_invocation_count", -1)) == 1
            for item in intervals
        ),
        "d1_at_most_once": bool(intervals)
        and all(count in {0, 1} for count in counts),
        "only_allowlisted_d1": bool(intervals)
        and all(
            _fallback_is_approved(item, count)
            for count, item in zip(counts, intervals)
        ),
        "expected_panel_fallback_only": (
            fallback_locations == [0] if expected_new_fallback else not fallback_locations
        ),
        "frozen0_signature_exact": (
            not expected_new_fallback
            or intervals[0].get("stage2_root_failure_signature_id")
            == "clarabel_insufficient_progress_unpack_v1"
        ),
        "candidate_source_consistent": bool(intervals)
        and all(
            item.get("stage2_candidate_source") == ("D1" if count else "D2")
            for count, item in zip(counts, intervals)
        ),
        "clarabel_limit": bool(intervals)
        and all(
            int(item.get("stage2_total_clarabel_invocation_count", -1))
            == 1 + count
            <= 2
            for count, item in zip(counts, intervals)
        ),
        "zero_scs": bool(intervals)
        and all(
            int(item.get("stage2_total_scs_invocation_count", -1)) == 0
            for item in intervals
        ),
        "no_reward_selection": bool(intervals)
        and all(
            item.get("stage2_reward_based_candidate_selection") is False
            for item in intervals
        ),
        "canonical_identity_present": bool(intervals)
        and all(
            bool(item.get("stage2_canonical_mathematical_problem_hash_before_d2"))
            and all(
                bool(value)
                for value in dict(item.get("stage2_d2_canonical_hashes") or {}).values()
            )
            for item in intervals
        ),
        "canonical_immutable_for_d1": bool(intervals)
        and all(
            count == 0
            or (
                item.get("stage2_physical_problem_hash_before_d2")
                == item.get("stage2_physical_problem_hash_before_d1")
                and item.get("stage2_canonical_mathematical_problem_hash_before_d2")
                == item.get("stage2_canonical_mathematical_problem_hash_before_d1")
            )
            for count, item in zip(counts, intervals)
        ),
        "realization_valid": bool(intervals)
        and all(
            item.get("all_realized_covariances_finite") is True
            and item.get("all_realized_covariances_hermitian") is True
            and item.get("all_realized_covariances_psd") is True
            for item in intervals
        ),
        "actual_hbf_authority": bool(intervals)
        and all(
            item.get("v11_solver_contract_valid") is True
            and item.get("actual_hbf_sensing_quality_valid") is True
            and item.get("actual_hbf_authoritative_acceptance_valid") is True
            and item.get("actual_rate_domain_valid") is True
            and item.get("actual_hbf_q_metrics_finite") is True
            and item.get("covariance_reconstruction_valid") is True
            and item.get("factorized_hbf_gamma_fraction") == 1.0
            and item.get("active_user_rate_target_fraction") == 1.0
            and np.all(
                np.isfinite(np.asarray(item.get("actual_user_rates_bps"), dtype=float))
            )
            and item.get("physical_power_budget_valid") is True
            and item.get("factorization_valid") is True
            and item.get("actual_hbf_reward_authority_confirmed") is True
            and item.get("hard_postchecks_all_passed") is True
            for item in intervals
        ),
        "reward_finite": np.isfinite(float(row["reward"])),
        "queue_finite": bool(
            np.all(np.isfinite(np.asarray(row["final_queue_bits"], dtype=float)))
        ),
        "zero_dropped_bits": bool(
            np.all(np.asarray(row["queue_drops_bits"], dtype=float) == 0.0)
        ),
        "no_queue_overflow": bool(
            np.all(
                np.asarray(row["final_queue_bits"], dtype=float)
                <= float(row["queue_capacity_bits_per_user"])
            )
        ),
        "switching_finite": bool(
            np.isfinite(float(row["switching_time_seconds"]))
            and np.isfinite(float(row["switching_energy_joules"]))
        ),
    }


def _records(bundle: dict[str, Any]) -> tuple[dict[str, Any], dict[int, Any], list[Any], dict[int, Any], dict[str, Any]]:
    manifest, heldout, observations = medium.restore_heldout_states(
        bundle["config"], bundle["encoder"]
    )
    _configure(bundle)
    for record in heldout.values():
        migrated, migration = migrate_environment_snapshot_hbf_identity(
            record["snapshot"], bundle["env"], bundle["config"]
        )
        record["snapshot"] = migrated
        record["snapshot_migration"] = migration
    frozen, frozen_manifest = prepare_frozen_panel(
        bundle["config"], bundle["env"]
    )
    return manifest, heldout, observations, frozen, frozen_manifest


def run_case(checkpoint: Path, update: int, panel: str, state_id: int, output: Path) -> dict[str, Any]:
    before = checkpoint_fingerprint(checkpoint)
    bundle = _bundle(checkpoint, update)
    _manifest, heldout, _observations, frozen, _frozen_manifest = _records(bundle)
    record = frozen[state_id] if panel == "frozen" else heldout[state_id]
    row = diagnostic._physical_row(
        bundle,
        record,
        state_id=state_id,
        stage_name=f"v13_{panel}_checkpoint{update:03d}",
        source_tree_hash="stage2_v13_clarabel_allowlist",
    )
    row["panel"] = panel
    row["v13_checks"] = v13_physical_checks(row)
    row["v13_all_checks_pass"] = all(row["v13_checks"].values())
    after = checkpoint_fingerprint(checkpoint)
    payload = {
        "schema_version": "stage2_v13_physical_case_v1",
        "checkpoint_before": before,
        "checkpoint_after": after,
        "checkpoint_unchanged": fingerprints_match(before, after),
        "row": row,
    }
    payload["all_checks_pass"] = bool(
        payload["checkpoint_unchanged"] and row["v13_all_checks_pass"]
    )
    _write_json(output, payload)
    return payload


def _case_command(checkpoint: Path, update: int, panel: str, state_id: int, output: Path) -> dict[str, Any]:
    command = [
        sys.executable,
        "-m",
        "diagnostics.stage2_v13_evaluation",
        "--mode",
        "case",
        "--checkpoint",
        str(checkpoint),
        "--update",
        str(update),
        "--panel",
        panel,
        "--state-id",
        str(state_id),
        "--output",
        str(output),
    ]
    environment = dict(os.environ)
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    output.with_suffix(".stdout.log").write_text(completed.stdout, encoding="utf-8")
    output.with_suffix(".stderr.log").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0 or not output.is_file():
        raise RuntimeError(
            f"v13 case failed: {panel} {state_id}: "
            + completed.stdout[-2000:]
            + completed.stderr[-4000:]
        )
    payload = json.loads(output.read_text(encoding="utf-8"))
    if payload.get("all_checks_pass") is not True:
        raise RuntimeError(f"v13 physical gates failed: {panel} {state_id}")
    return payload


def evaluate_parallel(
    checkpoint: Path,
    *,
    update: int,
    run_dir: Path,
    label: str,
    jobs: int,
) -> dict[str, Any]:
    before = checkpoint_fingerprint(checkpoint)
    case_dir = run_dir / f"{label}_cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    requests = [
        *(("frozen", state_id) for state_id in FROZEN_IDS),
        *(("heldout", state_id) for state_id in HELDOUT_IDS),
    ]
    pending: list[tuple[str, int, Path]] = []
    for panel, state_id in requests:
        output = case_dir / f"{panel}_{state_id}.json"
        if output.is_file():
            payload = json.loads(output.read_text(encoding="utf-8"))
            if payload.get("all_checks_pass") is True:
                continue
        pending.append((panel, state_id, output))
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as executor:
        futures = {
            executor.submit(
                _case_command, checkpoint, update, panel, state_id, output
            ): (panel, state_id)
            for panel, state_id, output in pending
        }
        completed_count = len(requests) - len(pending)
        for future in as_completed(futures):
            panel, state_id = futures[future]
            future.result()
            completed_count += 1
            print(
                json.dumps(
                    {
                        "label": label,
                        "panel": panel,
                        "state_id": state_id,
                        "completed": completed_count,
                        "total": len(requests),
                    }
                ),
                flush=True,
            )
    bundle = _bundle(checkpoint, update)
    manifest, _heldout, observations, _frozen, frozen_manifest = _records(bundle)
    policy_rows = [v11._policy_row(bundle, observation) for observation in observations]
    physical_rows = [
        json.loads(
            (case_dir / f"{panel}_{state_id}.json").read_text(encoding="utf-8")
        )["row"]
        for panel, state_id in requests
    ]
    after = checkpoint_fingerprint(checkpoint)
    summary = {
        "schema_version": "stage2_v13_checkpoint_evaluation_v1",
        "label": label,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_file_hashes": medium.engine.checkpoint_file_hashes(bundle["paths"]),
        "checkpoint_before": before,
        "checkpoint_after": after,
        "checkpoint_unchanged": fingerprints_match(before, after),
        "heldout_manifest_hash": manifest["manifest_hash"],
        "frozen_manifest": frozen_manifest,
        "policy32": policy_rows,
        "physical_rows": physical_rows,
        "frozen_rows": [row for row in physical_rows if row["panel"] == "frozen"],
        "heldout8_rows": [row for row in physical_rows if row["panel"] == "heldout"],
        "policy32_count": len(policy_rows),
        "frozen_count": sum(row["panel"] == "frozen" for row in physical_rows),
        "heldout8_count": sum(row["panel"] == "heldout" for row in physical_rows),
    }
    summary["all_checks_pass"] = bool(
        summary["checkpoint_unchanged"]
        and summary["policy32_count"] == 32
        and summary["frozen_count"] == 4
        and summary["heldout8_count"] == 8
        and all(row["v13_all_checks_pass"] for row in physical_rows)
    )
    summary["evaluation_hash"] = semantic_value_sha256(
        {
            "checkpoint": summary["checkpoint_file_hashes"],
            "policy32": policy_rows,
            "physical": physical_rows,
        }
    )
    _write_json(run_dir / f"{label}_evaluation_summary.json", summary)
    return summary


def compare_core_effect_v2(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    old_policy = {int(row["state_id"]): row for row in baseline["policy32"]}
    new_policy = {int(row["state_id"]): row for row in current["policy32"]}
    policy_rows = []
    for state_id in sorted(old_policy):
        old = v11._active_head_kl(
            _decode_policy(old_policy[state_id]), _decode_policy(new_policy[state_id])
        )
        policy_rows.append({"state_id": state_id, **old})
    old_physical = {int(row["state_id"]): row for row in baseline["heldout8_rows"]}
    new_physical = {int(row["state_id"]): row for row in current["heldout8_rows"]}
    reward_rows = []
    for state_id in sorted(old_physical):
        before = float(old_physical[state_id]["reward"])
        after = float(new_physical[state_id]["reward"])
        reward_rows.append(
            {
                "state_id": state_id,
                "baseline_reward": before,
                "current_reward": after,
                "actual_hbf_reward_delta": after - before,
                "baseline_action_hash": old_physical[state_id]["action_hash"],
                "current_action_hash": new_physical[state_id]["action_hash"],
            }
        )
    kl = np.asarray([row["combined_active_head_kl"] for row in policy_rows])
    deltas = np.asarray([row["actual_hbf_reward_delta"] for row in reward_rows])
    warning_rows = [row for row in reward_rows if row["actual_hbf_reward_delta"] < -0.05]
    checks = {
        "policy_panel_exact_32": len(policy_rows) == 32,
        "endpoint_mean_kl_le_0p02": float(np.mean(kl)) <= 0.02,
        "endpoint_max_kl_le_0p18": float(np.max(kl)) <= 0.18,
        "heldout_panel_exact_8": len(reward_rows) == 8,
        "reward_delta_mean_ge_minus_0p01": float(np.mean(deltas)) >= -0.01,
        "reward_delta_linear_p10_ge_minus_0p03": float(
            np.quantile(deltas, 0.10, method="linear")
        )
        >= -0.03,
        "physical_cases_12_of_12": len(current["physical_rows"]) == 12
        and all(row["v13_all_checks_pass"] for row in current["physical_rows"]),
        "both_checkpoints_unchanged": baseline["checkpoint_unchanged"] is True
        and current["checkpoint_unchanged"] is True,
    }
    result = {
        "schema_version": "post_update_core_effect_evaluation_v2",
        "baseline_checkpoint": baseline["checkpoint"],
        "current_checkpoint": current["checkpoint"],
        "policy_rows": policy_rows,
        "reward_rows": reward_rows,
        "endpoint_mean_kl": float(np.mean(kl)),
        "endpoint_max_kl": float(np.max(kl)),
        "actual_hbf_reward_delta_mean": float(np.mean(deltas)),
        "actual_hbf_reward_delta_min": float(np.min(deltas)),
        "actual_hbf_reward_delta_linear_p10": float(
            np.quantile(deltas, 0.10, method="linear")
        ),
        "diagnostic_warning_state_ids": [row["state_id"] for row in warning_rows],
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    result["evaluation_hash"] = semantic_value_sha256(result)
    return result


def _decode_policy(row: dict[str, Any]) -> dict[str, Any]:
    decoded = dict(row)
    for key in ("raw_mean", "position_std"):
        if isinstance(decoded[key], str):
            decoded[key] = np.fromstring(
                decoded[key].replace("[", " ").replace("]", " "), sep=" "
            )
    mean = np.asarray(decoded["raw_mean"], dtype=float)
    std = np.asarray(decoded["position_std"], dtype=float)
    if mean.ndim == 1 and std.size and mean.size % std.size == 0:
        decoded["raw_mean"] = mean.reshape(-1, std.size)
    return decoded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("case", "evaluate"), default="evaluate")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT013)
    parser.add_argument("--update", type=int, default=13)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--label", default="checkpoint013_v13_reevaluation")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--panel", choices=("frozen", "heldout"))
    parser.add_argument("--state-id", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline-summary", type=Path)
    parser.add_argument("--comparison-output", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    if args.mode == "case":
        if args.panel is None or args.state_id is None or args.output is None:
            parser.error("case mode requires --panel, --state-id, and --output")
        result = run_case(
            checkpoint, args.update, args.panel, args.state_id, args.output.resolve()
        )
    else:
        result = evaluate_parallel(
            checkpoint,
            update=args.update,
            run_dir=args.run_dir.resolve(),
            label=args.label,
            jobs=args.jobs,
        )
        if args.baseline_summary is not None:
            baseline = json.loads(
                args.baseline_summary.resolve().read_text(encoding="utf-8")
            )
            comparison = compare_core_effect_v2(baseline, result)
            comparison_output = (
                args.comparison_output.resolve()
                if args.comparison_output is not None
                else args.run_dir.resolve() / f"{args.label}_core_effect_v2.json"
            )
            _write_json(comparison_output, comparison)
            result = {
                "all_checks_pass": result["all_checks_pass"]
                and comparison["all_checks_pass"],
                "evaluation": result,
                "comparison": comparison,
            }
    print(json.dumps({"evaluation_passed": result["all_checks_pass"]}))
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
